"""Phase 6 (overfit gate) + Phase 7 (small real run) pretraining driver.

Phase 6 first: verify initial loss ~= log(vocab_size) (done in Phase 4/model.py
smoke test), then overfit one tiny slice of the corpus to near-zero loss
before trusting the pipeline with a real training run. This uses a debug-only
learning rate for fast convergence on a single repeated batch -- it is
deliberately NOT the paper's pretraining schedule (see README Phase 7 table
for that); Phase 7 wires in the real Adam/warmup/cosine/L2 config.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch

from dataset import (
    build_memmap_pretrain_dataloader,
    build_pretrain_dataloader,
    build_token_stream,
    load_repaired_corpus_text,
)
from model import GPT, GPTConfig
from tokenizer import load_gpt1_tokenizer


@dataclass(frozen=True)
class PretrainConfig:
    """Paper's own pretraining hyperparameters (Section 4.1), used as-is for
    Loop 1: these are optimizer/schedule/regularization choices, not tied to
    model or dataset size, so there's no reason to water them down just
    because Loop 1's model and corpus are small. What Loop 1 *does* scale
    down is wall-clock: 100 epochs over WikiText-2's 18k chunks is still only
    ~28.6k steps on a 16M-param model, cheap compared to the paper's own
    100-epoch BooksCorpus run.
    """

    max_lr: float = 2.5e-4
    warmup_steps: int = 2000
    weight_decay: float = 0.01
    batch_size: int = 64
    epochs: int = 100
    betas: tuple[float, float] = (0.9, 0.999)


def build_optimizer(model: GPT, config: PretrainConfig) -> torch.optim.AdamW:
    """AdamW with the paper's 'modified L2': weight decay applies only to
    non-bias/gain weights. In practice that means every >=2D parameter
    (Linear/Embedding weight matrices) gets decayed; every 1D parameter
    (biases, LayerNorm weight/gain) does not -- decaying a LayerNorm gain or
    a bias term toward zero has no principled justification the way decaying
    a weight matrix (an L2 prior on the function's sensitivity) does.
    """
    decay, no_decay = [], []
    for param in model.parameters():
        if not param.requires_grad:
            continue
        (decay if param.dim() >= 2 else no_decay).append(param)

    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": config.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=config.max_lr,
        betas=config.betas,
    )


def lr_at_step(step: int, total_steps: int, config: PretrainConfig) -> float:
    """Linear warmup over the first `warmup_steps` updates, then cosine
    anneal to 0 over the remaining steps -- exactly the paper's schedule.
    """
    if step < config.warmup_steps:
        return config.max_lr * (step + 1) / config.warmup_steps
    progress = (step - config.warmup_steps) / max(1, total_steps - config.warmup_steps)
    progress = min(progress, 1.0)
    return config.max_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


@dataclass(frozen=True)
class OverfitResult:
    losses: list[float]

    @property
    def initial_loss(self) -> float:
        return self.losses[0]

    @property
    def final_loss(self) -> float:
        return self.losses[-1]


def overfit_one_batch(
    model: GPT,
    batch: dict[str, torch.Tensor],
    steps: int = 300,
    lr: float = 3e-3,
) -> OverfitResult:
    """Repeatedly train on the exact same batch; loss should collapse near 0.

    This is a debugging gate, not real training: if the model can't drive
    loss to ~0 on a single fixed batch it can already see completely, the
    data/model/loss wiring has a bug that would otherwise be invisible under
    the noise of a real training run.
    """
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    losses = []
    for _ in range(steps):
        optimizer.zero_grad()
        out = model(batch["input_ids"], batch["labels"])
        out.loss.backward()
        optimizer.step()
        losses.append(out.loss.item())
    return OverfitResult(losses=losses)


def evaluate_perplexity(model: GPT, loader, device: torch.device) -> float:
    """Token-weighted average loss over the whole loader, then exp() it.

    Weighting by token count (not just averaging per-batch loss) matters
    once the corpus doesn't divide evenly into batch_size -- the last batch
    of an epoch is smaller, and an unweighted average would over-count it.
    """
    model.eval()
    total_loss, total_tokens = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            loss = model(input_ids, labels).loss
            n_tokens = labels.numel()
            total_loss += loss.item() * n_tokens
            total_tokens += n_tokens
    mean_loss = total_loss / total_tokens
    return math.exp(mean_loss)


def save_checkpoint(path: Path, model: GPT, step: int, epoch: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_config": model.config.__dict__,
            "model_state_dict": model.state_dict(),
            "step": step,
            "epoch": epoch,
        },
        path,
    )


def load_checkpoint(path: Path, device: torch.device) -> GPT:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = GPT(GPTConfig(**checkpoint["model_config"])).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model


def run_phase7_pretrain(
    model_config: GPTConfig,
    pretrain_config: PretrainConfig,
    train_token_ids: list[int] | None,
    valid_token_ids: list[int],
    checkpoint_path: Path,
    device: torch.device,
    log_every: int = 50,
    eval_every: int = 500,
    max_steps: int | None = None,
    best_checkpoint_path: Path | None = None,
    early_stop_patience: int | None = 3,
    train_token_path: Path | None = None,
    train_token_count: int | None = None,
    micro_batch_size: int | None = None,
) -> None:
    """early_stop_patience: stop after this many consecutive evals with no
    new best valid_ppl (None disables early stopping). Phase 7's first Loop 1
    run showed valid_ppl bottoming out at step 4,000/28,700 then climbing to
    4x worse by the end -- grinding through the full schedule after it's
    clearly overfitting just wastes compute and produces a worse final
    checkpoint than simply stopping once validation stops improving.
    """
    torch.manual_seed(0)
    model = GPT(model_config).to(device)
    micro_batch_size = micro_batch_size or pretrain_config.batch_size
    if not 1 <= micro_batch_size <= pretrain_config.batch_size:
        raise ValueError(
            f"micro_batch_size must be in [1, {pretrain_config.batch_size}], got {micro_batch_size}"
        )

    if train_token_path is not None:
        if train_token_count is None:
            raise ValueError("train_token_count is required with train_token_path")
        if train_token_ids is not None:
            raise ValueError("provide train_token_ids or train_token_path, not both")
        train_loader = build_memmap_pretrain_dataloader(
            train_token_path,
            train_token_count,
            block_size=model_config.block_size,
            batch_size=pretrain_config.batch_size,
            shuffle=True,
        )
    else:
        if train_token_ids is None:
            raise ValueError("train_token_ids is required without train_token_path")
        train_loader = build_pretrain_dataloader(
            train_token_ids, block_size=model_config.block_size, batch_size=pretrain_config.batch_size, shuffle=True
        )
    valid_loader = build_pretrain_dataloader(
        valid_token_ids, block_size=model_config.block_size, batch_size=micro_batch_size, shuffle=False
    )

    total_steps = len(train_loader) * pretrain_config.epochs
    if max_steps is not None:
        total_steps = min(total_steps, max_steps)
    optimizer = build_optimizer(model, pretrain_config)

    print(f"device: {device}")
    print(f"model params: {model.num_parameters:,}")
    print(f"train chunks: {len(train_loader.dataset):,}, valid chunks: {len(valid_loader.dataset):,}")
    print(f"steps/epoch: {len(train_loader):,}, total steps: {total_steps:,}")
    print(f"effective batch: {pretrain_config.batch_size}, microbatch: {micro_batch_size}")
    print()

    initial_valid_ppl = evaluate_perplexity(model, valid_loader, device)
    print(f"initial (untrained) valid perplexity: {initial_valid_ppl:,.2f}")
    print()

    best_valid_ppl = initial_valid_ppl
    best_step = 0
    evals_since_best = 0
    stopped_early = False

    step = 0
    done = False
    for epoch in range(pretrain_config.epochs):
        model.train()
        for batch in train_loader:
            lr = lr_at_step(step, total_steps, pretrain_config)
            for group in optimizer.param_groups:
                group["lr"] = lr

            optimizer.zero_grad()
            full_examples = batch["labels"].shape[0]
            batch_loss = torch.zeros((), device=device)
            for start in range(0, full_examples, micro_batch_size):
                stop = min(start + micro_batch_size, full_examples)
                input_ids = batch["input_ids"][start:stop].to(device)
                labels = batch["labels"][start:stop].to(device)
                micro_loss = model(input_ids, labels).loss
                weight = (stop - start) / full_examples
                (weight * micro_loss).backward()
                batch_loss += weight * micro_loss.detach()
            optimizer.step()
            loss_value = batch_loss.item()

            if step % log_every == 0:
                print(f"epoch={epoch} step={step}/{total_steps} lr={lr:.3e} train_loss={loss_value:.4f}")
            if step > 0 and step % eval_every == 0:
                valid_ppl = evaluate_perplexity(model, valid_loader, device)
                train_ppl = math.exp(loss_value)
                print(f"  -- eval @ step={step}: train_ppl~={train_ppl:,.2f} valid_ppl={valid_ppl:,.2f}")

                if valid_ppl < best_valid_ppl:
                    best_valid_ppl, best_step, evals_since_best = valid_ppl, step, 0
                    if best_checkpoint_path is not None:
                        save_checkpoint(best_checkpoint_path, model, step=step, epoch=epoch)
                        print(f"    new best valid_ppl={best_valid_ppl:,.2f} -> saved {best_checkpoint_path}")
                else:
                    evals_since_best += 1
                    if early_stop_patience is not None and evals_since_best >= early_stop_patience:
                        print(
                            f"    early stopping: no improvement for {evals_since_best} evals "
                            f"(best valid_ppl={best_valid_ppl:,.2f} @ step={best_step})"
                        )
                        stopped_early = True

                model.train()

            step += 1
            if step >= total_steps or stopped_early:
                done = True
                break
        if done:
            break

    save_checkpoint(checkpoint_path, model, step=step, epoch=pretrain_config.epochs)
    final_valid_ppl = evaluate_perplexity(model, valid_loader, device)
    print()
    print(f"final valid perplexity: {final_valid_ppl:,.2f} (initial was {initial_valid_ppl:,.2f})")
    print(f"best valid perplexity: {best_valid_ppl:,.2f} @ step={best_step}" + (" (best checkpoint saved)" if best_checkpoint_path else ""))
    print(f"stopped early: {stopped_early}")
    print(f"final checkpoint saved: {checkpoint_path}")


def run_phase6_gate() -> None:
    torch.manual_seed(0)

    tokenizer = load_gpt1_tokenizer()
    vocab_size = len(tokenizer)
    repaired_path = Path(__file__).resolve().parent.parent / "data" / "repaired" / "wikitext2_train.repaired.jsonl"
    text = load_repaired_corpus_text(repaired_path)
    token_ids = build_token_stream(text, tokenizer)

    block_size = 128
    # dropout=0.0 for this overfit gate specifically: dropout injects fresh
    # noise every forward pass, so even a model that has fully memorized the
    # batch can't reach ~0 loss while it's active. Phase 7's real training
    # run restores the paper's dropout=0.1 (see model.py / README table).
    config = GPTConfig(vocab_size=vocab_size, block_size=block_size, n_layer=4, n_head=4, n_embd=256, dropout=0.0)

    # A couple hundred tokens: one block_size+1 chunk (129 tokens) is the
    # tiny slice -- the smallest possible non-trivial unit given how chunking
    # works (see dataset.py: a chunk needs block_size+1 raw tokens).
    loader = build_pretrain_dataloader(token_ids, block_size=block_size, batch_size=1, shuffle=False)
    tiny_batch = next(iter(loader))
    print(f"tiny slice: {tiny_batch['input_ids'].shape[1]} input tokens (+1 for the shifted target)")
    print(f"decoded slice: {tokenizer.decode(tiny_batch['input_ids'][0].tolist())!r}")
    print()

    model = GPT(config)
    model.eval()
    with torch.no_grad():
        initial = model(tiny_batch["input_ids"], tiny_batch["labels"]).loss.item()
    import math

    print(f"pre-training loss on this slice: {initial:.4f} (expected ~= log(vocab_size) = {math.log(vocab_size):.4f})")
    print()

    result = overfit_one_batch(model, tiny_batch, steps=800, lr=1e-3)
    for i in (0, 9, 49, 99, 199, 399, 599, 799):
        print(f"step {i:>3}: loss={result.losses[i]:.6f}")
    print()
    print(f"initial loss: {result.initial_loss:.6f}")
    print(f"final loss:   {result.final_loss:.6f}")

    with torch.no_grad():
        model.eval()
        logits = model(tiny_batch["input_ids"]).logits
        predicted = logits.argmax(dim=-1)
        exact_match = (predicted == tiny_batch["labels"]).float().mean().item()
    print(f"greedy next-token accuracy on the memorized slice: {exact_match:.2%}")

    passed = result.final_loss < 0.1
    print()
    print(f"PHASE 6 GATE {'PASSED' if passed else 'FAILED'} (final loss < 0.1: {result.final_loss:.6f})")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("6", "7"), default="6", help="6=overfit gate, 7=real training run.")
    parser.add_argument("--max-steps", type=int, default=None, help="Phase 7 only: cap total steps (debug runs).")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--eval-every", type=int, default=500)
    args = parser.parse_args()

    if args.phase == "6":
        run_phase6_gate()
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_gpt1_tokenizer()
    vocab_size = len(tokenizer)
    data_dir = Path(__file__).resolve().parent.parent / "data" / "repaired"

    train_text = load_repaired_corpus_text(data_dir / "wikitext2_train.repaired.jsonl")
    valid_text = load_repaired_corpus_text(data_dir / "wikitext2_validation.repaired.jsonl")
    train_ids = build_token_stream(train_text, tokenizer)
    valid_ids = build_token_stream(valid_text, tokenizer)

    model_config = GPTConfig(vocab_size=vocab_size, block_size=128, n_layer=4, n_head=4, n_embd=256, dropout=0.1)
    pretrain_config = PretrainConfig()
    checkpoints_dir = Path(__file__).resolve().parent.parent / "checkpoints"

    run_phase7_pretrain(
        model_config=model_config,
        pretrain_config=pretrain_config,
        train_token_ids=train_ids,
        valid_token_ids=valid_ids,
        checkpoint_path=checkpoints_dir / "phase7_wikitext2_small_final.pt",
        best_checkpoint_path=checkpoints_dir / "phase7_wikitext2_small_best.pt",
        device=device,
        log_every=args.log_every,
        eval_every=args.eval_every,
        max_steps=args.max_steps,
    )


if __name__ == "__main__":
    main()
