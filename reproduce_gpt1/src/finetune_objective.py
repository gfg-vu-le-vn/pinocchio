"""Phase 8.4: combined fine-tune objective, L3 = L2 + lambda * L1 (paper Eq. 5).

Wires together the two heads from Phase 8.3: `model.lm_head` (already tied
to token_embedding.weight, existed since Phase 7 pretraining -- produces L1)
and `ClassifierHead` (Phase 8.3 -- produces L2), both reading from the same
shared `model.encode()` forward pass.

lambda toggles to 0 to disable the aux LM term entirely (needed by Phase
18's ablation, which compares lambda=0 vs lambda=0.5 on RTE and MNLI).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from classifier_head import ClassifierHead, gather_extract_hidden
from model import GPT


@dataclass
class CombinedLossOutput:
    l1_aux_lm_loss: Tensor
    l2_task_loss: Tensor
    l3_combined_loss: Tensor
    task_logits: Tensor


def compute_l1_aux_lm_loss(lm_logits: Tensor, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
    """Same mechanics as pretraining's loss (model.py's `forward`): predict
    the next real token at every position. Two differences from pretraining,
    both because fine-tuning batches are padded/variable-length (pretraining
    chunks never are): (1) the last position has no next-token target, so
    it's dropped via the [:-1]/[1:] shift; (2) padding positions must be
    excluded via attention_mask, or the model would be trained to predict
    pad tokens as if they were real content.
    """
    shift_logits = lm_logits[:, :-1, :]
    shift_targets = input_ids[:, 1:]
    # A shifted-target position is real iff the ORIGINAL (unshifted) position
    # holding that token was real -- i.e. attention_mask at the target's own
    # index, which after the shift lines up with attention_mask[:, 1:].
    shift_real = attention_mask[:, 1:].bool()

    if not shift_real.any():
        return torch.zeros((), device=input_ids.device, dtype=lm_logits.dtype)

    return F.cross_entropy(shift_logits[shift_real], shift_targets[shift_real])


def compute_l2_task_loss(task_logits: Tensor, labels: Tensor, is_regression: bool) -> Tensor:
    if is_regression:
        return F.mse_loss(task_logits.squeeze(-1), labels.to(task_logits.dtype))
    return F.cross_entropy(task_logits, labels)


def combined_finetune_loss(
    model: GPT,
    head: ClassifierHead,
    input_ids: Tensor,
    attention_mask: Tensor,
    extract_positions: Tensor,
    labels: Tensor,
    lambda_aux: float = 0.5,
    is_regression: bool = False,
) -> CombinedLossOutput:
    """lambda_aux=0.5 matches the paper's default; pass 0.0 to disable the
    aux LM term (Phase 18 ablation) without changing anything else about the
    forward pass -- L1 is still computed either way so it can be logged/
    compared, it's just excluded from L3 when lambda_aux == 0.
    """
    hidden_states = model.encode(input_ids, attention_mask)

    extract_hidden = gather_extract_hidden(hidden_states, extract_positions)
    task_logits = head(extract_hidden)
    l2 = compute_l2_task_loss(task_logits, labels, is_regression)

    lm_logits = model.lm_head(hidden_states)
    l1 = compute_l1_aux_lm_loss(lm_logits, input_ids, attention_mask)

    l3 = l2 + lambda_aux * l1
    return CombinedLossOutput(l1_aux_lm_loss=l1, l2_task_loss=l2, l3_combined_loss=l3, task_logits=task_logits)


def main() -> None:
    from pathlib import Path

    from finetune_dataset import transform_row
    from glue_filter import read_jsonl
    from model import GPTConfig
    from classifier_head import pad_examples
    from tokenizer import SpecialTokens, load_gpt1_tokenizer

    torch.manual_seed(0)
    tokenizer = load_gpt1_tokenizer()
    tokens = SpecialTokens()
    pad_id = tokenizer.convert_tokens_to_ids(tokens.pad)

    repaired_dir = Path(__file__).resolve().parent.parent / "data" / "repaired" / "glue"
    rows = read_jsonl(repaired_dir / "rte" / "validation.repaired.jsonl")[:4]
    label_map = {"entailment": 0, "not_entailment": 1}
    labels = torch.tensor([label_map[row["label"]] for row in rows], dtype=torch.long)

    examples = [transform_row(row, "rte", tokenizer, tokens) for row in rows]
    input_ids, attention_mask, extract_positions = pad_examples([e.input_ids for e in examples], pad_id)

    config = GPTConfig(vocab_size=len(tokenizer), block_size=input_ids.shape[1], n_layer=4, n_head=4, n_embd=256)
    model = GPT(config)
    head = ClassifierHead(n_embd=config.n_embd, num_labels=2)
    model.eval()
    head.eval()  # both heads' dropout must be off for a deterministic smoke test

    with torch.no_grad():
        out_with_aux = combined_finetune_loss(
            model, head, input_ids, attention_mask, extract_positions, labels, lambda_aux=0.5
        )
        out_no_aux = combined_finetune_loss(
            model, head, input_ids, attention_mask, extract_positions, labels, lambda_aux=0.0
        )

    print(f"true labels: {labels.tolist()}")
    print(f"L1 (aux LM loss):    {out_with_aux.l1_aux_lm_loss.item():.4f}")
    print(f"L2 (task loss):      {out_with_aux.l2_task_loss.item():.4f}")
    print(f"L3 (lambda=0.5):     {out_with_aux.l3_combined_loss.item():.4f}")
    print(f"L3 (lambda=0.0):     {out_no_aux.l3_combined_loss.item():.4f}")
    print()

    expected_l3 = out_with_aux.l2_task_loss + 0.5 * out_with_aux.l1_aux_lm_loss
    print(f"L3 == L2 + 0.5*L1 check: {torch.allclose(out_with_aux.l3_combined_loss, expected_l3)}")
    print(f"lambda=0 disables aux term (L3 == L2) check: {torch.allclose(out_no_aux.l3_combined_loss, out_no_aux.l2_task_loss)}")

    # L1 should be roughly log(vocab_size) for an untrained-on-this-data model,
    # same sanity check as Phase 4/6 -- confirms L1 is wired to a real,
    # sensible next-token-prediction loss, not something degenerate.
    import math

    print(f"log(vocab_size) = {math.log(len(tokenizer)):.4f} (L1 should be in this neighborhood, untrained)")


if __name__ == "__main__":
    main()
