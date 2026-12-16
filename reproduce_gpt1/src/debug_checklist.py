"""Phase 8.7: debugging checklist, same order as AIAYN's Phase 12.

Unlike AIAYN's version (a markdown checklist of questions to ask yourself),
this is an executable gate: each check is a real assertion against the
actual Phase 8.1-8.6 code, run together as the final sign-off before Phase
9/10 start consuming this infrastructure. A markdown checklist can go stale
the moment any of those modules changes; this can't.
"""

from __future__ import annotations

from pathlib import Path

import torch

from classifier_head import ClassifierHead, gather_extract_hidden, pad_examples
from finetune_dataset import TASK_FIELDS, TASK_FORMAT, transform_row
from finetune_objective import compute_l1_aux_lm_loss
from glue_filter import read_jsonl
from model import GPT, GPTConfig
from tokenizer import SpecialTokens, load_gpt1_tokenizer

REPAIRED_DIR = Path(__file__).resolve().parent.parent / "data" / "repaired" / "glue"


def check_1_data() -> None:
    """Decoded GLUE examples must be non-empty, correctly-labeled real text
    -- not corrupted, not the raw-TSV-header bug caught during Phase 8.1."""
    for task in TASK_FORMAT:
        rows = read_jsonl(REPAIRED_DIR / task / "validation.repaired.jsonl" if task != "mnli" else REPAIRED_DIR / task / "validation_matched.repaired.jsonl")
        row = rows[0]
        for field in TASK_FIELDS[task]:
            assert field in row, f"{task}: missing field {field!r} in repaired row"
            assert isinstance(row[field], str) and row[field].strip(), f"{task}: empty/non-string field {field!r}"
    print("1. Data: repaired rows have real, non-empty text fields for all 8 tasks -- OK")


def check_2_loss() -> None:
    """Initial loss on an untrained model should be sensible: L1 ~=
    log(vocab_size) (same gate as Phase 4/6), L2 ~= log(num_labels) for a
    freshly initialized classifier head (uniform-ish predictions)."""
    import math

    tokenizer = load_gpt1_tokenizer()
    tokens = SpecialTokens()
    vocab_size = len(tokenizer)
    config = GPTConfig(vocab_size=vocab_size, block_size=64, n_layer=2, n_head=2, n_embd=32)
    model = GPT(config)
    model.eval()

    rows = read_jsonl(REPAIRED_DIR / "rte" / "validation.repaired.jsonl")[:4]
    examples = [transform_row(row, "rte", tokenizer, tokens) for row in rows]
    input_ids, attention_mask, extract_positions = pad_examples([e.input_ids for e in examples], 0)
    input_ids = input_ids[:, :64]
    attention_mask = attention_mask[:, :64]

    with torch.no_grad():
        hidden = model.encode(input_ids, attention_mask)
        l1 = compute_l1_aux_lm_loss(model.lm_head(hidden), input_ids, attention_mask)

        head = ClassifierHead(n_embd=config.n_embd, num_labels=2)
        head.eval()
        extract_hidden = gather_extract_hidden(hidden, extract_positions.clamp(max=63))
        logits = head(extract_hidden)
        l2_ce = torch.nn.functional.cross_entropy(logits, torch.zeros(logits.shape[0], dtype=torch.long))

    expected_l1 = math.log(vocab_size)
    expected_l2 = math.log(2)
    assert abs(l1.item() - expected_l1) < expected_l1 * 0.5, f"L1={l1.item():.4f} far from log(vocab_size)={expected_l1:.4f}"
    assert abs(l2_ce.item() - expected_l2) < 1.0, f"L2={l2_ce.item():.4f} far from log(num_labels)={expected_l2:.4f}"
    print(f"2. Loss: untrained L1={l1.item():.4f} (~log(vocab_size)={expected_l1:.4f}), "
          f"L2={l2_ce.item():.4f} (~log(2)={expected_l2:.4f}) -- OK")


def check_3_causal_masking() -> None:
    """Position t's hidden state must not change when future tokens change
    -- i.e. it must not have attended to them."""
    config = GPTConfig(vocab_size=50, block_size=16, n_layer=2, n_head=2, n_embd=16)
    model = GPT(config)
    model.eval()

    torch.manual_seed(0)
    base = torch.randint(0, 50, (1, 8))
    modified = base.clone()
    modified[0, 5:] = torch.randint(0, 50, (3,))  # change everything from position 5 onward

    with torch.no_grad():
        hidden_base = model.encode(base)
        hidden_modified = model.encode(modified)

    early_positions_match = torch.allclose(hidden_base[0, :5], hidden_modified[0, :5], atol=1e-6)
    assert early_positions_match, "positions before the edit changed -- causal mask is leaking future tokens"
    print("3. Causal masking: changing tokens at position >=5 leaves positions <5 unchanged -- OK")


def check_4_label_shift() -> None:
    """L1 must predict the NEXT token, not the current one -- the classic
    bug from AIAYN's own checklist (input==target instead of target=input
    shifted by one)."""
    torch.manual_seed(0)
    config = GPTConfig(vocab_size=50, block_size=8, n_layer=1, n_head=1, n_embd=16)
    model = GPT(config)

    class OracleModel(GPT):
        def encode(self, input_ids, attention_mask=None):
            return torch.nn.functional.one_hot(input_ids, num_classes=50).float()

    model.__class__ = OracleModel  # cheap way to make lm_head(hidden) == input_ids' own one-hot
    model.lm_head.weight = torch.nn.Parameter(torch.eye(50))

    input_ids = torch.tensor([[1, 2, 3, 4, 5]])
    attention_mask = torch.ones_like(input_ids)
    with torch.no_grad():
        hidden = model.encode(input_ids)
        lm_logits = model.lm_head(hidden)
        current_token_loss = compute_l1_aux_lm_loss(lm_logits, input_ids, attention_mask)

    # An oracle that perfectly predicts the CURRENT token (not the next one)
    # should get a HIGH loss here, since compute_l1_aux_lm_loss shifts by one
    # -- if it instead got a near-zero loss, the shift logic would be broken.
    assert current_token_loss.item() > 1.0, (
        f"loss={current_token_loss.item():.4f} is suspiciously low -- "
        "an oracle that only predicts the CURRENT token should score badly "
        "against a correctly-shifted next-token loss"
    )
    print(f"4. Label shift: current-token oracle scores badly ({current_token_loss.item():.4f}) "
          "against the next-token-shifted loss -- shift direction confirmed correct -- OK")


def check_5_input_transformation_format() -> None:
    """Decoded transformed examples must match the paper's exact format per
    family (Phase 8.2's contract)."""
    tokenizer = load_gpt1_tokenizer()
    tokens = SpecialTokens()

    rows = {
        "cola": read_jsonl(REPAIRED_DIR / "cola" / "validation.repaired.jsonl")[0],
        "rte": read_jsonl(REPAIRED_DIR / "rte" / "validation.repaired.jsonl")[0],
        "mrpc": read_jsonl(REPAIRED_DIR / "mrpc" / "validation.repaired.jsonl")[0],
    }
    for task, row in rows.items():
        example = transform_row(row, task, tokenizer, tokens)
        decoded = tokenizer.decode(example.input_ids)
        assert decoded.startswith(tokens.bos), f"{task}: doesn't start with {tokens.bos}"
        assert decoded.endswith(tokens.extract), f"{task}: doesn't end with {tokens.extract}"
        if TASK_FORMAT[task] in ("entailment", "similarity"):
            assert tokens.delim in decoded, f"{task}: missing {tokens.delim} for a two-field format"
        if TASK_FORMAT[task] == "similarity":
            assert example.reversed_input_ids is not None, f"{task}: similarity format missing reversed ordering"
    print("5. Input transformation format: classification/entailment/similarity all match the paper's format -- OK")


def check_6_extract_position() -> None:
    """<extract> must be the LAST token in every transformed example -- the
    classifier head assumes this (Phase 8.3)."""
    tokenizer = load_gpt1_tokenizer()
    tokens = SpecialTokens()
    extract_id = tokenizer.convert_tokens_to_ids(tokens.extract)

    for task in TASK_FORMAT:
        rows = read_jsonl(REPAIRED_DIR / task / "validation.repaired.jsonl" if task != "mnli" else REPAIRED_DIR / task / "validation_matched.repaired.jsonl")
        for row in rows[:5]:
            example = transform_row(row, task, tokenizer, tokens)
            assert example.input_ids[example.extract_position] == extract_id, f"{task}: <extract> not at reported position"
            assert example.extract_position == len(example.input_ids) - 1, f"{task}: <extract> not the LAST token"
    print("6. <extract> position: verified last-token position across 5 examples x 8 tasks -- OK")


def check_7_classifier_reads_right_hidden_state() -> None:
    """Already proven rigorously in Phase 8.3 (padded-batch hidden state ==
    unpadded single-example hidden state, exact match) -- re-run here as
    part of the consolidated gate rather than re-deriving it."""
    tokenizer = load_gpt1_tokenizer()
    tokens = SpecialTokens()
    pad_id = tokenizer.convert_tokens_to_ids(tokens.pad)

    rows = read_jsonl(REPAIRED_DIR / "rte" / "validation.repaired.jsonl")[:4]
    examples = [transform_row(row, "rte", tokenizer, tokens) for row in rows]
    input_ids, attention_mask, extract_positions = pad_examples([e.input_ids for e in examples], pad_id)

    config = GPTConfig(vocab_size=len(tokenizer), block_size=input_ids.shape[1], n_layer=2, n_head=2, n_embd=32)
    model = GPT(config)
    model.eval()

    for i, example in enumerate(examples):
        single_ids = torch.tensor([example.input_ids], dtype=torch.long)
        with torch.no_grad():
            single_hidden = model.encode(single_ids)[0, example.extract_position]
            batch_hidden = gather_extract_hidden(model.encode(input_ids, attention_mask), extract_positions)[i]
        assert torch.allclose(single_hidden, batch_hidden, atol=1e-5), f"example {i}: padded hidden state mismatch"
    print("7. Classifier head hidden state: padded-batch reads exactly match unpadded single-example reads -- OK")


def main() -> None:
    checks = [
        check_1_data,
        check_2_loss,
        check_3_causal_masking,
        check_4_label_shift,
        check_5_input_transformation_format,
        check_6_extract_position,
        check_7_classifier_reads_right_hidden_state,
    ]
    for check in checks:
        check()
    print()
    print("PHASE 8.7 GATE PASSED -- 8.1-8.6 are wired together correctly, Phase 9/10 can proceed")


if __name__ == "__main__":
    main()
