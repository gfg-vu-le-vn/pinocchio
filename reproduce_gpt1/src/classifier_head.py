"""Phase 8.3: linear classifier head on top of the `<extract>` token's final
hidden state (paper Eq. 3: P(y|x1,...,xm) = softmax(h_l^m @ Wy)).

Depends on Phase 8.2's transformed examples for `extract_position`, and on
model.py's `encode()` (added in this same phase) for the hidden states to
read from. Batches here are padded/variable-length -- unlike pretraining's
fixed-size chunks -- so this also exercises the `attention_mask` support
just added back to `GPT`.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class ClassifierHead(nn.Module):
    """Wy in the paper: n_embd -> num_labels. num_labels=1 for STS-B's
    regression score (see Phase 8.4/README note: STS-B replaces this with a
    scalar regression head, not classification, for that task only)."""

    def __init__(self, n_embd: int, num_labels: int) -> None:
        super().__init__()
        self.dropout = nn.Dropout(0.1)  # paper: "we add dropout to the classifier with a rate of 0.1"
        self.proj = nn.Linear(n_embd, num_labels)
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.proj.bias)

    def forward(self, extract_hidden: Tensor) -> Tensor:
        return self.proj(self.dropout(extract_hidden))


def gather_extract_hidden(hidden_states: Tensor, extract_positions: Tensor) -> Tensor:
    """hidden_states: (batch, seq, n_embd). extract_positions: (batch,) --
    each example's own `<extract>` index (batches are padded to different
    lengths per-batch, so this can't just be `hidden_states[:, -1, :]`).
    Returns (batch, n_embd).
    """
    batch_size, _, n_embd = hidden_states.shape
    index = extract_positions.view(batch_size, 1, 1).expand(batch_size, 1, n_embd)
    return hidden_states.gather(1, index).squeeze(1)


def classify(model, head: ClassifierHead, input_ids: Tensor, attention_mask: Tensor, extract_positions: Tensor) -> Tensor:
    """Single-sequence classification/entailment path. For similarity tasks'
    reversed-order summing, call this twice (forward + reversed input_ids)
    and add the two returned logit tensors before computing the loss --
    matches the paper's "processed independently... added element-wise
    before being fed into the linear output layer" (Section 3.3), except we
    sum post-head logits rather than pre-head hidden states, which is
    equivalent since the head is linear: Wy(a) + Wy(b) == Wy(a + b).
    """
    hidden_states = model.encode(input_ids, attention_mask)
    extract_hidden = gather_extract_hidden(hidden_states, extract_positions)
    return head(extract_hidden)


def pad_examples(sequences: list[tuple[int, ...]], pad_token_id: int) -> tuple[Tensor, Tensor, Tensor]:
    """Right-pad a batch of variable-length token-id sequences.
    Returns (input_ids, attention_mask, extract_positions) -- extract
    position is each sequence's own last real (pre-padding) token index,
    since Phase 8.2 always places `<extract>` last.
    """
    max_length = max(len(seq) for seq in sequences)
    batch_size = len(sequences)
    input_ids = torch.full((batch_size, max_length), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_length), dtype=torch.long)
    extract_positions = torch.zeros(batch_size, dtype=torch.long)

    for i, seq in enumerate(sequences):
        length = len(seq)
        input_ids[i, :length] = torch.tensor(seq, dtype=torch.long)
        attention_mask[i, :length] = 1
        extract_positions[i] = length - 1

    return input_ids, attention_mask, extract_positions


def main() -> None:
    from pathlib import Path

    from finetune_dataset import TASK_FIELDS, TASK_FORMAT, transform_row
    from glue_filter import read_jsonl
    from model import GPT, GPTConfig
    from tokenizer import SpecialTokens, load_gpt1_tokenizer

    torch.manual_seed(0)
    tokenizer = load_gpt1_tokenizer()
    tokens = SpecialTokens()
    pad_id = tokenizer.convert_tokens_to_ids(tokens.pad)

    repaired_dir = Path(__file__).resolve().parent.parent / "data" / "repaired" / "glue"
    rows = read_jsonl(repaired_dir / "rte" / "validation.repaired.jsonl")[:4]

    examples = [transform_row(row, "rte", tokenizer, tokens) for row in rows]
    input_ids, attention_mask, extract_positions = pad_examples([e.input_ids for e in examples], pad_id)
    print(f"batch input_ids shape: {tuple(input_ids.shape)} (padded to longest example)")
    print(f"extract_positions: {extract_positions.tolist()}")
    print(f"attention_mask row 0 (1=real, 0=pad): {attention_mask[0].tolist()}")
    print()

    config = GPTConfig(vocab_size=len(tokenizer), block_size=input_ids.shape[1], n_layer=4, n_head=4, n_embd=256)
    model = GPT(config)
    model.eval()
    head = ClassifierHead(n_embd=config.n_embd, num_labels=2)  # RTE: entailment / not_entailment

    with torch.no_grad():
        logits = classify(model, head, input_ids, attention_mask, extract_positions)
    print(f"classifier logits shape: {tuple(logits.shape)} (batch, num_labels)")
    print(f"logits: {logits}")

    # Sanity check: the hidden state actually read is the real <extract>
    # token's, not a padding position -- verify against a per-example,
    # unpadded (no attention_mask needed) forward pass.
    for i, example in enumerate(examples):
        single_ids = torch.tensor([example.input_ids], dtype=torch.long)
        single_hidden = model.encode(single_ids)[0, example.extract_position]
        batch_hidden = gather_extract_hidden(model.encode(input_ids, attention_mask), extract_positions)[i]
        matches = torch.allclose(single_hidden, batch_hidden, atol=1e-5)
        print(f"example[{i}]: padded-batch hidden state matches unpadded single-example hidden state: {matches}")


if __name__ == "__main__":
    main()
