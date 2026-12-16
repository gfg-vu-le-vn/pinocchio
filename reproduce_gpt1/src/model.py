"""Decoder-only Transformer for GPT-1 pretraining, adapted from the AIAYN
project's TinyGPT (reproduce_attention_is_all_you_need/src/model.py).

Difference from that version: AIAYN's forward() shifts labels internally and
masks padding with IGNORE_INDEX, because its examples are variable-length and
padded. GPT-1 pretraining chunks (see dataset.py) are fixed-length with no
padding and already pre-shifted (labels[i] is the token that follows
input_ids[i]), so loss here is a plain, unshifted cross-entropy -- no
internal shift, no ignore_index.

`attention_mask` support was added back in Phase 8.3: fine-tuning (Phase
8.2's transformed GLUE examples) needs padded, variable-length batches, so
padding positions must be excluded from attention. It's optional and unused
by Phase 6/7's pretraining calls, which pass fixed-length, unpadded chunks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 256
    dropout: float = 0.1
    bias: bool = False

    def __post_init__(self) -> None:
        if self.vocab_size <= 0 or self.block_size <= 0:
            raise ValueError("vocab_size and block_size must be positive")
        if self.n_layer <= 0 or self.n_head <= 0 or self.n_embd <= 0:
            raise ValueError("n_layer, n_head, and n_embd must be positive")
        if self.n_embd % self.n_head:
            raise ValueError("n_embd must be divisible by n_head")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


@dataclass
class CausalLMOutput:
    logits: Tensor
    loss: Tensor | None = None


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(config.block_size, config.block_size, dtype=torch.bool)),
            persistent=False,
        )

    def forward(self, x: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        batch_size, sequence_length, embedding_dim = x.shape
        if sequence_length > self.causal_mask.shape[0]:
            raise ValueError("sequence length exceeds the configured block_size")

        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(batch_size, sequence_length, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, sequence_length, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, sequence_length, self.n_head, self.head_dim).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        allowed = self.causal_mask[:sequence_length, :sequence_length].view(1, 1, sequence_length, sequence_length)
        if attention_mask is not None:
            # Padding may neither receive nor contribute attention.
            allowed = allowed & attention_mask[:, None, None, :].bool()
        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
        weights = F.softmax(scores, dim=-1)
        weights = self.attn_dropout(weights)
        y = weights @ v
        y = y.transpose(1, 2).contiguous().view(batch_size, sequence_length, embedding_dim)
        return self.resid_dropout(self.proj(y))


class MLP(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.dropout(self.proj(F.gelu(self.fc(x))))


class TransformerBlock(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        x = x + self.attn(self.ln_1(x), attention_mask)
        return x + self.mlp(self.ln_2(x))


class GPT(nn.Module):
    """Decoder-only Transformer, plain causal LM loss, no padding/masking."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = nn.Embedding(config.block_size, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(TransformerBlock(config) for _ in range(config.n_layer))
        self.ln_f = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        self.apply(self._init_weights)
        self.lm_head.weight = self.token_embedding.weight

    @property
    def num_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def encode(self, input_ids: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        """Final, layer-normed hidden states (batch, seq, n_embd) -- shared by
        `forward` (feeds `lm_head`) and the Phase 8.3 classifier head (reads
        the `<extract>` token's position out of this same tensor).
        """
        _validate_input_ids(input_ids, self.config)
        _, sequence_length = input_ids.shape
        if attention_mask is not None and attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask must have the same shape as input_ids")

        positions = torch.arange(sequence_length, device=input_ids.device)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)[None, :, :]
        x = self.dropout(x)
        for block in self.blocks:
            x = block(x, attention_mask)
        return self.ln_f(x)

    def forward(
        self, input_ids: Tensor, labels: Tensor | None = None, attention_mask: Tensor | None = None
    ) -> CausalLMOutput:
        if labels is not None and labels.shape != input_ids.shape:
            raise ValueError("labels must have the same shape as input_ids")

        hidden_states = self.encode(input_ids, attention_mask)
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.reshape(-1, self.config.vocab_size), labels.reshape(-1))
        return CausalLMOutput(logits=logits, loss=loss)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)


def extend_block_size(model: "GPT", new_block_size: int) -> "GPT":
    """Grow a pretrained model's context length by resizing `position_embedding`.

    Needed because GLUE fine-tuning examples (Phase 8.2's transformed
    sequences) can exceed the Loop 1 pretrained checkpoint's block_size=128
    -- RTE alone has 12% of its training examples over 128 tokens. Every
    parameter except `position_embedding.weight` transfers unchanged; the
    original block_size's position rows are copied over so pretrained
    knowledge of positions 0..block_size-1 is fully preserved, and the new
    positions beyond that get the fresh model's random N(0, 0.02) init
    (matching the paper's own init scheme) since pretraining never saw them.
    """
    if new_block_size < model.config.block_size:
        raise ValueError("extend_block_size cannot shrink block_size")
    if new_block_size == model.config.block_size:
        return model

    new_config = GPTConfig(
        vocab_size=model.config.vocab_size,
        block_size=new_block_size,
        n_layer=model.config.n_layer,
        n_head=model.config.n_head,
        n_embd=model.config.n_embd,
        dropout=model.config.dropout,
        bias=model.config.bias,
    )
    new_model = GPT(new_config)

    old_state = model.state_dict()
    new_state = new_model.state_dict()
    for key, value in old_state.items():
        if key == "position_embedding.weight":
            continue  # keep new_model's random init for the newly added rows
        new_state[key] = value
    new_model.load_state_dict(new_state)

    with torch.no_grad():
        old_block_size = model.config.block_size
        new_model.position_embedding.weight[:old_block_size] = model.position_embedding.weight

    return new_model


def _validate_input_ids(input_ids: Tensor, config: GPTConfig) -> None:
    if input_ids.ndim != 2:
        raise ValueError("input_ids must have shape (batch, sequence)")
    if input_ids.shape[1] > config.block_size:
        raise ValueError("sequence length exceeds the configured block_size")
    if input_ids.dtype != torch.long:
        raise ValueError("input_ids must be a torch.long tensor")
    if input_ids.numel() and (input_ids.min() < 0 or input_ids.max() >= config.vocab_size):
        raise ValueError("input_ids contain ids outside the configured vocabulary")
