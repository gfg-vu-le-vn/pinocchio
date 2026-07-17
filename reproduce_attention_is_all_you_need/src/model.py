"""A small, inspectable decoder-only Transformer for Phase 6.

The model accepts the ``input_ids``, ``labels``, and ``attention_mask`` fields
emitted by :mod:`dataset`.  Labels use ``-100`` for source/padding tokens; the
loss is shifted internally so each position predicts its next token.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from reproduce_attention_is_all_you_need.src.training_format import IGNORE_INDEX


@dataclass(frozen=True)
class TinyGPTConfig:
    """Hyperparameters for the intentionally small GPT-like model."""

    vocab_size: int
    block_size: int = 128
    n_layer: int = 2
    n_head: int = 2
    n_embd: int = 128
    dropout: float = 0.0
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
    """Logits and, when labels are supplied, the scalar causal-LM loss."""

    logits: Tensor
    loss: Tensor | None = None


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention with an explicit causal mask."""

    def __init__(self, config: TinyGPTConfig) -> None:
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
        allowed = self.causal_mask[:sequence_length, :sequence_length].view(
            1, 1, sequence_length, sequence_length
        )
        if attention_mask is not None:
            _validate_attention_mask(attention_mask, batch_size, sequence_length)
            # Padding may neither receive nor contribute attention.
            allowed = allowed & attention_mask[:, None, None, :].bool()

        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
        weights = F.softmax(scores, dim=-1)
        weights = self.attn_dropout(weights)
        y = weights @ v
        y = y.transpose(1, 2).contiguous().view(batch_size, sequence_length, embedding_dim)
        return self.resid_dropout(self.proj(y))


class MLP(nn.Module):
    def __init__(self, config: TinyGPTConfig) -> None:
        super().__init__()
        self.fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.dropout(self.proj(F.gelu(self.fc(x))))


class TransformerBlock(nn.Module):
    def __init__(self, config: TinyGPTConfig) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        x = x + self.attn(self.ln_1(x), attention_mask)
        return x + self.mlp(self.ln_2(x))


class TinyGPT(nn.Module):
    """A decoder-only Transformer suitable for the Phase 6 sanity runs."""

    def __init__(self, config: TinyGPTConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = nn.Embedding(config.block_size, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(TransformerBlock(config) for _ in range(config.n_layer))
        self.ln_f = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        self.apply(self._init_weights)
        # Tying keeps the tiny model smaller and matches standard GPT practice.
        self.lm_head.weight = self.token_embedding.weight

    @property
    def num_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def forward(
        self,
        input_ids: Tensor,
        labels: Tensor | None = None,
        attention_mask: Tensor | None = None,
    ) -> CausalLMOutput:
        _validate_input_ids(input_ids, self.config)
        batch_size, sequence_length = input_ids.shape
        if labels is not None and labels.shape != input_ids.shape:
            raise ValueError("labels must have the same shape as input_ids")
        if attention_mask is not None:
            _validate_attention_mask(attention_mask, batch_size, sequence_length)

        positions = torch.arange(sequence_length, device=input_ids.device)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)[None, :, :]
        x = self.dropout(x)
        for block in self.blocks:
            x = block(x, attention_mask)
        logits = self.lm_head(self.ln_f(x))

        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, self.config.vocab_size),
                labels[:, 1:].reshape(-1),
                ignore_index=IGNORE_INDEX,
            )
        return CausalLMOutput(logits=logits, loss=loss)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)


def _validate_input_ids(input_ids: Tensor, config: TinyGPTConfig) -> None:
    if input_ids.ndim != 2:
        raise ValueError("input_ids must have shape (batch, sequence)")
    if input_ids.shape[1] > config.block_size:
        raise ValueError("sequence length exceeds the configured block_size")
    if input_ids.dtype != torch.long:
        raise ValueError("input_ids must be a torch.long tensor")
    if input_ids.numel() and (input_ids.min() < 0 or input_ids.max() >= config.vocab_size):
        raise ValueError("input_ids contain ids outside the configured vocabulary")


def _validate_attention_mask(mask: Tensor, batch_size: int, sequence_length: int) -> None:
    if mask.shape != (batch_size, sequence_length):
        raise ValueError("attention_mask must have the same shape as input_ids")
    if not torch.all((mask == 0) | (mask == 1)):
        raise ValueError("attention_mask must contain only 0/1 values")
