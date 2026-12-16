"""Phase 5 -- GPT-2 decoder-only Transformer.

Every choice below is stated explicitly rather than inherited from a library,
because a silently-different default is indistinguishable from a bug once the
loss curve is the only thing you look at.

What GPT-2 changed from GPT-1 / the original Transformer decoder (paper §2.3):

  - **Pre-layer normalization.** LayerNorm moved to the *input* of each
    sub-block. The residual stream then carries an unnormalized path from
    embedding to output, so gradients reach early layers without passing
    through a normalizer at every step. This is what makes deep stacks trainable
    without a warmup-heavy schedule.
  - **A final LayerNorm after the last block**, because with pre-LN the stream
    leaving the last block has never been normalized.
  - **Residual-path initialization scaled by depth**: weights on the projections
    that write *into* the residual stream are scaled by 1/sqrt(2 * n_layer). Each
    block adds two contributions (attention and MLP), so without this the
    variance of the residual stream grows linearly with depth and the last
    blocks see inputs the first blocks never did.

The block computes, per the README:

    a = x + causal_attention(layer_norm(x))
    y = a + mlp(layer_norm(a))
    logits = language_model_head(final_layer_norm(y))

**Weight tying**: input embedding and output head SHARE one matrix. GPT-2 ties
them. Stated, not inherited: at n_embd 256 the embedding is 12.9M of the
model's ~16M parameters, so tying is not a detail -- it is most of the model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class GPTConfig:
    vocab_size: int = 50257
    block_size: int = 1024
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 1024
    dropout: float = 0.0
    bias: bool = True          # GPT-2 uses biases in Linear and LayerNorm
    tie_embeddings: bool = True


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head, self.n_embd = cfg.n_head, cfg.n_embd
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.attn_dropout_p = cfg.dropout
        self.resid_dropout = nn.Dropout(cfg.dropout)
        # Explicit mask buffer: used by the fallback path and, more importantly,
        # by the Phase 6 gate that inspects attention probabilities directly.
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(cfg.block_size, cfg.block_size)).view(
                1, 1, cfg.block_size, cfg.block_size),
            persistent=False,
        )

    def forward(self, x: torch.Tensor, need_weights: bool = False):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
                   for t in (q, k, v))

        if need_weights:
            # Explicit path so Phase 6 can assert that probability mass above
            # the diagonal is exactly zero, not merely small.
            att = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1))
            att = att.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float("-inf"))
            att = F.softmax(att, dim=-1)
            y = att @ v
        else:
            att = None
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=True,
                dropout_p=self.attn_dropout_p if self.training else 0.0)

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y)), att


class MLP(nn.Module):
    """4x hidden size with GELU, as in the paper."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=cfg.bias)
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.dropout(self.c_proj(F.gelu(self.c_fc(x), approximate="tanh")))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.mlp = MLP(cfg)

    def forward(self, x, need_weights: bool = False):
        a, att = self.attn(self.ln_1(x), need_weights=need_weights)
        x = x + a
        x = x + self.mlp(self.ln_2(x))
        return x, att


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.config = cfg
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(cfg.vocab_size, cfg.n_embd),
            wpe=nn.Embedding(cfg.block_size, cfg.n_embd),
            drop=nn.Dropout(cfg.dropout),
            h=nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer)),
            ln_f=nn.LayerNorm(cfg.n_embd, bias=cfg.bias),
        ))
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.transformer.wte.weight

        # Runtime option, deliberately NOT part of GPTConfig: it changes memory
        # use, not the function the model computes, so checkpoints stay
        # interchangeable whether or not it was on during training.
        self.grad_checkpoint = False
        self.apply(self._init_weights)
        # Depth-scaled init on the two projections that write into the residual
        # stream. Applied AFTER the generic init so it overrides it.
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.transformer.wpe.weight.numel()
            if not self.config.tie_embeddings:
                n -= self.transformer.wte.weight.numel()
        return n

    def forward(self, idx, targets=None, need_weights: bool = False):
        B, T = idx.shape
        assert T <= self.config.block_size, f"sequence {T} exceeds block_size {self.config.block_size}"
        pos = torch.arange(T, device=idx.device)
        x = self.transformer.drop(self.transformer.wte(idx) + self.transformer.wpe(pos))

        attentions = []
        for block in self.transformer.h:
            if self.grad_checkpoint and self.training and not need_weights:
                # Recompute this block's activations during backward instead of
                # storing them: trades ~30% more compute for activation memory
                # that no longer grows with depth. sweepC (24 layers) OOMed at
                # step 0 without it.
                x, att = checkpoint(block, x, use_reentrant=False)
            else:
                x, att = block(x, need_weights=need_weights)
            if need_weights:
                attentions.append(att)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1))
        return (logits, loss, attentions) if need_weights else (logits, loss)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int, temperature: float = 1.0,
                 top_k: int | None = None, generator: torch.Generator | None = None):
        """Greedy when temperature == 0, else top-k sampling. The generator is an
        explicit argument so Phase 6's reproducibility gate does not depend on
        global RNG state."""
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            if temperature == 0.0:
                nxt = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = float("-inf")
                probs = F.softmax(logits, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1, generator=generator)
            idx = torch.cat((idx, nxt), dim=1)
        return idx
