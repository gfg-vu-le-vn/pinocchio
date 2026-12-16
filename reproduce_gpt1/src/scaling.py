"""Explicit, reproducible configurations for the project's outer scaling loops."""

from __future__ import annotations

from dataclasses import dataclass

from model import GPTConfig


@dataclass(frozen=True)
class LoopConfig:
    name: str
    n_layer: int
    n_head: int
    n_embd: int
    pretrain_tokens: int | None
    glue_train_examples: int

    def model_config(self, vocab_size: int, block_size: int = 128, dropout: float = 0.1) -> GPTConfig:
        return GPTConfig(vocab_size, block_size, self.n_layer, self.n_head, self.n_embd, dropout)


# The completed full-data Loop 2 is the controlled model-size comparison.
LOOP_2 = LoopConfig("loop2_medium_wikitext2", 6, 6, 384, 2_363_642, 0)
# Kept solely for the earlier 50k-token/200-example diagnostic experiment.
LOOP_2_TINY = LoopConfig("loop2_medium_tiny", 6, 6, 384, 50_000, 200)
# Loop 3 holds the medium model and full GLUE protocol fixed, increasing only
# the pretraining corpus to a deterministic 20M-token WikiText-103 subset.
LOOP_3 = LoopConfig("loop3_medium_wikitext103", 6, 6, 384, 20_000_000, 0)
# Loop 4 holds Loop 3's corpus and downstream protocol fixed, increasing only
# model capacity from medium (6x6x384) to large (8x8x512).
LOOP_4 = LoopConfig("loop4_large_wikitext103", 8, 8, 512, 20_000_000, 0)
# Loop 4.5 holds Loop 4's model and downstream protocol fixed and consumes the
# full repaired BookCorpus stream. `None` means no token-budget truncation;
# the exact retained count is recorded by data preparation.
LOOP_4_5 = LoopConfig("loop4_5_large_bookcorpus", 8, 8, 512, None, 0)
# Loop 5 reuses Loop 4.5's repaired corpus and full downstream protocol while
# moving to the paper-like 12x12x768 model and its 512-token context.
LOOP_5 = LoopConfig("loop5_real_bookcorpus", 12, 12, 768, None, 0)
