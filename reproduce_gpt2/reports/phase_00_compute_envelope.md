# Phase 0 — Local compute envelope

Measured 2026-09-21 with `src/capacity_probe.py`. Real forward + backward +
optimizer steps on random tokens, 3 warmup + 5 timed steps per row. Not
estimates.

Hardware: NVIDIA RTX 2080 Ti, 11264 MiB total / 10.56 GiB usable, sm_75 (Turing),
68 SMs, driver 580.178.04. Host: 62 GB RAM. torch 2.11.0+cu126.

All rows: `block_size=1024`, vocab 50257, tied input/output embeddings,
`F.scaled_dot_product_attention(is_causal=True)`.
Rows below the divider used `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

| Config | Params | batch | ckpt | amp | optim | Peak GiB | State GiB | s/step | tok/s |
|---|---:|---:|---|---|---|---:|---:|---:|---:|
| 117M-like | 124.4M | 1 | no | fp16 | AdamW | 2.47 | 1.41 | 0.0515 | 19,886 |
| 117M-like | 124.4M | 1 | yes | fp16 | AdamW | 2.07 | 1.41 | 0.0562 | 18,206 |
| medium-like | 354.8M | 1 | no | fp16 | AdamW | 5.97 | 3.98 | 0.1108 | 9,245 |
| medium-like | 354.8M | 1 | yes | fp16 | AdamW | 5.50 | 3.98 | 0.1286 | 7,964 |
| medium-like | 354.8M | 2 | yes | fp16 | AdamW | 5.61 | 3.98 | 0.2061 | 9,939 |
| medium-like | 354.8M | 4 | yes | fp16 | AdamW | 6.58 | 3.98 | 0.3591 | 11,405 |
| medium-like | 354.8M | 4 | no | fp16 | AdamW | **OOM** at 9.58 | | | |
| medium-like | 354.8M | 8 | yes | fp16 | AdamW | **OOM** at 8.51 | | | |
| 762M | 774.0M | 1 | no | fp16 | AdamW | **OOM** at 9.25 | | | |
| 762M | 774.0M | 1 | yes | fp16 | AdamW | **OOM** at 9.03 | | | |
| 762M | 774.0M | 1 | yes | fp16 | SGD+mom | **OOM** at 8.88 | | | |
| 762M | 774.0M | 1 | yes | fp16 | Adafactor | 6.13 | 2.98 | 0.3705 | 2,764 |
| 762M | 774.0M | 2 | yes | fp16 | Adafactor | 6.11 | 2.98 | 0.5344 | 3,832 |
| 762M | 774.0M | 4 | yes | fp16 | Adafactor | 6.69 | 2.98 | 0.8397 | 4,878 |
| 762M | 774.0M | 8 | yes | fp16 | Adafactor | **OOM** at 8.94 | | | |
| --- | | | | | | | | | |
| 117M-like | 124.4M | 8 | no | fp16 | AdamW | 8.04 | 1.41 | 0.2314 | **35,400** |
| 117M-like | 124.4M | 12 | yes | fp16 | AdamW | 7.71 | 1.41 | 0.3866 | 31,784 |
| medium-like | 354.8M | 6 | yes | fp16 | AdamW | 7.55 | 3.98 | 0.5120 | **12,001** |
| 762M | 774.0M | 6 | yes | fp16 | Adafactor | 7.74 | 2.91 | 1.1535 | 5,326 |
| 1.542B | 1.56B | 1 | yes | fp16 | Adafactor | **OOM** at 9.60 | | | |

## Precision comparison (medium-like, batch 2, checkpointing, AdamW)

| amp | Peak GiB | s/step | tok/s |
|---|---:|---:|---:|
| fp16 | 5.61 | 0.2104 | 9,736 |
| fp32 (off) | 5.69 | 0.5705 | 3,590 |
| bf16 | 5.84 | 0.9950 | 2,058 |

`torch.cuda.is_bf16_supported()` returns `True` on this card, which is
misleading: Turing has no bf16 tensor cores, so PyTorch emulates bf16 and it
runs **4.7x slower than fp16 and 1.7x slower than fp32**. Every run here uses
fp16 autocast with a `GradScaler`; loss-scale overflow events must be logged.

## Why "State GiB" matters more than peak

"State GiB" is the memory still resident after a completed optimizer step:
parameters plus optimizer state, with activations and gradients released. It is
the floor the card must clear before a single token is processed.

AdamW holds 16 bytes per parameter (fp32 weights 4 + gradients 4 + two moments
8). At 774M parameters that floor is 12.4 GB, above this card, which is why the
762M rows OOM regardless of batch size or gradient checkpointing. Adafactor
replaces the full second-moment matrix with row and column factors, dropping the
floor to about 8 bytes per parameter and letting 762M run.

At 1.56B parameters, fp32 weights plus gradients alone are 12.4 GB, so no
optimizer choice rescues it. 1.542B is out of scope without CPU offload.

## Correction (2026-09-22): what this report does and does not measure

Loop 1 OOMed at a batch this report had approved, so the gap was investigated
rather than worked around. Two findings, both measured:

**The evaluation pass costs nothing extra.** The suspicion was that `evaluate()`
runs a forward pass on top of resident training allocations and that measuring
training steps alone understated the peak. Measured with `--with-eval` at the
tiny tier, ctx 1024:

| batch | train-only peak | with eval | eval overhead |
|---:|---:|---:|---:|
| 8 | 6.36 GiB | 6.36 GiB | **0.00 GiB** |
| 10 | 7.62 GiB | 7.62 GiB | **0.00 GiB** |
| 12 | 8.87 GiB | 8.87 GiB | **0.00 GiB** |

Backward already allocates more than an inference forward needs, so the peak is
set during training and the eval pass fits inside it. The hypothesis was wrong.

**The real cause was allocator fragmentation.** The failing run did not set
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, which every measurement in
this report *did* set. Its OOM reported 1.60 GiB "reserved but unallocated" --
memory held by the caching allocator in blocks too small to satisfy a 2.30 GiB
request. Every number here is therefore conditional on that environment
variable, and a run without it has roughly 1.5 GiB less usable memory.

**A real training loop still costs more than the probe.** Loop 1 peaked at
7.53 GiB at batch 8 where the probe measures 6.36 GiB -- about 1.2 GiB for
gradient-norm clipping temporaries, the GradScaler, and the host-to-device
batch tensors. Size runs from the probe with headroom, not at its limit.

## Decision

Loop 7 uses the **medium-like 345M** tier and keeps AdamW, so the only variable
that changes across the 117M-like -> medium-like rungs is capacity. 762M is
excluded: reaching it requires switching optimizer, which would confound the
Phase 18 scaling claim with an optimizer change.
