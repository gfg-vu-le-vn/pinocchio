# Phase 8.10: Auxiliary LM Loss Ablation

Pretrained Phase 7 checkpoint, fixed three-epoch schedule, and strict leakage-free validation.

| Task | Metric | λ = 0.5 | λ = 0 | Δ (0 − 0.5) |
|---|---|---:|---:|---:|
| RTE | accuracy | 0.5665 | 0.5087 | -0.0578 |
| MNLI | accuracy | 0.6511 | 0.6313 | -0.0198 |
