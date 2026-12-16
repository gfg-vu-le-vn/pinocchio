# Loop 2 Fine-Tuning Results

Medium model (6 layers, 6 heads, width 384), 200 deterministic train examples
per task, fixed three-epoch schedule, and strict leakage-free validation.

| Task | Metric | Scratch | Pretrained | Delta |
|---|---|---:|---:|---:|
| CoLA | MCC | 0.0000 | 0.0000 | +0.0000 |
| SST-2 | accuracy | 0.4908 | 0.5103 | +0.0195 |
| RTE | accuracy | 0.4740 | 0.5087 | +0.0347 |
| QNLI | accuracy | 0.5229 | 0.5004 | -0.0226 |
| MNLI | accuracy | 0.3314 | 0.3215 | -0.0099 |
| MRPC | F1 | 0.8195 | 0.8195 | +0.0000 |
| QQP | F1 | 0.2553 | 0.3022 | +0.0469 |
| STS-B | Pearson | -0.0244 | 0.0445 | +0.0689 |
