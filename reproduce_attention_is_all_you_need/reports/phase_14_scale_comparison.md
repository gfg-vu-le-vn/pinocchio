# Phase 14: Scale comparison

Leading word: capacity.

All three models used the same 99,905-pair Tatoeba artifact and deterministic
89,914 / 4,995 / 4,996 split. The continuation runs resume the 10k best model
weights with a conservative fresh-optimizer learning-rate schedule.

| Model | Parameters | Test loss (10k) | Test loss (50k continuation) | Test accuracy (10k) | Test accuracy (50k continuation) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Small | 16,047,872 | 1.522189 | 1.377093 | 69.44% | 72.28% |
| Medium | 29,971,584 | 1.279265 | 1.168059 | 73.90% | 76.58% |
| Large | 50,974,208 | 1.188978 | 1.127306 | 75.54% | 77.46% |

## Result

Large is best at both budgets. More training improves every size, with test
loss reductions of `0.145096` (small), `0.111206` (medium), and `0.061672`
(large). Large early-stopped after step 33,000, selecting its step-29,000
checkpoint; medium's best checkpoint is at step 49,000 and small's at step
50,000.
