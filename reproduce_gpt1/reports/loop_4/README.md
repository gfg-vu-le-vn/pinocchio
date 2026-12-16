# Loop 4 Closure Report

Leading word: **model scaling**. Loop 4 reuses Loop 3's exact repaired
20,000,000-token WikiText-103 stream and full-GLUE protocol while increasing
the transformer from medium (6 layers, 6 heads, width 384) to large
(8 layers, 8 heads, width 512). Fine-tuning subprocesses use seed 0.

## Execution record

- Data: unchanged from Loop 3. The training stream excludes exact normalized
  validation-text matches; see `../loop_3_data.md`.
- Model/loss gate: passed. Initial loss was 10.9147 versus
  `log(vocab_size)=10.8250`; one fixed batch reached loss 0.000533.
- Pretraining: the 50,973,696-parameter model trained on 155,038
  non-overlapping 128-token chunks. The selected checkpoint is step 16,500;
  early stopping ended training at step 18,001 after three non-improving
  evaluations.
- Independent checkpoint reload: validation perplexity is 52.3696 for the
  selected checkpoint and 52.8736 for the final checkpoint. Both reload with
  the intended 8×8×512 architecture.
- Fine-tuning: all 16 entries in `finetune/summary.json` exited with code 0,
  seed 0, exactly three epochs, and a completed optimizer schedule. Metrics
  use each task's strict leakage-free validation split.

## Scratch versus pretrained

`Delta` is the final third-epoch pretrained metric minus the matched seeded
large-model scratch metric.

| Task | Metric | Scratch | Pretrained | Delta |
|---|---|---:|---:|---:|
| CoLA | MCC | 0.0439 | 0.1035 | +0.0596 |
| SST-2 | accuracy | 0.8005 | 0.8624 | +0.0619 |
| RTE | accuracy | 0.4740 | 0.5665 | +0.0925 |
| QNLI | accuracy | 0.6362 | 0.8014 | +0.1652 |
| MNLI | accuracy | 0.6280 | 0.7253 | +0.0973 |
| MRPC | F1 | 0.6364 | 0.7971 | +0.1607 |
| QQP | F1 | 0.6476 | 0.7037 | +0.0562 |
| STS-B | Pearson | 0.0688 | 0.1823 | +0.1135 |

## Behavioral interpretation

Pretraining improves all eight tasks in this seed. The largest gains occur on
QNLI and MRPC, while even CoLA and RTE—tasks that regressed in Loop 3—move
away from their weak scratch floors. This is consistent with a **capacity
threshold**: the larger residual stream can retain more broadly reusable
features from the same token budget, rather than forcing language modeling
and task-sensitive distinctions into a narrower representation.

The pretraining evidence is the cleanest model-scale result. On the exact same
corpus, validation perplexity falls from Loop 3's 56.4633 to 52.3696, a
4.0937-point or 7.25% reduction. The downstream pattern is also stronger than
Loop 3's six gains and two regressions, but it is not a variance estimate.
Loop 3's fine-tuning subprocesses were not explicitly seeded, and Loop 4 has
only one seed, so cross-loop task-metric differences cannot isolate model size
from initialization noise with confidence.

## Memory exception

QQP's symmetric input transformation encodes both sentence orders. A physical
batch of 32 retained enough activation state to exceed the 11 GiB GPU during
backward, including after enabling expandable allocator segments. QQP was
therefore trained as two 16-example microbatches per optimizer update.

The effective batch remains 32, as do the shuffled batches, 34,074 optimizer
steps, learning-rate schedule, and three epochs. Task loss is weighted by
microbatch example count; auxiliary LM loss is weighted by real target-token
count, making their accumulated gradient equal to the full-batch mean apart
from dropout-mask layout. Both scratch and pretrained QQP use this same path.

## Decision

**Pass and close Loop 4.** The large checkpoint improves pretraining
perplexity on the fixed corpus and beats the matched large scratch model on
all eight downstream tasks. This is a strong single-seed result, not proof of
uniform expected improvement across seeds.

Loop 4.5 should hold the large architecture and full-GLUE protocol fixed while
changing only the pretraining corpus to the available BooksCorpus-like tier.
Before downloading or preparing that larger corpus, verify that
`/media/vule/data/pinocchio` is mounted and writable.
