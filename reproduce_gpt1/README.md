# GPT-1 — Improving Language Understanding by Generative Pre-Training

Second milestone in the roadmap (see repo root `README.md`). Builds directly
on `reproduce_attention_is_all_you_need`: same Karpathy-style "become one
with the data, verify every stage, overfit before scaling" process, applied
to a **decoder-only Transformer** trained with **unsupervised pretraining
followed by supervised fine-tuning**.

Paper: `paper/gpt1.pdf` (downloaded from
`https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf`).

---

## 0. Success Definition

Not SOTA on any GLUE-style benchmark. First success is:

- Pretraining data loop works (raw text → tokenized chunks → next-token batches)
- Decoder-only Transformer trained with plain causal LM loss, loss decreases
- Tiny batch can overfit
- Pretrained model can be fine-tuned on a small supervised task (e.g. a
  classification or NLI-style dataset) using the paper's input transformation
  (delimiter/extractor tokens, task-specific input format)
- Fine-tuned model beats a dumb baseline on held-out data

Final milestone:

```text
Pretrain a small decoder-only Transformer on a modest text corpus, then
fine-tune it on one downstream classification task, and show the fine-tuned
model outperforms training that same architecture from scratch on the task
alone.
```

---

## 0.5 Global Scaling Loops

Every phase below (1 through 18) gets run once per loop, in order, at that
loop's fixed (model tier, dataset tier). This is a **separate mechanism** from
each GLUE phase's own internal tiny-slice/medium-slice ladder — that inner
ladder still runs *inside* whichever loop is currently active; the outer loop
controls how big "tiny slice" and "medium slice" actually are.

The official scaling plan changes one factor at a time whenever possible.
All official loops use each task's **full repaired GLUE training set** and
the same strict leakage-free validation split. Only pretraining-corpus scale
varies across data-scale loops:

| Loop | Model tier | Pretraining data | GLUE train data |
|---|---|---|---|
| 1 (completed) | small | full WikiText-2, ~2.36M tokens | full repaired train set for every task |
| 2 (completed diagnostic) | medium | 50,000-token WikiText-2 slice | deterministic 200-row train slice/task |
| 2-R (completed) | medium | same full WikiText-2 stream as Loop 1 | same full repaired train sets as Loop 1 |
| 3 (completed) | medium | 20M-token WikiText-103 subset | full repaired train set for every task |
| 4 (completed) | large | same Loop 3 corpus | full repaired train set for every task |
| 4.5 (completed) | large | repaired BooksCorpus-like corpus, 724.4M one-pass training tokens | full repaired train set for every task |
| 5 (completed) | real | **same BooksCorpus-like corpus as Loop 4.5** | full repaired train set for every task |

We stop at the **real** dataset tier — no "large" dataset tier. The goal is
reproducing the paper's qualitative findings at meaningfully-real scale, not
chasing an ever-bigger corpus past that.

**Model tiers** (small/medium/large reuse AIAYN's existing configs, same
naming across both projects; real is new — its config matches the paper's
own GPT-1 almost exactly, including context length):

| Tier | n_layer | n_head | n_embd | block_size |
|---|---|---|---|---|
| small | 4 | 4 | 256 | 128 |
| medium | 6 | 6 | 384 | 128 |
| large | 8 | 8 | 512 | 128 |
| real | 12 | 12 | 768 | 512 |

real is 123.95M params with this project's 50,261-token vocabulary (vs. the
paper's own ~40.5k-token BPE vocab and ~117M params) — see the size
comparison worked out in the prior turn. small/medium/large all share
`block_size=128`; only real bumps context length to the paper's 512,
so the Loop 4.5 → Loop 5 transition deliberately changes both model size and
context length to reach the paper-like configuration.

**Pretraining-corpus tiers.** GLUE is a fixed benchmark, so official loops
do not downsample its training sets; “tier” applies only to pretraining data:

| Tier | Pretrain corpus |
|---|---|
| tiny | ~50k tokens (diagnostic experiments only) |
| small | ~2.36M tokens (full WikiText-2 train stream) |
| real | ~15–20M tokens (WikiText-103 subset) |
| paper-like | repaired BooksCorpus-like long-form corpus; 724,366,347 one-pass training tokens plus 244,971 disjoint validation tokens |

**Actual execution record (authoritative).** The completed runs predate the
outer-loop table being enforced consistently, so this record—not the planned
labels above—defines what was actually compared:

| Run | Model | Pretraining data | Supervised GLUE data | Interpretation |
|---|---|---|---|---|
| Loop 1 (completed) | small: 4×4×256 | full repaired WikiText-2 train stream, ~2.36M tokens | each task's full repaired train set | official baseline |
| Loop 2 (completed) | medium: 6×6×384 | full repaired WikiText-2 train stream, ~2.36M tokens | each task's full repaired train set | controlled model-size rerun of Loop 1 |
| Diagnostic medium run (completed) | medium: 6×6×384 | first 50,000 tokens of that same WikiText-2 stream | deterministic 200-row train slice/task | tiny-data stress test; not a one-variable comparison with Loop 1 |
| Loop 3 (completed) | medium: 6×6×384 | repaired, deduplicated 20M-token WikiText-103 subset | each task's full repaired train set | data-scale successor to Loop 2 |
| Loop 4 (completed) | large: 8×8×512 | exact same repaired 20M-token WikiText-103 subset as Loop 3 | each task's full repaired train set | controlled model-scale successor to Loop 3; seed 0 |
| Loop 4.5 (completed) | large: 8×8×512 | repaired BooksCorpus-like stream, 724,366,347 one-pass training tokens | each task's full repaired train set | corpus-scale successor to Loop 4; seed 0; exact scratch controls reused |
| Loop 5 (completed) | real: 12×12×768, context 512 | same repaired BooksCorpus-like cache as Loop 4.5, repacked into 724,366,260 one-pass training tokens | each task's full repaired train set | paper-configuration successor to Loop 4.5; seed 0; 16 new matched jobs |

Loop 1's pretraining set was therefore **not** the 50k-token tiny tier: it
used 18,322 non-overlapping 128-token chunks from WikiText-2 (about 2.36M
tokens). Its fine-tuning runs used the complete repaired GLUE training sets:
CoLA 8,527; SST-2 66,978; RTE 2,485; QNLI 104,717; MNLI 392,561; MRPC 3,631;
QQP 363,465; and STS-B 5,684 examples. Loop 1 and the full-data Loop 2 use
the same strict leakage-free validation splits.

**Loop 2 definition (completed).** Hold Loop 1 data fixed—full repaired
WikiText-2 (~2.36M pretraining tokens) and each task's full repaired GLUE
train set—and change only the model from small (4×4×256) to medium
(6×6×384). This is the valid one-variable model-size comparison; the separate
50k-token/200-example diagnostic run is retained below for reference.

**Loop 2 status — Step 1 (pretraining): complete.** The medium model
trained from random initialization on the full repaired WikiText-2 train stream.
The selected validation checkpoint is at step 4,000; pretraining early-stopped
at step 5,501 under the project's three-non-improving-evaluations policy.
Artifacts are `checkpoints/loop2_medium_wikitext2_{best,final}.pt`.

**Loop 2 status — Step 2 (matched fine-tuning): complete.** All 16 runs
trained for exactly three epochs on their full repaired GLUE train sets: eight
medium-model scratch baselines and eight runs initialized from the selected
Loop 2 checkpoint. `Δ` is pretrained minus scratch; every metric is on its
strict leakage-free validation split.

| Task | Metric | Scratch | Pretrained | Δ |
|---|---|---:|---:|---:|
| CoLA | MCC | 0.0796 | 0.0460 | -0.0336 |
| SST-2 | accuracy | 0.8028 | 0.8119 | +0.0092 |
| RTE | accuracy | 0.4855 | 0.5260 | +0.0405 |
| QNLI | accuracy | 0.6500 | 0.6837 | +0.0338 |
| MNLI | accuracy | 0.6714 | 0.6774 | +0.0060 |
| MRPC | F1 | 0.6912 | 0.8007 | +0.1095 |
| QQP | F1 | 0.6804 | 0.6234 | -0.0569 |
| STS-B | Pearson | 0.0804 | 0.1365 | +0.0561 |

Pretraining helps six of the eight tasks; MRPC and STS-B show the largest
gains. CoLA and QQP regress, so this checkpoint is useful but not yet a
uniform improvement. Per-task logs and the completion summary are under
`reports/loop_2_official/finetune/`.

**Loop 3 status — Step 1 (data preparation): complete.** A deterministic
20M-BPE-token WikiText-103 training subset was repaired and deduplicated.
Exact normalized validation-line overlap was excluded from training (3,884
source lines). The audit is `reports/loop_3_data.md`.

**Loop 3 status — Step 2 (medium-model gate): complete.** The architecture and
full GLUE protocol remain exactly as in Loop 2. On the prepared 20M-token
stream, initial loss was 10.900 (expected `log(vocab)=10.825`) and one fixed
batch overfit to loss 0.00053. This validates the stream/model/loss path.

**Loop 3 status — Step 3 (pretraining): complete.** The medium model trained
on exactly 20,000,000 repaired WikiText-103 tokens (155,038 non-overlapping
128-token chunks). The selected validation checkpoint is step 19,000;
pretraining stopped at step 20,501 after three non-improving evaluations.
Reloaded evaluation gives validation perplexity 56.46 for the selected
checkpoint and 56.68 for the final checkpoint.
Artifacts are `checkpoints/loop3_medium_wikitext103_{best,final}.pt`.

**Loop 3 status — Step 4 (matched fine-tuning): complete.** All 16 runs exited
successfully: eight medium-model scratch baselines and eight runs initialized
from the selected Loop 3 checkpoint. Every run trained for exactly three
epochs and evaluated on the strict leakage-free validation split. `Δ` is
pretrained minus scratch, using the final third-epoch metric.

| Task | Metric | Scratch | Pretrained | Δ |
|---|---|---:|---:|---:|
| CoLA | MCC | 0.1232 | 0.0065 | -0.1167 |
| SST-2 | accuracy | 0.8062 | 0.8509 | +0.0447 |
| RTE | accuracy | 0.5607 | 0.5491 | -0.0116 |
| QNLI | accuracy | 0.6503 | 0.6880 | +0.0376 |
| MNLI | accuracy | 0.6665 | 0.7097 | +0.0432 |
| MRPC | F1 | 0.7899 | 0.8231 | +0.0333 |
| QQP | F1 | 0.6668 | 0.6723 | +0.0054 |
| STS-B | Pearson | 0.0625 | 0.1580 | +0.0955 |

**Loop 3 decision — pass and close.** Pretraining improves six of eight tasks,
including all three high-data tasks (QNLI, MNLI, and QQP), and therefore
satisfies the project's final milestone of beating the same architecture
trained from scratch on at least one downstream task. STS-B has the largest
gain; CoLA collapses toward its majority-class MCC floor, and RTE regresses
slightly. These two failures matter: more language-model data improves the
representation broadly, but does not make a single checkpoint uniformly
transferable, especially on small or structurally sensitive tasks.

The fine-tuning subprocesses did not set an explicit random seed. The table
is the authoritative record of these completed runs, but its single-run
deltas are not confidence intervals, and Loop 2-to-Loop 3 changes should not
be interpreted as variance-controlled causal estimates. Loop 4 addresses the
missing explicit seed; future uncertainty estimates still require multiple
seeds before attributing a small delta to model or corpus scale. Logs,
completion manifest, and closure analysis are under
`reports/loop_3/finetune/` and `reports/loop_3/README.md`.

**Loop 4 status — Step 1 (fixed-data model gate): complete.** Loop 4 reuses
Loop 3's exact repaired 20M-token stream and changes only the architecture
from medium (6×6×384) to large (8×8×512; 50,973,696 parameters). Initial loss
was 10.9147 against `log(vocab)=10.8250`, and one fixed batch overfit to
0.000533.

**Loop 4 status — Step 2 (pretraining): complete.** The selected checkpoint
is step 16,500; early stopping ended at step 18,001 after three non-improving
evaluations. Independent reload evaluation gives validation perplexity
52.3696 for the selected checkpoint and 52.8736 for the final checkpoint.
Against Loop 3's selected 56.4633 perplexity on the same corpus, the large
model reduces perplexity by 4.0937 points, or 7.25%.

**Loop 4 status — Step 3 (seeded matched fine-tuning): complete.** All 16
jobs exited successfully with seed 0, exactly three epochs, and strict
leakage-free validation. `Δ` is pretrained minus the matched seeded large
scratch baseline.

| Task | Metric | Scratch | Pretrained | Δ |
|---|---|---:|---:|---:|
| CoLA | MCC | 0.0439 | 0.1035 | +0.0596 |
| SST-2 | accuracy | 0.8005 | 0.8624 | +0.0619 |
| RTE | accuracy | 0.4740 | 0.5665 | +0.0925 |
| QNLI | accuracy | 0.6362 | 0.8014 | +0.1652 |
| MNLI | accuracy | 0.6280 | 0.7253 | +0.0973 |
| MRPC | F1 | 0.6364 | 0.7971 | +0.1607 |
| QQP | F1 | 0.6476 | 0.7037 | +0.0562 |
| STS-B | Pearson | 0.0688 | 0.1823 | +0.1135 |

QQP's symmetric two-order input graph exceeded the 11 GiB GPU at a physical
batch of 32. Its scratch and pretrained runs therefore use two 16-example
microbatches per update, preserving effective batch 32, the shuffled batch
membership, 34,074 optimizer steps, the learning-rate schedule, and exact
example/token-weighted loss means. The only numerical deviation from a
physical batch of 32 is dropout-mask layout.

**Loop 4 decision — pass and close.** Pretraining improves all eight tasks in
this seed, and the selected large checkpoint also improves perplexity on the
fixed corpus. This supports a model-capacity benefit: the wider/deeper
residual stream learned more predictive and more broadly transferable
features from the same token budget. It remains a single-seed observation,
not a confidence interval; Loop 3 was not explicitly seeded, so cross-loop
downstream differences are weaker causal evidence than the controlled
perplexity comparison. Full evidence and the memory analysis are under
`reports/loop_4/README.md` and `reports/loop_4/finetune/`.

**Loop 4.5 status — complete.** Corpus repair retained 48,219,033 of
74,004,228 nonblank sentence records and produced 724,611,360 BPE tokens.
Exactly 724,366,347 tokens form 5,615,243 training windows, 244,971 form a
disjoint 1,899-window validation tail, and 42 trailing tokens are unused.
The 50,973,696-parameter gate passed with initial loss 10.8957 versus
`log(vocab)=10.8250` and fixed-batch overfit loss 0.000335.

The official pretraining run completed exactly one shuffled pass: 87,739
optimizer steps with early stopping disabled. Independent checkpoint reload
evaluation selects step 82,500 at in-domain perplexity 10.3965; the final
step-87,739 checkpoint scores 10.4008. External WikiText perplexities are
4,424.7275 and 4,418.0386 respectively. That large cross-domain gap is a
predictive-distribution shift diagnostic, not the checkpoint selector.

All eight pretrained GLUE jobs and the eight exact seed-0 scratch controls
completed for three epochs on strict leakage-free validation. `Delta` is the
BookCorpus-pretrained result minus scratch:

| Task | Metric | Scratch | BookCorpus pretrained | Delta |
|---|---|---:|---:|---:|
| CoLA | MCC | 0.0439 | 0.1360 | +0.0920 |
| SST-2 | accuracy | 0.8005 | 0.8922 | +0.0917 |
| RTE | accuracy | 0.4740 | 0.5665 | +0.0925 |
| QNLI | accuracy | 0.6362 | 0.7972 | +0.1610 |
| MNLI | accuracy | 0.6280 | 0.7478 | +0.1198 |
| MRPC | F1 | 0.6364 | 0.8145 | +0.1782 |
| QQP | F1 | 0.6476 | 0.7257 | +0.0782 |
| STS-B | Pearson | 0.0688 | 0.6594 | +0.5905 |

**Loop 4.5 decision — pass and close.** Pretraining improves all eight tasks
in the fixed seed. Relative to Loop 4's WikiText-pretrained checkpoint, the
BookCorpus run is higher on six tasks, tied on RTE, and 0.0042 lower on QNLI;
STS-B rises by 0.4770. That cross-loop comparison is descriptive because the
corpus domain, token exposure (724.4M versus 20M), and stopping trajectory all
change together. Full corpus provenance, pilot analysis, logs, manifests, and
closure reasoning are under `reports/loop_4_5/README.md` and
`reports/loop_4_5/finetune/`.

**Comparison with Loops 1–5 and the paper.** Loop 1 and Loop 2 use the same
full repaired WikiText-2 and full repaired GLUE data regime; the architecture
changes from small to medium. Loop 3 holds the medium architecture and GLUE
protocol fixed while increasing pretraining data to 20M tokens. Loop 4 holds
that 20M-token corpus fixed and changes the model from medium to large. Loop
4.5 holds the large model and downstream protocol fixed while moving to the
much larger BookCorpus-like stream. Loop 5 holds that corpus and downstream
protocol fixed while moving to the paper-like 12×12×768/context-512 model;
its scratch column is new because the architecture changes. All project
metrics use strict leakage-free validation subsets and fixed three-epoch
fine-tuning. The paper used its official GLUE evaluation, so it remains a
reference target rather than a directly comparable experiment.

| Task | Metric | L1 scratch | L1 pretrain | L2 scratch | L2 pretrain | L3 scratch | L3 pretrain | L4 scratch | L4 pretrain | L4.5 pretrain | L5 scratch | L5 pretrain | Paper |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CoLA | MCC | 0.1008 | 0.0000 | 0.0796 | 0.0460 | 0.1232 | 0.0065 | 0.0439 | 0.1035 | 0.1360 | 0.0000 | 0.2950 | 0.454 |
| SST-2 | accuracy | 0.7867 | 0.8154 | 0.8028 | 0.8119 | 0.8062 | 0.8509 | 0.8005 | 0.8624 | 0.8922 | 0.7890 | 0.8807 | 0.913 |
| RTE | accuracy | 0.5202 | 0.5665 | 0.4855 | 0.5260 | 0.5607 | 0.5491 | 0.4740 | 0.5665 | 0.5665 | 0.4913 | 0.5665 | 0.560 |
| QNLI | accuracy | 0.6134 | 0.6468 | 0.6500 | 0.6837 | 0.6503 | 0.6880 | 0.6362 | 0.8014 | 0.7972 | 0.6336 | 0.8152 | 0.881 |
| MNLI | accuracy | 0.6812 | 0.6511 | 0.6714 | 0.6774 | 0.6665 | 0.7097 | 0.6280 | 0.7253 | 0.7478 | 0.5636 | 0.7614 | 0.818 |
| MRPC | F1 | 0.7462 | 0.8216 | 0.6912 | 0.8007 | 0.7899 | 0.8231 | 0.6364 | 0.7971 | 0.8145 | 0.6444 | 0.8136 | 0.823 |
| QQP | F1 | 0.6028 | 0.5747 | 0.6804 | 0.6234 | 0.6668 | 0.6723 | 0.6476 | 0.7037 | 0.7257 | 0.6058 | 0.7416 | 0.703 |
| STS-B | Pearson | 0.0748 | 0.1252 | 0.0804 | 0.1365 | 0.0625 | 0.1580 | 0.0688 | 0.1823 | 0.6594 | 0.0673 | 0.7541 | 0.820 |

**Loop 1's job** is the thinnest full-pipeline skeleton proof: every phase
1-18 runs mechanically end-to-end, fast, at minimum scale, before any loop
invests real compute. If Loop 1 doesn't complete cleanly, don't start Loop 2.

**Diagnostic medium run — Step 1 (configuration): complete.** This run used
the medium model (6 layers, 6 heads, width 384) with the tiny data tier:
50,000 pretraining tokens and deterministic, stratified 200-row GLUE training
slices. It is recorded as a low-data stress test, because this differs from
the actual Loop 1 data regime described above.

**Diagnostic medium run — Step 2 (data): complete.** Eight deterministic 200-example
GLUE train slices were written under `data/repaired/loop2_medium_tiny/`; each
classification slice retains every label. The source GLUE train sets remain
unchanged.

**Diagnostic medium run — Step 3 (medium-model gate): complete.** On the 50,000-token
pretraining slice, the 6-layer model started at loss 10.900 (expected
`log(vocab)=10.825`) and overfit one fixed batch to loss 0.00053. This
validates the medium configuration before full pretraining.

**Diagnostic medium run — Step 4 (pretraining): complete.** The 29.97M-parameter
medium model completed the paper's 100 epochs over the 50,000-token slice
(700 updates). Validation perplexity fell from 54,587 to 1,588; the selected
checkpoint is step 600 with validation perplexity 1,539. Both best and final
checkpoints are stored as `loop2_medium_tiny_{best,final}.pt`.

**Diagnostic medium run — Step 5 (matched fine-tuning): complete.** Each task trained
for exactly three epochs on its 200-row slice and evaluated on the same strict
leakage-free validation split as Loop 1. The second column initializes from
the selected step-600 medium checkpoint; `Δ` is pretrained minus scratch.

| Task | Metric | Scratch | Pretrained | Δ |
|---|---|---:|---:|---:|
| CoLA | MCC | 0.0000 | 0.0000 | +0.0000 |
| SST-2 | accuracy | 0.4908 | 0.5103 | +0.0195 |
| RTE | accuracy | 0.4740 | 0.5087 | +0.0347 |
| QNLI | accuracy | 0.5229 | 0.5004 | -0.0226 |
| MNLI | accuracy | 0.3314 | 0.3215 | -0.0099 |
| MRPC | F1 | 0.8195 | 0.8195 | +0.0000 |
| QQP | F1 | 0.2553 | 0.3022 | +0.0469 |
| STS-B | Pearson | -0.0244 | 0.0445 | +0.0689 |

The tiny 200-row regime is intentionally data-limited: the medium pretrained
checkpoint helps SST-2, RTE, QQP, and STS-B, while CoLA/MRPC are degenerate
under this slice and QNLI/MNLI do not improve. Logs and the machine-readable
completion summary are in `reports/loop_2/finetune/`.

**Historical comparison: Loop 1, Loop 2 (tiny-data), and the paper.** This
table intentionally preserves the completed 50k-token/200-example Loop 2
stress test. All project columns use strict leakage-free validation subsets
and fixed three epochs. The paper column uses its official GLUE evaluation,
full task training sets, and BooksCorpus-scale pretraining; it is a reference
ceiling, not a directly comparable experiment.

| Task | Metric | Loop 1 scratch | Loop 1 pretrained | Loop 2 tiny scratch | Loop 2 tiny pretrained | Paper |
|---|---|---:|---:|---:|---:|---:|
| CoLA | MCC | 0.1008 | 0.0000 | 0.0000 | 0.0000 | 0.454 |
| SST-2 | accuracy | 0.7867 | 0.8154 | 0.4908 | 0.5103 | 0.913 |
| RTE | accuracy | 0.5202 | 0.5665 | 0.4740 | 0.5087 | 0.560 |
| QNLI | accuracy | 0.6134 | 0.6468 | 0.5229 | 0.5004 | 0.881 |
| MNLI | accuracy | 0.6812 | 0.6511 | 0.3314 | 0.3215 | 0.818 |
| MRPC | F1 | 0.7462 | 0.8216 | 0.8195 | 0.8195 | 0.823 |
| QQP | F1 | 0.6028 | 0.5747 | 0.2553 | 0.3022 | 0.703 |
| STS-B | Pearson | 0.0748 | 0.1252 | -0.0244 | 0.0445 | 0.820 |

**Review of the diagnostic run.** Within this low-data experiment, the relevant comparison
is scratch versus pretrained: positive deltas on SST-2, RTE, QQP, and STS-B
show that the medium checkpoint transfers some useful signal even after only
50,000 pretraining tokens. The negative QNLI/MNLI deltas and the zero CoLA
result show that this signal is not yet broadly reliable.

Across runs, performance is lower almost everywhere because Loop 2 changes
the supervised training budget from each task's full train set to only 200
examples. It therefore does **not** show that the medium model regressed;
model capacity and labeled-data scale changed together. The full-data Loop 2
is the medium-model rerun on Loop 1's actual WikiText-2/full-GLUE data regime.
MRPC's 0.8195 should not be read as an exception: F1 on this
small, imbalanced slice is consistent with a majority-label shortcut.

---

## Phase 1 — Become One With the Data (pretraining corpus)

Start with something much smaller than BooksCorpus (the paper's choice).
Good first options:

- WikiText-2 / WikiText-103 (clean, already used in LM research)
- A subset of BooksCorpus-like text if available, or Project Gutenberg
- Reuse of any plain-text corpus already inspected in the AIAYN project's
  `data/` conventions

Inspect 200–500 lines manually. Check:

| Check      | Question                                  |
| ---------- | ------------------------------------------ |
| Encoding   | Any broken characters / mixed encodings?   |
| Boilerplate| Headers, licenses, markup that isn't prose?|
| Duplicates | Repeated chunks/documents?                 |
| Length     | Distribution of document/line lengths?     |
| Language   | Actually English throughout?               |

Write a `reports/data_report.md` documenting corpus size, cleaning decisions,
and the chosen tokenized sequence length.

---

## Phase 1.5 — Data Repair (Pretraining Corpus)

Super important, not optional — findings from Phase 1's manual inspection get
acted on here, before any tokenizer/model work touches the corpus. Same
pattern as the AIAYN project's `src/data_filter.py`: drop empty/corrupted
lines, strip boilerplate/HTML, dedupe, fix encoding, enforce a length cutoff.

Run **once**, on the **real**-tier raw corpus (the largest one you'll use).
Write the repaired result to a single cleaned artifact plus a
`reports/data_repair_report.md` (total lines read, removed-by-reason counts,
duplicate rate — same shape as AIAYN's report). The **tiny** and **small**
tiers are then deterministic subsamples taken *from this already-cleaned
artifact* — never re-repaired independently. This guarantees a sentence that's
"clean" in one loop is clean in every loop; the only thing that changes
across loops is how much of the cleaned corpus you take.

---

## Phase 2 — Tokenizer

Follow the same path as the AIAYN project: start with the **GPT-2 tokenizer**
(BPE) rather than building a custom BPE trainer first. The original GPT-1
paper used its own BPE with a ~40,000 merge vocabulary; matching that exactly
is a later refinement, not a blocker for the first working loop.

Special tokens needed for fine-tuning per the paper's task-specific input
transformations:

```text
<pad>
<bos> / <start>
<extract>          # "extractor" token whose hidden state feeds the classifier head
<delim>            # delimiter between sentence pairs (entailment, similarity, QA)
```

Verify encode/decode round trips and that special tokens survive tokenization
before writing any pretraining shards.

---

## Phase 3 — Build Pretraining Dataset and Batches

Unlike the AIAYN translation setup (paired examples with a `<sep>`), GPT-1
pretraining is **plain next-token prediction over a continuous corpus**:

```text
tokens: [t0, t1, t2, ..., tN]
input:  [t0, t1, ..., t_{N-1}]
target: [t1, t2, ..., tN]
```

Chunk the tokenized corpus into fixed-length `block_size` windows (paper uses
512). Every token contributes to the loss — there is no label masking here
(that only appears during fine-tuning's input transformation, if at all).

Print one decoded batch before touching the model, exactly as in the AIAYN
project's Phase 4.

---

## Phase 4 — Dumb Baseline

- **Untrained Transformer**: confirm initial loss ≈ `log(vocab_size)`. No
  paper ceiling number exists for raw BooksCorpus perplexity at this scale,
  so this phase has a floor only — the floor/ceiling framing (untrained vs.
  paper's best) starts at Phase 8.8/8.9, where the paper's GLUE ablation-table
  numbers give a real ceiling to compare against.

---

## Phase 5 — Tiny Decoder-Only Model

Reuse the causal Transformer block design from
`reproduce_attention_is_all_you_need/src/model.py` (`TinyGPT`) as a starting
point — GPT-1 is architecturally a decoder-only stack of that same causal
self-attention + MLP block, just pretrained differently. Start small:

```python
vocab_size = tokenizer.vocab_size
block_size = 128        # paper uses 512; start smaller
n_layer = 4              # paper uses 12
n_head = 4               # paper uses 12
n_embd = 256             # paper uses 768
dropout = 0.1
```

Do not add yet: learned positional embeddings beyond the basics, LR warmup
schedules, mixed precision, distributed training. First version should be
boring and debuggable.

---

## Phase 6 — Verify Initial Loss, Then Overfit

Same gates as the AIAYN project:

1. Initial pretraining loss ≈ `log(vocab_size)`.
2. Overfit a tiny slice of the corpus (a couple hundred tokens) to near-zero
   loss before scaling up.
3. Only then train on the full small corpus.

---

## Phase 7 — Pretrain Small Real Run

Train the tiny decoder-only model on the cleaned corpus with plain causal LM
loss. Track train/valid perplexity. Save checkpoints under `checkpoints/`.

**Paper's own pretraining config** (Section 4.1, "Model specifications" /
"Fine-tuning details"). Optimizer/schedule/regularization/dropout are
hyperparameter choices, not tied to model or dataset size, so **Loop 1 uses
these values as-is** rather than a scaled-down variant -- the only thing that
scales down going into Loop 1 is wall-clock, since 100 epochs over
WikiText-2's ~18k chunks is only ~28.6k steps on a 16M-param model, cheap
compared to the paper's own 100-epoch BooksCorpus run:

| Hyperparameter | Paper's value |
|---|---|
| Layers / heads / hidden size | 12 / 12 / 768 |
| FFN inner size | 3072 (4x hidden) |
| Context length | 512 tokens |
| Activation | GELU |
| Position embeddings | learned (not sinusoidal) |
| Weight init | N(0, 0.02) everywhere (sufficient given extensive LayerNorm use) |
| Dropout | 0.1 (residual, embedding, and attention) |
| Regularization | modified L2, w=0.01, on all non-bias/gain weights |
| Optimizer | Adam |
| Max learning rate | 2.5e-4 |
| LR schedule | linear warmup over first 2000 updates, then cosine anneal to 0 |
| Batch size | 64 |
| Sequence sampling | randomly sampled contiguous sequences of 512 tokens |
| Epochs | 100 |
| Tokenizer | custom BPE, 40,000 merges |
| Pretraining corpus | BooksCorpus (~7,000 unpublished books); achieved token-level perplexity 18.4 |
| Preprocessing | `ftfy` (encoding fixes) + spaCy tokenizer + punctuation/whitespace standardization, before BPE |

Fine-tuning reuses these unless noted: classifier dropout 0.1, LR 6.25e-5,
batch size 32, ~3 epochs, linear decay with warmup over first 0.2% of
training steps, auxiliary LM loss weight λ = 0.5 (see Phase 8, Phase 8.10).

Known deviations already accepted by this project: GPT-2's 50k-merge BPE
instead of a custom 40k-merge BPE (Phase 2); `block_size=128` instead of 512
for the small/medium/large model tiers, only `real` matches the paper's 512
(see `0.5 Global Scaling Loops` above).

**Implementation status** (`src/train_pretrain.py`):

- [x] Phase 6 overfit gate -- `overfit_one_batch`, debug-only lr=1e-3 and
      dropout=0 (not the paper's config -- see Phase 6 note in the module
      docstring for why dropout must be off for this specific check). Passed:
      loss 10.91 -> 0.0013, 100% greedy next-token accuracy on the memorized
      slice.
- [x] `PretrainConfig` -- the paper's exact values (max_lr=2.5e-4,
      warmup_steps=2000, weight_decay=0.01, batch_size=64, epochs=100)
- [x] `build_optimizer` -- AdamW with decay/no-decay parameter groups
      (paper's "modified L2": decay only >=2D weight matrices, never
      biases/LayerNorm gains). Verified: 16,045,312 decay params / 2,304
      no-decay params, matches `model.num_parameters` exactly.
- [x] `lr_at_step` -- linear warmup over 2000 steps, then cosine anneal to 0.
      Verified against the small-tier/tiny-tier step count (28,628 steps).
- [x] Full training loop wiring these together (checkpoint save/load under
      `checkpoints/`, train/valid perplexity tracking, fixed-seed
      reproducibility) -- `run_phase7_pretrain`.
- [x] Loop 1 real run complete (100 epochs, 28,700 steps, WikiText-2):
      best valid_ppl=202.92 (step 4,000), final valid_ppl=839.44 (overfit --
      paper's epoch count vs. a ~400x smaller corpus than BooksCorpus; see
      `reports/phase_07_pretrain_small_real_run.md` for the full analysis).
      Checkpoint: `checkpoints/phase7_wikitext2_small.pt`.

---

## Phase 8 — Shared Fine-Tuning Infra

Built **once**, before any zero-shot or fine-tune phase, and reused by every
phase after it (folds what used to be separate "Evaluation Harness" and
"Debugging Checklist" phases — those aren't standalone phases anymore, they're
library code every later phase imports). Split into independent sub-phases
below, in build order -- each one is a self-contained deliverable that the
next sub-phase depends on, so build/test them in sequence rather than all at
once.

### Phase 8.1 — GLUE Data Repair Utility

A shared repair utility, reusing the Phase 1.5 `data_filter.py` pattern.
Even though GLUE tasks are curated benchmark releases, still check for and
drop empty rows, malformed label/encoding issues, and duplicate rows before
any tokenization. This runs first because every later sub-phase and every
GLUE phase (10-17) consumes its output as step 0 of their own ladder.

### Phase 8.2 — Task-Input-Transformation Helpers

Turn a repaired GLUE row into the paper's token-sequence format:

```text
classification:  <start> text <extract>
entailment:       <start> premise <delim> hypothesis <extract>
similarity:       <start> text1 <delim> text2 <extract>  (and reversed order, summed)
```

Depends on 8.1 (needs clean rows to transform). Verify by decoding a few
transformed examples and confirming the format matches the paper exactly
before moving on.

### Phase 8.3 — Classifier Head

Linear classifier head on top of the `<extract>` token's final hidden state.
Depends on 8.2 (needs to know where `<extract>` lands in the sequence to read
the right hidden state).

### Phase 8.4 — Combined Fine-Tune Objective

Task loss + auxiliary LM loss (`L3 = L2 + λL1`), with the aux-LM term
toggleable (needed later by Phase 8.10's ablation). Depends on 8.3 (needs the
classifier head's output to compute `L2`).

**No frozen layers during fine-tuning.** The paper fine-tunes the entire
pretrained transformer end-to-end -- every pretrained parameter stays
trainable. The only genuinely new, randomly-initialized parameters are `Wy`
(the classifier head) and the embeddings for the new special tokens
(`<start>`/`<bos>`, `<delim>`, `<extract>`); everything else in the
transformer body gets gradients too. This is a deliberate contrast with
contemporaries the paper cites: ELMo-style approaches freeze the pretrained
model and use it as a fixed feature extractor, and ULMFiT (Howard & Ruder)
uses gradual unfreezing plus discriminative per-layer learning rates. GPT-1
does neither -- its whole pitch is "minimal changes to our model
architecture during transfer."

Two things substitute for freezing, without literally locking any weights:

1. **Much smaller fine-tuning LR** (6.25e-5, vs. 2.5e-4 for pretraining --
   40x smaller) -- small enough that full fine-tuning doesn't catastrophically
   overwrite what pretraining learned.
2. **The auxiliary LM loss** (`L3 = L2 + λL1`, λ=0.5, this sub-phase) --
   continuing to optimize the original language-modeling objective *during*
   fine-tuning acts as a regularizer keeping the representations from
   drifting too far from what pretraining established.

### Phase 8.5 — From-Scratch Baseline Trainer

Same architecture, same task head (8.3), random init instead of the
pretrained checkpoint. Every GLUE phase below re-uses this to get its "does
pretraining actually help" floor comparison. Depends on 8.3 and 8.4 (reuses
both the head and the objective, just swaps out the initialization).

### Phase 8.6 — Metric Functions

Per task family: Matthews correlation (CoLA), accuracy (SST-2, MNLI, QNLI,
RTE), F1 (MRPC, QQP), Pearson correlation (STS-B). Independent of 8.1-8.5 --
can be built in parallel with them, just needs to exist before Phase 8.8/8.9
need to report a number.

### Phase 8.7 — Debugging Checklist

Same order as AIAYN Phase 12, applied as a gate before trusting any GLUE
phase's result: data → loss → causal masking → label/shift correctness →
input transformation format matches the paper → `<extract>` token position
verified in a decoded example → classifier head reads the right hidden
state. Depends on everything above -- this is the final check that 8.1-8.6
are wired together correctly before Phase 9/10 start consuming them.

Implemented as an executable gate (`src/debug_checklist.py`), not a
markdown checklist to read and manually verify -- each of the 7 checks is a
real assertion against the actual 8.1-8.6 code, so it can't silently go
stale the way a prose checklist can when the underlying code changes. All 7
passed on first full run.

### Phase 8.8 — Full Fine-Tune Flow Without Pretraining

Run the complete `run_finetune` trainer (Phase 8.5) end-to-end, with
`pretrained_checkpoint_path=None`, on all 8 GLUE tasks (originally just one
task per format family -- classification/entailment/similarity -- as a
narrower wiring check; extended to the paper's full 8-task ablation-table
set so this floor/ceiling comparison covers every task, rather than leaving
7 of them for separate per-task phases). Depends on 8.1-8.7 passing first.

**Paper schedule: exactly 3 epochs, without early stopping.** This applies
equally to the from-scratch floor and pretrained runs, making the comparison
use the same fixed training budget. `run_finetune` enforces this schedule;
its command-line interface deliberately exposes neither an epoch override
nor an early-stopping option.

Purpose: prove the entire fine-tune flow -- data loading, batching/padding,
combined L3 loss, optimizer/schedule, metric computation -- runs correctly
for a real, full-length training run *before* a pretrained checkpoint ever
enters the picture. This isolates two otherwise-easy-to-conflate failure
modes: "the fine-tune trainer itself is broken" vs. "something about loading
or extending the pretrained checkpoint is broken" (Phase 8.9's job). It
also produces the actual **floor** numbers (the from-scratch baseline)
Phase 8.9 needs for its floor/ceiling comparison, using the *real* epoch
count rather than a throwaway 1-epoch estimate.

**Learning rate: 2.5e-4, not 6.25e-5.** The fine-tuning LR is 40x smaller
than pretraining's specifically so full fine-tuning doesn't catastrophically
overwrite what pretraining learned (Phase 8.4). With no pretrained checkpoint
there's nothing to protect -- this is random-init training on the task,
mechanically the same regime as pretraining -- so it uses the pretraining LR
instead. Using 6.25e-5 here would needlessly undertrain the floor baseline
and inflate the apparent floor/ceiling gap. `run_finetune` now defaults `lr`
to `2.5e-4 if pretrained_checkpoint_path is None else 6.25e-5`.

**Result (leakage-free rerun).** Each score is the final metric after the
paper's fixed three epochs, evaluated on a held-out split from which any row
sharing normalized input text with training was removed. This is stricter
than the paper's published GLUE protocol; compare the scores as a controlled
internal baseline, not directly with the paper's official-split numbers.

| Task | Format | Train examples | Metric | Valid score | Best epoch (of run) |
|---|---|---:|---|---:|---:|
| CoLA | classification | 8,527 | MCC | 0.1008 | 3 |
| SST-2 | classification | 66,978 | accuracy | 0.7867 | 3 |
| RTE | entailment | 2,485 | accuracy | 0.5202 | 3 |
| QNLI | entailment | 104,717 | accuracy | 0.6134 | 3 |
| MNLI | entailment | 392,561 | accuracy | 0.6812 | 3 |
| MRPC | similarity | 3,631 | F1 | 0.7462 | 3 |
| QQP | similarity | 363,465 | F1 | 0.6028 | 3 |
| STS-B | similarity | 5,684 | Pearson | 0.0748 | 3 |

All eight runs completed end-to-end without trainer errors. These are the
from-scratch **floor** values Phase 8.9 compares against. The strict split
removes the former artificial QQP/MRPC F1 advantage: their floor scores no
longer exceed the paper's official-split results.

### Phase 8.9 — Full Fine-Tune Flow With Pretraining

Same as Phase 8.8, now all 8 GLUE tasks, same trainer, same epoch count
(3, the paper's fixed real fine-tune schedule) -- the only variable that changes is
`pretrained_checkpoint_path`, now pointing at the Phase 7 `_best.pt`
checkpoint (step 4,000, valid_ppl=204.39) instead of `None`. Depends on
Phase 7 and Phase 8.8 both being done: Phase 7 supplies the checkpoint,
Phase 8.8 supplies the floor numbers this phase's results get compared
against.

Uses the paper's real fine-tuning LR, 6.25e-5 (not Phase 8.8's 2.5e-4) --
see the Phase 8.8 LR note above for why the two cases use different
learning rates. The pretrained checkpoint's `block_size=128` is extended to
256 (`extend_block_size`) before fine-tuning, same as every later GLUE
phase.

**Result (leakage-free rerun).** Both columns use the same strict held-out
splits and final third-epoch metric. `Delta` is with-pretraining minus the
from-scratch floor.

| Task | Format | Metric | Floor (Phase 8.8) | With pretraining | Delta | Paper (real GLUE, full train set) |
|---|---|---|---:|---:|---:|---:|
| CoLA | classification | MCC | 0.1008 | 0.0000 | -0.1008 | 0.454 |
| SST-2 | classification | accuracy | 0.7867 | 0.8154 | +0.0287 | 0.913 |
| RTE | entailment | accuracy | 0.5202 | 0.5665 | +0.0462 | 0.560 |
| QNLI | entailment | accuracy | 0.6134 | 0.6468 | +0.0334 | 0.881 |
| MNLI | entailment | accuracy | 0.6812 | 0.6511 | -0.0301 | 0.818 |
| MRPC | similarity | F1 | 0.7462 | 0.8216 | +0.0755 | 0.823 |
| QQP | similarity | F1 | 0.6028 | 0.5747 | -0.0281 | 0.703 |
| STS-B | similarity | Pearson | 0.0748 | 0.1252 | +0.0504 | 0.820 |

Paper column is the paper's own ceiling numbers for each of these 8 tasks,
converted from its 0-100 scale to the 0-1 scale used here. Not a fair
apples-to-apples comparison yet -- the paper's numbers come from its own
BooksCorpus-scale pretraining, while this table's "with pretraining" column
is Loop 1's small model on Phase 7's tiny-corpus checkpoint (both columns do
use each task's full official train set, but evaluate on our stricter
leakage-free validation subset). Included here as a
reference point for how much headroom later loops need to close.

Purpose: same wiring-isolation goal as Phase 8.8, now with the pretrained
path exercised end-to-end -- checkpoint loading, `extend_block_size`,
lower fine-tune LR, same combined `L3` loss -- and a first (small-scale,
Loop-1) look at whether pretraining beats the floor at all.

**Comparable training budgets.** Unlike the historical runs, both columns
now report the final metric after exactly three epochs. The deltas therefore
isolate initialization under the same data, objective, optimizer, and
validation protocol.

**Reading the result across all 8 tasks:** the small Phase 7 checkpoint helps
five tasks (MRPC +0.0755, STS-B +0.0504, RTE +0.0462, QNLI +0.0334, and SST-2
+0.0287) and hurts three (CoLA -0.1008, MNLI -0.0301, QQP -0.0281). The
strict split also resolves the prior implausible QQP score: its from-scratch
F1 is 0.6028 rather than 0.8078 on the overlap-contaminated official split.

This is the expected outcome of Loop 1's checkpoint, not a sign of a bug:
Phase 7's checkpoint is the *best-of-an-overfitting-run* snapshot from a
16M-param model trained on WikiText-2, ~400x smaller than BooksCorpus (see
the Phase 7 report), so it plausibly gives the model a *worse* starting
point than random init for some tasks -- more like initializing from a
model that memorized a small, narrow corpus than one with broad, general
language competence. This sharpens rather than contradicts the earlier
framing: Loop 1's job was pipeline correctness, not a meaningful
floor/ceiling result (see Phase 7 report's Decision section) -- Loop 4-5's
real-tier pretraining corpus is where this comparison starts being worth
trusting.

### Phase 8.10 — Ablation: Auxiliary LM Loss

Reuses Phase 8.9's RTE (small dataset) and MNLI (large dataset) runs -- no
LSTM baseline (explicitly out of scope). Toggle the aux-LM loss weight `λ`
to 0 vs. its trained value on both tasks and compare:

**Result.** Both configurations start from the same Phase 7 checkpoint and
use the fixed three-epoch schedule with leakage-free validation. `Δ` is the
change from disabling the auxiliary objective.

| Task | Metric | λ = 0.5 | λ = 0 | Δ (0 − 0.5) |
|---|---|---:|---:|---:|
| RTE | accuracy | 0.5665 | 0.5087 | -0.0578 |
| MNLI | accuracy | 0.6511 | 0.6313 | -0.0198 |

At this scale, the auxiliary LM loss helps both tasks, including the smaller
RTE dataset. That differs from the paper's broad trend that the benefit is
larger on large datasets; with just one run per condition, treat the exact
magnitudes as seed-sensitive rather than a definitive contradiction.

---

## Phase 9 — Zero-Shot Behaviors

Uses only the pretrained checkpoint from Phase 7 — no labels, no classifier
head, no fine-tuning. Cheapest possible check that pretraining learned
something task-relevant before investing in Phase 8.8/8.9's fine-tune runs.
Split into one sub-phase per heuristic below, since each scores a different
kind of prediction (grammaticality / sentiment / multiple-choice) off the
same checkpoint and can be built and reported independently.

Report for each: does the heuristic beat random guessing at all on your
small pretrained model? (Not expected to be strong — the paper's own
zero-shot numbers are weak too. The point is direction, not magnitude.)

### Phase 9.1 — CoLA-Style Grammaticality

Average token log-probability of a sentence, thresholded, as a crude
grammaticality score: a sentence the model assigns higher average
log-probability to is treated as "more grammatical." Compare against the
Phase 8.9 CoLA MCC result on the same examples -- this is the cheapest
possible signal on the same task, with no classifier head or model updates.

**Result.** Score a sentence as its mean next-token log-probability under
the Phase 7 checkpoint and predict grammatical when `score ≥ τ`. `τ` is
calibrated to maximize MCC on the strict leakage-free CoLA validation split;
this uses labels only to set the decision rule, never to update model
parameters or train a classifier head.

| Examples | Threshold τ | Zero-shot MCC | Phase 8.9 fine-tuned MCC |
|---:|---:|---:|---:|
| 1,023 | -9.918878 | 0.1041 | 0.0000 |

The likelihood heuristic produces non-zero grammaticality signal, but this
is an in-sample calibrated validation result because GLUE's CoLA test labels
are withheld. Its threshold and measurement are therefore a diagnostic, not
a leaderboard score. The executable report is `reports/phase_09_1_cola_zero_shot.md`.

### Phase 9.2 — SST-2-Style Sentiment

Append "very" to the input and compare `P(positive | ...)` vs.
`P(negative | ...)` as the next token -- a next-token-prediction proxy for
sentiment with no classifier head. Compare against the Phase 8.9 SST-2
accuracy result on the same examples.

**Result.** Prompt each leakage-free validation review as `<bos> review very`
and select the more probable single-token continuation, ` positive` or
` negative`. No labels calibrate this rule and no parameters are updated.

| Examples | Zero-shot accuracy | Phase 8.9 fine-tuned accuracy |
|---:|---:|---:|
| 872 | 0.5092 | 0.8154 |

The heuristic predicts `positive` for 862 of 872 reviews (gold positives:
444), revealing a strong continuation prior rather than useful sentiment
discrimination. The executable report is `reports/phase_09_2_sst2_zero_shot.md`.

---

**Floor/result/ceiling for all 8 GLUE tasks now lives in Phase 8.9's table**,
not in separate per-task phases. Phase 8.8 was originally scoped to one task
per format family as a narrow wiring check, then extended to all 8 GLUE
tasks -- at that point it was already producing exactly the
floor (from-scratch baseline) / result (with pretraining) / ceiling (paper's
"Transformer w/ aux LM (full)" row) triple a dedicated per-task phase would
ask for, for every task, at Loop 1's (small model, Phase 7's tiny-corpus
checkpoint) scale, so separate Phase 10-17 sections were dropped as
redundant. Your result isn't expected to reach the ceiling (smaller model,
far smaller pretraining corpus) — the point is to see it land clearly above
the floor and see how much of the floor→ceiling gap your setup closes. The
one thing not retroactively covered is an isolated tiny-slice (a few hundred
examples) wiring-check artifact per task -- implicitly satisfied here since
all 8 tasks ran end-to-end with zero errors at full scale, but no per-task
tiny-slice artifact exists separately. Loop-specific orchestration now reruns
the matched Phase 8.8/8.9 suite at each completed scale, as demonstrated by
Loops 2 and 3.

**Note on GLUE task count**: 8 tasks, matching the paper's own ablation
table exactly (CoLA, SST-2, MRPC, STS-B, QQP, MNLI, QNLI, RTE). WNLI is
skipped — same reason the paper and BERT skip it: known train/dev
distribution mismatch that makes it adversarial for this era of models.

---

## Project Structure

```text
reproduce_gpt1/
  paper/
    gpt1.pdf
  data/            -> symlink to /media/vule/data/pinocchio/gpt1_data (HDD, gitignored)
  src/
    __init__.py
    model.py           # decoder-only Transformer (reuse/extend TinyGPT)
    dataset.py          # pretraining corpus chunking + batching
    finetune_dataset.py # task-specific input transformation
    train_pretrain.py
    train_finetune.py
    evaluate.py
  tests/
  reports/
  checkpoints/
  nbs/
```

`data/` is a symlink to `/media/vule/data/pinocchio/gpt1_data` on the HDD
(`/media/vule/data`), mirroring the AIAYN project's convention — large
corpora and processed shards live on the HDD, not in the git-tracked repo.
The path is listed in `.gitignore` at the repo root.

---

## Minimal Checklist Before First Real Pretraining Run

```text
[ ] Manually inspected 200+ lines of the pretraining corpus
[ ] Wrote a data report
[ ] Tokenizer encode/decode works, special tokens preserved
[ ] Batch decoding looks correct (plain next-token shift, no label masking)
[ ] Initial loss is near log(vocab_size)
[ ] Model can overfit a tiny slice of the corpus
[ ] Checkpoint save/load works
[ ] Fixed seed works
```

## Minimal Checklist Before Fine-Tuning

```text
[ ] Pretrained checkpoint loads correctly
[ ] Downstream dataset inspected manually (label balance, length distribution)
[ ] Task-specific input transformation matches the paper's format
[ ] <extract> token position verified in a decoded example
[ ] From-scratch (no-pretraining) baseline trained on the same task for comparison
```

---

## Latest Result

**Loop 5 (completed)** moved to the paper-like 12-layer, 12-head, width-768
model with context 512 and completed one pass over 724.4M repaired
BooksCorpus-like training tokens. The selected checkpoint reached 9.3371
in-domain validation perplexity. In the matched seed-0 comparison,
pretraining improved all eight strict leakage-free GLUE metrics; the largest
changes were STS-B Pearson (+0.6868), CoLA MCC (+0.2950), and MNLI accuracy
(+0.1978). See the [Loop 5 closure report](reports/loop_5/README.md) for
gates, checkpoint evaluation, all scratch/pretrained scores, interpretation,
and limitations.
