# Loop 5 Closure Report

Leading word: **paper configuration**. Loop 5 reuses Loop 4.5's repaired
BookCorpus-like cache, seed-0 full-GLUE protocol, optimizer, and strict
leakage-free evaluation while moving from 8×8×512/context-128 to the
paper-like 12-layer, 12-head, width-768 transformer with context 512.

This is intentionally not a one-variable capacity ablation: model depth,
width, and context length change together.

## Corpus packing and gates

The source cache hash remains
`07134c5351423848ff6a708cdf4b085e895f63ace9af37f32e19c764529ac9a1`.
Preserving Loop 4.5's train/validation boundary while repacking into
513-token shifted windows yields 1,412,020 training windows (724,366,260
used tokens) and 477 validation windows (244,701 used tokens). Eighty-seven
tokens at the train boundary, 270 at the validation tail, and the inherited
42-token corpus tail cannot form full windows: 399 unpacked tokens total.

The 123,947,520-parameter model has 12 layers, 12 heads, width 768, and
context 512. A real CUDA optimizer-step probe passed with physical
microbatch 8 and effective batch 64. The full gate results are recorded in
`memory_probe.json` and `phase_6_gate.json`.

Peak CUDA memory was 8,229,224,448 reserved bytes out of 11,343,298,560
available (72.5%). The untrained loss was 10.9750, close to
`log(50,261)=10.8250`; a fixed batch then overfit to 0.000821. Saving and
reloading the gate checkpoint produced exactly identical logits (maximum
absolute difference 0.0). These tests establish memory feasibility,
trainability, and serialization correctness before the corpus run.

## One-pass pretraining

The official schedule has 22,063 optimizer updates, exactly one shuffled
pass over all 1,412,020 training windows. Each update accumulates eight
8-example microbatches into the paper's effective batch of 64. Early stopping
is disabled; in-domain validation selects the best checkpoint every 125
updates, matching Loop 4.5's evaluation cadence by tokens rather than raw
update count.

The run completed all 22,063 updates without early stopping. Both saved
checkpoints were loaded into fresh model instances and evaluated
independently on the complete in-domain and external validation streams:

| Checkpoint | Step | BookCorpus validation perplexity | External WikiText perplexity |
|---|---:|---:|---:|
| selected best | 21,750 | 9.3371 | 1,994.3185 |
| final | 22,063 | 9.3373 | 1,993.1490 |

The selected checkpoint is the prespecified in-domain minimum. Its 0.0002
perplexity advantage over the final checkpoint is negligible and occurs
after 98.6% of the schedule. External WikiText remains diagnostic only and
does not influence checkpoint selection.

## Matched downstream comparison

Loop 5 requires 16 new seed-0 jobs because the scratch control must use the
new architecture. Every task uses effective batch 32 and exactly three
epochs. Physical microbatch 16 is used except for symmetric-input QQP, which
uses 8; validation uses the same physical batch solely for memory safety.

All metrics below use the strict leakage-free validation splits. `Scratch`
is a newly initialized model with the same 12x12x768 architecture, trainer,
task data, and seed as the pretrained condition.

| Task | Metric | Scratch | Pretrained | Delta |
|---|---|---:|---:|---:|
| CoLA | MCC | 0.0000 | 0.2950 | +0.2950 |
| SST-2 | accuracy | 0.7890 | 0.8807 | +0.0917 |
| RTE | accuracy | 0.4913 | 0.5665 | +0.0751 |
| QNLI | accuracy | 0.6336 | 0.8152 | +0.1815 |
| MNLI | accuracy | 0.5636 | 0.7614 | +0.1978 |
| MRPC | F1 | 0.6444 | 0.8136 | +0.1691 |
| QQP | F1 | 0.6058 | 0.7416 | +0.1358 |
| STS-B | Pearson | 0.0673 | 0.7541 | +0.6868 |

All 16 manifest entries exited successfully with seed 0 and exactly three
epochs. The scratch scores are controls, not failed pretrained runs: the
random 124M-parameter model learns partially from large supervised datasets
such as SST-2, but collapses to a single-class solution on CoLA and remains
near chance on data-poor RTE.

## Behavioral interpretation

**Transfer, not memorization.** Pretraining improves every downstream metric
in this seed. The largest gain is STS-B Pearson (+0.6868), followed by CoLA
MCC (+0.2950), MNLI accuracy (+0.1978), and QNLI accuracy (+0.1815). Gains
across acceptability, sentiment, entailment, paraphrase, and continuous
similarity show that the residual stream learned reusable structure rather
than merely a task-specific lexical shortcut.

The perplexity gap supplies a second mental model. Perplexity is the
exponential of average token negative log-likelihood. The selected model's
mean loss is about 2.234 nats/token on held-out BookCorpus but 7.598 on
WikiText, a 5.364-nat gap and a 214-fold perplexity ratio. Because both use
the same tokenizer, this is predictive distribution shift--genre,
formatting, vocabulary frequency, and continuation statistics--not a token
ID incompatibility. Strong GLUE transfer can coexist with poor external
next-token calibration because representation usefulness and calibrated
language-model probability are related but distinct properties.

Compared descriptively with Loop 4.5's pretrained large model, Loop 5 is
higher on CoLA, QNLI, MNLI, QQP, and STS-B; equal to four decimals on RTE;
and slightly lower on SST-2 and MRPC. STS-B rises from 0.6594 to 0.7541 and
CoLA from 0.1360 to 0.2950. This is not a depth-only attribution: Loop 5
changes depth, width, and context from 8x8x512/context-128 to
12x12x768/context-512 together.

## Limitations and decision

Loop 5 changes depth, width, parameter count, and context together. The
downstream comparison uses one seed, so its deltas are observations, not
uncertainty estimates. Corpus-domain perplexities remain
distribution-specific: the external WikiText result warns against treating
an in-domain improvement as general language-model calibration. The
historical corpus limitations documented in Loop 4.5 still apply, and the
source lacks book boundaries, preventing a book-level train/validation split
or duplicate-book audit.

**Decision -- pass and close.** The cache identity and memory/trainability
gates passed, every one-pass update ran, both checkpoints passed independent
reload evaluation, all 16 matched downstream jobs completed, and pretraining
improved all eight leakage-free GLUE metrics. Loop 5 therefore establishes
the paper-configuration result for this educational reproduction and closes.
