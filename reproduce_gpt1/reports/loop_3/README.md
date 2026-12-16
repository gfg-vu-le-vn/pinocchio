# Loop 3 Closure Report

Leading word: **data scaling**. Loop 3 holds the medium model and downstream
protocol fixed while increasing the repaired pretraining stream from the
WikiText-2 scale used by Loop 2 to 20,000,000 WikiText-103 BPE tokens.

## Execution record

- Data gate: passed. The training stream excludes exact normalized matches
  to validation text; see `../loop_3_data.md`.
- Model/loss gate: passed. Initial loss was 10.900 versus
  `log(vocab_size)=10.825`; one fixed batch reached loss 0.000525.
- Pretraining: completed with early stopping. The best checkpoint is step
  19,000; training stopped at step 20,501 after three non-improving
  evaluations.
- Reloaded validation perplexity: 56.4633 at the best checkpoint and 56.6753
  at the final checkpoint.
- Fine-tuning: all 16 runs in `finetune/summary.json` exited with code 0.
  Each task used its full repaired training set, exactly three epochs, and
  its strict leakage-free validation split.

## Scratch versus pretrained

`Delta` is the final third-epoch pretrained metric minus the corresponding
medium-model scratch metric.

| Task | Metric | Scratch | Pretrained | Delta |
|---|---|---:|---:|---:|
| CoLA | MCC | 0.1232 | 0.0065 | -0.1167 |
| SST-2 | accuracy | 0.8062 | 0.8509 | +0.0447 |
| RTE | accuracy | 0.5607 | 0.5491 | -0.0116 |
| QNLI | accuracy | 0.6503 | 0.6880 | +0.0376 |
| MNLI | accuracy | 0.6665 | 0.7097 | +0.0432 |
| MRPC | F1 | 0.7899 | 0.8231 | +0.0333 |
| QQP | F1 | 0.6668 | 0.6723 | +0.0054 |
| STS-B | Pearson | 0.0625 | 0.1580 | +0.0955 |

## Behavioral interpretation

Pretraining helps six tasks and hurts two. The improvement on QNLI, MNLI,
and QQP suggests that the larger language-model stream produces features
that remain useful when supervised data is abundant. STS-B receives the
largest gain, while CoLA falls almost to the MCC floor: general next-token
competence does not guarantee that a linear fine-tuning path will recover
grammatical acceptability from this checkpoint. RTE's small regression is
consistent with high estimator variance on a small dataset, but one run
cannot establish that explanation.

## Decision

**Pass and close Loop 3.** It satisfies the project milestone because the
pretrained medium model beats the same architecture trained from scratch on
multiple downstream tasks. It does not establish uniform transfer.

The fine-tuning runner did not explicitly seed its subprocesses, so these
single-run deltas are observations rather than variance-controlled estimates.
Loop 4 must fix the seed and should use multiple seeds for small effects. It
must otherwise hold this corpus and downstream protocol fixed while changing
only the model tier.
