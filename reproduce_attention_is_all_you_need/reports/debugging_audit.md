# Phase 12: Debugging audit

Leading word: bottleneck.

- Training-stack verdict: `PASS`
- Failure-class verdict: `GENERALIZATION/CAPACITY`, not data plumbing

## Ordered checklist

### 1. Data

- Validated examples: `10000`
- Malformed examples: `0`
- Prompt-mask failures: `0`
- Target-label failures: `0`
- Padding failures: `0`
- Prompts not ending in `<sep>`: `0`
- Verdict: `PASS` for structural correctness. Semantic alignment remains a dataset-quality limitation.

### 2. Loss and optimization

- Random baseline expectation from Phase 7: `log(50262) = 10.825005`
- Two-example overfit: `PASS` at loss `0.016043`.
- Hundred-example overfit: `PASS` with `100/100` exact generations.
- Finite, nonzero gradients on the selected checkpoint: `True`
- Verdict: `PASS`; optimizer and backward path can fit the task.

### 3. Causal masking

- Maximum earlier-logit change after mutating future tokens: `0.000000000`
- Verdict: `PASS`; future target tokens do not leak backward.

### 4. Label shift

- Model loss: `0.640527725`
- Independently recomputed `logits[:, :-1]` vs `labels[:, 1:]` loss: `0.640527725`
- Absolute difference: `0.000000000`
- Verdict: `PASS`; each position predicts the next token.

### 5. Generation prompt

- All `10000` prompts end at `<sep>` and all prompt labels are ignored.
- Evaluation passes only `input_ids[:prompt_length]`; no reference target is supplied.
- Verdict: `PASS`; training and inference prompt boundaries match.

## Quantified bottlenecks

- Model parameters: `16,047,872` (`1,783.1` per training pair).
- GPT-2 vocabulary: `50,262` tokens; only `3,876` appear in the 10k target set.
- English fragmentation: `1.145` BPE tokens/word.
- German fragmentation: `2.436` BPE tokens/word (`2.13×` English).
- Best validation point: step `3000`, train loss `1.057612`, validation loss `1.613378`.
- Final point: step `10000`, train loss `0.228019`, validation loss `1.964270`.
- Post-best validation degradation: `+0.350892` while train loss changes `-0.829593`.

## Failure hierarchy

1. `DATA REGIME`: 9,000 training pairs are too few for a scratch 16M-parameter translation model.
2. `TOKENIZER MISMATCH`: the English-centric 50k GPT-2 vocabulary fragments German and spends output capacity on mostly unused tokens.
3. `OVERFITTING`: validation cross-entropy bottoms near step 3,000 while training loss keeps falling.
4. `EXPOSURE BIAS`: teacher-forced token accuracy does not prevent autoregressive mistakes from changing later context.
5. `REFERENCE NOISE`: structurally clean pairs can still contain awkward or imperfect German, limiting the attainable target distribution.

## Phase 13 decision

Keep the verified data/masking/loss code fixed. Change one generalization variable at a time: early stopping and learning-rate decay first, then tokenizer vocabulary, then data scale/model size.
