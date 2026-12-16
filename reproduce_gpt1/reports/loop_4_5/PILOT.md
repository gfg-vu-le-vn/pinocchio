# Loop 4.5 Protocol Pilots

Leading word: **domain shift**. This preserved pilot used Loop 4's WikiText-103
validation stream for early stopping while training on BookCorpus.

- Best external WikiText perplexity: 3,277.17 at step 4,000.
- Final external WikiText perplexity: 3,319.86 at step 5,500.
- The unchanged three-miss rule stopped before one BookCorpus epoch, after
  sampling only about 6% of the 5.6M shuffled chunks.
- BookCorpus train perplexity was already about 52, showing that optimization
  worked; the >3,000 external perplexity reflects distribution mismatch.

This run is diagnostic, not the official Loop 4.5 checkpoint. The official
run uses 1,899 disjoint packed BookCorpus validation windows for checkpoint
selection and reports WikiText perplexity separately as an external diagnostic.
The pilot checkpoints are retained with the
`loop4_5_large_bookcorpus_external_validation_pilot_*` prefix.

## Full-corpus exposure correction

A second pilot corrected the validation domain but retained the old
three-miss early-stopping rule. Its in-domain perplexity improved from
52,385.05 to 15.85 by step 4,500. We stopped it manually at step 4,600 after
noticing that this policy could terminate after seeing only a small fraction
of the new corpus: 4,600 batches cover about 5.2% of the 5,615,243 shuffled
training windows.

That checkpoint is also diagnostic, under the
`loop4_5_large_bookcorpus_in_domain_early_stop_pilot_best.pt` name. The
official run is budgeted for exactly 87,739 optimizer steps: one shuffled pass
over every training window. Early stopping is disabled, while the best
in-domain checkpoint is still selected every 500 steps. Thus “full corpus”
means every retained training token is exposed once, not merely that every
token was eligible to be sampled.
