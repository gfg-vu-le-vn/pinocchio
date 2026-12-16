# Phase 9.2: SST-2-Style Zero-Shot Sentiment

Checkpoint: `phase7_wikitext2_small_best.pt`. Validation: strict leakage-free SST-2 (872 examples).

Prompt: `<bos> review very`; predict positive when `P( positive | prompt) > P( negative | prompt)`. No classifier head, threshold calibration, or model updates.

- Zero-shot accuracy: `0.5092`
- Predicted positive: `862/872`
- Gold positive: `444/872`
- Token IDs: positive `3967`, negative `4633`
