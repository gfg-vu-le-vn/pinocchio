# Phase 9.1: CoLA-Style Zero-Shot Grammaticality

Checkpoint: `phase7_wikitext2_small_best.pt`. Validation: strict leakage-free CoLA (1,023 examples).

Score each sentence by mean next-token log-probability, then predict grammatical when `score ≥ τ`. `τ` is selected to maximize MCC on this validation split; the model receives no classifier head or updates.

- Threshold τ: `-9.918878`
- Calibration MCC: `0.1041`
- Predicted grammatical: `649/1,023`
- Gold grammatical: `705/1,023`
