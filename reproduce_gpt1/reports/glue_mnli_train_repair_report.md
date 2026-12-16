# GLUE Data Repair Report: mnli/train

Total rows read: 392,702
Rows kept: 392,561
Rows removed: 141
Duplicate rows observed: 134
Duplicate rate: 0.03%

## Removed Row Reasons

- duplicate_row: 134
- sentence2_html_tag: 4
- sentence1_replacement_character: 3

## Known Limitation

The `html_tag` rule (same one used in Phase 1.5's pretraining-corpus filter)
has false positives on genuine content: WikiText had prose mentioning real
tags ("...and the < pre > tag."), and QQP has real tech questions that
mention actual tags ("What are the pros and <bold>cons</bold> of...", "Why
do we use <link> tag in HTML?", C++ header questions like "<algorithm>").
These are on-topic content, not corrupted scraped markup. Kept as-is per the
same call made for WikiText: impact stays negligible at every scale seen so
far (largest hit: QQP test, 106 / 390,965 rows, 0.03%).
