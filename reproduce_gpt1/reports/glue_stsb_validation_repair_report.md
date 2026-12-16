# GLUE Data Repair Report: stsb/validation

Total rows read: 1,500
Rows kept: 1,491
Rows removed: 9
Duplicate rows observed: 2
Duplicate rate: 0.13%

## Removed Row Reasons

- sentence1_html_tag: 4
- sentence2_html_tag: 4
- duplicate_row: 2

## Known Limitation

The `html_tag` rule (same one used in Phase 1.5's pretraining-corpus filter)
has false positives on genuine content: WikiText had prose mentioning real
tags ("...and the < pre > tag."), and QQP has real tech questions that
mention actual tags ("What are the pros and <bold>cons</bold> of...", "Why
do we use <link> tag in HTML?", C++ header questions like "<algorithm>").
These are on-topic content, not corrupted scraped markup. Kept as-is per the
same call made for WikiText: impact stays negligible at every scale seen so
far (largest hit: QQP test, 106 / 390,965 rows, 0.03%).
