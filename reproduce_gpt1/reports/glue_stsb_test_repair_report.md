# GLUE Data Repair Report: stsb/test

Total rows read: 1,379
Rows kept: 1,376
Rows removed: 3
Duplicate rows observed: 1
Duplicate rate: 0.07%

## Removed Row Reasons

- duplicate_row: 1
- sentence1_html_tag: 1
- sentence2_html_tag: 1

## Known Limitation

The `html_tag` rule (same one used in Phase 1.5's pretraining-corpus filter)
has false positives on genuine content: WikiText had prose mentioning real
tags ("...and the < pre > tag."), and QQP has real tech questions that
mention actual tags ("What are the pros and <bold>cons</bold> of...", "Why
do we use <link> tag in HTML?", C++ header questions like "<algorithm>").
These are on-topic content, not corrupted scraped markup. Kept as-is per the
same call made for WikiText: impact stays negligible at every scale seen so
far (largest hit: QQP test, 106 / 390,965 rows, 0.03%).
