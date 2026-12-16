# GLUE Data Repair Report: qqp/train

Total rows read: 363,846
Rows kept: 363,465
Rows removed: 381
Duplicate rows observed: 308
Duplicate rate: 0.08%

## Removed Row Reasons

- duplicate_row: 308
- question1_html_tag: 43
- question2_html_tag: 24
- question2_control_character: 8
- question1_control_character: 5

## Known Limitation

The `html_tag` rule (same one used in Phase 1.5's pretraining-corpus filter)
has false positives on genuine content: WikiText had prose mentioning real
tags ("...and the < pre > tag."), and QQP has real tech questions that
mention actual tags ("What are the pros and <bold>cons</bold> of...", "Why
do we use <link> tag in HTML?", C++ header questions like "<algorithm>").
These are on-topic content, not corrupted scraped markup. Kept as-is per the
same call made for WikiText: impact stays negligible at every scale seen so
far (largest hit: QQP test, 106 / 390,965 rows, 0.03%).
