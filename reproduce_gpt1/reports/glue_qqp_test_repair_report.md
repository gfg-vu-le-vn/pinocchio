# GLUE Data Repair Report: qqp/test

Total rows read: 390,965
Rows kept: 385,238
Rows removed: 5,727
Duplicate rows observed: 5,627
Duplicate rate: 1.44%

## Removed Row Reasons

- duplicate_row: 5,627
- question1_html_tag: 48
- question2_html_tag: 44
- question1_control_character: 10
- question2_control_character: 4

## Known Limitation

The `html_tag` rule (same one used in Phase 1.5's pretraining-corpus filter)
has false positives on genuine content: WikiText had prose mentioning real
tags ("...and the < pre > tag."), and QQP has real tech questions that
mention actual tags ("What are the pros and <bold>cons</bold> of...", "Why
do we use <link> tag in HTML?", C++ header questions like "<algorithm>").
These are on-topic content, not corrupted scraped markup. Kept as-is per the
same call made for WikiText: impact stays negligible at every scale seen so
far (largest hit: QQP test, 106 / 390,965 rows, 0.03%).
