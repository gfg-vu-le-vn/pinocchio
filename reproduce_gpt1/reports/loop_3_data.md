# Loop 3 Data Preparation

Leading word: **data scaling**. Loop 3 changes only pretraining data.

- Target train BPE tokens: 20,000,000
- Train stats: `{"control_character": 3, "duplicate_line": 9769, "eligible": 188389, "html_tag": 750, "mojibake_marker": 27, "read": 202823, "replacement_character": 1, "selected_bpe_tokens_lower_bound": 19999885, "selected_lines": 188388, "validation_overlap": 3884}`
- Validation stats: `{"duplicate_line": 24, "html_tag": 1, "kept": 2436, "read": 2461}`
- Exact normalized validation keys excluded from train: 2,180
