# Phase 1.5 — Data repair

Generated 2026-09-22T03:51:11+00:00 by `src/repair_data.py`.

## Volume

| | Documents | Characters |
|---|---:|---:|
| In | 8,013,769 | 39,406,916,610 |
| Out | 7,986,661 | 40,038,648,723 |
| Delta | -27,108 (-0.34%) | 631,732,113 (+1.60%) |

## Removed, by reason

| Reason | Documents | Share of input |
|---|---:|---:|
| below_english_stopword_floor | 26,852 | 0.335% |
| no_words | 177 | 0.002% |
| exact_duplicate_after_repair | 64 | 0.001% |
| too_short_after_repair | 15 | 0.000% |

## Repairs applied

| Repair | Count |
|---|---:|
| documents_changed | 1,840,724 |
| boilerplate_lines_removed | 715,374 |
| documents_with_boilerplate | 357,955 |
| encoding_repaired | 69,400 |
| markup_stripped | 58,983 |

## Thresholds

| Setting | Value |
|---|---|
| min_chars | 200 |
| min_english_stopword_ratio | 0.1 |
| max_boilerplate_line_chars | 120 |
| fuzzy_dedup | not applied -- Phase 1 measured max 8-gram overlap 0.2583, so any threshold in the usual 0.5-0.8 range removes nothing |

## Hashes

- output sha256: `skipped (>2GB)`
- output path: `data/repaired/openwebtext_full.jsonl`

