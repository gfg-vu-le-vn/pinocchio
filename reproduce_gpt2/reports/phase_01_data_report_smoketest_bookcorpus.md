# Phase 1 — Become One With the Data: BookCorpus (shape robustness test)

Generated 2026-09-21T09:06:45+00:00 by `src/inspect_data.py`.

## Corpus provenance

| Field | Value |
|---|---|
| Name | BookCorpus (shape robustness test) |
| Path | `/media/vule/data/pinocchio/gpt1_data/raw/pretrain/bookcorpus_train.jsonl` |
| Documents read | 30,000 (capped by --limit) |
| Raw characters | 2,004,755 |

## Length distributions

| Unit | min | p25 | median | p75 | p99 | max |
|---|---:|---:|---:|---:|---:|---:|
| Characters per document | 1 | 34 | 59 | 90 | 204 | 389 |
| Words per document | 0 | 6 | 11 | 17 | 38 | 79 |
| Characters per line | 1 | 34 | 59 | 90 | 204 | 389 |

## Phase 1 checks

| Check | Finding |
|---|---|
| Encoding — mojibake | 0 (0.00%) of documents; 0 occurrences |
| Encoding — U+FFFD replacement char | 0 (0.00%) |
| Encoding — control characters | 0 (0.00%) |
| Encoding — not NFC-normalized | 0 (0.00%) |
| Markup — HTML tags/entities | 0 (0.00%) |
| Markup — Markdown links/headings | 0 (0.00%) |
| Markup — code-shaped text | 0 (0.00%) |
| Markup — contains a URL | 0 (0.00%); 0 URLs total |
| Boilerplate — nav/cookie/legal phrases | 18 (0.06%) |
| Duplicates — exact documents | 28,124 unique of 30,000; 1,876 redundant copies |
| Duplicates — repeated lines (≥20 chars, ≥2×) | 40 in top-40 |
| Language — English stopword ratio | median 0.525 (p01 0.000) |
| Language — documents below 10% stopwords | 1,330 (4.43%) |
| Language — non-ASCII character ratio | median 0.0000, p99 0.0000 |
| Quality — very short (<200 chars) | 29,661 (98.87%) |
| Quality — digit-heavy (>20% digits) | 0 (0.00%) |
| Quality — shouting (>30% uppercase) | 0 (0.00%) |
| Quality — 10+ repeated-character runs | 0 (0.00%) |
| Quality — no terminal punctuation (truncation) | 2 (0.01%) |

## Near-duplicate probe (word 8-grams)

Over the first 2,956 documents, fraction of each document's word 8-grams already seen in an earlier document:

- median 0.0000, p75 0.0000, p95 0.0000, p99 0.0000, max 1.0000
- 0.27% of documents share at least one 8-gram with an earlier document
- 0.03% of documents overlap an earlier document by more than half their 8-grams

This is a **measurement**, not a threshold. Phase 1.5 chooses the fuzzy deduplication cutoff from this distribution; the same normalized-8-gram machinery is reused in Phase 17 for evaluation-set contamination.

## Most repeated lines

| Count | Line |
|---:|---|
| 22 | `she shook her head .` |
| 20 | ``` what 's wrong ? ''` |
| 18 | ``` what do you mean ? ''` |
| 11 | ``` what 's that ? ''` |
| 7 | `megan shook her head .` |
| 7 | ``` are you okay ? ''` |
| 6 | ``` what happened ? ''` |
| 6 | ``` you 're welcome . ''` |
| 6 | `megan 's eyes widened .` |
| 6 | ``` what do you mean ?` |
| 6 | ``` what do you think ? ''` |
| 5 | ``` are you all right ? ''` |
| 5 | `his brows rose in surprise .` |
| 5 | ``` i love you , too . ''` |
| 5 | ``` what are you talking about ? ''` |
| 4 | `emma rolled her eyes .` |
| 4 | `emma shook her head .` |
| 4 | ``` everything okay ? ''` |
| 4 | ``` are you sure ? ''` |
| 4 | `pesh shook his head .` |
| 4 | ``` oh , '' she murmured .` |
| 4 | ``` what are you doing ? ''` |
| 4 | `she rolled her eyes .` |
| 4 | ``` where are we going ? ''` |
| 4 | ``` what 's going on ? ''` |

## Observed failure modes (examples)

### boilerplate (18 documents)

- doc #2397: `after deciding that the grilled chicken salad was about the most appealing item in the food line , she grabbed a drink and some of the freshly baked chocolate chip cookies .`
- doc #4897: `i 'm so glad i get to share this with you . ''`
- doc #17018: `´´ super , '' emerson grins , snatching away the bag of milano cookies i 've been noshing on .`

### very_short (29,661 documents)

- doc #0: `usually , he would be tearing around the living room , playing with his toys .`
- doc #1: `but just one look at a minion sent him practically catatonic .`
- doc #2: `that had been megan 's plan when she got him dressed earlier .`

### truncated (2 documents)

- doc #6985: `next time , i 'll make sure someone else comes , so i do n't need eye bleach to wipe that out of my memory. ´´`
- doc #9769: `i was in the shadows sort of , behind this huge potted plant , when she came back followed by the rest of the band , and the ass**le. ´´`

### low_stopword (1,330 documents)

- doc #42: `´´ beau ? ''`
- doc #50: `´´ heawy ? ''`
- doc #55: `´´ ready ? ''`

## Manual inspection

Automated counts locate suspicion; they do not replace reading. See the companion dump next to this report and record, by hand, whether the sampled documents read as whole documents or as scraped fragments.

