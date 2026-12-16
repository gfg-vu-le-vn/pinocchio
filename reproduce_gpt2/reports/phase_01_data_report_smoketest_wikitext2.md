# Phase 1 — Become One With the Data: WikiText-2 raw train (offline smoke test)

Generated 2026-09-21T09:06:10+00:00 by `src/inspect_data.py`.

## Corpus provenance

| Field | Value |
|---|---|
| Name | WikiText-2 raw train (offline smoke test) |
| Path | `/media/vule/data/pinocchio/gpt1_data/raw/pretrain/wikitext2_train.jsonl` |
| Documents read | 20,000 (capped by --limit) |
| Raw characters | 9,086,205 |

## Length distributions

| Unit | min | p25 | median | p75 | p99 | max |
|---|---:|---:|---:|---:|---:|---:|
| Characters per document | 3 | 34 | 394 | 738 | 1,681 | 3,691 |
| Words per document | 0 | 3 | 61 | 117 | 270 | 583 |
| Characters per line | 3 | 34 | 394 | 738 | 1,681 | 3,691 |

## Phase 1 checks

| Check | Finding |
|---|---|
| Encoding — mojibake | 0 (0.00%) of documents; 0 occurrences |
| Encoding — U+FFFD replacement char | 1 (0.01%) |
| Encoding — control characters | 0 (0.00%) |
| Encoding — not NFC-normalized | 0 (0.00%) |
| Markup — HTML tags/entities | 1 (0.01%) |
| Markup — Markdown links/headings | 0 (0.00%) |
| Markup — code-shaped text | 0 (0.00%) |
| Markup — contains a URL | 0 (0.00%); 0 URLs total |
| Boilerplate — nav/cookie/legal phrases | 42 (0.21%) |
| Duplicates — exact documents | 18,062 unique of 20,000; 1,938 redundant copies |
| Duplicates — repeated lines (≥20 chars, ≥2×) | 40 in top-40 |
| Language — English stopword ratio | median 0.400 (p01 0.000) |
| Language — documents below 10% stopwords | 4,642 (23.21%) |
| Language — non-ASCII character ratio | median 0.0000, p99 0.0370 |
| Quality — very short (<200 chars) | 8,069 (40.34%) |
| Quality — digit-heavy (>20% digits) | 127 (0.64%) |
| Quality — shouting (>30% uppercase) | 1 (0.01%) |
| Quality — 10+ repeated-character runs | 0 (0.00%) |
| Quality — no terminal punctuation (truncation) | 7,072 (35.36%) |

## Near-duplicate probe (word 8-grams)

Over the first 3,379 documents, fraction of each document's word 8-grams already seen in an earlier document:

- median 0.0000, p75 0.0000, p95 0.0115, p99 0.1250, max 1.0000
- 6.66% of documents share at least one 8-gram with an earlier document
- 0.06% of documents overlap an earlier document by more than half their 8-grams

This is a **measurement**, not a threshold. Phase 1.5 chooses the fuzzy deduplication cutoff from this distribution; the same normalized-8-gram machinery is reused in Phase 17 for evaluation-set contamination.

## Most repeated lines

| Count | Line |
|---:|---|
| 26 | `= = Route description = =` |
| 24 | `= = Track listing = =` |
| 22 | `= = Critical reception = =` |
| 22 | `= = Personal life = =` |
| 22 | `= = Credits and personnel = =` |
| 19 | `= = Major intersections = =` |
| 18 | `= = Meteorological history = =` |
| 14 | `= = Chart performance = =` |
| 14 | `= = Certifications = =` |
| 11 | `= = Service history = =` |
| 11 | `= = Charts and certifications = =` |
| 11 | `= = Release history = =` |
| 11 | `= = = Background = = =` |
| 11 | `= = = Critical reception = = =` |
| 10 | `= = Career statistics = =` |
| 10 | `= = Characteristics = =` |
| 10 | `= = = Critical response = = =` |
| 10 | `= = Release and reception = =` |
| 9 | `= = Distribution and habitat = =` |
| 9 | `= = Live performances = =` |
| 9 | `= = Cultural references = =` |
| 8 | `= = Background and release = =` |
| 8 | `= = Design and construction = =` |
| 8 | `= = Demographics = =` |
| 7 | `= = = Early career = = =` |

## Observed failure modes (examples)

### replacement_char (1 documents)

- doc #62: ` " Machinery was made for manufacturing percussion caps and small arms , and both were turned out in small quantity , but of excellent quality . Lead mines were opened and worked , and a chemical laboratory was established and successfully operated in aid of the Ordnance Department and in the manufa`

### html (1 documents)

- doc #18099: ` <formula> `

### boilerplate (42 documents)

- doc #121: ` In 1940 , the Barker 's live @-@ in maid retired , and Dorothy Barker closed her school at the back of the house in The Waldrons . She continued to supervise the household , and to give both her mother and sister the care they needed . Dorothy and her sister collaborated upon only two books : Our D`
- doc #1031: ` Franjo Klein , a Vienna @-@ born Zagreb architect , was commissioned to build the synagogue . Klein , a representative of romantic historicism , modeled the building on the Viennese Leopoldstädter Tempel ( 1858 ) , a Moorish Revival temple designed by Ludwig Förster . It became a prototype for syna`
- doc #1331: ` In Britain , these tombs were typically located on prominent hills and slopes overlooking the surrounding landscape , perhaps at the junction between different territories . Archaeologist Caroline Malone noted that the tombs would have served as one of a variety of markers in the landscape that con`

### very_short (8,069 documents)

- doc #0: ` = Valkyria Chronicles III = `
- doc #4: ` = = Gameplay = = `
- doc #8: ` = = Plot = = `

### digit_heavy (127 documents)

- doc #49: ` M1822 .69 cal ( flintlock ) 5 @,@ 625 `
- doc #52: ` M1855 .58 cal rifle @-@ muskets 900 `
- doc #53: ` M1817 common rifles 125 `

### shouting (1 documents)

- doc #5557: ` Published by Beyoncé Publishing ( ASCAP ) , Hitco South South ( ASCAP ) — all rights administered by Music of Windswept ( ASCAP ) — , EMI Blackwood Music Inc . OBO Itself ( BMI ) , Dam Rich Music ( BMI ) , EMI April Music Inc . OBO Itself ( BMI ) , Carter Boyd Publishing ( ASCAP ) and Unichappell M`

### truncated (7,072 documents)

- doc #0: ` = Valkyria Chronicles III = `
- doc #4: ` = = Gameplay = = `
- doc #8: ` = = Plot = = `

### low_stopword (4,642 documents)

- doc #0: ` = Valkyria Chronicles III = `
- doc #4: ` = = Gameplay = = `
- doc #8: ` = = Plot = = `

## Manual inspection

Automated counts locate suspicion; they do not replace reading. See the companion dump next to this report and record, by hand, whether the sampled documents read as whole documents or as scraped fragments.

