# Phase 2 — Byte-level BPE tokenizer

Loop 1 reuses the **published** GPT-2 tokenizer so that model and data bugs are
never mixed with tokenizer-training bugs. Training BPE locally is a later
controlled layer.

| Property | Value |
|---|---|
| Vocabulary size | 50,257 (paper §2.2) |
| Document boundary token | `<|endoftext|>` = 50256 |
| Special tokens | ['<|endoftext|>'] |
| Unknown token | none — every byte sequence is representable |
| Source | local Hugging Face cache, offline |

## Required gates

| Gate | Result |
|---|---|
| ascii_roundtrip | PASS |
| non_ascii_roundtrip | PASS |
| all_bytes_roundtrip | PASS |
| eot_preserved | PASS |
| no_unknown_token | PASS |

## Inspected documents

### Document 0 — `0999049-cf978a7f8ecbf43416e69377c444de07`

- characters: 260  tokens: 56  chars/token: 4.64

```text
text   : 'Port-au-Prince, Haiti (CNN) -- Earthquake victims, writhing in pain and grasping at life, watched doctors and nurses walk away from a field hospital F'
ids    : [13924, 12, 559, 12, 35784, 11, 25051, 357, 18474, 8, 1377, 45591, 4970, 11, 1319, 44556, 287, 2356, 290, 44787] ...
pieces : ['Port', '-', 'au', '-', 'Prince', ',', 'ĠHaiti', 'Ġ(', 'CNN', ')', 'Ġ--', 'ĠEarthquake', 'Ġvictims', ',', 'Ġwr', 'ithing', 'Ġin', 'Ġpain', 'Ġand', 'Ġgrasping'] ...
decoded: 'Port-au-Prince, Haiti (CNN) -- Earthquake victims, writhing in pain and grasping at life, watched doctors and nurses walk away from a field hospital F'
roundtrip: True
```

### Document 1 — `0999069-934a8fc991351231250d373b06856284`

- characters: 260  tokens: 56  chars/token: 4.64

```text
text   : 'Today, Toyota announced changes in executives’ areas of responsibility, as well as personnel changes at the sub-executive managerial level. The most i'
ids    : [8888, 11, 20182, 3414, 2458, 287, 12353, 447, 247, 3006, 286, 5798, 11, 355, 880, 355, 8213, 2458, 379, 262] ...
pieces : ['Today', ',', 'ĠToyota', 'Ġannounced', 'Ġchanges', 'Ġin', 'Ġexecutives', 'âĢ', 'Ļ', 'Ġareas', 'Ġof', 'Ġresponsibility', ',', 'Ġas', 'Ġwell', 'Ġas', 'Ġpersonnel', 'Ġchanges', 'Ġat', 'Ġthe'] ...
decoded: 'Today, Toyota announced changes in executives’ areas of responsibility, as well as personnel changes at the sub-executive managerial level. The most i'
roundtrip: True
```

### Document 2 — `0999138-0b5843a57b29a3dec8fdd9306d3411f8`

- characters: 260  tokens: 54  chars/token: 4.81

```text
text   : 'Introduction\n\nOn Feb. 1, 2017, the United States led Coalition was accused by local activists and journalists that it had bombed the headquarters of t'
ids    : [21906, 198, 198, 2202, 3158, 13, 352, 11, 2177, 11, 262, 1578, 1829, 2957, 15135, 373, 5371, 416, 1957, 7941] ...
pieces : ['Introduction', 'Ċ', 'Ċ', 'On', 'ĠFeb', '.', 'Ġ1', ',', 'Ġ2017', ',', 'Ġthe', 'ĠUnited', 'ĠStates', 'Ġled', 'ĠCoalition', 'Ġwas', 'Ġaccused', 'Ġby', 'Ġlocal', 'Ġactivists'] ...
decoded: 'Introduction\n\nOn Feb. 1, 2017, the United States led Coalition was accused by local activists and journalists that it had bombed the headquarters of t'
roundtrip: True
```

## Compression on 500 repaired documents

| Metric | Value |
|---|---:|
| Characters | 2,475,293 |
| UTF-8 bytes | 2,496,460 |
| Tokens | 556,121 |
| chars / token | 4.451 |
| bytes / token | 4.489 |
| tokens / document | 1,112 |

A byte-level model would need ~4.49x more positions for the same text, which is
the cost byte-level BPE buys back while keeping full byte coverage.

## Character-category merges (paper §2.2)

The paper blocks BPE from merging across character categories, with an exception
for spaces, so vocabulary is not spent on many punctuation variants of one word.

```text
'dog'      -> [9703]  ['dog']
' dog'     -> [3290]  ['Ġdog']
' dog.'    -> [3290, 13]  ['Ġdog', '.']
' dog!'    -> [3290, 0]  ['Ġdog', '!']
' dog?'    -> [3290, 30]  ['Ġdog', '?']
' dogs'    -> [6844]  ['Ġdogs']
'Dog'      -> [32942]  ['Dog']
```

` dog` is one token; the punctuation stays separate rather than producing
` dog.`, ` dog!`, ` dog?` as distinct entries.

