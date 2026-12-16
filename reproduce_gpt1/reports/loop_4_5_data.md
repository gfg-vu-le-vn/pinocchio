# Loop 4.5 Data Preparation

Leading word: **corpus scaling**. Loop 4.5 changes the pretraining stream while holding the Loop 4 model fixed.

## Provenance

The two files are the original sentence-form BookCorpus payload mirrored by the historical Hugging Face loader. Their SHA-256 hashes match the public mirror. The source contains exactly 74,004,228 nonblank sentences but no book identifiers or blank boundary markers, so original document boundaries cannot be reconstructed.

- `books_large_p1.txt`: `ff8b0e8caf20ebce80f50e75d8db64ec9ae5359d5eaaf2adf1d3b5687125630a`
- `books_large_p2.txt`: `567f67a0f8076ced662f849e320dc9c1aee9300710e08e086bd60b906f0b4369`

## Repair

- Source sentences: 74,004,228
- Kept sentences: 48,219,033
- Removed sentences: 25,785,195
- Removed reasons: `{"control_character": 1986, "duplicate_line": 25778333, "html_tag": 4826, "too_long": 50}`
- External WikiText-103 validation keys checked: 2,180
- Matching training sentences excluded: 0
- Exact normalized lines of at least six whitespace tokens are deduplicated with 128-bit BLAKE2b fingerprints (birthday-collision probability below 1e-22 at this corpus size).
- Kept whitespace-token lengths: p50=11, p90=25, p99=43.

## Token stream

Retained BPE tokens: 724,611,360

Training BPE tokens: 724,366,347

Held-out BookCorpus validation tokens: 244,971

Training/validation packed windows: 5,615,243 / 1,899

Token-cache SHA-256: `07134c5351423848ff6a708cdf4b085e895f63ace9af37f32e19c764529ac9a1`

Each normalized sentence is followed by a newline before GPT-2 BPE encoding. The cache is a continuous packed stream; it cannot mark book boundaries because the distributed sentence files do not contain them. The final 1,899 packed windows (244,971 tokens) are a disjoint in-domain validation tail and are excluded from training. This matches Loop 4's evaluated validation-window count. Loop 4's repaired WikiText-103 validation stream is retained as an external domain-shift diagnostic, not for checkpoint selection.

## Use limitations

BookCorpus has documented copyright restrictions in constituent books, thousands of duplicated books, strong genre skew, and potentially problematic content. This local educational reproduction does not redistribute the source or repaired text. Line deduplication reduces repeated sentences but cannot identify duplicate books without book boundaries.
