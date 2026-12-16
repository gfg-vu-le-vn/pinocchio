"""Phase 2 -- Byte-level BPE tokenizer.

Loop 1 deliberately reuses the *published* GPT-2 tokenizer rather than training
BPE locally, so that model and data bugs are never mixed with tokenizer-training
bugs. Reproducing GPT-2's BPE training procedure is a later controlled layer.

Why byte-level BPE at all (paper section 2.2): a general language model should
be able to assign probability to *any* string. Word-level vocabularies need an
unknown-word token, which makes some strings unrepresentable. Raw UTF-8 bytes
are fully general but give a 256-symbol vocabulary with very long sequences.
Byte-level BPE keeps the "every string is representable" guarantee -- there is
no ordinary unknown token -- while merging frequent byte sequences so common
words cost one token.

The paper also blocks BPE from merging across character categories, with an
exception for spaces, so vocabulary capacity is not spent on `dog.` `dog!`
`dog?` as separate entries alongside `dog`.

Everything here runs offline from the local Hugging Face cache.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

VOCAB_SIZE = 50257          # paper section 2.2
EOT_TOKEN = "<|endoftext|>"
EOT_ID = 50256              # also the document-boundary token used in Phase 3

_HF_CACHE = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
_GPT2_CACHE = _HF_CACHE / "hub" / "models--gpt2" / "snapshots"


def _local_snapshot() -> Path:
    """Locate the cached GPT-2 tokenizer without touching the network.

    AutoTokenizer.from_pretrained('gpt2') fails offline because it also wants
    config.json, which the cache here does not carry; the tokenizer files alone
    are enough, so load them from the snapshot directory directly.
    """
    if not _GPT2_CACHE.is_dir():
        raise FileNotFoundError(
            f"no cached GPT-2 tokenizer under {_GPT2_CACHE}. With network access: "
            "python -c \"from transformers import GPT2TokenizerFast; "
            "GPT2TokenizerFast.from_pretrained('gpt2')\""
        )
    for snap in sorted(_GPT2_CACHE.iterdir()):
        if (snap / "vocab.json").exists() and (snap / "merges.txt").exists():
            return snap
    raise FileNotFoundError(f"no snapshot with vocab.json + merges.txt under {_GPT2_CACHE}")


@lru_cache(maxsize=1)
def load_tokenizer():
    from transformers import GPT2TokenizerFast

    tok = GPT2TokenizerFast.from_pretrained(str(_local_snapshot()))
    if tok.vocab_size != VOCAB_SIZE:
        raise RuntimeError(f"expected vocab_size {VOCAB_SIZE}, got {tok.vocab_size}")
    if tok.convert_tokens_to_ids(EOT_TOKEN) != EOT_ID:
        raise RuntimeError(f"{EOT_TOKEN} is not id {EOT_ID}")
    return tok


def encode(text: str) -> list[int]:
    """Encode document text. Never inserts special tokens -- Phase 3 owns
    document boundaries, so that where EOT appears is one explicit decision in
    one place rather than an implicit tokenizer side effect."""
    return load_tokenizer().encode(text)


def decode(ids: list[int]) -> str:
    return load_tokenizer().decode(ids)


def verify_roundtrip() -> dict[str, bool]:
    """The four gates Phase 2 requires. Returned as data so callers can report
    them rather than merely assert them."""
    ascii_text = "The quick brown fox jumps over the lazy dog. 1234567890"
    non_ascii = "naïve café — wörld 🚀 日本語 Привет ĳ ﬁ nbsp"
    # Every byte 0..255 must survive. Latin-1 maps bytes 1..255 onto codepoints
    # 1..255, which is the shortest way to build a string covering all of them.
    all_bytes = bytes(range(1, 256)).decode("latin-1")
    doc_boundary = f"first document{EOT_TOKEN}second document"

    return {
        "ascii_roundtrip": decode(encode(ascii_text)) == ascii_text,
        "non_ascii_roundtrip": decode(encode(non_ascii)) == non_ascii,
        "all_bytes_roundtrip": decode(encode(all_bytes)) == all_bytes,
        "eot_preserved": EOT_ID in encode(doc_boundary)
        and decode(encode(doc_boundary)) == doc_boundary,
        "no_unknown_token": load_tokenizer().unk_token in (None, EOT_TOKEN),
    }


if __name__ == "__main__":
    results = verify_roundtrip()
    width = max(len(k) for k in results)
    for name, ok in results.items():
        print(f"{name:<{width}}  {'PASS' if ok else 'FAIL'}")
    raise SystemExit(0 if all(results.values()) else 1)
