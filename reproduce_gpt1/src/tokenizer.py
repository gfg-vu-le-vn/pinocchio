"""Phase 2 tokenizer for the GPT-1 reproduction.

Reuses the GPT-2 BPE tokenizer (via GPT2TokenizerFast) rather than training a
custom BPE from scratch -- matching the AIAYN project's
`training_format.load_gpt2_translation_tokenizer` pattern. The paper's own
tokenizer used a ~40,000-merge custom BPE; matching that exactly is a later
refinement, not a blocker for the first working loop.

Special tokens needed for GPT-1's fine-tuning input transformations:
  <pad>      -- padding
  <bos>      -- sequence start ("<start>" in the paper's own notation)
  <extract>  -- extractor token; its final hidden state feeds the classifier head
  <delim>    -- delimiter between sentence pairs (entailment, similarity, QA)
"""

from __future__ import annotations

from dataclasses import dataclass

from transformers import GPT2TokenizerFast


@dataclass(frozen=True)
class SpecialTokens:
    pad: str = "<pad>"
    bos: str = "<bos>"
    extract: str = "<extract>"
    delim: str = "<delim>"


def load_gpt1_tokenizer(
    tokenizer_name: str = "gpt2",
    special_tokens: SpecialTokens | None = None,
    local_files_only: bool = True,
) -> GPT2TokenizerFast:
    tokens = special_tokens or SpecialTokens()
    tokenizer = GPT2TokenizerFast.from_pretrained(
        tokenizer_name,
        local_files_only=local_files_only,
    )
    tokenizer.add_special_tokens(
        {
            "pad_token": tokens.pad,
            "bos_token": tokens.bos,
            "additional_special_tokens": [tokens.extract, tokens.delim],
        }
    )
    return tokenizer


def main() -> None:
    tokenizer = load_gpt1_tokenizer()
    tokens = SpecialTokens()

    print(f"vocab_size (incl. special tokens): {len(tokenizer)}")
    for name, tok in [("pad", tokens.pad), ("bos", tokens.bos), ("extract", tokens.extract), ("delim", tokens.delim)]:
        tok_id = tokenizer.convert_tokens_to_ids(tok)
        print(f"  {name}: {tok!r} -> id {tok_id}")

    samples = [
        "Homarus gammarus is a species of clawed lobster.",
        f"{tokens.bos} The cat sat on the mat . {tokens.extract}",
        f"{tokens.bos} A premise sentence . {tokens.delim} A hypothesis sentence . {tokens.extract}",
    ]
    print()
    for text in samples:
        ids = tokenizer.encode(text)
        decoded = tokenizer.decode(ids)
        round_trip_ok = decoded.strip() == text.strip()
        print(f"text:    {text!r}")
        print(f"ids:     {ids}")
        print(f"decoded: {decoded!r}")
        print(f"round trip ok: {round_trip_ok}")
        for tok in (tokens.bos, tokens.extract, tokens.delim):
            if tok in text:
                assert tokenizer.convert_tokens_to_ids(tok) in ids, f"{tok} did not survive tokenization"
        print()


if __name__ == "__main__":
    main()
