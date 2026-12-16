"""Phase 2 gates."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from reproduce_gpt2.src import tokenizer as tk


def test_vocab_size_is_paper_value():
    assert tk.load_tokenizer().vocab_size == 50257


def test_eot_id_is_50256():
    assert tk.load_tokenizer().convert_tokens_to_ids(tk.EOT_TOKEN) == 50256


def test_all_phase2_roundtrip_gates():
    results = tk.verify_roundtrip()
    assert all(results.values()), results


def test_every_byte_survives():
    text = bytes(range(1, 256)).decode("latin-1")
    assert tk.decode(tk.encode(text)) == text


def test_no_special_tokens_added_beyond_eot():
    # reproduce_gpt1 adds <pad>/<bos>/<extract>/<delim> for its fine-tuning
    # transformations. GPT-2 must NOT inherit them: the vocabulary is exactly
    # 50,257 and <|endoftext|> is the only special token.
    tok = tk.load_tokenizer()
    assert len(tok.get_vocab()) == 50257
    assert tok.all_special_tokens == [tk.EOT_TOKEN]
