"""Phase 3 gates: alignment, boundaries, split hygiene, determinism."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from reproduce_gpt2.src import dataset as ds
from reproduce_gpt2.src.tokenizer import EOT_ID, EOT_TOKEN, decode, encode

DOCS = [{"text": f"Document number {i}. It has a little prose in it, and a second sentence."}
        for i in range(200)]


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("tok")
    meta = ds.build_token_stream(iter(DOCS), out, val_permille=100, seed=7)
    return out, meta


def test_target_is_input_shifted_by_exactly_one(built):
    out, _ = built
    data = ds.load_split(out, "train")
    x, y, offsets = ds.get_batch(data, batch_size=8, block_size=16, seed=0)
    for i, o in enumerate(offsets):
        assert np.array_equal(x[i, 1:], y[i, :-1])
        assert y[i, -1] == data[o + 16]
        assert np.array_equal(x[i], np.asarray(data[o:o + 16], dtype=np.int64))


def test_every_document_is_preceded_by_eot(built):
    out, meta = built
    total_eot = sum(int((np.asarray(ds.load_split(out, s)) == EOT_ID).sum()) for s in ("train", "val"))
    assert total_eot == meta["documents_read"] == len(DOCS)


def test_split_is_by_document_and_disjoint():
    # A document index must resolve to exactly one split, always.
    assignments = [ds.split_of(i, 100, 7) for i in range(5000)]
    assert set(assignments) == {"train", "val"}
    for i in range(5000):
        assert ds.split_of(i, 100, 7) == assignments[i]
    # and the rate is near the requested 10%
    assert 0.05 < assignments.count("val") / len(assignments) < 0.16


def test_split_rule_is_not_correlated_with_corpus_order():
    # Modulo of the index would put every 10th document in validation; a web
    # corpus ordered by crawl could then send a whole domain to one side.
    val_idx = [i for i in range(2000) if ds.split_of(i, 100, 7) == "val"]
    gaps = np.diff(val_idx)
    assert len(set(gaps.tolist())) > 5, "validation indices look periodic"


def test_batch_is_deterministic_under_seed(built):
    out, _ = built
    data = ds.load_split(out, "train")
    a = ds.get_batch(data, 4, 16, seed=123)
    b = ds.get_batch(data, 4, 16, seed=123)
    assert a[2] == b[2] and np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    c = ds.get_batch(data, 4, 16, seed=124)
    assert a[2] != c[2]


def test_deterministic_windows_do_not_overlap(built):
    out, _ = built
    data = ds.load_split(out, "val")
    offs = ds.deterministic_windows(data, 8)
    assert offs == sorted(offs)
    assert all(b - a == 8 for a, b in zip(offs, offs[1:]))
    assert offs[-1] + 8 + 1 <= len(data)


def test_literal_eot_in_text_cannot_forge_a_boundary(tmp_path):
    hostile = [{"text": f"before {EOT_TOKEN} after"}]
    meta = ds.build_token_stream(iter(hostile), tmp_path, val_permille=0, seed=7)
    assert meta["documents_with_literal_eot_neutralized"] == 1
    stream = np.asarray(ds.load_split(tmp_path, "train"))
    # exactly one EOT: the one this module prepended, at position 0
    assert int((stream == EOT_ID).sum()) == 1 and stream[0] == EOT_ID


def test_window_decodes_back_to_readable_text(built):
    out, _ = built
    data = ds.load_split(out, "train")
    x, _, _ = ds.get_batch(data, 1, 24, seed=5)
    assert "Document number" in decode(x[0].tolist())


def test_meta_records_the_three_explicit_decisions(built):
    _, meta = built
    assert meta["eot_placement"] == "prepended to every document"
    assert "packed contiguously" in meta["packing"]
    assert meta["split_rule"].startswith("blake2b")
    assert meta["dtype"] == "uint16" and meta["vocab_size"] == 50257
