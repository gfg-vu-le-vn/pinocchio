"""Phase 4/8 gates."""
import math, sys
from pathlib import Path
import numpy as np
import torch
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from reproduce_gpt2.src import baselines as bl
from reproduce_gpt2.src import evaluate as ev
from reproduce_gpt2.src.model import GPT, GPTConfig
from reproduce_gpt2.src.tokenizer import VOCAB_SIZE

CFG = GPTConfig(block_size=64, n_layer=2, n_head=2, n_embd=64)


def test_uniform_baseline_is_exactly_log_vocab():
    r = bl.uniform_baseline()
    assert abs(r["cross_entropy"] - math.log(VOCAB_SIZE)) < 1e-12
    assert abs(r["perplexity"] - VOCAB_SIZE) < 1e-6


def test_unigram_beats_uniform_on_skewed_data():
    rng = np.random.default_rng(0)
    train = rng.choice(np.arange(50), size=20000, p=np.linspace(2, 1, 50) / np.linspace(2, 1, 50).sum()).astype(np.uint16)
    val = rng.choice(np.arange(50), size=2000, p=np.linspace(2, 1, 50) / np.linspace(2, 1, 50).sum()).astype(np.uint16)
    assert bl.unigram_baseline(train, val)["cross_entropy"] < bl.uniform_baseline()["cross_entropy"]


def test_bigram_beats_unigram_when_data_has_order():
    # A strictly cyclic stream: the previous token determines the next exactly,
    # so a bigram model must do far better than a frequency table.
    seq = np.tile(np.arange(20, dtype=np.uint16), 3000)
    assert bl.bigram_baseline(seq, seq)["cross_entropy"] < bl.unigram_baseline(seq, seq)["cross_entropy"]


def test_bigram_never_returns_infinite_loss_on_unseen_pairs():
    train = np.arange(100, dtype=np.uint16).repeat(50)
    val = np.random.default_rng(1).integers(0, 100, 500).astype(np.uint16)
    assert math.isfinite(bl.bigram_baseline(train, val)["cross_entropy"])


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return GPT(CFG).eval()


def test_token_logprobs_length_is_one_less_than_input(model):
    ids = [1, 2, 3, 4, 5]
    assert len(ev.token_logprobs(model, ids, "cpu")) == len(ids) - 1


def test_token_logprobs_are_negative(model):
    assert (ev.token_logprobs(model, [10, 20, 30, 40], "cpu") <= 0).all()


def test_sequence_logprob_matches_perplexity_identity(model):
    r = ev.sequence_logprob(model, "hello world of tokens", "cpu")
    assert abs(r["perplexity"] - math.exp(-r["mean_logprob"])) < 1e-6


def test_score_continuations_scores_only_the_candidate(model):
    out = ev.score_continuations(model, "the capital of", [" Paris", " a much longer candidate here"], "cpu")
    assert out[0]["n_tokens"] < out[1]["n_tokens"]
    # total favours short candidates; mean removes that bias. Both must be present
    # so a phase can state which normalization it used.
    assert {"total_logprob", "mean_logprob", "n_tokens"} <= set(out[0])


def test_pick_normalizations_can_disagree():
    scored = [{"candidate": "a", "total_logprob": -5.0, "mean_logprob": -5.0, "n_tokens": 1},
              {"candidate": "b", "total_logprob": -8.0, "mean_logprob": -2.0, "n_tokens": 4}]
    assert ev.pick(scored, "total")["candidate"] == "a"
    assert ev.pick(scored, "mean")["candidate"] == "b"


def test_greedy_generation_is_reproducible(model):
    a = ev.generate(model, "the", 6, temperature=0.0, device="cpu")
    b = ev.generate(model, "the", 6, temperature=0.0, device="cpu")
    assert a == b


def test_ngram_overlap_detects_itself_and_ignores_unrelated():
    t = "the quick brown fox jumps over the lazy dog again and again today"
    assert len(ev.normalized_ngrams(t, 8) & ev.normalized_ngrams(t, 8)) > 0
    assert not (ev.normalized_ngrams(t, 8) & ev.normalized_ngrams("completely different words here with nothing shared at all ok", 8))


def test_eval_run_records_required_provenance(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "REPORTS_DIR", tmp_path)
    run = ev.EvalRun(task="t", checkpoint="c", checkpoint_sha256="a"*64,
                     tokenizer_sha256="b"*64, prompt_format="{q}",
                     decoding={"greedy": True}, n_evaluated=10,
                     metric_implementation="exact match")
    p = run.save("x", predictions=[{"i": 0}])
    assert p.exists() and (tmp_path / "x_predictions.jsonl").exists()
