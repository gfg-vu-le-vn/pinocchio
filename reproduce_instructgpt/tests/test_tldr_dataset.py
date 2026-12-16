"""The five TL;DR preprocessing rules, pinned so a library upgrade cannot move them."""
import pytest

from reproduce_instructgpt.src import tldr_dataset as td
from reproduce_instructgpt.src.tldr_dataset import PAD_ID, TLDR


@pytest.fixture(scope="module")
def tok():
    return td.load_tokenizer()


def post(body: str, summary: str = "a short summary") -> dict:
    return {"subreddit": "test", "title": "A title", "post": body, "summary": summary}


def test_pad_is_the_added_token(tok):
    assert tok.pad_token == "[PAD]" and tok.pad_token_id == PAD_ID == 50277


def test_rule1_query_left_padded_joint_right_padded(tok):
    y = td.process_sft(post("Short post."), tok)
    assert len(y["query_token"]) == TLDR.length
    assert y["query_token"][0] == PAD_ID and y["query_token"][-1] != PAD_ID      # LEFT
    joint = y["query_reference_response_token"]
    assert len(joint) == TLDR.max_sft_query_response_length
    assert joint[0] != PAD_ID and joint[-1] == PAD_ID                            # RIGHT


def test_rule2_long_summary_loses_eos(tok):
    short = td.process_sft(post("Body.", "brief"), tok)
    long_ = td.process_sft(post("Body.", "word " * 80), tok)
    assert tok.eos_token_id in short["reference_response_token"]
    assert tok.eos_token_id not in long_["reference_response_token"]
    assert len(long_["reference_response_token"]) == TLDR.max_sft_response_length


def test_rule2_response_gets_a_leading_space(tok):
    y = td.process_sft(post("Body.", "no space here"), tok)
    assert y["reference_response"].startswith(" no space here")
    assert y["reference_response"].endswith("<|endoftext|>")


def test_rule3_query_truncates_at_paragraph_boundaries(tok):
    paragraphs = [f"Paragraph {i}. " + "filler words " * 30 for i in range(12)]
    y = td.process_sft(post("\n".join(paragraphs)), tok)
    assert sum(t != PAD_ID for t in y["query_token"]) <= TLDR.length
    body = y["query"].split("POST: ", 1)[1].rsplit("\n\nTL;DR:", 1)[0]
    # the kept body is a whole-paragraph prefix of the original
    assert "\n".join(paragraphs).startswith(body)
    assert body.count("Paragraph") < len(paragraphs)


def test_rule4_label_masks_exactly_the_query_positions(tok):
    y = td.process_sft(post("A plain post without apostrophes."), tok)
    n_query = sum(t != PAD_ID for t in y["query_token"])
    label = y["query_reference_response_token_response_label"]
    assert all(t == PAD_ID for t in label[:n_query])
    assert label[n_query:n_query + 3] == y["query_reference_response_token"][n_query:n_query + 3]


def test_rule5_nplus_compat_removes_space_before_apostrophe(tok, monkeypatch):
    body = "She said 'she' was fine."
    monkeypatch.setattr(td, "N_PLUS_COMPAT", True)
    damaged = td.process_sft(post(body), tok)["query"]
    monkeypatch.setattr(td, "N_PLUS_COMPAT", False)
    faithful = td.process_sft(post(body), tok)["query"]
    assert "said'she'" in damaged
    assert "said 'she'" in faithful
