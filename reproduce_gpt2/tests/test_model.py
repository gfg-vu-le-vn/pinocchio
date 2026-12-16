"""Phase 5/6 gates as unit tests (CPU, tiny config)."""
import math, sys
from pathlib import Path
import torch
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from reproduce_gpt2.src.model import GPT, GPTConfig

CFG = GPTConfig(block_size=32, n_layer=2, n_head=2, n_embd=64)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return GPT(CFG).eval()


def test_embeddings_are_tied_by_default(model):
    assert model.lm_head.weight is model.transformer.wte.weight


def test_untied_is_available_and_distinct():
    m = GPT(GPTConfig(block_size=32, n_layer=2, n_head=2, n_embd=64, tie_embeddings=False))
    assert m.lm_head.weight is not m.transformer.wte.weight


def test_initial_loss_near_log_vocab_with_independent_targets(model):
    x = torch.randint(0, CFG.vocab_size, (4, 32))
    y = torch.randint(0, CFG.vocab_size, (4, 32))
    with torch.no_grad():
        _, loss = model(x, y)
    assert abs(loss.item() - math.log(CFG.vocab_size)) < 0.5


def test_tying_creates_a_copy_prior(model):
    # Documents the trap: scoring targets == inputs reports a LOWER loss because
    # the residual stream carries wte[token]. Not a bug; a property to know.
    x = torch.randint(0, CFG.vocab_size, (4, 32))
    with torch.no_grad():
        _, self_loss = model(x, x)
        _, indep_loss = model(x, torch.randint(0, CFG.vocab_size, (4, 32)))
    assert self_loss.item() < indep_loss.item()


def test_attention_above_diagonal_is_exactly_zero(model):
    x = torch.randint(0, CFG.vocab_size, (2, 32))
    with torch.no_grad():
        _, _, atts = model(x, need_weights=True)
    upper = torch.triu(torch.ones(32, 32, dtype=torch.bool), diagonal=1)
    for att in atts:
        assert att[:, :, upper].abs().max().item() == 0.0
        assert torch.allclose(att.sum(-1), torch.ones_like(att.sum(-1)), atol=1e-5)


def test_future_token_cannot_change_earlier_logits(model):
    x = torch.randint(0, CFG.vocab_size, (2, 32))
    x2 = x.clone(); x2[:, -1] = (x2[:, -1] + 1) % CFG.vocab_size
    with torch.no_grad():
        a, _ = model(x); b, _ = model(x2)
    assert (a[:, :-1] - b[:, :-1]).abs().max().item() == 0.0
    assert (a[:, -1] - b[:, -1]).abs().max().item() > 0.0


def test_depth_scaled_residual_init():
    cfg = GPTConfig(block_size=32, n_layer=8, n_head=2, n_embd=64)
    m = GPT(cfg)
    expected = 0.02 / math.sqrt(2 * cfg.n_layer)
    for n, p in m.named_parameters():
        if n.endswith("c_proj.weight"):
            assert abs(p.std().item() - expected) < 0.3 * expected


def test_greedy_generation_is_deterministic(model):
    p = torch.randint(0, CFG.vocab_size, (1, 4))
    assert torch.equal(model.generate(p, 8, temperature=0.0),
                       model.generate(p, 8, temperature=0.0))


def test_sampling_is_reproducible_under_a_seed(model):
    p = torch.randint(0, CFG.vocab_size, (1, 4))
    a = model.generate(p, 8, temperature=0.9, top_k=20,
                       generator=torch.Generator().manual_seed(7))
    b = model.generate(p, 8, temperature=0.9, top_k=20,
                       generator=torch.Generator().manual_seed(7))
    assert torch.equal(a, b)


def test_block_size_is_enforced(model):
    with pytest.raises(AssertionError):
        model(torch.randint(0, CFG.vocab_size, (1, CFG.block_size + 1)))


def test_gradient_checkpointing_is_numerically_equivalent():
    # Checkpointing must change memory use only, never the math.
    torch.manual_seed(0)
    cfg = GPTConfig(block_size=32, n_layer=3, n_head=2, n_embd=64)
    a, b = GPT(cfg), GPT(cfg)
    b.load_state_dict(a.state_dict())
    b.grad_checkpoint = True
    a.train(); b.train()
    x = torch.randint(0, cfg.vocab_size, (2, 32))
    y = torch.randint(0, cfg.vocab_size, (2, 32))
    la = a(x, y)[1]; la.backward()
    lb = b(x, y)[1]; lb.backward()
    assert torch.allclose(la, lb, atol=1e-6)
    for (n, pa), pb in zip(a.named_parameters(), b.parameters()):
        assert torch.allclose(pa.grad, pb.grad, atol=1e-5), n
