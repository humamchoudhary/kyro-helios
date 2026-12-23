import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="KDA uses fla Triton kernels (CUDA only)"
)

from helios.models.blocks import DepthMixer, KimiDeltaAttention, rms_unit  # noqa: E402
from helios.models.config import HeliosConfig  # noqa: E402
from helios.models.model import HybridTransformer  # noqa: E402

DEVICE = "cuda"
VOCAB = 1000


def small_model(n_stages=2):
    config = HeliosConfig.from_dict(
        {
            "model": {"name": "helios", "variant": "test", "version": "0.0.0"},
            "architecture": {"dim": 128, "n_stages": n_stages},
            "attention": {"num_heads": 2, "sliding_window": {"window_size": 16}},
            "moe": {"num_experts": 4, "top_k": 2, "latent_dim": 64, "expert_hidden_dim": 128},
        }
    )
    return HybridTransformer(VOCAB, config).to(DEVICE)


def run(model, tokens):
    with torch.autocast(DEVICE, dtype=torch.bfloat16):
        return model(tokens)


def test_kda_adapter_shape_and_grad():
    torch.manual_seed(0)
    m = KimiDeltaAttention(128, num_heads=2).to(DEVICE)
    x = torch.randn(2, 64, 128, device=DEVICE, requires_grad=True)
    with torch.autocast(DEVICE, dtype=torch.bfloat16):
        y = m(x)
    assert y.shape == x.shape
    y.float().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_forward_backward_finite():
    torch.manual_seed(0)
    model = small_model()
    tokens = torch.randint(0, VOCAB, (2, 64), device=DEVICE)

    logits = run(model, tokens)
    assert logits.shape == (2, 64, VOCAB)
    assert torch.isfinite(logits).all()

    logits.float().mean().backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), name

    # Mixer queries start at zero but must receive gradient
    # (stages holds StageGroups; each StageGroup holds Stages, each with sublayers)
    q = model.stages[0].stages[0].sublayers[1].mixer.query
    assert q.grad is not None and q.grad.abs().sum() > 0


def test_causal():
    torch.manual_seed(0)
    model = small_model().eval()
    T, t = 64, 40
    a = torch.randint(0, VOCAB, (1, T), device=DEVICE)
    b = a.clone()
    b[0, t:] = torch.randint(0, VOCAB, (T - t,), device=DEVICE)

    with torch.no_grad():
        la, lb = run(model, a).float(), run(model, b).float()

    torch.testing.assert_close(la[:, :t], lb[:, :t], atol=2e-2, rtol=2e-2)
    assert not torch.allclose(la[:, t:], lb[:, t:], atol=2e-2)


def test_depth_weights_uniform_at_init():
    mixer = DepthMixer(32).to(DEVICE)
    outs = [torch.randn(2, 8, 32, device=DEVICE) for _ in range(5)]
    keys = [rms_unit(o) for o in outs]

    w = mixer.depth_weights(keys)
    torch.testing.assert_close(w, torch.full_like(w, 1 / 5))

    # At zero init the mix is the plain mean of the sources
    torch.testing.assert_close(mixer(outs, keys), torch.stack(outs).mean(0))


def test_depth_weights_learn():
    torch.manual_seed(0)
    model = small_model()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    tokens = torch.randint(0, VOCAB, (4, 32), device=DEVICE)

    for _ in range(50):
        logits = run(model, tokens[:, :-1])
        loss = torch.nn.functional.cross_entropy(
            logits.float().reshape(-1, VOCAB), tokens[:, 1:].reshape(-1)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    assert model.out_mixer.query.abs().max() > 0


def test_checkpoint_matches_and_saves_memory():
    torch.manual_seed(0)
    model = small_model(n_stages=3)
    tokens = torch.randint(0, VOCAB, (2, 512), device=DEVICE)

    def peak(use_ckpt):
        for m in model.modules():
            if isinstance(m, DepthMixer):
                m.use_checkpoint = use_ckpt
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        logits = run(model, tokens)
        logits.float().mean().backward()
        torch.cuda.synchronize()
        grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        return torch.cuda.max_memory_allocated() - base, grads

    mem_plain, g_plain = peak(False)
    mem_ckpt, g_ckpt = peak(True)

    assert mem_ckpt < mem_plain
    for n in g_plain:
        torch.testing.assert_close(g_ckpt[n], g_plain[n], atol=1e-3, rtol=1e-2)
