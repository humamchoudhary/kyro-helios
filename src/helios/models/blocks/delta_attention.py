import torch
import torch.nn as nn
from fla.layers import KimiDeltaAttention as _FlaKDA


class KimiDeltaAttention(nn.Module):
    """Kimi Delta Attention backed by flash-linear-attention's Triton kernels.

    Thin adapter so callers get a plain ``f(x) -> y`` module. fla's layer includes
    the short q/k/v convolutions, the log-space decay (A_log, dt_bias), and the
    gated output norm. CUDA only.
    """

    def __init__(self, dim, num_heads=4, mode="chunk", safe_gate=False, lower_bound=None):
        super().__init__()

        assert dim % num_heads == 0

        # safe_gate + lower_bound: the decay gate is clamped to [lower_bound, 0),
        # which lets fla use its faster tensor-core kernels
        self.inner = _FlaKDA(
            hidden_size=dim,
            num_heads=num_heads,
            head_dim=dim // num_heads,
            mode=mode,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
        )

    def forward(self, x):
        # fla returns (output, attentions, cache)
        return self.inner(x)[0]


if __name__ == "__main__":
    model = KimiDeltaAttention(dim=256, num_heads=4).cuda()

    x = torch.randn(2, 128, 256, device="cuda")

    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = model(x)

    print(y.shape)
