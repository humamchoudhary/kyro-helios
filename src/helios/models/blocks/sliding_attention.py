
import torch
import torch.nn as nn
import torch.nn.functional as F

from helios.models.blocks.gated_mla import _apply_rope, _register_rope, _rope_for


class SlidingWindowAttention(nn.Module):
    """Causal attention: each token sees itself and the previous window_size - 1 tokens.

    Sequences longer than one window are cut into blocks of window_size; each
    block's queries attend only to their own block and the one before it, so the
    cost is O(T * window) instead of O(T^2). RoPE gives the branch a sense of
    distance (without it, "1 token ago" and "100 tokens ago" look the same).
    """

    def __init__(
        self,
        dim,
        num_heads=4,
        window_size=128,
        rope_base=10000.0,
    ):
        super().__init__()

        assert dim % num_heads == 0

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size
        self.rope_base = rope_base

        assert self.head_dim % 2 == 0, f"RoPE needs an even head_dim, got {self.head_dim}"

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)

        self.out_proj = nn.Linear(dim, dim)

        _register_rope(self, self.head_dim, rope_base)

    def forward(self, x):

        B, T, D = x.shape

        H = self.num_heads
        K = self.head_dim

        # Project Q, K, V and split into heads: [B, H, T, K]
        q = self.q_proj(x).view(B, T, H, K).transpose(1, 2)
        k = self.k_proj(x).view(B, T, H, K).transpose(1, 2)
        v = self.v_proj(x).view(B, T, H, K).transpose(1, 2)

        cos, sin = _rope_for(self, T, x.device)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        if T <= self.window_size:
            # The whole sequence fits in one window: plain causal attention (flash kernel)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            out = self._blocked(q, k, v)

        # Merge heads
        out = out.transpose(1, 2).reshape(B, T, D)

        return self.out_proj(out)

    def _blocked(self, q, k, v):
        """Exact sliding-window attention computed per block of W queries."""
        B, H, T, K = q.shape
        W = self.window_size
        n = -(-T // W)  # number of blocks

        pad = n * W - T
        if pad:
            q, k, v = (F.pad(t, (0, 0, 0, pad)) for t in (q, k, v))

        q = q.reshape(B, H, n, W, K)
        k = k.reshape(B, H, n, W, K)
        v = v.reshape(B, H, n, W, K)

        # Keys / values per block: [previous block, own block] -> [B, H, n, 2W, K]
        def with_previous(t):
            prev = F.pad(t, (0, 0, 0, 0, 1, 0))[:, :, :-1]  # block b-1 (zeros for block 0)
            return torch.cat([prev, t], dim=3)

        k, v = with_previous(k), with_previous(v)

        # Query i of block b is at b*W + i, key j at (b-1)*W + j. Allowed when the
        # distance W + i - j is in [0, W), i.e. i < j <= i + W. Block 0 has no previous block.
        i = torch.arange(W, device=q.device)[:, None]
        j = torch.arange(2 * W, device=q.device)[None, :]
        b = torch.arange(n, device=q.device)[:, None, None]
        mask = (j > i) & (j <= i + W) & ((b > 0) | (j >= W))  # [n, W, 2W]

        # Fold heads and blocks into one dim so SDPA gets 4-D inputs
        out = F.scaled_dot_product_attention(
            q.reshape(B, H * n, W, K),
            k.reshape(B, H * n, 2 * W, K),
            v.reshape(B, H * n, 2 * W, K),
            attn_mask=mask.repeat(H, 1, 1),
        )
        return out.reshape(B, H, n * W, K)[:, :, :T]
if __name__ == "__main__":
    model = SlidingWindowAttention(
        dim=256,
        num_heads=4,
        window_size=128
    )

    x = torch.randn(2, 512, 256)

    y = model(x)

    print(y.shape)

# torch.Size([2, 512, 256])
