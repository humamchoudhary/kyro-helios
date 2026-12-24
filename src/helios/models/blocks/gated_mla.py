
import torch
import torch.nn as nn
import torch.nn.functional as F

ROPE_CACHE_LEN = 4096  # positions precomputed per module; longer inputs build their tables on the fly


def _rope_cos_sin(seq_len, head_dim, device, base=10000.0):
    """RoPE cos/sin tables [T, head_dim/2], computed in fp32."""
    inv_freq = 1.0 / (
        base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # [T, head_dim/2]
    return freqs.cos(), freqs.sin()


def _apply_rope(x, cos, sin):
    """Rotate q/k by RoPE. x [B, H, T, D]; cos/sin [T, D/2] broadcast over B, H."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    cos = torch.cat([cos, cos], dim=-1)  # [T, D]
    sin = torch.cat([sin, sin], dim=-1)
    rotated = torch.cat([-x2, x1], dim=-1)
    return x * cos + rotated * sin


def _register_rope(module, head_dim, base):
    """Precompute RoPE tables as non-persistent buffers (not saved in checkpoints)."""
    cos, sin = _rope_cos_sin(ROPE_CACHE_LEN, head_dim, None, base)
    module.register_buffer("rope_cos", cos, persistent=False)
    module.register_buffer("rope_sin", sin, persistent=False)


def _rope_for(module, seq_len, device):
    """cos/sin [T, head_dim/2] from the module's cached tables (computed fresh past the cache)."""
    if seq_len <= module.rope_cos.size(0):
        return module.rope_cos[:seq_len], module.rope_sin[:seq_len]
    return _rope_cos_sin(seq_len, module.head_dim, device, module.rope_base)


class GatedMLA(nn.Module):
    def __init__(
        self,
        dim=128,
        num_heads=4,
        head_dim=32,
        kv_latent_dim=64,
        dropout=0.0,
        rope=True,
        rope_base=10000.0,
    ):
        super().__init__()

        assert num_heads * head_dim > 0

        self.num_heads = num_heads
        self.head_dim = head_dim
        self.inner_dim = num_heads * head_dim
        self.dropout = dropout
        self.rope = rope
        self.rope_base = rope_base

        if rope:
            assert head_dim % 2 == 0, f"RoPE needs an even head_dim, got {head_dim}"
            _register_rope(self, head_dim, rope_base)

        # Query projection
        self.q_proj = nn.Linear(dim, self.inner_dim, bias=False)

        # Shared compressed KV latent
        self.kv_down = nn.Linear(
            dim, kv_latent_dim, bias=False
        )
        self.kv_norm = nn.RMSNorm(kv_latent_dim)

        # Reconstruct keys and values from latent
        self.k_up = nn.Linear(
            kv_latent_dim, self.inner_dim, bias=False
        )
        self.v_up = nn.Linear(
            kv_latent_dim, self.inner_dim, bias=False
        )

        # Learned channel-wise output gate
        self.gate = nn.Linear(dim, self.inner_dim)

        # Final output projection
        self.out_proj = nn.Linear(self.inner_dim, dim, bias=False)

    def forward(self, x):
        B, T, C = x.shape

        # Q: [B, H, T, D]
        q = self.q_proj(x)
        q = q.view(B, T, self.num_heads, self.head_dim)
        q = q.transpose(1, 2)

        # Compress K and V into shared latent space
        z = self.kv_down(x)
        z = self.kv_norm(z)

        # Reconstruct K and V
        k = self.k_up(z)
        v = self.v_up(z)

        k = k.view(B, T, self.num_heads, self.head_dim)
        v = v.view(B, T, self.num_heads, self.head_dim)

        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Rotary position signal
        if self.rope:
            cos, sin = _rope_for(self, T, x.device)
            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)

        # Causal attention
        attn = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=True,
            dropout_p=self.dropout if self.training else 0.0
        )

        # Merge heads
        attn = attn.transpose(1, 2).contiguous()
        attn = attn.view(B, T, self.inner_dim)

        # Output gate
        g = torch.sigmoid(self.gate(x))
        attn = attn * g

        # Final projection
        return self.out_proj(attn)


# Test
if __name__ == "__main__":
    model = GatedMLA(
        dim=128,
        num_heads=4,
        head_dim=32,
        kv_latent_dim=64
    )

    x = torch.randn(2, 128, 128)

    y = model(x)

    print("Output:", y.shape)

    y.mean().backward()

    print("Gradients OK")
