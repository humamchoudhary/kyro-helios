import math

import torch


def param_groups(model, weight_decay):
    """Weight decay on matrices only.

    No decay for 1-D parameters (biases, norm weights) or anything tagged
    ``_no_weight_decay`` (fla's KDA A_log / dt_bias, the AttnRes queries).
    """
    decay, no_decay = [], []
    for param in model.parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or getattr(param, "_no_weight_decay", False):
            no_decay.append(param)
        else:
            decay.append(param)

    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


class CPUOffloadAdamW:
    """AdamW whose fp32 master weights and moment buffers live in pinned CPU RAM.

    The GPU keeps only the weights and their gradients (8 bytes/param) for
    forward/backward. CPU RAM holds a master copy, Adam's m and v, and a grad
    landing buffer (16 bytes/param). Each step: copy grads GPU -> CPU, run AdamW
    on the CPU (fused C++ kernel), copy the updated weights back CPU -> GPU.

    Gradient clipping still runs on the GPU grads before ``step``. Grad
    accumulation works unchanged (grads only move once per optimizer step).
    The wrapped ``inner`` optimizer is a real torch AdamW, so LR schedulers and
    state_dict / load_state_dict work on it directly.
    """

    def __init__(self, model, cfg):
        self.pairs = []  # (gpu_param, cpu_master, pinned grad buffer)
        cpu_groups = []
        for group in param_groups(model, cfg.weight_decay):
            cpu_params = []
            for p in group["params"]:
                master = torch.empty(p.shape, dtype=torch.float32, device="cpu", pin_memory=True)
                master.copy_(p.detach())
                master.requires_grad_(True)
                grad_buf = torch.zeros(p.shape, dtype=torch.float32, device="cpu", pin_memory=True)
                self.pairs.append((p, master, grad_buf))
                cpu_params.append(master)
            cpu_groups.append({"params": cpu_params, "weight_decay": group["weight_decay"]})

        self.inner = torch.optim.AdamW(
            cpu_groups,
            lr=cfg.learning_rate,
            betas=tuple(cfg.betas),
            eps=cfg.eps,
            fused=cfg.fused,  # fused AdamW has a CPU kernel; much faster than the per-tensor loop
        )

    @property
    def param_groups(self):
        return self.inner.param_groups

    @torch.no_grad()
    def step(self):
        # Grads -> pinned CPU buffers (async), then wait once for all copies.
        # Params without a grad are skipped by AdamW, same as on the GPU.
        for p, master, grad_buf in self.pairs:
            if p.grad is None:
                master.grad = None
            else:
                grad_buf.copy_(p.grad, non_blocking=True)
                master.grad = grad_buf
        torch.cuda.synchronize()

        self.inner.step()

        # Updated weights -> GPU. Queued on the current stream, so the next
        # forward waits for them; the CPU only touches the masters again after
        # the next step's synchronize.
        for p, master, _ in self.pairs:
            p.copy_(master, non_blocking=True)

    def zero_grad(self, set_to_none=True):
        for p, _, _ in self.pairs:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    def state_dict(self):
        return self.inner.state_dict()

    @torch.no_grad()
    def load_state_dict(self, state_dict):
        self.inner.load_state_dict(state_dict)
        # The trainer loads checkpoint weights into the GPU model before the
        # optimizer state; refresh the masters so they match those weights.
        for p, master, _ in self.pairs:
            master.copy_(p.detach())


def build_optimizer(model, cfg, device, cpu_offload=False):
    if cpu_offload:
        if cfg.name != "adamw":
            raise ValueError("CPU offload supports optimizer.name 'adamw' only (bitsandbytes 8-bit state is GPU-only)")
        if torch.device(device).type != "cuda":
            raise ValueError("CPU offload needs a CUDA model")
        return CPUOffloadAdamW(model, cfg)

    if cfg.name == "adamw8bit":
        # 8-bit optimizer state: ~2 bytes per parameter instead of 8.
        # bitsandbytes keeps tensors under 4096 elements (norms, biases) in 32-bit state.
        import bitsandbytes as bnb

        return bnb.optim.AdamW8bit(
            param_groups(model, cfg.weight_decay),
            lr=cfg.learning_rate,
            betas=tuple(cfg.betas),
            eps=cfg.eps,
        )

    use_fused = cfg.fused and torch.device(device).type == "cuda"
    return torch.optim.AdamW(
        param_groups(model, cfg.weight_decay),
        lr=cfg.learning_rate,
        betas=tuple(cfg.betas),
        eps=cfg.eps,
        fused=use_fused,
    )


def lr_multiplier(step, cfg, max_steps):
    """LR multiplier for optimizer step ``step`` (0-based): linear warmup, then decay."""
    warmup = cfg.warmup_steps
    if step < warmup:
        return (step + 1) / warmup

    if cfg.name == "constant":
        return 1.0

    progress = min(1.0, (step - warmup) / max(1, max_steps - warmup))
    if cfg.name == "cosine":
        decay = 0.5 * (1.0 + math.cos(math.pi * progress))
    else:  # linear
        decay = 1.0 - progress

    return cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * decay


def build_scheduler(optimizer, cfg, max_steps):
    # CPUOffloadAdamW wraps a real torch optimizer; the scheduler drives that one
    optimizer = getattr(optimizer, "inner", optimizer)
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr_multiplier(step, cfg, max_steps))
