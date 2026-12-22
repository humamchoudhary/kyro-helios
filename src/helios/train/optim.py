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


def build_optimizer(model, cfg, device):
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
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr_multiplier(step, cfg, max_steps))
