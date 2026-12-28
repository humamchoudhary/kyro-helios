import contextlib

import torch


def sample_next(logits, temperature=0.8, top_k=50, top_p=None, generator=None):
    """Pick the next token id from ``logits`` ([B, V], fp32). Returns [B, 1].

    temperature <= 0 means greedy. ``top_k`` / ``top_p`` (nucleus) filter the
    distribution before sampling; 0 / None turn them off.
    """
    if temperature <= 0:
        return logits.argmax(dim=-1, keepdim=True)

    logits = logits / temperature
    if top_k:
        kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        # Drop tokens once the mass before them already exceeds top_p (always keeps the top token)
        remove = probs.cumsum(dim=-1) - probs > top_p
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)

    return torch.multinomial(torch.softmax(logits, dim=-1), 1, generator=generator)


@torch.no_grad()
def generate(
    model,
    input_ids,
    max_new_tokens,
    temperature=0.8,
    top_k=50,
    top_p=None,
    eos_token_id=None,
    valid_vocab_size=None,
    max_context=None,
    generator=None,
    autocast=None,
    on_token=None,
):
    """Sample a continuation of ``input_ids`` ([1, T]). Returns the ids, prompt included.

    There is no KV cache (SDPA keeps none), so every new token re-runs the
    sequence; only the last position goes through the LM head.
    ``valid_vocab_size`` masks embedding rows no tokenizer id maps to,
    ``max_context`` keeps only the newest tokens as input, and
    ``on_token(token_id)`` is called after each new token (streaming output).
    """
    autocast = autocast or contextlib.nullcontext
    ids = input_ids

    for _ in range(max_new_tokens):
        context = ids if max_context is None else ids[:, -max_context:]
        with autocast():
            hidden = model.hidden_states(context)[:, -1]
            logits = model.head(hidden).float()

        if valid_vocab_size is not None and valid_vocab_size < logits.size(-1):
            logits[:, valid_vocab_size:] = float("-inf")

        next_id = sample_next(logits, temperature, top_k, top_p, generator)
        ids = torch.cat([ids, next_id], dim=1)
        token = next_id.item()

        if eos_token_id is not None and token == eos_token_id:
            break

        if on_token is not None:
            on_token(token)

    return ids
