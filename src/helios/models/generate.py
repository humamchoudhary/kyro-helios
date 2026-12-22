import contextlib

import torch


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
    generator=None,
    autocast=None,
    on_token=None,
):
    """Sample a continuation of ``input_ids`` ([1, T]).

    The model has no KV cache yet, so every new token re-runs the full sequence.
    That is fine for short completions.

    temperature <= 0 means greedy decoding. ``top_k`` / ``top_p`` (nucleus) filter
    the distribution before sampling. ``valid_vocab_size`` masks the padded vocab
    slots that no tokenizer id maps to. ``on_token(token_id)`` is called after each
    new token (used for streaming output).
    """
    autocast = autocast or contextlib.nullcontext
    ids = input_ids

    for _ in range(max_new_tokens):
        with autocast():
            logits = model(ids)[:, -1, :].float()

        if valid_vocab_size is not None:
            logits[:, valid_vocab_size:] = float("-inf")

        if temperature <= 0:
            next_id = logits.argmax(dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k:
                kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1:]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            if top_p is not None and 0.0 < top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                cumulative = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
                # Drop tokens once the mass before them already exceeds top_p (always keeps the top token)
                remove = cumulative - torch.softmax(sorted_logits, dim=-1) > top_p
                sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)
            probs = torch.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, 1, generator=generator)

        ids = torch.cat([ids, next_id], dim=1)
        token = next_id.item()

        if eos_token_id is not None and token == eos_token_id:
            break

        if on_token is not None:
            on_token(token)

    return ids
