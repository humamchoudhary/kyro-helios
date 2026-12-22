import math

from transformers import AutoTokenizer


def load_tokenizer(tokenizer_config):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_config.name)

    if tokenizer_config.eos_token not in tokenizer.get_vocab():
        raise ValueError(
            f"tokenizer.eos_token {tokenizer_config.eos_token!r} is not a token of {tokenizer_config.name}"
        )

    return tokenizer


def eos_token_id(tokenizer, tokenizer_config):
    return tokenizer.convert_tokens_to_ids(tokenizer_config.eos_token)


def model_vocab_size(tokenizer, tokenizer_config):
    """Embedding / LM head size: every tokenizer id (special tokens included), padded up."""
    multiple = tokenizer_config.pad_vocab_to_multiple_of
    return math.ceil(len(tokenizer) / multiple) * multiple
