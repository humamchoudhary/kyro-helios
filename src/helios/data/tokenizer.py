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


def check_vocab(tokenizer, model_config):
    """Every tokenizer id (special tokens included) must have an embedding row."""
    vocab_size = model_config.architecture.vocab_size
    if len(tokenizer) > vocab_size:
        raise ValueError(
            f"tokenizer {model_config.tokenizer.name} has {len(tokenizer)} ids but "
            f"architecture.vocab_size is {vocab_size}"
        )
    return vocab_size
