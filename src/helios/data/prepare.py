"""Tokenize a text source once into flat token files (uint16 if the vocab fits, else uint32).

Output layout (``output_dir``):
    train/tokens.bin   all training documents, each followed by the eos token
    eval/tokens.bin    held-out documents, same format
    meta.json          tokenizer, vocab size, token counts, source

Every k-th document (k = 1 / eval_fraction) goes to eval, the rest to train.
"""

import json
import logging
import time
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path

import numpy as np

from helios.data.tokenizer import check_vocab, eos_token_id
from helios.utils.config import resolve_path

log = logging.getLogger(__name__)

TOKEN_DTYPE = np.uint32  # fallback when meta.json has no dtype (older datasets)
META_FILE = "meta.json"
TOKENS_FILE = "tokens.bin"


def token_dtype(tokenizer_size):
    """uint16 when every token id fits (half the disk and page cache), else uint32."""
    return np.uint16 if tokenizer_size <= 2**16 else np.uint32


def iter_hf_documents(cfg):
    from datasets import load_dataset

    ds = load_dataset(cfg.name, cfg.subset, split=cfg.split, streaming=cfg.streaming)
    for row in ds:
        text = row.get(cfg.text_field)
        if text:
            yield text


def iter_local_documents(cfg):
    root = resolve_path(cfg.path)
    files = sorted({p for pattern in cfg.patterns for p in root.glob(pattern) if p.is_file()})
    if not files:
        raise FileNotFoundError(f"no files matching {cfg.patterns} under {root}")

    for path in files:
        if path.suffix == ".jsonl":
            with open(path, encoding="utf-8") as f:
                for line_no, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        text = json.loads(line).get(cfg.text_field)
                    except json.JSONDecodeError as e:
                        raise ValueError(f"{path}:{line_no}: invalid JSON ({e})") from None
                    if text:
                        yield text
        else:
            # Any other matched file (.txt, .md, ...) is one document
            yield path.read_text(encoding="utf-8", errors="replace")


def iter_documents(data_cfg):
    docs = iter_hf_documents(data_cfg.hf) if data_cfg.source == "hf" else iter_local_documents(data_cfg.local)
    docs = (d for d in docs if len(d) >= data_cfg.min_characters)
    return islice(docs, data_cfg.max_documents) if data_cfg.max_documents else docs


def _batched(iterable, size):
    it = iter(iterable)
    while batch := list(islice(it, size)):
        yield batch


def prepare_dataset(data_cfg, tokenizer, model_cfg, overwrite=False):
    out = resolve_path(data_cfg.output_dir)
    paths = {split: out / split / TOKENS_FILE for split in ("train", "eval")}

    if (out / META_FILE).exists() and not overwrite:
        raise FileExistsError(f"{out / META_FILE} already exists; pass --overwrite to rebuild")

    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)

    tokenizer_cfg = model_cfg.tokenizer
    vocab_size = check_vocab(tokenizer, model_cfg)
    eos = eos_token_id(tokenizer, tokenizer_cfg)
    dtype = token_dtype(len(tokenizer))
    # Every eval_stride-th document goes to eval, starting with the first, so the
    # eval split is spread evenly through the source and is never empty
    eval_stride = max(2, round(1 / data_cfg.eval_fraction))
    doc_index = 0
    counts = {split: {"documents": 0, "tokens": 0} for split in paths}
    start = time.perf_counter()

    # Write to temporary files and rename at the end, so an interrupted run
    # never leaves a half-written dataset that looks complete
    tmp_paths = {split: p.with_suffix(".bin.tmp") for split, p in paths.items()}
    files = {split: open(p, "wb") for split, p in tmp_paths.items()}

    try:
        for batch in _batched(iter_documents(data_cfg), data_cfg.tokenize_batch_size):
            encoded = tokenizer(batch, add_special_tokens=False)["input_ids"]

            for ids in encoded:
                split = "eval" if doc_index % eval_stride == 0 else "train"
                doc_index += 1
                np.asarray(ids + [eos], dtype=dtype).tofile(files[split])
                counts[split]["documents"] += 1
                counts[split]["tokens"] += len(ids) + 1

            total_docs = counts["train"]["documents"] + counts["eval"]["documents"]
            total_tokens = counts["train"]["tokens"] + counts["eval"]["tokens"]
            log.info(
                "documents %d | tokens %s | %.0f tok/s",
                total_docs,
                f"{total_tokens:,}",
                total_tokens / (time.perf_counter() - start),
            )
    finally:
        for f in files.values():
            f.close()

    for split, count in counts.items():
        if count["tokens"] == 0:
            for p in tmp_paths.values():
                p.unlink(missing_ok=True)
            raise RuntimeError(f"no {split} tokens were written; check the source or eval_fraction")

    for split in paths:
        tmp_paths[split].replace(paths[split])

    meta = {
        "tokenizer": tokenizer_cfg.name,
        "eos_token": tokenizer_cfg.eos_token,
        "eos_token_id": int(eos),
        "tokenizer_size": len(tokenizer),
        "model_vocab_size": vocab_size,
        "dtype": np.dtype(dtype).name,
        "splits": counts,
        "source": data_cfg.to_dict(),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (out / META_FILE).write_text(json.dumps(meta, indent=2))

    log.info("wrote %s (train %s tokens, eval %s tokens)", out, f"{counts['train']['tokens']:,}", f"{counts['eval']['tokens']:,}")
    return meta


def read_meta(processed_dir):
    path = Path(processed_dir) / META_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run scripts/prepare_data.py first")
    return json.loads(path.read_text())
