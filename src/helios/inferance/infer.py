"""Complete a prompt with a trained Helios checkpoint.

    python scripts/infer.py "The history of science"
    python scripts/infer.py "Once upon a time" --max-new-tokens 200 --temperature 0.7
    python scripts/infer.py "The sun is" --checkpoint artifacts/checkpoints/<run>/step_00002000
    python scripts/infer.py "The sun is" --best              # best/ checkpoint of the newest run
    python scripts/infer.py                                  # no prompt: interactive mode

Without --checkpoint, the newest run under checkpoint.dir (from the train
config) is used, and its latest checkpoint. The architecture and tokenizer
always come from the checkpoint's own model_config.yaml.
"""

import argparse
import contextlib
import json
import logging
import sys
from pathlib import Path

import torch

from helios.data.tokenizer import eos_token_id, load_tokenizer, model_vocab_size
from helios.models.config import HeliosConfig
from helios.models.generate import generate
from helios.models.model import HybridTransformer
from helios.train.checkpoint import (
    INFO_FILE,
    LATEST_FILE,
    MODEL_CONFIG_FILE,
    TRAIN_CONFIG_FILE,
    load_model_weights,
    resolve_checkpoint,
)
from helios.train.config import load_train_config
from helios.utils.config import read_yaml, resolve_path
from helios.utils.logging import setup_logging

log = logging.getLogger(__name__)

AUTOCAST_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}


# Checkpoint lookup


def newest_run(checkpoint_root):
    """Run folder under ``checkpoint_root`` whose latest checkpoint was written most recently."""
    root = Path(checkpoint_root)
    runs = [p for p in root.iterdir() if p.is_dir() and (p / LATEST_FILE).exists()] if root.exists() else []
    if not runs:
        raise FileNotFoundError(f"no training runs with checkpoints under {root}; pass --checkpoint")
    return max(runs, key=lambda p: (p / LATEST_FILE).stat().st_mtime)


def find_checkpoint(path=None, best=False, train_config_path=None):
    if path is None:
        path = newest_run(resolve_path(load_train_config(train_config_path).checkpoint.dir))
    path = resolve_path(path)

    if best:
        run_dir = path if (path / "best").exists() else path.parent
        if not (run_dir / "best").exists():
            raise FileNotFoundError(f"no best/ checkpoint in {path} or {path.parent}")
        path = run_dir / "best"

    return resolve_checkpoint(path)


# Model


class Completer:
    """A loaded checkpoint, ready to complete prompts."""

    def __init__(self, ckpt_dir, device="cuda", precision="bf16"):
        self.ckpt_dir = Path(ckpt_dir)
        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("inference needs CUDA: the KDA layers use flash-linear-attention's CUDA kernels")

        self.model_config = HeliosConfig.from_dict(read_yaml(self.ckpt_dir / MODEL_CONFIG_FILE))
        self.tokenizer = load_tokenizer(self.model_config.tokenizer)
        self.eos_id = eos_token_id(self.tokenizer, self.model_config.tokenizer)
        vocab_size = model_vocab_size(self.tokenizer, self.model_config.tokenizer)

        self.model = HybridTransformer(vocab_size, self.model_config)
        load_model_weights(self.model, self.ckpt_dir, "cpu")
        self.model.to(self.device).eval()

        self.autocast_dtype = AUTOCAST_DTYPES[precision]
        self.info = json.loads((self.ckpt_dir / INFO_FILE).read_text()) if (self.ckpt_dir / INFO_FILE).exists() else {}

        train_cfg = self.ckpt_dir / TRAIN_CONFIG_FILE
        self.train_seq_len = read_yaml(train_cfg).get("data", {}).get("seq_len") if train_cfg.exists() else None

    def autocast(self):
        if self.autocast_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(self.device.type, dtype=self.autocast_dtype)

    def complete(self, prompt, max_new_tokens=100, temperature=0.8, top_k=50, top_p=None, seed=None, stream=None):
        """Return the generated continuation of ``prompt`` (without the prompt).

        ``stream(text)`` receives each new piece of text as it is generated.
        """
        ids = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(self.device)
        if ids.size(1) == 0:
            raise ValueError("prompt is empty after tokenization")

        if self.train_seq_len and ids.size(1) + max_new_tokens > self.train_seq_len:
            log.warning(
                "prompt (%d tokens) + max_new_tokens (%d) exceeds the training sequence length (%d); "
                "quality may drop past that point",
                ids.size(1), max_new_tokens, self.train_seq_len,
            )

        generator = None
        if seed is not None:
            generator = torch.Generator(self.device).manual_seed(seed)

        generated = []
        printed = ""

        def on_token(token):
            nonlocal printed
            generated.append(token)
            if stream is None:
                return
            text = self.tokenizer.decode(generated, skip_special_tokens=True)
            # Hold back incomplete multi-byte characters until the next token completes them
            if text.endswith("\ufffd"):
                return
            stream(text[len(printed):])
            printed = text

        generate(
            self.model,
            ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            eos_token_id=self.eos_id,
            valid_vocab_size=len(self.tokenizer),
            generator=generator,
            autocast=self.autocast,
            on_token=on_token,
        )

        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        if stream is not None and len(text) > len(printed):
            stream(text[len(printed):])
        return text


# CLI


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("prompt", nargs="*", help="text to complete (omit for interactive mode)")
    parser.add_argument("--checkpoint", "-c", default=None, help="checkpoint folder, a file inside it, or a run folder")
    parser.add_argument("--best", action="store_true", help="use the run's best/ checkpoint instead of the latest")
    parser.add_argument("--max-new-tokens", "-n", type=int, default=100)
    parser.add_argument("--temperature", "-t", type=float, default=0.8, help="0 = greedy")
    parser.add_argument("--top-k", type=int, default=50, help="0 = off")
    parser.add_argument("--top-p", type=float, default=None, help="nucleus sampling, e.g. 0.9")
    parser.add_argument("--seed", type=int, default=None, help="fix the sampling seed for reproducible output")
    parser.add_argument("--num-samples", type=int, default=1, help="completions per prompt")
    parser.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--no-stream", action="store_true", help="print the completion only when it is done")
    parser.add_argument("--train-config", default=None, help="used to find checkpoint.dir when --checkpoint is omitted")
    return parser.parse_args(argv)


def run_prompt(completer, prompt, args):
    for i in range(args.num_samples):
        if args.num_samples > 1:
            print(f"--- sample {i + 1}/{args.num_samples} ---")
        seed = None if args.seed is None else args.seed + i

        print(prompt, end="", flush=True)
        if args.no_stream:
            text = completer.complete(prompt, args.max_new_tokens, args.temperature, args.top_k, args.top_p, seed)
            print(text)
        else:
            completer.complete(
                prompt, args.max_new_tokens, args.temperature, args.top_k, args.top_p, seed,
                stream=lambda piece: print(piece, end="", flush=True),
            )
            print()


def main(argv=None):
    args = parse_args(argv)
    setup_logging()

    ckpt_dir = find_checkpoint(args.checkpoint, args.best, args.train_config)
    log.info("loading %s", ckpt_dir)
    completer = Completer(ckpt_dir, precision=args.precision)

    info = completer.info
    eval_loss = info.get("eval_loss")
    log.info(
        "model %s | step %s | eval loss %s | tokenizer %s",
        info.get("model", completer.model_config.model.full_name),
        info.get("step", "?"),
        f"{eval_loss:.4f}" if eval_loss is not None else "—",
        completer.model_config.tokenizer.name,
    )

    if args.prompt:
        run_prompt(completer, " ".join(args.prompt), args)
        return

    # Interactive: the model stays loaded between prompts
    print("Interactive mode: type a prompt and press Enter (Ctrl-D or empty line to quit).", file=sys.stderr)
    while True:
        try:
            prompt = input("\n> ")
        except (EOFError, KeyboardInterrupt):
            print(file=sys.stderr)
            break
        if not prompt.strip():
            break
        try:
            run_prompt(completer, prompt, args)
        except KeyboardInterrupt:
            print("\n[stopped]", file=sys.stderr)


if __name__ == "__main__":
    main()
