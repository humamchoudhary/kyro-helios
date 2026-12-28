"""Complete a prompt with a trained Helios checkpoint.

    python scripts/infer.py "The history of science"
    python scripts/infer.py "Once upon a time" -n 200 -t 0.7
    python scripts/infer.py "The sun is" --checkpoint artifacts/checkpoints/<run>/step_00002000
    python scripts/infer.py "The sun is" --checkpoint artifacts/model     # exported best model
    python scripts/infer.py "The sun is" --best              # best/ checkpoint of the newest run
    python scripts/infer.py "The sun is" --no-offload        # keep the whole model on the GPU
    python scripts/infer.py                                  # no prompt: interactive mode

Without --checkpoint, the newest run under checkpoint.dir (from the train
config) is used, and its latest checkpoint. The architecture, tokenizer and
default offload settings come from the checkpoint's model_config.yaml.
The prompt is echoed, then the continuation streams to stdout; logs go to stderr.
"""

import argparse
import logging
import sys

from helios.inference.engine import DTYPES, HeliosEngine, find_checkpoint
from helios.train.config import load_train_config
from helios.utils.logging import setup_logging

log = logging.getLogger(__name__)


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
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="bf16", help="weight dtype (bf16 halves RAM / transfers)")
    parser.add_argument(
        "--offload",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="stream stages CPU <-> GPU (default: offload.enabled from the checkpoint's model config)",
    )
    parser.add_argument("--prefetch-stages", type=int, default=None, help="override offload.prefetch_stages")
    parser.add_argument("--no-stream", action="store_true", help="print the completion only when it is done")
    parser.add_argument("--train-config", default=None, help="used to find checkpoint.dir when --checkpoint is omitted")
    return parser.parse_args(argv)


def run_prompt(engine, prompt, args):
    for i in range(args.num_samples):
        if args.num_samples > 1:
            print(f"--- sample {i + 1}/{args.num_samples} ---", file=sys.stderr)
        seed = None if args.seed is None else args.seed + i
        kwargs = dict(
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            seed=seed,
        )

        print(prompt, end="", flush=True)
        if args.no_stream:
            print(engine.complete(prompt, **kwargs))
        else:
            engine.complete(prompt, stream=lambda piece: print(piece, end="", flush=True), **kwargs)
            print()


def main(argv=None):
    args = parse_args(argv)
    setup_logging(stream=sys.stderr)

    checkpoint_root = load_train_config(args.train_config).checkpoint.dir
    ckpt_dir = find_checkpoint(args.checkpoint, args.best, checkpoint_root)
    log.info("loading %s", ckpt_dir)
    engine = HeliosEngine(ckpt_dir, dtype=args.dtype, offload=args.offload, prefetch_stages=args.prefetch_stages)

    info = engine.info
    eval_loss = info.get("eval_loss")
    log.info(
        "model %s | step %s | eval loss %s | tokenizer %s | %s",
        info.get("model", engine.model_config.model.full_name),
        info.get("step", "?"),
        f"{eval_loss:.4f}" if eval_loss is not None else "-",
        engine.model_config.tokenizer.name,
        f"offload on (prefetch {engine.model.prefetch_stages} stages)" if engine.offload else "offload off",
    )

    if args.prompt:
        run_prompt(engine, " ".join(args.prompt), args)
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
            run_prompt(engine, prompt, args)
        except KeyboardInterrupt:
            print("\n[stopped]", file=sys.stderr)


if __name__ == "__main__":
    main()
