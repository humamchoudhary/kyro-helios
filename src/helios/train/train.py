"""Train Helios.

    python scripts/train.py
    python scripts/train.py --resume artifacts/checkpoints/<run>/step_00002000
    python scripts/train.py --resume artifacts/checkpoints/<run>          # latest in that run
    python scripts/train.py --train-config configs/train/config.yaml --model-config configs/model/config.yaml
    dvc exp run                                                          # same, tracked as a DVC experiment

Settings come from configs/train/config.yaml (loop, optimizer, scheduler,
checkpoints, DVCLive) and configs/model/config.yaml (architecture, tokenizer).
"""

import argparse
import logging

from helios.data.tokenizer import load_tokenizer
from helios.model.config import load_model_config
from helios.train.config import load_train_config
from helios.train.trainer import Trainer
from helios.utils.logging import setup_logging


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-config", default=None, help="default: configs/train/config.yaml")
    parser.add_argument("--model-config", default=None, help="default: configs/model/config.yaml")
    parser.add_argument(
        "--resume",
        default=None,
        help="checkpoint folder, a file inside it, or a run folder (overrides checkpoint.resume_from)",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    setup_logging(tqdm_console=True)

    try:
        train_config = load_train_config(args.train_config)
        model_config = load_model_config(args.model_config)
        tokenizer = load_tokenizer(model_config.tokenizer)

        trainer = Trainer(model_config, train_config, tokenizer, resume_from=args.resume)
        trainer.train()
    except Exception:
        # Goes to the console and, once the run folder exists, to its train.log
        logging.getLogger(__name__).exception("training failed")
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
