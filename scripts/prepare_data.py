"""Tokenize the data source from configs/data/config.yaml into data/processed.

    python scripts/prepare_data.py
    python scripts/prepare_data.py --overwrite
    python scripts/prepare_data.py --source local       # override source: hf | local
"""

import argparse

from helios.data.config import load_data_config
from helios.data.prepare import prepare_dataset
from helios.data.tokenizer import load_tokenizer
from helios.model.config import load_model_config
from helios.utils.logging import setup_logging


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-config", default=None, help="default: configs/data/config.yaml")
    parser.add_argument("--model-config", default=None, help="default: configs/model/config.yaml (tokenizer)")
    parser.add_argument("--source", choices=["hf", "local"], default=None, help="override the config's source")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing processed dataset")
    args = parser.parse_args(argv)

    setup_logging()

    data_config = load_data_config(args.data_config)
    if args.source:
        data_config.source = args.source

    model_config = load_model_config(args.model_config)
    tokenizer = load_tokenizer(model_config.tokenizer)

    prepare_dataset(data_config, tokenizer, model_config, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
