import argparse
import torch
import torch.nn as nn
from helios.models.model import HybridTransformer
from torchinfo import summary

from helios.models.config import HeliosConfig, load_config

parser = argparse.ArgumentParser()
parser.add_argument(
    "--config",
    default=None,
    help="model config YAML (default: configs/model/config.yaml)",
)
parser.add_argument("--vocab-size", type=int, default=32000)
args = parser.parse_args()

config = load_config(args.config)
print(f"Model: {config.model.full_name}")

device = "cuda"

model = HybridTransformer(vocab_size=args.vocab_size, config=config).to(device)

tokens = torch.randint(0, args.vocab_size, (2, 128), device=device)

with torch.autocast(device, dtype=torch.bfloat16):
    logits = model(tokens)

    summary(
        model,
        input_data=tokens,
        depth=4,
        col_names=["input_size", "output_size", "num_params", "trainable"],
        verbose=1,
    )



optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=3e-4,
    betas=(0.9, 0.95),
    eps=1e-8,
    weight_decay=0.1
)

criterion = nn.CrossEntropyLoss()

# [2, 128, vocab_size]
