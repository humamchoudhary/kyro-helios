"""Training history: CSV + JSON on disk, plus PNG trend plots."""

import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write files, never open windows
import matplotlib.pyplot as plt  # noqa: E402

# loss = cross-entropy only; aux_loss = weighted MoE load-balancing term (~aux_weight x MoE layers when balanced)
TRAIN_FIELDS = ["step", "loss", "aux_loss", "lr", "grad_norm", "tokens_seen", "tokens_per_sec", "max_memory_gb"]
EVAL_FIELDS = ["step", "loss", "perplexity", "tokens_seen"]


class MetricsTracker:
    def __init__(self, history=None):
        self.history = history or {"train": [], "eval": [], "samples": []}

    # Recording

    def log_train(self, **row):
        self.history["train"].append({k: row.get(k) for k in TRAIN_FIELDS})

    def log_eval(self, step, loss, tokens_seen):
        perplexity = math.exp(loss) if loss < 50 else float("inf")
        row = {"step": step, "loss": loss, "perplexity": perplexity, "tokens_seen": tokens_seen}
        self.history["eval"].append(row)
        return row

    def log_samples(self, step, samples):
        for prompt, output in samples:
            self.history["samples"].append({"step": step, "prompt": prompt, "output": output})

    def best_eval_loss(self):
        losses = [r["loss"] for r in self.history["eval"]]
        return min(losses) if losses else float("inf")

    # Writing

    def write(self, out_dir):
        """Write history.json, train/eval CSVs, samples.jsonl and plots/ into ``out_dir``."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        (out / "history.json").write_text(json.dumps(self.history, indent=2))
        _write_csv(out / "train_metrics.csv", TRAIN_FIELDS, self.history["train"])
        _write_csv(out / "eval_metrics.csv", EVAL_FIELDS, self.history["eval"])

        with open(out / "samples.jsonl", "w") as f:
            for row in self.history["samples"]:
                f.write(json.dumps(row) + "\n")

        self.plot(out / "plots")

    def plot(self, plot_dir):
        plot_dir = Path(plot_dir)
        plot_dir.mkdir(parents=True, exist_ok=True)

        train, evals = self.history["train"], self.history["eval"]
        if not train:
            return

        steps = [r["step"] for r in train]

        def series(rows, key):
            return [r["step"] for r in rows if r.get(key) is not None], [r[key] for r in rows if r.get(key) is not None]

        # Loss: train + eval
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(steps, [r["loss"] for r in train], label="train", alpha=0.8)
        if evals:
            ax.plot(*series(evals, "loss"), "o-", label="eval")
        _finish(ax, "Loss", "loss")
        fig.savefig(plot_dir / "loss.png", dpi=120)
        plt.close(fig)

        panels = [
            ("lr", "Learning rate", "lr", "lr.png"),
            ("grad_norm", "Gradient norm (before clipping)", "norm", "grad_norm.png"),
            ("tokens_per_sec", "Throughput", "tokens / s", "throughput.png"),
        ]
        for key, title, ylabel, filename in panels:
            xs, ys = series(train, key)
            if not xs:
                continue
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.plot(xs, ys)
            _finish(ax, title, ylabel)
            fig.savefig(plot_dir / filename, dpi=120)
            plt.close(fig)

        # Overview: all four in one figure
        fig, axes = plt.subplots(2, 2, figsize=(13, 9))
        axes[0, 0].plot(steps, [r["loss"] for r in train], label="train", alpha=0.8)
        if evals:
            axes[0, 0].plot(*series(evals, "loss"), "o-", label="eval")
        _finish(axes[0, 0], "Loss", "loss")
        for ax, (key, title, ylabel, _) in zip(axes.flat[1:], panels):
            ax.plot(*series(train, key))
            _finish(ax, title, ylabel)
        fig.tight_layout()
        fig.savefig(plot_dir / "overview.png", dpi=120)
        plt.close(fig)


def _finish(ax, title, ylabel):
    ax.set_title(title)
    ax.set_xlabel("step")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    if ax.get_legend_handles_labels()[0]:
        ax.legend()


def _write_csv(path, fieldnames, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
