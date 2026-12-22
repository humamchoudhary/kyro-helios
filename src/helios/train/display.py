"""Live terminal dashboard for training (rich).

Redraws in place about 4 times a second. Log lines print above the panel
because the console log handler shares ``CONSOLE`` (see utils/logging.py).
When disabled (``train.display: plain`` or output is not a terminal) every
method is a no-op, so the trainer can call it unconditionally.
"""

import time
from collections import deque

import torch
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

CONSOLE = Console()

PHASE_STYLES = {
    "STARTING": "cyan",
    "TRAINING": "green",
    "EVALUATING": "yellow",
    "SAMPLING": "magenta",
    "SAVING": "blue",
    "DONE": "bold green",
    "INTERRUPTED": "bold red",
}


def format_duration(seconds):
    if seconds is None or seconds != seconds or seconds == float("inf"):
        return "—"
    seconds = int(seconds)
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def format_tokens(n):
    for unit, size in (("B", 1e9), ("M", 1e6), ("k", 1e3)):
        if n >= size:
            return f"{n / size:.1f}{unit}"
    return str(int(n))


class TrainingDisplay:
    def __init__(self, enabled, *, run_name, model_name, start_step, cfg, num_params, train_tokens, eval_tokens):
        self.enabled = enabled
        self.cfg = cfg
        self.run_name = run_name
        self.model_name = model_name
        self.num_params = num_params
        self.train_tokens = train_tokens
        self.eval_tokens = eval_tokens

        self.max_steps = cfg.train.max_steps
        self.accum = cfg.train.grad_accum_steps
        self.tokens_per_step = cfg.tokens_per_step

        # Live state
        self.phase, self.phase_detail = "STARTING", ""
        self.step = start_step
        self.micro = 0
        self.loss = None
        self.smoothed_loss = None
        self._smoothed_history = deque(maxlen=50)
        self.lr = None
        self.grad_norm = None
        self.step_time = None  # EMA of seconds per optimizer step (excludes eval / saving)
        self.tokens_seen = start_step * self.tokens_per_step
        self.eval_loss = self.eval_step = self.eval_ppl = None
        self.best_eval_loss = None
        self.last_checkpoint = None
        self.last_sample = None
        self.start_time = time.monotonic()

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(torch.cuda.current_device())
            self.gpu_name, self.gpu_total = props.name, props.total_memory
        else:
            self.gpu_name, self.gpu_total = "cpu", 0

        self._live = None

    # Lifecycle

    def __enter__(self):
        if self.enabled:
            self.start_time = time.monotonic()
            self._live = Live(
                get_renderable=self._render, console=CONSOLE, refresh_per_second=4, transient=False
            )
            self._live.start()
        return self

    def __exit__(self, *exc):
        if self._live is not None:
            self._live.refresh()
            self._live.stop()
            self._live = None
        return False

    # Updates from the trainer

    def set_phase(self, phase, detail=""):
        self.phase, self.phase_detail = phase, detail

    def update_micro(self, done):
        self.micro = done

    def update_step(self, step, loss, lr, grad_norm, step_time, tokens_seen):
        self.step, self.loss, self.lr, self.grad_norm, self.tokens_seen = step, loss, lr, grad_norm, tokens_seen
        self.micro = 0
        self.smoothed_loss = loss if self.smoothed_loss is None else 0.95 * self.smoothed_loss + 0.05 * loss
        self._smoothed_history.append(self.smoothed_loss)
        self.step_time = step_time if self.step_time is None else 0.9 * self.step_time + 0.1 * step_time

    def update_eval(self, step, loss, perplexity, best_loss):
        self.eval_step, self.eval_loss, self.eval_ppl, self.best_eval_loss = step, loss, perplexity, best_loss

    def update_sample(self, prompt, text):
        self.last_sample = (prompt, text)

    def update_checkpoint(self, name):
        self.last_checkpoint = name

    # Rendering

    def _render(self):
        body = Group(
            self._progress_rows(),
            Text(""),
            self._stats_grid(),
            Text(""),
            self._footer(),
        )
        style = PHASE_STYLES.get(self.phase, "white")
        phase = f"[{style}]{self.phase}{' ' + self.phase_detail if self.phase_detail else ''}[/]"
        return Panel(
            body,
            title=f"[bold]{self.model_name}[/] · {self.run_name}",
            title_align="left",
            subtitle=phase,
            subtitle_align="right",
            border_style=style,
        )

    def _progress_rows(self):
        grid = Table.grid(padding=(0, 1), expand=True)
        grid.add_column(width=6, style="bold")
        grid.add_column(ratio=1)
        grid.add_column(no_wrap=True, justify="right")

        remaining = self.max_steps - self.step
        eta = remaining * self.step_time if self.step_time else None
        pct = 100 * self.step / self.max_steps
        grid.add_row(
            "Steps",
            ProgressBar(total=self.max_steps, completed=self.step),
            f"{self.step:,} / {self.max_steps:,}  {pct:4.1f}%  ETA {format_duration(eta)}",
        )
        grid.add_row(
            "Micro",
            ProgressBar(total=self.accum, completed=self.micro, complete_style="cyan"),
            f"{self.micro} / {self.accum} grad-accum",
        )
        return grid

    def _stats_grid(self):
        grid = Table.grid(padding=(0, 4), expand=True)
        grid.add_column(ratio=1)
        grid.add_column(ratio=1)
        grid.add_row(self._loss_table(), self._throughput_table())
        grid.add_row(Text(""), Text(""))
        grid.add_row(self._optimizer_table(), self._gpu_table())
        return grid

    @staticmethod
    def _kv(title, rows):
        table = Table(box=None, show_header=False, title=title, title_justify="left", title_style="bold", pad_edge=False)
        table.add_column(style="dim", no_wrap=True)
        table.add_column(no_wrap=True)
        for key, value in rows:
            table.add_row(key, value)
        return table

    def _loss_table(self):
        def num(x, fmt="{:.4f}"):
            return fmt.format(x) if x is not None else "—"

        trend = ""
        if len(self._smoothed_history) >= 10:
            old, new = self._smoothed_history[0], self._smoothed_history[-1]
            if new < old * 0.995:
                trend = " [green]↓[/]"
            elif new > old * 1.005:
                trend = " [red]↑[/]"
            else:
                trend = " [dim]→[/]"

        eval_text = f"{num(self.eval_loss)} @{self.eval_step:,}" if self.eval_loss is not None else "—"
        return self._kv(
            "Loss",
            [
                ("current", num(self.loss)),
                ("smoothed", num(self.smoothed_loss) + trend),
                ("eval (last)", eval_text),
                ("best eval", num(self.best_eval_loss)),
                ("perplexity", num(self.eval_ppl, "{:,.1f}")),
            ],
        )

    def _throughput_table(self):
        tokens_per_sec = self.tokens_per_step / self.step_time if self.step_time else None
        total_tokens = self.max_steps * self.tokens_per_step
        return self._kv(
            "Throughput",
            [
                ("tokens/s", f"{tokens_per_sec:,.0f}" if tokens_per_sec else "—"),
                ("step time", f"{self.step_time:.2f} s" if self.step_time else "—"),
                ("tokens seen", f"{format_tokens(self.tokens_seen)} / {format_tokens(total_tokens)}"),
                ("elapsed", format_duration(time.monotonic() - self.start_time)),
                ("parameters", f"{self.num_params / 1e6:,.1f}M"),
            ],
        )

    def _optimizer_table(self):
        warmup = self.cfg.scheduler.warmup_steps
        clip = self.cfg.train.grad_clip
        grad = "—"
        if self.grad_norm is not None:
            style = "red" if clip > 0 and self.grad_norm > clip else ""
            grad = f"[{style}]{self.grad_norm:.3f}[/]" if style else f"{self.grad_norm:.3f}"
            grad += f" (clip {clip:g})" if clip > 0 else ""
        return self._kv(
            "Optimizer",
            [
                ("lr", f"{self.lr:.2e}" if self.lr is not None else "—"),
                ("grad norm", grad),
                ("optimizer", self.cfg.optimizer.name),
                ("schedule", self.cfg.scheduler.name),
                ("warmup", "done" if self.step >= warmup else f"{self.step:,} / {warmup:,}"),
            ],
        )

    def _gpu_table(self):
        if not self.gpu_total:
            return self._kv("Device", [("device", "cpu")])

        allocated = torch.cuda.memory_allocated()
        peak = torch.cuda.max_memory_allocated()
        fraction = peak / self.gpu_total
        bar_style = "red" if fraction > 0.9 else "yellow" if fraction > 0.75 else "green"

        peak_row = Table.grid(padding=(0, 1))
        peak_row.add_column(no_wrap=True)
        peak_row.add_column(width=16)
        peak_row.add_column(no_wrap=True)
        peak_row.add_row(
            f"{peak / 1e9:.2f} GB",
            ProgressBar(total=self.gpu_total, completed=peak, complete_style=bar_style, width=16),
            f"{100 * fraction:.0f}%",
        )

        name = self.gpu_name.replace("NVIDIA ", "").replace("GeForce ", "")
        table = self._kv(
            "GPU",
            [
                ("device", name),
                ("allocated", f"{allocated / 1e9:.2f} / {self.gpu_total / 1e9:.1f} GB"),
            ],
        )
        table.add_row("peak", peak_row)
        table.add_row("precision", self.cfg.run.precision)
        return table

    def _footer(self):
        cfg = self.cfg
        grid = Table.grid(padding=(0, 1), expand=True)
        grid.add_column(width=7, style="bold", no_wrap=True)
        grid.add_column(ratio=1, no_wrap=True, overflow="ellipsis")

        grid.add_row(
            "Data",
            f"train {format_tokens(self.train_tokens)} tok · eval {format_tokens(self.eval_tokens)} tok · "
            f"seq {cfg.data.seq_len} · batch {cfg.train.batch_size}×{self.accum} = "
            f"{format_tokens(self.tokens_per_step)} tok/step",
        )

        next_eval = self._next_multiple(cfg.eval.every)
        parts = [f"eval @{next_eval:,} ({next_eval - self.step} steps)"]
        if cfg.checkpoint.enabled:
            parts.append(f"checkpoint @{self._next_multiple(cfg.checkpoint.save_every):,}")
        parts.append(f"last ckpt {self.last_checkpoint or '—'}")
        grid.add_row("Next", " · ".join(parts))

        if self.last_sample:
            prompt, text = self.last_sample
            sample = Text()
            sample.append(repr(prompt), style="dim")
            sample.append(" → ")
            sample.append(" ".join(text.split()))
            grid.add_row("Sample", sample)
        return grid

    def _next_multiple(self, every):
        return min(self.max_steps, (self.step // every + 1) * every)
