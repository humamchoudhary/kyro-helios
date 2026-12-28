"""tqdm terminal display for training.

Two bars:
    train     optimizer steps, ETA, and the latest metrics as a postfix
    activity  what is happening inside the current step (micro-batches, eval, sampling, saving)

Log lines print above the bars because the console log handler goes through
``tqdm.write`` (see utils/logging.py). Bars are disabled when stderr is not a
terminal or ``train.progress_bar`` is false; every method is then a no-op.
"""

import sys

from tqdm import tqdm


def format_tokens(n):
    for unit, size in (("B", 1e9), ("M", 1e6), ("k", 1e3)):
        if n >= size:
            return f"{n / size:.1f}{unit}"
    return str(int(n))


class TrainProgress:
    def __init__(self, enabled, total_steps, start_step, run_name):
        self.disabled = not enabled or not sys.stderr.isatty()
        self.bar = tqdm(
            total=total_steps,
            initial=start_step,
            desc=run_name,
            unit="step",
            dynamic_ncols=True,
            smoothing=0.05,
            position=0,
            leave=True,
            disable=self.disabled,
        )
        self.activity = tqdm(
            total=1,
            desc="starting",
            dynamic_ncols=True,
            position=1,
            leave=False,
            disable=self.disabled,
            bar_format="  {desc}: {n_fmt}/{total_fmt} |{bar}| {elapsed}<{remaining}",
        )
        self._postfix = {}

    def phase(self, desc, total=1):
        """Restart the activity bar for a new phase (micro-batches, eval, sampling, saving)."""
        if self.disabled:
            return
        self.activity.reset(total=total)
        self.activity.set_description_str(desc, refresh=False)
        self.activity.refresh()

    def tick(self, n=1):
        self.activity.update(n)

    def advance(self, n=1):
        self.bar.update(n)

    def metrics(self, **values):
        """Merge ``values`` into the step bar's postfix (None values are skipped)."""
        if self.disabled:
            return
        self._postfix.update({k: v for k, v in values.items() if v is not None})
        self.bar.set_postfix_str(" | ".join(f"{k} {v}" for k, v in self._postfix.items()), refresh=True)

    def close(self):
        self.activity.close()
        self.bar.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False
