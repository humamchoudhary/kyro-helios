"""DVCLive experiment tracking.

Writes ``<dvclive.dir>/`` (default ``dvclive/``):
    params.yaml          model + train config, run name, parameter count
    metrics.json         latest value of every metric (``dvc exp show`` / ``dvc metrics show``)
    plots/metrics/...    one TSV per metric over steps (``dvc plots show`` / ``dvc plots diff``)

Both paths are declared in dvc.yaml. Under ``dvc exp run`` DVC records the
experiment itself; a plain ``python scripts/train.py`` saves one when the run
ends if ``dvclive.save_dvc_exp`` is on. Every method is a no-op when disabled,
and a tracking failure only logs a warning: it never stops training.
"""

import logging
import os
import subprocess

from helios.utils.config import REPO_ROOT, resolve_path

log = logging.getLogger(__name__)

# System metrics: average SYSTEM_SAMPLES samples taken every SYSTEM_INTERVAL s (one row every ~3 s)
SYSTEM_INTERVAL = 0.1
SYSTEM_SAMPLES = 29


def _scalar(value):
    """Plain Python number for DVCLive (tensors, numpy scalars -> float / int)."""
    if hasattr(value, "item"):
        value = value.item()
    return value


def _git_identity_missing():
    """Names of the git settings ``dvc exp save`` needs that are not configured."""
    missing = []
    for key in ("user.name", "user.email"):
        try:
            out = subprocess.run(
                ["git", "config", "--get", key], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10
            )
        except (OSError, subprocess.SubprocessError):
            return ["git"]
        if not out.stdout.strip():
            missing.append(key)
    return missing


class Tracker:
    def __init__(self, cfg, resume=False):
        self.live = None
        self._warned = set()
        if not cfg.enabled:
            return

        save_dvc_exp = cfg.save_dvc_exp
        # Under `dvc exp run` DVC saves the experiment itself (DVC_EXP_* env vars are set)
        if save_dvc_exp and not any(k.startswith("DVC_EXP_") for k in os.environ):
            missing = _git_identity_missing()
            if missing:
                log.warning(
                    "git %s not configured: this run will not be saved as a DVC experiment "
                    "(metrics are still logged). Fix: git config --global user.name '...' && "
                    "git config --global user.email '...'",
                    " / ".join(missing),
                )
                save_dvc_exp = False

        from dvclive import Live

        try:
            self.live = Live(
                dir=str(resolve_path(cfg.dir)),
                resume=resume,
                save_dvc_exp=save_dvc_exp,
                dvcyaml=False,  # metrics / plots are declared in the repo's dvc.yaml
            )
            if cfg.monitor_system:
                self.live.monitor_system(interval=SYSTEM_INTERVAL, num_samples=SYSTEM_SAMPLES)
        except Exception as e:
            log.warning("dvclive disabled, could not start: %s", e)
            self.live = None

    @property
    def enabled(self):
        return self.live is not None

    def _warn_once(self, what, error):
        if what not in self._warned:
            self._warned.add(what)
            log.warning("dvclive %s failed (training continues; further failures are silent): %s", what, error)

    def log_params(self, params):
        if self.live is None:
            return
        try:
            self.live.log_params(params)
        except Exception as e:
            self._warn_once("log_params", e)

    def log_metrics(self, step, metrics):
        """Log ``{name: value}`` at optimizer step ``step`` and refresh metrics.json."""
        if self.live is None:
            return
        try:
            self.live.step = step
            for name, value in metrics.items():
                if value is not None:
                    self.live.log_metric(name, _scalar(value))
            self.live.make_summary()
        except Exception as e:
            self._warn_once("log_metrics", e)

    def end(self):
        if self.live is None:
            return
        try:
            self.live.end()
        except Exception as e:  # never lose a finished run over experiment bookkeeping
            log.warning("dvclive could not finish cleanly: %s", e)
        self.live = None
