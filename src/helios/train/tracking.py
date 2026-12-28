"""DVCLive experiment tracking.

Writes ``<dvclive.dir>/`` (default ``dvclive/``):
    params.yaml          model + train config, run name, parameter count
    metrics.json         latest value of every metric (``dvc exp show`` / ``dvc metrics show``)
    plots/metrics/...    one TSV per metric over steps (``dvc plots show`` / ``dvc plots diff``)

Both paths are declared in dvc.yaml. Under ``dvc exp run`` DVC records the
experiment itself; a plain ``python scripts/train.py`` saves one when the run
ends if ``dvclive.save_dvc_exp`` is on. Every method is a no-op when disabled.
"""

import logging

from helios.utils.config import resolve_path

log = logging.getLogger(__name__)

# System metrics: average SYSTEM_SAMPLES samples taken every SYSTEM_INTERVAL s (one row every ~3 s)
SYSTEM_INTERVAL = 0.1
SYSTEM_SAMPLES = 29


class Tracker:
    def __init__(self, cfg, resume=False):
        self.live = None
        if not cfg.enabled:
            return

        from dvclive import Live

        self.live = Live(
            dir=str(resolve_path(cfg.dir)),
            resume=resume,
            save_dvc_exp=cfg.save_dvc_exp,
            dvcyaml=False,  # metrics / plots are declared in the repo's dvc.yaml
        )
        if cfg.monitor_system:
            self.live.monitor_system(interval=SYSTEM_INTERVAL, num_samples=SYSTEM_SAMPLES)

    @property
    def enabled(self):
        return self.live is not None

    def log_params(self, params):
        if self.live is not None:
            self.live.log_params(params)

    def log_metrics(self, step, metrics):
        """Log ``{name: value}`` at optimizer step ``step`` and refresh metrics.json."""
        if self.live is None:
            return
        self.live.step = step
        for name, value in metrics.items():
            if value is not None:
                self.live.log_metric(name, value)
        self.live.make_summary()

    def end(self):
        if self.live is None:
            return
        try:
            self.live.end()
        except Exception as e:  # never lose a finished run over experiment bookkeeping
            log.warning("dvclive could not finish cleanly: %s", e)
        self.live = None
