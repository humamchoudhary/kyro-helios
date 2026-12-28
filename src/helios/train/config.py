"""Training configuration loaded from configs/train/config.yaml."""

from dataclasses import dataclass, field

from helios.utils.config import REPO_ROOT, build_dataclass, read_yaml, to_plain

DEFAULT_TRAIN_CONFIG_PATH = REPO_ROOT / "configs" / "train" / "config.yaml"

PRECISIONS = ("bf16", "fp16", "fp32")
OPTIMIZERS = ("adamw", "adamw8bit")
SCHEDULERS = ("cosine", "linear", "constant")


@dataclass
class RunConfig:
    name: str | None = None  # null = <model name>-<variant>-<version>-<timestamp>
    seed: int = 42
    device: str = "cuda"
    precision: str = "bf16"
    compile: bool = False


@dataclass
class DataLoadConfig:
    processed_dir: str = "data/processed"
    seq_len: int = 512


@dataclass
class LoopConfig:
    max_steps: int = 20000
    batch_size: int = 4
    grad_accum_steps: int = 8
    grad_clip: float = 1.0
    loss_chunk_size: int = 2048  # tokens per LM-head + cross-entropy chunk (0 = whole micro-batch at once)
    activation_checkpointing: bool = True  # recompute each stage in backward (much less activation memory)
    log_every: int = 10
    early_stopping_patience: int = 0
    progress_bar: bool = True  # tqdm bars (turned off automatically when output is not a terminal)


@dataclass
class EvalConfig:
    every: int = 500
    batches: int = 50
    batch_size: int = 4
    sample_prompts: list[str] = field(default_factory=list)
    sample_max_new_tokens: int = 48
    sample_temperature: float = 0.8
    sample_top_k: int = 50


@dataclass
class OptimizerConfig:
    name: str = "adamw"
    learning_rate: float = 3e-4
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    weight_decay: float = 0.1
    fused: bool = True  # adamw only


@dataclass
class SchedulerConfig:
    name: str = "cosine"
    warmup_steps: int = 500
    min_lr_ratio: float = 0.1


@dataclass
class CheckpointConfig:
    enabled: bool = True
    dir: str = "artifacts/checkpoints"
    save_every: int = 1000
    keep_last: int = 3
    save_best: bool = True
    export_dir: str | None = "artifacts/model"  # best weights + config, fixed path for DVC / inference (null = off)
    resume_from: str | None = None


@dataclass
class RunsConfig:
    path: str = "artifacts/runs"


@dataclass
class DVCLiveConfig:
    enabled: bool = True
    dir: str = "dvclive"  # metrics.json, params.yaml, plots/ (declared in dvc.yaml)
    save_dvc_exp: bool = True  # outside `dvc exp run`, save the run as a DVC experiment when it ends
    monitor_system: bool = False  # also log CPU / RAM / GPU usage


@dataclass
class TrainConfig:
    run: RunConfig = field(default_factory=RunConfig)
    data: DataLoadConfig = field(default_factory=DataLoadConfig)
    train: LoopConfig = field(default_factory=LoopConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    runs: RunsConfig = field(default_factory=RunsConfig)
    dvclive: DVCLiveConfig = field(default_factory=DVCLiveConfig)

    def __post_init__(self):
        checks = [
            (self.run.precision in PRECISIONS, f"run.precision must be one of {PRECISIONS}, got {self.run.precision!r}"),
            (self.optimizer.name in OPTIMIZERS, f"optimizer.name must be one of {OPTIMIZERS}, got {self.optimizer.name!r}"),
            (self.scheduler.name in SCHEDULERS, f"scheduler.name must be one of {SCHEDULERS}, got {self.scheduler.name!r}"),
            (0.0 <= self.scheduler.min_lr_ratio <= 1.0, "scheduler.min_lr_ratio must be between 0 and 1"),
            (0 <= self.scheduler.warmup_steps < self.train.max_steps, "scheduler.warmup_steps must be in [0, train.max_steps)"),
            (self.checkpoint.keep_last >= 1, "checkpoint.keep_last must be >= 1"),
            (self.train.loss_chunk_size >= 0, "train.loss_chunk_size must be >= 0"),
            (self.train.grad_clip >= 0, "train.grad_clip must be >= 0"),
        ]
        positive = {
            "data.seq_len": self.data.seq_len,
            "train.max_steps": self.train.max_steps,
            "train.batch_size": self.train.batch_size,
            "train.grad_accum_steps": self.train.grad_accum_steps,
            "train.log_every": self.train.log_every,
            "eval.every": self.eval.every,
            "eval.batches": self.eval.batches,
            "eval.batch_size": self.eval.batch_size,
            "checkpoint.save_every": self.checkpoint.save_every,
        }
        checks += [(v > 0, f"{k} must be > 0, got {v}") for k, v in positive.items()]

        for ok, message in checks:
            if not ok:
                raise ValueError(message)

    @property
    def tokens_per_step(self):
        return self.train.batch_size * self.train.grad_accum_steps * self.data.seq_len

    @classmethod
    def from_dict(cls, data):
        return build_dataclass(cls, data or {})

    @classmethod
    def from_yaml(cls, path=DEFAULT_TRAIN_CONFIG_PATH):
        return cls.from_dict(read_yaml(path))

    def to_dict(self):
        return to_plain(self)


def load_train_config(path=None):
    return TrainConfig.from_yaml(path or DEFAULT_TRAIN_CONFIG_PATH)
