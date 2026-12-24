"""Training configuration loaded from configs/train/config.yaml."""

from dataclasses import dataclass, field

from helios.utils.config import REPO_ROOT, build_dataclass, read_yaml, to_plain

DEFAULT_TRAIN_CONFIG_PATH = REPO_ROOT / "configs" / "train" / "config.yaml"


@dataclass
class RunConfig:
    name: str | None = None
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
    loss_chunk_size: int = 1024  # tokens per LM-head + cross-entropy chunk (0 = whole micro-batch at once)
    log_every: int = 10
    early_stopping_patience: int = 0
    display: str = "rich"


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
    fused: bool = True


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
    resume_from: str | None = None


@dataclass
class PathConfig:
    path: str = ""


@dataclass
class TrainConfig:
    run: RunConfig = field(default_factory=RunConfig)
    data: DataLoadConfig = field(default_factory=DataLoadConfig)
    train: LoopConfig = field(default_factory=LoopConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    runs: PathConfig = field(default_factory=lambda: PathConfig("artifacts/runs"))
    exports: PathConfig = field(default_factory=lambda: PathConfig("artifacts/exports"))

    def __post_init__(self):
        checks = [
            (self.train.display in ("rich", "plain"), f"train.display must be rich or plain, got {self.train.display!r}"),
            (self.run.precision in ("bf16", "fp16", "fp32"), f"run.precision must be bf16, fp16 or fp32, got {self.run.precision!r}"),
            (
                self.optimizer.name in ("adamw", "adamw8bit"),
                f"optimizer.name must be 'adamw' or 'adamw8bit', got {self.optimizer.name!r}",
            ),
            (self.scheduler.name in ("cosine", "linear", "constant"), f"scheduler.name must be cosine, linear or constant, got {self.scheduler.name!r}"),
            (0.0 <= self.scheduler.min_lr_ratio <= 1.0, "scheduler.min_lr_ratio must be between 0 and 1"),
            (self.scheduler.warmup_steps < self.train.max_steps, "scheduler.warmup_steps must be smaller than train.max_steps"),
            (self.checkpoint.keep_last >= 1, "checkpoint.keep_last must be >= 1"),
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
