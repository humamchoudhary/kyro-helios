"""Model configuration loaded from configs/model/config.yaml.

The dataclasses mirror the YAML layout one-to-one. Unknown keys raise an error,
so a typo in the YAML fails loudly instead of being silently ignored.
"""

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import get_type_hints

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "model" / "config.yaml"


@dataclass
class ModelInfo:
    name: str = "helios"
    variant: str = "solar"
    version: str = "0.0.1"
    description: str = ""

    @property
    def full_name(self):
        return f"{self.name}-{self.variant}-{self.version}"


@dataclass
class ArchitectureConfig:
    dim: int = 512
    n_stages: int = 6
    hybrid_layers_per_stage: int = 3


@dataclass
class KDAConfig:
    mode: str = "chunk"


@dataclass
class SlidingWindowConfig:
    window_size: int = 128


@dataclass
class MLAConfig:
    kv_latent_dim: int = 64
    dropout: float = 0.0


@dataclass
class AttentionConfig:
    num_heads: int = 8
    kda: KDAConfig = field(default_factory=KDAConfig)
    sliding_window: SlidingWindowConfig = field(default_factory=SlidingWindowConfig)
    mla: MLAConfig = field(default_factory=MLAConfig)


@dataclass
class MoEConfig:
    num_experts: int = 32
    top_k: int = 4
    latent_dim: int = 256
    expert_hidden_dim: int = 256


@dataclass
class AttnResConfig:
    checkpoint: bool = True


@dataclass
class HeliosConfig:
    model: ModelInfo = field(default_factory=ModelInfo)
    architecture: ArchitectureConfig = field(default_factory=ArchitectureConfig)
    attention: AttentionConfig = field(default_factory=AttentionConfig)
    moe: MoEConfig = field(default_factory=MoEConfig)
    attn_res: AttnResConfig = field(default_factory=AttnResConfig)

    def __post_init__(self):
        dim = self.architecture.dim
        heads = self.attention.num_heads
        if dim % heads != 0:
            raise ValueError(f"architecture.dim ({dim}) must be divisible by attention.num_heads ({heads})")
        if not 1 <= self.moe.top_k <= self.moe.num_experts:
            raise ValueError(
                f"moe.top_k ({self.moe.top_k}) must be between 1 and moe.num_experts ({self.moe.num_experts})"
            )
        if self.attention.kda.mode not in ("chunk", "fused_recurrent"):
            raise ValueError(f"attention.kda.mode must be 'chunk' or 'fused_recurrent', got {self.attention.kda.mode!r}")

    @classmethod
    def from_dict(cls, data):
        return _build(cls, data or {}, prefix="")

    @classmethod
    def from_yaml(cls, path=DEFAULT_CONFIG_PATH):
        with open(path) as f:
            return cls.from_dict(yaml.safe_load(f))

    def to_dict(self):
        return asdict(self)


def _build(cls, data, prefix):
    if not isinstance(data, dict):
        raise TypeError(f"config section '{prefix or 'root'}' must be a mapping, got {type(data).__name__}")

    hints = get_type_hints(cls)
    known = {f.name for f in fields(cls)}

    unknown = set(data) - known
    if unknown:
        raise KeyError(f"unknown config key(s) in '{prefix or 'root'}': {sorted(unknown)}")

    kwargs = {}
    for name, value in data.items():
        hint = hints[name]
        key = f"{prefix}.{name}" if prefix else name
        if is_dataclass(hint):
            kwargs[name] = _build(hint, value, key)
        elif hint is bool and not isinstance(value, bool):
            raise TypeError(f"config key '{key}' must be true/false, got {value!r}")
        elif hint is int and isinstance(value, float) and not value.is_integer():
            raise TypeError(f"config key '{key}' must be an integer, got {value!r}")
        else:
            # YAML reads "0.0.1" as a string but 1.0 as a float; coerce to the declared type
            kwargs[name] = hint(value)

    return cls(**kwargs)


def load_config(path=None):
    """Load the model config. Defaults to configs/model/config.yaml in the repo."""
    return HeliosConfig.from_yaml(path or DEFAULT_CONFIG_PATH)
