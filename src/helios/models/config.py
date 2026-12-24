"""Model configuration loaded from configs/model/config.yaml.

The dataclasses mirror the YAML layout one-to-one. Unknown keys raise an error,
so a typo in the YAML fails loudly instead of being silently ignored.
vocab_size is not part of the config: it comes from the tokenizer named here.
"""

from dataclasses import dataclass, field

from helios.utils.config import REPO_ROOT, build_dataclass, read_yaml, to_plain

DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "model" / "config.yaml"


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
class TokenizerConfig:
    name: str = "Qwen/Qwen3-0.6B"   # Hugging Face tokenizer id (loaded with transformers.AutoTokenizer)
    eos_token: str = "<|endoftext|>"  # document separator in training data, stop token when sampling
    pad_vocab_to_multiple_of: int = 128


@dataclass
class ArchitectureConfig:
    dim: int = 512
    n_stages: int = 6
    hybrid_layers_per_stage: int = 3
    tie_embeddings: bool = True


@dataclass
class KDAConfig:
    mode: str = "chunk"
    safe_gate: bool = False           # needs lower_bound; enables fla's faster tensor-core kernels
    lower_bound: float | None = None  # gate clamp in log space, e.g. -5.0


@dataclass
class SlidingWindowConfig:
    window_size: int = 128
    rope_base: float = 10000.0


@dataclass
class MLAConfig:
    kv_latent_dim: int = 64
    dropout: float = 0.0
    rope: bool = True           # rotary position signal on the global layer
    rope_base: float = 10000.0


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
    capacity_factor: float = 2.0  # training slot budget per expert (x average load); eval never drops
    aux_weight: float = 0.01  # load-balancing loss weight per MoE layer (0 disables it)


@dataclass
class AttnResConfig:
    checkpoint: bool = True
    checkpoint_sublayers: bool = False  # recompute attention / MoE sublayers in backward

@dataclass
class ShardingConfig:
    shard: bool = False
    cpu_offload: bool = False
    stage_group: int = 1


@dataclass
class HeliosConfig:
    model: ModelInfo = field(default_factory=ModelInfo)
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    architecture: ArchitectureConfig = field(default_factory=ArchitectureConfig)
    attention: AttentionConfig = field(default_factory=AttentionConfig)
    moe: MoEConfig = field(default_factory=MoEConfig)
    attn_res: AttnResConfig = field(default_factory=AttnResConfig)
    sharding: ShardingConfig = field(default_factory=ShardingConfig)

    def __post_init__(self):
        dim = self.architecture.dim
        heads = self.attention.num_heads
        if dim % heads != 0:
            raise ValueError(f"architecture.dim ({dim}) must be divisible by attention.num_heads ({heads})")
        if not 1 <= self.moe.top_k <= self.moe.num_experts:
            raise ValueError(
                f"moe.top_k ({self.moe.top_k}) must be between 1 and moe.num_experts ({self.moe.num_experts})"
            )
        if (dim // heads) % 2 != 0:
            raise ValueError(f"head_dim ({dim // heads}) must be even for RoPE")
        if self.attention.kda.mode not in ("chunk", "fused_recurrent"):
            raise ValueError(f"attention.kda.mode must be 'chunk' or 'fused_recurrent', got {self.attention.kda.mode!r}")
        if self.attention.kda.safe_gate and self.attention.kda.lower_bound is None:
            raise ValueError("attention.kda.safe_gate needs attention.kda.lower_bound (e.g. -5.0)")
        if self.moe.capacity_factor <= 0:
            raise ValueError("moe.capacity_factor must be > 0")
        if self.tokenizer.pad_vocab_to_multiple_of < 1:
            raise ValueError("tokenizer.pad_vocab_to_multiple_of must be >= 1")

    @classmethod
    def from_dict(cls, data):
        return build_dataclass(cls, data or {})

    @classmethod
    def from_yaml(cls, path=DEFAULT_CONFIG_PATH):
        return cls.from_dict(read_yaml(path))

    def to_dict(self):
        return to_plain(self)


def load_config(path=None):
    """Load the model config. Defaults to configs/model/config.yaml in the repo."""
    return HeliosConfig.from_yaml(path or DEFAULT_CONFIG_PATH)
