"""Model configuration loaded from configs/model/config.yaml.

The dataclasses mirror the YAML layout one-to-one. Unknown keys raise an error,
so a typo in the YAML fails loudly instead of being silently ignored.
"""

from dataclasses import dataclass, field

from helios.utils.config import REPO_ROOT, build_dataclass, read_yaml, to_plain

DEFAULT_MODEL_CONFIG_PATH = REPO_ROOT / "configs" / "model" / "config.yaml"

KDA_MODES = ("chunk", "fused_recurrent")


@dataclass
class ModelInfo:
    name: str = "helios"
    variant: str = "solar"
    version: str = "0.1.0"
    description: str = ""

    @property
    def full_name(self):
        return f"{self.name}-{self.variant}-{self.version}"


@dataclass
class TokenizerConfig:
    name: str = "HuggingFaceTB/SmolLM2-135M"  # Hugging Face tokenizer id (transformers.AutoTokenizer)
    eos_token: str = "<|endoftext|>"  # document separator in training data, stop token when sampling


@dataclass
class ArchitectureConfig:
    vocab_size: int = 49152  # embedding / LM head rows; must be >= the tokenizer size
    dim: int = 512  # residual stream width
    num_stages: int = 80  # each stage = attention (SDPA or KDA) + MoE
    tie_embeddings: bool = True  # LM head reuses the token embedding matrix
    norm_eps: float = 1e-6  # RMSNorm epsilon (model, stage and SDPA norms)


@dataclass
class KDAConfig:
    head_dim: int = 64
    num_heads: int | None = None  # null = dim // head_dim
    mode: str = "chunk"  # chunk | fused_recurrent (training always uses chunk)


@dataclass
class AttentionConfig:
    sdpa_every: int = 2  # stage i uses SDPA when i % sdpa_every == 0, otherwise KDA
    kda: KDAConfig = field(default_factory=KDAConfig)


@dataclass
class MoEConfig:
    num_experts: int = 32
    hidden_dim: int = 1024  # routed expert hidden width
    top_k: int = 2  # routed experts per token
    shared_hidden_dim: int | None = 2048  # shared expert hidden width (null = hidden_dim)
    shared_gate: bool = True  # sigmoid gate on the shared expert output


@dataclass
class OffloadConfig:
    """Inference only: stream stages CPU <-> GPU. Training always keeps the whole model on the GPU."""

    enabled: bool = True
    prefetch_stages: int = 24  # future stages preloaded onto the GPU ahead of the active one


@dataclass
class HeliosConfig:
    model: ModelInfo = field(default_factory=ModelInfo)
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    architecture: ArchitectureConfig = field(default_factory=ArchitectureConfig)
    attention: AttentionConfig = field(default_factory=AttentionConfig)
    moe: MoEConfig = field(default_factory=MoEConfig)
    offload: OffloadConfig = field(default_factory=OffloadConfig)

    def __post_init__(self):
        arch, kda, moe = self.architecture, self.attention.kda, self.moe
        positive = {
            "architecture.vocab_size": arch.vocab_size,
            "architecture.dim": arch.dim,
            "architecture.num_stages": arch.num_stages,
            "attention.sdpa_every": self.attention.sdpa_every,
            "attention.kda.head_dim": kda.head_dim,
            "moe.num_experts": moe.num_experts,
            "moe.hidden_dim": moe.hidden_dim,
            "offload.prefetch_stages": self.offload.prefetch_stages,
        }
        for key, value in positive.items():
            if value <= 0:
                raise ValueError(f"{key} must be > 0, got {value}")

        if kda.num_heads is None and arch.dim % kda.head_dim != 0:
            raise ValueError(
                f"architecture.dim ({arch.dim}) must be divisible by attention.kda.head_dim ({kda.head_dim}) "
                "when attention.kda.num_heads is null"
            )
        if kda.num_heads is not None and kda.num_heads <= 0:
            raise ValueError(f"attention.kda.num_heads must be > 0, got {kda.num_heads}")
        if kda.mode not in KDA_MODES:
            raise ValueError(f"attention.kda.mode must be one of {KDA_MODES}, got {kda.mode!r}")
        if not 1 <= moe.top_k <= moe.num_experts:
            raise ValueError(f"moe.top_k ({moe.top_k}) must be between 1 and moe.num_experts ({moe.num_experts})")
        if moe.shared_hidden_dim is not None and moe.shared_hidden_dim <= 0:
            raise ValueError(f"moe.shared_hidden_dim must be > 0 or null, got {moe.shared_hidden_dim}")

    @property
    def kda_num_heads(self):
        kda = self.attention.kda
        return kda.num_heads if kda.num_heads is not None else self.architecture.dim // kda.head_dim

    @classmethod
    def from_dict(cls, data):
        return build_dataclass(cls, data or {})

    @classmethod
    def from_yaml(cls, path=DEFAULT_MODEL_CONFIG_PATH):
        return cls.from_dict(read_yaml(path))

    def to_dict(self):
        return to_plain(self)


def load_model_config(path=None):
    """Load the model config. Defaults to configs/model/config.yaml in the repo."""
    return HeliosConfig.from_yaml(path or DEFAULT_MODEL_CONFIG_PATH)
