"""Data preparation config loaded from configs/data/config.yaml."""

from dataclasses import dataclass, field

from helios.utils.config import REPO_ROOT, build_dataclass, read_yaml, to_plain

DEFAULT_DATA_CONFIG_PATH = REPO_ROOT / "configs" / "data" / "config.yaml"


@dataclass
class HFSourceConfig:
    name: str = "HuggingFaceFW/fineweb-edu"
    subset: str | None = "sample-10BT"
    split: str = "train"
    text_field: str = "text"
    streaming: bool = True


@dataclass
class LocalSourceConfig:
    path: str = "data/raw"
    patterns: list[str] = field(default_factory=lambda: ["**/*.txt", "**/*.jsonl"])
    text_field: str = "text"   # field read from each .jsonl line


@dataclass
class DataConfig:
    source: str = "hf"                       # hf | local
    hf: HFSourceConfig = field(default_factory=HFSourceConfig)
    local: LocalSourceConfig = field(default_factory=LocalSourceConfig)

    output_dir: str = "data/processed"       # writes train/tokens.bin, eval/tokens.bin, meta.json
    max_documents: int | None = 50000        # null = use the whole source
    min_characters: int = 32                 # skip documents shorter than this
    eval_fraction: float = 0.005             # share of documents held out for eval (every k-th document)
    tokenize_batch_size: int = 1000

    def __post_init__(self):
        if self.source not in ("hf", "local"):
            raise ValueError(f"source must be 'hf' or 'local', got {self.source!r}")
        if not 0.0 < self.eval_fraction < 1.0:
            raise ValueError(f"eval_fraction must be between 0 and 1, got {self.eval_fraction}")

    @classmethod
    def from_dict(cls, data):
        return build_dataclass(cls, data or {})

    @classmethod
    def from_yaml(cls, path=DEFAULT_DATA_CONFIG_PATH):
        return cls.from_dict(read_yaml(path))

    def to_dict(self):
        return to_plain(self)


def load_data_config(path=None):
    return DataConfig.from_yaml(path or DEFAULT_DATA_CONFIG_PATH)
