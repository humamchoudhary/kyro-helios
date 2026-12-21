import pytest

from helios.models.config import DEFAULT_CONFIG_PATH, HeliosConfig, load_config


def test_repo_yaml_loads():
    assert DEFAULT_CONFIG_PATH.exists()
    cfg = load_config()
    assert cfg.model.name == "helios"
    assert cfg.model.full_name == f"{cfg.model.name}-{cfg.model.variant}-{cfg.model.version}"
    assert isinstance(cfg.model.version, str)
    assert cfg.architecture.dim % cfg.attention.num_heads == 0


def test_partial_dict_uses_defaults():
    cfg = HeliosConfig.from_dict({"architecture": {"dim": 128}, "attention": {"num_heads": 2}})
    assert cfg.architecture.dim == 128
    assert cfg.architecture.n_stages == HeliosConfig().architecture.n_stages
    assert cfg.attention.mla.kv_latent_dim == HeliosConfig().attention.mla.kv_latent_dim


def test_unknown_key_rejected():
    with pytest.raises(KeyError, match="moe"):
        HeliosConfig.from_dict({"moe": {"num_expert": 8}})


def test_vocab_size_not_in_config():
    with pytest.raises(KeyError):
        HeliosConfig.from_dict({"architecture": {"vocab_size": 32000}})


def test_invalid_values_rejected():
    with pytest.raises(ValueError, match="divisible"):
        HeliosConfig.from_dict({"architecture": {"dim": 100}, "attention": {"num_heads": 3}})
    with pytest.raises(ValueError, match="top_k"):
        HeliosConfig.from_dict({"moe": {"num_experts": 4, "top_k": 8}})
    with pytest.raises(TypeError, match="true/false"):
        HeliosConfig.from_dict({"attn_res": {"checkpoint": "yes"}})
    with pytest.raises(TypeError, match="integer"):
        HeliosConfig.from_dict({"architecture": {"dim": 512.5}})


def test_roundtrip():
    cfg = load_config()
    assert HeliosConfig.from_dict(cfg.to_dict()) == cfg
