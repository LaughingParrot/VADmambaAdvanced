import json

import pytest

from preprocess.config_loader import load_dataset_config

PROFILES = {
    "base": {"h": 256, "batch_size": 1, "seed": 1},
    "mid": {"inherit": "base", "batch_size": 4},
    "leaf": {"inherit": "mid", "seed": 9},
    "a": {"inherit": "b"},
    "b": {"inherit": "a"},
}


@pytest.fixture
def cfg_path(tmp_path):
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(PROFILES))
    return str(p)


def test_inheritance_chain(cfg_path):
    cfg = load_dataset_config("leaf", cfg_path)
    assert (cfg.h, cfg.batch_size, cfg.seed) == (256, 4, 9)
    assert "inherit" not in cfg


def test_cli_override_wins_but_none_is_ignored(cfg_path):
    cfg = load_dataset_config("leaf", cfg_path, {"seed": 5, "batch_size": None})
    assert cfg.seed == 5 and cfg.batch_size == 4


def test_cyclic_inheritance_rejected(cfg_path):
    with pytest.raises(ValueError):
        load_dataset_config("a", cfg_path)


def test_unknown_dataset(cfg_path):
    with pytest.raises(KeyError):
        load_dataset_config("nope", cfg_path)


def test_tracked_template_is_valid_and_complete():
    for name in ("ped2", "avenue", "shanghaitech", "fall_detect", "harbour", "tvad"):
        cfg = load_dataset_config(name, "dataset/dataset_configs.json.template")
        assert cfg.t_length == 16 and cfg.dataset_type == name
