from pathlib import Path

import pytest
from pydantic import ValidationError

from localfaceswap.config import SwapConfig, load_config, load_video_config
from localfaceswap.exceptions import ConfigError

REPO = Path(__file__).resolve().parents[2]


def write_yaml(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "cfg.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_defaults_match_contract():
    cfg = SwapConfig()
    assert (cfg.backend, cfg.device, cfg.source_face_index, cfg.target_face_index) == (
        "inswapper",
        "cpu",
        0,
        0,
    )
    assert cfg.enhancement is False and cfg.strict_provider is True


def test_config_is_frozen():
    cfg = SwapConfig()
    with pytest.raises(ValidationError):
        cfg.device = "cuda"  # type: ignore[misc]


def test_precedence_cli_over_env_over_yaml(tmp_path):
    path = write_yaml(tmp_path, "runtime:\n  provider: cuda\n  threads: 2\n")
    env = {"LOCALFACESWAP_THREADS": "3"}
    cfg = load_config(path, env=env, threads=None)
    assert cfg.device == "cuda" and cfg.threads == 3
    cfg = load_config(path, env=env, threads=5)
    assert cfg.threads == 5


def test_env_selects_yaml_file(tmp_path):
    path = write_yaml(tmp_path, "swap:\n  target_face_index: 2\n")
    cfg = load_config(env={"LOCALFACESWAP_CONFIG": str(path)})
    assert cfg.target_face_index == 2


def test_unknown_yaml_key_rejected(tmp_path):
    with pytest.raises(ConfigError, match="unknown config key"):
        load_config(write_yaml(tmp_path, "runtime:\n  turbo: true\n"), env={})


def test_invalid_value_rejected(tmp_path):
    with pytest.raises(ConfigError):
        load_config(write_yaml(tmp_path, "runtime:\n  provider: tpu\n"), env={})
    with pytest.raises(ConfigError, match="multiples of 32"):
        load_config(env={}, detection_sizes=[100])


def test_video_mode_and_resize_rejected(tmp_path):
    with pytest.raises(ConfigError, match="image only"):
        load_config(write_yaml(tmp_path, "application:\n  mode: video\n"), env={})
    with pytest.raises(ConfigError, match="preserve_target_resolution"):
        load_config(write_yaml(tmp_path, "swap:\n  preserve_target_resolution: false\n"), env={})


def test_profile_presets_and_explicit_override():
    fast = load_config(env={}, profile="fast")
    assert fast.mask_mode == "ellipse" and fast.color_matching is False
    balanced = load_config(env={})
    assert balanced.mask_mode == "landmark" and balanced.color_matching is True
    assert balanced.mouth_mask and not balanced.occlusion_mask
    assert balanced.face_shape_morph == 0.75 and fast.face_shape_morph == 0.0
    assert not fast.mouth_mask and not fast.occlusion_mask
    assert SwapConfig().mask_mode == balanced.mask_mode  # field defaults == balanced preset
    custom = load_config(env={}, profile="fast", color_matching=True)
    assert custom.mask_mode == "ellipse" and custom.color_matching is True


def test_profiles_and_enhancement():
    high = load_config(env={}, profile="high")
    assert high.enhancement and high.enhancement_model == "gpen_bfr_512" and high.occlusion_mask
    assert load_config(env={}).enhancement  # balanced restores upscaled faces
    assert not load_config(env={}, profile="fast").enhancement
    assert SwapConfig().enhancement is False  # plan contract for the bare field default
    assert load_config(env={}, enhancement=False).enhancement is False


@pytest.mark.parametrize("name", ["default", "cpu", "cuda", "quality"])
def test_shipped_configs_are_valid(name):
    cfg = load_config(REPO / "configs" / f"{name}.yaml", env={})
    # AGENTS.md: no face enhancement by default in the CPU/minimal profile
    assert cfg.enhancement is (name != "cpu")
    assert load_video_config(REPO / "configs" / f"{name}.yaml", env={}).enhancement is False


def test_config_hash_stable():
    assert SwapConfig().config_hash() == SwapConfig().config_hash()
    assert SwapConfig().config_hash() != SwapConfig(threads=2).config_hash()


def test_detection_sizes_yaml_forms(tmp_path):
    assert load_config(env={}).detection_sizes == (320, 640)
    single = load_config(write_yaml(tmp_path, "detection:\n  input_size: 320\n"), env={})
    assert single.detection_sizes == (320,)
    multi = load_config(
        write_yaml(tmp_path, "detection:\n  input_sizes: [640, 320, 640]\n"), env={}
    )
    assert multi.detection_sizes == (320, 640)
    with pytest.raises(ConfigError, match="either"):
        load_config(
            write_yaml(tmp_path, "detection:\n  input_size: 320\n  input_sizes: [640]\n"), env={}
        )
    with pytest.raises(ConfigError):
        load_config(env={}, detection_sizes=[])
