import copy

import pytest
import yaml
from pydantic import ValidationError

from accrecon.config import DEFAULT_CONFIG, PipelineConfig, load_config


def test_config_loads():
    cfg = load_config()
    assert cfg.preprocessing.cv_fps == "native"
    assert cfg.preprocessing.enhancement == "none"          # super resolution OFF
    assert cfg.privacy["order"] == "mask_for_display_and_vlm"
    assert set(cfg.detection.class_conf) == set(cfg.detection.classes)


def test_low_fps_rejected():
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    bad = copy.deepcopy(raw); bad["preprocessing"]["cv_fps"] = 3
    with pytest.raises(ValidationError):
        PipelineConfig.model_validate(bad)


def test_bad_enhancement_rejected():
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    raw["preprocessing"]["enhancement"] = "real_esrgan"
    with pytest.raises(ValidationError):
        PipelineConfig.model_validate(raw)
