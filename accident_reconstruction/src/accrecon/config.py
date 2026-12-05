"""Load and validate configs/config.yaml."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "config.yaml"


class _Section(BaseModel):
    model_config = ConfigDict(extra="allow")


class ProjectCfg(_Section):
    name: str
    config_version: str
    output_dir: str
    raw_data_dir: str
    manifest_path: str


class PreprocessingCfg(_Section):
    cv_fps: Union[Literal["native"], float]
    timestamps_source: Literal["container", "index"]
    enhancement: Literal["none", "detector_input_only"] = "none"
    resize: dict[str, Any]
    vlm_keyframes: dict[str, Any]

    @field_validator("cv_fps")
    @classmethod
    def _fps_floor(cls, v):
        if v != "native" and float(v) < 10:
            raise ValueError("cv_fps below 10 breaks tracking (see decision log); use 'native' or >= 10")
        return v


class DetectionCfg(_Section):
    model: str
    imgsz: int = Field(gt=0)
    device: str
    classes: list[str]
    class_conf: dict[str, float]
    tracker_conf_floor: float = Field(default=0.1, ge=0, le=1)  # boxes passed to the tracker

    @field_validator("class_conf")
    @classmethod
    def _conf_range(cls, v):
        for k, c in v.items():
            if not 0 <= c <= 1:
                raise ValueError(f"class_conf[{k}]={c} out of [0,1]")
        return v


class PipelineConfig(_Section):
    project: ProjectCfg
    models: dict[str, Any] = {"weights_dir": "~/venvs/weights"}
    preprocessing: PreprocessingCfg
    privacy: dict[str, Any]
    detection: DetectionCfg
    tracking: dict[str, Any]
    incident: dict[str, Any]
    vlm: dict[str, Any]
    verification: dict[str, Any]
    report: dict[str, Any]


def load_config(path: str | Path = DEFAULT_CONFIG) -> PipelineConfig:
    """Environment overrides (machine settings, never results): ACCRECON_WEIGHTS_DIR replaces models.weights_dir, so a
    fresh machine or a clean-setup test can keep its weights elsewhere without editing the config; ACCRECON_DEVICE
    (e.g. 'cuda:0') replaces detection.device, so the same config runs on a GPU server (see compute_device())."""
    import os
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if os.environ.get("ACCRECON_WEIGHTS_DIR"):
        raw.setdefault("models", {})["weights_dir"] = os.environ["ACCRECON_WEIGHTS_DIR"]
    if os.environ.get("ACCRECON_DEVICE"):
        raw.setdefault("detection", {})["device"] = os.environ["ACCRECON_DEVICE"]
    return PipelineConfig.model_validate(raw)


def compute_device() -> str:
    """Device for the YOLO models (privacy masking, detection): ACCRECON_DEVICE, else 'cpu'."""
    import os
    return os.environ.get("ACCRECON_DEVICE") or "cpu"


def weights_path(cfg: PipelineConfig, name: str) -> Path:
    """Resolve a weights filename against models.weights_dir (supports '~')."""
    return Path(cfg.models["weights_dir"]).expanduser() / name
