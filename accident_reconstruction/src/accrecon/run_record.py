"""Run record: who/what/when/how for every pipeline run (reproducibility)."""
from __future__ import annotations

import json
import platform
import shutil
import uuid
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

PACKAGES = ["numpy", "opencv-python", "pydantic", "PyYAML", "torch", "torchvision",
            "ultralytics", "pandas", "matplotlib"]


def package_versions() -> dict[str, str | None]:
    out = {}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def hardware_info() -> dict:
    info = {"platform": platform.platform(), "machine": platform.machine(),
            "processor": platform.processor(), "python": platform.python_version()}
    try:
        import torch
        info["torch_cuda_available"] = torch.cuda.is_available()
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        info["torch_threads"] = torch.get_num_threads()
    except ImportError:
        info["torch_cuda_available"] = None
    return info


def start_run(out_dir: str | Path, clip_id: str, config_path: str | Path, stage: str) -> dict:
    """Create the run directory, copy the config into it and return the run record dict."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    shutil.copy(config_path, out_dir / f"config_{run_id}.yaml")
    return {
        "run_id": run_id, "clip_id": clip_id, "stage": stage,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "packages": package_versions(), "hardware": hardware_info(),
        "config_copy": f"config_{run_id}.yaml", "stages": [],
    }


def save_run(record: dict, out_dir: str | Path) -> Path:
    p = Path(out_dir) / "run_record.json"
    history = json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
    history.append(record)
    p.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return p
