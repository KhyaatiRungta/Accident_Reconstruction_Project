"""End-to-end pipeline as a BACKGROUND JOB (PROJECT_CONTEXT 6.13: never inside the Streamlit request).

create_job()  validates the upload, stores it in data/raw/uploads/ (access-controlled, never in git), writes
              outputs/_jobs/<job_id>/status.json and starts `python -m accrecon.pipeline --job <job_id>` as a separate
              process. The UI only reads status.json / log.txt (polling).
run_job()     Phase 0 (metadata, properties) -> 1 (frames + masking) -> 2 (detection + tracking) -> 3 (candidates,
              then the privacy fixes that need Phase 3: accrecon.privacy_fix)
              -> 4 (evidence packages; the VLM runs only if a CUDA GPU is available, otherwise this is recorded and
              the VLM step can be run later on a GPU machine) -> 5 (verification) -> 6 (final report).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from .config import REPO_ROOT, load_config

STAGES = [("phase0", "Video check and metadata"), ("phase1", "Frames and privacy masking"),
          ("phase2", "Detection and tracking"), ("phase3", "Incident candidates"),
          ("phase4", "VLM reconstruction"), ("phase5", "Verification and contributing factors"),
          ("phase6", "Final report")]
ALLOWED_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
MAX_BYTES = 200 * 1024 * 1024        # = Streamlit's default upload limit (server.maxUploadSize)


def jobs_root(cfg=None) -> Path:
    cfg = cfg or load_config()
    return REPO_ROOT / cfg.project.output_dir / "_jobs"


def uploads_root(cfg=None) -> Path:
    cfg = cfg or load_config()
    return REPO_ROOT / cfg.project.raw_data_dir / "uploads"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_status(job_id: str, cfg=None) -> dict:
    p = jobs_root(cfg) / job_id / "status.json"
    for _ in range(3):                        # the job may be writing it: retry on a partial read
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            time.sleep(0.05)
    return {"job_id": job_id, "state": "unknown"}


def _write_status(job_dir: Path, st: dict) -> None:
    tmp = job_dir / "status.json.tmp"
    tmp.write_text(json.dumps(st, indent=1), encoding="utf-8")
    os.replace(tmp, job_dir / "status.json")       # atomic: the UI never sees half a file


def list_jobs(cfg=None) -> list[dict]:
    root = jobs_root(cfg)
    if not root.exists():
        return []
    return sorted((read_status(d.name, cfg) for d in root.iterdir() if (d / "status.json").exists()),
                  key=lambda s: s.get("created", ""), reverse=True)


def validate_upload(filename: str, data: bytes) -> list[str]:
    problems = []
    if Path(filename).suffix.lower() not in ALLOWED_EXT:
        problems.append(f"unsupported file type {Path(filename).suffix!r}; allowed: {sorted(ALLOWED_EXT)}")
    if len(data) > MAX_BYTES:
        problems.append(f"file too large ({len(data) / 1e6:.0f} MB > {MAX_BYTES / 1e6:.0f} MB)")
    if not data:
        problems.append("empty file")
    return problems


def create_job(filename: str, data: bytes, metadata: dict, moving_camera: bool = False, cfg=None,
               start: bool = True) -> str:
    """Store the upload, check that it opens as a video, write the job, start the background process."""
    from .video_io import probe_video
    cfg = cfg or load_config()
    problems = validate_upload(filename, data)
    if problems:
        raise ValueError("; ".join(problems))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    label = re.sub(r"[^a-z0-9]+", "_", (metadata.get("label") or "").lower()).strip("_")[:24]
    clip_id = f"upload_{stamp}" + (f"_{label}" if label else "")
    up = uploads_root(cfg)
    up.mkdir(parents=True, exist_ok=True)
    video = up / f"{clip_id}{Path(filename).suffix.lower()}"
    video.write_bytes(data)
    try:
        props = probe_video(video, scan_timestamps=False)
        if props.frame_count <= 0 or props.fps <= 0:
            raise ValueError("no frames")
    except Exception as e:
        video.unlink(missing_ok=True)
        raise ValueError(f"the file does not open as a video ({e})") from e
    job_dir = jobs_root(cfg) / clip_id
    job_dir.mkdir(parents=True, exist_ok=True)
    rel = video.relative_to(REPO_ROOT) if video.is_relative_to(REPO_ROOT) else video   # absolute outside the repo
    st = {"job_id": clip_id, "clip_id": clip_id, "video": str(rel), "state": "queued",
          "created": _now(), "moving_camera": bool(moving_camera),
          "metadata": {k: (v or None) for k, v in metadata.items() if k != "label"},
          "video_properties": {"fps": props.fps, "frames": props.frame_count, "width": props.width,
                               "height": props.height, "duration_seconds": props.duration_seconds},
          "stages": [{"key": k, "name": n, "state": "pending"} for k, n in STAGES]}
    _write_status(job_dir, st)
    if start:
        start_job(clip_id, cfg)
    return clip_id


def start_job(job_id: str, cfg=None) -> None:
    job_dir = jobs_root(cfg) / job_id
    log = open(job_dir / "log.txt", "a", encoding="utf-8")
    flags = 0
    if os.name == "nt":                       # survive the Streamlit session; no console window
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "CREATE_NO_WINDOW", 0)
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT / "src"), PYTHONIOENCODING="utf-8")
    subprocess.Popen([sys.executable, "-m", "accrecon.pipeline", "--job", job_id], cwd=str(REPO_ROOT), stdout=log,
                     stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, creationflags=flags, env=env,
                     close_fds=True)


def _vlm_backend(cfg, log):
    """A real VLM only where a CUDA GPU exists; None otherwise (recorded, never faked with the mock)."""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
    except Exception:
        return None
    from .vlm_backends import QwenBackend
    v = cfg.vlm
    log(f"loading {v['model_repo']} on the GPU")
    return QwenBackend(v.get("model_path") or v["model_repo"], None if v.get("model_path") else v.get("revision"),
                       v.get("dtype", "float16"), int(v.get("max_new_tokens", 3072)), bool(v.get("load_in_4bit", False)))


def run_job(job_id: str, cfg=None) -> dict:
    cfg = cfg or load_config()
    job_dir = jobs_root(cfg) / job_id
    st = read_status(job_id, cfg)
    out_root = REPO_ROOT / cfg.project.output_dir
    clip_id, video = st["clip_id"], REPO_ROOT / st["video"]
    out = out_root / clip_id
    st["state"], st["started"], st["pid"] = "running", _now(), os.getpid()
    _write_status(job_dir, st)

    def log(m):
        print(m, flush=True)

    def stage(key, fn):
        s = next(x for x in st["stages"] if x["key"] == key)
        s["state"], s["started"] = "running", _now()
        _write_status(job_dir, st)
        t0 = time.time()
        log(f"=== {key}: {s['name']}")
        note = fn()
        s["state"], s["seconds"] = "done", round(time.time() - t0, 1)
        if note:
            s["note"] = note
        _write_status(job_dir, st)

    try:
        def p0():
            from .preview import preview_clip
            from .schemas import InputMetadata
            meta = InputMetadata(clip_id=clip_id, source_video=video.name, **st["metadata"])
            preview_clip(video, meta, out_root)

        def p1():
            from .phase1 import run_phase1
            from .privacy import build_detectors
            run_phase1(video, clip_id, cfg, out_root, detectors=build_detectors(cfg), log=log)

        def p2():
            from ultralytics import YOLO

            from .config import weights_path
            from .phase2 import run_phase2
            run_phase2(video, clip_id, cfg, out_root, model=YOLO(str(weights_path(cfg, cfg.detection.model))), log=log,
                       moving_camera=st["moving_camera"])

        def p3():
            from .phase3 import run_phase3
            from .privacy_fix import apply_privacy_fixes
            run_phase3(video, clip_id, cfg, out_root, log=log, moving_camera=st["moving_camera"])
            # privacy fixes that need Phase 3 (people lying on the road, oversized head masks): BEFORE anything is
            # shown or sent to a VLM; Phase 3 is re-run on the corrected masks when they change
            fx = apply_privacy_fixes(video, out, cfg, moving_camera=st["moving_camera"], log=log)
            n = len(json.loads((out / "collision_analysis.json").read_text(encoding="utf-8"))["candidates"])
            extra = f"; privacy fix: {fx['lying_person_masks']} lying-person mask(s)" if fx["lying_person_masks"] else ""
            return f"{n} candidate window(s){extra}"

        def p4():
            from .phase4 import build_phase4, run_phase4
            from .schemas import ReconstructionSet
            dirs = build_phase4(out, cfg)
            backend = _vlm_backend(cfg, log) if dirs else None
            if dirs and backend is None:
                rs = ReconstructionSet(clip_id=clip_id, note=(
                    "VLM step not run: no CUDA GPU on this machine. The evidence packages are built "
                    "(phase4/packages); run 'scripts/run_phase4.py run' on a GPU machine and import the results, "
                    "then re-run Phases 5-6. Verification below uses computer-vision evidence only."))
                (out / "reconstruction.json").write_text(rs.model_dump_json(indent=1), encoding="utf-8")
                (out / "phase4").mkdir(exist_ok=True)
                (out / "phase4" / "validation.json").write_text(json.dumps(
                    {"backend": "none (no GPU)", "model_repo": None, "model_revision": None, "candidates": []},
                    indent=1), encoding="utf-8")
                return f"{len(dirs)} package(s) built; VLM not run (no GPU)"
            run_phase4(out, cfg, backend, log=log) if dirs else run_phase4(out, cfg, _NoModel(), log=log)
            return f"{len(dirs)} window(s) reconstructed" if dirs else "no candidate window: VLM not needed"

        def p5():
            from .phase5 import run_phase5
            s = run_phase5(out, cfg, log=log)
            return f"{s['claims']} claim(s), {s['factors']} factor(s)" + (" (abstained)" if s["abstained"] else "")

        def p6():
            from .report_generation import run_phase6
            run_phase6(out, log=log)

        for key, fn in zip([k for k, _ in STAGES], [p0, p1, p2, p3, p4, p5, p6]):
            stage(key, fn)
        st["state"], st["finished"] = "done", _now()
    except Exception as e:
        cur = next((x for x in st["stages"] if x["state"] == "running"), None)
        if cur:
            cur["state"] = "failed"
        st["state"], st["finished"], st["error"] = "failed", _now(), f"{type(e).__name__}: {e}"
        log(traceback.format_exc())
    _write_status(job_dir, st)
    return st


class _NoModel:
    """Placeholder for clips without a candidate window: no model is called at all."""
    name, model_repo, model_revision = "none", None, None

    def generate(self, *a, **k):
        raise RuntimeError("no model is used when there is no candidate window")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    a = ap.parse_args()
    r = run_job(a.job)
    sys.exit(0 if r["state"] == "done" else 1)
