"""Data manifest: one row per clip (ID, source, licence, properties, incident_type, label)."""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

from .schemas import IncidentType, ManifestRow
from .video_io import probe_video

FIELDS = list(ManifestRow.model_fields.keys())


def load_manifest(path: str | Path) -> list[ManifestRow]:
    path = Path(path)
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        rows = []
        for r in csv.DictReader(f):
            clean = {k: (v if v != "" else None) for k, v in r.items()}
            clean["licence_verified"] = str(clean.get("licence_verified") or "").lower() == "true"
            if clean.get("split") is None:
                clean["split"] = "unassigned"
            rows.append(ManifestRow.model_validate(clean))
    return rows


def save_manifest(rows: list[ManifestRow], path: str | Path) -> None:
    ids = [r.clip_id for r in rows]
    dupes = [i for i, c in Counter(ids).items() if c > 1]
    if dupes:
        raise ValueError(f"duplicate clip_ids in manifest: {dupes}")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            d = r.model_dump(mode="json")
            w.writerow({k: ("" if d[k] is None else d[k]) for k in FIELDS})


def add_clip(rows: list[ManifestRow], video_path: str | Path, clip_id: str, source: str,
             licence: str, incident_type: IncidentType | str, **extra) -> ManifestRow:
    """Probe the video and append/replace a manifest row."""
    props = probe_video(video_path)
    row = ManifestRow(
        clip_id=clip_id, source=source, licence=licence, filename=Path(video_path).name,
        duration_seconds=props.duration_seconds, width=props.width, height=props.height,
        fps=round(props.fps, 3), incident_type=IncidentType(incident_type), **extra,
    )
    rows[:] = [r for r in rows if r.clip_id != clip_id] + [row]
    return row


def count_by_incident_type(rows: list[ManifestRow]) -> dict[str, int]:
    c = Counter(r.incident_type.value for r in rows)
    return {t.value: c.get(t.value, 0) for t in IncidentType}
