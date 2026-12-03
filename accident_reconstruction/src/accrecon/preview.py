"""Phase 0 clip preview: properties + timestamped frame strip + small HTML page."""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path

import cv2
import numpy as np

from .schemas import InputMetadata
from .video_io import probe_video, read_frames_at


def frame_strip(video: str | Path, n: int = 8, tile_width: int = 320) -> tuple[np.ndarray, list[dict]]:
    props = probe_video(video)
    ids = sorted(set(np.linspace(0, max(props.frame_count - 1, 0), n).round().astype(int).tolist()))
    frames = read_frames_at(video, ids)
    tiles, info = [], []
    for fid in ids:
        ts, img = frames[fid]
        scale = tile_width / img.shape[1]
        tile = cv2.resize(img, (tile_width, int(img.shape[0] * scale)))
        label = f"frame {fid}  t={ts:.3f}s"
        cv2.rectangle(tile, (0, 0), (tile_width, 22), (0, 0, 0), -1)
        cv2.putText(tile, label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
        info.append({"frame_id": fid, "timestamp_seconds": round(ts, 4)})
    cols = 4
    rows = [tiles[i:i + cols] for i in range(0, len(tiles), cols)]
    blank = np.zeros_like(tiles[0])
    grid = np.vstack([np.hstack(r + [blank] * (cols - len(r))) for r in rows])
    return grid, info


def preview_clip(video: str | Path, metadata: InputMetadata, out_root: str | Path,
                 display_raw: bool = False) -> Path:
    """Write input_metadata.json, phase0/video_properties.json, frame_strip.png, preview.html.

    display_raw=False: the strip is down-scaled and marked 'RAW – not privacy masked'.
    Privacy masking arrives in Phase 1; until then previews stay local and are never shared.
    """
    out = Path(out_root) / metadata.clip_id
    p0 = out / "phase0"
    p0.mkdir(parents=True, exist_ok=True)
    (out / "input_metadata.json").write_text(metadata.model_dump_json(indent=2), encoding="utf-8")
    props = probe_video(video)
    (p0 / "video_properties.json").write_text(props.model_dump_json(indent=2), encoding="utf-8")
    grid, info = frame_strip(video, tile_width=320 if display_raw else 240)
    cv2.imwrite(str(p0 / "frame_strip.png"), grid)
    (p0 / "frame_strip_index.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    b64 = base64.b64encode(cv2.imencode(".png", grid)[1].tobytes()).decode()
    rows = "".join(f"<tr><th>{html.escape(k)}</th><td>{html.escape(str(v))}</td></tr>"
                   for k, v in props.model_dump().items())
    meta = "".join(f"<tr><th>{html.escape(k)}</th><td>{html.escape(str(v))}</td></tr>"
                   for k, v in metadata.model_dump().items())
    page = f"""<!doctype html><meta charset="utf-8"><title>Clip preview {html.escape(metadata.clip_id)}</title>
<style>body{{font-family:system-ui,sans-serif;margin:24px;max-width:1300px}}table{{border-collapse:collapse;margin-bottom:16px}}
th,td{{border:1px solid #ccc;padding:4px 10px;text-align:left}}th{{background:#f3f3f3}}img{{max-width:100%}}
.warn{{background:#fff3cd;padding:8px;border:1px solid #e0c36a}}</style>
<h1>Phase 0 — clip preview: {html.escape(metadata.clip_id)}</h1>
<p class="warn">Local review only. Frames are NOT privacy-masked yet (masking is Phase 1). Do not share.</p>
<h2>Video properties</h2><table>{rows}</table>
<h2>Input metadata (context only — never visual proof)</h2><table>{meta}</table>
<h2>Frame strip (original frame ids / container timestamps)</h2><img src="data:image/png;base64,{b64}">
"""
    (p0 / "preview.html").write_text(page, encoding="utf-8")
    return p0
