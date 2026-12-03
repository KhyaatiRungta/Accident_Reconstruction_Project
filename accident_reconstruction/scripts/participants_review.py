"""Write outputs/participants_review.html: one page to approve every clip's participant_ids.yaml.

For each participant: label, ids, confidence, evidence, and a strip of crops (first / middle / last box of
every id) taken from the MASKED video, so the reviewer can see that the ids are one road user.
"""
import base64
import html
import json

import cv2
import numpy as np
import yaml

from accrecon.config import REPO_ROOT, load_config
from accrecon.manifest import load_manifest
from accrecon.tracking import read_tracks

CROP_H = 120


def crops(video, wanted):
    """wanted: list of (frame_id, bbox, caption) -> list of captioned crops, same order."""
    by_frame = {}
    for i, (f, _, _) in enumerate(wanted):
        by_frame.setdefault(f, []).append(i)
    res = [None] * len(wanted)
    cap = cv2.VideoCapture(str(video))
    f, last = 0, max(by_frame) if by_frame else -1
    while f <= last:
        ok, img = cap.read()
        if not ok:
            break
        for i in by_frame.get(f, []):
            x1, y1, x2, y2 = wanted[i][1]
            h, w = img.shape[:2]
            pad = 0.4 * max(x2 - x1, y2 - y1)
            a, b = int(max(0, x1 - pad)), int(max(0, y1 - pad))
            c, d = int(min(w, x2 + pad)), int(min(h, y2 + pad))
            crop = img[b:d, a:c].copy()
            cv2.rectangle(crop, (int(x1 - a), int(y1 - b)), (int(x2 - a), int(y2 - b)), (0, 255, 255), 1)
            crop = cv2.resize(crop, (max(1, int(crop.shape[1] * CROP_H / crop.shape[0])), CROP_H))
            bar = np.zeros((18, crop.shape[1], 3), np.uint8)
            cv2.putText(bar, wanted[i][2], (2, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            res[i] = np.vstack([bar, crop])
        f += 1
    return [r for r in res if r is not None]


def strip_b64(video, records, ids):
    wanted = []
    for tid in ids:
        rs = sorted((r for r in records if r.track_id == tid), key=lambda r: r.frame_id)
        for r in (rs[0], rs[len(rs) // 2], rs[-1]) if rs else ():
            wanted.append((r.frame_id, r.bbox_xyxy, f"{tid} f{r.frame_id}"))
    tiles = crops(video, wanted)
    if not tiles:
        return ""
    sep = np.full((CROP_H + 18, 4, 3), 255, np.uint8)
    img = np.hstack([x for t in tiles for x in (t, sep)])
    return base64.b64encode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]).decode()


if __name__ == "__main__":
    cfg = load_config()
    out = REPO_ROOT / cfg.project.output_dir
    parts = []
    for row in load_manifest(REPO_ROOT / cfg.project.manifest_path):
        d = out / row.clip_id
        pid_path = d / "participant_ids.yaml"
        if not pid_path.exists():
            continue
        pid = yaml.safe_load(pid_path.read_text(encoding="utf-8"))
        cont = json.loads((d / "phase2" / "chain_continuity.json").read_text(encoding="utf-8"))
        records = read_tracks(d / "tracks.json")
        parts.append(f"<h2>{html.escape(row.clip_id)} <small>({row.incident_type.value}; status: "
                     f"<b>{pid['status']}</b>)</small></h2><p class=k>{html.escape(row.known_label)}</p>")
        if not pid.get("participants"):
            parts.append("<p><i>no participants drafted</i></p>")
        for p, c in zip(pid.get("participants", []), cont):
            b64 = strip_b64(d / "anonymized_video.mp4", records, p["ids"])
            parts.append(f"<div class=p><b>{html.escape(p.get('label', ''))}</b>: {' &rarr; '.join(p['ids'])} "
                         f"<span class=c>confidence {p.get('confidence', '-')}</span> "
                         f"<span class=c>coverage {c.get('coverage')}</span><br>"
                         f"<small>{html.escape(p.get('evidence', ''))}</small><br>"
                         + (f"<img src='data:image/jpeg;base64,{b64}'>" if b64 else "") + "</div>")
        for r in pid.get("rejected", []):
            parts.append(f"<p class=r>rejected: {html.escape(str(r['chain']))}: {html.escape(r['why'])}</p>")
    page = f"""<!doctype html><meta charset="utf-8"><title>Participant IDs review</title>
<style>body{{font-family:system-ui,sans-serif;margin:24px;max-width:1500px}}.p{{border:1px solid #ccc;padding:8px;margin:8px 0}}
.c{{background:#eef;padding:1px 6px;margin-left:6px;border-radius:4px}}.r{{color:#a33;font-size:90%}}.k{{color:#666}}
img{{max-width:100%;margin-top:6px}}</style>
<h1>Participant IDs: drafts for approval</h1>
<p>Each block is believed to be ONE road user. Crops (first / middle / last box of every id) come from the masked video.
To approve: set <code>status: confirmed</code> in that clip's participant_ids.yaml (or request changes).</p>
{''.join(parts)}"""
    (out / "participants_review.html").write_text(page, encoding="utf-8")
    print("wrote", out / "participants_review.html")
