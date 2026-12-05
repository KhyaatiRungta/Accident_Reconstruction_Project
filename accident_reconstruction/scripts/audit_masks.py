"""Residual audit of privacy masking (Phase 1 gate support).

Runs the face/plate detector at a HIGHER resolution than the masking pass on the MASKED
VLM keyframes. Any face/plate still found there is a candidate miss: it is cropped (from the
masked keyframe) into outputs/<clip>/phase1/audit/ for manual inspection, and counted.

python scripts/audit_masks.py [--clip-id ...] [--imgsz 1920] [--conf 0.25] [--no-tta]
Writes outputs/phase1_audit.json and outputs/phase1_index.html (all clips). With --clip-id only those clips are
re-audited and merged into the existing file (before 2026-12-05 it overwrote the file with only those clips).

Each hit is classified against the logged masks for that frame (held +/- N, expanded):
  covered   >= 50% of the hit box lies inside a masked region -> the detector is re-finding an
            already-blurred plate/face shape (not a leak)
  uncovered otherwise -> candidate MISS; cropped to phase1/audit/ for inspection
Uncovered hits are split by size: "legible-size" = plate >= 20 px wide or face >= 8 px wide in the
original frame; smaller hits are below any practical identification size.
The audit uses the same detector family as the masker (a limitation): it is made stricter by a
larger input size (1920 > masking 1600) and test-time augmentation.
"""
import argparse
import html
import json

import cv2
from ultralytics import YOLO

from accrecon.config import REPO_ROOT, load_config, weights_path
from accrecon.manifest import load_manifest
from accrecon.privacy import expand_box, held_boxes, read_mask_log
import numpy as np

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip-id", nargs="*")
    ap.add_argument("--imgsz", type=int, default=1920)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--no-tta", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    out_root = REPO_ROOT / cfg.project.output_dir
    model = YOLO(str(weights_path(cfg, cfg.privacy["primary"]["weights"])))
    every = load_manifest(REPO_ROOT / cfg.project.manifest_path)
    clips = [r for r in every if not a.clip_id or r.clip_id in a.clip_id]
    # --clip-id UPDATES the existing audit file (other clips keep their results); without it, all clips are redone
    ap_ = out_root / "phase1_audit.json"
    audit = json.loads(ap_.read_text(encoding="utf-8")) if a.clip_id and ap_.exists() else {}
    for r in clips:
        kdir = out_root / r.clip_id / "privacy_masked" / "keyframes"
        files = sorted(kdir.glob("frame_*.jpg"))
        if not files:
            continue
        adir = out_root / r.clip_id / "phase1" / "audit"
        adir.mkdir(parents=True, exist_ok=True)
        for old in adir.glob("*.jpg"):
            old.unlink()
        held = held_boxes(read_mask_log(out_root / r.clip_id / "mask_log.csv"), int(cfg.privacy.get("temporal_hold_frames", 0)))
        hits = []
        for f in files:
            img = cv2.imread(str(f))
            H, W = img.shape[:2]
            cover = np.zeros((H, W), bool)
            for b in held.get(int(f.stem.split("_")[1]), []):
                x1, y1, x2, y2 = expand_box(b, cfg.privacy.get("box_expand_ratio", 0.2), W, H)
                cover[y1:y2, x1:x2] = True
            res = model.predict(img, imgsz=a.imgsz, conf=a.conf, augment=not a.no_tta, device="cpu", verbose=False)[0]
            for c, p, b in zip(res.boxes.cls.tolist(), res.boxes.conf.tolist(), res.boxes.xyxy.tolist()):
                x1, y1, x2, y2 = map(int, b)
                frac = float(cover[y1:y2, x1:x2].mean()) if x2 > x1 and y2 > y1 else 0.0
                status = "covered" if frac >= 0.5 else "uncovered"
                if status == "covered":
                    hits.append({"keyframe": f.name, "class": model.names[int(c)], "conf": round(p, 3),
                                 "bbox": [x1, y1, x2, y2], "covered_frac": round(frac, 2), "status": status})
                    continue
                pad = max(x2 - x1, y2 - y1)
                crop = img[max(y1 - pad, 0):y2 + pad, max(x1 - pad, 0):x2 + pad]
                name = f"{f.stem}_{model.names[int(c)]}_{p:.2f}.jpg"
                if crop.size:
                    cv2.imwrite(str(adir / name), cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST))
                hits.append({"keyframe": f.name, "class": model.names[int(c)], "conf": round(p, 3),
                             "bbox": [x1, y1, x2, y2], "covered_frac": round(frac, 2), "status": status})
        for h in hits:
            bw = h["bbox"][2] - h["bbox"][0]
            h["legible_size"] = bw >= (20 if h["class"] == "license-plate" else 8)
        unc = [h for h in hits if h["status"] == "uncovered"]
        leg = [h for h in unc if h["legible_size"]]
        audit[r.clip_id] = {"keyframes": len(files), "residual_hits": len(hits), "covered_hits": len(hits) - len(unc),
                            "uncovered_hits": len(unc), "uncovered_legible_size": len(leg), "keyframes_with_uncovered": len({h["keyframe"] for h in unc}),
                            "settings": {"imgsz": a.imgsz, "conf": a.conf, "tta": not a.no_tta}, "hits": hits}
        print(r.clip_id, len(files), "keyframes,", len(hits), "hits,", len(unc), "uncovered,", len(leg), "legible-size", flush=True)
    (out_root / "phase1_audit.json").write_text(json.dumps(audit, indent=1), encoding="utf-8")

    # index page across clips
    rows = []
    for r in every:
        sp = out_root / r.clip_id / "phase1" / "summary.json"
        if not sp.exists():
            continue
        s = json.loads(sp.read_text(encoding="utf-8"))
        au = audit.get(r.clip_id, {})
        rows.append(f"<tr><td><a href='{r.clip_id}/phase1/report.html'>{html.escape(r.clip_id)}</a></td>"
                    f"<td>{r.incident_type.value}</td><td>{s['frames']}</td><td>{s['fps']}</td>"
                    f"<td>{'OK' if s['frame_index_check']['ok'] else 'FAIL'}</td><td>{s['vlm_keyframes']}</td>"
                    f"<td>{s['regions_by_type'].get('face', 0)}</td><td>{s['regions_by_type'].get('plate', 0)}</td>"
                    f"<td>{s['frames_masked_incl_hold']}/{s['frames']}</td>"
                    f"<td><b>{au.get('uncovered_legible_size', '-')}</b> legible-size / {au.get('uncovered_hits', '-')} uncovered in {au.get('keyframes_with_uncovered', '-')} kf "
                    f"({au.get('covered_hits', '-')} re-found inside masks)</td>"
                    f"<td>{s['total_seconds']}</td></tr>")
    page = f"""<!doctype html><meta charset="utf-8"><title>Phase 1 overview</title>
<style>body{{font-family:system-ui,sans-serif;margin:24px}}table{{border-collapse:collapse}}th,td{{border:1px solid #ccc;padding:4px 8px}}
th{{background:#f3f3f3}}</style><h1>Phase 1: frames and privacy masking, all clips</h1>
<p>Residual audit: detector re-run at imgsz {a.imgsz}, conf {a.conf} on MASKED keyframes. Hits inside an existing mask are
re-detections of the blurred shape; UNCOVERED hits are candidate misses, cropped in each clip's phase1/audit/ folder.</p>
<table><tr><th>clip</th><th>type</th><th>frames</th><th>fps</th><th>timestamps</th><th>keyframes</th><th>face/head regions</th>
<th>plate regions</th><th>frames masked</th><th>residual audit</th><th>seconds</th></tr>{''.join(rows)}</table>"""
    (out_root / "phase1_index.html").write_text(page, encoding="utf-8")
    print("wrote", out_root / "phase1_index.html")
