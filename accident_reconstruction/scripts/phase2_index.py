"""Write outputs/phase2_index.html: every clip's Phase 2 numbers, linking to its phase2/report.html."""
import html
import json

from accrecon.config import REPO_ROOT, load_config
from accrecon.manifest import load_manifest

if __name__ == "__main__":
    cfg = load_config()
    out = REPO_ROOT / cfg.project.output_dir
    rows = []
    for r in load_manifest(REPO_ROOT / cfg.project.manifest_path):
        p = out / r.clip_id / "phase2" / "summary.json"
        if not p.exists():
            continue
        s = json.loads(p.read_text(encoding="utf-8"))
        q = s["quality"]
        rows.append(f"<tr><td><a href='{r.clip_id}/phase2/report.html'>{html.escape(r.clip_id)}</a></td>"
                    f"<td>{r.incident_type.value}</td><td>{s['frames']}</td><td>{s['imgsz']}</td>"
                    f"<td>{s['primary_tracker'].removesuffix('.yaml')}</td>"
                    f"<td>{q['tracks']} {q['tracks_by_prefix']}</td><td>{q['short_tracks']}</td>"
                    f"<td>{q['tracklet_merges']}</td><td>{q['lost_mid_scene']}</td><td>{q['mean_coverage']}</td>"
                    f"<td>{s.get('chains', '-')} ({s.get('participant_ids_status', '-')})</td>"
                    f"<td>{s['plate_regions_propagated']}</td><td>{s['total_seconds']}</td></tr>")
    page = f"""<!doctype html><meta charset="utf-8"><title>Phase 2 overview</title>
<style>body{{font-family:system-ui,sans-serif;margin:24px}}table{{border-collapse:collapse}}th,td{{border:1px solid #ccc;padding:4px 8px}}th{{background:#f3f3f3}}</style>
<h1>Phase 2: detection and tracking, all clips</h1><p>Detector {html.escape(cfg.detection.model)}; ByteTrack for fixed
cameras, BoT-SORT for moving cameras. Track IDs are clip-local labels, not identities. Suggested ID chains are in each
clip's participant_ids.yaml (confirm them there). Report: docs/PHASE_2_REPORT.md</p>
<table><tr><th>clip</th><th>type</th><th>frames</th><th>imgsz</th><th>tracker</th><th>tracks</th><th>short</th><th>merges</th>
<th>lost mid-scene</th><th>coverage</th><th>suggested chains</th><th>plates propagated</th><th>seconds</th></tr>{''.join(rows)}</table>"""
    (out / "phase2_index.html").write_text(page, encoding="utf-8")
    print("wrote", out / "phase2_index.html")
