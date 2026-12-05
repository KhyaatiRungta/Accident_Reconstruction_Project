"""Phase 6 (final report). CPU only; needs Phase 5 outputs.

python scripts/run_phase6.py --all           # final_report.json + final_report.pdf per clip, outputs/phase6_index.html
python scripts/run_phase6.py --clip-id X
streamlit run app/streamlit_app.py            # the UI (upload -> background job; review)
"""
import argparse
import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from accrecon.config import load_config  # noqa: E402
from accrecon.report_generation import run_phase6  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip-id", nargs="*")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    out_root = ROOT / load_config().project.output_dir
    done = []
    for d in sorted(p for p in out_root.iterdir() if p.is_dir() and not p.name.startswith("_")
                    and (p / "verification.json").exists()):
        if a.all or (a.clip_id and d.name in a.clip_id):
            run_phase6(d, log=lambda m: print(m, flush=True))
            done.append(d)
    rows = []
    for d in sorted(p for p in out_root.iterdir() if (p / "final_report.json").exists()):
        r = json.loads((d / "final_report.json").read_text(encoding="utf-8"))
        rows.append(f"<tr><td>{html.escape(d.name)}</td><td><a href='{d.name}/final_report.pdf'>PDF</a></td>"
                    f"<td><a href='{d.name}/final_report.json'>JSON</a></td><td>{len(r['windows'])}</td>"
                    f"<td>{sum(len(w['timeline']) for w in r['windows'])}</td>"
                    f"<td>{sum(len(w['factors']) for w in r['windows'])}</td><td>{len(r['review_flags'])}</td>"
                    f"<td>{html.escape(r['executive_summary'][0]['text'] if r['executive_summary'] else '')}</td></tr>")
    (out_root / "phase6_index.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>Phase 6 reports</title><style>body{font-family:system-ui;"
        "margin:24px}td,th{border:1px solid #ccc;padding:4px 8px;font-size:13px}table{border-collapse:collapse}</style>"
        "<h1>Phase 6: final reports</h1><table><tr><th>clip</th><th>PDF</th><th>JSON</th><th>windows</th>"
        "<th>timeline</th><th>factors</th><th>review flags</th><th>first summary line</th></tr>" + "".join(rows)
        + "</table>", encoding="utf-8")
    print(f"{len(done)} report(s); overview {out_root / 'phase6_index.html'}")
