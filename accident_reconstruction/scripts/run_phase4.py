"""Phase 4 (VLM reconstruction).

python scripts/run_phase4.py build --all                 # evidence packages + outputs/<clip>/phase4/preview.html
python scripts/run_phase4.py run --all --backend mock    # smoke test without a model (NOT a model result)
python scripts/run_phase4.py bundle                      # outputs/phase4_bundle.zip -> upload to Colab
python scripts/run_phase4.py run --all --backend qwen    # in Colab (GPU), from the bundle
python scripts/run_phase4.py import phase4_results.zip   # bring Colab results back (phase4 outputs only)
python scripts/run_phase4.py revalidate --all            # re-check the saved model answers with the current rules (no GPU)
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from accrecon.config import load_config  # noqa: E402

OUT = ROOT / "outputs"


def clips(a):
    found = sorted(p.name for p in OUT.iterdir() if p.is_dir() and not p.name.startswith("_")
                   and ((p / "collision_analysis.json").exists() or (p / "phase4" / "packages").exists()))
    return [c for c in found if a.all or (a.clip_id and c in a.clip_id)]


def index_page():
    rows = []
    for c in sorted(OUT.iterdir()):
        r = c / "reconstruction.json"
        if not r.exists():
            continue
        rs = json.loads(r.read_text(encoding="utf-8"))
        for rec in rs["reconstructions"]:
            rows.append(f"<tr><td><a href='{c.name}/phase4/preview.html'>{c.name}</a></td><td>{rec['candidate_rank']}</td>"
                        f"<td>{rec['rule_incident_type']}</td><td>{rec['vlm_incident_type']}</td>"
                        f"<td>{'YES' if rec['type_disagreement_flag'] else ''}</td><td>{len(rec['events'])}</td>"
                        f"<td>{len(rec['validation_issues'])}</td><td>{'yes' if rec['requires_manual_review'] else ''}</td>"
                        f"<td>{rec['backend']}</td></tr>")
        if not rs["reconstructions"]:
            rows.append(f"<tr><td>{c.name}</td><td colspan=8>{rs.get('note') or ''}</td></tr>")
    page = ("<!doctype html><meta charset='utf-8'><title>Phase 4 overview</title><style>body{font-family:system-ui;"
            "margin:24px}td,th{border:1px solid #ccc;padding:4px 8px}table{border-collapse:collapse}</style>"
            "<h1>Phase 4: VLM reconstructions</h1><p>backend 'mock' = plumbing test only, not a model result.</p>"
            "<table><tr><th>clip</th><th>rank</th><th>rule type</th><th>VLM type</th><th>disagree</th><th>events</th>"
            "<th>errors</th><th>manual review</th><th>backend</th></tr>" + "".join(rows) + "</table>")
    (OUT / "phase4_index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run", "bundle", "import", "revalidate"])
    ap.add_argument("path", nargs="?")
    ap.add_argument("--clip-id", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--backend", default="mock", choices=["mock", "qwen"])
    ap.add_argument("--mock-mode", default="grounded", choices=["grounded", "malformed_once", "ungrounded"])
    ap.add_argument("--model-path", help="local copy of the model (folder with SOURCE.json: repo + commit)")
    ap.add_argument("--force", action="store_true", help="allow a mock run to overwrite real model results")
    a = ap.parse_args()
    cfg = load_config()

    if a.cmd == "build":
        from accrecon.phase4 import build_phase4
        for c in clips(a):
            dirs = build_phase4(OUT / c, cfg)
            print(f"[{c}] {len(dirs)} package(s) -> {OUT / c / 'phase4' / 'preview.html'}", flush=True)

    elif a.cmd == "run":
        from accrecon.phase4 import run_phase4
        if a.backend == "qwen":
            from accrecon.vlm_backends import QwenBackend
            v = cfg.vlm
            backend = QwenBackend(a.model_path or v["model_repo"], None if a.model_path else v.get("revision"),
                                  v.get("dtype", "float16"),
                                  int(v.get("max_new_tokens", 1536)), bool(v.get("load_in_4bit", False)))
        else:
            from accrecon.vlm_backends import MockBackend
            backend = MockBackend(a.mock_mode)
        for c in clips(a):
            if not list((OUT / c / "phase4" / "packages").glob("rank*/package.json")):
                if (OUT / c / "collision_analysis.json").exists():
                    # no candidate window: record that no model was used (keeps prompt version / backend current)
                    run_phase4(OUT / c, cfg, backend, log=lambda m: print(m, flush=True), force=a.force)
                    print(f"[{c}] no candidate window: no model used", flush=True)
                else:
                    print(f"[{c}] no packages (run 'build' first)", flush=True)
                continue
            run_phase4(OUT / c, cfg, backend, log=lambda m: print(m, flush=True), force=a.force)
        index_page()

    elif a.cmd == "revalidate":
        # apply the CURRENT validators to the answers the model already gave (no GPU, identical answers)
        from accrecon.phase4 import run_phase4
        from accrecon.vlm_backends import MockBackend, ReplayBackend
        for c in clips(a):
            d = OUT / c
            has_t = list((d / "phase4" / "transcripts").glob("rank*.json"))
            pk = list((d / "phase4" / "packages").glob("rank*/package.json"))
            if pk and has_t:
                vp = d / "phase4" / "validation.json"
                old = {c["candidate_rank"]: c.get("seconds") for c in json.loads(vp.read_text(encoding="utf-8"))["candidates"]}
                run_phase4(d, cfg, ReplayBackend(d), log=lambda m: print(m, flush=True), force=True)
                v = json.loads(vp.read_text(encoding="utf-8"))   # keep the GPU run's timings (a replay takes ~0 s)
                for c in v["candidates"]:
                    c["seconds"] = old.get(c["candidate_rank"], c["seconds"])
                vp.write_text(json.dumps(v, indent=1), encoding="utf-8")
            elif not pk:
                run_phase4(d, cfg, MockBackend(), log=lambda m: None, force=True)   # no window: records "no model used"
                print(f"[{c}] no candidate window: no model used")
        index_page()

    elif a.cmd == "bundle":
        # code + config + evidence packages (MASKED frames only) + notebook; no raw video, no tracks
        z = OUT / "phase4_bundle.zip"
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in (ROOT / "src" / "accrecon").glob("*.py"):
                zf.write(f, f"accident_reconstruction/src/accrecon/{f.name}")
            zf.write(ROOT / "configs" / "config.yaml", "accident_reconstruction/configs/config.yaml")
            zf.write(ROOT / "scripts" / "run_phase4.py", "accident_reconstruction/scripts/run_phase4.py")
            nb = ROOT / "notebooks" / "phase4_qwen_colab.ipynb"
            if nb.exists():
                zf.write(nb, "accident_reconstruction/notebooks/phase4_qwen_colab.ipynb")
            n = 0
            for f in OUT.glob("*/phase4/packages/rank*/*"):
                zf.write(f, "accident_reconstruction/" + f.relative_to(ROOT).as_posix())
                n += 1
        print(f"wrote {z} ({z.stat().st_size / 1e6:.1f} MB, {n} package files)")

    elif a.cmd == "import":
        if not a.path:
            sys.exit("usage: run_phase4.py import <results.zip>")
        n = 0
        with zipfile.ZipFile(a.path) as zf:
            for name in zf.namelist():
                rel = name.split("accident_reconstruction/", 1)[-1]
                parts = Path(rel).parts
                ok = ".." not in parts and not name.endswith("/") and parts[:1] == ("outputs",) and (
                    (len(parts) >= 3 and parts[2] in ("reconstruction.json", "phase4"))
                    or rel == "outputs/phase4_run_env.json")
                if not ok:
                    continue
                dest = ROOT / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(zf.read(name))
                n += 1
        index_page()
        print(f"imported {n} files; overview {OUT / 'phase4_index.html'}")
