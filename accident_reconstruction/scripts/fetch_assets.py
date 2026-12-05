"""Fetch (or copy) the model weights and the public demo clip, each verified by SHA-256.

python scripts/fetch_assets.py                     # download what is missing into models.weights_dir / data/raw
python scripts/fetch_assets.py --from DIR [DIR..]  # copy from local folders instead (offline), still hash-checked
python scripts/fetch_assets.py --check             # only report what is present and whether it matches

Nothing is ever used unverified: a file whose hash differs from the pinned one is rejected (and a bad download is
deleted). The CLIP ViT-B/32 text encoder that YOLO-World needs goes to <weights_dir>/weights/clip/ (Phase 3 loads
YOLO-World from inside the weights folder, and Ultralytics looks for CLIP in ./weights/clip).
Licences: see docs/LICENSES.md (Ultralytics and H-Held weights are AGPL-3.0, YuNet is MIT, the LAPD clip is public
domain as stated on Wikimedia Commons).
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from accrecon.config import load_config, weights_path  # noqa: E402

UL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/"
WEIGHTS = {   # file -> (url, sha256)
    "yolo11s.pt": (UL + "yolo11s.pt", "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5"),
    # person detector of the Phase 1 head-from-person masker (was fetched silently by Ultralytics before)
    "yolo11n.pt": (UL + "yolo11n.pt", "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"),
    # larger detectors, for the detection comparison (only needed if detection.model names them)
    "yolo11m.pt": (UL + "yolo11m.pt", "d5ffc1a674953a08e11a8d21e022781b1b23a19b730afc309290bd9fb5305b95"),
    "yolo11l.pt": (UL + "yolo11l.pt", "9ebd0e09d59811db4b1d61e2bc6730649608b1ac47f8dd01e2da6bca7c20023f"),
    "yolo11x.pt": (UL + "yolo11x.pt", "7bc158aa95c0ebfdd87f70f01653c1131b93e92522dbe15c228bcd742e773a24"),
    "yolov8s-worldv2.pt": (UL + "yolov8s-worldv2.pt",
                           "9b2c17ab6124a913e9b3a5c170617920d91b0f01111a8479da69f00e2cf27792"),
    "yolo26m_face_lp.pt": ("https://github.com/H-Held/yolo26-license-plate-face-detection/releases/download/v3.0.0/"
                           "yolo26m_face_lp.pt", "56f5ba2f43a9f86db8907226c5ccccee4182b00d83e38234b9317255eb26a7e2"),
    "face_detection_yunet_2023mar.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
    "weights/clip/ViT-B-32.pt": (      # OpenAI CLIP (MIT); the URL's last folder is the file's SHA-256
        "https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/"
        "ViT-B-32.pt", "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"),
}
# Public-domain demo clip (LAPD release on Wikimedia Commons), stored under the name the manifest uses.
CLIPS = {
    "lapd_NR24259dc.webm": (
        "https://upload.wikimedia.org/wikipedia/commons/6/62/Hit_and_Run_Leaves_One_Severely_Injured_-_NR24259dc.webm",
        "33b8566295dcd7625100b5642e087762fb097ddf3fdf6726670bb8613ff6547d"),
}
ALIASES = {"lapd_NR24259dc.webm": ["Hit_and_Run_Leaves_One_Severely_Injured_-_NR24259dc.webm"]}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def targets(cfg) -> dict[str, tuple[Path, str, str]]:
    t = {n: (weights_path(cfg, n), u, s) for n, (u, s) in WEIGHTS.items()}
    t.update({n: (ROOT / cfg.project.raw_data_dir / n, u, s) for n, (u, s) in CLIPS.items()})
    return t


def find_local(name: str, dirs: list[Path]) -> Path | None:
    for d in dirs:
        for cand in [name] + ALIASES.get(name, []):
            hits = [d / cand] + sorted(d.rglob(cand))
            for h in hits:
                if h.is_file():
                    return h
    return None


def fetch(name: str, dest: Path, url: str, digest: str, sources: list[Path], log=print) -> str:
    if dest.exists() and sha256(dest) == digest:
        return "present"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    if sources:
        src = find_local(name, sources)
        if src is None:
            raise FileNotFoundError(f"{name}: not found in {', '.join(map(str, sources))}")
        shutil.copyfile(src, tmp)
        how = f"copied from {src}"
    else:
        log(f"downloading {name} from {url}")
        req = urllib.request.Request(url, headers={"User-Agent": "accrecon-fetch-assets/1.0"})
        with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        how = "downloaded"
    got = sha256(tmp)
    if got != digest:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"{name}: SHA-256 mismatch ({got[:12]}... != pinned {digest[:12]}...); file rejected")
    tmp.replace(dest)
    return how


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="sources", nargs="*", default=[], help="local folders to copy from (offline)")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--only", nargs="*", help="file names to fetch (default: all)")
    a = ap.parse_args(argv)
    cfg = load_config()
    bad = 0
    for name, (dest, url, digest) in targets(cfg).items():
        if a.only and name not in a.only:
            continue
        if a.check:
            ok = dest.exists() and sha256(dest) == digest
            print(f"{'OK  ' if ok else 'MISS'} {name:36s} {dest}")
            bad += not ok
            continue
        try:
            print(f"OK   {name:36s} {fetch(name, dest, url, digest, [Path(s).expanduser() for s in a.sources])}")
        except Exception as e:                                       # report every asset, then fail
            print(f"FAIL {name:36s} {e}")
            bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
