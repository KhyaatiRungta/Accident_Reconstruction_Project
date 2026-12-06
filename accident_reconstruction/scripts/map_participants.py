"""Fill a held-out label's `participants` from its frozen `participant_boxes` (Phase 7).

Held-out labels are written before any pipeline stage runs, so they cannot name Phase 2 track IDs. Each road user is
instead fixed by a box in one frame. This script is the mechanical lookup that follows Phase 2: for each box it takes
the track (tracks.json of the clip) with the highest IoU in that frame, and writes one group per road user:

    participants: [[V3], [V7]]

No judgement is involved: the box, the frame and the rule were frozen with the label. A box with no track at IoU >= 0.3
gets an empty group (that road user was not tracked there), and the run reports it. The script also records what it did
(`participants_mapped`: track, IoU) so the lookup can be audited. Only one ID is taken per road user: track fragments
after an impact are NOT added, which can only lower the held-out participant scores (conservative).

usage: python scripts/map_participants.py CLIP_ID [CLIP_ID ...] [--dry-run]
"""
import argparse
import json
from pathlib import Path

import yaml

from accrecon.config import REPO_ROOT

MIN_IOU = 0.3


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def boxes_at(records: list[dict], frame: int) -> dict[str, list[float]]:
    """tracks.json is a flat list of per-frame records (track_id, frame_id, bbox_xyxy, ...)."""
    return {r["track_id"]: r["bbox_xyxy"] for r in records if r["frame_id"] == frame}


def map_clip(clip: str, dry: bool = False) -> list[dict]:
    lp = REPO_ROOT / "data" / "labels" / f"{clip}.yaml"
    text = lp.read_bytes().decode("utf-8")      # bytes, not text mode: Windows would rewrite the line endings
    assert "\r\n" not in text, f"{clip}: label has CRLF line endings; the frozen file is LF"
    lab = yaml.safe_load(text)
    tracks = json.loads((REPO_ROOT / "outputs" / clip / "tracks.json").read_text(encoding="utf-8"))
    groups, log = [], []
    for pb in lab["participant_boxes"]:
        cand = boxes_at(tracks, pb["frame"])
        best = max(((iou(pb["box"], b), tid) for tid, b in cand.items()), default=(0.0, None))
        ok = best[1] is not None and best[0] >= MIN_IOU
        groups.append([best[1]] if ok else [])
        log.append({"role": pb["role"], "frame": pb["frame"], "track": best[1] if ok else None, "iou": round(best[0], 3)})
    if not dry:
        # rewrite only the two generated keys, keeping the frozen text above them byte-identical
        assert "participants_mapped" not in lab, f"{clip}: already mapped"
        mapped = yaml.safe_dump({"participants": groups, "participants_mapped": log}, sort_keys=False, width=120)
        head = text.split("\nparticipants: []\n")
        if len(head) == 2:      # a placeholder line: replaced in place
            lp.write_bytes((head[0] + "\n" + mapped + head[1]).encode("utf-8"))
        else:                   # no placeholder (held-out set 3): appended, so the frozen text stays a byte-identical prefix
            assert "\nparticipants:" not in text, f"{clip}: unexpected 'participants' key"
            lp.write_bytes((text if text.endswith("\n") else text + "\n").encode("utf-8") + mapped.encode("utf-8"))
    return log


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    for c in a.clips:
        for row in map_clip(c, a.dry_run):
            print(c, row)
