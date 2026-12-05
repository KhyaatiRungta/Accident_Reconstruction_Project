"""Phase 7 evaluation helpers: detection and multi-object-tracking scores against box ground truth.

Used with the UA-DETRAC annotations (vehicle boxes with identities plus 'ignored' regions per frame). Protocol, as in
UA-DETRAC: a prediction whose box lies mostly (>= 50 % of its area) inside an ignored region is dropped before
matching; ground-truth boxes are never inside ignored regions. Boxes match at IoU >= 0.5 with an optimal one-to-one
assignment per frame.

* Detection: precision, recall, F1 (and recall by box height).
* Tracking (CLEAR-MOT and identity metrics): MOTA = 1 - (FN + FP + IDSW) / GT; IDF1 = 2 IDTP / (2 IDTP + IDFP + IDFN)
  with one global identity assignment between ground-truth and predicted tracks (Ristani et al. 2016); mostly
  tracked (>= 80 % of a ground-truth track covered) and mostly lost (< 20 %).
These are SOFTWARE-INDEPENDENT reference scores: the ground truth comes from the dataset, not from this project.
"""
from __future__ import annotations

import re
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

Box = tuple[float, float, float, float]


def iou_matrix(a: list[Box], b: list[Box]) -> np.ndarray:
    if not a or not b:
        return np.zeros((len(a), len(b)))
    A, B = np.asarray(a, float)[:, None, :], np.asarray(b, float)[None, :, :]
    iw = np.clip(np.minimum(A[..., 2], B[..., 2]) - np.maximum(A[..., 0], B[..., 0]), 0, None)
    ih = np.clip(np.minimum(A[..., 3], B[..., 3]) - np.maximum(A[..., 1], B[..., 1]), 0, None)
    inter = iw * ih
    area = lambda X: (X[..., 2] - X[..., 0]) * (X[..., 3] - X[..., 1])  # noqa: E731
    return inter / np.maximum(area(A) + area(B) - inter, 1e-9)


def assign(score: np.ndarray, minimum: float) -> list[tuple[int, int]]:
    """Optimal one-to-one assignment maximising `score`; pairs below `minimum` are not matched."""
    if score.size == 0:
        return []
    import lap
    cost = np.where(score >= minimum, -score, 1.0)          # unmatched pairs cost more than any match
    _, x, _ = lap.lapjv(cost, extend_cost=True, cost_limit=0.0)
    return [(i, int(j)) for i, j in enumerate(x) if j >= 0 and score[i, j] >= minimum]


def inside_fraction(box: Box, regions: list[Box]) -> float:
    """Largest fraction of `box`'s area covered by any single region."""
    if not regions:
        return 0.0
    area = max((box[2] - box[0]) * (box[3] - box[1]), 1e-9)
    best = 0.0
    for r in regions:
        w = max(0.0, min(box[2], r[2]) - max(box[0], r[0]))
        h = max(0.0, min(box[3], r[3]) - max(box[1], r[1]))
        best = max(best, w * h / area)
    return best


def load_detrac_gt(zip_path: Path) -> dict[int, dict]:
    """UA-DETRAC per-frame VOC XML (img00001.xml = frame 0) -> {frame: {"boxes": [(id, box)], "ignored": [box]}}."""
    out: dict[int, dict] = {}
    obj = re.compile(r"<object>.*?<name>(.*?)</name>.*?<xmin>(.*?)</xmin>\s*<ymin>(.*?)</ymin>\s*<xmax>(.*?)</xmax>"
                     r"\s*<ymax>(.*?)</ymax>.*?<id_number>(.*?)</id_number>.*?</object>", re.S)
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            m = re.search(r"img(\d+)\.xml$", name)
            if not m:
                continue
            f = int(m.group(1)) - 1
            fr = out.setdefault(f, {"boxes": [], "ignored": []})
            for cls, x0, y0, x1, y1, tid in obj.findall(z.read(name).decode("utf-8")):
                b = (float(x0), float(y0), float(x1), float(y1))
                if cls == "ignored":
                    fr["ignored"].append(b)
                else:
                    fr["boxes"].append((tid, b))
    return out


def detection_scores(gt: dict[int, dict], pred: dict[int, list[Box]], iou: float = 0.5,
                     ignore_frac: float = 0.5) -> dict:
    tp = fp = fn = 0
    by_h: dict[str, list[int]] = defaultdict(lambda: [0, 0])          # height bin -> [found, total]
    for f, g in gt.items():
        gb = [b for _, b in g["boxes"]]
        pb = [b for b in pred.get(f, []) if inside_fraction(b, g["ignored"]) < ignore_frac]
        pairs = assign(iou_matrix(gb, pb), iou)
        found = {i for i, _ in pairs}
        tp += len(pairs); fp += len(pb) - len(pairs); fn += len(gb) - len(pairs)
        for i, b in enumerate(gb):
            h = b[3] - b[1]
            k = "small (<40 px)" if h < 40 else "medium (40-100 px)" if h < 100 else "large (>=100 px)"
            by_h[k][1] += 1
            by_h[k][0] += i in found
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(p, 3), "recall": round(r, 3),
            "f1": round(2 * p * r / max(p + r, 1e-9), 3),
            "recall_by_height": {k: f"{v[0]}/{v[1]} = {v[0] / max(v[1], 1):.2f}" for k, v in sorted(by_h.items())}}


def tracking_scores(gt: dict[int, dict], pred: dict[int, list[tuple[str, Box]]], iou: float = 0.5,
                    ignore_frac: float = 0.5) -> dict:
    """CLEAR-MOT (MOTA, ID switches) and identity (IDF1) scores. `pred`: {frame: [(track_id, box)]}."""
    fn = fp = idsw = gt_total = pred_total = 0
    last: dict[str, str] = {}                                         # gt id -> last matched pred id
    overlap: dict[tuple[str, str], int] = defaultdict(int)             # (gt id, pred id) -> frames with IoU >= thr
    gt_len: dict[str, int] = defaultdict(int); gt_hit: dict[str, int] = defaultdict(int)
    pred_len: dict[str, int] = defaultdict(int)
    for f in sorted(gt):
        g = gt[f]
        gi, gb = [t for t, _ in g["boxes"]], [b for _, b in g["boxes"]]
        p = [(t, b) for t, b in pred.get(f, []) if inside_fraction(b, g["ignored"]) < ignore_frac]
        pi, pb = [t for t, _ in p], [b for _, b in p]
        gt_total += len(gi); pred_total += len(pi)
        for t in gi:
            gt_len[t] += 1
        for t in pi:
            pred_len[t] += 1
        m = iou_matrix(gb, pb)
        for a, b in zip(*np.nonzero(m >= iou)):
            overlap[(gi[a], pi[b])] += 1
        # CLEAR-MOT: keep last frame's correspondences when still valid, then assign the rest optimally
        score = m.copy()
        for a, t in enumerate(gi):
            if t in last and last[t] in pi:
                b = pi.index(last[t])
                if m[a, b] >= iou:
                    score[a, b] += 10.0                                # prefer continuing the same identity
        pairs = assign(score, iou)
        for a, b in pairs:
            gt_hit[gi[a]] += 1
            if gi[a] in last and last[gi[a]] != pi[b]:
                idsw += 1
            last[gi[a]] = pi[b]
        fn += len(gi) - len(pairs); fp += len(pi) - len(pairs)
    # IDF1: one global assignment between gt and predicted identities, maximising frames in common
    G, P = sorted(gt_len), sorted(pred_len)
    W = np.zeros((len(G), len(P)))
    gix, pix = {t: i for i, t in enumerate(G)}, {t: i for i, t in enumerate(P)}
    for (g, p), n in overlap.items():
        W[gix[g], pix[p]] = n
    idtp = float(sum(W[i, j] for i, j in assign(W, 1.0))) if W.size else 0.0
    idf1 = 2 * idtp / max(gt_total + pred_total, 1)
    cov = [gt_hit[t] / gt_len[t] for t in G]
    return {"gt_boxes": gt_total, "pred_boxes": pred_total, "gt_tracks": len(G), "pred_tracks": len(P),
            "fn": fn, "fp": fp, "id_switches": idsw,
            "mota": round(1 - (fn + fp + idsw) / max(gt_total, 1), 3), "idf1": round(idf1, 3),
            "idp": round(idtp / max(pred_total, 1), 3), "idr": round(idtp / max(gt_total, 1), 3),
            "mostly_tracked": sum(c >= 0.8 for c in cov), "mostly_lost": sum(c < 0.2 for c in cov)}
