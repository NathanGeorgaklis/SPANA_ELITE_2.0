"""Measurement only (DECISIONS 2026-12-18, `records/target_outline_position_2026-12-18`): pure helpers for
  A. "his SAM 2 outline as the answer": where an outline is by the labelled boxes, and the three checks that need
     neither a detected box nor a label;
  B. "what a perfect position could separate": the reach count.
Nothing in spana/ reads this module. Every number comes from the caller (the record's stated priors).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ON_HIM, ON_ANOTHER, SHARED, NOTHING, NOT_LABELLED, UNCLEAR = (
    "ON_HIM", "ON_ANOTHER_PERSON", "SHARED", "NOTHING", "HE_IS_NOT_LABELLED", "UNCLEAR")
NOT_ON_HIM = (ON_ANOTHER, SHARED, UNCLEAR)     # an accepted outline of one of these classes is a wrong answer
CHECK_SETS = ("a", "b", "c", "ab", "ac", "bc", "abc", "abc_prefix")


def box_shares(mask: np.ndarray, origin: Tuple[int, int], boxes: Dict[str, Sequence[float]]) -> Dict[str, float]:
    """Share of the outline's pixels that lie inside each labelled box (boxes in picture coordinates, the mask in crop
    coordinates with its top-left corner at `origin`). Boxes may overlap, so the shares need not add up to 1."""
    n = int(mask.sum())
    out = {}
    hh, ww = mask.shape
    for q, b in boxes.items():
        x0, y0 = int(round(b[0] - origin[0])), int(round(b[1] - origin[1]))
        x1, y1 = int(round(b[2] - origin[0])), int(round(b[3] - origin[1]))
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(ww, x1), min(hh, y1)
        inside = int(mask[y0:y1, x0:x1].sum()) if (x1 > x0 and y1 > y0) else 0
        out[q] = inside / n if n else 0.0
    return out


def outline_class(mask: Optional[np.ndarray], origin: Tuple[int, int], boxes: Dict[str, Sequence[float]], pid: str,
                  most: float, clear: float, large: float) -> Tuple[str, Optional[str], float, float]:
    """(class, the other person involved or None, his share, the best other share) by the labelled boxes only.
      NOTHING             no outline
      ON_HIM              his share >= most and at least `clear` above every other labelled person's
      ON_ANOTHER_PERSON   another person's share >= most and at least `clear` above his (also when he is not labelled)
      SHARED              his share and another person's are both >= large (and neither rule above holds)
      HE_IS_NOT_LABELLED  he has no label on the frame and the outline is on no labelled person
      UNCLEAR             none of the above (mostly outside every labelled box)"""
    if mask is None or not mask.any():
        return NOTHING, None, 0.0, 0.0
    sh = box_shares(mask, origin, boxes)
    others = {q: v for q, v in sh.items() if q != pid}
    oq = max(sorted(others), key=lambda q: others[q]) if others else None
    ov = others[oq] if oq is not None else 0.0
    if pid not in boxes:
        return (ON_ANOTHER, oq, 0.0, ov) if ov >= most else (NOT_LABELLED, None, 0.0, ov)
    me = sh[pid]
    if me >= most and me - ov >= clear - 1e-12:
        return ON_HIM, None, me, ov
    if ov >= most and ov - me >= clear - 1e-12:
        return ON_ANOTHER, oq, me, ov
    if me >= large and ov >= large:
        return SHARED, oq, me, ov
    return UNCLEAR, oq, me, ov


def mask_iou(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    if a is None or b is None:
        return 0.0
    u = int(np.logical_or(a, b).sum())
    return int(np.logical_and(a, b).sum()) / u if u else 0.0


def rival_share(his: np.ndarray, rivals: Sequence[np.ndarray]) -> float:
    """The largest share of his outline that one rival's outline also covers."""
    n = int(his.sum())
    if not n:
        return 0.0
    return max([int(np.logical_and(his, r).sum()) / n for r in rivals] + [0.0])


def geometry(mask: np.ndarray) -> Optional[Tuple[float, float, float, float]]:
    """(area, centroid x, centroid y, bounding-box height) of an outline, or None when it is empty."""
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return None
    return float(len(ys)), float(xs.mean()), float(ys.mean()), float(ys.max() - ys.min() + 1)


def mask_bbox(mask: np.ndarray, origin: Tuple[int, int]) -> Optional[List[float]]:
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return None
    return [float(xs.min() + origin[0]), float(ys.min() + origin[1]), float(xs.max() + 1 + origin[0]),
            float(ys.max() + 1 + origin[1])]


def steady(prev: Optional[Tuple[float, float, float, float]], cur: Optional[Tuple[float, float, float, float]],
           max_area_ratio: float, max_shift_h: float) -> bool:
    """Check c: between two neighbouring grid frames the outline's area changes by at most max_area_ratio (either
    way) and its centroid moves at most max_shift_h of the earlier outline's height. No earlier outline: not steady."""
    if prev is None or cur is None:
        return False
    ratio = max(prev[0], cur[0]) / max(min(prev[0], cur[0]), 1e-9)
    shift = math.hypot(cur[1] - prev[1], cur[2] - prev[2]) / max(prev[3], 1e-9)
    return ratio <= max_area_ratio + 1e-12 and shift <= max_shift_h + 1e-12


def accepted(rows: Sequence[Dict[str, bool]], check_set: str) -> List[bool]:
    """Per grid frame (rows in time order, each {"a": bool, "b": bool, "c": bool, "exists": bool}): is the outline
    accepted under a check set. "abc_prefix" = all three, and only up to the frame before the first failing one."""
    keys = "abc" if check_set == "abc_prefix" else check_set
    ok = [bool(r["exists"]) and all(r[k] for k in keys) for r in rows]
    if check_set == "abc_prefix":
        for i, v in enumerate(ok):
            if not v:
                ok[i:] = [False] * (len(ok) - i)
                break
    return ok


def carry_point(point: Sequence[float], h: float, affines: Sequence[Optional[Sequence[Sequence[float]]]]
                ) -> Optional[Tuple[float, float, float]]:
    """A picture point and a body height carried through per-frame 2x3 camera transforms; None on a broken link."""
    x, y = float(point[0]), float(point[1])
    for A in affines:
        if A is None:
            return None
        (a, b, tx), (c, d, ty) = A
        x, y = a * x + b * y + tx, c * x + d * y + ty
        h *= math.sqrt(abs(a * d - b * c))
    return x, y, h


def reach_count(pred: Sequence[float], h: float, gap_s: float, people: Dict[str, Sequence[float]], pid: str,
                base_h: float, speed_h_per_s: float, margin_h: float, only: Optional[Sequence[str]] = None) -> dict:
    """Who lies within the distance he could have covered: `pred` = his carried last position, `people` = {person:
    position} on the frame he is back (him included), distances in body heights h. reach = base_h + speed * gap.
    separated = he is within reach AND (nobody else is, OR he is the nearest and the next nearest person in reach is
    at least margin_h further away). `only` restricts the other people counted (e.g. the same side)."""
    reach = base_h + speed_h_per_s * gap_s
    d = {q: math.dist(p, pred) / max(h, 1e-9) for q, p in people.items()
         if q == pid or only is None or q in only}
    me = d.get(pid)
    others = sorted(v for q, v in d.items() if q != pid and v <= reach + 1e-9)
    in_reach = me is not None and me <= reach + 1e-9
    nearest = in_reach and (not others or me < others[0])
    sep = in_reach and (not others or (nearest and others[0] - me >= margin_h - 1e-9))
    # how much position error the separation tolerates: to the reach edge / to the tie with the next person
    slack = None
    if sep:
        all_others = sorted(v for q, v in d.items() if q != pid)
        slack = (all_others[0] - me) / 2.0 if all_others else None
    return {"reach_h": reach, "his_distance_h": me, "in_reach": in_reach, "others_in_reach": len(others),
            "nearest": bool(nearest), "separated": bool(sep), "slack_h": slack}


def upper95(wrong: int, n: int) -> Optional[float]:
    """One-sided 95 % upper bound (Clopper-Pearson) on a rate with `wrong` of `n`."""
    if n <= 0:
        return None
    if wrong >= n:
        return 1.0
    from scipy.stats import beta
    return float(beta.ppf(0.95, wrong + 1, n - wrong))
