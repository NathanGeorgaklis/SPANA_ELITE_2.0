"""Pure rules of the review page and of the score (tests/test_broadcast_look.py). No pictures, no files.

A piece's target rows are the frames of its spana.target document: {frame, t, state, reason, track_id, box}, from the
selection frame to the end of the piece. Every number comes from look.yaml `review`.
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Sequence, Tuple


def runs(flags: Sequence[bool]) -> List[Tuple[int, int]]:
    out, start = [], None
    for i, f in enumerate(flags):
        if f and start is None:
            start = i
        elif not f and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(flags) - 1))
    return out


def target_stretches(rows: Sequence[dict]) -> List[Tuple[int, int]]:
    """Index runs answered TARGET."""
    return runs([r["state"] == "TARGET" for r in rows])


def gaps_of(rows: Sequence[dict], fps: float) -> List[dict]:
    """Every run of frames not answered TARGET after the first TARGET frame."""
    st = target_stretches(rows)
    if not st:
        return []
    out = []
    for i0, i1 in runs([r["state"] != "TARGET" for r in rows]):
        if i0 < st[0][0]:
            continue
        seg = rows[i0:i1 + 1]
        out.append({"i0": i0, "i1": i1, "first": rows[i0]["frame"], "last": rows[i1]["frame"],
                    "seconds": round((i1 - i0 + 1) / fps, 3), "state": rows[i0]["state"], "reason": rows[i0]["reason"],
                    "states": sorted({r["state"] for r in seg}), "reasons": sorted({r["reason"] for r in seg}),
                    "candidate_frames": sum(r["state"] == "CANDIDATE" for r in seg), "returned": i1 < len(rows) - 1,
                    "before": rows[i0 - 1]["frame"], "after": rows[i1 + 1]["frame"] if i1 < len(rows) - 1 else None})
    return out


def candidate_runs(rows: Sequence[dict]) -> List[Tuple[int, int]]:
    """Index runs answered CANDIDATE on one track (a re-ID offer left as a CANDIDATE)."""
    out = []
    for i0, i1 in runs([r["state"] == "CANDIDATE" for r in rows]):
        a = i0
        for i in range(i0 + 1, i1 + 2):
            if i > i1 or rows[i]["track_id"] != rows[a]["track_id"]:
                out.append((a, i - 1))
                a = i
    return out


def spread(first: int, last: int, n: int) -> List[int]:
    """n positions spread evenly over first..last, ends included, no repeats."""
    if last <= first or n <= 1:
        return [first]
    return sorted({int(round(first + k * (last - first) / (n - 1))) for k in range(n)})


def n_pictures(seconds: float, rv: dict) -> int:
    return int(min(rv["a_pictures_max"], max(rv["a_pictures_min"], math.ceil(seconds / rv["a_seconds_per_picture"]))))


def crowd_others(box: Sequence[float], others: Sequence[Sequence[float]], radius_h: float) -> int:
    """Other boxes whose centre lies within radius_h of his box heights from his centre."""
    cx, cy, h = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, box[3] - box[1]
    return sum(math.hypot((o[0] + o[2]) / 2 - cx, (o[1] + o[3]) / 2 - cy) <= radius_h * h for o in others)


def crowd_bin(n: int, bins: Sequence[int]) -> int:
    return max(k for k, lo in enumerate(bins) if n >= lo)


def piece_items(piece: str, rows: Sequence[dict], fps: float, rv: dict) -> List[dict]:
    """The a, b and c items of one piece (no pictures yet). Frames are the piece's own frame numbers."""
    items = []
    for i0, i1 in target_stretches(rows):
        sec = (i1 - i0 + 1) / fps
        items.append({"kind": "a", "piece": piece, "first": rows[i0]["frame"], "last": rows[i1]["frame"],
                      "seconds": round(sec, 3), "idx": spread(i0, i1, n_pictures(sec, rv))})
    for g in gaps_of(rows, fps):
        if g["seconds"] + 1e-9 >= rv["gap_min_s"]:
            items.append({"kind": "b", "piece": piece, "first": g["first"], "last": g["last"], "seconds": g["seconds"],
                          "idx": spread(g["i0"], g["i1"], 3), "mark_idx": g["i0"] - 1})
        if g["returned"]:
            items.append({"kind": "c", "sub": "return", "piece": piece, "gap_first": g["first"], "gap_last": g["last"],
                          "seconds": g["seconds"], "before_idx": g["i0"] - 1, "after_idx": g["i1"] + 1})
    st = target_stretches(rows)
    for i0, i1 in candidate_runs(rows):
        before = max(b for _a, b in st if b < i0)
        items.append({"kind": "c", "sub": "candidate", "piece": piece, "first": rows[i0]["frame"], "last": rows[i1]["frame"],
                      "track_id": rows[i0]["track_id"], "seconds": round((i1 - i0 + 1) / fps, 3), "before_idx": before,
                      "after_idx": i0})
    return items


def cap_items(items: List[dict], max_items: int) -> Tuple[List[dict], List[dict]]:
    """Keep at most max_items. Left out first: the shortest TARGET stretches (a), then the returns after the shortest
    gaps (c return). Gap items, CANDIDATE offers and team items are never left out."""
    order = sorted((i for i, it in enumerate(items) if it["kind"] == "a"), key=lambda i: (items[i]["seconds"], i)) + \
        sorted((i for i, it in enumerate(items) if it["kind"] == "c" and it["sub"] == "return"),
               key=lambda i: (items[i]["seconds"], i))
    drop = set(order[:max(0, len(items) - max_items)])
    return [it for i, it in enumerate(items) if i not in drop], [it for i, it in enumerate(items) if i in drop]


def sample_team(cands: Sequence[dict], n: int, seed: int) -> List[dict]:
    """n person boxes spread over pieces and crowd sizes: the strata (piece, crowd bin) are visited in turn, one random
    box from each, until n are drawn."""
    rng = random.Random(seed)
    strata: Dict[Tuple[str, int], List[dict]] = {}
    for c in cands:
        strata.setdefault((c["piece"], c["bin"]), []).append(c)
    for k in sorted(strata):
        rng.shuffle(strata[k])
    out: List[dict] = []
    while len(out) < n and any(strata.values()):
        for k in sorted(strata):
            if strata[k] and len(out) < n:
                out.append(strata[k].pop())
    return out


def number_ids(items: List[dict], seed: int) -> List[dict]:
    """Random order; the id carries nothing about the item."""
    rng = random.Random(seed + 1)
    items = list(items)
    rng.shuffle(items)
    return [dict(it, id=f"item_{k:03d}") for k, it in enumerate(items)]


# ------------------------------------------------------------------------------------------------ score

def answers_of(export: dict) -> Dict[Tuple[str, str], str]:
    return {(a["item"], a["question"]): a["value"] for a in export["answers"]}


def upper_bound_95(k: int, n: int) -> Optional[float]:
    """One-sided 95 % Clopper-Pearson upper bound of k wrong in n (None when n is 0)."""
    if n == 0:
        return None
    if k >= n:
        return 1.0
    lo, hi = k / n, 1.0
    for _ in range(60):                       # solve P(X <= k | p) = 0.05 by bisection
        p = (lo + hi) / 2
        cdf = sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))
        lo, hi = (p, hi) if cdf > 0.05 else (lo, p)
    return round((lo + hi) / 2, 4)


def score_piece(piece: str, rows: Sequence[dict], fps: float, key: Sequence[dict], ans: Dict[Tuple[str, str], str],
                cut_frames: Sequence[int], crowd_frames: Sequence[int], extra: Dict[int, dict], rv: dict) -> dict:
    """One piece's numbers. key = this piece's items with their ids; cut_frames = frames at which the camera changed;
    crowd_frames = TARGET frames on which he stood in a crowd; extra[first frame of a gap] = system facts about that
    gap (track end reason, stage result)."""
    crowd, cuts = set(crowd_frames), sorted(cut_frames)
    a_of = {(it["first"], it["last"]): ans.get((it["id"], "main")) for it in key if it["kind"] == "a"}
    b_of = {it["first"]: ans.get((it["id"], "main")) for it in key if it["kind"] == "b"}
    c_of = {it["gap_first"]: ans.get((it["id"], "main")) for it in key if it["kind"] == "c" and it["sub"] == "return"}
    out = {"piece": piece, "followed_s": round(len(rows) / fps, 2), "stretches": [], "gaps": []}
    t_s = no_s = cant_s = unrev_s = crowd_ok = crowd_wrong = 0.0
    for i0, i1 in target_stretches(rows):
        v = a_of.get((rows[i0]["frame"], rows[i1]["frame"]), "not reviewed")
        sec = (i1 - i0 + 1) / fps
        c_sec = sum(rows[i]["frame"] in crowd for i in range(i0, i1 + 1)) / fps
        t_s += sec
        no_s += sec if v == "no" else 0.0
        cant_s += sec if v == "cant" else 0.0
        unrev_s += sec if v in ("not reviewed", None) else 0.0
        crowd_wrong += c_sec if v == "no" else 0.0
        crowd_ok += c_sec if v != "no" else 0.0
        out["stretches"].append({"first": rows[i0]["frame"], "last": rows[i1]["frame"], "seconds": round(sec, 2),
                                 "same_player": v, "crowd_s": round(c_sec, 2)})
    in_pic = t_s - no_s
    in_lo = in_hi = in_pic
    crowd_lost = []
    lo1, lo3 = rv["bar1_within_s"]
    returns = []
    for g in gaps_of(rows, fps):
        w = rv["cut_window_frames"]
        at_cut = any(g["first"] - w <= c <= g["first"] + w for c in cuts)
        v = b_of.get(g["first"], "not reviewed (under %.0f s)" % rv["gap_min_s"])
        sec = g["seconds"]
        part = {"all": 1.0, "part": 0.5, "no": 0.0, "cant": 0.0}.get(v, 1.0)
        in_pic += part * sec
        in_lo += sec if v == "all" else 0.0
        in_hi += 0.0 if v == "no" else sec
        same = c_of.get(g["first"]) if g["returned"] else None
        row = {"first": g["first"], "last": g["last"], "seconds": sec, "state": g["state"], "reason": g["reason"],
               "states": g["states"], "at_camera_cut": at_cut, "in_picture": v, "found_again": g["returned"],
               "return_same_player": same, "candidate_frames": g["candidate_frames"], "started_in_crowd": g["before"] in crowd}
        row.update(extra.get(g["first"], {}))
        out["gaps"].append(row)
        if row["started_in_crowd"]:
            crowd_lost.append(row)
        if v == "no" and not g["returned"]:
            continue                                    # he was not in the picture and the piece ended: nothing to find
        if v in ("all",) and not at_cut:
            kind = "never left the picture"
        elif at_cut:
            kind = "after a cut"
        else:
            kind = "after leaving the picture"
        # seconds from his return to the next TARGET answer: 0 when he was out for the whole gap; otherwise at most the
        # time since the last camera change inside the gap (or the whole gap when there is none)
        if v == "no":
            delay = 0.0
        else:
            inside = [c for c in cuts if g["first"] < c <= g["last"]]
            since = (g["last"] - max(inside) + 1) / fps if inside and v != "all" else sec
            delay = round(since, 2)
        if not g["returned"]:
            found, rule = "never", ("no rule for a cut" if at_cut else "offer left as a CANDIDATE" if g["candidate_frames"]
                                    else "no offer")
        elif same == "no":
            found, rule = "wrong", None
        else:
            found = "within %.0f s" % lo1 if delay <= lo1 else "within %.0f s" % lo3 if delay <= lo3 else "later"
            rule = None if delay <= lo1 else ("no rule for a cut" if at_cut else "offer left as a CANDIDATE"
                                              if g["candidate_frames"] else "no offer")
        returns.append({"gap_first": g["first"], "kind": kind, "delay_s_at_most": delay, "found": found,
                        "stopped_by": rule, "in_picture": v, "same_player": same})
    out.update({
        "target_s": round(t_s, 2), "target_marked_no_s": round(no_s, 2), "target_cant_tell_s": round(cant_s, 2),
        "target_not_reviewed_s": round(unrev_s, 2), "in_picture_s": round(in_pic, 2),
        "in_picture_s_bounds": [round(in_lo, 2), round(in_hi, 2)],
        "crowd": {"followed_s": round(crowd_ok, 2), "wrong_s": round(crowd_wrong, 2), "lost_gaps": len(crowd_lost),
                  "lost_never_found": sum(not r["found_again"] for r in crowd_lost),
                  "lost_s": round(sum(r["seconds"] for r in crowd_lost), 2)},
        "returns": returns})
    return out


def bar1(pieces: Sequence[dict], rv: dict) -> dict:
    """BAR 1 over the returns after a cut or after leaving the picture (the 'never left' losses are listed apart)."""
    rs = [r for p in pieces for r in p["returns"] if r["kind"] != "never left the picture"]
    stay = [r for p in pieces for r in p["returns"] if r["kind"] == "never left the picture"]
    def count(rows):
        c: Dict[str, int] = {}
        for r in rows:
            c[r["found"]] = c.get(r["found"], 0) + 1
        return c
    def why(rows):
        c: Dict[str, int] = {}
        for r in rows:
            if r["stopped_by"]:
                c[r["stopped_by"]] = c.get(r["stopped_by"], 0) + 1
        return c
    first = "within %.0f s" % rv["bar1_within_s"][0]
    c = count(rs)
    met = bool(rs) and c.get(first, 0) == len(rs)
    return {"returns": len(rs), "found": c, "stopped_by": why(rs), "after_a_cut": count([r for r in rs if r["kind"] == "after a cut"]),
            "after_leaving": count([r for r in rs if r["kind"] == "after leaving the picture"]),
            "lost_without_leaving": {"count": len(stay), "found": count(stay), "stopped_by": why(stay)},
            "met": met, "line": "BAR 1: %s. %d of %d returns found %s; %d later, %d never, %d wrong." % (
                "MET" if met else "NOT MET", c.get(first, 0), len(rs), first,
                sum(v for k, v in c.items() if k not in (first, "never", "wrong")), c.get("never", 0), c.get("wrong", 0))}


PLAYER_LABELS = ("TEAM_A", "TEAM_B")


def bar2(counts: Dict[str, Dict[str, int]], sample: Sequence[dict], ans: Dict[Tuple[str, str], str], rv: dict) -> dict:
    """BAR 2. counts[scope][label] = person boxes in main-camera frames (scope 'all' and 'crowd'); sample = the team
    items with id, label, bin; answers right / wrong / notplayer / cant."""
    def shares(c):
        n = sum(c.values())
        role = sum(v for k, v in c.items() if k not in PLAYER_LABELS + ("UNKNOWN",))
        base = n - role
        return {"boxes": n, "called_keeper_or_referee": role, "not_called_keeper_or_referee": base,
                "share_A_or_B": round(sum(c.get(k, 0) for k in PLAYER_LABELS) / base, 4) if base else None,
                "share_UNKNOWN": round(c.get("UNKNOWN", 0) / base, 4) if base else None, "by_label": dict(sorted(c.items()))}
    def judged(items):
        v = [ans.get((it["id"], "main")) for it in items]
        ab = [x for it, x in zip(items, v) if it["label"] in PLAYER_LABELS]
        right, wrong = ab.count("right"), ab.count("wrong")
        unk = [x for it, x in zip(items, v) if it["label"] == "UNKNOWN"]
        role = [x for it, x in zip(items, v) if it["label"] not in PLAYER_LABELS + ("UNKNOWN",)]
        return {"items": len(items), "answered": sum(x is not None for x in v),
                "A_or_B": {"items": len(ab), "right": right, "wrong": wrong, "not_a_player": ab.count("notplayer"),
                           "cant_tell": ab.count("cant"), "wrong_share": round(wrong / (right + wrong), 4) if right + wrong else None,
                           "wrong_share_95_upper": upper_bound_95(wrong, right + wrong)},
                "UNKNOWN": {"items": len(unk), "not_a_player": unk.count("notplayer"),
                            "on_a_player": sum(x in ("right", "wrong") for x in unk), "cant_tell": unk.count("cant")},
                "keeper_or_referee": {"items": len(role), "right": role.count("right"), "wrong": role.count("wrong"),
                                      "not_a_player": role.count("notplayer"), "cant_tell": role.count("cant")}}
    crowd = [it for it in sample if rv["crowd_bins"][it["bin"]] >= rv["crowd_min_others"]]
    out = {"all": shares(counts["all"]), "crowd": shares(counts["crowd"]), "sample": judged(sample), "sample_crowd": judged(crowd)}
    s = out["sample"]
    unknown, wrong = out["all"]["share_UNKNOWN"] or 0.0, s["A_or_B"]["wrong"] + s["keeper_or_referee"]["wrong"]
    met = unknown == 0.0 and wrong == 0 and s["answered"] == s["items"]
    out["met"] = met
    out["line"] = ("BAR 2: %s. %.1f %% of the boxes not called keeper or referee are UNKNOWN (%.1f %% inside crowds); in the sample "
                   "%d of %d A / B labels are wrong (95 %% bound %s) and %d of %d keeper / referee labels are wrong." % (
                       "MET" if met else "NOT MET", 100 * unknown, 100 * (out["crowd"]["share_UNKNOWN"] or 0.0), s["A_or_B"]["wrong"],
                       s["A_or_B"]["right"] + s["A_or_B"]["wrong"],
                       "%.1f %%" % (100 * s["A_or_B"]["wrong_share_95_upper"]) if s["A_or_B"]["wrong_share_95_upper"] is not None else "n/a",
                       s["keeper_or_referee"]["wrong"], s["keeper_or_referee"]["items"]))
    return out


def readable(key: Sequence[dict], ans: Dict[Tuple[str, str], str]) -> dict:
    v = [ans.get((it["id"], "second")) for it in key if it.get("second")]
    yes, no = v.count("yes"), v.count("no")
    return {"asked": len(v), "readable": yes, "not_readable": no, "share": round(yes / (yes + no), 4) if yes + no else None}
