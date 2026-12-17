"""Pure helpers for "target through crowds", Part A (DECISIONS 2026-12-17): the followed player's gaps in a spana.target
document, the people around him, the SAM 2 bridge job of one gap, the landing / both-directions check, and the
scoring of a bridge against the frozen DEV labels. No Modal, no torch, no footage.

A GAP is a maximal run of frames without TARGET after a TARGET frame S. The bridge follows him alone with SAM 2,
forward from his own TARGET box at S (with the nearest rivals, which the check needs), lands on the first frame E
inside the gap where his outline covers one detection clearly, that detection is an ACTIVE, confirmed, CERTAIN track
and no rival claims it, then follows that box backward to S. CONFIDENT only when the backward outline comes back to
his own S box clearly and no rival's does. Priors: config/target_bridge.yaml (new) and, unchanged,
config/sam2_spike.yaml (check, grid, crop padding, rate) and config/sam2_big_crowds.yaml (moving crop).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import yaml

from tools.sam2_big_plan import SIZES, load_config as load_big_config, size_of
from tools.sam2_spike_plan import PERSON, best_two, box_iou, clear

SCHEMA = "spana.target_bridge_config"
NUM = {"crowd_radius_h": (0, None), "rivals_k": (0, 10), "bridge_max_s": (0.1, None),
       "out_of_picture_max_s": (0, None)}
KEYS = {"schema", "schema_version", "spike_config", "big_config", "app_name", "volume_name", "gap_bins_s"} | set(NUM)
BREAKS = ("CUT", "UNKNOWN")


def load_config(path, root=None) -> dict:
    """Fail closed: exact key set, every number in range. The SAM 2 priors come unchanged from `spike_config` (under
    "spike", with this task's app / volume names) and the moving-crop rule from `big_config` (under "crop")."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict) or cfg.get("schema") != SCHEMA:
        raise SystemExit(f"{path}: not a {SCHEMA}")
    if set(cfg) != KEYS:
        raise SystemExit(f"{path}: keys {sorted(set(cfg) ^ KEYS)} missing or unknown")
    for k, (lo, hi) in NUM.items():
        v = cfg[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v < lo or (hi is not None and v > hi):
            raise SystemExit(f"{path}: {k} must be a number in [{lo}, {hi}]")
    if not isinstance(cfg["rivals_k"], int):
        raise SystemExit(f"{path}: rivals_k must be a whole number")
    gb = cfg["gap_bins_s"]
    if (not isinstance(gb, list) or len(gb) < 1 or not all(isinstance(x, (int, float)) and not isinstance(x, bool)
                                                            for x in gb) or any(b <= a for a, b in zip(gb, gb[1:]))
            or gb[0] <= 0):
        raise SystemExit(f"{path}: gap_bins_s must be increasing positive seconds")
    root = Path(root) if root is not None else Path(path).resolve().parents[1]
    big = load_big_config(root / cfg["big_config"], root)
    cfg["spike"] = {**big["spike"], "app_name": cfg["app_name"], "volume_name": cfg["volume_name"]}
    cfg["crop"] = {"pad_h": float(cfg["spike"]["crop_pad_h"]), "edge_px": float(big["crop_edge_px"]),
                   "max_grows": int(big["crop_max_grows"]), "jpeg_quality": int(cfg["spike"]["jpeg_quality"])}
    return cfg


# ---------------------------------------------------------------- gaps

def gaps(doc: dict) -> List[dict]:
    """Every place the followed player stops being TARGET: {s (last TARGET frame), first, last (frames of the gap),
    next_target (first TARGET frame after it, or None = never), cause "STATE/REASON" of the gap's first frame,
    track (answered track at s), box (his TARGET box at s)}."""
    fr = doc["frames"]
    out: List[dict] = []
    k = 0
    while k < len(fr):
        if fr[k]["state"] == "TARGET" and k + 1 < len(fr) and fr[k + 1]["state"] != "TARGET":
            j = k + 1
            while j < len(fr) and fr[j]["state"] != "TARGET":
                j += 1
            out.append({"s": fr[k]["frame"], "first": fr[k + 1]["frame"], "last": fr[j - 1]["frame"],
                        "next_target": fr[j]["frame"] if j < len(fr) else None,
                        "cause": f"{fr[k + 1]['state']}/{fr[k + 1]['reason']}", "track": fr[k]["track_id"],
                        "box": list(fr[k]["box"])})
            k = j
        else:
            k += 1
    return out


def before_first_target(doc: dict) -> int:
    """Frames from the selection to the first TARGET frame (no S to bridge from): counted, not bridged."""
    for k, f in enumerate(doc["frames"]):
        if f["state"] == "TARGET":
            return k
    return len(doc["frames"])


def gap_bin(seconds: Optional[float], bins: Sequence[float]) -> str:
    """'< a s', 'a-b s', ..., '> z s'; None (never TARGET again) goes with the longest."""
    if seconds is None or seconds > bins[-1]:
        return f"> {bins[-1]:g} s"
    if seconds < bins[0]:
        return f"< {bins[0]:g} s"
    for a, b in zip(bins, bins[1:]):
        if a <= seconds <= b:
            return f"{a:g}-{b:g} s"
    return f"> {bins[-1]:g} s"


def person_dets(det_frame: Sequence[Sequence[float]], names: Sequence[str]) -> List[Tuple[int, List[float]]]:
    """(index in the frame's detection list, box) of every person detection."""
    return [(k, [float(x) for x in r[:4]]) for k, r in enumerate(det_frame) if names[int(r[5])] in PERSON]


def _centre(b: Sequence[float]) -> Tuple[float, float]:
    return (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0


def own_detection(box: Sequence[float], dets: Sequence[Tuple[int, List[float]]]) -> Optional[int]:
    """Position (in `dets`) of the detection that is his box (best IoU, at least 0.5), or None."""
    best, at = 0.0, None
    for n, (_, b) in enumerate(dets):
        v = box_iou(box, b)
        if v > best:
            best, at = v, n
    return at if best >= 0.5 else None


def crowd_size(box: Sequence[float], dets: Sequence[Tuple[int, List[float]]], radius_h: float) -> int:
    """People around him (him included): detections whose centre is within radius_h of his box heights of his box
    centre; at least 1 (him)."""
    c, h = _centre(box), box[3] - box[1]
    n = sum(1 for _, b in dets if math.dist(_centre(b), c) <= radius_h * h)
    return max(1, n)


def nearest(box: Sequence[float], dets: Sequence[Tuple[int, List[float]]], k: int, skip: Optional[int]) -> List[int]:
    """Positions of the k detections nearest to `box` (centre distance), `skip` left out; ties by position."""
    c = _centre(box)
    order = sorted((math.dist(_centre(b), c), n) for n, (_, b) in enumerate(dets) if n != skip)
    return [n for _, n in order[:k]]


def holder_ids(tracks_frame: dict, dets: Sequence[Tuple[int, List[float]]]) -> List[Optional[str]]:
    """Per detection: the id of the OBSERVED track holding it on this frame, whatever its state (the carry), else
    None (a detection no track holds cannot carry an answer)."""
    held = {t["detection_index"]: t for t in tracks_frame["tracks"]
            if t["source"] == "OBSERVED" and t.get("detection_index") is not None}
    out: List[Optional[str]] = []
    for idx, b in dets:
        t = held.get(idx)
        out.append(t["track_id"] if t is not None and box_iou(t["box"], b) >= 0.99 else None)
    return out


def eligible_flags(tracks_frame: dict, dets: Sequence[Tuple[int, List[float]]]) -> List[Optional[str]]:
    """Per detection: the track id when an ACTIVE, confirmed, CERTAIN, OBSERVED track holds it on this frame, else
    None (only such a track can be answered TARGET)."""
    held = {t["detection_index"]: t for t in tracks_frame["tracks"]
            if t["source"] == "OBSERVED" and t.get("detection_index") is not None}
    out: List[Optional[str]] = []
    for idx, b in dets:
        t = held.get(idx)
        ok = (t is not None and t["state"] == "ACTIVE" and t["confirmed"] and t["identity"] == "CERTAIN"
              and box_iou(t["box"], b) >= 0.99)
        out.append(t["track_id"] if ok else None)
    return out


def bridge_job(job_id: str, gap: dict, tracks_doc: dict, dets_doc: dict, video: str, video_first: int,
               cfg: dict, carry_on: bool = False) -> Tuple[Optional[dict], Optional[str]]:
    """The SAM 2 job of one gap, or (None, reason) when no attempt is made: NO_OWN_DETECTION (his S box is no
    detection), CAMERA_BREAK (a CUT / UNKNOWN frame right after S), NO_FRAMES."""
    frames = tracks_doc["frames"]
    fps = float(tracks_doc["video"]["fps"])
    names = list(dets_doc["class_names"])
    det_at = {d["frame"]: d["detections"] for d in dets_doc["frames"]}
    step = max(1, int(round(fps / float(cfg["spike"]["target_fps"]))))
    s = gap["s"]
    end = min(frames[-1]["frame"], s + int(round(cfg["bridge_max_s"] * fps)))
    for f in range(s + 1, end + 1):
        if frames[f]["camera"]["status"] in BREAKS:
            end = f - 1
            break
    grid = list(range(s, end + 1, step))
    if len(grid) < 2:
        return None, ("CAMERA_BREAK" if end == s else "NO_FRAMES")
    d0 = person_dets(det_at[s], names)
    own = own_detection(gap["box"], d0)
    if own is None:
        return None, "NO_OWN_DETECTION"
    land_until = gap["next_target"] if gap["next_target"] is not None else frames[-1]["frame"] + 1
    cands, elig, hold = {}, {}, {}
    for f in grid:
        dd = person_dets(det_at[f], names)
        cands[str(f)] = [b for _, b in dd]
        elig[str(f)] = eligible_flags(frames[f], dd)
        hold[str(f)] = holder_ids(frames[f], dd)
    rivals = nearest(gap["box"], d0, int(cfg["rivals_k"]), own)
    objects = [{"obj": "TARGET", "box": d0[own][1]}] + [{"obj": f"R{n}", "box": d0[r][1]} for n, r in enumerate(rivals)]
    return {"id": job_id, "video": video, "video_first": int(video_first), "W": int(tracks_doc["video"]["width"]),
            "H": int(tracks_doc["video"]["height"]), "fps": fps, "frames": grid, "s": s, "own": own,
            "land_from": gap["first"], "land_until": land_until, "objects": objects, "cands": cands,
            "eligible": elig, **({"holders": hold, "carry": True} if carry_on else {}),
            "rivals_k": int(cfg["rivals_k"]), "out_max_frames": int(math.floor(
                cfg["out_of_picture_max_s"] * fps / step)), "min_box_iou": cfg["spike"]["min_box_iou"],
            "min_margin": cfg["spike"]["min_margin"], **cfg["crop"]}, None


# ---------------------------------------------------------------- the check (run on the GPU side and re-run locally)

def landing(job: dict, forward: Dict[str, Dict[str, List[float]]]) -> dict:
    """Walk the grid after S: E = the first frame inside the gap where TARGET's forward outline covers one detection
    clearly, that detection is an eligible (ACTIVE, confirmed, CERTAIN) track's and no rival's outline covers it
    clearly. ABSTAIN OUT_OF_PICTURE when TARGET covers no detection clearly for more than out_max_frames grid frames in
    a row before E; NO_LANDING when no E is found. `forward[frame][obj]` = IoUs with that frame's candidates."""
    chk = {"min_box_iou": job["min_box_iou"], "min_margin": job["min_margin"]}
    run = 0
    for f in job["frames"][1:]:
        ious = forward[str(f)]
        mine = ious["TARGET"]
        if not clear(mine, chk):
            run += 1
            if run > job["out_max_frames"]:
                return {"landed": False, "reason": "OUT_OF_PICTURE", "frame": f}
            continue
        run = 0
        i = best_two(mine)[0]
        if not (job["land_from"] <= f < job["land_until"]):
            continue
        if job["eligible"][str(f)][i] is None:
            continue
        if any(best_two(v)[0] == i and clear(v, chk) for o, v in ious.items() if o != "TARGET"):
            continue
        b, s2 = best_two(mine)[1:]
        return {"landed": True, "frame": f, "cand": i, "track": job["eligible"][str(f)][i],
                "forward_best": round(b, 4), "forward_second": round(s2, 4)}
    return {"landed": False, "reason": "NO_LANDING", "frame": None}


def carry(job: dict, forward: Dict[str, Dict[str, List[float]]]) -> dict:
    """The carry (target.sam2_carry): from S, grid frame by grid frame inside the gap, while his forward outline covers
    exactly one detection clearly, a track holds it (any state) and no rival's outline covers it clearly. The first
    frame that fails ends it, with its reason (NONE: no box clearly / TWO_BOXES: the margin fails / CLAIMED: a rival
    covers it too / NO_TRACK: no track holds it). No out-of-picture allowance. Returns {frames [[f, cand, track,
    best, second]], last (C or None), stop, stop_frame}."""
    chk = {"min_box_iou": job["min_box_iou"], "min_margin": job["min_margin"]}
    out, stop, at = [], "WINDOW_END", None
    for f in job["frames"][1:]:
        if f >= job["land_until"]:
            stop, at = "TARGET_AGAIN", f
            break
        ious = forward[str(f)]
        mine = ious["TARGET"]
        i, b, s2 = best_two(mine)
        if i is None or b < job["min_box_iou"] - 1e-9:
            stop, at = "NONE", f
            break
        if b - s2 < job["min_margin"] - 1e-9:
            stop, at = "TWO_BOXES", f
            break
        if any(best_two(v)[0] == i and clear(v, chk) for o, v in ious.items() if o != "TARGET"):
            stop, at = "CLAIMED", f
            break
        tid = job["holders"][str(f)][i]
        if tid is None:
            stop, at = "NO_TRACK", f
            break
        out.append([f, i, tid, round(b, 4), round(s2, 4)])
    return {"frames": out, "last": out[-1][0] if out else None, "stop": stop, "stop_frame": at}


def backward_prompts(job: dict, land: dict) -> List[dict]:
    """TARGET = the landing box; the rivals_k nearest other detections at E."""
    cs = job["cands"][str(land["frame"])]
    dets = [(n, b) for n, b in enumerate(cs)]
    rivals = nearest(cs[land["cand"]], dets, job["rivals_k"], land["cand"])
    return [{"obj": "TARGET", "box": cs[land["cand"]]}] + [{"obj": f"B{n}", "box": cs[r]} for n, r in enumerate(rivals)]


def verdict(job: dict, land: dict, backward: Optional[Dict[str, List[float]]]) -> dict:
    """CONFIDENT only when his backward outline covers his own S detection clearly and no rival's backward outline
    covers it clearly; else ABSTAIN with the first failing reason. Never on forward alone."""
    if not land.get("landed"):
        return {"confident": False, "reason": land.get("reason", "NO_LANDING")}
    if backward is None:
        return {"confident": False, "reason": "NO_BACKWARD"}
    chk = {"min_box_iou": job["min_box_iou"], "min_margin": job["min_margin"]}
    mine = backward["TARGET"]
    i, b, s2 = best_two(mine)
    out = {"backward_best": round(b, 4), "backward_second": round(s2, 4), "backward_choice": i}
    if i is None or not clear(mine, chk):
        return {**out, "confident": False, "reason": "BACKWARD_NOT_CLEAR"}
    if i != job["own"]:
        return {**out, "confident": False, "reason": "BACKWARD_DISAGREES"}
    if any(best_two(v)[0] == i and clear(v, chk) for o, v in backward.items() if o != "TARGET"):
        return {**out, "confident": False, "reason": "BACKWARD_SHARED_BOX"}
    return {**out, "confident": True, "reason": "SAM2_BRIDGE"}


# ---------------------------------------------------------------- what a bridge would answer, and its score

def bridge_frames(tracks_doc: dict, track: str, e: int, until: Optional[int]) -> List[int]:
    """Frames a confident bridge answers TARGET on the landing track: from E while that track is ACTIVE, confirmed and
    CERTAIN (the follower's own rule; it stops at the first frame it is not), up to `until` (exclusive)."""
    out = []
    stop = until if until is not None else len(tracks_doc["frames"])
    for f in range(e, stop):
        t = next((x for x in tracks_doc["frames"][f]["tracks"] if x["track_id"] == track), None)
        if t is None or not (t["state"] == "ACTIVE" and t["confirmed"] and t["identity"] == "CERTAIN"
                             and t["source"] == "OBSERVED"):
            break
        out.append(f)
    return out


def bridge_verdict(frames: Sequence[int], track: str, labelled: Sequence[int], attr, pid: str) -> Tuple[str, Optional[int]]:
    """Like a relink offer (tools/target_score.relink_verdict): RIGHT / WRONG on the first labelled frame of the
    bridge's frames where the landing track's box is clearly attributed, else UNDECIDED."""
    lab = set(labelled)
    for f in frames:
        if f in lab:
            p, amb = attr[f].get(track, (None, False))
            if p is not None and not amb:
                return ("RIGHT" if p == pid else "WRONG"), f
    return "UNDECIDED", None


def frame_counts(frames: Sequence[int], track: str, labelled: Sequence[int], attr, pid: str) -> Dict[str, int]:
    """Labelled frames a bridge would add, judged like answers: correct / wrong / unverified."""
    lab = set(labelled)
    c = {"correct": 0, "wrong": 0, "unverified": 0}
    for f in frames:
        if f in lab:
            p, amb = attr[f].get(track, (None, False))
            c["correct" if (p == pid and not amb) else "wrong" if (p is not None and not amb) else "unverified"] += 1
    return c


def size_name(n: int) -> str:
    return "alone" if n <= 1 else size_of(n)


SIZE_ORDER = ("alone",) + tuple(n for n, _a, _b in SIZES[1:])
