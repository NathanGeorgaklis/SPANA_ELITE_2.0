"""Pure helpers for the SAM 2 crowd test (tools/sam2_spike.py, tools/modal_sam2.py). No Modal, no torch: testable
anywhere. Method, priors and bar: docs/DECISIONS.md 2026-12-15 ("SAM 2 crowd test"); values in
config/sam2_spike.yaml. A measurement tool only: nothing here is used by the product.

Episodes come from the tracks (uncertainty runs and their rivals) and, for scoring, from the frozen DEV labels; no
player, clip, frame or colour is written in this file. Prompts are our own detection boxes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import yaml

SCHEMA = "spana.sam2_spike_config"
NUM = {"target_fps": (1, None), "max_lookback_s": (0, None), "max_episode_s": (0, None), "min_objects": (2, None),
       "apart_max_iou": (0, 1), "crop_pad_h": (0, None), "cand_min_inside": (0, 1), "min_box_iou": (0, 1),
       "min_margin": (0, 1), "demo_end_pad_s": (0, None), "demo_moments": (1, None), "jpeg_quality": (50, 100),
       "timeout_minutes": (1, None), "max_containers": (1, None), "usd_per_gpu_hour": (0, None)}
KEYS = {"schema", "schema_version", "app_name", "volume_name", "gpu", "python_version", "packages", "sam2_git",
        "sam2_commit", "checkpoint_url", "model_cfg", "usd_rate_source"} | set(NUM)
PERSON = ("player", "goalkeeper", "referee")
RIGHT, WRONG, ABSTAIN = "RIGHT", "WRONG", "ABSTAIN"


def load_config(path) -> dict:
    """Fail closed: exact key set, every number inside its range."""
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
    return cfg


# ---------------------------------------------------------------- geometry and masks

def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def inside_share(box: Sequence[float], crop: Sequence[float]) -> float:
    iw = max(0.0, min(box[2], crop[2]) - max(box[0], crop[0]))
    ih = max(0.0, min(box[3], crop[3]) - max(box[1], crop[1]))
    a = (box[2] - box[0]) * (box[3] - box[1])
    return iw * ih / a if a > 0 else 0.0


def mask_box_iou(mask: np.ndarray, box: Sequence[float], origin: Tuple[int, int]) -> float:
    """IoU of a boolean mask (crop coordinates, top-left of the crop at `origin` in the frame) with the filled
    rectangle of a frame-coordinate box (clipped to the crop)."""
    m = np.asarray(mask, dtype=bool)
    H, W = m.shape
    x0, y0 = origin
    xa, xb = int(np.clip(np.floor(box[0] - x0), 0, W)), int(np.clip(np.ceil(box[2] - x0), 0, W))
    ya, yb = int(np.clip(np.floor(box[1] - y0), 0, H)), int(np.clip(np.ceil(box[3] - y0), 0, H))
    area = max(0, xb - xa) * max(0, yb - ya)
    inter = int(m[ya:yb, xa:xb].sum()) if area else 0
    union = int(m.sum()) + area - inter
    return inter / union if union > 0 else 0.0


def rle_encode(mask: np.ndarray) -> dict:
    """Run lengths of a boolean mask in row-major order, starting with a run of False."""
    flat = np.asarray(mask, dtype=bool).reshape(-1)
    change = np.flatnonzero(np.diff(flat.astype(np.int8))) + 1
    edges = np.concatenate([[0], change, [flat.size]])
    runs = np.diff(edges).tolist()
    if flat.size and flat[0]:
        runs = [0] + runs
    return {"shape": list(mask.shape), "runs": [int(r) for r in runs]}


def rle_decode(rle: dict) -> np.ndarray:
    out = np.zeros(int(np.prod(rle["shape"])), dtype=bool)
    pos, val = 0, False
    for r in rle["runs"]:
        if val:
            out[pos:pos + r] = True
        pos += r
        val = not val
    return out.reshape(rle["shape"])


# ---------------------------------------------------------------- the check (stated priors, not tuned)

def best_two(ious: Sequence[float]) -> Tuple[Optional[int], float, float]:
    """(index of the best box or None when every IoU is 0, best IoU, second best IoU)."""
    if not len(ious):
        return None, 0.0, 0.0
    order = np.argsort(-np.asarray(ious, dtype=float), kind="stable")
    best = float(ious[order[0]])
    second = float(ious[order[1]]) if len(ious) > 1 else 0.0
    return (int(order[0]) if best > 0 else None), best, second


def clear(ious: Sequence[float], cfg: dict) -> bool:
    i, b, s = best_two(ious)
    return i is not None and b >= cfg["min_box_iou"] - 1e-9 and b - s >= cfg["min_margin"] - 1e-9   # float rounding at the prior


def check(forward: Dict[str, Sequence[float]], backward: Dict[str, Optional[Sequence[float]]],
          own_start: Dict[str, int], cfg: dict) -> Dict[str, dict]:
    """Per object: forward choice (END candidate index), backward choice (START candidate index) and CONFIDENT /
    ABSTAIN with the first failing reason. `backward[o]` is None when the object had no forward box to prompt."""
    out: Dict[str, dict] = {}
    fwd = {o: best_two(v)[0] for o, v in forward.items()}
    bwd = {o: (best_two(v)[0] if v is not None else None) for o, v in backward.items()}
    for o in forward:
        why = None
        if fwd[o] is None:
            why = "NO_FORWARD_BOX"
        elif not clear(forward[o], cfg):
            why = "FORWARD_NOT_CLEAR"
        elif sum(1 for p in forward if fwd[p] == fwd[o]) > 1:
            why = "FORWARD_SHARED_BOX"
        elif backward.get(o) is None or bwd[o] is None:
            why = "NO_BACKWARD_BOX"
        elif not clear(backward[o], cfg):
            why = "BACKWARD_NOT_CLEAR"
        elif sum(1 for p in backward if bwd.get(p) == bwd[o]) > 1:
            why = "BACKWARD_SHARED_BOX"
        elif bwd[o] != own_start[o]:
            why = "BACKWARD_DISAGREES"
        out[o] = {"forward": fwd[o], "backward": bwd.get(o), "confident": why is None, "abstain_reason": why}
    return out


def score_episode(checked: Dict[str, dict], start_player: Dict[str, str],
                  end_player: Dict[int, str]) -> dict:
    """Per object right / wrong / abstain against the labels, the episode verdict, and the forward-only answer."""
    objs, fwd_only = {}, {}
    for o, c in checked.items():
        f = c["forward"]
        fwd_only[o] = None if f is None else ("right" if end_player.get(f) == start_player[o] else "wrong")
        objs[o] = "abstain" if not c["confident"] else fwd_only[o]
    vals = list(objs.values())
    verdict = WRONG if "wrong" in vals else RIGHT if vals and all(v == "right" for v in vals) else ABSTAIN
    fv = list(fwd_only.values())
    fverdict = WRONG if "wrong" in fv else RIGHT if fv and all(v == "right" for v in fv) else ABSTAIN
    return {"objects": objs, "verdict": verdict, "forward_only": fwd_only, "forward_only_verdict": fverdict}


def bar(verdicts: Sequence[str]) -> str:
    """GO / MAYBE / NO-GO in the words of DECISIONS 2026-12-15."""
    n = len(verdicts)
    right = sum(v == RIGHT for v in verdicts)
    if n == 0:
        return "NO-GO"
    if any(v == WRONG for v in verdicts) or right * 4 < n:
        return "NO-GO"
    return "GO" if right * 2 >= n else "MAYBE"


# ---------------------------------------------------------------- episodes from the tracks

@dataclass
class Run:
    track: str
    first: int
    last: int
    rivals: Set[str] = field(default_factory=set)        # every rival named during the run
    onset_rivals: Set[str] = field(default_factory=set)  # the rivals named on the run's first row


def uncertain_runs(tracks_doc: dict) -> List[Run]:
    """Maximal runs of consecutive (document) frames on which a confirmed track is not CERTAIN."""
    open_: Dict[str, Run] = {}
    prev: Dict[str, int] = {}
    out: List[Run] = []
    order = [fr["frame"] for fr in tracks_doc["frames"]]
    pos = {f: i for i, f in enumerate(order)}
    for fr in tracks_doc["frames"]:
        f = fr["frame"]
        for r in fr["tracks"]:
            tid = r["track_id"]
            if not (r["confirmed"] and r["identity"] != "CERTAIN"):
                continue
            run = open_.get(tid)
            if run is None or pos[prev[tid]] + 1 != pos[f]:
                if run is not None:
                    out.append(run)
                run = open_[tid] = Run(tid, f, f, onset_rivals=set(r["identity_rivals"]))
            run.last = f
            run.rivals |= set(r["identity_rivals"])
            prev[tid] = f
    out.extend(open_.values())
    return sorted(out, key=lambda r: (r.first, r.track))


def first_rule(decisions: Iterable[dict], group: Sequence[Run]) -> str:
    """The rule of the `identity_uncertain` event that opened the run: the latest one naming the run's track (as the
    track or as the rival) at or before the run's first frame, else the first one inside the run."""
    run = group[0]
    ev = [d for d in decisions if d.get("kind") == "identity_uncertain" and run.track in (d["track_id"], d.get("rival"))
          and d["frame"] <= run.last]
    before = [d for d in ev if d["frame"] <= run.first]
    if before:
        return max(before, key=lambda d: d["frame"]).get("rule", "UNKNOWN")
    return min(ev, key=lambda d: d["frame"]).get("rule", "UNKNOWN") if ev else "UNKNOWN"


def person_rows(det_frame: Sequence[Sequence[float]], names: Sequence[str]) -> List[int]:
    return [k for k, r in enumerate(det_frame) if names[int(r[5])] in PERSON]


def crop_of(boxes: Iterable[Sequence[float]], pad_h: float, width: int, height: int) -> List[int]:
    bs = np.asarray(list(boxes), dtype=float).reshape(-1, 4)
    if not len(bs):
        raise ValueError("no boxes for a crop")
    pad = pad_h * float((bs[:, 3] - bs[:, 1]).max())
    x0, y0 = max(0, int(np.floor(bs[:, 0].min() - pad))), max(0, int(np.floor(bs[:, 1].min() - pad)))
    x1, y1 = min(width, int(np.ceil(bs[:, 2].max() + pad))), min(height, int(np.ceil(bs[:, 3].max() + pad)))
    x1 -= (x1 - x0) % 2   # even sizes for the encoder of the demo video
    y1 -= (y1 - y0) % 2
    return [x0, y0, x1, y1]


def frame_list(start: int, end: int, stride: int) -> List[int]:
    fs = list(range(start, end, max(1, stride)))
    return fs + [end] if not fs or fs[-1] != end else fs


@dataclass
class Labels:
    """Frozen DEV labels of one clip: labelled frames, player boxes, occluded ids, ignore regions."""
    frames: List[int]
    players: Dict[int, Dict[str, Sequence[float]]]
    occluded: Dict[int, Set[str]]
    ignore: Dict[int, List[Sequence[float]]]


def attribute(players: Dict[str, Sequence[float]], occluded: Set[str], boxes: Sequence[Sequence[float]],
              ignore: Sequence[Sequence[float]], match) -> Dict[int, str]:
    """box index -> labelled player, clear attributions only (NESTED_V2 via `match`, as tools/benchmark.py: boxes
    inside an ignore region are left out)."""
    from tools.benchmark import IGNORE_IOA, _ioa
    keep = [k for k, b in enumerate(boxes) if not any(_ioa(b, g) >= IGNORE_IOA for g in ignore)]
    gids = sorted(players)
    m, _ok, amb = match(gids, players, [boxes[k] for k in keep], frozenset(occluded))
    return {keep[i]: p for i, p in m.items() if i not in amb}


def episodes_labelled(clip: str, tracks_doc: dict, dets_doc: dict, decisions: Sequence[dict], lab: Labels,
                      transfers: Sequence[dict], cfg: dict, match) -> Tuple[List[dict], List[dict]]:
    """(episodes with START / END / objects, excluded groups with the reason). See DECISIONS 2026-12-15."""
    fps = float(tracks_doc["video"]["fps"])
    W, H = int(tracks_doc["video"]["width"]), int(tracks_doc["video"]["height"])
    names = list(dets_doc["class_names"])
    det = {f["frame"]: f["detections"] for f in dets_doc["frames"]}
    trk = {fr["frame"]: {r["track_id"]: r for r in fr["tracks"]} for fr in tracks_doc["frames"]}
    look, longest = int(round(cfg["max_lookback_s"] * fps)), int(round(cfg["max_episode_s"] * fps))
    labelled = sorted(lab.frames)
    tattr_cache: Dict[int, Dict[str, str]] = {}
    dattr_cache: Dict[int, Dict[int, str]] = {}

    def tattr(f):
        if f not in tattr_cache:
            obs = [r for r in trk.get(f, {}).values() if r["source"] == "OBSERVED"]
            a = attribute(lab.players.get(f, {}), lab.occluded.get(f, set()), [r["box"] for r in obs],
                          lab.ignore.get(f, []), match)
            tattr_cache[f] = {obs[i]["track_id"]: p for i, p in a.items()}
        return tattr_cache[f]

    def dattr(f):
        if f not in dattr_cache:
            rows = det.get(f, [])
            ks = person_rows(rows, names)
            a = attribute(lab.players.get(f, {}), lab.occluded.get(f, set()), [rows[k][:4] for k in ks],
                          lab.ignore.get(f, []), match)
            dattr_cache[f] = {ks[i]: p for i, p in a.items()}
        return dattr_cache[f]

    def start_of(involved: Set[str], before: int) -> Optional[Tuple[int, Dict[str, str]]]:
        for f in reversed([x for x in labelled if before - look <= x < before]):
            rows = trk.get(f, {})
            exist = [t for t in sorted(involved) if t in rows]
            ta = tattr(f)
            ok = all(rows[t]["identity"] == "CERTAIN" and rows[t]["source"] == "OBSERVED"
                     and rows[t]["detection_index"] is not None and t in ta for t in exist)
            if ok and len(exist) >= cfg["min_objects"]:
                return f, {t: ta[t] for t in exist}
        return None

    def end_of(players: Sequence[str], after: int) -> Optional[int]:
        for f in [x for x in labelled if after < x <= after + longest]:
            pl, occ = lab.players.get(f, {}), lab.occluded.get(f, set())
            if any(p not in pl or p in occ for p in players):
                continue
            if set(players) - set(dattr(f).values()):
                continue
            if all(box_iou(pl[a], pl[b]) <= cfg["apart_max_iou"] for i, a in enumerate(players)
                   for b in players[i + 1:]):
                return f
        return None

    def build(kind: str, involved: Set[str], onset: int, end_after: int, extra: dict) -> Tuple[Optional[dict], str]:
        st = start_of(involved, onset)
        if st is None:
            return None, "NO_START"
        s, objs = st
        players = [objs[t] for t in sorted(objs)]
        e = end_of(players, end_after)
        if e is None:
            return None, "NO_END"
        boxes = [trk[f][t]["box"] for f in range(s, e + 1) if f in trk for t in involved if t in trk[f]]
        crop = crop_of(boxes, cfg["crop_pad_h"], W, H)
        srows, erows = det.get(s, []), det.get(e, [])
        scand = [k for k in person_rows(srows, names) if inside_share(srows[k][:4], crop) >= cfg["cand_min_inside"]]
        ecand = [k for k in person_rows(erows, names) if inside_share(erows[k][:4], crop) >= cfg["cand_min_inside"]]
        da = dattr(e)
        objects = []
        for t in sorted(objs):
            k = trk[s][t]["detection_index"]
            objects.append({"obj": t, "player": objs[t], "box": [float(v) for v in srows[k][:4]],
                            "start_cand": scand.index(k) if k in scand else None})
        ep = {"clip": clip, "type": kind, "onset": onset, "start": s, "end": e, "fps": fps, "crop": crop,
              "objects": objects, "players": players,
              "start_cands": [[float(v) for v in srows[k][:4]] for k in scand],
              "end_cands": [[float(v) for v in erows[k][:4]] for k in ecand],
              "end_cand_player": {i: da[k] for i, k in enumerate(ecand) if k in da}, **extra}
        return ep, ""

    episodes, excluded, seen = [], [], set()
    runs = uncertain_runs(tracks_doc)
    for run in runs:
        g = [run]
        tracks = {run.track}
        involved = tracks | run.onset_rivals
        onset, last = run.first, run.last
        ep, why = build(first_rule(decisions, g), involved, onset, onset,
                        {"tracks": sorted(tracks), "involved": sorted(involved), "last_uncertain": last})
        if ep is None:
            excluded.append({"clip": clip, "onset": onset, "tracks": sorted(tracks), "involved": sorted(involved),
                             "type": first_rule(decisions, g), "reason": why})
            continue
        key = (ep["start"], ep["end"], tuple(o["obj"] for o in ep["objects"]))
        if key in seen:
            continue
        seen.add(key)
        episodes.append(ep)
    for tr in transfers:
        hit = [ep for ep in episodes if tr["track_id"] in ep["involved"] and ep["start"] < tr["frame"] <= ep["end"]]
        for ep in hit:
            ep.setdefault("transfers", []).append(tr)
            ep["type_from_rule"], ep["type"] = ep.get("type_from_rule", ep["type"]), "REAL_SWAP"
        if hit:
            continue
        # a transfer in no episode: its own episode on the two players' tracks at the last frame before it
        prev = tr["previous_frame"]
        ta = tattr(prev)
        inv = {t for t, p in ta.items() if p in (tr["from"], tr["to"])} | {tr["track_id"]}
        holding = [r for r in runs if r.track == tr["track_id"] and r.first <= tr["frame"] <= r.last + 1]
        onset = min([prev + 1] + [r.first for r in holding])
        ep, why = build("REAL_SWAP", inv, onset, tr["frame"] - 1,
                        {"tracks": [tr["track_id"]], "involved": sorted(inv), "transfers": [tr]})
        if ep is None:
            excluded.append({"clip": clip, "onset": onset, "tracks": [tr["track_id"]], "involved": sorted(inv),
                             "type": "REAL_SWAP", "reason": why, "transfer": tr})
            continue
        key = (ep["start"], ep["end"], tuple(o["obj"] for o in ep["objects"]))
        if key not in seen:
            seen.add(key)
            episodes.append(ep)
    for i, ep in enumerate(sorted(episodes, key=lambda e: (e["start"], e["end"]))):
        ep["id"] = f"{clip[:8]}_{i:03d}"
    return sorted(episodes, key=lambda e: e["id"]), excluded


def episodes_unlabelled(clip: str, tracks_doc: dict, dets_doc: dict, cfg: dict) -> List[dict]:
    """The demo version (looking only): START = the last frame before the onset (within max_lookback_s) where every
    existing involved track is confirmed, CERTAIN and OBSERVED; END = last uncertain frame + demo_end_pad_s, capped."""
    fps = float(tracks_doc["video"]["fps"])
    W, H = int(tracks_doc["video"]["width"]), int(tracks_doc["video"]["height"])
    names = list(dets_doc["class_names"])
    det = {f["frame"]: f["detections"] for f in dets_doc["frames"]}
    trk = {fr["frame"]: {r["track_id"]: r for r in fr["tracks"]} for fr in tracks_doc["frames"]}
    last_frame = max(trk)
    look, longest = int(round(cfg["max_lookback_s"] * fps)), int(round(cfg["max_episode_s"] * fps))
    pad = int(round(cfg["demo_end_pad_s"] * fps))
    stride = max(1, int(round(fps / cfg["target_fps"])))
    out = []
    seen = set()
    for run in uncertain_runs(tracks_doc):
        involved = {run.track} | run.onset_rivals
        onset, last = run.first, run.last
        s = None
        for f in range(onset - 1, max(-1, onset - look - 1), -1):
            rows = trk.get(f, {})
            exist = [t for t in involved if t in rows]
            if len(exist) >= cfg["min_objects"] and all(
                    rows[t]["identity"] == "CERTAIN" and rows[t]["source"] == "OBSERVED"
                    and rows[t]["detection_index"] is not None for t in exist):
                s = f
                break
        if s is None:
            continue
        e = min(last + pad, onset + longest, last_frame)
        fs = frame_list(s, e, stride)
        boxes = [trk[f][t]["box"] for f in fs if f in trk for t in involved if t in trk[f]]
        crop = crop_of(boxes, cfg["crop_pad_h"], W, H)
        srows, erows = det.get(s, []), det.get(e, [])
        objs = sorted(t for t in involved if t in trk[s])
        if (s, e, tuple(objs)) in seen:
            continue
        seen.add((s, e, tuple(objs)))
        scand = [k for k in person_rows(srows, names) if inside_share(srows[k][:4], crop) >= cfg["cand_min_inside"]]
        ecand = [k for k in person_rows(erows, names) if inside_share(erows[k][:4], crop) >= cfg["cand_min_inside"]]
        objects = []
        for t in objs:
            k = trk[s][t]["detection_index"]
            objects.append({"obj": t, "box": [float(v) for v in srows[k][:4]],
                            "start_cand": scand.index(k) if k in scand else None})
        out.append({"clip": clip, "type": "DEMO", "onset": onset, "start": s, "end": e, "fps": fps, "crop": crop,
                    "objects": objects, "start_cands": [[float(v) for v in srows[k][:4]] for k in scand],
                    "end_cands": [[float(v) for v in erows[k][:4]] for k in ecand], "involved": sorted(involved),
                    "last_uncertain": last})
    for i, ep in enumerate(out):
        ep["id"] = f"demo_{i:04d}"
    return out


def job_of(ep: dict, video: str, cfg: dict, keep_masks: bool = False) -> dict:
    """The Modal job of one episode: frames, crop, prompts and candidate boxes (frame coordinates)."""
    stride = max(1, int(round(ep["fps"] / cfg["target_fps"])))
    return {"id": ep["id"], "video": video, "frames": frame_list(ep["start"], ep["end"], stride), "crop": ep["crop"],
            "objects": [{"obj": o["obj"], "box": o["box"]} for o in ep["objects"]],
            "start_cands": ep["start_cands"], "end_cands": ep["end_cands"], "keep_masks": keep_masks,
            "jpeg_quality": int(cfg["jpeg_quality"])}


# ---------------------------------------------------------------- the colour side test

def torso_band(box: Sequence[float], acfg: dict, width: int, height: int) -> Optional[Tuple[int, int, int, int]]:
    """The torso band of spana.appearance.torso_descriptor (same fractions), or None when too small."""
    x1, y1, x2, y2 = (float(v) for v in box)
    h, w = y2 - y1, x2 - x1
    if h < acfg["min_crop_height_px"]:
        return None
    cx, half_w = (x1 + x2) / 2, w * acfg["torso_width_frac"] / 2
    xa, xb = int(max(0, round(cx - half_w))), int(min(width, round(cx + half_w)))
    ya = int(max(0, round(y1 + acfg["torso_top_frac"] * h)))
    yb = int(min(height, round(y1 + acfg["torso_bottom_frac"] * h)))
    if xb - xa < 2 or yb - ya < 2:
        return None
    return xa, ya, xb, yb


def median_descriptor(hists: Sequence[np.ndarray]) -> np.ndarray:
    """Per-bin median of histograms, renormalised, as a unit square-root histogram (Segment.descriptor)."""
    hist = np.median(np.stack([np.asarray(h, dtype=float) for h in hists]), axis=0)
    total = float(hist.sum())
    return np.sqrt(hist / total) if total > 0 else np.sqrt(np.full_like(hist, 1.0 / hist.size))


def kit_answer(desc: np.ndarray, centres: Dict[str, np.ndarray], radius: float) -> Tuple[Optional[str], dict]:
    """(the kit whose centre is within `radius`, nearest first, or None; distances)."""
    from spana.teams.classifier import hellinger
    d = {k: hellinger(desc, c) for k, c in centres.items()}
    k = min(d, key=d.get)
    return (k if d[k] <= radius else None), d
