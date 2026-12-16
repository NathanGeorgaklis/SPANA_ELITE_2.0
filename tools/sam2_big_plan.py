"""Pure helpers for "SAM 2 on big crowds" (DECISIONS 2026-12-16): review items from the tracks, the per-person start,
the blind answer order and the scorer of Nathan's yes / no answers. No Modal, no torch, no footage.

Items come from the adopted tracks, the detections and the tracker's decisions log of each label-pack window; no
player, clip, frame or colour is written here. Prompts are our own detection boxes. Priors: config/sam2_big_crowds.yaml
(new) and config/sam2_spike.yaml (the SAM 2 priors, reused unchanged).
"""
from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import yaml

from tools.sam2_spike_plan import PERSON, box_iou, load_config as load_spike_config

SCHEMA = "spana.sam2_big_config"
NUM = {"seed": (0, None), "max_items": (1, None), "big_people": (2, None), "max_passbys": (0, None),
       "restart_max_gap_s": (0, None), "restart_max_dist_h": (0, None), "addon_end_s": (0, None),
       "crop_edge_px": (0, None), "crop_max_grows": (0, None), "strip_frames": (4, 6), "view_width": (200, None),
       "page_jpeg_quality": (50, 100), "grey_level": (0, 1),
       "replay_ms": (50, 2000)}
COLOURS = ("ink", "paper")
KEYS = {"schema", "schema_version", "spike_config", "app_name", "volume_name", "palette", "followed_bins_s"} | set(NUM) | set(COLOURS)
LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"          # no I / O (look like 1 / 0)
SIZES = (("1", 1, 1), ("2-3", 2, 3), ("4-6", 4, 6), ("7+", 7, 10 ** 9))
YES, NO, CANT = "yes", "no", "cant"


def load_config(path, root=None) -> dict:
    """Fail closed: exact key set, every number in range; the SAM 2 priors come from `spike_config` unchanged and
    are returned under "spike" (the spike's app / volume names are replaced by this task's)."""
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
    pal = cfg["palette"]
    if not isinstance(pal, list) or len(pal) < 2 or not all(_hex(c) for c in pal + [cfg[k] for k in COLOURS]):
        raise SystemExit(f"{path}: palette (2 or more) / ink / paper must be #rrggbb colours")
    fb = cfg["followed_bins_s"]
    if (not isinstance(fb, list) or len(fb) != 2 or not all(isinstance(x, (int, float)) and not isinstance(x, bool)
                                                            for x in fb) or not 0 < fb[0] < fb[1]):
        raise SystemExit(f"{path}: followed_bins_s must be two increasing positive seconds")
    root = Path(root) if root is not None else Path(path).resolve().parents[1]
    spike = load_spike_config(root / cfg["spike_config"])
    cfg["spike"] = {**spike, "app_name": cfg["app_name"], "volume_name": cfg["volume_name"]}
    return cfg


def _hex(c) -> bool:
    return isinstance(c, str) and len(c) == 7 and c[0] == "#" and all(x in "0123456789abcdefABCDEF" for x in c[1:])


def rgb(c: str) -> Tuple[int, int, int]:
    return int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16)


def size_of(n: int) -> str:
    for name, lo, hi in SIZES:
        if lo <= n <= hi:
            return name
    return "0"


def blind_order(item_id: str, seed: int) -> Tuple[str, str]:
    """(source of "Answer 1", source of "Answer 2"): SAM2 / TRACKER, fixed by the seed and the item id."""
    h = int(hashlib.sha256(f"{seed}:{item_id}".encode()).hexdigest(), 16)
    return ("SAM2", "TRACKER") if h % 2 == 0 else ("TRACKER", "SAM2")


# ---------------------------------------------------------------- the window's frames, rows and detections

class Window:
    """One label-pack window: tracks rows, person detections and decisions on the SAM 2 frame grid."""

    def __init__(self, name: str, tracks_doc: dict, dets_doc: dict, decisions: Sequence[dict], first: int, end: int,
                 big: dict):
        self.name = name
        self.fps = float(tracks_doc["video"]["fps"])
        self.W, self.H = int(tracks_doc["video"]["width"]), int(tracks_doc["video"]["height"])
        self.step = max(1, int(round(self.fps / big["spike"]["target_fps"])))
        self.first, self.end = first, end                       # [first, end) in video frames
        self.grid = list(range(first, end, self.step))
        names = list(dets_doc["class_names"])
        det = {f["frame"]: f["detections"] for f in dets_doc["frames"]}
        self.dets = {f: [(k, [float(v) for v in r[:4]]) for k, r in enumerate(det.get(f, []))
                         if names[int(r[5])] in PERSON] for f in range(first, end)}
        self.rows = {fr["frame"]: {r["track_id"]: r for r in fr["tracks"]} for fr in tracks_doc["frames"]
                     if first <= fr["frame"] < end}
        self.decisions = [d for d in decisions if first <= d.get("frame", -1) < end]
        self.big, self.spike = big, big["spike"]

    def observed(self, f: int) -> Dict[str, dict]:
        return {t: r for t, r in self.rows.get(f, {}).items()
                if r["confirmed"] and r["source"] == "OBSERVED" and r["detection_index"] is not None}

    def det_box(self, f: int, k: int) -> List[float]:
        for kk, b in self.dets[f]:
            if kk == k:
                return b
        raise KeyError(f"{self.name}: frame {f} has no person detection {k}")

    def alone(self, f: int, k: int) -> bool:
        """The detection k overlaps no other person detection on frame f."""
        b = self.det_box(f, k)
        return all(box_iou(b, o) <= self.spike["apart_max_iou"] for kk, o in self.dets[f] if kk != k)

    def snap(self, f: int) -> int:
        """The first grid frame at or after f."""
        return self.first + -(-(f - self.first) // self.step) * self.step


# ---------------------------------------------------------------- crowds: overlapping boxes chained in time

def crowd_events(w: Window) -> List[dict]:
    """Groups of observed tracks whose boxes overlap in a chain (any overlap: IoU > apart_max_iou), linked from one
    grid frame to the next by a shared track. Each event: frames, per-track join frame, peak IoU."""
    par: Dict[Tuple[int, str], Tuple[int, str]] = {}

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    peak: Dict[Tuple[int, str], float] = {}
    prev: set = set()
    for f in w.grid:
        obs = sorted(w.observed(f).items())
        inc = set()
        for i, (t, r) in enumerate(obs):
            for u, s in obs[i + 1:]:
                iou = box_iou(r["box"], s["box"])
                if iou > w.spike["apart_max_iou"]:
                    for x in (t, u):
                        par.setdefault((f, x), (f, x))
                        inc.add(x)
                    a, b = find((f, t)), find((f, u))
                    par[a] = b
                    peak[(f, t)] = max(peak.get((f, t), 0.0), iou)
        for t in sorted(inc & prev):
            a, b = find((f, t)), find((f - w.step, t))
            if a != b:
                par[a] = b
        prev = inc
    groups: Dict[Tuple[int, str], list] = defaultdict(list)
    for n in par:
        groups[find(n)].append(n)
    out = []
    for nodes in groups.values():
        join: Dict[str, int] = {}
        for f, t in nodes:
            join[t] = min(join.get(t, f), f)
        out.append({"first": min(f for f, _ in nodes), "last": max(f for f, _ in nodes), "join": join,
                    "frames": sorted({f for f, _ in nodes}),
                    "peak_iou": round(max(peak.get(n, 0.0) for n in nodes), 4)})
    return sorted(out, key=lambda e: (e["first"], sorted(e["join"])))


def person_start(w: Window, track: str, join: int) -> Optional[Tuple[int, int]]:
    """(frame, detection index) of the track's own last grid frame before `join`, at most max_lookback_s earlier
    (and inside the window), where it is confirmed, CERTAIN, OBSERVED and its detection overlaps no other one."""
    look = int(round(w.spike["max_lookback_s"] * w.fps))
    for f in reversed([g for g in w.grid if join - look <= g < join]):
        r = w.observed(f).get(track)
        if r is not None and r["identity"] == "CERTAIN" and w.alone(f, r["detection_index"]):
            return f, r["detection_index"]
    return None


def late_start(w: Window, track: str, join: int, end: int) -> Optional[Tuple[int, int]]:
    """For a track never CERTAIN and alone before the crowd: its first grid frame at or after `join` and before
    `end` where it is OBSERVED and its detection overlaps no other one."""
    for f in [g for g in w.grid if join <= g < end]:
        r = w.observed(f).get(track)
        if r is not None and w.alone(f, r["detection_index"]):
            return f, r["detection_index"]
    return None


def born_in_crowd(w: Window, track: str, event_first: int) -> bool:
    """The tracker spawned the track inside the crowd (a spawn decision in the window at or after the event's first
    frame). A track already there when the window starts, or spawned before the crowd formed, is a person."""
    return any(d["kind"] == "spawn" and d["track_id"] == track and d["frame"] >= event_first for d in w.decisions)


def _persons(w: Window, joins: Dict[str, int], end: int, event_first: int) -> Tuple[List[dict], Dict[str, str]]:
    people, dropped = [], {}
    for t in sorted(joins, key=lambda x: (joins[x], x)):
        j = joins[t]
        born = born_in_crowd(w, t, event_first)
        st, late = (None if born else person_start(w, t, j)), True
        if st is not None:
            late = False
        if st is None:
            st, late = late_start(w, t, j, end), True
        if st is None:
            dropped[t] = "BORN_IN_CROWD_NEVER_ALONE" if born else "NEVER_ALONE"
            continue
        people.append({"track": t, "join": j, "start": st[0], "det": st[1], "box": w.det_box(*st), "late": late,
                       "born_in_crowd": born})
    return people, dropped


def _all_certain(w: Window, tracks: Sequence[str], a: int, b: int) -> bool:
    return all(w.rows[f][t]["identity"] == "CERTAIN" for f in range(a, b + 1) if f in w.rows
               for t in tracks if t in w.rows[f] and w.rows[f][t]["confirmed"])


def crowd_items(w: Window) -> Tuple[List[dict], List[dict]]:
    """(items, left out). An event longer than max_episode_s is cut into consecutive segments of that length; a
    segment's people are the tracks that join it. END = the first grid frame after the event (everyone apart), or
    the segment's cut frame, or the window's last grid frame when the crowd is still there (both flagged "cut")."""
    L = int(round(w.spike["max_episode_s"] * w.fps))
    items, left = [], []
    for ev in crowd_events(w):
        after = ev["last"] + w.step
        k = 0
        while ev["first"] + k * L <= ev["last"]:
            s0 = ev["first"] + k * L
            seg_end = s0 + L
            joins = {t: j for t, j in ev["join"].items() if s0 <= j < seg_end}
            k += 1
            if not joins:
                continue
            end = min(after, seg_end, w.grid[-1])
            cut = "SEGMENT" if end == seg_end < after else "WINDOW_END" if end < after else None
            base = {"window": w.name, "onset": s0, "event_first": ev["first"], "event_last": ev["last"],
                    "segment": k - 1, "tracks": sorted(joins)}
            people, dropped = _persons(w, joins, end, ev["first"])
            kind = "CROWD"
            if (len(people) == 2 and not any(p["late"] for p in people)
                    and _all_certain(w, [p["track"] for p in people], min(p["start"] for p in people), end)):
                kind = "PASS_BY"
            if not people:
                left.append({**base, "reason": "NO_PERSON", "dropped": dropped})
                continue
            items.append({**base, "kind": kind, "end": end, "cut": cut, "people": people, "dropped": dropped,
                          "peak_iou": ev["peak_iou"]})
    return items, left


def addon_items(w: Window, crowd: Sequence[dict]) -> Tuple[List[dict], List[dict]]:
    """Kept ambiguous boxes, settle splits and re-starts on the same spot that are not already inside a crowd item
    (the event's track among the crowd item's tracks, the event frame inside its onset .. END)."""
    events = []
    for d in w.decisions:
        if d["kind"] == "match_kept_ambiguous":
            events.append(("KEPT_AMBIGUOUS_BOX", d["frame"], [d["track_id"], *d.get("hidden_tracks", [])], d))
        elif d["kind"] == "identity_settled_split":
            events.append(("SETTLE_SPLIT", d["frame"], [d["track_id"], *d.get("rivals", [])], d))
    events.extend(restarts(w))
    items, left, seen = [], [], []
    for kind, f, tracks, d in sorted(events, key=lambda e: (e[1], e[0], e[2])):
        inside = any(c["onset"] <= f <= c["end"] and set(tracks) & set(c["tracks"]) for c in crowd)
        base = {"window": w.name, "kind": kind, "onset": w.snap(f), "event": d, "tracks": sorted(set(tracks))}
        if inside:
            left.append({**base, "reason": "INSIDE_A_CROWD_ITEM"})
            continue
        if any(s["kind"] == kind and set(tracks) & set(s["tracks"]) and s["onset"] <= f <= s["end"] for s in seen):
            left.append({**base, "reason": "SAME_EVENT_AGAIN"})
            continue
        end_pad = int(round(w.fps * w.big["addon_end_s"]))
        anchor = d["frame"] if kind != "RESTART" else d["spawn_frame"]
        end = w.snap(anchor + end_pad)
        if end >= w.end:
            left.append({**base, "reason": "RUNS_PAST_WINDOW"})
            seen.append({**base, "end": end})
            continue
        joins = {t: w.snap(f) for t in tracks}
        people, dropped = _persons(w, joins, end, w.snap(f))
        item = {**base, "end": end, "cut": None, "people": people, "dropped": dropped, "peak_iou": None,
                "segment": 0}
        seen.append(item)
        if not people:
            left.append({**base, "reason": "NO_PERSON", "dropped": dropped})
            continue
        items.append(item)
    return items, left


def restarts(w: Window) -> List[tuple]:
    """("RESTART", end frame, [ended track], event): a track ends and a new one is spawned on the same spot soon
    after (restart_max_gap_s, restart_max_dist_h of the ended track's last observed box height)."""
    gap = int(round(w.big["restart_max_gap_s"] * w.fps))
    last_box: Dict[str, Tuple[int, List[float]]] = {}
    for f in sorted(w.rows):
        for t, r in w.rows[f].items():
            if r["source"] == "OBSERVED":
                last_box[t] = (f, r["box"])
    out = []
    ends = [d for d in w.decisions if d["kind"] == "end" and d["track_id"] in last_box]
    spawns = [d for d in w.decisions if d["kind"] == "spawn"]
    for e in ends:
        lf, lb = last_box[e["track_id"]]
        h = lb[3] - lb[1]
        cx, cy = (lb[0] + lb[2]) / 2, (lb[1] + lb[3]) / 2
        for s in spawns:
            if not (lf < s["frame"] <= lf + gap) or s["track_id"] == e["track_id"]:
                continue
            row = w.rows.get(s["frame"], {}).get(s["track_id"])
            if row is None:
                continue
            b = row["box"]
            if ((b[0] + b[2]) / 2 - cx) ** 2 + ((b[1] + b[3]) / 2 - cy) ** 2 <= (w.big["restart_max_dist_h"] * h) ** 2:
                out.append(("RESTART", lf, [e["track_id"]],
                            {"kind": "restart", "frame": lf, "track_id": e["track_id"], "new_track": s["track_id"],
                             "spawn_frame": s["frame"], "end_reason": e.get("reason")}))
                break
    return out


# ---------------------------------------------------------------- selection and the tracker's answer

def select(items: Sequence[dict], big: dict) -> Tuple[List[dict], List[dict]]:
    """(kept, left out with reason): the deepest `max_passbys` pass-bys; then every item with >= big_people people;
    the rest filled up to max_items by a fixed seed. Item ids are given here, in time order."""
    passby = sorted([i for i in items if i["kind"] == "PASS_BY"], key=lambda i: (-i["peak_iou"], i["window"], i["onset"]))
    left = [{**i, "reason": "SHALLOWER_PASS_BY"} for i in passby[int(big["max_passbys"]):]]
    pool = [i for i in items if i["kind"] != "PASS_BY"] + passby[:int(big["max_passbys"])]
    keep = [i for i in pool if len(i["people"]) >= big["big_people"]]
    rest = sorted([i for i in pool if len(i["people"]) < big["big_people"]], key=lambda i: (i["window"], i["onset"], i["kind"], i["tracks"]))
    room = max(0, int(big["max_items"]) - len(keep))
    rng = random.Random(int(big["seed"]))
    chosen = set(rng.sample(range(len(rest)), room)) if room < len(rest) else set(range(len(rest)))
    keep += [r for k, r in enumerate(rest) if k in chosen]
    left += [{**r, "reason": "OVER_THE_CAP"} for k, r in enumerate(rest) if k not in chosen]
    keep.sort(key=lambda i: (i["window"], i["onset"], i["kind"], i["tracks"]))
    for n, i in enumerate(keep):
        i["id"] = f"item_{n:03d}"
        for p, letter in zip(i["people"], LETTERS):
            p["letter"] = letter
    return keep, left


def tracker_answer(w: Window, item: dict) -> Dict[str, Optional[dict]]:
    """Per letter: where the tracker puts the person's track at END (its OBSERVED detection), with the tracker's
    identity state there; None = not placed (the track ended, is hidden or held)."""
    obs = w.observed(item["end"])
    out = {}
    for p in item["people"]:
        r = obs.get(p["track"])
        out[p["letter"]] = None if r is None else {"det": r["detection_index"], "identity": r["identity"]}
    return out


def tracker_causes(w: Window, item: dict) -> Dict[str, Optional[str]]:
    """Per letter, why the tracker places no one at END (None = placed): the track has a row there but is not
    OBSERVED (held / hidden / unconfirmed), or it has no row (ended or gone)."""
    obs, rows = w.observed(item["end"]), w.rows.get(item["end"], {})
    return {p["letter"]: None if p["track"] in obs else "NOT_OBSERVED_AT_END" if p["track"] in rows
            else "TRACK_ENDED" for p in item["people"]}


# SAM 2's abstain reasons (tools/sam2_spike_plan.check), grouped as in Nathan's list of 2026-12-16
CAUSE = {"NO_FORWARD_BOX": "EMPTY_MASK_OR_NO_BOX", "NO_BACKWARD_BOX": "EMPTY_MASK_OR_NO_BOX",
         "FORWARD_NOT_CLEAR": "NO_CLEAR_BOX", "BACKWARD_NOT_CLEAR": "NO_CLEAR_BOX",
         "FORWARD_SHARED_BOX": "TWO_OUTLINES_ONE_BOX", "BACKWARD_SHARED_BOX": "TWO_OUTLINES_ONE_BOX",
         "BACKWARD_DISAGREES": "FORWARD_BACKWARD_DISAGREE"}


def sam2_answer(item: dict, job: dict, result: Optional[dict], big: dict) -> Tuple[Dict[str, Optional[dict]], dict]:
    """(answer, causes). Answer per letter: {"det": END detection index} where the check is CONFIDENT, else None.
    Causes per letter: the check's reason and its group (None when placed), whether the crop ended at its limit
    (grown max_grows times and still touched), and the late-start flag. A failed job: cause JOB_ERROR."""
    from tools.sam2_spike_plan import check
    late = {p["letter"]: bool(p["late"]) for p in item["people"]}
    if result is None or "error" in result:
        return ({L: None for L in late},
                {L: {"reason": "JOB_ERROR", "cause": "JOB_ERROR", "crop_at_limit": False, "late": late[L]} for L in late})
    at = result.get("attempts", [])
    at_limit = len(at) == int(big["crop_max_grows"]) + 1 and bool(at[-1]["touched"])
    own = {p["letter"]: p["own_start_index"] for p in item["people"]}
    checked = check(result["forward"], result["backward"], own, big["spike"])
    ans, causes = {}, {}
    for L in late:
        c = checked[L]
        ans[L] = {"det": job["end_dets"][c["forward"]]} if c["confident"] else None
        r = c["abstain_reason"]
        causes[L] = {"reason": r, "cause": None if r is None else CAUSE[r], "crop_at_limit": at_limit, "late": late[L]}
    return ans, causes


def stop1_pick(items: Sequence[dict], seed: int) -> List[str]:
    """STOP 1: three item ids by the seed, one each of 7+, 4-6 and 2-3 people where they exist."""
    rng = random.Random(int(seed))
    out = []
    for size in ("7+", "4-6", "2-3"):
        ids = sorted(i["id"] for i in items if size_of(len(i["people"])) == size)
        if ids:
            out.append(rng.choice(ids))
    return out


def video_job(w: Window, item: dict, video: str, big: dict, keep_masks: bool = False) -> dict:
    """The Modal job: grid frames from the earliest start to END (video frames of `video`, which starts at the
    window's first frame), one object per letter prompted at its own start, every person detection as candidate."""
    first = min(p["start"] for p in item["people"])
    frames = [g for g in w.grid if first <= g <= item["end"]]
    starts = sorted({p["start"] for p in item["people"]})
    sp = w.spike
    return {"id": item["id"], "video": video, "video_first": w.first, "frames": frames,
            "objects": [{"obj": p["letter"], "start": p["start"], "box": p["box"]} for p in item["people"]],
            "start_cands": {str(s): [b for _k, b in w.dets[s]] for s in starts},
            "end_cands": [b for _k, b in w.dets[item["end"]]], "end_dets": [k for k, _b in w.dets[item["end"]]],
            "pad_h": sp["crop_pad_h"], "edge_px": big["crop_edge_px"], "max_grows": big["crop_max_grows"],
            "W": w.W, "H": w.H, "keep_masks": keep_masks, "jpeg_quality": int(sp["jpeg_quality"])}


def own_start_index(w: Window, p: dict) -> int:
    return [k for k, _b in w.dets[p["start"]]].index(p["det"])


# ---------------------------------------------------------------- Nathan's answers and the score

def answers_of(export: dict, item_ids: Sequence[str]) -> Dict[Tuple[str, int], dict]:
    """(item id, answer 1 / 2) -> {"answer": yes / no / cant / None, "wrong": [letters]} from the page's export."""
    out = {}
    got = {(a["item"], int(a["answer"])): a for a in export.get("answers", [])}
    for i in item_ids:
        for n in (1, 2):
            a = got.get((i, n), {})
            v = a.get("value")
            out[(i, n)] = {"answer": v if v in (YES, NO, CANT) else None, "wrong": sorted(set(a.get("wrong", [])))}
    return out


def judge(drawn: Sequence[str], answer: dict) -> Dict[str, str]:
    """Per drawn letter: right / wrong / cant / unanswered. Yes: every drawn letter right. No: the tapped letters
    wrong, the other drawn ones right (a No without a tapped letter: every drawn letter "no_letter")."""
    v = answer["answer"]
    if v is None:
        return {L: "unanswered" for L in drawn}
    if v == CANT:
        return {L: "cant" for L in drawn}
    if v == YES:
        return {L: "right" for L in drawn}
    wrong = set(answer["wrong"]) & set(drawn)
    if not wrong:
        return {L: "no_letter" for L in drawn}
    return {L: ("wrong" if L in wrong else "right") for L in drawn}


def score(items: Sequence[dict], key: Dict[str, dict], answers: Dict[Tuple[str, int], dict], big: dict) -> dict:
    """Per item and source (SAM2 / TRACKER): people, right, wrong, not placed, can't tell; per person the same with
    the late-start flag and, when not placed, the cause; the bar on the items with >= big_people people ("Can't tell"
    items left out of the bar and counted)."""
    rows, persons = [], []
    for it in items:
        k = key[it["id"]]
        late = {p["letter"]: bool(p["late"]) for p in it["people"]}
        for n, src in ((1, k["answer1"]), (2, k["answer2"])):
            ans = k["answers"][src]
            drawn = [L for L, a in ans.items() if a is not None]
            got = answers[(it["id"], n)]
            j = judge(drawn, got)
            silent = sum(1 for L, v in j.items() if v == "wrong" and src == "TRACKER"
                         and ans[L].get("identity") == "CERTAIN")
            rows.append({"item": it["id"], "source": src, "kind": it["kind"], "people": len(it["people"]),
                         "size": size_of(len(it["people"])), "late": sum(late.values()),
                         "answer": got["answer"],
                         "right": sum(v == "right" for v in j.values()), "wrong": sum(v == "wrong" for v in j.values()),
                         "not_placed": len(ans) - len(drawn), "silent_wrong": silent,
                         "unclear": sum(v in ("cant", "unanswered", "no_letter") for v in j.values())})
            causes = k.get("causes", {}).get(src, {})
            r = rows[-1]
            in_bar = r["people"] >= big["big_people"] and (r["answer"] in (YES, NO)
                                                        or r["right"] + r["wrong"] + r["unclear"] == 0)
            followed = {p["letter"]: p.get("followed_s") for p in it["people"]}
            for L in ans:
                c = causes.get(L)
                c = c if isinstance(c, dict) else {"cause": c}
                persons.append({"item": it["id"], "source": src, "letter": L, "kind": it["kind"],
                                "size": size_of(len(it["people"])), "late": late[L], "answer": got["answer"],
                                "status": j.get(L, "not_placed"),
                                "silent": L in j and j[L] == "wrong" and src == "TRACKER"
                                and ans[L].get("identity") == "CERTAIN",
                                "cause": c.get("cause") if L not in j else None,
                                "reason": c.get("reason") if L not in j else None,
                                "crop_at_limit": bool(c.get("crop_at_limit")) if L not in j else False,
                                "followed_s": followed[L], "followed": followed_bin(followed[L], big),
                                "in_bar": in_bar, "tapped": L in got["wrong"] and got["answer"] == NO})
    return {"rows": rows, "persons": persons, "bar": bar(rows, big), "tables": tables(rows),
            "by_start": by_start(persons), "causes": cause_table(persons),
            "by_followed": by_followed(persons, big),
            "bar_without_short_late": bar_without_short_late(persons, big)}


def followed_bin(sec: Optional[float], big: dict) -> Optional[str]:
    """"<1s" / "1-3s" / ">3s" with the edges of followed_bins_s (a person followed exactly at an edge goes up)."""
    if sec is None:
        return None
    lo, hi = big["followed_bins_s"]
    return f"<{lo:g}s" if sec < lo else f"{lo:g}-{hi:g}s" if sec <= hi else f">{hi:g}s"


def by_followed(persons: Sequence[dict], big: dict) -> dict:
    """Late-start people by followed time, per source, on answers Yes / No (clean-start people as one group beside)."""
    out: Dict[str, dict] = {}
    for src in ("SAM2", "TRACKER"):
        for p in persons:
            if p["source"] != src or p["answer"] not in (YES, NO):
                continue
            g = ("late " + (p["followed"] or "unknown")) if p["late"] else "clean"
            t = out.setdefault(src, {}).setdefault(g, {"people": 0, "right": 0, "wrong": 0, "not_placed": 0,
                                                       "silent_wrong": 0})
            t["people"] += 1
            t["right"] += p["status"] == "right"
            t["wrong"] += p["status"] == "wrong"
            t["not_placed"] += p["status"] == "not_placed"
            t["silent_wrong"] += p["silent"]
    return out


def bar_without_short_late(persons: Sequence[dict], big: dict) -> dict:
    """The bar's numbers on the bar's items without the late-start people followed under followed_bins_s[0]: their
    letters leave the people, right and wrong counts; an item's No counts only when a tapped letter is kept. For
    information beside the committed verdict, which is the one with everyone."""
    lo = big["followed_bins_s"][0]

    def part(src):
        ps = [p for p in persons if p["source"] == src and p["in_bar"]
              and not (p["late"] and p["followed_s"] is not None and p["followed_s"] < lo)]
        nos = {p["item"] for p in ps if p["tapped"] and p["status"] == "wrong"}
        return {"people": len(ps), "right": sum(p["status"] == "right" for p in ps),
                "wrong": sum(p["status"] == "wrong" for p in ps), "answers_no": len(nos),
                "dropped": sum(1 for p in persons if p["source"] == src and p["in_bar"]) - len(ps)}
    s, t = part("SAM2"), part("TRACKER")
    n = s["people"]
    v = ("NO-GO" if n == 0 or s["answers_no"] > 0 or s["right"] * 4 < n else "GO" if s["right"] * 2 >= n
         else "MAYBE")
    return {"SAM2": s, "TRACKER": t, "same_counting_would_read": v}


def by_start(persons: Sequence[dict]) -> dict:
    """People followed from a clean start vs late-start people, per source and crowd size, on answers Yes / No."""
    out: Dict[str, dict] = {}
    for src in ("SAM2", "TRACKER"):
        for size in ("all",) + tuple(n for n, _a, _b in SIZES):
            for start, flag in (("clean", False), ("late", True)):
                ps = [p for p in persons if p["source"] == src and p["late"] == flag and p["answer"] in (YES, NO)
                      and (size == "all" or p["size"] == size)]
                if not ps:
                    continue
                out.setdefault(src, {}).setdefault(size, {})[start] = {
                    "people": len(ps), "right": sum(p["status"] == "right" for p in ps),
                    "wrong": sum(p["status"] == "wrong" for p in ps),
                    "not_placed": sum(p["status"] == "not_placed" for p in ps),
                    "silent_wrong": sum(p["silent"] for p in ps)}
    return out


def cause_table(persons: Sequence[dict]) -> dict:
    """Every person not placed, whatever the answer: cause counts per source and crowd size, with how many of them
    had the crop at its limit and how many were late starts."""
    out: Dict[str, dict] = {}
    for p in persons:
        if p["status"] != "not_placed":
            continue
        for size in ("all", p["size"]):
            t = out.setdefault(p["source"], {}).setdefault(size, {"not_placed": 0, "crop_at_limit": 0, "late": 0,
                                                                  "by_cause": {}})
            t["not_placed"] += 1
            t["crop_at_limit"] += p["crop_at_limit"]
            t["late"] += p["late"]
            t["by_cause"][p["cause"] or "UNKNOWN"] = t["by_cause"].get(p["cause"] or "UNKNOWN", 0) + 1
    return out


def _sum(rows: Sequence[dict]) -> dict:
    keys = ("people", "right", "wrong", "not_placed", "silent_wrong")
    out = {k: sum(r[k] for r in rows) for k in keys}
    out["items"] = len(rows)
    out["items_no"] = sum(r["answer"] == NO for r in rows)
    return out


def tables(rows: Sequence[dict]) -> dict:
    out: Dict[str, dict] = {}
    for by in ("size", "kind"):
        for src in ("SAM2", "TRACKER"):
            groups: Dict[str, list] = defaultdict(list)
            for r in rows:
                if r["source"] == src and r["answer"] in (YES, NO):
                    groups[r[by]].append(r)
            out.setdefault(by, {})[src] = {g: _sum(v) for g, v in sorted(groups.items())}
    out["cant_tell"] = {src: {"items": sum(1 for r in rows if r["source"] == src and r["answer"] == CANT),
                              "unanswered": sum(1 for r in rows if r["source"] == src and r["answer"] is None)}
                        for src in ("SAM2", "TRACKER")}
    return out


def bar(rows: Sequence[dict], big: dict) -> dict:
    """The bar of DECISIONS 2026-12-16 on items with >= big_people people, answered Yes / No (Can't tell left out).
    An item where SAM 2 drew no letter has no answer to judge; its people count, with 0 right."""
    def part(src):
        rs = [r for r in rows if r["source"] == src and r["people"] >= big["big_people"]
              and (r["answer"] in (YES, NO) or (r["right"] + r["wrong"] + r["unclear"] == 0))]
        return {"items": len(rs), "people": sum(r["people"] for r in rs), "right": sum(r["right"] for r in rs),
                "wrong": sum(r["wrong"] for r in rs), "answers_no": sum(r["answer"] == NO for r in rs),
                "unclear_no": sum(r["unclear"] for r in rs if r["answer"] == NO)}
    s, t = part("SAM2"), part("TRACKER")
    n = s["people"]
    if n == 0:
        verdict = "NO-GO"
    elif s["answers_no"] > 0 or s["right"] * 4 < n:
        verdict = "NO-GO"
    elif s["right"] * 2 >= n:
        verdict = "GO"
    else:
        verdict = "MAYBE"
    return {"SAM2": s, "TRACKER": t, "verdict": verdict,
            "note": "MAYBE also covers 'right clearly more often than the tracker without reaching half'; "
                    "the verdict above uses only the counts, the comparison with the tracker is reported beside it"}


# ---------------------------------------------------------------- the DEV check: the 21 two-player episodes again

def dev_per_person(ep: dict, tracks_doc: dict, dets_doc: dict, lab, spike: dict, match, big: dict) -> dict:
    """The recorded DEV episode with a per-person start: each object's own last labelled frame before the onset (at
    most max_lookback_s earlier) where its track is CERTAIN, OBSERVED, attributed to a labelled player and its
    detection overlaps no other person detection. Without such a frame the episode's common START is kept (counted
    as "common_start"). Candidates = every person detection; END and its labels as recorded."""
    from tools.sam2_spike_plan import attribute, person_rows
    fps = float(tracks_doc["video"]["fps"])
    W, H = int(tracks_doc["video"]["width"]), int(tracks_doc["video"]["height"])
    names = list(dets_doc["class_names"])
    det = {f["frame"]: f["detections"] for f in dets_doc["frames"]}
    trk = {fr["frame"]: {r["track_id"]: r for r in fr["tracks"]} for fr in tracks_doc["frames"]}
    look = int(round(spike["max_lookback_s"] * fps))

    def persons(f):
        rows = det.get(f, [])
        return [(k, [float(v) for v in rows[k][:4]]) for k in person_rows(rows, names)]

    def tattr(f):
        obs = [r for r in trk.get(f, {}).values() if r["source"] == "OBSERVED"]
        a = attribute(lab.players.get(f, {}), lab.occluded.get(f, set()), [r["box"] for r in obs],
                      lab.ignore.get(f, []), match)
        return {obs[i]["track_id"]: p for i, p in a.items()}

    def dattr(f):
        ps = persons(f)
        a = attribute(lab.players.get(f, {}), lab.occluded.get(f, set()), [b for _k, b in ps],
                      lab.ignore.get(f, []), match)
        return {i: p for i, p in a.items()}          # index into persons(f)

    objects = []
    for o in ep["objects"]:
        t, got = o["obj"], None
        for f in reversed([x for x in sorted(lab.frames) if ep["onset"] - look <= x < ep["onset"]]):
            r = trk.get(f, {}).get(t)
            if r is None or r["identity"] != "CERTAIN" or r["source"] != "OBSERVED" or r["detection_index"] is None:
                continue
            ps = persons(f)
            ks = [k for k, _b in ps]
            if r["detection_index"] not in ks:
                continue
            i = ks.index(r["detection_index"])
            if any(box_iou(ps[i][1], b) > spike["apart_max_iou"] for j, (_k, b) in enumerate(ps) if j != i):
                continue
            p = tattr(f).get(t)
            if p is None:
                continue
            got = {"obj": t, "player": p, "start": f, "box": ps[i][1], "own_start_index": i, "common_start": False}
            break
        if got is None:
            ps = persons(ep["start"])
            k = trk[ep["start"]][t]["detection_index"]
            i = [kk for kk, _b in ps].index(k)
            got = {"obj": t, "player": o["player"], "start": ep["start"], "box": ps[i][1], "own_start_index": i,
                   "common_start": True}
        objects.append(got)
    first = min(o["start"] for o in objects)
    step = max(1, int(round(fps / spike["target_fps"])))
    frames = sorted(set(range(first, ep["end"], step)) | {o["start"] for o in objects} | {ep["end"]})
    endp = dattr(ep["end"])
    return {"id": ep["id"], "clip": ep["clip"], "type": ep["type"], "onset": ep["onset"], "end": ep["end"],
            "fps": fps, "objects": objects, "frames": frames, "W": W, "H": H,
            "start_cands": {str(s): [b for _k, b in persons(s)] for s in sorted({o["start"] for o in objects})},
            "end_cands": [b for _k, b in persons(ep["end"])], "end_cand_player": {str(i): p for i, p in endp.items()},
            "recorded_start": ep["start"]}


def dev_job(e: dict, video: str, big: dict) -> dict:
    sp = big["spike"]
    return {"id": e["id"], "video": video, "video_first": 0, "frames": e["frames"],
            "objects": [{"obj": o["obj"], "start": o["start"], "box": o["box"]} for o in e["objects"]],
            "start_cands": e["start_cands"], "end_cands": e["end_cands"], "pad_h": sp["crop_pad_h"],
            "edge_px": big["crop_edge_px"], "max_grows": big["crop_max_grows"], "W": e["W"], "H": e["H"],
            "keep_masks": False, "jpeg_quality": int(sp["jpeg_quality"])}


# ---------------------------------------------------------------- the moving crop (used in the Modal container)

def touches(mask, crop: Sequence[int], W: int, H: int, edge: float) -> bool:
    """The mask (crop coordinates) reaches within `edge` px of a crop side that is not the frame border."""
    import numpy as np
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return False
    ys, xs = np.nonzero(m)
    x0, y0, x1, y1 = crop
    w, h = x1 - x0, y1 - y0
    return bool((x0 > 0 and xs.min() < edge) or (y0 > 0 and ys.min() < edge)
                or (x1 < W and xs.max() >= w - edge) or (y1 < H and ys.max() >= h - edge))


def mask_bbox(mask, crop: Sequence[int]) -> List[float]:
    """Frame-coordinate box of a non-empty crop-coordinate mask."""
    import numpy as np
    ys, xs = np.nonzero(np.asarray(mask, dtype=bool))
    return [float(xs.min() + crop[0]), float(ys.min() + crop[1]), float(xs.max() + 1 + crop[0]),
            float(ys.max() + 1 + crop[1])]
