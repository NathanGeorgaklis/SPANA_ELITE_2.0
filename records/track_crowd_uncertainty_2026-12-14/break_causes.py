"""Part A.1 (read only): why tracks break in crowds and are reborn as AMBIGUOUS_SPAWN, from the tracker's decisions log.

Link (stated before counting):
- An AMBIGUOUS_SPAWN episode = an `identity_uncertain` event with rule AMBIGUOUS_SPAWN for track S at frame fs. Its
  candidates are the `possible_predecessors` of S's `spawn` event (the hidden players the new box may be).
- For each named predecessor p, its BREAK is the start of p's current unobserved gap: the first `unmatched` event of p
  with prior_state ACTIVE at or before fs, with no `match` / `recovery` of p between it and fs.
- The break cause is that event's reason:
    colour veto         GATE_FAILED:appearance_veto alone
    motion/size gate    GATE_FAILED with centre_ok / mahalanobis_ok / height_ok (with or without the veto)
    low score           GATE_FAILED:low_score_iou_ok (alone or with the veto)
    merged / taken      TAKEN_BY_OTHER: its box went to another track (two players in one box); `merged` when that
                        other track logged contested_multi_body on the frame, else `taken`
    detector miss       NO_DETECTION_NEARBY
    ambiguous refusal   REFUSED:match_refused:* (a hidden track explained the box as well)
    other               anything else
- Per spawn, the PRIMARY break = the predecessor gap that started last before fs (the box that just became
  unexplained). The spawn's uncertain frames (rows of S not CERTAIN from fs until the first CERTAIN row or the track's
  end) are attributed to the primary break's cause. Every predecessor break is also counted once (unique (p, gap)).
- The rebirth cause = why no predecessor took the box at fs: the reasons of the predecessors' `recovery_refused` /
  `match_refused` events on fs (RIVAL_TRACK, AMBIGUOUS_DETECTIONS, CONTESTED_NEIGHBOUR, ...), or NONE_LOGGED.

    python records/track_crowd_uncertainty_2026-12-14/break_causes.py OUT.json NAME TRACKS DECISIONS [NAME TRACKS DECISIONS ...]
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict

MOTION = ("centre_ok", "mahalanobis_ok", "height_ok")


def cause(reason: str, frame_events, taker=None) -> str:
    if reason.startswith("GATE_FAILED:"):
        g = reason.split(":", 1)[1].split("+")
        if any(x in MOTION for x in g):
            return "motion/size gate" + (" + colour veto" if "appearance_veto" in g else "")
        if "low_score_iou_ok" in g:
            return "low score"
        if g == ["appearance_veto"]:
            return "colour veto"
        return "other gate"
    if reason == "TAKEN_BY_OTHER":
        return "merged box (contested multi-body)" if taker else "box taken by another track"
    if reason == "NO_DETECTION_NEARBY":
        return "detector miss"
    if reason.startswith("REFUSED:match_refused"):
        return "ambiguous with a hidden track"
    return "other: " + reason


def analyse(tracks_path: str, decisions_path: str) -> dict:
    ev = [json.loads(line) for line in open(decisions_path)]
    by_track = defaultdict(list)
    by_frame = defaultdict(list)
    for e in ev:
        if "track_id" in e:
            by_track[e["track_id"]].append(e)
        by_frame[e["frame"]].append(e)
    multi = {(e["frame"], e["track_id"]) for e in ev if e["kind"] == "contested_multi_body"}
    # which track took a detection on a frame (for TAKEN_BY_OTHER)
    took = {(e["frame"], e["detection"]): e["track_id"] for e in ev if e["kind"] in ("match", "recovery") and "detection" in e}
    tdoc = json.load(open(tracks_path))
    rows = defaultdict(list)       # track -> [(frame, identity)]
    for fr in tdoc["frames"]:
        for r in fr["tracks"]:
            rows[r["track_id"]].append((fr["frame"], r["identity"]))

    def gap_start(p, fs):
        start = None
        for e in by_track[p]:
            if e["frame"] > fs:
                break
            if e["kind"] in ("match", "recovery"):
                start = None
            elif e["kind"] == "unmatched" and start is None:
                start = e
        return start

    def taker_of(e):
        for c in e.get("candidates", []):
            if c.get("taken_by"):
                t = c["taken_by"]
                if (e["frame"], t) in multi:
                    return t
        return None

    spawn_ev = {(e["frame"], e["track_id"]): e for e in ev if e["kind"] == "spawn"}
    breaks = {}
    per_spawn = []
    for e in ev:
        if not (e["kind"] == "identity_uncertain" and e.get("rule") == "AMBIGUOUS_SPAWN"):
            continue
        s, fs = e["track_id"], e["frame"]
        sp = spawn_ev.get((fs, s))
        preds = sp["possible_predecessors"] if sp else e.get("rivals", [])
        unc = 0
        for f, ident in rows[s]:
            if f < fs:
                continue
            if ident == "CERTAIN":
                break
            unc += 1
        found = []
        for p in preds:
            g = gap_start(p, fs)
            if g is None:
                continue
            c = cause(g["reason"], by_frame[g["frame"]], taker_of(g) if g["reason"] == "TAKEN_BY_OTHER" else None)
            breaks[(p, g["frame"])] = c
            found.append((g["frame"], p, c))
        reb = sorted({x["reason"] for x in by_frame[fs] if x.get("track_id") in preds
                      and x["kind"] in ("recovery_refused", "match_refused")}) or ["NONE_LOGGED"]
        primary = max(found)[2] if found else "no predecessor gap found"
        per_spawn.append({"frame": fs, "track": s, "preds": preds, "primary": primary, "uncertain_frames": unc,
                          "rebirth": reb})
    out = {"spawns": len(per_spawn), "uncertain_frames": sum(x["uncertain_frames"] for x in per_spawn)}
    c1, c2, c3, c4 = Counter(), Counter(), Counter(), Counter()
    for x in per_spawn:
        c1[x["primary"]] += 1
        c2[x["primary"]] += x["uncertain_frames"]
        for r in x["rebirth"]:
            c3[r] += 1
            c4[r] += x["uncertain_frames"]
    out["primary_break_spawns"] = dict(c1.most_common())
    out["primary_break_uncertain_frames"] = dict(c2.most_common())
    out["unique_breaks"] = dict(Counter(breaks.values()).most_common())
    out["rebirth_reason_spawns"] = dict(c3.most_common())
    out["rebirth_reason_uncertain_frames"] = dict(c4.most_common())
    out["per_spawn"] = per_spawn
    return out


if __name__ == "__main__":
    a = sys.argv[2:]
    res = {a[i]: analyse(a[i + 1], a[i + 2]) for i in range(0, len(a), 3)}
    json.dump(res, open(sys.argv[1], "w"), indent=1)
    for k, v in res.items():
        print(k, {x: v[x] for x in v if x != "per_spawn"})
