"""Ball path v1: which sightings are the ball, decided afterwards over the whole clip. Never a guessed position.

In: one validated `spana.ball` 1.5.0 document (per-frame `sightings` of every hypothesis, each with `on_grass` and
`player_gap`, + `camera_affine`). Out: `spana.ball_path` 1.7.0 (`spana.artifacts.validate_ball_path`). Pure and deterministic: the document is a
function of the ball document and the `ball_path` config section. Design: records/ball_path_v1_2026-11-23/DESIGN.md
and, for 2b / 2c, records/ball_off_pitch_static_v1_2026-12-03/DESIGN.md and
records/ball_spare_ball_v1_2026-12-03/DESIGN.md.

1. Stretch: the sightings of one hypothesis, split wherever two consecutive sightings are more than max_hole_s
   apart, a CUT / UNKNOWN camera frame lies between them, or the hypothesis was found again far from where it was
   heading (the sighting's rejoin_d > the ball document's ball_config.reacquire_max_d): what follows a far rejoin
   may be another object and must earn its confidence on its own.
2. Confident stretch: duration (last - first sighting time) >= min_stretch_s AND density (sightings / processed
   frames from first to last) >= min_density. Any other stretch is never a ball answer.
2b. Off the grass AND still (only with ball_path.off_pitch_static): a stretch whose sightings were ALL measured and
   NONE is on the grass mask (`on_grass` of the ball pass), and whose extent is below static_max_extent_d ball
   diameters, is not the ball (`off_pitch_static`): it covers no frame, like a stretch that is not confident. Extent:
   every sighting centre carried through the camera transforms into the picture of the stretch's last sighting, the
   largest distance between two of them, over max(min_diameter_px, the stretch's median sighting diameter). A
   sighting whose grass was not measured blocks the rule; a ball in the air is off the grass but moves; a ball at
   rest on the pitch is on the grass. `on_grass` and `extent_d` are written for every stretch, rule on or off.
2c. Spare ball (only with ball_path.spare_ball): a confident stretch is a spare ball, not the ball (`spare_ball`),
   when (i) it is still: `move_d`, the largest distance between two of its sightings at most still_window_s apart
   (the earlier carried through the camera transforms into the later one's picture) over max(min_diameter_px, its
   median sighting diameter), is below still_max_move_d; (ii) it is not linked, directly or through a chain of
   still confident stretches, to a confident stretch that is not still (`moved` false). Two confident stretches are
   linked when one's last sighting is before the other's first, no CUT / UNKNOWN camera frame lies between, the wait
   is at most link_max_wait_s and the earlier one's last position, carried into the later one's first picture, is
   at most link_max_d diameters away (the larger of the two stretches' diameters as in (i)); (iii) the nearest
   observed player box (`player_gap` of the ball pass) was measured on every sighting and on none is it within
   spare_min_player_gap_d diameters (per sighting, over max(min_diameter_px, its diameter); `player_gap_d` is the
   smallest). A ball that moved and came to rest, a ball at rest that is then played, and a ball at a player's feet
   are kept; an unmeasured player distance blocks the rule. Like 2b it covers no frame. `move_d`, `player_gap_d`
   and `moved` are written for every stretch, rule on or off (a stretch that is not confident has no links).
   HYPOTHESIS LINK (only with ball_path.link_same_hypothesis; records/ball_hypothesis_link_2026-12-06/DESIGN.md): two
   confident stretches of the SAME tracker hypothesis are also linked when one's last sighting is before the
   other's first, no CUT / UNKNOWN camera frame lies between and the wait is at most link_hypothesis_max_wait_s,
   whatever the distance: the tracker kept the identity through its own gates, and a ball at rest that is kicked
   hard is far from where it lay. The far-rejoin split of 1 stays (confidence is still earned alone).
   `hypothesis_link` (confident, and such a partner exists) is written for every stretch, rule on or off.
   MOVING RIVAL (only with ball_path.spare_moving_rival, which needs spare_ball; records/ball_spare_ball_v2_2026-12-06/
   DESIGN.md): a confident stretch that meets (i) and (ii) is also a spare ball, whatever (iii) says and with or
   without player distances, when another confident stretch that is `moved` (and not off_pitch_static) shares at
   least one frame with it (first-to-last frame ranges intersect): one match ball, and of a still thing never seen
   moving and a moving one tracked at the same time, the ball is the moving one. `moving_rival` is written for
   every stretch, rule on or off.
   Below, "confident stretch" means a confident stretch that is neither off_pitch_static nor spare_ball.
3. One ball: frames covered by two or more confident stretches are UNKNOWN / CONFLICT for all of them.
   STILL RIVALS (only with ball_path.still_rivals_silent; records/ball_still_rivals_2026-12-06/DESIGN.md): a
   confident stretch (in the sense above) that is not `moved` and shares at least one frame with another such
   stretch is a still rival (`still_rival`, written for every stretch, rule on or off). With the switch on it
   answers on none of its frames: a frame it alone covers is UNKNOWN / CONFLICT too. Two still balls that cannot be
   told apart do not become distinguishable when one of them is out of sight. It still covers its frames (for
   conflicts with others and for the gap kind).
   STILL JUMP (only with ball_path.still_jump_silent; records/ball_unseen_g2_error_classes_2026-12-07/RECORD.md): a
   confident stretch that is not `moved` is a still jump (`still_jump`, written for every stretch, rule on or off)
   when the confident `moved` stretch (not off_pitch_static) that ended last before it began, with no CUT / UNKNOWN
   camera frame between, ended farther from where it begins than the ball tracker's own speed bound allows in the
   time between (the same bound as an IMPLAUSIBLE gap; distance over the larger of the two stretches' diameters).
   The ball was just seen moving somewhere it cannot have come from, and the new thing never moves: with the switch
   on it answers on none of its frames (UNKNOWN / CONFLICT), exactly like a silent still rival. After a wait long
   enough for the ball to have come there the rule says nothing.
   OUTLIER SIGHTING (only with ball_path.outlier_silent; records/ball_unseen_g2_error_classes_2026-12-07/RECORD.md):
   a sighting of a confident stretch with two sightings of that stretch before it and two after it, the outer ones
   at most outlier_window_s from it, is an outlier when it lies more than outlier_min_d diameters from where the
   two before it point (constant velocity) AND more than that from where the two after it point back, WHILE those
   two predictions are at most outlier_agree_d diameters apart (all five carried through the camera transforms
   into one picture; the stretch's diameter as in 2c). The line through the frames around it did not change, and
   for one frame the hypothesis sat on something else. A kick, a bounce or a stop changes the motion at one
   instant, so the sighting there agrees with one side. With the switch on the frame is UNKNOWN / OUTLIER, never
   a position; the stretch still covers it. `outliers` (how many of its sightings) is written for every stretch,
   rule on or off; a stretch's evidence (move_d, extent_d, links) is not changed by it.
4. Per frame: SEEN (exactly one confident stretch covers the frame and sighted the ball on it; carries the position)
   or UNKNOWN with a reason and no position: HOLE (inside the one covering stretch, not sighted), OUTLIER (sighted,
   but the sighting is an outlier, switch on), CONFLICT, GAP (between two path segments), NO_BALL (before the
   first / after the last path segment).
5. Path segment: a maximal run of frames covered by exactly one confident stretch (the same one) holding at least
   one SEEN frame. Gap: between consecutive segments, from the last SEEN frame of one to the first SEEN frame of the
   next, with a kind (first match): CAMERA_BREAK (a CUT / UNKNOWN camera frame in (from, to]), CONFLICT (a conflict
   frame inside), IMPLAUSIBLE (the from position, carried through the camera transforms, is farther from the to
   position than the ball tracker's own speed bound allows), OPEN (the only kind "left here, arrived there" may be
   read from). A gap's `frames` counts the processed frames strictly between its two ends (with a frame stride > 1
   these are not video frames; `duration_s` is always in seconds).
Note: a run covered by one confident stretch that holds no SEEN frame (possible only between conflict frames) is not
a segment; its frames stay HOLE (inside that stretch, not sighted), wherever the run lies.
"""
from __future__ import annotations

import dataclasses
import math
import statistics
from bisect import bisect_right
from typing import Dict, List, Optional, Sequence, Tuple

from ..config import BallPathConfig

PATH_SCHEMA = ("spana.ball_path", "1.7.0")
BALL_VERSION_NEEDED = "1.5.0"                     # sightings (with on_grass, player_gap) + camera_affine
BALL_CONFIG_KEYS = ("reacquire_max_d", "gate_base_d", "max_speed_d_per_s", "min_diameter_px")   # read from the ball doc
STATES_REASONS = {"SEEN": ("CONFIDENT_STRETCH",), "UNKNOWN": ("HOLE", "OUTLIER", "CONFLICT", "GAP", "NO_BALL")}
GAP_KINDS = ("CAMERA_BREAK", "CONFLICT", "IMPLAUSIBLE", "OPEN")
STRETCH_KEYS = ("stretch", "hypothesis", "first_frame", "last_frame", "sightings", "frames", "duration_s", "density",
                "confident", "on_grass", "extent_d", "off_pitch_static", "move_d", "player_gap_d", "moved", "hypothesis_link", "moving_rival", "still_rival",
                "still_jump", "spare_ball", "outliers")
FRAME_KEYS = ("frame", "t", "state", "reason", "stretch", "center", "diameter", "score")
GAP_KEYS = ("from", "to", "frames", "duration_s", "kind", "distance_d", "allowed_d")
GAP_END_KEYS = ("frame", "t", "center", "diameter", "stretch")
_BREAKS = ("CUT", "UNKNOWN")
_EPS = 1e-9


def _carry(p: Tuple[float, float], affine: Sequence[Sequence[float]]) -> Tuple[float, float]:
    (a, b, c), (d, e, f) = affine
    return a * p[0] + b * p[1] + c, d * p[0] + e * p[1] + f


def _evidence(frames: Sequence[dict], run: Sequence[int], hid: str, min_diameter_px: float,
              window_s: float) -> Tuple[Optional[int], float, float, Optional[float], float]:
    """Of one stretch (the indices `run` of hypothesis `hid`): (sightings on the grass mask, or None when any was
    not measured; extent in ball diameters; largest movement within window_s in ball diameters; smallest player
    distance in ball diameters, or None when any was not measured; the diameter used = max(min_diameter_px, median
    sighting diameter)). Extent: the sighting centres carried into the picture of the last sighting, largest
    distance between two. Movement: the same, over pairs of sightings at most window_s apart."""
    at = set(run)
    pts: List[Tuple[float, float]] = []
    times: List[float] = []
    diameters: List[float] = []
    grass: List[Optional[bool]] = []
    gaps: List[Optional[float]] = []
    move = 0.0
    for k in range(run[0], run[-1] + 1):
        if pts:
            pts = [_carry(p, frames[k]["camera_affine"]) for p in pts]
        if k in at:
            s = next(x for x in frames[k]["sightings"] if x["hypothesis"] == hid)
            c, t = (s["center"][0], s["center"][1]), frames[k]["t"]
            for p, tp in zip(reversed(pts), reversed(times)):
                if t - tp > window_s + _EPS:
                    break
                move = max(move, math.hypot(c[0] - p[0], c[1] - p[1]))
            pts.append(c)
            times.append(t)
            diameters.append(s["diameter"])
            grass.append(s["on_grass"])
            gaps.append(None if s["player_gap"] is None else s["player_gap"] / max(min_diameter_px, s["diameter"]))
    extent = max((math.hypot(p[0] - q[0], p[1] - q[1]) for i, p in enumerate(pts) for q in pts[i + 1:]), default=0.0)
    d = max(min_diameter_px, statistics.median(diameters))
    on = None if any(g is None for g in grass) else sum(grass)
    return on, extent / d, move / d, None if any(g is None for g in gaps) else min(gaps), d


def _mark_moved(frames: Sequence[dict], rows: Sequence[dict], pc: BallPathConfig, broken) -> None:
    """Sets `moved` on every row: not still, or (confident stretches only) linked directly or through still
    confident stretches to a confident stretch that is not still. Also sets `hypothesis_link`."""
    for r in rows:
        r["moved"] = r["_move"] >= pc.still_max_move_d
        r["hypothesis_link"] = False
    conf = [r for r in rows if r["confident"]]
    group = list(range(len(conf)))                 # union-find over linked confident stretches

    def root(i: int) -> int:
        while group[i] != i:
            group[i] = group[group[i]]
            i = group[i]
        return i

    for i, a in enumerate(conf):
        for j, b in enumerate(conf):
            if a["_last"] >= b["_first"] or broken(a["_last"], b["_first"]):
                continue
            wait = frames[b["_first"]]["t"] - frames[a["_last"]]["t"]
            if a["hypothesis"] == b["hypothesis"] and wait <= pc.link_hypothesis_max_wait_s + _EPS:
                a["hypothesis_link"] = b["hypothesis_link"] = True            # evidence, rule on or off
                if pc.link_same_hypothesis:
                    group[root(i)] = root(j)
                    continue
            if wait > pc.link_max_wait_s + _EPS:
                continue
            p = next(tuple(x["center"]) for x in frames[a["_last"]]["sightings"] if x["hypothesis"] == a["hypothesis"])
            for k in range(a["_last"] + 1, b["_first"] + 1):
                p = _carry(p, frames[k]["camera_affine"])
            q = next(x["center"] for x in frames[b["_first"]]["sightings"] if x["hypothesis"] == b["hypothesis"])
            if math.hypot(q[0] - p[0], q[1] - p[1]) / max(a["_d"], b["_d"]) <= pc.link_max_d + _EPS:
                group[root(i)] = root(j)
    moving = {root(i) for i, r in enumerate(conf) if r["moved"]}
    for i, r in enumerate(conf):
        r["moved"] = root(i) in moving


def _mark_still_jump(frames: Sequence[dict], rows: Sequence[dict], broken, gate_base_d: float,
                     max_speed_d_per_s: float) -> None:
    """Sets `still_jump` on every row: confident, not moved, and the confident moved stretch that ended last before
    it began (no camera break between) ended farther away than the ball can travel in the time between."""
    movers = [m for m in rows if m["confident"] and m["moved"] and not m["off_pitch_static"]]
    for r in rows:
        r["still_jump"] = False
        if not r["confident"] or r["moved"]:
            continue
        before = [m for m in movers if m["_last"] < r["_first"] and not broken(m["_last"], r["_first"])]
        if not before:
            continue
        m = max(before, key=lambda m: (m["_last"], m["hypothesis"]))
        p = next(tuple(x["center"]) for x in frames[m["_last"]]["sightings"] if x["hypothesis"] == m["hypothesis"])
        for k in range(m["_last"] + 1, r["_first"] + 1):
            p = _carry(p, frames[k]["camera_affine"])
        q = next(x["center"] for x in frames[r["_first"]]["sightings"] if x["hypothesis"] == r["hypothesis"])
        wait = frames[r["_first"]]["t"] - frames[m["_last"]]["t"]
        r["still_jump"] = math.hypot(q[0] - p[0], q[1] - p[1]) / max(m["_d"], r["_d"]) \
            > gate_base_d + max_speed_d_per_s * wait + _EPS


def _outliers(frames: Sequence[dict], row: dict, pc: BallPathConfig) -> set:
    """Indices of the stretch's outlier sightings (module text, OUTLIER SIGHTING)."""
    idx, hid, out = sorted(row["_seen"]), row["hypothesis"], set()
    for i in range(2, len(idx) - 2):
        five = idx[i - 2:i + 3]
        t = [frames[k]["t"] for k in five]
        if t[2] - t[0] > pc.outlier_window_s + _EPS or t[4] - t[2] > pc.outlier_window_s + _EPS:
            continue
        pts: List[Tuple[float, float]] = []
        for k in range(five[0], five[4] + 1):
            pts = [_carry(p, frames[k]["camera_affine"]) for p in pts]
            if k in five:
                pts.append(tuple(next(x["center"] for x in frames[k]["sightings"] if x["hypothesis"] == hid)))
        (p2, p, c, q, q2) = pts
        a, b = (t[2] - t[1]) / (t[1] - t[0]), (t[3] - t[2]) / (t[4] - t[3])
        e1 = (p[0] + (p[0] - p2[0]) * a, p[1] + (p[1] - p2[1]) * a)              # where the two before it point
        e2 = (q[0] - (q2[0] - q[0]) * b, q[1] - (q2[1] - q[1]) * b)              # where the two after it point back
        off = pc.outlier_min_d * row["_d"] + _EPS
        if math.dist(c, e1) > off and math.dist(c, e2) > off and math.dist(e1, e2) <= pc.outlier_agree_d * row["_d"] + _EPS:
            out.add(idx[i])
    return out


def stretches(frames: Sequence[dict], pc: BallPathConfig, far_rejoin_d: float, min_diameter_px: float,
              gate_base_d: float, max_speed_d_per_s: float) -> List[dict]:
    """Every stretch of the clip (the ball or not), ordered by first frame then hypothesis, ids S000001..."""
    seen_at: Dict[str, List[int]] = {}             # hypothesis -> indices into `frames` where it was sighted
    far: set = set()                               # (hypothesis, index): found again far from its prediction
    for k, fr in enumerate(frames):
        for s in fr["sightings"]:
            seen_at.setdefault(s["hypothesis"], []).append(k)
            if s["rejoin_d"] is not None and s["rejoin_d"] > far_rejoin_d + _EPS:
                far.add((s["hypothesis"], k))
    breaks = [k for k, fr in enumerate(frames) if fr["camera_status"] in _BREAKS]          # sorted

    def broken(a: int, b: int) -> bool:            # a CUT / UNKNOWN camera frame in (a, b]
        return bisect_right(breaks, b) > bisect_right(breaks, a)

    rows = []
    for hid in sorted(seen_at):
        idx, start = seen_at[hid], 0
        for j in range(1, len(idx) + 1):
            split = j == len(idx) or frames[idx[j]]["t"] - frames[idx[j - 1]]["t"] > pc.max_hole_s + _EPS \
                or broken(idx[j - 1], idx[j]) or (hid, idx[j]) in far
            if not split:
                continue
            run = idx[start:j]
            first, last = run[0], run[-1]
            duration = frames[last]["t"] - frames[first]["t"]
            density = len(run) / (last - first + 1)
            on_grass, extent_d, move_d, gap_d, d = _evidence(frames, run, hid, min_diameter_px, pc.still_window_s)
            rows.append({"hypothesis": hid, "first_frame": frames[first]["frame"], "last_frame": frames[last]["frame"],
                         "sightings": len(run), "frames": last - first + 1, "duration_s": round(duration, 6),
                         "density": round(density, 4),
                         "confident": duration >= pc.min_stretch_s - _EPS and density >= pc.min_density - _EPS,
                         "on_grass": on_grass, "extent_d": round(extent_d, 3),
                         "off_pitch_static": pc.off_pitch_static and on_grass == 0
                         and extent_d < pc.static_max_extent_d,
                         "move_d": round(move_d, 3), "player_gap_d": None if gap_d is None else round(gap_d, 3),
                         "_move": move_d, "_gap": gap_d, "_d": d,
                         "_first": first, "_last": last, "_seen": set(run)})
            start = j
    _mark_moved(frames, rows, pc, broken)
    _mark_still_jump(frames, rows, broken, gate_base_d, max_speed_d_per_s)
    movers = [(r["first_frame"], r["last_frame"]) for r in rows
              if r["confident"] and r["moved"] and not r["off_pitch_static"]]
    for r in rows:
        r["moving_rival"] = bool(r["confident"] and not r["moved"]
                                 and any(a <= r["last_frame"] and r["first_frame"] <= b for a, b in movers))
        r["spare_ball"] = bool(pc.spare_ball and r["confident"] and not r["moved"]
                               and ((r["_gap"] is not None and r["_gap"] > pc.spare_min_player_gap_d)
                                    or (pc.spare_moving_rival and r["moving_rival"])))
    still = [r for r in rows if r["confident"] and not r["moved"] and not r["off_pitch_static"] and not r["spare_ball"]]
    for r in rows:
        r["still_rival"] = any(r is a and a["first_frame"] <= b["last_frame"] and b["first_frame"] <= a["last_frame"]
                               for a in still for b in still if a is not b)
    for r in rows:
        r["_outlier"] = _outliers(frames, r, pc) if r["confident"] else set()
        r["outliers"] = len(r["_outlier"])
    rows.sort(key=lambda r: (r["first_frame"], r["hypothesis"]))
    for n, r in enumerate(rows, 1):
        r["stretch"] = f"S{n:06d}"
    return rows


def _gap_end(row: dict) -> dict:
    return {k: row[k] for k in GAP_END_KEYS}


def ball_path(ball_doc: dict, pc: BallPathConfig) -> Tuple[List[dict], List[dict], List[dict]]:
    """(frames, stretches, gaps) of a validated spana.ball 1.5.0 document."""
    if ball_doc.get("schema_version") != BALL_VERSION_NEEDED:
        raise ValueError(f"the ball path needs a spana.ball {BALL_VERSION_NEEDED} document (sightings with on_grass and player_gap, camera_affine)")
    frames = ball_doc["frames"]
    bc = ball_doc["ball_config"]
    missing = [k for k in BALL_CONFIG_KEYS if not isinstance(bc, dict) or not isinstance(bc.get(k), (int, float))]
    if missing:
        raise ValueError(f"the ball document's ball_config lacks {missing}")
    rows = stretches(frames, pc, bc["reacquire_max_d"], bc["min_diameter_px"], bc["gate_base_d"],
                    bc["max_speed_d_per_s"])
    confident = [r for r in rows if r["confident"] and not r["off_pitch_static"] and not r["spare_ball"]]
    cover: List[List[dict]] = [[] for _ in frames]
    for r in confident:
        for k in range(r["_first"], r["_last"] + 1):
            cover[k].append(r)

    def silent(r: dict) -> bool:                   # a still rival / still jump answers nowhere (rule 3, switches on)
        return (pc.still_rivals_silent and r["still_rival"]) or (pc.still_jump_silent and r["still_jump"])

    out: List[dict] = []
    for k, fr in enumerate(frames):
        row = {"frame": fr["frame"], "t": fr["t"], "state": "UNKNOWN", "reason": "NO_BALL", "stretch": None,
               "center": None, "diameter": None, "score": None}
        if len(cover[k]) > 1 or (len(cover[k]) == 1 and silent(cover[k][0])):
            row["reason"] = "CONFLICT"
        elif len(cover[k]) == 1:
            r = cover[k][0]
            row["stretch"], row["reason"] = r["stretch"], "HOLE"
            if pc.outlier_silent and k in r["_outlier"]:
                row["reason"] = "OUTLIER"
            elif k in r["_seen"]:
                s = next(x for x in fr["sightings"] if x["hypothesis"] == r["hypothesis"])
                row.update(state="SEEN", reason="CONFIDENT_STRETCH", center=list(s["center"]),
                           diameter=s["diameter"], score=s["score"])
        out.append(row)

    # path segments: maximal runs covered by exactly one (the same) confident stretch, holding a SEEN frame
    segments: List[Tuple[int, int]] = []           # (first SEEN index, last SEEN index) per segment
    k = 0
    while k < len(out):
        if len(cover[k]) != 1:
            k += 1
            continue
        j = k
        while j + 1 < len(out) and len(cover[j + 1]) == 1 and cover[j + 1][0] is cover[k][0]:
            j += 1
        seen = [i for i in range(k, j + 1) if out[i]["state"] == "SEEN"]
        if seen:
            segments.append((seen[0], seen[-1]))
        k = j + 1

    gaps: List[dict] = []
    for (_, a), (b, _) in zip(segments, segments[1:]):
        for i in range(a + 1, b):
            if out[i]["reason"] == "NO_BALL":
                out[i]["reason"] = "GAP"
        duration = frames[b]["t"] - frames[a]["t"]
        gap = {"from": _gap_end(out[a]), "to": _gap_end(out[b]), "frames": b - a - 1,
               "duration_s": round(duration, 6), "kind": "OPEN", "distance_d": None, "allowed_d": None}
        if any(frames[i]["camera_status"] in _BREAKS for i in range(a + 1, b + 1)):
            gap["kind"] = "CAMERA_BREAK"
        else:
            p = tuple(out[a]["center"])
            for i in range(a + 1, b + 1):
                p = _carry(p, frames[i]["camera_affine"])
            d = max(out[a]["diameter"], out[b]["diameter"], bc["min_diameter_px"])
            dist_d = math.hypot(out[b]["center"][0] - p[0], out[b]["center"][1] - p[1]) / d
            allowed = bc["gate_base_d"] + bc["max_speed_d_per_s"] * duration
            gap["distance_d"], gap["allowed_d"] = round(dist_d, 3), round(allowed, 3)
            if any(out[i]["reason"] == "CONFLICT" for i in range(a + 1, b)):
                gap["kind"] = "CONFLICT"
            elif dist_d > allowed + _EPS:
                gap["kind"] = "IMPLAUSIBLE"
        gaps.append(gap)

    return out, [{k: r[k] for k in STRETCH_KEYS} for r in rows], gaps


def ball_path_document(ball_doc: dict, pc: BallPathConfig, provenance: dict, ball_sha256: str) -> dict:
    frames, rows, gaps = ball_path(ball_doc, pc)
    return {"schema": PATH_SCHEMA[0], "schema_version": PATH_SCHEMA[1], "provenance": provenance,
            "video": ball_doc["video"], "ball_sha256": ball_sha256, "ball_path_config": dataclasses.asdict(pc),
            "frames": frames, "stretches": rows, "gaps": gaps}


def as_ball_answers(path_doc: dict) -> dict:
    """The path in the shape `tools.ball_score` scores: SEEN = an OBSERVED answer, everything else = no answer."""
    return {"video": path_doc["video"],
            "frames": [{"frame": f["frame"], "state": "OBSERVED" if f["state"] == "SEEN" else "LOST",
                        "center": f["center"]} for f in path_doc["frames"]]}


def summary(path_doc: dict) -> dict:
    fr = path_doc["frames"]
    count = lambda key, v: sum(f[key] == v for f in fr)      # noqa: E731
    return {"frames": len(fr), "seen": count("state", "SEEN"),
            **{r.lower(): count("reason", r) for r in STATES_REASONS["UNKNOWN"]},
            "stretches": len(path_doc["stretches"]),
            "confident_stretches": sum(s["confident"] for s in path_doc["stretches"]),
            "off_pitch_static": sum(s["confident"] and s["off_pitch_static"] for s in path_doc["stretches"]),
            "spare_ball": sum(s["spare_ball"] for s in path_doc["stretches"]),
            "still_rivals": sum(s["still_rival"] for s in path_doc["stretches"]),
            "still_jumps": sum(s["still_jump"] for s in path_doc["stretches"]),
            "outlier_sightings": sum(s["outliers"] for s in path_doc["stretches"]),
            "gaps": {k: sum(g["kind"] == k for g in path_doc["gaps"]) for k in GAP_KINDS}}
