"""Ball occlusion inference v2: where the ball most likely is while the path does not see it. A SEPARATE stage.

In: one validated `spana.ball_path` document, the `spana.tracks` document of the same video and (v2) the
`spana.ball` document the path was made from, all read only. Out: `spana.ball_state` 1.1.0
(`spana.artifacts.validate_ball_state`). Pure and deterministic. The ball path, the ball tracker and the detector
are not changed and never read this stage. Design and priors: records/ball_occlusion_inference_2026-12-07/DESIGN.md;
v2 (rules 5 to 7): records/ball_occlusion_anchor_release_2026-12-07/RECORD.md.

States per frame (one row per path frame):
  SEEN               the path's SEEN frame, copied (position = the path's). Nothing else is ever SEEN.
  OCCLUDED_ANCHORED  not seen; inferred at an anchor point of the player who had it. `anchor_track` names him.
  OCCLUDED_FREE      not seen; inferred along its own constant-velocity line.
  LOST               an inference was running and was given up (reason says why). No position.
  UNKNOWN            no inference (reason says why). No position.
An inferred row carries `center`, `radius` (the uncertainty, pixels) and `since_seen_frames`; it is an inference,
never an observation, and no consumer may count it as SEEN.

1. Occlusion: a run of frames the path does not answer SEEN that follows a SEEN frame. It is decided ONCE, at its
   first frame, from the frames BEFORE it only (nothing after the ball vanished is read to PLACE it; rules 5 and 6
   read later frames only to take an inference back):
   evidence = the SEEN frames of the same path stretch at most evidence_window_s before the last SEEN frame, that
   frame included, with no CUT / UNKNOWN camera frame among them. Fewer than min_evidence_frames: UNKNOWN /
   NO_HISTORY. The first unseen frame is a path CONFLICT: UNKNOWN / PATH_CONFLICT.
2. Players at the last SEEN frame: the confirmed tracks that are not LOST. A player is CLOSE when the ball centre is
   at most anchor_max_gap_h of his box height from his box (0 inside it).
   - Two or more close players whose distances differ by at most anchor_margin_h (each over its own box height):
     UNKNOWN / PLAYERS_EQUALLY_CLOSE. No player is picked.
   - Otherwise the nearest close player, if any, is the candidate. Ball and player velocity over the evidence
     (first to last evidence frame, camera motion removed; the player by the bottom centre of his box; he must be
     tracked on both frames, else UNKNOWN / NO_PLAYER_HISTORY). When they differ by at most
     anchor_max_rel_speed_h_per_s box heights a second: ANCHORED to him. The anchor point is on his box's vertical
     centre line, anchor_feet_y_h of the box height above its bottom (AT_FEET), or anchor_upper_y_h above it when
     the ball was last seen more than anchor_high_min_h above the bottom (HIGH_ON_PLAYER). Radius =
     (anchored_radius0_h + anchored_growth_h_per_s x seconds unseen) x his current box height.
   - No close player, or the candidate moves differently: FREE (BALL_ALONE / LEAVING_PLAYER). Position = last SEEN
     position + ball velocity x seconds unseen, carried through the camera transforms. Radius = (free_radius0_d +
     free_growth_d_per_s x seconds unseen) x the last SEEN diameter.
3. Given up (LOST, until the next SEEN frame): MAX_DURATION (unseen longer than anchored_max_s / free_max_s),
   MAX_RADIUS (radius above anchored_max_radius_h box heights / free_max_radius_d diameters), ANCHOR_LOST (the
   anchor track is not in the frame, or is LOST), ANCHOR_UNCERTAIN (a new identity doubt began on it: its
   uncertain_episodes rose), CAMERA_BREAK (a CUT / UNKNOWN camera frame), OUT_OF_PICTURE (rule 7). A path CONFLICT
   frame during an inference ends it as UNKNOWN / PATH_CONFLICT.
4. End of an occlusion = the next SEEN frame. If the inference is still running there (advanced to that frame like
   any other) and the SEEN position is within its radius: REACQUIRED, the two path stretches are the same ball
   (`joined`). Outside it: REACQUISITION_MISS, not joined. If it had been given up before: not joined.
   `wrong_anchor` (ANCHORED only): at the reappearance some player is CLOSE to the ball and the anchor is not one
   of them.
5. Seen elsewhere (v2; ANCHORED and FREE alike). The ball tracker's sightings (`spana.ball` frames, every
   hypothesis, also those the path did not accept) are read while an inference runs. A sighting farther from the
   inferred centre than the radius is CONTRARY. Contrary sightings on release_min_frames frames within
   release_window_s (never one frame alone): the inference ends, LOST / SEEN_ELSEWHERE, and every frame it had
   inferred in this occlusion is WITHDRAWN (LOST / SEEN_ELSEWHERE, no position): when the ball left is not known,
   so no frame since it was last SEEN is asserted. The stage cannot tell which candidate is the ball; it does not
   pick one and does not follow the sightings.
6. Reappeared elsewhere (v2). The ball is SEEN again outside the region (REACQUISITION_MISS): the inference was
   wrong at its end and from an unknown frame on; every frame it inferred is withdrawn (LOST /
   REAPPEARED_ELSEWHERE). The occlusion log keeps the end and counts `withdrawn_frames`.
7. Off the picture (v2). ANCHORED: the anchor point is outside the picture, or within edge_margin_h box heights
   of an edge and nearer to that edge than the anchor point was at the last SEEN frame. FREE: the inferred point
   is outside the picture, or within edge_margin_d diameters of an edge with its velocity pointing out of it.
   Either: LOST / OUT_OF_PICTURE (not withdrawn: the frames before were not contradicted).
8. Short gap (v2). An occlusion whose ball is SEEN again and whose last unseen frame is at most short_gap_s after
   the last SEEN frame is a SHORT GAP (`short_gap` in the log): mostly the detector missing a visible ball for a
   frame or two, not an occlusion. Its inferred frames carry the reason SHORT_GAP; they are placed as before.
With ball_occlusion.enabled false nothing is inferred: every unseen frame is UNKNOWN / DISABLED, no occlusions.
"""
from __future__ import annotations

import dataclasses
import math
from typing import Dict, List, Optional, Sequence, Tuple

from ..config import BallOcclusionConfig

STATE_SCHEMA = ("spana.ball_state", "1.1.0")
STATES_REASONS = {
    "SEEN": ("PATH_SEEN",),
    "OCCLUDED_ANCHORED": ("AT_FEET", "HIGH_ON_PLAYER", "SHORT_GAP"),
    "OCCLUDED_FREE": ("BALL_ALONE", "LEAVING_PLAYER", "SHORT_GAP"),
    "LOST": ("MAX_DURATION", "MAX_RADIUS", "ANCHOR_LOST", "ANCHOR_UNCERTAIN", "CAMERA_BREAK", "OUT_OF_PICTURE",
             "SEEN_ELSEWHERE", "REAPPEARED_ELSEWHERE"),
    "UNKNOWN": ("DISABLED", "NO_BALL_YET", "NO_HISTORY", "NO_PLAYER_HISTORY", "PLAYERS_EQUALLY_CLOSE",
                "PATH_CONFLICT"),
}
INFERRED = ("OCCLUDED_ANCHORED", "OCCLUDED_FREE")
FRAME_KEYS = ("frame", "t", "state", "reason", "center", "radius", "anchor_track", "since_seen_frames", "stretch")
OCCLUSION_KEYS = ("from_frame", "from_stretch", "last_seen_center", "first_frame", "case", "reason", "anchor_track",
                  "inferred_frames", "end", "end_reason", "end_frame", "reappear_frame", "reappear_stretch",
                  "reappear_distance", "reappear_radius", "joined", "wrong_anchor", "short_gap", "withdrawn_frames")
WITHDRAWN = ("SEEN_ELSEWHERE", "REAPPEARED_ELSEWHERE")
CASES = ("ANCHORED", "FREE", "UNKNOWN")
ENDS = ("REACQUIRED", "REACQUISITION_MISS", "LOST", "UNKNOWN", "END_OF_CLIP")
_BREAKS = ("CUT", "UNKNOWN")
_EPS = 1e-9


def _carry(p: Tuple[float, float], affine: Sequence[Sequence[float]]) -> Tuple[float, float]:
    (a, b, c), (d, e, f) = affine
    return a * p[0] + b * p[1] + c, d * p[0] + e * p[1] + f


def _turn(v: Tuple[float, float], affine: Sequence[Sequence[float]]) -> Tuple[float, float]:
    (a, b, _), (d, e, _) = affine
    return a * v[0] + b * v[1], d * v[0] + e * v[1]


def _gap(c: Sequence[float], box: Sequence[float]) -> float:
    """Pixels from a point to a box, 0 inside it."""
    return math.hypot(max(box[0] - c[0], 0.0, c[0] - box[2]), max(box[1] - c[1], 0.0, c[1] - box[3]))


def _players(tframe: dict) -> Dict[str, dict]:
    return {t["track_id"]: t for t in tframe["tracks"] if t["confirmed"] and t["state"] != "LOST"}


def close_players(center: Sequence[float], tframe: dict, oc: BallOcclusionConfig) -> List[Tuple[float, str]]:
    """(distance in box heights, track id) of every player CLOSE to the point, nearest first."""
    out = []
    for tid, t in _players(tframe).items():
        h = t["box"][3] - t["box"][1]
        if h > 0 and _gap(center, t["box"]) / h <= oc.anchor_max_gap_h + _EPS:
            out.append((_gap(center, t["box"]) / h, tid))
    return sorted(out)


def _decide(k0: int, pframes: Sequence[dict], tframes: Sequence[dict], oc: BallOcclusionConfig) -> dict:
    """The case of the occlusion that follows the SEEN frame at index k0, from the frames up to k0 only."""
    last = pframes[k0]
    ev = [k0]
    for k in range(k0 - 1, -1, -1):
        if last["t"] - pframes[k]["t"] > oc.evidence_window_s + _EPS or tframes[k + 1]["camera"]["status"] in _BREAKS:
            break
        if pframes[k]["state"] == "SEEN" and pframes[k]["stretch"] == last["stretch"]:
            ev.append(k)
    if len(ev) < oc.min_evidence_frames:
        return {"case": "UNKNOWN", "reason": "NO_HISTORY"}
    k1 = ev[-1]                                      # the earliest evidence frame
    dt = last["t"] - pframes[k1]["t"]

    def carried(p: Sequence[float]) -> Tuple[float, float]:        # from the picture of k1 into that of k0
        q = (p[0], p[1])
        for k in range(k1 + 1, k0 + 1):
            q = _carry(q, tframes[k]["camera"]["affine"])
        return q

    c0 = (last["center"][0], last["center"][1])
    b1 = carried(pframes[k1]["center"])
    vb = ((c0[0] - b1[0]) / dt, (c0[1] - b1[1]) / dt)
    free = {"case": "FREE", "reason": "BALL_ALONE", "p": c0, "v": vb, "d": last["diameter"]}
    close = close_players(c0, tframes[k0], oc)
    if not close:
        return free
    if len(close) > 1 and close[1][0] - close[0][0] <= oc.anchor_margin_h + _EPS:
        return {"case": "UNKNOWN", "reason": "PLAYERS_EQUALLY_CLOSE"}
    tid = close[0][1]
    now, then = _players(tframes[k0])[tid], _players(tframes[k1]).get(tid)
    if then is None:
        return {"case": "UNKNOWN", "reason": "NO_PLAYER_HISTORY"}
    box = now["box"]
    h = box[3] - box[1]
    f1 = carried(((then["box"][0] + then["box"][2]) / 2, then["box"][3]))
    vp = (((box[0] + box[2]) / 2 - f1[0]) / dt, (box[3] - f1[1]) / dt)
    if math.hypot(vb[0] - vp[0], vb[1] - vp[1]) / h > oc.anchor_max_rel_speed_h_per_s + _EPS:
        return {**free, "reason": "LEAVING_PLAYER"}
    high = (box[3] - c0[1]) / h > oc.anchor_high_min_h + _EPS
    up = oc.anchor_upper_y_h if high else oc.anchor_feet_y_h
    return {"case": "ANCHORED", "reason": "HIGH_ON_PLAYER" if high else "AT_FEET", "track": tid, "up": up,
            "episodes": now["uncertain_episodes"], "at": ((box[0] + box[2]) / 2, box[3] - up * h)}


def _edges(c: Sequence[float], size: Tuple[float, float]) -> Tuple[float, float, float, float]:
    """Pixels from a point to the left, right, top and bottom edge of the picture (negative outside)."""
    return c[0], size[0] - c[0], c[1], size[1] - c[1]


def _step(inf: dict, k: int, k0: int, pframes: Sequence[dict], tframes: Sequence[dict], oc: BallOcclusionConfig,
          size: Tuple[float, float]) -> Tuple[Optional[Tuple[float, float]], Optional[float], Optional[str]]:
    """The running inference advanced to frame index k: (centre, radius, None) or (None, None, why it is given up)."""
    cam = tframes[k]["camera"]
    if cam["status"] in _BREAKS:
        return None, None, "CAMERA_BREAK"
    tau = pframes[k]["t"] - pframes[k0]["t"]
    if inf["case"] == "ANCHORED":
        t = _players(tframes[k]).get(inf["track"])
        if t is None:
            return None, None, "ANCHOR_LOST"
        if t["uncertain_episodes"] > inf["episodes"]:
            return None, None, "ANCHOR_UNCERTAIN"
        if tau > oc.anchored_max_s + _EPS:
            return None, None, "MAX_DURATION"
        r = oc.anchored_radius0_h + oc.anchored_growth_h_per_s * tau
        if r > oc.anchored_max_radius_h + _EPS:
            return None, None, "MAX_RADIUS"
        box = t["box"]
        h = box[3] - box[1]
        c = ((box[0] + box[2]) / 2, box[3] - inf["up"] * h)
        if any(now < 0.0 or (now <= oc.edge_margin_h * h + _EPS and now < then - _EPS)
               for now, then in zip(_edges(c, size), _edges(inf["at"], size))):
            return None, None, "OUT_OF_PICTURE"
        return c, r * h, None
    inf["p"], inf["v"] = _carry(inf["p"], cam["affine"]), _turn(inf["v"], cam["affine"])    # into this picture
    if tau > oc.free_max_s + _EPS:
        return None, None, "MAX_DURATION"
    r = oc.free_radius0_d + oc.free_growth_d_per_s * tau
    if r > oc.free_max_radius_d + _EPS:
        return None, None, "MAX_RADIUS"
    c = (inf["p"][0] + inf["v"][0] * tau, inf["p"][1] + inf["v"][1] * tau)
    outward = (-inf["v"][0], inf["v"][0], -inf["v"][1], inf["v"][1])
    if any(now < 0.0 or (now <= oc.edge_margin_d * inf["d"] + _EPS and out > _EPS)
           for now, out in zip(_edges(c, size), outward)):
        return None, None, "OUT_OF_PICTURE"
    return c, r * inf["d"], None


def _withdraw(rows: List[dict], occ: dict, why: str) -> None:
    """Take back every frame the open occlusion has inferred (rules 5 and 6)."""
    for row in rows:
        row.update(state="LOST", reason=why, center=None, radius=None, anchor_track=None)
    occ["withdrawn_frames"] += len(rows)
    occ["inferred_frames"] = 0
    rows.clear()


def ball_state(path_doc: dict, tracks_doc: dict, oc: BallOcclusionConfig,
               ball_doc: Optional[dict] = None) -> Tuple[List[dict], List[dict]]:
    """(frames, occlusions) of a validated ball path, the validated player tracks of the same video and the ball
    document the path was made from (None: no sightings are read, rule 5 never fires)."""
    pframes, tframes = path_doc["frames"], tracks_doc["frames"]
    bframes = ball_doc["frames"] if ball_doc is not None else None
    if bframes is not None and (ball_doc["video"].get("sha256") != path_doc["video"].get("sha256")
                                or [f["frame"] for f in bframes] != [f["frame"] for f in pframes]):
        raise ValueError("the ball path and the ball document are not of the same video and frames")
    if path_doc["video"].get("sha256") != tracks_doc["video"].get("sha256"):
        raise ValueError("the ball path and the player tracks are of different videos")
    if [f["frame"] for f in pframes] != [f["frame"] for f in tframes]:
        raise ValueError("the ball path and the player tracks do not cover the same frames")
    size = (float(path_doc["video"]["width"]), float(path_doc["video"]["height"]))
    rnd = lambda x: round(x, 2)                                                   # noqa: E731
    out: List[dict] = []
    occs: List[dict] = []
    idle = ("UNKNOWN", "NO_BALL_YET")              # the state of an unseen frame while no inference runs
    inf: Optional[dict] = None                     # the running inference
    occ: Optional[dict] = None                     # the open occlusion
    live: List[dict] = []                          # its rows that carry an inferred position
    contrary: List[float] = []                     # times of its frames with a contrary sighting (rule 5)
    k0 = -1
    for k, pf in enumerate(pframes):
        row = {"frame": pf["frame"], "t": pf["t"], "state": None, "reason": None, "center": None, "radius": None,
               "anchor_track": None, "since_seen_frames": None if k0 < 0 else k - k0, "stretch": None}
        if pf["state"] == "SEEN":
            if occ is not None:
                occ.update(reappear_frame=pf["frame"], reappear_stretch=pf["stretch"])
                if inf is not None:
                    c, r, why = _step(inf, k, k0, pframes, tframes, oc, size)
                    if why is None:
                        dist = math.hypot(pf["center"][0] - c[0], pf["center"][1] - c[1])
                        hit = dist <= r + _EPS
                        occ.update(end="REACQUIRED" if hit else "REACQUISITION_MISS", end_reason=None,
                                   end_frame=pf["frame"], reappear_distance=rnd(dist), reappear_radius=rnd(r),
                                   joined=hit)
                        if not hit:
                            _withdraw(live, occ, "REAPPEARED_ELSEWHERE")
                    else:
                        occ.update(end="LOST", end_reason=why, end_frame=pf["frame"])
                if occ["case"] == "ANCHORED":
                    near = [tid for _, tid in close_players(pf["center"], tframes[k], oc)]
                    occ["wrong_anchor"] = bool(near) and occ["anchor_track"] not in near
                if pframes[k - 1]["t"] - pframes[k0]["t"] <= oc.short_gap_s + _EPS:
                    occ["short_gap"] = True
                    for r_ in live:
                        r_["reason"] = "SHORT_GAP"
                occ = inf = None
            row.update(state="SEEN", reason="PATH_SEEN", center=list(pf["center"]), since_seen_frames=0,
                       stretch=pf["stretch"])
            k0 = k
            out.append(row)
            continue
        if not oc.enabled:
            row.update(state="UNKNOWN", reason="DISABLED")
            out.append(row)
            continue
        if k0 == k - 1 and k0 >= 0:                # the ball has just vanished: decide once
            dec = {"case": "UNKNOWN", "reason": "PATH_CONFLICT"} if pf["reason"] == "CONFLICT" \
                else _decide(k0, pframes, tframes, oc)
            occ = {"from_frame": pframes[k0]["frame"], "from_stretch": pframes[k0]["stretch"],
                   "last_seen_center": list(pframes[k0]["center"]), "first_frame": pf["frame"], "case": dec["case"],
                   "reason": dec["reason"], "anchor_track": dec.get("track"), "inferred_frames": 0, "end": None,
                   "end_reason": None, "end_frame": None, "reappear_frame": None, "reappear_stretch": None,
                   "reappear_distance": None, "reappear_radius": None, "joined": False, "wrong_anchor": None,
                   "short_gap": False, "withdrawn_frames": 0}
            occs.append(occ)
            live, contrary = [], []
            if dec["case"] == "UNKNOWN":
                inf, idle = None, ("UNKNOWN", dec["reason"])
                occ.update(end="UNKNOWN", end_reason=dec["reason"], end_frame=pf["frame"])
            else:
                inf = dec
        if inf is not None:
            if pf["reason"] == "CONFLICT":
                c, r, why, idle = None, None, "PATH_CONFLICT", ("UNKNOWN", "PATH_CONFLICT")
            else:
                c, r, why = _step(inf, k, k0, pframes, tframes, oc, size)
                if why is None and bframes is not None and any(
                        math.hypot(s["center"][0] - c[0], s["center"][1] - c[1]) > r + _EPS
                        for s in bframes[k]["sightings"]):
                    contrary.append(pf["t"])
                    if sum(pf["t"] - t <= oc.release_window_s + _EPS for t in contrary) >= oc.release_min_frames:
                        why = "SEEN_ELSEWHERE"
                        _withdraw(live, occ, why)
                idle = ("LOST", why)
            if why is None:
                row.update(state="OCCLUDED_" + inf["case"], reason=inf["reason"], center=[rnd(c[0]), rnd(c[1])],
                           radius=rnd(r), anchor_track=inf.get("track"))
                occ["inferred_frames"] += 1
                live.append(row)
                out.append(row)
                continue
            occ.update(end=idle[0], end_reason=why, end_frame=pf["frame"])
            inf = None
        row.update(state=idle[0], reason=idle[1])
        out.append(row)
    if occ is not None and occ["end"] is None:
        occ.update(end="END_OF_CLIP", end_frame=pframes[-1]["frame"])
    return out, occs


def ball_state_document(path_doc: dict, tracks_doc: dict, oc: BallOcclusionConfig, provenance: dict,
                        path_sha256: str, tracks_sha256: str, ball_doc: Optional[dict] = None,
                        ball_sha256: Optional[str] = None) -> dict:
    frames, occs = ball_state(path_doc, tracks_doc, oc, ball_doc)
    return {"schema": STATE_SCHEMA[0], "schema_version": STATE_SCHEMA[1], "provenance": provenance,
            "video": path_doc["video"], "ball_path_sha256": path_sha256, "tracks_sha256": tracks_sha256,
            "ball_sha256": ball_sha256,
            "ball_occlusion_config": dataclasses.asdict(oc), "frames": frames, "occlusions": occs}


def summary(doc: dict) -> dict:
    fr, oc = doc["frames"], doc["occlusions"]
    return {"frames": len(fr), **{s.lower(): sum(f["state"] == s for f in fr) for s in STATES_REASONS},
            "occlusions": len(oc), "cases": {c: sum(o["case"] == c for o in oc) for c in CASES},
            "ends": {e: sum(o["end"] == e for o in oc) for e in ENDS},
            "wrong_anchor": sum(o["wrong_anchor"] is True for o in oc),
            "short_gaps": sum(o["short_gap"] for o in oc),
            "withdrawn_frames": sum(o["withdrawn_frames"] for o in oc)}
