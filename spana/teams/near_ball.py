"""Team answers near the ball (spana.teams 1.15.0, `team.near_ball_answers`; DECISIONS 2026-12-17,
records/team_near_ball_2026-12-17).

The target's events are judged by who touches the ball next, so the boxes that matter are the ones near the ball. On
every SEEN frame of the clip's ball path (read only), the `near_ball_nearest_n` OBSERVED track boxes nearest the ball
centre are tried when their segment answer on that frame is UNKNOWN and their track has no role answer anywhere. The
box is followed frame to frame by box overlap alone (the one person detection of the next frame with IoU >=
`near_ball_link_min_iou`; none or two ends the chain), ignoring the track's identity state, over +/- `near_ball_window_s`.
Every `sample_every_s` (camera OK / FIRST, detection not truncated) the box gives the clean torso reading when no other
detection overlaps it above `appearance.clean_max_iou`, else the partial reading of the uncovered band (as the team
layer reads partial evidence). Votes are against today's fitted centres. X = the vote of the voting frame nearest the
SEEN frame; each direction is cut at the first vote for the other team; the answer is X when at least `min_votes`
frames vote X and their per-bin median lies within `outlier_distance` of X's centre.

The answer is stored per box and frame beside the segment answers (top-level `near_ball`), never replacing them,
never a role, never in the model fit, never context for keeper votes or keeper sides. Without a FITTED model, without
a ball path or with the switch off there is none.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ..appearance import torso_descriptor, torso_descriptor_visible
from ..config import AppearanceConfig, TeamConfig, frames_for
from ..geometry import iou_matrix
from ..records import TeamLabel
from .classifier import _vote, hellinger

REASON = "NEAR_BALL_KIT_VOTE"
ROLES = (TeamLabel.GK_A.value, TeamLabel.GK_B.value, TeamLabel.REFEREE_OTHER.value, TeamLabel.GOALKEEPER.value,
         TeamLabel.REFEREE.value)
OK_CAMERA = ("OK", "FIRST")
PERSON = ("player", "goalkeeper", "referee")


def dist_h(ball: Sequence[float], box: Sequence[float]) -> float:
    """Distance from the ball centre to the box (0 inside), in the box's heights."""
    cx, cy = ball
    dx = max(box[0] - cx, 0.0, cx - box[2])
    dy = max(box[1] - cy, 0.0, cy - box[3])
    return math.hypot(dx, dy) / max(1e-6, box[3] - box[1])


def _segment_label(segs: Sequence[dict], f: int) -> str:
    for sg in segs:
        if sg["frame"] <= f <= sg["frame_end"]:
            return sg["label"]
    return TeamLabel.UNKNOWN.value


def targets(tracks: dict, path: dict, team_tracks: Sequence[dict], clip: str, tcfg: TeamConfig) -> List[dict]:
    """The boxes tried: {frame, track_id, box, rank} on SEEN frames, UNKNOWN today, on a track with no role answer."""
    segs = {t["track_id"]: t["segments"] for t in team_tracks if t["clip"] == clip}
    role = {tid for tid, ss in segs.items() if any(sg["label"] in ROLES for sg in ss)}
    rows = {fr["frame"]: fr for fr in tracks["frames"]}
    out = []
    for pf in path["frames"]:
        if pf["state"] != "SEEN" or pf["frame"] not in rows:
            continue
        f = pf["frame"]
        obs = sorted(((dist_h(pf["center"], r["box"]), r["track_id"], r) for r in rows[f]["tracks"]
                      if r["source"] == "OBSERVED" and r["detection_index"] is not None), key=lambda x: (x[0], x[1]))
        for rank, (_d, tid, r) in enumerate(obs[:tcfg.near_ball_nearest_n], 1):
            if tid in role or _segment_label(segs.get(tid, ()), f) != TeamLabel.UNKNOWN.value:
                continue
            out.append({"frame": f, "track_id": tid, "box": [float(x) for x in r["box"]], "rank": rank,
                        "detection_index": r["detection_index"]})
    return out


def _persons(rows: Sequence[Sequence[float]], names: Sequence[str]) -> List[int]:
    return [k for k, r in enumerate(rows) if names[int(r[5])] in PERSON]


def chain(start: Sequence[float], f0: int, det: Dict[int, list], names: Sequence[str], fps: float,
          acfg: AppearanceConfig, tcfg: TeamConfig) -> Dict[int, Tuple[int, List[float], bool]]:
    """{frame: (detection row, box, overlapped)} of the box followed by overlap alone from f0, both ways, within
    +/- near_ball_window_s; ends where the next frame has no or two boxes overlapping it enough."""
    w = frames_for(tcfg.near_ball_window_s, fps)
    out: Dict[int, Tuple[int, List[float], bool]] = {}
    for direction in (1, -1):
        box, f = list(start), f0
        while abs(f - f0) <= w:
            rows = det.get(f, [])
            ks = _persons(rows, names)
            if not ks:
                break
            bs = np.asarray([rows[k][:4] for k in ks], dtype=float)
            ious = iou_matrix(np.asarray([box], dtype=float), bs)[0]
            hit = [j for j in range(len(ks)) if ious[j] >= tcfg.near_ball_link_min_iou]
            if len(hit) != 1:
                break
            k = ks[hit[0]]
            others = np.asarray([rows[x][:4] for x in range(len(rows)) if x != k], dtype=float).reshape(-1, 4)
            ov = float(iou_matrix(bs[hit[0]:hit[0] + 1], others)[0].max()) if len(others) else 0.0
            out[f] = (k, [float(x) for x in rows[k][:4]], ov > acfg.clean_max_iou)
            box = out[f][1]
            f += direction
    return out


def decide(f0: int, readings: Dict[int, np.ndarray], centres, tcfg: TeamConfig) -> Tuple[Optional[str], dict]:
    """(TEAM_A / TEAM_B or None, {votes, distance, why}) from the readings {frame: sqrt histogram} of one chain."""
    votes = {f: _vote(u, centres, tcfg) for f, u in readings.items()}
    voting = sorted((abs(f - f0), f) for f, v in votes.items() if v != "abstain")
    if not voting:
        return None, {"why": "NO_VOTE"}
    x = votes[voting[0][1]]
    keep: List[int] = []
    for direction in (1, -1):
        fs = sorted((f for f in votes if (f - f0) * direction > 0 or (direction == 1 and f == f0)),
                    key=lambda f: abs(f - f0))
        for f in fs:
            if votes[f] not in ("abstain", x):
                break
            if votes[f] == x:
                keep.append(f)
    if len(keep) < tcfg.min_votes:
        return None, {"why": "TOO_FEW_VOTES", "votes": len(keep)}
    med = np.median(np.stack([readings[f] ** 2 for f in keep]), axis=0)
    tot = float(med.sum())
    med = np.sqrt(med / tot) if tot > 0 else med
    d = hellinger(med, centres[0] if x == TeamLabel.TEAM_A.value else centres[1])
    if d > tcfg.outlier_distance:
        return None, {"why": "MEDIAN_OUTSIDE_KIT", "votes": len(keep), "distance": d}
    return x, {"why": REASON, "votes": len(keep), "distance": d}


def near_ball_answers(clip: str, tracks: dict, detections: dict, path: dict, team_tracks: Sequence[dict], centres,
                      frames: Iterable[Tuple[int, np.ndarray]], acfg: AppearanceConfig, tcfg: TeamConfig,
                      decimals: int) -> List[dict]:
    """The near-ball answers of one clip (spana.teams 1.15.0 `near_ball` entries). `frames` yields (frame, BGR image)
    over at least the frames the chains need (others are skipped)."""
    if not tcfg.near_ball_answers or centres is None:
        return []
    if path["video"]["sha256"] != tracks["video"]["sha256"]:
        raise ValueError(f"{clip}: the ball path is of another video")
    fps = float(tracks["video"]["fps"])
    step = frames_for(tcfg.sample_every_s, fps)
    names = list(detections["class_names"])
    det = {d["frame"]: d["detections"] for d in detections["frames"]}
    cams = {fr["frame"]: fr["camera"]["status"] for fr in tracks["frames"]}
    tried = targets(tracks, path, team_tracks, clip, tcfg)
    need: Dict[int, list] = defaultdict(list)
    for n, t in enumerate(tried):
        for f, (k, b, over) in chain(t["box"], t["frame"], det, names, fps, acfg, tcfg).items():
            if (f - t["frame"]) % step or cams.get(f) not in OK_CAMERA or bool(det[f][k][6]):
                continue
            need[f].append((n, k, b, over))
    reads: Dict[int, Dict[int, np.ndarray]] = defaultdict(dict)
    for fi, img in frames:
        for n, k, b, over in need.get(fi, ()):
            if not over:
                h = torso_descriptor(img, b, acfg)
                if h is not None:
                    reads[n][fi] = np.sqrt(h)
            else:
                v = torso_descriptor_visible(img, b, [x[:4] for j, x in enumerate(det[fi]) if j != k], acfg,
                                             tcfg.partial_min_visible_share, tcfg.partial_min_visible_px)
                if v is not None:
                    reads[n][fi] = np.sqrt(v[0])
    out = []
    for n, t in enumerate(tried):
        x, info = decide(t["frame"], reads[n], centres, tcfg)
        if x is None:
            continue
        out.append({"clip": clip, "frame": t["frame"], "track_id": t["track_id"],
                    "box": [round(v, decimals) for v in t["box"]], "label": x, "reason": REASON, "rank": t["rank"],
                    "votes": info["votes"], "distance": round(float(info["distance"]), decimals)})
    return out


def needed_range(tracks: dict, path: dict, tcfg: TeamConfig) -> Optional[Tuple[int, int]]:
    """First and last frame the chains of one clip can reach (for the second pass over the video), or None."""
    seen = [pf["frame"] for pf in path["frames"] if pf["state"] == "SEEN"]
    if not seen:
        return None
    w = frames_for(tcfg.near_ball_window_s, float(tracks["video"]["fps"]))
    first, last = tracks["frames"][0]["frame"], tracks["frames"][-1]["frame"]
    return max(first, min(seen) - w), min(last, max(seen) + w)
