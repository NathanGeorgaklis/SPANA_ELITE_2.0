"""Versioned, validated JSON artifacts passed between layers.

  spana.detections 1.3.0 : per-frame person detections (Pass: detection)
  spana.tracks     2.0.0 : per-frame multi-player tracks (Pass: tracking), consumes a detections artifact
  spana.target     1.0.0 : per-frame state of the user's selected player (Pass: target identity), consumes tracks

Change log:
  1.1.0 detections: + top-level detection_config (tracking refuses detections made under another config).
  1.2.0 detections: + top-level frame_stride (every N-th frame analysed; frames must be a contiguous run).
  1.3.0 detections: + 7th row column multi_body (0/1). 1.2.0 inputs: migrate with tools/refilter_detections.py.
  1.1.0 tracks: + per-track gaps_bridged / last_gap_s; stricter validation (state/source, boxes, camera,
        time, epoch, ended ids). 1.0.0 documents are not accepted.
  2.0.0 tracks: states ACTIVE/OCCLUDED/LOST (TERMINATED via `ended`), + confirmed, confidence, age_frames,
        missed_frames, occluder, recoveries (replaces gaps_bridged), possible_predecessors; + top-level
        `tracklets` summary. Not backward compatible (state vocabulary changed).
  2.1.0 tracks: + per-track identity (CERTAIN / IDENTITY_UNCERTAIN), identity_rivals, uncertain_episodes.
  2.2.0 tracks: + per-track identity_doubt (bool). IDENTITY_UNCERTAIN may now have no rivals: the track continued
        through an appearance disagreement on an exclusive motion link (tracking.appearance_doubt_link).
        CERTAIN <=> no rivals and no doubt. 2.1.0 documents still validate (validate_tracks) with their meaning.
  2.3.0 tracks: + per-track resolved_by (APPEARANCE / REID / null): how the latest uncertainty episode was cleared
        (config reid_resolve). 2.1.0 / 2.2.0 documents still validate with their meaning.
  2.4.0 tracks: resolved_by may be SETTLED and a track may end IDENTITY_SETTLED (tracking.settle_uncertain): an
        uncertain track that stood alone is one player from then on. SETTLED does not say it is who it was thought
        to be before the episode. 2.1.0 - 2.3.0 documents still validate and may not use either value.
  1.0.0 target: selection (track_at_frame 1.0.0), target_config, track_end, frames {frame, t, state, reason,
        track_id, box}. CANDIDATE reserved (refused in 1.0.0).
  2.0.0 target: relinks. CANDIDATE (RELINK_PREDECESSOR) allowed; TARGET may be on a confirmed relinked track;
        every frame names the track it refers to; + confirmations, relinks log, track_ends (replaces track_end),
        target_config + relink_max_gap_s / relink_auto_confirm. 1.0.0 documents keep their 1.0.0 meaning.
  2.1.0 target: user_actions (confirm_candidate, confirm_relink, reject_candidate, track_at_frame re-selection)
        replace confirmations; relinks + rejection; + gaps (stretches without a TARGET answer, for the review
        timeline). 2.0.0 documents keep their 2.0.0 meaning.
  2.2.0 target: + target_config.tap_vouches_doubt; TARGET may carry reason USER_VOUCHED: on an ACTIVE, confirmed
        track uncertain only by an appearance doubt (tracks 2.2.0 identity_doubt, no rivals), tapped by the user
        (selection or re-selection) earlier in the same uncertainty episode. 2.1.0 documents keep their meaning.
  2.11.0 target: + target_config.reentry_after_uncertain. With it, a re-ID offer's lost_frame may be the followed
        track's last TARGET frame (TRACK_OBSERVED) instead of its last observation, when the track was
        IDENTITY_UNCERTAIN from then until it was hidden. 2.0.0 - 2.10.0 documents still validate.
  2.9.0 target: + target_config.resume_after_reid (answer again after an episode the tracker cleared by re-ID,
        tracks 2.3.0 resolved_by REID; config reid_resolve). 2.0.0 - 2.8.0 documents still validate.
  2.8.0 target: + target_config.offer_hold_s (an offer is kept while its track is briefly hidden; CANDIDATE is still
        shown only on frames where the track is ACTIVE, confirmed and CERTAIN). 2.7.0 documents keep their meaning.
  2.7.0 target: exit side. + target_config reentry_exit_edge / reentry_exit_edge_max_frac; + reentry_log
        `exit_excluded` (candidates ruled out because the player left the picture by another side). With the tracks,
        every re-ID offer is re-checked against the exit side (spana.identity.reid.exit_side). 2.6.0 documents keep
        their meaning.
  2.6.0 target: better re-ID signatures (option 2). + target_config reentry_signature ("mean" | "set") /
        reentry_wait_samples / reentry_withdraw. With "set", a reid offer's similarity is the quality-weighted
        best-pair similarity of the crop sets (spana.track_embeddings 1.1.0), the candidate's crops limited to frames
        <= proposed_frame when reentry_wait_samples > 0; an offer may be DROPPED with reason WITHDRAWN.
        2.5.0 documents keep their meaning.
  2.5.0 target: re-entry offers ranked by appearance + position. + top-level reentry_log (the re-entry rule's
        decisions, logged when they change during a loss: offer / abstention reason, appearance, position, combined
        scores, margin, every candidate); + target_config reentry_mutual / reentry_position_weight; reid evidence
        {similarity (appearance), position, combined, position_informative, second_combined, candidates}.
        2.4.0 documents keep their meaning.
  2.4.0 target: re-entry offers by re-ID. + top-level embeddings_sha256 (the spana.track_embeddings document used, or
        null); + target_config reentry_offer / reentry_max_gap_s / reentry_min_similarity / reentry_min_margin; relink
        evidence has a `kind`: "predecessor" {possible_predecessors, candidates} or "reid" {similarity,
        second_similarity, candidates}; CANDIDATE reason REENTRY_REID for a reid offer. 2.3.0 documents keep their
        meaning. A track_embeddings document validates with validate_track_embeddings.
  2.3.0 target: + target_config.resume_after_doubt_resolved (a no-rival doubt episode does not taint the followed
        track). Answers keep the 2.2.0 rules. 2.2.0 documents keep their meaning.
  1.2.0 ball_path: needs a spana.ball 1.5.0 document. + stretch keys move_d (largest movement within
        ball_path.still_window_s, in ball diameters, camera motion removed), player_gap_d (nearest observed player
        box over the stretch's sightings, in ball diameters; null when any was not measured), moved (not still, or
        linked directly / through still confident stretches to a confident stretch that is not still) and spare_ball
        (ball_path.spare_ball: confident, not moved, player distance measured and above
        ball_path.spare_min_player_gap_d). Such a stretch is not the ball: it covers no frame. 1.1.0 is not written
        or accepted any more (re-run `spana.cli ball` and `ball-path`).
  1.3.0 ball_path: + stretch key moving_rival (confident, not moved, and a confident stretch that moved and is not
        off_pitch_static shares a frame with it). With ball_path.spare_moving_rival such a stretch is spare_ball
        whatever its player distance. 1.2.0 is not written or accepted any more (re-run `ball-path`).
  1.4.0 ball_path: + stretch key hypothesis_link (confident, and another confident stretch of the same tracker
        hypothesis starts / ended within ball_path.link_hypothesis_max_wait_s with no camera break between). With
        ball_path.link_same_hypothesis the two are linked for `moved`. 1.3.0 is not written or accepted any more.
  1.5.0 ball_path: + stretch key still_rival (a ball-answer stretch that is not moved and shares a frame with
        another such stretch). With ball_path.still_rivals_silent it answers on none of its frames: a frame it
        alone covers is UNKNOWN / CONFLICT. 1.4.0 is not written or accepted any more (re-run `ball-path`).
  1.6.0 ball_path: + stretch key still_jump (a confident stretch that is not moved and begins farther from where the
        last moved stretch before it ended than the ball's speed bound allows). With ball_path.still_jump_silent it
        answers on none of its frames (UNKNOWN / CONFLICT). 1.5.0 is not written or accepted any more.
  1.7.0 ball_path: + stretch key outliers (how many sightings of a confident stretch lie off the line that the two
        sightings before and the two after agree on) and frame reason UNKNOWN / OUTLIER (such a sighting, with
        ball_path.outlier_silent; names its stretch, no position). 1.6.0 is not written or accepted any more.
  1.0.0 ball_state (2026-12-07): the ball occlusion inference, a separate stage after the ball path (frames SEEN /
        OCCLUDED_ANCHORED / OCCLUDED_FREE / LOST / UNKNOWN, occlusions). SEEN is the path's SEEN and nothing else.
  1.5.0 ball: + sighting key player_gap (pixels from the sighting's centre to the nearest OBSERVED player box of the
        frame, 0 inside one, capped at the picture diagonal = the value with no player box; null: the pass ran
        without --tracks). Evidence for the offline ball path only. 1.4.0 documents keep their meaning.
  1.1.0 ball_path: needs a spana.ball 1.4.0 document. + stretch keys on_grass (sightings on the grass mask, null
        when any was not measured), extent_d (how far it moved, in ball diameters, camera motion removed) and
        off_pitch_static (ball_path.off_pitch_static: every sighting measured off the grass and extent_d below
        ball_path.static_max_extent_d). Such a stretch is not the ball: it covers no frame. 1.0.0 is not written
        or accepted any more (re-run `spana.cli ball` and `ball-path`).
  1.4.0 ball: + sighting key on_grass (true / false: the sighting's centre on the ball pass's grass mask; null:
        not measured) and top-level grass_config (the ball_grass settings used, or null = nothing measured).
        Evidence for the offline ball path only. 1.3.0 documents keep their meaning.
  1.0.0 ball_path: the ball decided offline over a whole spana.ball 1.3.0 document: per-frame SEEN (with the
        sighted position) or UNKNOWN (HOLE / CONFLICT / GAP / NO_BALL, never a position), every stretch with its
        duration / density / confident flag, and gap records from both ends (CAMERA_BREAK / CONFLICT / IMPLAUSIBLE /
        OPEN). Validation with the ball document recomputes everything.
  1.3.0 ball: + per-frame sightings (every hypothesis observed on the frame: hypothesis, center, diameter,
        score, rejoin_d = how far from its prediction it was found again after an unseen frame, else null;
        confirmed or not, selected or not) and camera_affine (the ball pass's inter-frame transform, identity
        unless the camera is OK), for the offline ball path (spana.ball_path). Earlier documents keep their meaning.
  1.2.0 ball: + top-level tracks_sha256 (the player tracks given to the ball pass for player-aware
        re-acquisition, or null). 1.0.0 / 1.1.0 documents keep their meaning.
  1.1.0 ball: + LOST reason SPARSE_OBSERVATIONS (the only candidate ball is observed on fewer than
        ball.min_seen_share of its recent frames); ball_config gains min_seen_share / seen_share_window_s. 1.0.0
        documents keep their meaning.
  1.0.0 ball: per-frame ball answer (OBSERVED / PREDICTED / LOST / AMBIGUOUS + reason, selected hypothesis, centre,
        diameter, confidence, contested, candidate counts) + hypotheses summary; consumes a ball-view detections
        artifact (model.ball_view, detection_config = the ball config section).

Any change to keys, types, units or meaning increments the version. Writers are atomic and never overwrite.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .config import OutputConfig
from .records import (CameraStatus, Detection, EndReason, FrameTracks, IdentityState, PositionSource, TargetReason,
                      TargetState, TrackletSummary, TrackState)

DETECTIONS_SCHEMA = ("spana.detections", "1.4.0")   # 1.4.0: class_names (class_id indexes it)
TRACKS_SCHEMA = ("spana.tracks", "2.5.0")   # 2.1.0 - 2.4.0 documents still validate (validate_tracks)
TRACKS_ACCEPTED = ("2.1.0", "2.2.0", "2.3.0", "2.4.0", "2.5.0")
TARGET_SCHEMA = ("spana.target", "2.14.0")   # 1.0.0 and 2.0.0 - 2.8.0 still validate


class ArtifactError(ValueError):
    pass


def canonical_bytes(doc: Any) -> bytes:
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha256_doc(doc: Any) -> str:
    return hashlib.sha256(canonical_bytes(doc)).hexdigest()


def _publish(path: Path, data: bytes) -> str:
    """Write bytes to a unique temp file, then hard-link it into place: atomic and never overwrites."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError:
            raise ArtifactError(f"refusing to overwrite {path}") from None
    finally:
        os.unlink(tmp)
    return hashlib.sha256(data).hexdigest()


def refuse_existing(*paths: str | Path) -> None:
    existing = [str(p) for p in paths if Path(p).exists()]
    if existing:
        raise ArtifactError(f"refusing to overwrite {existing}")


def write_json_atomic(path: str | Path, doc: Any) -> str:
    """Write canonical JSON; refuse to overwrite. Returns the sha256 of the written bytes."""
    return _publish(Path(path), canonical_bytes(doc))


def write_jsonl_atomic(path: str | Path, rows: Iterable[dict]) -> str:
    data = b"".join(json.dumps(r, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"
                    for r in rows)
    return _publish(Path(path), data)


def read_json(path: str | Path) -> dict:
    with open(path, "rb") as fh:
        return json.loads(fh.read())


# ----------------------------------------------------------------------------- detections
def detection_frame(frame: int, t: float, dets: Sequence[Detection], oc: OutputConfig) -> dict:
    return {"frame": frame, "t": round(t, 6),
            "detections": [[*(round(v, oc.box_decimals) for v in d.box), round(d.score, oc.score_decimals),
                            d.class_id, int(d.multi_body)] for d in dets]}


def detections_from_frame(fr: dict) -> List[Detection]:
    return [Detection((float(r[0]), float(r[1]), float(r[2]), float(r[3])), float(r[4]), int(r[5]), bool(r[6]))
            for r in fr["detections"]]


def validate_detections(doc: Any) -> None:
    _header(doc, DETECTIONS_SCHEMA, ("schema", "schema_version", "provenance", "video", "model", "class_names",
                                     "detection_config", "frame_stride", "frames"))
    names = doc["class_names"]
    if not (isinstance(names, list) and names and all(isinstance(n, str) and n for n in names)
            and len(set(names)) == len(names)):
        raise ArtifactError("class_names must be a non-empty list of distinct names")
    if not (isinstance(doc["frame_stride"], int) and doc["frame_stride"] >= 1):
        raise ArtifactError("bad frame_stride")
    if not doc["frames"]:
        raise ArtifactError("detections artifact has no frames")
    prev = -1
    for fr in doc["frames"]:
        _keys(fr, ("frame", "t", "detections"), "frame")
        prev = _frame_order(fr, prev)
        for r in fr["detections"]:
            if not (isinstance(r, list) and len(r) == 7 and all(_num(v) for v in r[:5]) and isinstance(r[5], int)
                    and r[6] in (0, 1) and not isinstance(r[6], bool)):
                raise ArtifactError(f"frame {fr['frame']}: bad detection row {r!r}")
            if not (r[2] > r[0] and r[3] > r[1] and 0.0 <= r[4] <= 1.0):
                raise ArtifactError(f"frame {fr['frame']}: invalid box/score {r!r}")
            if not 0 <= r[5] < len(names):
                raise ArtifactError(f"frame {fr['frame']}: class_id {r[5]} has no entry in class_names")


# ----------------------------------------------------------------------------- tracks
def tracks_frame(ft: FrameTracks, oc: OutputConfig) -> dict:
    cam = ft.camera
    return {
        "frame": ft.frame_index, "t": round(ft.time_s, 6),
        "camera": {"status": cam.status.value, "affine": [list(r) for r in cam.affine], "inliers": cam.inliers,
                   "hist_distance": None if cam.hist_distance is None else round(cam.hist_distance, 6)},
        "tracks": [{
            "track_id": o.track_id, "state": o.state.value, "confirmed": o.confirmed, "source": o.source.value,
            "box": [round(v, oc.box_decimals) for v in o.box], "detection_index": o.detection_index,
            "detection_score": None if o.detection_score is None else round(o.detection_score, oc.score_decimals),
            "confidence": round(o.confidence, oc.score_decimals), "contested": o.contested,
            "age_frames": o.age_frames, "missed_frames": o.missed_frames,
            "time_since_observed_s": o.time_since_observed_s, "observed_frames": o.observed_frames,
            "epoch": o.epoch, "occluder": o.occluder,
            "max_overlap_iou": round(o.max_overlap_iou, oc.score_decimals),
            "overlap_with": o.overlap_with if round(o.max_overlap_iou, oc.score_decimals) > 0 else None,
            "recoveries": o.recoveries, "last_gap_s": o.last_gap_s,
            "possible_predecessors": list(o.possible_predecessors),
            "identity": o.identity.value, "identity_rivals": list(o.identity_rivals),
            "uncertain_episodes": o.uncertain_episodes, "identity_doubt": o.identity_doubt,
            "resolved_by": o.resolved_by,
        } for o in ft.tracks],
        "ended": [[tid, r.value] for tid, r in ft.ended],
    }


def tracklet_rows(summaries: Iterable[TrackletSummary]) -> List[dict]:
    return [{**s.__dict__, "possible_predecessors": list(s.possible_predecessors)} for s in summaries]


_IDENTITY = {v.value for v in IdentityState}
_TRACK_KEYS = ("track_id", "state", "confirmed", "source", "box", "detection_index", "detection_score",
               "confidence", "contested", "age_frames", "missed_frames", "time_since_observed_s",
               "observed_frames", "epoch", "occluder", "max_overlap_iou", "overlap_with", "recoveries",
               "last_gap_s", "possible_predecessors", "identity", "identity_rivals",
               "uncertain_episodes")
_RESOLVED_BY = (None, "APPEARANCE", "REID", "SETTLED")   # SETTLED: tracks 2.4.0 only
_TRACKLET_KEYS = ("track_id", "epoch", "first_frame", "last_frame", "last_observed_frame", "observed_frames",
                  "confirmed", "end_reason", "recoveries", "possible_predecessors")
_CAMERA_KEYS = ("status", "affine", "inliers", "hist_distance")
_SOURCES_FOR_STATE = {TrackState.ACTIVE.value: {PositionSource.OBSERVED.value},
                      TrackState.OCCLUDED.value: {PositionSource.PREDICTED.value, PositionSource.HELD.value},
                      TrackState.LOST.value: {PositionSource.PREDICTED.value, PositionSource.HELD.value}}


def validate_tracks(doc: Any, detections: Optional[dict] = None) -> None:
    """Structural and temporal validation. With the source `detections` artifact, every observation is also
    checked against the detection it claims (index in range, same box and score)."""
    version = doc.get("schema_version") if isinstance(doc, dict) else None
    _header(doc, (TRACKS_SCHEMA[0], version if version in TRACKS_ACCEPTED else TRACKS_SCHEMA[1]),
            ("schema", "schema_version", "provenance", "video", "detections_sha256", "frames", "tracklets"))
    track_keys = _TRACK_KEYS + (("identity_doubt",) if version != "2.1.0" else ()) + \
        (("resolved_by",) if version not in ("2.1.0", "2.2.0") else ())
    det_rows = None
    if detections is not None:
        if sha256_doc(detections) != doc["detections_sha256"]:
            raise ArtifactError("detections artifact does not match detections_sha256")
        det_rows = {fr["frame"]: fr["detections"] for fr in detections["frames"]}
    if not doc["frames"]:
        raise ArtifactError("tracks artifact has no frames")
    cams = {s.value for s in CameraStatus}
    v24 = version in ("2.4.0", "2.5.0")
    reasons = {r.value for r in EndReason} - (set() if v24 else {EndReason.IDENTITY_SETTLED.value})
    prev, prev_t, prev_epoch = -1, -math.inf, 0
    seen: Dict[str, int] = {}       # track id -> epoch
    live_prev: set = set()
    ended_ids: set = set()
    last: Dict[str, dict] = {}      # track id -> its record on the previous frame it was live
    for n, fr in enumerate(doc["frames"]):
        _keys(fr, ("frame", "t", "camera", "tracks", "ended"), "frame")
        prev = _frame_order(fr, prev)
        where = f"frame {fr['frame']}"
        if not _num(fr["t"]) or fr["t"] <= prev_t:
            raise ArtifactError(f"{where}: time not strictly increasing")
        prev_t = fr["t"]
        cam = fr["camera"]
        _keys(cam, _CAMERA_KEYS, f"{where} camera")
        if cam["status"] not in cams or (cam["status"] == CameraStatus.FIRST.value) != (n == 0):
            raise ArtifactError(f"{where}: bad camera status {cam['status']!r}")
        carried = cam["status"] == CameraStatus.CARRIED.value
        if carried and version != "2.5.0":
            raise ArtifactError(f"{where}: camera status CARRIED needs spana.tracks 2.5.0")
        a = cam["affine"]
        if carried and not (isinstance(a, list) and len(a) == 2 and [r[:2] for r in a] == [[1.0, 0.0], [0.0, 1.0]]
                            and isinstance(cam["inliers"], int) and cam["inliers"] >= 2):
            # a carry is a translation that at least two boxes agree on (inliers = the clearly fitting tracks)
            raise ArtifactError(f"{where}: CARRIED needs a pure translation agreed by >= 2 boxes")
        if not (isinstance(a, list) and len(a) == 2 and all(isinstance(r, list) and len(r) == 3
                                                            and all(_num(v) for v in r) for r in a)):
            raise ArtifactError(f"{where}: bad camera affine")
        if not (isinstance(cam["inliers"], int) and cam["inliers"] >= 0):
            raise ArtifactError(f"{where}: bad camera inliers")
        if cam["hist_distance"] is not None and not _num(cam["hist_distance"]):
            raise ArtifactError(f"{where}: bad hist_distance")
        for e in fr["ended"]:
            if not (isinstance(e, list) and len(e) == 2 and e[1] in reasons and e[0] in live_prev):
                raise ArtifactError(f"{where}: bad ended entry {e!r}")
        ended_now = {e[0] for e in fr["ended"]}
        settled_now = {e[0] for e in fr["ended"] if e[1] == EndReason.IDENTITY_SETTLED.value}
        breaks = cam["status"] in (CameraStatus.CUT.value, CameraStatus.UNKNOWN.value)
        if breaks and ended_now != live_prev:
            raise ArtifactError(f"{where}: {cam['status']} must end every live track")
        frame_ids = {t.get("track_id") for t in fr["tracks"] if isinstance(t, dict)}
        if live_prev - frame_ids - ended_now:
            raise ArtifactError(f"{where}: tracks vanished without an end: {sorted(live_prev - frame_ids - ended_now)}")
        used_dets: set = set()
        ids: set = set()
        for tr in fr["tracks"]:
            _keys(tr, track_keys, where)
            tid = tr["track_id"]
            if not isinstance(tid, str) or tid in ids:
                raise ArtifactError(f"{where}: duplicate or bad track id {tid!r}")
            ids.add(tid)
            if tr["source"] not in _SOURCES_FOR_STATE.get(tr["state"], set()):
                raise ArtifactError(f"{where}: {tid} state {tr['state']!r} with source {tr['source']!r}")
            b = tr["box"]
            if not (isinstance(b, list) and len(b) == 4 and all(_num(v) for v in b) and b[2] > b[0] and b[3] > b[1]):
                raise ArtifactError(f"{where}: {tid} bad box")
            observed = tr["source"] == PositionSource.OBSERVED.value
            di, ds = tr["detection_index"], tr["detection_score"]
            if observed != (di is not None) or observed != (ds is not None):
                raise ArtifactError(f"{where}: {tid} detection fields disagree with source")
            if observed and not (isinstance(di, int) and di >= 0 and _num(ds) and 0 <= ds <= 1):
                raise ArtifactError(f"{where}: {tid} bad detection index/score")
            if not observed and tr["contested"]:
                raise ArtifactError(f"{where}: {tid} contested without an observation")
            if not _num(tr["time_since_observed_s"]) or (observed != (tr["time_since_observed_s"] == 0)):
                raise ArtifactError(f"{where}: {tid} time_since_observed_s disagrees with source")
            if (tr["overlap_with"] is None) != (tr["max_overlap_iou"] == 0) or tr["overlap_with"] == tid:
                raise ArtifactError(f"{where}: {tid} overlap fields disagree")
            if not (isinstance(tr["recoveries"], int) and tr["recoveries"] >= 0 and _num(tr["last_gap_s"])
                    and (tr["recoveries"] == 0) == (tr["last_gap_s"] == 0)):
                raise ArtifactError(f"{where}: {tid} bad recovery fields")
            if not (isinstance(tr["confirmed"], bool) and _num(tr["confidence"]) and 0 <= tr["confidence"] <= 1):
                raise ArtifactError(f"{where}: {tid} bad confirmed/confidence")
            if not (isinstance(tr["age_frames"], int) and isinstance(tr["missed_frames"], int)
                    and 0 <= tr["missed_frames"] <= tr["age_frames"] and (tr["missed_frames"] == 0) == observed):
                raise ArtifactError(f"{where}: {tid} bad age/missed frames")
            if (tr["occluder"] is not None) != (tr["state"] == TrackState.OCCLUDED.value) or tr["occluder"] == tid:
                raise ArtifactError(f"{where}: {tid} occluder disagrees with state")
            if not (isinstance(tr["possible_predecessors"], list)
                    and all(isinstance(x, str) and x != tid for x in tr["possible_predecessors"])):
                raise ArtifactError(f"{where}: {tid} bad possible_predecessors")
            ep = tr["epoch"]
            if not isinstance(ep, int) or ep < prev_epoch or seen.get(tid, ep) != ep:
                raise ArtifactError(f"{where}: {tid} epoch inconsistent")
            if observed:
                if di in used_dets:
                    raise ArtifactError(f"{where}: detection {di} used by two tracks")
                used_dets.add(di)
                if det_rows is not None:
                    rows = det_rows.get(fr["frame"])
                    if rows is None or di >= len(rows) or rows[di][:4] != b or rows[di][4] != ds:
                        raise ArtifactError(f"{where}: {tid} does not match detection {di}")
            if tr["occluder"] is not None and tr["occluder"] not in frame_ids:
                raise ArtifactError(f"{where}: {tid} occluder {tr['occluder']} is not live")
            if tr["identity"] not in _IDENTITY or not isinstance(tr["identity_rivals"], list) or \
                    any(not isinstance(x, str) or x == tid for x in tr["identity_rivals"]) or \
                    not isinstance(tr.get("identity_doubt", False), bool) or \
                    (tr["identity"] == IdentityState.CERTAIN.value) != \
                    (not tr["identity_rivals"] and not tr.get("identity_doubt", False)) or \
                    not (isinstance(tr["uncertain_episodes"], int) and tr["uncertain_episodes"] >= 0) or \
                    (tr["identity"] != IdentityState.CERTAIN.value and tr["uncertain_episodes"] < 1):
                raise ArtifactError(f"{where}: {tid} bad identity fields")
            if "resolved_by" in tr and (tr["resolved_by"] not in _RESOLVED_BY or (
                    tr["resolved_by"] == "SETTLED" and not v24) or (tr["resolved_by"] is not None and (
                    tr["identity"] != IdentityState.CERTAIN.value or tr["uncertain_episodes"] < 1))):
                raise ArtifactError(f"{where}: {tid} bad resolved_by")
            if any(p not in seen for p in tr["possible_predecessors"]):
                raise ArtifactError(f"{where}: {tid} names an unknown predecessor")
            if not isinstance(tr["observed_frames"], int) or tr["observed_frames"] < 1:
                raise ArtifactError(f"{where}: {tid} bad observed_frames")
            if tid not in seen:
                # 2.4.0: the track that continues a settled split (it names the track that ended IDENTITY_SETTLED on
                # this frame) is the same confirmed body, so it starts confirmed and CERTAIN.
                split = bool(settled_now & set(tr["possible_predecessors"]))
                if split and not (tr["confirmed"] and tr["identity"] == IdentityState.CERTAIN.value):
                    raise ArtifactError(f"{where}: {tid} continues a settled split but is not confirmed and CERTAIN")
                if not (tr["age_frames"] == 0 and tr["observed_frames"] == 1 and observed and
                        (split or not tr["confirmed"])):
                    raise ArtifactError(f"{where}: new track {tid} does not start as a fresh observation")
                if breaks and ep <= prev_epoch and n > 0:
                    raise ArtifactError(f"{where}: {tid} after {cam['status']} must be in a new epoch")
            else:
                p = last[tid]
                step = fr["frame"] - p["frame"]
                if tr["age_frames"] != p["age_frames"] + step or \
                        tr["observed_frames"] != p["observed_frames"] + (1 if observed else 0) or \
                        tr["missed_frames"] != (0 if observed else p["missed_frames"] + 1) or \
                        (p["confirmed"] and not tr["confirmed"]):
                    raise ArtifactError(f"{where}: {tid} counters inconsistent with the previous frame")
            seen[tid] = ep
            last[tid] = {"frame": fr["frame"], "age_frames": tr["age_frames"], "observed_frames": tr["observed_frames"],
                         "missed_frames": tr["missed_frames"], "confirmed": tr["confirmed"]}
        prev_epoch = max([prev_epoch] + [t["epoch"] for t in fr["tracks"]])
        ended_ids |= ended_now
        if ids & ended_ids:
            raise ArtifactError(f"{where}: an ended track id reappears {sorted(ids & ended_ids)}")
        live_prev = ids
    rows = doc["tracklets"]
    if not isinstance(rows, list):
        raise ArtifactError("tracklets must be a list")
    tids = set()
    for r in rows:
        _keys(r, _TRACKLET_KEYS, "tracklet")
        if r["track_id"] in tids or r["track_id"] not in seen:
            raise ArtifactError(f"tracklet {r['track_id']!r} duplicated or never emitted")
        tids.add(r["track_id"])
        if r["end_reason"] is not None and r["end_reason"] not in reasons:
            raise ArtifactError(f"tracklet {r['track_id']}: bad end_reason")
        if (r["end_reason"] is None) != (r["track_id"] in live_prev):
            raise ArtifactError(f"tracklet {r['track_id']}: end_reason disagrees with the last frame")
    if tids != set(seen):
        raise ArtifactError("tracklets do not cover every emitted track")


# ----------------------------------------------------------------------------- target
_TARGET_REASONS = {  # state -> reasons allowed with it (1.0.0)
    TargetState.TARGET.value: {TargetReason.TRACK_OBSERVED.value},
    TargetState.ABSTAIN.value: {TargetReason.NOT_CONFIRMED.value, TargetReason.IDENTITY_UNCERTAIN.value,
                                TargetReason.AFTER_UNCERTAIN.value, TargetReason.TRACK_OCCLUDED.value},
    TargetState.LOST.value: {TargetReason.TRACK_LOST.value, TargetReason.TRACK_ENDED.value},
}
_SELECTIONS = {("track_at_frame", "1.0.0"): ("kind", "version", "frame", "track_id")}


def validate_target(doc: Any, tracks: Optional[dict] = None, embeddings: Optional[dict] = None) -> None:
    """Validate a spana.target document of any supported version (2.4.0 current; older versions as written then).
    With `embeddings` (2.4.0), every re-ID offer's similarities are recomputed from the signatures."""
    if not isinstance(doc, dict):
        raise ArtifactError("target document must be an object")
    version = doc.get("schema_version")
    if version == "1.0.0":
        return _validate_target_v1(doc, tracks)
    if version in ("2.0.0", "2.1.0", "2.2.0", "2.3.0", "2.4.0", "2.5.0", "2.6.0", "2.7.0", "2.8.0", "2.9.0", "2.10.0", "2.11.0",
                   "2.12.0", "2.13.0"):
        return _validate_target_v2(doc, tracks, version, embeddings)
    if version == "2.14.0":
        return _validate_target_v214(doc, tracks, embeddings)
    raise ArtifactError(f"unsupported spana.target version {version!r}")


def _validate_target_v1(doc: Any, tracks: Optional[dict] = None) -> None:
    """1.0.0. Structural validation. With the source `tracks` artifact, every answer is also checked against it: same
    frames from the selection on, TARGET only on the selected track while it is ACTIVE, confirmed and CERTAIN."""
    _header(doc, ("spana.target", "1.0.0"), ("schema", "schema_version", "provenance", "video", "tracks_sha256", "selection",
                                 "target_config", "track_end", "frames"))
    sel = doc["selection"]
    if not isinstance(sel, dict) or (sel.get("kind"), sel.get("version")) not in _SELECTIONS:
        raise ArtifactError("unsupported selection")
    _keys(sel, _SELECTIONS[(sel["kind"], sel["version"])], "selection")
    if not (isinstance(sel["frame"], int) and not isinstance(sel["frame"], bool) and isinstance(sel["track_id"], str)):
        raise ArtifactError("bad selection frame / track_id")
    tc = doc["target_config"]
    _keys(tc, ("resume_after_uncertain",), "target_config")
    if not isinstance(tc["resume_after_uncertain"], bool):
        raise ArtifactError("bad target_config")
    frames = doc["frames"]
    if not frames or frames[0].get("frame") != sel["frame"]:
        raise ArtifactError("target frames must start at the selection frame")
    end = doc["track_end"]
    if end is not None:
        _keys(end, ("frame", "reason"), "track_end")
        if end["reason"] not in {r.value for r in EndReason}:
            raise ArtifactError("bad track_end reason")
    prev, prev_t, ended = -1, -math.inf, False
    for fr in frames:
        _keys(fr, ("frame", "t", "state", "reason", "track_id", "box"), "target frame")
        prev = _frame_order(fr, prev)
        where = f"target frame {fr['frame']}"
        if not _num(fr["t"]) or fr["t"] <= prev_t:
            raise ArtifactError(f"{where}: time not strictly increasing")
        prev_t = fr["t"]
        if fr["reason"] not in _TARGET_REASONS.get(fr["state"], set()):
            raise ArtifactError(f"{where}: state {fr['state']!r} with reason {fr['reason']!r}")
        is_target = fr["state"] == TargetState.TARGET.value
        b = fr["box"]
        if is_target:
            if fr["track_id"] != sel["track_id"] or not (isinstance(b, list) and len(b) == 4 and all(_num(v) for v in b)
                                                         and b[2] > b[0] and b[3] > b[1]):
                raise ArtifactError(f"{where}: TARGET needs the selected track id and a valid box")
        elif fr["track_id"] is not None or b is not None:
            raise ArtifactError(f"{where}: no track id or box without an answer")
        if end is not None and fr["frame"] == end["frame"]:
            ended = True
        if (fr["reason"] == TargetReason.TRACK_ENDED.value) != ended:
            raise ArtifactError(f"{where}: TRACK_ENDED disagrees with track_end")
    if end is not None and not ended:
        raise ArtifactError("track_end frame is not among the target frames")
    if tracks is None:
        return
    if sha256_doc(tracks) != doc["tracks_sha256"]:
        raise ArtifactError("tracks artifact does not match tracks_sha256")
    if tracks["video"] != doc["video"]:
        raise ArtifactError("target video differs from the tracks video")
    src = [fr for fr in tracks["frames"] if fr["frame"] >= sel["frame"]]
    if [(f["frame"], f["t"]) for f in src] != [(f["frame"], f["t"]) for f in frames]:
        raise ArtifactError("target frames differ from the tracks frames after the selection")
    for tf, fr in zip(src, frames):
        tr = next((t for t in tf["tracks"] if t["track_id"] == sel["track_id"]), None)
        hit = [r for tid, r in tf["ended"] if tid == sel["track_id"]]
        if hit and (end is None or end != {"frame": tf["frame"], "reason": hit[0]}):
            raise ArtifactError(f"frame {tf['frame']}: selected track ended but track_end disagrees")
        if fr["state"] == TargetState.TARGET.value and not (
                tr is not None and tr["state"] == TrackState.ACTIVE.value and tr["confirmed"]
                and tr["identity"] == IdentityState.CERTAIN.value and tr["box"] == fr["box"]):
            raise ArtifactError(f"frame {tf['frame']}: TARGET not backed by an ACTIVE, confirmed, CERTAIN track box")
    first = next((t for t in src[0]["tracks"] if t["track_id"] == sel["track_id"]), None)
    if first is None or first["state"] != TrackState.ACTIVE.value:
        raise ArtifactError("selection does not name an ACTIVE track on its frame")


_TARGET_REASONS_V2 = {**_TARGET_REASONS,
                      TargetState.CANDIDATE.value: {TargetReason.RELINK_PREDECESSOR.value}}
_TARGET_REASONS_V22 = {**_TARGET_REASONS_V2,
                       TargetState.TARGET.value: {TargetReason.TRACK_OBSERVED.value, TargetReason.USER_VOUCHED.value}}
_TARGET_REASONS_V24 = {**_TARGET_REASONS_V22,
                       TargetState.CANDIDATE.value: {TargetReason.RELINK_PREDECESSOR.value,
                                                     TargetReason.REENTRY_REID.value}}
_TARGET_REASONS_V210 = {**_TARGET_REASONS_V24,
                        TargetState.TARGET.value: _TARGET_REASONS_V24[TargetState.TARGET.value] |
                        {TargetReason.PLAYER_CONFIRMED.value, TargetReason.GALLERY_REID.value},
                        TargetState.ABSTAIN.value: _TARGET_REASONS_V24[TargetState.ABSTAIN.value] |
                        {TargetReason.PLAYER_REJECTED.value, TargetReason.CONFIRMATION_CONFLICT.value}}
_TARGET_REASONS_V212 = {**_TARGET_REASONS_V210,
                        TargetState.TARGET.value: _TARGET_REASONS_V210[TargetState.TARGET.value] |
                        {TargetReason.SAM2_BRIDGE.value}}
_TARGET_REASONS_V213 = {**_TARGET_REASONS_V212,
                        TargetState.TARGET.value: _TARGET_REASONS_V212[TargetState.TARGET.value] |
                        {TargetReason.SAM2_CARRY.value}}
_CLOG_KEYS = ("confirmation_id", "record", "status", "episode", "track_identity", "track_rivals", "target_track",
              "conflicts", "evidence", "gallery_crops", "revocation")
_GREID_KEYS = ("track_id", "episode", "evaluated", "clear", "against", "hold", "resolved_frame", "margins", "answered")
_RELINK_KEYS = ("from_track", "to_track", "lost_frame", "proposed_frame", "gap_s", "evidence", "confirmation",
                "outcome", "dropped_reason")
_CONFIRM = ("confirm_candidate", "1.0.0")
_ACTION_KEYS = {("confirm_candidate", "1.0.0"): ("kind", "version", "frame", "track_id"),
                ("confirm_relink", "1.0.0"): ("kind", "version", "frame", "from_track", "to_track", "proposed_frame"),
                ("reject_candidate", "1.0.0"): ("kind", "version", "frame", "from_track", "to_track", "proposed_frame"),
                ("track_at_frame", "1.0.0"): ("kind", "version", "frame", "track_id")}


def gaps_of(frames: Sequence[dict], relinks: Sequence[dict]) -> List[dict]:
    """spana.target 2.1.0 gaps: maximal runs of frames without a TARGET answer, for the review timeline. Each gap
    lists the states in it and the offers (relinks) shown as CANDIDATE inside it."""
    out, prev = [], None
    for fr in frames:
        if fr["state"] == TargetState.TARGET.value:
            prev = None
            continue
        if prev is None:
            out.append({"start_frame": fr["frame"], "end_frame": fr["frame"], "start_t": fr["t"], "end_t": fr["t"],
                        "frames": 0, "states": [], "offers": []})
        g = out[-1]
        g["end_frame"], g["end_t"] = fr["frame"], fr["t"]
        g["frames"] += 1
        if fr["state"] not in g["states"]:
            g["states"].append(fr["state"])
        if fr["state"] == TargetState.CANDIDATE.value:
            r = max((r for r in relinks if r["to_track"] == fr["track_id"] and r["proposed_frame"] <= fr["frame"]),
                    key=lambda r: r["proposed_frame"])
            key = [r["from_track"], r["to_track"], r["proposed_frame"]]
            if key not in g["offers"]:
                g["offers"].append(key)
        prev = fr
    for g in out:
        g["states"] = sorted(g["states"])
    return out


_FIND_CONFIG_KEYS = ("find_again", "find_again_min_crops", "find_again_max_crops", "find_again_sample_gap_s",
                     "find_again_separate_max_iou", "find_again_check_crops", "find_again_across_cut")
_FIND_INPUT_KEYS = ("head_crops_sha256", "head_model", "margin", "teams_sha256", "held_tracks")


def _validate_target_v214(doc: Any, tracks: Optional[dict], embeddings: Optional[dict]) -> None:
    """spana.target 2.14.0 = 2.13.0 + `finds` (target.find_again: the per-match appearance head found him again on a
    track after a loss; spana.identity.find_again), `find_again` (null, or what the search read) and the
    target_config find_again keys. Each find's `replaced` holds the answers its TARGET FIND_AGAIN answers took the
    place of: with them put back, the document must be a valid 2.13.0 document; then every find is checked: only
    with target_config.find_again, after a TARGET frame, its winner ahead by the margin on both crop sets, its
    answers on frames that had no TARGET answer, on observed CERTAIN boxes of its track (with the tracks), across a
    camera cut only with find_again_across_cut; every FIND_AGAIN answer belongs to exactly one find."""
    from .identity.find_again import ENDED, EVIDENCE_KEYS, FIND_KEYS, restore
    if not isinstance(doc.get("finds"), list) or "find_again" not in doc or not isinstance(doc.get("target_config"), dict) \
            or not isinstance(doc.get("frames"), list):
        raise ArtifactError("spana.target 2.14.0 needs finds, find_again, target_config and frames")
    tc = doc["target_config"]
    for k in _FIND_CONFIG_KEYS:
        if k not in tc:
            raise ArtifactError(f"target_config lacks {k}")
    if not (isinstance(tc["find_again"], bool) and isinstance(tc["find_again_across_cut"], bool)):
        raise ArtifactError("bad target_config find_again keys")
    finds = doc["finds"]
    if finds and not tc["find_again"]:
        raise ArtifactError("finds need target_config.find_again")
    meta = doc["find_again"]
    if meta is not None:
        _keys(meta, _FIND_INPUT_KEYS, "find_again")
    if finds and (meta is None or not _num(meta["margin"]) or meta["margin"] <= 0):
        raise ArtifactError("finds need the find_again block with the pinned margin")
    now = {fr["frame"]: fr for fr in doc["frames"] if isinstance(fr, dict) and "frame" in fr}
    owned: Dict[int, int] = {}
    for i, fd in enumerate(finds):
        _keys(fd, FIND_KEYS, "find")
        ev = fd["evidence"]
        _keys(ev, EVIDENCE_KEYS, "find evidence")
        where = f"find on {fd.get('track_id')!r}"
        if not (isinstance(fd["track_id"], str) and fd["automatic"] is True and isinstance(fd["across_cut"], bool)
                and fd["ended"] in ENDED and isinstance(fd["answers"], list) and fd["answers"]
                and isinstance(fd["replaced"], list) and len(fd["replaced"]) == len(fd["answers"])):
            raise ArtifactError(f"bad {where}")
        if fd["across_cut"] and not tc["find_again_across_cut"]:
            raise ArtifactError(f"{where}: across a camera cut without find_again_across_cut")
        if not (_num(ev["margin"]) and ev["margin"] == meta["margin"] and isinstance(ev["scores"], list)
                and isinstance(ev["seconds"], list) and len(ev["scores"]) == 2 and len(ev["seconds"]) == 2
                and all(_num(a) and _num(b) and b >= 0 and a - b >= ev["margin"] - 1e-4
                        for a, b in zip(ev["scores"], ev["seconds"]))):
            raise ArtifactError(f"{where}: not ahead by the margin on both crop sets (never on one)")
        if not (isinstance(ev["reference_crops"], int) and isinstance(ev["crops"], int)
                and min(ev["reference_crops"], ev["crops"]) >= 2 * tc["find_again_min_crops"]):
            raise ArtifactError(f"{where}: too few clean crops")
        fs = [a[0] for a in fd["answers"]]
        if fs != sorted(set(fs)) or fs[0] != fd["from_frame"] or fs[-1] != fd["to_frame"] \
                or [r[0] for r in fd["replaced"]] != fs or not fd["last_target_frame"] < fs[0]:
            raise ArtifactError(f"{where}: bad answer frames")
        for (f, box), rep in zip(fd["answers"], fd["replaced"]):
            fr = now.get(f)
            if fr is None or (fr["state"], fr["reason"], fr["track_id"], fr["box"]) != (
                    TargetState.TARGET.value, TargetReason.FIND_AGAIN.value, fd["track_id"], box):
                raise ArtifactError(f"{where}: frame {f} is not its TARGET FIND_AGAIN answer")
            if f in owned:
                raise ArtifactError(f"frame {f}: answered by two finds")
            owned[f] = i
            if rep[1] == TargetState.TARGET.value:
                raise ArtifactError(f"{where}: frame {f} took the place of a TARGET answer")
    for f, fr in now.items():
        if fr.get("reason") == TargetReason.FIND_AGAIN.value and f not in owned:
            raise ArtifactError(f"frame {f}: FIND_AGAIN without a find")
    base = dict(doc)
    base["schema_version"] = "2.13.0"
    for k in ("finds", "find_again"):
        del base[k]
    base["target_config"] = {k: v for k, v in tc.items() if k not in _FIND_CONFIG_KEYS}
    base["frames"] = restore(doc["frames"], finds)
    if finds:                    # the gaps of the answers before the finds; without finds the document's own
        try:
            base["gaps"] = gaps_of(base["frames"], doc["relinks"])
        except (ValueError, KeyError, TypeError) as e:
            raise ArtifactError(f"answers and relinks do not fit: {e}") from None
    _validate_target_v2(base, tracks, "2.13.0", embeddings)
    if finds and doc["gaps"] != gaps_of(doc["frames"], doc["relinks"]):
        raise ArtifactError("gaps do not match the frames")
    for fd in finds:
        if base["frames"][0]["frame"] > fd["last_target_frame"] or next(
                (fr["state"] for fr in doc["frames"] if fr["frame"] == fd["last_target_frame"]), None) \
                != TargetState.TARGET.value:
            raise ArtifactError(f"find on {fd['track_id']}: its last_target_frame is not a TARGET frame")
    if tracks is not None:
        rows = {(fr["frame"], t["track_id"]): t for fr in tracks["frames"] for t in fr["tracks"]}
        for fd in finds:
            for f, box in fd["answers"]:
                r = rows.get((f, fd["track_id"]))
                if r is None or r["state"] != TrackState.ACTIVE.value or r["source"] != "OBSERVED" \
                        or r["identity"] != "CERTAIN" or [float(v) for v in r["box"]] != [float(v) for v in box]:
                    raise ArtifactError(f"find on {fd['track_id']}: frame {f} is not an observed CERTAIN box of it")


_BRIDGE_KEYS = ("frame", "track_id", "from_track", "last_target_frame", "automatic", "evidence")
_BRIDGE_EVIDENCE_KEYS = ("forward_best", "forward_second", "backward_best", "backward_second", "frames", "crop",
                         "rivals_forward", "rivals_backward", "out_of_picture_s", "gpu_s")


_CARRY_KEYS = ("last_target_frame", "from_track", "first", "last", "frames", "automatic", "evidence")
_CARRY_EVIDENCE_KEYS = ("forward_min_best", "forward_min_margin", "backward_best", "backward_second", "stop",
                        "stop_frame", "crop", "gpu_s")


def _check_carries(doc: dict, tc: dict) -> List[dict]:
    """spana.target 2.13.0 carries: only with target_config.sam2_carry; each starts right after a TARGET frame of its
    from_track, covers every frame first..last with one [frame, track, box], stays within sam2_carry_max_s, and its
    stored numbers pass the check: every carried grid frame clear (min best >= min_box_iou, min margin >= min_margin)
    and the backward pass from its end clear (never forward alone)."""
    cs = doc["carries"]
    if not isinstance(cs, list) or (cs and not tc["sam2_carry"]):
        raise ArtifactError("carries need target_config.sam2_carry")
    if not (isinstance(tc["sam2_carry"], bool) and isinstance(tc["reacquire_after_exit"], bool)
            and _num(tc["sam2_carry_max_s"]) and tc["sam2_carry_max_s"] > 0 and _num(tc["reacquire_min_margin"])):
        raise ArtifactError("bad target_config carry / re-find keys")
    t_of = {fr["frame"]: fr["t"] for fr in doc["frames"]}
    by = {fr["frame"]: fr for fr in doc["frames"]}
    seen = set()
    for c in cs:
        _keys(c, _CARRY_KEYS, "carry")
        _keys(c["evidence"], _CARRY_EVIDENCE_KEYS, "carry evidence")
        ev, fs = c["evidence"], [x[0] for x in c["frames"]]
        if c["automatic"] is not True or not fs or fs != list(range(c["first"], c["last"] + 1)) or \
                c["first"] != c["last_target_frame"] + 1 or seen & set(fs):
            raise ArtifactError(f"bad carry from frame {c.get('last_target_frame')}")
        seen |= set(fs)
        last = by.get(c["last_target_frame"])
        if last is None or last["state"] != "TARGET" or last["track_id"] != c["from_track"]:
            raise ArtifactError(f"carry from frame {c['last_target_frame']}: not after a TARGET frame of its track")
        if t_of[c["last"]] - t_of[c["last_target_frame"]] > tc["sam2_carry_max_s"] + 1e-6:
            raise ArtifactError(f"carry from frame {c['last_target_frame']}: longer than sam2_carry_max_s")
        if not (_num(ev["forward_min_best"]) and ev["forward_min_best"] >= tc["sam2_bridge_min_box_iou"] - 1e-9
                and _num(ev["forward_min_margin"]) and ev["forward_min_margin"] >= tc["sam2_bridge_min_margin"] - 1e-9):
            raise ArtifactError(f"carry from frame {c['last_target_frame']}: forward outline not on exactly one box")
        if not (_num(ev["backward_best"]) and _num(ev["backward_second"])
                and ev["backward_best"] >= tc["sam2_bridge_min_box_iou"] - 1e-9
                and ev["backward_best"] - ev["backward_second"] >= tc["sam2_bridge_min_margin"] - 1e-9):
            raise ArtifactError(f"carry from frame {c['last_target_frame']}: backward pass not clear (never forward "
                                "alone)")
    return cs


def _check_bridges(doc: dict, tc: dict) -> List[dict]:
    """spana.target 2.12.0 bridges: automatic CONFIDENT SAM 2 bridges, only with target_config.sam2_bridge; each lands
    after its last TARGET frame within sam2_bridge_max_s, and its stored numbers pass the check (both directions
    clear: IoU >= min_box_iou and a margin >= min_margin over the second box) and the out-of-picture limit."""
    bs = doc["bridges"]
    if not isinstance(bs, list) or (bs and not tc["sam2_bridge"]):
        raise ArtifactError("bridges need target_config.sam2_bridge")
    if not (isinstance(tc["sam2_bridge"], bool) and all(_num(tc[k]) and tc[k] >= 0 for k in (
            "sam2_bridge_min_box_iou", "sam2_bridge_min_margin", "sam2_bridge_max_s",
            "sam2_bridge_out_of_picture_max_s"))):
        raise ArtifactError("bad target_config sam2_bridge keys")
    t_of = {fr["frame"]: fr["t"] for fr in doc["frames"]}
    seen = set()
    for b in bs:
        _keys(b, _BRIDGE_KEYS, "bridge")
        _keys(b["evidence"], _BRIDGE_EVIDENCE_KEYS, "bridge evidence")
        ev = b["evidence"]
        if b["frame"] in seen or b["automatic"] is not True or not isinstance(b["track_id"], str):
            raise ArtifactError(f"bad bridge on frame {b.get('frame')}")
        seen.add(b["frame"])
        if not (b["last_target_frame"] in t_of and b["frame"] in t_of and b["last_target_frame"] < b["frame"]
                and t_of[b["frame"]] - t_of[b["last_target_frame"]] <= tc["sam2_bridge_max_s"] + 1e-6):
            raise ArtifactError(f"bridge on frame {b['frame']}: not within sam2_bridge_max_s of its last TARGET frame")
        last = next(fr for fr in doc["frames"] if fr["frame"] == b["last_target_frame"])
        if last["state"] != "TARGET" or last["track_id"] != b["from_track"]:
            raise ArtifactError(f"bridge on frame {b['frame']}: its last_target_frame is not a TARGET frame")
        for d in ("forward", "backward"):
            best, sec = ev[f"{d}_best"], ev[f"{d}_second"]
            if not (_num(best) and _num(sec) and best >= tc["sam2_bridge_min_box_iou"] - 1e-9
                    and best - sec >= tc["sam2_bridge_min_margin"] - 1e-9):
                raise ArtifactError(f"bridge on frame {b['frame']}: {d} outline not clear (never on one direction)")
        if not (_num(ev["out_of_picture_s"]) and ev["out_of_picture_s"] <= tc["sam2_bridge_out_of_picture_max_s"] + 1e-9):
            raise ArtifactError(f"bridge on frame {b['frame']}: out of the picture too long")
    return bs


def _validate_target_v2(doc: Any, tracks: Optional[dict] = None, version: str = "2.2.0",
                        embeddings: Optional[dict] = None) -> None:
    """2.0.0 - 2.9.0. Structure, then (with the source tracks) every answer and every relink against the
    tracks. 2.9.0 = 2.8.0 + target_config.resume_after_reid."""
    order = ("2.0.0", "2.1.0", "2.2.0", "2.3.0", "2.4.0", "2.5.0", "2.6.0", "2.7.0", "2.8.0", "2.9.0", "2.10.0", "2.11.0",
             "2.12.0", "2.13.0")
    since = lambda v: order.index(version) >= order.index(v)      # noqa: E731
    v21, v22, v23, v24, v25 = since("2.1.0"), since("2.2.0"), since("2.3.0"), since("2.4.0"), since("2.5.0")
    v26, v27, v28, v29, v210 = since("2.6.0"), since("2.7.0"), since("2.8.0"), since("2.9.0"), since("2.10.0")
    v211, v212, v213 = since("2.11.0"), since("2.12.0"), since("2.13.0")
    _header(doc, ("spana.target", version),
            ("schema", "schema_version", "provenance", "video", "tracks_sha256", "selection",
             "user_actions" if v21 else "confirmations", "target_config", "track_ends", "relinks", "frames")
            + (("gaps",) if v21 else ()) + (("embeddings_sha256",) if v24 else ()) + (("reentry_log",) if v25 else ())
            + (("crop_features", "claims_identities", "confirmation_log", "gallery", "gallery_reid_log")
               if v210 else ()) + (("bridges",) if v212 else ()) + (("carries",) if v213 else ()))
    if v24 and doc["embeddings_sha256"] is not None and not isinstance(doc["embeddings_sha256"], str):
        raise ArtifactError("embeddings_sha256 must be a string or null")
    sel = doc["selection"]
    if not isinstance(sel, dict) or (sel.get("kind"), sel.get("version")) not in _SELECTIONS:
        raise ArtifactError("unsupported selection")
    _keys(sel, _SELECTIONS[(sel["kind"], sel["version"])], "selection")
    if not (isinstance(sel["frame"], int) and not isinstance(sel["frame"], bool) and isinstance(sel["track_id"], str)):
        raise ArtifactError("bad selection frame / track_id")
    tc = doc["target_config"]
    _keys(tc, ("resume_after_uncertain", "relink_max_gap_s", "relink_auto_confirm")
          + (("tap_vouches_doubt",) if v22 else ()) + (("resume_after_doubt_resolved",) if v23 else ())
          + (("reentry_offer", "reentry_max_gap_s", "reentry_min_similarity", "reentry_min_margin") if v24 else ())
          + (("reentry_mutual", "reentry_position_weight") if v25 else ())
          + (("reentry_signature", "reentry_wait_samples", "reentry_withdraw") if v26 else ())
          + (("reentry_exit_edge", "reentry_exit_edge_max_frac") if v27 else ())
          + (("offer_hold_s",) if v28 else ())
          + (("resume_after_reid",) if v29 else ())
          + (("confirm_contradict_reid_margin", "confirm_contradict_colour_margin", "gallery_reid_resolve",
              "confirmation_scope", "reid_resolve_enabled", "reid_margin") if v210 else ())
          + (("reentry_after_uncertain",) if v211 else ())
          + (("sam2_bridge", "sam2_bridge_min_box_iou", "sam2_bridge_min_margin", "sam2_bridge_max_s",
              "sam2_bridge_out_of_picture_max_s") if v212 else ())
          + (("sam2_carry", "sam2_carry_max_s", "reacquire_after_exit", "reacquire_min_margin") if v213 else ()),
          "target_config")
    if v211 and not isinstance(tc["reentry_after_uncertain"], bool):
        raise ArtifactError("bad target_config reentry_after_uncertain")
    if v210 and not (_num(tc["confirm_contradict_reid_margin"]) and _num(tc["confirm_contradict_colour_margin"]) and
                     isinstance(tc["gallery_reid_resolve"], bool) and isinstance(tc["reid_resolve_enabled"], bool) and
                     tc["confirmation_scope"] in ("range", "episode") and
                     _num(tc["reid_margin"])):
        raise ArtifactError("bad target_config confirmation keys")
    if v28 and not (_num(tc["offer_hold_s"]) and tc["offer_hold_s"] >= 0):
        raise ArtifactError("bad target_config offer_hold_s")
    if v27 and not (isinstance(tc["reentry_exit_edge"], bool) and _num(tc["reentry_exit_edge_max_frac"]) and
                    0.0 <= tc["reentry_exit_edge_max_frac"] <= 1.0):
        raise ArtifactError("bad target_config exit-side keys")
    if v26 and not (tc["reentry_signature"] in ("mean", "set") and isinstance(tc["reentry_wait_samples"], int) and
                    not isinstance(tc["reentry_wait_samples"], bool) and tc["reentry_wait_samples"] >= 0 and
                    isinstance(tc["reentry_withdraw"], bool)):
        raise ArtifactError("bad target_config signature keys")
    if not v26 and any(r.get("dropped_reason") == "WITHDRAWN" for r in doc.get("relinks", [])
                       if isinstance(r, dict)):
        raise ArtifactError("WITHDRAWN offers need spana.target 2.6.0")
    if v24 and not (isinstance(tc["reentry_offer"], bool) and _num(tc["reentry_max_gap_s"]) and
                    _num(tc["reentry_min_similarity"]) and _num(tc["reentry_min_margin"])):
        raise ArtifactError("bad target_config re-entry keys")
    if v29 and not isinstance(tc["resume_after_reid"], bool):
        raise ArtifactError("bad target_config")
    if not (isinstance(tc["resume_after_uncertain"], bool) and isinstance(tc["relink_auto_confirm"], bool)
            and isinstance(tc.get("tap_vouches_doubt", False), bool)
            and isinstance(tc.get("resume_after_doubt_resolved", False), bool)
            and _num(tc["relink_max_gap_s"]) and tc["relink_max_gap_s"] > 0):
        raise ArtifactError("bad target_config")
    confs = doc["user_actions" if v21 else "confirmations"]
    if not isinstance(confs, list):
        raise ArtifactError("user actions must be a list")
    allowed = _ACTION_KEYS if v21 else {_CONFIRM: _ACTION_KEYS[_CONFIRM]}
    from .identity.confirmation import PLAYER_CONFIRMATION, REVOKE_CONFIRMATION, is_record_ok
    player = [c for c in confs if isinstance(c, dict) and (c.get("kind"), c.get("version")) in
              (PLAYER_CONFIRMATION, REVOKE_CONFIRMATION)] if v210 else []
    for c in confs:
        if any(c is x for x in player):
            if not is_record_ok(c):
                raise ArtifactError(f"bad player confirmation record {c!r}")
            continue
        kind = (c.get("kind"), c.get("version")) if isinstance(c, dict) else None
        if kind not in allowed:
            raise ArtifactError(f"bad user action {c!r}")
        _keys(c, allowed[kind], "user action")
        if not isinstance(c["frame"], int) or isinstance(c["frame"], bool):
            raise ArtifactError(f"bad user action {c!r}")
    is_me_at: Dict[str, List[int]] = {}           # track -> first frames of its applied IS_ME confirmations
    if v210:
        _check_confirmation_log(doc, player, tc)
        for e in doc["confirmation_log"]:
            if e["status"] == "APPLIED" and e["record"]["verdict"] == "IS_ME":
                is_me_at.setdefault(e["record"]["track_id"], []).append(e["record"]["frame"])
    bridged_at: Dict[str, List[int]] = {}
    if v212:
        for b in _check_bridges(doc, tc):
            bridged_at.setdefault(b["track_id"], []).append(b["frame"])
    carried_frames: Dict[int, Tuple[str, list]] = {}
    carried_at: Dict[str, List[int]] = {}
    if v213:
        for c in _check_carries(doc, tc):
            for f_c, tid_c, box_c in c["frames"]:
                carried_frames[f_c] = (tid_c, box_c)
                carried_at.setdefault(tid_c, []).append(f_c)
    reselected = {}
    for c in confs:
        if (c["kind"], c["version"]) == ("track_at_frame", "1.0.0"):
            reselected.setdefault(c["track_id"], []).append(c["frame"])
    ends = doc["track_ends"]
    if not isinstance(ends, list):
        raise ArtifactError("track_ends must be a list")
    for e in ends:
        _keys(e, ("track_id", "frame", "reason"), "track_end")
        if e["reason"] not in {r.value for r in EndReason}:
            raise ArtifactError("bad track_end reason")
    rels = doc["relinks"]
    if not isinstance(rels, list):
        raise ArtifactError("relinks must be a list")
    used_confs = [c for c in confs if (c["kind"], c["version"]) == ("track_at_frame", "1.0.0")]
    for r in rels:
        _keys(r, _RELINK_KEYS + (("rejection",) if v21 else ()), "relink")
        kind = _relink_kind(r)
        if v24:
            keys = _EVIDENCE_KEYS_V25 if v25 else _EVIDENCE_KEYS
            _keys(r["evidence"], keys.get(kind, ("kind",)), "relink evidence")
            if kind not in keys:
                raise ArtifactError(f"relink evidence kind {kind!r} unknown")
        else:
            _keys(r["evidence"], ("possible_predecessors", "candidates"), "relink evidence")
        late_ok = v21 and r["outcome"] == "CONFIRMED"         # 2.1.0: an offer may be confirmed after it was dropped
        if r["outcome"] not in ("PENDING", "CONFIRMED", "DROPPED") or \
                (r["outcome"] == "DROPPED" and r["dropped_reason"] is None) or \
                (r["outcome"] != "DROPPED" and r["dropped_reason"] is not None and not late_ok) or \
                (r["outcome"] == "CONFIRMED") != (r["confirmation"] is not None):
            raise ArtifactError(f"relink {r['from_track']}->{r['to_track']}: outcome fields disagree")
        key = (r["from_track"], r["to_track"], r["proposed_frame"])
        rej = r.get("rejection")
        if rej is not None:
            if not (rej in confs and (rej["kind"], rej["version"]) == ("reject_candidate", "1.0.0") and
                    (rej["from_track"], rej["to_track"], rej["proposed_frame"]) == key and r["outcome"] != "CONFIRMED"):
                raise ArtifactError(f"relink {key}: rejection not among the user actions")
            used_confs.append(rej)
        if kind == "reid":
            ev = r["evidence"]
            sec = ev["second_combined"] if v25 else ev["second_similarity"]
            top = ev["combined"] if v25 else ev["similarity"]
            if v25 and not (_num(ev["position"]) and 0.0 <= ev["position"] <= 1.0 and _num(ev["combined"]) and
                            isinstance(ev["position_informative"], bool) and
                            abs(ev["combined"] - ev["similarity"] - tc["reentry_position_weight"] * ev["position"])
                            <= 1e-5):
                raise ArtifactError(f"relink {r['from_track']}->{r['to_track']}: bad re-ID scores")
            if not (tc["reentry_offer"] and doc["embeddings_sha256"] is not None and r["to_track"] in ev["candidates"]
                    and _num(ev["similarity"]) and ev["similarity"] >= tc["reentry_min_similarity"] - 1e-9
                    and (sec is None or (_num(sec) and top - sec >= tc["reentry_min_margin"] - 1e-9))):
                raise ArtifactError(f"relink {r['from_track']}->{r['to_track']}: re-ID evidence does not support it")
            if not (_num(r["gap_s"]) and 0 <= r["gap_s"] <= tc["reentry_max_gap_s"] + 1e-9):
                raise ArtifactError(f"relink {r['from_track']}->{r['to_track']}: gap outside reentry_max_gap_s")
        else:
            if r["from_track"] not in r["evidence"]["possible_predecessors"] or \
                    r["to_track"] not in r["evidence"]["candidates"]:
                raise ArtifactError(f"relink {r['from_track']}->{r['to_track']}: evidence does not support it")
            if not (_num(r["gap_s"]) and 0 <= r["gap_s"] <= tc["relink_max_gap_s"] + 1e-9):
                raise ArtifactError(f"relink {r['from_track']}->{r['to_track']}: gap outside relink_max_gap_s")
        c = r["confirmation"]
        if c is not None:
            if c == {"kind": "auto_confirm", "frame": c.get("frame")}:
                if not tc["relink_auto_confirm"]:
                    raise ArtifactError("auto-confirmed relink while relink_auto_confirm is false")
            elif c == {"kind": "auto_reacquire", "frame": c.get("frame")}:
                ev = r["evidence"]
                left = any(e["track_id"] == r["from_track"] and e["reason"] == "LEFT_FRAME" for e in ends)
                top, sec = ev.get("combined", ev.get("similarity")), ev.get("second_combined")
                if not (v213 and tc["reacquire_after_exit"] and tc["reentry_exit_edge"] and kind == "reid" and left
                        and top is not None and (sec is None or top - sec >= tc["reacquire_min_margin"] - 1e-9)):
                    raise ArtifactError(f"relink {r['from_track']}->{r['to_track']}: automatic re-find not supported "
                                        "(switch off, not after leaving the picture, or no second piece of evidence)")
            elif c in confs and (c["kind"], c["version"]) == _CONFIRM and c["track_id"] == r["to_track"]:
                used_confs.append(c)
            elif v21 and c in confs and (c["kind"], c["version"]) == ("confirm_relink", "1.0.0") and \
                    (c["from_track"], c["to_track"], c["proposed_frame"]) == key and c["frame"] >= r["proposed_frame"]:
                used_confs.append(c)
            else:
                raise ArtifactError(f"relink {r['from_track']}->{r['to_track']}: confirmation not among the user actions")
    used_confs += player
    if len(used_confs) != len(confs) or any(used_confs.count(c) > 1 for c in used_confs):
        raise ArtifactError("a user action applies to nothing (or to two things)")
    frames = doc["frames"]
    if not frames or frames[0].get("frame") != sel["frame"]:
        raise ArtifactError("target frames must start at the selection frame")
    confirmed_at = {(r["to_track"]): r["confirmation"]["frame"] for r in rels if r["outcome"] == "CONFIRMED"}
    proposed = {}
    for r in rels:
        proposed.setdefault((r["to_track"], _relink_kind(r)), []).append(r["proposed_frame"])
    ended_at = {e["track_id"]: e["frame"] for e in ends}
    prev, prev_t = -1, -math.inf
    for fr in frames:
        _keys(fr, ("frame", "t", "state", "reason", "track_id", "box"), "target frame")
        prev = _frame_order(fr, prev)
        where = f"target frame {fr['frame']}"
        if not _num(fr["t"]) or fr["t"] <= prev_t:
            raise ArtifactError(f"{where}: time not strictly increasing")
        prev_t = fr["t"]
        if fr["reason"] not in (_TARGET_REASONS_V213 if v213 else _TARGET_REASONS_V212 if v212 else _TARGET_REASONS_V210 if v210 else _TARGET_REASONS_V24 if v24 else
                                _TARGET_REASONS_V22 if v22 else _TARGET_REASONS_V2).get(fr["state"], set()):
            raise ArtifactError(f"{where}: state {fr['state']!r} with reason {fr['reason']!r}")
        tid, b = fr["track_id"], fr["box"]
        if not isinstance(tid, str):
            raise ArtifactError(f"{where}: every frame names the track it refers to")
        answers = fr["state"] in (TargetState.TARGET.value, TargetState.CANDIDATE.value)
        if answers != (b is not None):
            raise ArtifactError(f"{where}: a box exactly when the answer is TARGET or CANDIDATE")
        if answers and not (isinstance(b, list) and len(b) == 4 and all(_num(v) for v in b) and b[2] > b[0]
                            and b[3] > b[1]):
            raise ArtifactError(f"{where}: bad box")
        if fr["state"] == TargetState.TARGET.value and tid != sel["track_id"] and \
                not (tid in confirmed_at and confirmed_at[tid] <= fr["frame"]) and \
                not any(g <= fr["frame"] for g in reselected.get(tid, [])) and \
                not any(g <= fr["frame"] for g in is_me_at.get(tid, [])) and \
                not any(g <= fr["frame"] for g in bridged_at.get(tid, [])) and \
                not any(g <= fr["frame"] for g in carried_at.get(tid, [])):
            raise ArtifactError(f"{where}: TARGET on {tid}: not the selection, a re-selection, a confirmed relink, "
                                "a bridge or a carry")
        if fr["reason"] == TargetReason.SAM2_CARRY.value and not any(g <= fr["frame"] for g in carried_at.get(tid, [])):
            raise ArtifactError(f"{where}: SAM2_CARRY on {tid} without a carry to it")
        if fr["frame"] in carried_frames and (fr["state"], fr["reason"], fr["track_id"], fr["box"]) != (
                TargetState.TARGET.value, TargetReason.SAM2_CARRY.value, *carried_frames[fr["frame"]]):
            raise ArtifactError(f"{where}: the carry is not reflected in the answer")
        if fr["reason"] == TargetReason.SAM2_BRIDGE.value and not any(g <= fr["frame"] for g in bridged_at.get(tid, [])):
            raise ArtifactError(f"{where}: SAM2_BRIDGE on {tid} without a bridge to it")
        if fr["state"] == TargetState.CANDIDATE.value:
            kind = "reid" if fr["reason"] == TargetReason.REENTRY_REID.value else "predecessor"
            if not any(p <= fr["frame"] for p in proposed.get((tid, kind), [])):
                raise ArtifactError(f"{where}: CANDIDATE {tid} was never proposed ({kind})")
        if fr["reason"] == TargetReason.TRACK_ENDED.value and not (tid in ended_at and ended_at[tid] <= fr["frame"]):
            raise ArtifactError(f"{where}: TRACK_ENDED for {tid} without a recorded end")
    by_frame = {fr["frame"]: fr for fr in frames}
    for tid, fs in bridged_at.items():
        for g in fs:
            if g not in by_frame or by_frame[g]["track_id"] != tid:
                raise ArtifactError(f"bridge to {tid} on frame {g} is not reflected in the answers")
    for tid, fs in reselected.items():
        for g in fs:
            if g not in by_frame or by_frame[g]["track_id"] != tid:
                raise ArtifactError(f"re-selection of {tid} on frame {g} is not reflected in the answers")
    if v21 and doc["gaps"] != gaps_of(frames, rels):
        raise ArtifactError("gaps do not match the frames")
    if v25:
        if not isinstance(doc["reentry_log"], list):
            raise ArtifactError("reentry_log must be a list")
        for e in doc["reentry_log"]:
            _keys(e, _REENTRY_LOG_KEYS + (("exit_excluded",) if v27 else ()), "reentry_log entry")
            if not (isinstance(e["frame"], int) and isinstance(e["offer"], bool) and e["reason"] in _REENTRY_REASONS
                    and (e["offer"] == (e["reason"] is None)) and isinstance(e["candidates"], list)):
                raise ArtifactError(f"bad reentry_log entry at frame {e.get('frame')}")
            if v27 and not (isinstance(e["exit_excluded"], list) and (tc["reentry_exit_edge"] or not e["exit_excluded"])
                            and e["track"] not in e["exit_excluded"]
                            and not set(e["exit_excluded"]) & {c.get("track") for c in e["candidates"]}):
                raise ArtifactError(f"bad reentry_log exit_excluded at frame {e['frame']}")
        if doc["reentry_log"] and not tc["reentry_offer"]:
            raise ArtifactError("reentry_log entries while reentry_offer is false")
    if tracks is None:
        return
    if sha256_doc(tracks) != doc["tracks_sha256"]:
        raise ArtifactError("tracks artifact does not match tracks_sha256")
    if tracks["video"] != doc["video"]:
        raise ArtifactError("target video differs from the tracks video")
    src = [fr for fr in tracks["frames"] if fr["frame"] >= sel["frame"]]
    for tid, fs in bridged_at.items():
        for g in fs:
            tf = next((x for x in src if x["frame"] == g), None)
            t = None if tf is None else next((x for x in tf["tracks"] if x["track_id"] == tid), None)
            if t is None or not (t["state"] == TrackState.ACTIVE.value and t["confirmed"] and
                                 t["identity"] == IdentityState.CERTAIN.value):
                raise ArtifactError(f"bridge to {tid} on frame {g} does not land on an observed, confirmed, CERTAIN box")
    for c in (doc["carries"] if v213 else []):
        cams = [x["camera"]["status"] for x in tracks["frames"] if c["last_target_frame"] < x["frame"] <= c["last"]]
        if any(st in ("CUT", "UNKNOWN") for st in cams):
            raise ArtifactError(f"carry from frame {c['last_target_frame']} crosses a camera break")
    for b in (doc["bridges"] if v212 else []):
        cams = [x["camera"]["status"] for x in tracks["frames"] if b["last_target_frame"] < x["frame"] <= b["frame"]]
        if any(c in ("CUT", "UNKNOWN") for c in cams):
            raise ArtifactError(f"bridge on frame {b['frame']} crosses a camera break")
    for tid, fs in reselected.items():
        for g in fs:
            tf = next((x for x in src if x["frame"] == g), None)
            t = None if tf is None else next((x for x in tf["tracks"] if x["track_id"] == tid), None)
            if t is None or t["state"] != TrackState.ACTIVE.value:
                raise ArtifactError(f"re-selection of {tid} on frame {g} is not an observed box")
    if [(f["frame"], f["t"]) for f in src] != [(f["frame"], f["t"]) for f in frames]:
        raise ArtifactError("target frames differ from the tracks frames after the selection")
    first = next((t for t in src[0]["tracks"] if t["track_id"] == sel["track_id"]), None)
    if first is None or first["state"] != TrackState.ACTIVE.value:
        raise ArtifactError("selection does not name an ACTIVE track on its frame")
    born: Dict[str, dict] = {}
    for tf in tracks["frames"]:
        for t in tf["tracks"]:
            born.setdefault(t["track_id"], {"frame": tf["frame"], "t": tf["t"], "pp": t["possible_predecessors"]})
    for e in ends:
        tf = next((x for x in src if x["frame"] == e["frame"]), None)
        if tf is None or [e["track_id"], e["reason"]] not in tf["ended"]:
            raise ArtifactError(f"track_end {e} not in the tracks artifact")
    t_of = {tf["frame"]: tf["t"] for tf in tracks["frames"]}
    for r in rels:
        b = born.get(r["to_track"])
        reid = _relink_kind(r) == "reid"
        if b is None or (not reid and r["from_track"] not in b["pp"]) or \
                not (r["lost_frame"] < b["frame"] <= r["proposed_frame"]):
            raise ArtifactError(f"relink {r['from_track']}->{r['to_track']}: not supported by the tracks artifact")
        t0 = t_of[r["lost_frame"]]
        if abs((b["t"] - t0) - r["gap_s"]) > 1e-5:
            raise ArtifactError(f"relink {r['from_track']}->{r['to_track']}: gap_s disagrees with the tracks")
        if reid:
            continue                      # re-ID offers are checked against the embeddings below
        rivals = [k for k, v in born.items() if k != r["to_track"] and r["from_track"] in v["pp"]
                  and r["lost_frame"] < v["frame"] <= r["proposed_frame"] and v["t"] - t0 <= tc["relink_max_gap_s"] + 1e-9]
        if rivals:
            raise ArtifactError(f"relink {r['from_track']}->{r['to_track']}: not the only candidate ({rivals})")
    if embeddings is not None and v24:
        _check_reid_offers(doc, rels, embeddings, v25, tc if v26 else None)
    if v27 and tc["reentry_exit_edge"]:
        _check_exit_side(doc, rels, tracks, tc)
    taps = sorted([(sel["frame"], sel["track_id"])] + [(g, tid) for tid, fs in reselected.items() for g in fs])
    if v210:
        _check_confirmations_against_tracks(doc, tracks, src, frames)
    for k, (tf, fr) in enumerate(zip(src, frames)):
        if fr["reason"] == TargetReason.USER_VOUCHED.value:
            _check_vouched(tc, src, frames, k, taps)
        elif fr["reason"] in (TargetReason.PLAYER_CONFIRMED.value, TargetReason.GALLERY_REID.value):
            pass                                  # checked by _check_confirmations_against_tracks
        elif fr["reason"] == TargetReason.SAM2_CARRY.value and fr["frame"] in carried_frames:
            tr = next((t for t in tf["tracks"] if t["track_id"] == fr["track_id"]), None)
            if not (tr is not None and tr["state"] == TrackState.ACTIVE.value and tr["source"] == "OBSERVED"
                    and [round(v, 3) for v in tr["box"]] == [round(v, 3) for v in fr["box"]]):
                raise ArtifactError(f"frame {tf['frame']}: SAM2_CARRY not on an observed box of {fr['track_id']}")
        elif fr["state"] in (TargetState.TARGET.value, TargetState.CANDIDATE.value):
            tr = next((t for t in tf["tracks"] if t["track_id"] == fr["track_id"]), None)
            if not (tr is not None and tr["state"] == TrackState.ACTIVE.value and tr["confirmed"]
                    and tr["identity"] == IdentityState.CERTAIN.value and tr["box"] == fr["box"]):
                raise ArtifactError(f"frame {tf['frame']}: {fr['state']} not backed by an ACTIVE, confirmed, CERTAIN "
                                    "track box")


def _check_confirmation_log(doc: dict, player: List[dict], tc: dict) -> None:
    """2.10.0 structure: one log entry per player_confirmation (in action order), statuses consistent with the
    conflicts and revocations, gallery entries only from APPLIED IS_ME frames, gallery re-ID log well formed."""
    from .identity.confirmation import CONFLICT_REASONS, PLAYER_CONFIRMATION
    log = doc["confirmation_log"]
    if not isinstance(log, list):
        raise ArtifactError("confirmation_log must be a list")
    recs = [c for c in player if (c["kind"], c["version"]) == PLAYER_CONFIRMATION]
    revs = {c["confirmation_id"]: c for c in player if (c["kind"], c["version"]) != PLAYER_CONFIRMATION}
    if [e.get("record") if isinstance(e, dict) else None for e in log] != recs:
        raise ArtifactError("confirmation_log must hold one entry per player confirmation, in action order")
    by_id = {}
    for e in log:
        _keys(e, _CLOG_KEYS, "confirmation_log entry")
        cid = e["confirmation_id"]
        by_id[cid] = e
        if cid != e["record"]["confirmation_id"] or e["status"] not in ("APPLIED", "CONFLICT", "REVOKED"):
            raise ArtifactError(f"confirmation {cid}: bad id / status")
        if (e["status"] == "REVOKED") != (cid in revs) or \
                (e["status"] == "REVOKED" and e["revocation"] != revs[cid]) or \
                (e["status"] != "REVOKED" and e["revocation"] is not None):
            raise ArtifactError(f"confirmation {cid}: revocation disagrees with the user actions")
        if (e["status"] == "CONFLICT") != bool(e["conflicts"]) or \
                any(c.get("reason") not in CONFLICT_REASONS for c in e["conflicts"]):
            raise ArtifactError(f"confirmation {cid}: CONFLICT exactly when conflicts are listed")
        is_me_applied = e["status"] == "APPLIED" and e["record"]["verdict"] == "IS_ME"
        if not isinstance(e["gallery_crops"], int) or (e["gallery_crops"] and not is_me_applied):
            raise ArtifactError(f"confirmation {cid}: gallery crops only from an applied IS_ME")
    gal = doc["gallery"]
    _keys(gal, ("human_confirmed",), "gallery")
    counts: Dict[str, int] = {}
    for g in gal["human_confirmed"]:
        _keys(g, ("confirmation_id", "track_id", "frame", "box"), "gallery entry")
        e = by_id.get(g["confirmation_id"])
        if e is None or e["status"] != "APPLIED" or e["record"]["verdict"] != "IS_ME" or \
                g["track_id"] != e["record"]["track_id"] or \
                not e["record"]["frame"] <= g["frame"] <= e["record"]["frame_end"]:
            raise ArtifactError(f"gallery entry {g!r} is not a frame of an applied IS_ME confirmation")
        counts[g["confirmation_id"]] = counts.get(g["confirmation_id"], 0) + 1
    if any(counts.get(cid, 0) != e["gallery_crops"] for cid, e in by_id.items()):
        raise ArtifactError("gallery entries disagree with the confirmations' gallery_crops")
    for r in doc["gallery_reid_log"]:
        _keys(r, _GREID_KEYS, "gallery_reid_log entry")
        if r["resolved_frame"] is not None and not (tc["gallery_reid_resolve"] and tc["reid_resolve_enabled"]):
            raise ArtifactError("gallery re-ID resolution while gallery_reid_resolve / reid_resolve is off")


def _check_confirmations_against_tracks(doc: dict, tracks: dict, src: List[dict], frames: List[dict]) -> None:
    """2.10.0 with the tracks: every non-revoked confirmation names one episode of a track observed on its first
    frame; PLAYER_CONFIRMED only on frames an applied IS_ME covers (its range; with confirmation_scope "episode" the
    rest of its episode), GALLERY_REID only on an
    episode the gallery re-ID log resolved (from its frame), PLAYER_REJECTED exactly on episodes an applied NOT_ME
    covers, and never a TARGET there; PLAYER_CONFIRMED / GALLERY_REID boxes are the ACTIVE, confirmed track's box."""
    tf_of = {tf["frame"]: tf for tf in tracks["frames"]}
    order = [tf["frame"] for tf in tracks["frames"]]

    def track_at(f: int, tid: str) -> Optional[dict]:
        tf = tf_of.get(f)
        return None if tf is None else next((t for t in tf["tracks"] if t["track_id"] == tid), None)

    episode_scope = doc["target_config"]["confirmation_scope"] == "episode"
    is_me: Dict[Tuple[str, int], List[Tuple[int, float]]] = {}
    not_me: Dict[Tuple[str, int], int] = {}
    for e in doc["confirmation_log"]:
        if e["status"] == "REVOKED":
            continue
        rec = e["record"]
        if rec["frame"] not in tf_of or rec["frame_end"] not in tf_of:
            raise ArtifactError(f"confirmation {e['confirmation_id']}: frames not in the tracks")
        span = order[order.index(rec["frame"]):order.index(rec["frame_end"]) + 1]
        trs = [track_at(f, rec["track_id"]) for f in span]
        if any(t is None for t in trs) or trs[0]["state"] != TrackState.ACTIVE.value or \
                any(t["uncertain_episodes"] != e["episode"] for t in trs):
            raise ArtifactError(f"confirmation {e['confirmation_id']}: not one episode of an observed track")
        if e["status"] == "APPLIED":
            key = (rec["track_id"], e["episode"])
            if rec["verdict"] == "IS_ME":
                is_me.setdefault(key, []).append((rec["frame"], math.inf if episode_scope else rec["frame_end"]))
            else:
                not_me[key] = min(not_me.get(key, rec["frame"]), rec["frame"])
    resolved = {(r["track_id"], r["episode"]): r["resolved_frame"] for r in doc["gallery_reid_log"]
                if r["resolved_frame"] is not None}
    for fr in frames:
        t = track_at(fr["frame"], fr["track_id"])
        key = None if t is None else (fr["track_id"], t["uncertain_episodes"])
        where = f"target frame {fr['frame']}"
        if fr["reason"] in (TargetReason.PLAYER_CONFIRMED.value, TargetReason.GALLERY_REID.value):
            if fr["reason"] == TargetReason.PLAYER_CONFIRMED.value:
                backed = any(a <= fr["frame"] <= b for a, b in is_me.get(key, []))
            else:
                backed = key in resolved and resolved[key] <= fr["frame"]
            if key is None or not backed or not (
                    t["state"] == TrackState.ACTIVE.value and t["confirmed"] and t["box"] == fr["box"]):
                raise ArtifactError(f"{where}: {fr['reason']} not backed by a confirmed episode / track box")
        if key is not None and key in not_me and not_me[key] <= fr["frame"]:
            if fr["state"] == TargetState.TARGET.value:
                raise ArtifactError(f"{where}: TARGET on an episode the player said NOT_ME for")
        if fr["reason"] == TargetReason.PLAYER_REJECTED.value and not (key in not_me and not_me[key] <= fr["frame"]):
            raise ArtifactError(f"{where}: PLAYER_REJECTED without an applied NOT_ME")


def _relink_kind(r: dict) -> str:
    return r["evidence"].get("kind", "predecessor") if isinstance(r.get("evidence"), dict) else "predecessor"


_EVIDENCE_KEYS = {"predecessor": ("kind", "possible_predecessors", "candidates"),
                  "reid": ("kind", "similarity", "second_similarity", "candidates")}
_EVIDENCE_KEYS_V25 = {"predecessor": ("kind", "possible_predecessors", "candidates"),
                      "reid": ("kind", "similarity", "position", "combined", "position_informative", "second_combined",
                               "candidates")}
_REENTRY_LOG_KEYS = ("frame", "from_track", "offer", "reason", "track", "appearance", "position",
                     "position_informative", "position_reason", "combined", "second_combined", "margin",
                     "reverse_second_combined", "candidates")
_REENTRY_REASONS = (None, "NO_SIGNATURE", "NO_CANDIDATE", "BELOW_MIN_SIMILARITY", "MARGIN", "NOT_MUTUAL")


def _cos(a, b) -> Optional[float]:
    if a is None or b is None:
        return None
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b)) / max(na * nb, 1e-12)


def _check_exit_side(doc: dict, rels: List[dict], tracks: dict, tc: dict) -> None:
    """2.7.0: every re-ID offer passes the exit-side rule, recomputed from the tracks."""
    from .identity.reid import ReentryContext, exit_side     # lazy: reid imports this module
    ctx = None
    for r in rels:
        if _relink_kind(r) != "reid":
            continue
        ctx = ctx or ReentryContext.of(tracks)
        idx = {fr["frame"]: i for i, fr in enumerate(ctx.frames)}
        li = idx.get(r["lost_frame"])
        if li is None or (r["from_track"], li) not in ctx.box_at or r["to_track"] not in ctx.birth:
            raise ArtifactError(f"relink {r['from_track']}->{r['to_track']}: lost frame / offered track not in tracks")
        ex = exit_side(ctx, r["from_track"], li, r["to_track"])
        if ex["status"] == "off_screen" and ex["edge_dist"] > tc["reentry_exit_edge_max_frac"] + 1e-9:
            raise ArtifactError(f"relink {r['from_track']}->{r['to_track']}: offered track was born "
                                f"{ex['edge_dist']:.3f} from the side the player left by ({ex['side']})")


def _check_reid_offers(doc: dict, rels: List[dict], emb: dict, v25: bool = False, tc26: Optional[dict] = None
                       ) -> None:
    """Every re-ID offer's appearance similarity (lost track's last vs offered track's first signature); for 2.4.0
    also the appearance runner-up (2.5.0 ranks by appearance + position, checked for consistency in the structure)."""
    if sha256_doc(emb) != doc["embeddings_sha256"]:
        raise ArtifactError("embeddings document does not match embeddings_sha256")
    if emb["tracks_sha256"] != doc["tracks_sha256"]:
        raise ArtifactError("embeddings were made from a different tracks document")
    sig = emb["tracks"]
    for r in rels:
        if _relink_kind(r) != "reid":
            continue
        ev = r["evidence"]
        if tc26 is not None and tc26["reentry_signature"] == "set":
            if emb["schema_version"] == "1.0.0":
                raise ArtifactError("set signatures need spana.track_embeddings 1.1.0")
            from .identity.reid import set_similarity           # lazy: reid imports this module
            a = sig.get(r["from_track"], {}).get("last_crops") or []
            sims = {}
            for c in ev["candidates"]:
                b = sig.get(c, {}).get("first_crops") or []
                if tc26["reentry_wait_samples"] > 0:
                    b = [x for x in b if x["frame"] <= r["proposed_frame"]]
                    if len(b) < tc26["reentry_wait_samples"]:
                        b = []
                sims[c] = set_similarity(a, b)
        else:
            last = sig.get(r["from_track"], {}).get("last")
            sims = {c: _cos(last, sig.get(c, {}).get("first")) for c in ev["candidates"]}
        best = sims.get(r["to_track"])
        if v25:
            if best is None or abs(best - ev["similarity"]) > 1e-4:
                raise ArtifactError(f"relink {r['from_track']}->{r['to_track']}: re-ID similarity disagrees with the "
                                    "embeddings")
            continue
        others = [v for c, v in sims.items() if c != r["to_track"] and v is not None]
        second, claimed = (max(others) if others else None), ev["second_similarity"]
        second_ok = (second is None and claimed is None) or \
            (second is not None and claimed is not None and abs(second - claimed) <= 1e-4)
        if best is None or abs(best - ev["similarity"]) > 1e-4 or not second_ok:
            raise ArtifactError(f"relink {r['from_track']}->{r['to_track']}: re-ID similarities disagree with the "
                                "embeddings")


def _doubt_only(t: dict) -> bool:
    return t["identity"] != IdentityState.CERTAIN.value and bool(t.get("identity_doubt")) and not t["identity_rivals"]


def _check_vouched(tc: dict, src: List[dict], frames: List[dict], k: int, taps: List[tuple]) -> None:
    """A USER_VOUCHED answer at index k: the latest tap at or before it is on this track, made while the track was
    doubt-only; from that tap to now the track never had a rival and stayed in the same uncertainty episode, and
    the answered track did not change (CANDIDATE offers in between excepted); now it is ACTIVE, confirmed and
    doubt-only with the answer's box."""
    fr, tid = frames[k], frames[k]["track_id"]
    where = f"frame {fr['frame']}: USER_VOUCHED"
    if not tc.get("tap_vouches_doubt"):
        raise ArtifactError(f"{where} while tap_vouches_doubt is false")
    g = max((g for g, _ in taps if g <= fr["frame"]), default=None)
    if g is None or (g, tid) not in taps:
        raise ArtifactError(f"{where}: the latest tap is not on {tid}")
    first = next(j for j, x in enumerate(src) if x["frame"] == g)
    episodes = None
    for j in range(first, k + 1):
        t = next((x for x in src[j]["tracks"] if x["track_id"] == tid), None)
        if t is None or t["identity_rivals"]:
            raise ArtifactError(f"{where}: {tid} gone or with a rival since the tap")
        if j == first:
            if not _doubt_only(t):
                raise ArtifactError(f"{where}: {tid} was not doubt-only when tapped")
            episodes = t["uncertain_episodes"]
        elif t["uncertain_episodes"] != episodes:
            raise ArtifactError(f"{where}: {tid} entered a new uncertainty episode since the tap")
        if frames[j]["track_id"] != tid and frames[j]["state"] != TargetState.CANDIDATE.value:
            raise ArtifactError(f"{where}: the answered track changed since the tap")
    if not (t["state"] == TrackState.ACTIVE.value and t["confirmed"] and _doubt_only(t) and t["box"] == fr["box"]):
        raise ArtifactError(f"{where}: not backed by an ACTIVE, confirmed, doubt-only track box")


# ----------------------------------------------------------------------------- helpers
def _num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _keys(obj: Any, keys: Sequence[str], where: str) -> None:
    if not isinstance(obj, dict) or set(obj) != set(keys):
        got = sorted(obj) if isinstance(obj, dict) else type(obj).__name__
        raise ArtifactError(f"{where}: keys {got} != {sorted(keys)}")


def _header(doc: Any, schema: tuple, keys: Sequence[str]) -> None:
    _keys(doc, keys, "document")
    if (doc["schema"], doc["schema_version"]) != schema:
        raise ArtifactError(f"schema {doc['schema']}/{doc['schema_version']} != {schema[0]}/{schema[1]}")


def _frame_order(fr: Dict[str, Any], prev: int) -> int:
    if not isinstance(fr["frame"], int) or fr["frame"] <= prev:
        raise ArtifactError(f"frames not strictly increasing at {fr.get('frame')!r}")
    return fr["frame"]


EMBEDDINGS_SCHEMA = ("spana.track_embeddings", "1.1.0")
EMBEDDINGS_VERSIONS = ("1.0.0", "1.1.0")


def validate_track_embeddings(doc: Any, tracks: Optional[dict] = None) -> None:
    """spana.track_embeddings 1.0.0 (spana.identity.reid): per track a `first` / `last` re-ID signature (unit vector
    of the model's dimension, or null when the track had no clean crop) and the frames embedded. 1.1.0 adds per end
    `first_crops` / `last_crops`: the crop set [{frame, quality in (0, 1], emb}], frames strictly increasing. With
    the source tracks: same tracks hash, and every embedded frame is a confirmed, CERTAIN observation of that track."""
    _keys(doc, ("schema", "schema_version", "provenance", "video", "tracks_sha256", "model", "reid_config", "tracks"),
          "document")
    if doc["schema"] != EMBEDDINGS_SCHEMA[0] or doc["schema_version"] not in EMBEDDINGS_VERSIONS:
        raise ArtifactError(f"schema {doc['schema']}/{doc['schema_version']} is not a known track_embeddings version")
    v11 = doc["schema_version"] == "1.1.0"
    _keys(doc["model"], ("name", "version", "sha256", "embedding_dim"), "model")
    dim = doc["model"]["embedding_dim"]
    if not (isinstance(dim, int) and dim > 0) or not isinstance(doc["tracks"], dict):
        raise ArtifactError("bad embeddings model / tracks")
    for tid, row in doc["tracks"].items():
        _keys(row, ("first", "last", "first_frames", "last_frames") +
              (("first_crops", "last_crops") if v11 else ()), f"embeddings {tid}")
        for end in ("first", "last"):
            if v11:
                cs = row[f"{end}_crops"]
                if not isinstance(cs, list):
                    raise ArtifactError(f"embeddings {tid}: bad {end}_crops")
                prev = -1
                for c in cs:
                    _keys(c, ("frame", "quality", "emb"), f"embeddings {tid} {end}_crops")
                    if not (isinstance(c["frame"], int) and c["frame"] > prev and _num(c["quality"]) and
                            0.0 < c["quality"] <= 1.0 and isinstance(c["emb"], list) and len(c["emb"]) == dim and
                            all(_num(x) for x in c["emb"])):
                        raise ArtifactError(f"embeddings {tid}: bad crop in {end}_crops")
                    prev = c["frame"]
            v, fs = row[end], row[f"{end}_frames"]
            if not (isinstance(fs, list) and all(isinstance(f, int) for f in fs) and fs == sorted(fs)):
                raise ArtifactError(f"embeddings {tid}: bad {end}_frames")
            if v is None:
                continue
            if not (isinstance(v, list) and len(v) == dim and all(_num(x) for x in v) and fs):
                raise ArtifactError(f"embeddings {tid}: bad {end} signature")
            if abs(math.sqrt(sum(x * x for x in v)) - 1.0) > 1e-3:
                raise ArtifactError(f"embeddings {tid}: {end} signature is not unit length")
    if tracks is None:
        return
    if sha256_doc(tracks) != doc["tracks_sha256"] or tracks["video"] != doc["video"]:
        raise ArtifactError("embeddings were made from a different tracks document")
    obs = {}
    for fr in tracks["frames"]:
        for t in fr["tracks"]:
            if t["source"] == PositionSource.OBSERVED.value and t["confirmed"] and \
                    t["identity"] == IdentityState.CERTAIN.value:
                obs.setdefault(t["track_id"], set()).add(fr["frame"])
    for tid, row in doc["tracks"].items():
        crop_frames = [c["frame"] for e in ("first_crops", "last_crops") for c in row.get(e, [])]
        if not set(row["first_frames"] + row["last_frames"] + crop_frames) <= obs.get(tid, set()):
            raise ArtifactError(f"embeddings {tid}: a sample is not a confirmed, CERTAIN observation of the track")


# ----------------------------------------------------------------------------- ball
BALL_SCHEMA = ("spana.ball", "1.5.0")
BALL_ACCEPTED = ("1.0.0", "1.1.0", "1.2.0", "1.3.0", "1.4.0", "1.5.0")   # 1.0.0: no LOST SPARSE_OBSERVATIONS; < 1.2.0: no
#   tracks_sha256; < 1.3.0: no per-frame sightings / camera_affine; < 1.4.0: no sighting on_grass / grass_config;
#   < 1.5.0: no sighting player_gap
_BALL_SIGHTING_KEYS = ("hypothesis", "center", "diameter", "score", "rejoin_d")
_BALL_FRAME_KEYS = ("frame", "t", "camera_status", "state", "reason", "hypothesis", "center", "diameter",
                    "confidence", "contested", "candidates", "confirmed_live")
_BALL_HYP_KEYS = ("hypothesis", "first_frame", "last_observed_frame", "observed_frames", "confirmed_frame",
                  "end_frame", "end_reason")
_BALL_REASONS = {"OBSERVED": {"SINGLE_CONFIRMED", "CONTINUING"}, "PREDICTED": {"SHORT_GAP"},
                 "LOST": {"NO_CONFIRMED_BALL", "GAP_TOO_LONG", "PREDICTED_OUTSIDE", "CAMERA_DISCONTINUITY",
                          "SPARSE_OBSERVATIONS"},
                 "AMBIGUOUS": {"RIVAL_CANDIDATES", "SELECTED_HIDDEN_RIVAL"}}
_BALL_ENDS = (None, "UNCONFIRMED_EXPIRED", "LOST_EXPIRED", "CAMERA_DISCONTINUITY")


def is_ball_view(ddoc: dict) -> bool:
    return isinstance(ddoc.get("model"), dict) and "ball_view" in ddoc["model"]


def ball_frame(bf, oc: OutputConfig, on_grass: Optional[Sequence[bool]] = None,
               player_gap: Optional[Sequence[float]] = None) -> dict:
    """on_grass: per sighting of bf.sightings (same order), is its centre on the grass mask; None = not measured.
    player_gap: per sighting, pixels to the nearest observed player box; None = not measured (no player tracks)."""
    r = lambda v, n: None if v is None else round(v, n)   # noqa: E731
    if on_grass is not None and len(on_grass) != len(bf.sightings):
        raise ArtifactError(f"frame {bf.frame_index}: on_grass must have one entry per sighting")
    if player_gap is not None and len(player_gap) != len(bf.sightings):
        raise ArtifactError(f"frame {bf.frame_index}: player_gap must have one entry per sighting")
    return {"frame": bf.frame_index, "t": round(bf.time_s, 6), "camera_status": bf.camera_status.value,
            "state": bf.state.value, "reason": bf.reason.value, "hypothesis": bf.hypothesis,
            "center": None if bf.center is None else [round(v, oc.box_decimals) for v in bf.center],
            "diameter": r(bf.diameter, oc.box_decimals), "confidence": r(bf.confidence, oc.score_decimals),
            "contested": bf.contested, "candidates": bf.candidates, "confirmed_live": bf.confirmed_live,
            "sightings": [{"hypothesis": h, "center": [round(x, oc.box_decimals), round(y, oc.box_decimals)],
                           "diameter": round(d, oc.box_decimals), "score": round(s, oc.score_decimals),
                           "rejoin_d": None if rj is None else round(rj, 3),
                           "on_grass": None if on_grass is None else bool(on_grass[k]),
                           "player_gap": None if player_gap is None else round(float(player_gap[k]), oc.box_decimals)}
                          for k, (h, x, y, d, s, rj) in enumerate(bf.sightings)],
            "camera_affine": [[round(v, 6) for v in row] for row in bf.camera_affine]}


def ball_hypothesis_rows(summaries) -> List[dict]:
    return [{k: getattr(s, k) for k in _BALL_HYP_KEYS} for s in summaries]


def _check_ball_sightings(fr: dict, hyps: dict, grass: Optional[bool] = None,
                          players: Optional[bool] = None) -> None:
    """grass: None = a 1.3.0 frame (no on_grass key); True / False = 1.4.0+ with / without a measured grass mask.
    players: None = before 1.5.0 (no player_gap key); True / False = 1.5.0 made with / without player tracks."""
    where = f"frame {fr['frame']}"
    a = fr["camera_affine"]
    if not (isinstance(a, list) and len(a) == 2 and all(isinstance(r, list) and len(r) == 3 and all(map(_num, r))
                                                        for r in a)):
        raise ArtifactError(f"{where}: bad camera_affine")
    if fr["camera_status"] != CameraStatus.OK.value and a != [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]:
        raise ArtifactError(f"{where}: camera_affine must be the identity unless the camera is OK")
    s = fr["sightings"]
    if not isinstance(s, list) or len(s) > fr["candidates"]:
        raise ArtifactError(f"{where}: sightings must be a list of at most `candidates` entries")
    ids = []
    for x in s:
        _keys(x, _BALL_SIGHTING_KEYS + (() if grass is None else ("on_grass",))
              + (() if players is None else ("player_gap",)), f"{where} sighting")
        if players is not None and (_num(x["player_gap"]) and x["player_gap"] >= 0 if players
                                    else x["player_gap"] is None) is not True:
            raise ArtifactError(f"{where}: sighting player_gap must be a distance >= 0 with tracks_sha256, null without")
        if grass is not None and (isinstance(x["on_grass"], bool) if grass else x["on_grass"] is None) is not True:
            raise ArtifactError(f"{where}: sighting on_grass must be true / false with a grass_config, null without")
        h = hyps.get(x["hypothesis"])
        if h is None or not h["first_frame"] <= fr["frame"] <= h["last_observed_frame"]:
            raise ArtifactError(f"{where}: sighting of an unknown hypothesis, or outside its observed span")
        if not (isinstance(x["center"], list) and len(x["center"]) == 2 and all(map(_num, x["center"]))
                and _num(x["diameter"]) and x["diameter"] > 0 and _num(x["score"]) and 0.0 <= x["score"] <= 1.0
                and (x["rejoin_d"] is None or (_num(x["rejoin_d"]) and x["rejoin_d"] >= 0))):
            raise ArtifactError(f"{where}: bad sighting {x!r}")
        ids.append(x["hypothesis"])
    if ids != sorted(set(ids)):
        raise ArtifactError(f"{where}: sightings must be sorted by hypothesis, one per hypothesis")
    if fr["state"] == "OBSERVED":
        own = [x for x in s if x["hypothesis"] == fr["hypothesis"]]
        if not own or own[0]["center"] != fr["center"]:
            raise ArtifactError(f"{where}: an OBSERVED answer must be one of the frame's sightings")


def validate_ball(doc: Any, detections: Optional[dict] = None) -> None:
    """spana.ball 1.5.0 (1.0.0 - 1.4.0 still accepted). With the source detections: same hash, same frames, candidate
    counts match."""
    version = doc.get("schema_version") if isinstance(doc, dict) else None
    _header(doc, (BALL_SCHEMA[0], version if version in BALL_ACCEPTED else BALL_SCHEMA[1]),
            ("schema", "schema_version", "provenance", "video", "detections_sha256", "ball_config", "frames",
             "hypotheses") + (("tracks_sha256",) if version not in ("1.0.0", "1.1.0") else ())
            + (("grass_config",) if version not in ("1.0.0", "1.1.0", "1.2.0", "1.3.0") else ()))
    if doc.get("tracks_sha256") is not None and not isinstance(doc["tracks_sha256"], str):
        raise ArtifactError("tracks_sha256 must be a sha256 string or null")
    if not doc["frames"]:
        raise ArtifactError("ball artifact has no frames")
    hyps = {}
    for h in doc["hypotheses"]:
        _keys(h, _BALL_HYP_KEYS, "hypothesis")
        if h["end_reason"] not in _BALL_ENDS or (h["end_reason"] is None) != (h["end_frame"] is None):
            raise ArtifactError(f"hypothesis {h['hypothesis']}: bad end {h['end_reason']!r} / {h['end_frame']!r}")
        if not (isinstance(h["observed_frames"], int) and h["observed_frames"] >= 1
                and h["first_frame"] <= h["last_observed_frame"]):
            raise ArtifactError(f"hypothesis {h['hypothesis']}: bad observation span")
        hyps[h["hypothesis"]] = h
    if len(hyps) != len(doc["hypotheses"]):
        raise ArtifactError("duplicate hypothesis ids")
    prev, prev_t = -1, -math.inf
    cams = {c.value for c in CameraStatus} - {CameraStatus.CARRIED.value}   # CARRIED is the player tracker's only
    v13 = version not in ("1.0.0", "1.1.0", "1.2.0")
    grass = None
    if v13 and version != "1.3.0":
        grass = doc["grass_config"] is not None
        if grass:
            import dataclasses as _dc
            from .config import BallGrassConfig, ConfigError
            _keys(doc["grass_config"], [f.name for f in _dc.fields(BallGrassConfig)], "grass_config")
            try:
                BallGrassConfig(**{k: tuple(v) if isinstance(v, list) else v
                                   for k, v in doc["grass_config"].items()}).validate()
            except (ConfigError, TypeError) as e:
                raise ArtifactError(f"grass_config: {e}") from e
    players = None if not v13 or version in ("1.3.0", "1.4.0") else doc["tracks_sha256"] is not None
    frame_keys = _BALL_FRAME_KEYS + (("sightings", "camera_affine") if v13 else ())
    for fr in doc["frames"]:
        _keys(fr, frame_keys, "ball frame")
        prev = _frame_order(fr, prev)
        if v13:
            _check_ball_sightings(fr, hyps, grass, players)
        if not (_num(fr["t"]) and fr["t"] > prev_t):
            raise ArtifactError(f"frame {fr['frame']}: time not increasing")
        prev_t = fr["t"]
        st, why = fr["state"], fr["reason"]
        if fr["camera_status"] not in cams or st not in _BALL_REASONS or why not in _BALL_REASONS[st] or \
                (version == "1.0.0" and why == "SPARSE_OBSERVATIONS"):
            raise ArtifactError(f"frame {fr['frame']}: bad camera / state / reason {fr['camera_status']!r} {st!r} "
                                f"{why!r}")
        answered = st in ("OBSERVED", "PREDICTED")
        fields_ = (fr["hypothesis"], fr["center"], fr["diameter"], fr["confidence"])
        if answered != all(v is not None for v in fields_) or (not answered and any(v is not None for v in fields_)):
            raise ArtifactError(f"frame {fr['frame']}: {st} needs hypothesis / center / diameter / confidence "
                                f"{'set' if answered else 'null'}")
        if answered:
            h = hyps.get(fr["hypothesis"])
            if h is None or h["confirmed_frame"] is None or h["confirmed_frame"] > fr["frame"]:
                raise ArtifactError(f"frame {fr['frame']}: answer on an unknown or unconfirmed hypothesis")
            if not (isinstance(fr["center"], list) and len(fr["center"]) == 2 and all(map(_num, fr["center"]))
                    and _num(fr["diameter"]) and fr["diameter"] > 0 and 0.0 <= fr["confidence"] <= 1.0):
                raise ArtifactError(f"frame {fr['frame']}: bad center / diameter / confidence")
        if fr["contested"] and st != "OBSERVED":
            raise ArtifactError(f"frame {fr['frame']}: only an OBSERVED answer can be contested")
        if not all(isinstance(fr[k], int) and not isinstance(fr[k], bool) and fr[k] >= 0
                   for k in ("candidates", "confirmed_live")):
            raise ArtifactError(f"frame {fr['frame']}: bad counts")
    if detections is not None:
        if doc["detections_sha256"] != sha256_doc(detections):
            raise ArtifactError("ball artifact was made from different detections")
        det = {f["frame"]: len(f["detections"]) for f in detections["frames"]}
        if [f["frame"] for f in doc["frames"]] != sorted(det):
            raise ArtifactError("ball frames differ from the detection frames")
        if any(f["candidates"] != det[f["frame"]] for f in doc["frames"]):
            raise ArtifactError("candidate counts differ from the detections")


# ----------------------------------------------------------------------------- teams
TEAMS_SCHEMA = ("spana.teams", "1.13.0")   # 1.1.0: + reason COLOUR_OUTLIER, model reason CLUSTERS_OVERLAP,
TEAMS_VERSIONS = ("1.0.0", "1.1.0", "1.2.0", "1.3.0", "1.4.0", "1.5.0", "1.6.0", "1.7.0", "1.8.0", "1.9.0", "1.10.0",
                  "1.11.0", "1.12.0", "1.13.0", "1.14.0")
TEAMS_SLOTS_VERSION = "1.6.0"             # written only by spana.teams.keeper_side (keeper side from slot) from 1.5.0
TEAMS_SLOTS_VERSIONS = {"1.5.0": "1.6.0", "1.7.0": "1.8.0", "1.9.0": "1.10.0",
                        "1.11.0": "1.12.0", "1.13.0": "1.14.0"}       # keeper-sides input -> output version
#   1.13.0 (decision 2026-12-15, team.kit_looks): + segment key kit_looks (null or {reason_before, look_distance,
#   other_team_distance, not_a_player_distance, votes, frames}): a TEAM answer on a segment that was UNKNOWN
#   COLOUR_OUTLIER(_NO_ROLE), from each team's looks learned on its own decided players (chroma only, this match);
#   + model key kit_looks (null, or the looks summary {space, not_a_player_looks, TEAM_A, TEAM_B}) beside the fitted
#   clusters. 1.14.0 = 1.13.0 after keeper-sides.
#   1.11.0 (decision 2026-12-14, team.crowd_answers): + segment key crowd (null or {rule AGREEMENT | CHOICE,
#   candidates}): a TEAM answer on an uncertain stretch from the team every candidate shares, or from the stretch's
#   kit votes choosing between candidates of both teams. 1.12.0 = 1.11.0 after keeper-sides.
#   1.9.0 (decision 2026-12-14, team.start_fill): + segment key start_fill (bool): the rows of a track before its first
#   segment, all identity CERTAIN with no uncertainty episode or rival and a camera status allowing kit evidence, take
#   that segment's rule-4 TEAM_A / TEAM_B; no evidence of their own. 1.10.0 = 1.9.0 after keeper-sides.
#   1.7.0 (decision 2026-12-14, team.short_segments): + segment key short_evidence (bool): a TEAM_A / TEAM_B answer
#   of a segment with too few clean frames whose >= min_votes evidence frames ALL vote that team. Never a role.
#   1.8.0 = 1.7.0 + the keeper_slots block and role_slot of 1.6.0 (keeper-sides on a 1.7.0 document).  # team_config roles_enabled (no role answer when false).
#   1.2.0 (decision 2026-12-10): role answers are GK_A / GK_B / REFEREE_OTHER (GOALKEEPER / REFEREE no longer
#   written); + segment key role_position (the goalkeeper-side votes, or null); + reason ROLE_POSITION_UNSURE.
#   1.0.0 and 1.1.0 still validate with their own labels.
#   1.3.0 (decision 2026-12-10): + segment key identity (CERTAIN / UNCERTAIN). An UNCERTAIN segment is a run of
#   confirmed IDENTITY_UNCERTAIN rows of one episode count and rival set; it is TEAM_A / TEAM_B / UNKNOWN only.
#   1.4.0 (decision 2026-12-10): + segment key partial_evidence_frames (how many of evidence_frames are partial:
#   read from the part of an overlapped box's torso band that no other detection box covers). A segment that
#   used partial evidence is TEAM_A / TEAM_B / UNKNOWN only (never a role).
_TEAMS_ROLES_OLD = ("GOALKEEPER", "REFEREE")
_TEAMS_ROLES_NEW = ("GK_A", "GK_B", "REFEREE_OTHER")
_TEAMS_INPUT_KEYS = ("clip", "video_sha256", "tracks_sha256", "detections_sha256")
_TEAMS_MODEL_KEYS = ("status", "reason", "clusters", "separation", "trimmed_segments", "outlier_segments")
_TEAMS_MODEL_REASONS = {"FITTED": (None,), "ABSTAIN": ("TOO_FEW_SEGMENTS", "CLUSTERS_NOT_SEPARATED", "CLUSTERS_OVERLAP",
                                                       "CLUSTER_TOO_SMALL")}
_TEAMS_SEG_KEYS = ("frame", "frame_end", "label", "reasons", "evidence_frames", "votes", "dist", "role_hint_share")


def validate_teams(doc: Any, tracks_by_clip: Optional[Dict[str, dict]] = None) -> None:
    """spana.teams 1.2.0 (1.0.0 and 1.1.0 still validate). With the clips' tracks documents: same hashes, and every segment is a
    run of rows of its track that are all confirmed and identity CERTAIN."""
    from .records import TeamLabel, TeamReason
    if not isinstance(doc, dict) or doc.get("schema_version") not in TEAMS_VERSIONS:
        raise ArtifactError(f"teams: schema_version {doc.get('schema_version') if isinstance(doc, dict) else None!r} "
                            f"not in {TEAMS_VERSIONS}")
    version = doc["schema_version"]
    v16 = version in TEAMS_SLOTS_VERSIONS.values()  # 1.6.0 / 1.8.0 (decision 2026-12-13): + keeper_slots, role_slot
    v17 = version in ("1.7.0", "1.8.0", "1.9.0", "1.10.0", "1.11.0", "1.12.0", "1.13.0", "1.14.0")   # + segment key short_evidence
    v19 = version in ("1.9.0", "1.10.0", "1.11.0", "1.12.0", "1.13.0", "1.14.0")   # (decision 2026-12-14): + segment key start_fill
    v111 = version in ("1.11.0", "1.12.0", "1.13.0", "1.14.0")   # (decision 2026-12-14): + segment key crowd
    v113 = version in ("1.13.0", "1.14.0")   # (decision 2026-12-15): + segment and model key kit_looks
    _header(doc, (TEAMS_SCHEMA[0], version), ("schema", "schema_version", "provenance", "match_id", "inputs",
                                              "team_config", "appearance_config", "feature", "model", "tracks")
            + (("keeper_slots",) if v16 else ()))
    slot_label: Dict[str, Optional[str]] = {}
    if v16:
        ks = doc["keeper_slots"]
        _keys(ks, ("status", "reason", "keepers_sha256", "order", "slots"), "teams keeper_slots")
        _keys(ks["order"], ("frames", "TEAM_A", "TEAM_B", "low_team"), "teams keeper_slots order")
        for row in ks["slots"]:
            _keys(row, ("slot", "end", "label", "frames", "LOW", "HIGH"), "teams keeper_slots slot")
            if row["end"] not in (None, "LOW", "HIGH") or row["label"] not in (None, "GK_A", "GK_B"):
                raise ArtifactError(f"teams keeper_slots: bad slot row {row!r}")
            slot_label[row["slot"]] = row["label"]
        got = sorted(x for x in slot_label.values() if x is not None)
        reasons_ok = {"DECIDED": (None,), "UNKNOWN": ("NO_SLOTS", "MATCH_MODEL_ABSTAIN", "SLOT_END_UNSURE",
                                                      "SLOTS_SAME_END", "TEAM_ORDER_UNSURE")}
        if ks["status"] not in reasons_ok or ks["reason"] not in reasons_ok[ks["status"]]:
            raise ArtifactError(f"teams keeper_slots: bad status / reason {ks['status']!r} {ks['reason']!r}")
        if got != (["GK_A", "GK_B"] if ks["status"] == "DECIDED" else []):
            raise ArtifactError("teams keeper_slots: the two slots get opposite sides or neither gets one")
        if ks["status"] == "DECIDED" and (
                sorted(r["end"] for r in ks["slots"]) != ["HIGH", "LOW"] or ks["order"]["low_team"] not in ("TEAM_A", "TEAM_B")
                or any((r["label"] == "GK_" + ks["order"]["low_team"][-1]) != (r["end"] == "LOW") for r in ks["slots"])):
            raise ArtifactError("teams keeper_slots: labels do not follow the ends and the team order")
        if not doc["team_config"].get("keeper_from_slots", False):
            raise ArtifactError("teams 1.6.0 needs team_config.keeper_from_slots")
    if not (isinstance(doc["match_id"], str) and doc["match_id"]):
        raise ArtifactError("teams: match_id missing")
    clips = []
    for i in doc["inputs"]:
        _keys(i, _TEAMS_INPUT_KEYS, "teams input")
        clips.append(i["clip"])
    if not clips or len(set(clips)) != len(clips):
        raise ArtifactError("teams: inputs need distinct clips")
    m = doc["model"]
    _keys(m, _TEAMS_MODEL_KEYS + (("kit_looks",) if v113 else ()), "teams model")
    if v113 and m["kit_looks"] is not None:
        kl = m["kit_looks"]
        if not (isinstance(kl, dict) and set(kl) == {"space", "not_a_player_looks", "TEAM_A", "TEAM_B"}
                and kl["space"] == "hue" and isinstance(kl["not_a_player_looks"], int)
                and all(isinstance(x, list) and all(isinstance(lk, dict) and set(lk) == {"frames", "tracks"}
                                                    for lk in x) for x in (kl["TEAM_A"], kl["TEAM_B"]))
                and doc["team_config"].get("kit_looks", False) and m["status"] == "FITTED"):
            raise ArtifactError("teams model: bad kit_looks summary")
    if m["status"] not in _TEAMS_MODEL_REASONS or m["reason"] not in _TEAMS_MODEL_REASONS[m["status"]] or \
            (version == "1.0.0" and m["reason"] == "CLUSTERS_OVERLAP"):
        raise ArtifactError(f"teams model: bad status / reason {m['status']!r} {m['reason']!r}")
    if m["status"] == "FITTED" and [c.get("label") for c in m["clusters"]] != ["TEAM_A", "TEAM_B"]:
        raise ArtifactError("teams model: a fitted model has clusters TEAM_A, TEAM_B")
    v12 = version not in ("1.0.0", "1.1.0")
    labels = {v.value for v in TeamLabel} - set(_TEAMS_ROLES_OLD if v12 else _TEAMS_ROLES_NEW)
    reasons = {v.value for v in TeamReason} - {TeamReason.OUTSIDE_SEGMENT.value}
    if not v16:
        reasons -= {TeamReason.KEEPER_NOT_IN_SLOT.value, TeamReason.KEEPER_SIDE_UNKNOWN.value}
    if version == "1.0.0":
        reasons -= {TeamReason.COLOUR_OUTLIER.value}
    if not v12:
        reasons -= {TeamReason.ROLE_POSITION_UNSURE.value}
    v13 = v12 and version != "1.2.0"
    v14 = v13 and version != "1.3.0"
    v15 = v14 and version != "1.4.0"      # 1.5.0 (decision 2026-12-10): + segment key role_kit (keeper side by kit)
    seg_keys = _TEAMS_SEG_KEYS + (("role_position",) if v12 else ()) + (("identity",) if v13 else ()) + \
        (("partial_evidence_frames",) if v14 else ()) + (("role_kit",) if v15 else ()) + (("role_slot",) if v16 else ()) + \
        (("short_evidence",) if v17 else ()) + (("start_fill",) if v19 else ()) + (("crowd",) if v111 else ()) + \
        (("kit_looks",) if v113 else ())
    roles_off = version != "1.0.0" and not doc["team_config"].get("roles_enabled", False)
    seen = set()
    for t in doc["tracks"]:
        _keys(t, ("clip", "track_id", "segments", "flags"), "teams track")
        if t["clip"] not in clips or (t["clip"], t["track_id"]) in seen:
            raise ArtifactError(f"teams: unknown clip or duplicate track {t['clip']!r} {t['track_id']!r}")
        seen.add((t["clip"], t["track_id"]))
        prev = -1
        decided = set()
        for k, sg in enumerate(t["segments"]):
            _keys(sg, seg_keys, "teams segment")
            if not (isinstance(sg["frame"], int) and isinstance(sg["frame_end"], int)
                    and prev < sg["frame"] <= sg["frame_end"]):
                raise ArtifactError(f"{t['track_id']}: segments not ordered / disjoint")
            prev = sg["frame_end"]
            slot = sg["role_slot"] if v16 else None
            if v16:
                if slot is not None and slot not in slot_label:
                    raise ArtifactError(f"{t['track_id']}: unknown role_slot {slot!r}")
                want = None if slot is None else (slot_label[slot] or TeamLabel.UNKNOWN.value)
                if (slot is not None and (sg["label"] != want or sg["role_position"] is not None)) or \
                        (slot is None and sg["label"] in ("GK_A", "GK_B")) or \
                        ((TeamReason.KEEPER_SIDE_UNKNOWN.value in sg["reasons"]) != (slot is not None and slot_label[slot] is None)):
                    raise ArtifactError(f"{t['track_id']}: a keeper answer comes from its slot and only from it")
            if slot is not None:
                pass        # the slot decides: the kit rules below do not apply to a slot's segment
            elif v13:
                if sg["identity"] not in ("CERTAIN", "UNCERTAIN"):
                    raise ArtifactError(f"{t['track_id']}: bad segment identity {sg['identity']!r}")
                if sg["identity"] == "UNCERTAIN" and (
                        sg["label"] not in ("TEAM_A", "TEAM_B", TeamLabel.UNKNOWN.value) or sg["role_position"] is not None
                        or (sg["label"] != TeamLabel.UNKNOWN.value
                            and sg["votes"]["TEAM_B" if sg["label"] == "TEAM_A" else "TEAM_A"] != 0)):
                    raise ArtifactError(f"{t['track_id']}: an UNCERTAIN segment is one kit's team answer or UNKNOWN")
            if v14 and slot is None:
                pe = sg["partial_evidence_frames"]
                if not (isinstance(pe, int) and 0 <= pe <= sg["evidence_frames"]):
                    raise ArtifactError(f"{t['track_id']}: bad partial_evidence_frames {pe!r}")
                if pe and (sg["label"] not in ("TEAM_A", "TEAM_B", TeamLabel.UNKNOWN.value)
                           or sg["role_position"] is not None
                           or not doc["team_config"].get("partial_evidence", False)):
                    raise ArtifactError(f"{t['track_id']}: partial evidence gives a team answer or UNKNOWN, never a role")
            if v17:
                se = sg["short_evidence"]
                if not isinstance(se, bool):
                    raise ArtifactError(f"{t['track_id']}: bad short_evidence {se!r}")
                if se and slot is None and (
                        sg["label"] not in ("TEAM_A", "TEAM_B") or sg["role_position"] is not None
                        or not doc["team_config"].get("short_segments", False)
                        or sg["evidence_frames"] < doc["team_config"]["min_votes"]
                        or sg["votes"][sg["label"]] != sg["evidence_frames"]):
                    raise ArtifactError(f"{t['track_id']}: a short-evidence answer is one team, every frame voting it")
            if v19:
                sf = sg["start_fill"]
                if not isinstance(sf, bool):
                    raise ArtifactError(f"{t['track_id']}: bad start_fill {sf!r}")
                nxt = t["segments"][k + 1] if k + 1 < len(t["segments"]) else None
                if sf and (
                        k != 0 or nxt is None or slot is not None or sg["label"] not in ("TEAM_A", "TEAM_B")
                        or sg["evidence_frames"] != 0 or sg["partial_evidence_frames"] != 0 or sg["short_evidence"]
                        or sg["identity"] != "CERTAIN" or sg["role_position"] is not None
                        or not doc["team_config"].get("start_fill", False)
                        or nxt["label"] != sg["label"] or nxt["identity"] != "CERTAIN" or nxt["short_evidence"]
                        or nxt["start_fill"] or nxt["evidence_frames"] == 0 or nxt["frame"] != sg["frame_end"] + 1):
                    raise ArtifactError(f"{t['track_id']}: a start fill is the first segment, no evidence, just before a "
                                        "CERTAIN rule-4 answer of the same team")
            if v111 and sg["crowd"] is not None:
                cw = sg["crowd"]
                if not (isinstance(cw, dict) and set(cw) == {"rule", "candidates"} and cw["rule"] in ("AGREEMENT", "CHOICE")
                        and isinstance(cw["candidates"], list) and cw["candidates"]
                        and all(isinstance(c, str) for c in cw["candidates"])) or slot is not None or \
                        sg["label"] not in ("TEAM_A", "TEAM_B") or sg["identity"] != "UNCERTAIN" or sg["short_evidence"] \
                        or sg["start_fill"] or sg["role_position"] is not None \
                        or not doc["team_config"].get("crowd_answers", False) \
                        or not doc["team_config"].get("uncertain_segments", False) \
                        or sg["votes"]["TEAM_B" if sg["label"] == "TEAM_A" else "TEAM_A"] != 0:
                    raise ArtifactError(f"{t['track_id']}: a crowd answer is one team on an uncertain stretch, from its "
                                        "candidates")
            if v113 and sg["kit_looks"] is not None:
                kl = sg["kit_looks"]
                if not (isinstance(kl, dict) and set(kl) == {"reason_before", "look_distance", "other_team_distance",
                                                             "not_a_player_distance", "votes", "frames"}
                        and kl["reason_before"] in (TeamReason.COLOUR_OUTLIER.value,
                                                    TeamReason.COLOUR_OUTLIER_NO_ROLE.value)
                        and isinstance(kl["votes"], int) and isinstance(kl["frames"], int)
                        and doc["team_config"]["min_votes"] <= kl["votes"] <= kl["frames"]) or slot is not None \
                        or sg["label"] not in ("TEAM_A", "TEAM_B") or sg["short_evidence"] or sg["start_fill"] \
                        or sg["crowd"] is not None or sg["role_position"] is not None \
                        or not doc["team_config"].get("kit_looks", False) or m["status"] != "FITTED":
                    raise ArtifactError(f"{t['track_id']}: a kit-looks answer is one team on a former colour outlier")
            if sg["label"] not in labels or any(x not in reasons for x in sg["reasons"]):
                raise ArtifactError(f"{t['track_id']}: bad label / reasons {sg['label']!r} {sg['reasons']!r}")
            if (sg["label"] == TeamLabel.UNKNOWN.value) != bool(sg["reasons"]):
                raise ArtifactError(f"{t['track_id']}: UNKNOWN needs a reason and a decided label none")
            if sg["label"] != TeamLabel.UNKNOWN.value:
                if m["status"] != "FITTED":
                    raise ArtifactError(f"{t['track_id']}: decided label without a fitted match model")
                if roles_off and sg["label"] in _TEAMS_ROLES_OLD + _TEAMS_ROLES_NEW:
                    raise ArtifactError(f"{t['track_id']}: role answer {sg['label']} with roles_enabled false")
                decided.add(sg["label"])
            if v12:
                rp = sg["role_position"]
                if rp is not None and not (
                        isinstance(rp, dict) and set(rp) == {"frames", "GK_A", "GK_B", "none"}
                        and all(isinstance(x, int) and x >= 0 for x in rp.values())
                        and rp["GK_A"] + rp["GK_B"] + rp["none"] == rp["frames"]):
                    raise ArtifactError(f"{t['track_id']}: bad role_position {rp!r}")
                if sg["label"] in ("GK_A", "GK_B") and slot is None:
                    other = "GK_B" if sg["label"] == "GK_A" else "GK_A"
                    rk = sg["role_kit"] if v15 else None
                    if rk is not None:
                        if not (isinstance(rk, dict) and set(rk) == {"side", "segments", "distance"}
                                and rk["side"] == sg["label"] and isinstance(rk["segments"], int) and rk["segments"] >= 1
                                and _num(rk["distance"]) and 0.0 <= rk["distance"] <= 1.0
                                and doc["team_config"].get("keeper_by_kit", False)
                                and rp is not None and rp[other] <= rp["frames"] - rp[other]):
                            raise ArtifactError(f"{t['track_id']}: bad role_kit {rk!r}")
                    elif rp is None or rp[sg["label"]] <= rp[other]:
                        raise ArtifactError(f"{t['track_id']}: {sg['label']} without the position votes for it")
                elif v15 and sg["role_kit"] is not None:
                    raise ArtifactError(f"{t['track_id']}: role_kit on a segment that is not a keeper answer")
                if (TeamReason.ROLE_POSITION_UNSURE.value in sg["reasons"]) != \
                        (rp is not None and sg["label"] == TeamLabel.UNKNOWN.value):
                    raise ArtifactError(f"{t['track_id']}: ROLE_POSITION_UNSURE exactly when the votes did not decide")
            if set(sg["votes"]) != {"TEAM_A", "TEAM_B", "abstain"} or \
                    sum(sg["votes"].values()) not in (0, sg["evidence_frames"]):
                raise ArtifactError(f"{t['track_id']}: votes do not add up to the evidence frames")
            if set(sg["dist"]) != {"TEAM_A", "TEAM_B"} or \
                    not all(v is None or (_num(v) and 0.0 <= v <= 1.0) for v in sg["role_hint_share"].values()):
                raise ArtifactError(f"{t['track_id']}: bad dist / role_hint_share")
        if t["flags"] != (["TEAM_CHANGE"] if len(decided) > 1 else []):
            raise ArtifactError(f"{t['track_id']}: TEAM_CHANGE flag inconsistent with its segments")
    if v111:      # a crowd answer's candidates (other than the track itself) carry the team(s) its rule needs
        from .teams.classifier import team_of_rows
        by = {(t["clip"], t["track_id"]): t["segments"] for t in doc["tracks"]}
        for t in doc["tracks"]:
            for sg in t["segments"]:
                if not sg["crowd"]:
                    continue
                ts = {team_of_rows(by.get((t["clip"], c), [])) for c in sg["crowd"]["candidates"] if c != t["track_id"]}
                if None in ts or (sg["crowd"]["rule"] == "AGREEMENT" and ts - {sg["label"]}) or \
                        (sg["crowd"]["rule"] == "CHOICE" and ts != {"TEAM_A", "TEAM_B"} and
                         not (len(ts) == 1 and t["track_id"] in sg["crowd"]["candidates"])):
                    raise ArtifactError(f"{t['track_id']}: crowd answer {sg['crowd']['rule']} without the candidates' "
                                        "teams for it")
    if tracks_by_clip is not None:
        inputs = {i["clip"]: i for i in doc["inputs"]}
        if set(tracks_by_clip) != set(inputs):
            raise ArtifactError("teams: clips differ from the tracks documents given")
        for clip, tdoc in tracks_by_clip.items():
            if inputs[clip]["tracks_sha256"] != sha256_doc(tdoc) or \
                    inputs[clip]["video_sha256"] != tdoc["video"]["sha256"] or \
                    inputs[clip]["detections_sha256"] != tdoc["detections_sha256"]:
                raise ArtifactError(f"teams: {clip} was made from other tracks / video / detections")
            rows: Dict[str, Dict[int, dict]] = {}
            for fr in tdoc["frames"]:
                for r in fr["tracks"]:
                    rows.setdefault(r["track_id"], {})[fr["frame"]] = r
            for t in doc["tracks"]:
                if t["clip"] != clip:
                    continue
                own = rows.get(t["track_id"])
                if own is None:
                    raise ArtifactError(f"teams: {clip} {t['track_id']} not in its tracks document")
                for sg in t["segments"]:
                    span = [f for f in own if sg["frame"] <= f <= sg["frame_end"]]
                    if sg["frame"] not in own or sg["frame_end"] not in own:
                        raise ArtifactError(f"teams: {clip} {t['track_id']} segment {sg['frame']}..{sg['frame_end']}"
                                            " does not start and end on a row of its track")
                    if sg.get("start_fill", False):
                        cam = {fr["frame"]: fr["camera"]["status"] for fr in tdoc["frames"]
                               if sg["frame"] <= fr["frame"] <= sg["frame_end"]}
                        if sg["frame"] != min(own) or len(span) != sg["frame_end"] - sg["frame"] + 1 or \
                                not all(own[f]["identity"] == "CERTAIN" and own[f]["uncertain_episodes"] == 0
                                        and not own[f]["identity_rivals"] and not own[f]["confirmed"]
                                        and cam.get(f) in ("OK", "FIRST") for f in span):
                            raise ArtifactError(f"teams: {clip} {t['track_id']} start fill {sg['frame']}.."
                                                f"{sg['frame_end']} is not the track's clean unconfirmed start")
                    elif sg.get("identity", "CERTAIN") == "CERTAIN":
                        if not all(own[f]["confirmed"] and own[f]["identity"] == "CERTAIN" for f in span):
                            raise ArtifactError(f"teams: {clip} {t['track_id']} segment {sg['frame']}.."
                                                f"{sg['frame_end']} covers a row that is not confirmed and CERTAIN")
                    elif len({(own[f]["confirmed"], own[f]["identity"], own[f]["uncertain_episodes"],
                               tuple(own[f]["identity_rivals"])) for f in span}) != 1 or \
                            not own[span[0]]["confirmed"] or own[span[0]]["identity"] == "CERTAIN":
                        raise ArtifactError(f"teams: {clip} {t['track_id']} UNCERTAIN segment {sg['frame']}.."
                                            f"{sg['frame_end']} is not one confirmed uncertainty episode")


# ----------------------------------------------------------------------------- ball path
def validate_ball_path(doc: Any, ball: Optional[dict] = None) -> None:
    """spana.ball_path 1.7.0. Alone: structure and the frame / stretch / gap rules that the document itself shows.
    With the source ball document: same hash, and every frame, stretch and gap recomputed."""
    import dataclasses as _dc
    from .ball.path import (FRAME_KEYS, GAP_END_KEYS, GAP_KEYS, GAP_KINDS, PATH_SCHEMA, STATES_REASONS, STRETCH_KEYS,
                            ball_path)
    from .config import BallPathConfig, ConfigError
    _header(doc, PATH_SCHEMA, ("schema", "schema_version", "provenance", "video", "ball_sha256", "ball_path_config",
                               "frames", "stretches", "gaps"))
    _keys(doc["ball_path_config"], [f.name for f in _dc.fields(BallPathConfig)], "ball_path_config")
    try:
        pc = BallPathConfig(**doc["ball_path_config"])
        pc.validate()
    except (ConfigError, TypeError) as e:
        raise ArtifactError(f"ball_path_config: {e}") from e
    if not doc["frames"]:
        raise ArtifactError("ball path has no frames")
    confident = {}                     # stretch -> is it a ball answer (confident and not off_pitch_static)
    spans = {}                         # ball-answer stretch -> (first_frame, last_frame)
    still = {}                         # ... those that are not moved
    for s in doc["stretches"]:
        _keys(s, STRETCH_KEYS, "stretch")
        ints = all(isinstance(s[k], int) and not isinstance(s[k], bool)
                   for k in ("first_frame", "last_frame", "sightings", "frames"))
        if not ints or not isinstance(s["stretch"], str) or s["stretch"] in confident or not (
                isinstance(s["confident"], bool) and s["first_frame"] <= s["last_frame"]
                and 1 <= s["sightings"] <= s["frames"] and _num(s["duration_s"]) and _num(s["density"])):
            raise ArtifactError(f"bad or duplicate stretch {s.get('stretch')!r}")
        g = s["on_grass"]
        if not (isinstance(s["off_pitch_static"], bool) and _num(s["extent_d"]) and s["extent_d"] >= 0
                and (g is None or (isinstance(g, int) and not isinstance(g, bool) and 0 <= g <= s["sightings"]))):
            raise ArtifactError(f"stretch {s['stretch']}: bad on_grass / extent_d / off_pitch_static")
        if s["off_pitch_static"] and not (pc.off_pitch_static and g == 0
                                          and s["extent_d"] < pc.static_max_extent_d + 1e-3):
            raise ArtifactError(f"stretch {s['stretch']} is marked off_pitch_static against the rule (switched on, "
                                f"no sighting on the grass, extent below static_max_extent_d)")
        pg = s["player_gap_d"]
        if not (isinstance(s["spare_ball"], bool) and isinstance(s["moved"], bool) and _num(s["move_d"])
                and s["move_d"] >= 0 and (pg is None or (_num(pg) and pg >= 0))):
            raise ArtifactError(f"stretch {s['stretch']}: bad move_d / player_gap_d / moved / spare_ball")
        if s["move_d"] >= pc.still_max_move_d + 1e-3 and not s["moved"]:
            raise ArtifactError(f"stretch {s['stretch']}: move_d is not below still_max_move_d but moved is false")
        if not isinstance(s["hypothesis_link"], bool) or (s["hypothesis_link"] and not s["confident"]):
            raise ArtifactError(f"stretch {s['stretch']}: bad hypothesis_link (only a confident stretch)")
        if not isinstance(s["moving_rival"], bool) or (s["moving_rival"] and (s["moved"] or not s["confident"])):
            raise ArtifactError(f"stretch {s['stretch']}: bad moving_rival (only a confident stretch that did not move)")
        if s["spare_ball"] and not (pc.spare_ball and s["confident"] and not s["moved"]
                                    and ((pg is not None and pg > pc.spare_min_player_gap_d - 1e-3)
                                         or (pc.spare_moving_rival and s["moving_rival"]))):
            raise ArtifactError(f"stretch {s['stretch']} is marked spare_ball against the rule (switched on, "
                                f"confident, not moved, and either every player distance measured and above "
                                f"spare_min_player_gap_d or, with spare_moving_rival, a moving rival)")
        answer = s["confident"] and not s["off_pitch_static"] and not s["spare_ball"]
        confident[s["stretch"]] = answer
        if answer:
            spans[s["stretch"]] = (s["first_frame"], s["last_frame"])
            if not s["moved"]:
                still[s["stretch"]] = (s["first_frame"], s["last_frame"])
        if s["confident"] and (s["duration_s"] < pc.min_stretch_s - 1e-6 or s["density"] < pc.min_density - 1e-4):
            raise ArtifactError(f"stretch {s['stretch']} is marked confident below the configured duration / density")
    silent = set()                     # still rivals that answer nowhere (the rule switched on)
    for s in doc["stretches"]:
        rival = s["stretch"] in still and any(o != s["stretch"] and a <= s["last_frame"] and s["first_frame"] <= b
                                              for o, (a, b) in still.items())
        if s["still_rival"] is not rival:
            raise ArtifactError(f"stretch {s['stretch']}: still_rival must be {rival} (a ball-answer stretch that is "
                                f"not moved and shares a frame with another one)")
        if rival and pc.still_rivals_silent:
            silent.add(s["stretch"])
        if not isinstance(s["still_jump"], bool) or (s["still_jump"] and (s["moved"] or not s["confident"])):
            raise ArtifactError(f"stretch {s['stretch']}: bad still_jump (only a confident stretch that did not move)")
        if s["still_jump"] and pc.still_jump_silent and s["stretch"] in spans:
            silent.add(s["stretch"])
        n = s["outliers"]
        if not (isinstance(n, int) and not isinstance(n, bool) and 0 <= n <= max(0, s["sightings"] - 4)) or \
                (n and not s["confident"]):
            raise ArtifactError(f"stretch {s['stretch']}: bad outliers (a confident stretch, never its two first or "
                                f"two last sightings)")
    prev, prev_t = -1, -math.inf
    seen = {}
    for fr in doc["frames"]:
        _keys(fr, FRAME_KEYS, "ball path frame")
        prev = _frame_order(fr, prev)
        where = f"frame {fr['frame']}"
        if not (_num(fr["t"]) and fr["t"] > prev_t):
            raise ArtifactError(f"{where}: time not increasing")
        prev_t = fr["t"]
        st, why = fr["state"], fr["reason"]
        if st not in STATES_REASONS or why not in STATES_REASONS[st]:
            raise ArtifactError(f"{where}: bad state / reason {st!r} {why!r}")
        pos = (fr["center"], fr["diameter"], fr["score"])
        if st == "SEEN":
            if not (isinstance(fr["center"], list) and len(fr["center"]) == 2 and all(map(_num, fr["center"]))
                    and _num(fr["diameter"]) and fr["diameter"] > 0 and _num(fr["score"])):
                raise ArtifactError(f"{where}: SEEN needs center / diameter / score")
            seen[fr["frame"]] = fr
        elif any(v is not None for v in pos):
            raise ArtifactError(f"{where}: only SEEN carries a position (never a guessed one)")
        if (fr["stretch"] is not None) != (why in ("CONFIDENT_STRETCH", "HOLE", "OUTLIER")) or \
                (fr["stretch"] is not None and (confident.get(fr["stretch"]) is not True or fr["stretch"] in silent)):
            raise ArtifactError(f"{where}: SEEN / HOLE name a confident stretch that is not off_pitch_static, "
                                f"other frames none")
        covering = [sid for sid, (a, b) in spans.items() if a <= fr["frame"] <= b]
        if fr["stretch"] is not None and covering != [fr["stretch"]]:
            raise ArtifactError(f"{where}: SEEN / HOLE only where exactly that one confident stretch covers the frame")
        conflict = len(covering) > 1 or (len(covering) == 1 and covering[0] in silent)
        if conflict != (why == "CONFLICT") or (not covering and why not in ("GAP", "NO_BALL")):
            raise ArtifactError(f"{where}: reason {why} disagrees with the confident stretches covering the frame")
    counts: Dict[str, int] = {}
    outl: Dict[str, int] = {}
    for fr in doc["frames"]:
        if fr["state"] == "SEEN":
            counts[fr["stretch"]] = counts.get(fr["stretch"], 0) + 1
        elif fr["reason"] == "OUTLIER":
            outl[fr["stretch"]] = outl.get(fr["stretch"], 0) + 1
    if outl and not pc.outlier_silent:
        raise ArtifactError("UNKNOWN / OUTLIER frames, but ball_path.outlier_silent is off")
    for s in doc["stretches"]:
        seen_n, out_n = counts.get(s["stretch"], 0), outl.get(s["stretch"], 0)
        if s["confident"] and seen_n + out_n > s["sightings"]:
            raise ArtifactError(f"stretch {s['stretch']}: more SEEN frames than sightings")
        if out_n > s["outliers"]:
            raise ArtifactError(f"stretch {s['stretch']}: more OUTLIER frames than outlier sightings")
    index = {fr["frame"]: k for k, fr in enumerate(doc["frames"])}
    last_to = -1
    for g in doc["gaps"]:
        _keys(g, GAP_KEYS, "gap")
        for end in ("from", "to"):
            _keys(g[end], GAP_END_KEYS, f"gap {end}")
            n = g[end]["frame"]
            f = seen.get(n) if isinstance(n, int) and not isinstance(n, bool) else None
            if f is None or any(g[end][k] != f[k] for k in ("t", "center", "diameter", "stretch")):
                raise ArtifactError(f"gap {end} at frame {n!r} is not a SEEN frame of the path")
        a, b = index[g["from"]["frame"]], index[g["to"]["frame"]]
        where = f"gap {g['from']['frame']} -> {g['to']['frame']}"
        if g["kind"] not in GAP_KINDS or not a < b or g["from"]["frame"] < last_to:
            raise ArtifactError(f"bad {where}")
        last_to = g["to"]["frame"]
        inside = doc["frames"][a + 1:b]
        if any(f["state"] == "SEEN" for f in inside):
            raise ArtifactError(f"{where}: a gap holds no SEEN frame")
        if g["frames"] != b - a - 1 or not _num(g["duration_s"]) or \
                abs(g["duration_s"] - (g["to"]["t"] - g["from"]["t"])) > 1e-5:
            raise ArtifactError(f"{where}: frames / duration_s disagree with its ends")
        if g["kind"] == "CAMERA_BREAK":
            if g["distance_d"] is not None or g["allowed_d"] is not None:
                raise ArtifactError(f"{where}: a camera break has no distances")
        elif not (_num(g["distance_d"]) and _num(g["allowed_d"])):
            raise ArtifactError(f"{where}: {g['kind']} needs distance_d / allowed_d")
        elif (g["kind"] == "CONFLICT") != any(f["reason"] == "CONFLICT" for f in inside) or \
                (g["kind"] == "OPEN" and g["distance_d"] > g["allowed_d"] + 1e-3) or \
                (g["kind"] == "IMPLAUSIBLE" and g["distance_d"] <= g["allowed_d"] - 1e-3):
            raise ArtifactError(f"{where}: kind {g['kind']} disagrees with its frames / distances")
    if ball is not None:
        if sha256_doc(ball) != doc["ball_sha256"]:
            raise ArtifactError("ball path was made from a different ball document")
        if doc["video"] != ball.get("video"):
            raise ArtifactError("ball path names another video than its ball document")
        try:
            frames, rows, gaps = ball_path(ball, pc)
        except ValueError as e:
            raise ArtifactError(str(e)) from e
        if frames != doc["frames"] or rows != doc["stretches"] or gaps != doc["gaps"]:
            raise ArtifactError("ball path frames / stretches / gaps differ from a recomputation")


# ----------------------------------------------------------------------------- ball state (occlusion inference)
def validate_ball_state(doc: Any, path: Optional[dict] = None, tracks: Optional[dict] = None,
                        ball: Optional[dict] = None) -> None:
    """spana.ball_state 1.1.0. Alone: structure and what the document itself shows. With the ball path and the
    player tracks it was made from (and the ball document, when it names one): same hashes, SEEN exactly the
    path's SEEN frames, everything recomputed."""
    import dataclasses as _dc
    from .ball.occlusion import (CASES, ENDS, FRAME_KEYS, INFERRED, OCCLUSION_KEYS, STATE_SCHEMA, STATES_REASONS,
                                 WITHDRAWN, ball_state)
    from .config import BallOcclusionConfig, ConfigError
    _header(doc, STATE_SCHEMA, ("schema", "schema_version", "provenance", "video", "ball_path_sha256",
                                "tracks_sha256", "ball_sha256", "ball_occlusion_config", "frames", "occlusions"))
    if doc["ball_sha256"] is not None and not isinstance(doc["ball_sha256"], str):
        raise ArtifactError("ball_sha256 is a hash or null")
    _keys(doc["ball_occlusion_config"], [f.name for f in _dc.fields(BallOcclusionConfig)], "ball_occlusion_config")
    try:
        oc = BallOcclusionConfig(**doc["ball_occlusion_config"])
        oc.validate()
    except (ConfigError, TypeError) as e:
        raise ArtifactError(f"ball_occlusion_config: {e}") from e
    if not doc["frames"]:
        raise ArtifactError("ball state has no frames")
    prev, since = -1, None
    for fr in doc["frames"]:
        _keys(fr, FRAME_KEYS, "ball state frame")
        prev = _frame_order(fr, prev)
        where = f"frame {fr['frame']}"
        st, why = fr["state"], fr["reason"]
        if st not in STATES_REASONS or why not in STATES_REASONS[st]:
            raise ArtifactError(f"{where}: bad state / reason {st!r} {why!r}")
        since = 0 if st == "SEEN" else (None if since is None else since + 1)
        if fr["since_seen_frames"] != since:
            raise ArtifactError(f"{where}: since_seen_frames must be {since}")
        has_c = isinstance(fr["center"], list) and len(fr["center"]) == 2 and all(map(_num, fr["center"]))
        if st == "SEEN":
            if not has_c or fr["radius"] is not None or fr["anchor_track"] is not None or fr["stretch"] is None:
                raise ArtifactError(f"{where}: SEEN carries the path's position and stretch, no radius, no anchor")
        elif st in INFERRED:
            if not oc.enabled:
                raise ArtifactError(f"{where}: an inferred position, but ball_occlusion.enabled is false")
            if not (has_c and _num(fr["radius"]) and fr["radius"] > 0 and fr["stretch"] is None and since):
                raise ArtifactError(f"{where}: an inferred frame needs center and radius, names no stretch and "
                                    f"follows a SEEN frame")
            if (st == "OCCLUDED_ANCHORED") != isinstance(fr["anchor_track"], str):
                raise ArtifactError(f"{where}: exactly an anchored frame names its anchor track")
        elif any(fr[k] is not None for k in ("center", "radius", "anchor_track", "stretch")):
            raise ArtifactError(f"{where}: LOST / UNKNOWN carry no position (never a guessed one)")
        if (why == "DISABLED") != (st != "SEEN" and not oc.enabled):
            raise ArtifactError(f"{where}: reason DISABLED exactly on the unseen frames of a switched-off stage")
    by_frame = {fr["frame"]: fr for fr in doc["frames"]}
    last_from = -1
    for o in doc["occlusions"]:
        _keys(o, OCCLUSION_KEYS, "occlusion")
        a, b = by_frame.get(o["from_frame"]), by_frame.get(o["first_frame"])
        where = f"occlusion from frame {o.get('from_frame')!r}"
        if a is None or b is None or a["state"] != "SEEN" or b["state"] == "SEEN" or b["since_seen_frames"] != 1 \
                or o["from_frame"] <= last_from or o["case"] not in CASES or o["end"] not in ENDS \
                or not isinstance(o["joined"], bool):
            raise ArtifactError(f"bad {where}")
        last_from = o["from_frame"]
        if o["last_seen_center"] != a["center"] or o["from_stretch"] != a["stretch"]:
            raise ArtifactError(f"{where}: the last SEEN position / stretch is not that of its frame")
        if (o["case"] == "ANCHORED") != isinstance(o["anchor_track"], str) or \
                (o["wrong_anchor"] is not None and o["case"] != "ANCHORED"):
            raise ArtifactError(f"{where}: exactly an ANCHORED occlusion names an anchor track")
        if o["joined"] != (o["end"] == "REACQUIRED"):
            raise ArtifactError(f"{where}: joined exactly when REACQUIRED")
        if o["case"] == "UNKNOWN" and not (o["inferred_frames"] == 0 and o["end"] == "UNKNOWN"):
            raise ArtifactError(f"{where}: an UNKNOWN case infers nothing")
        wd = o["withdrawn_frames"]
        if not isinstance(o["short_gap"], bool) or not isinstance(wd, int) or isinstance(wd, bool) or wd < 0:
            raise ArtifactError(f"{where}: short_gap is a boolean, withdrawn_frames a count")
        taken_back = o["end"] == "REACQUISITION_MISS" or (o["end"] == "LOST" and o["end_reason"] == "SEEN_ELSEWHERE")
        if (wd > 0 and not taken_back) or (taken_back and o["inferred_frames"] != 0):
            raise ArtifactError(f"{where}: an inference seen or reappeared elsewhere is withdrawn whole, and only "
                                f"such a one")
        if o["short_gap"] and o["reappear_frame"] is None:
            raise ArtifactError(f"{where}: a short gap is one whose ball was SEEN again")
        if doc["ball_sha256"] is None and o["end_reason"] == "SEEN_ELSEWHERE":
            raise ArtifactError(f"{where}: SEEN_ELSEWHERE, but no ball document was read")
        if o["end"] in ("REACQUIRED", "REACQUISITION_MISS"):
            r = by_frame.get(o["reappear_frame"])
            if r is None or r["state"] != "SEEN" or o["end_frame"] != o["reappear_frame"] or \
                    not (_num(o["reappear_distance"]) and _num(o["reappear_radius"])):
                raise ArtifactError(f"{where}: a reappearance needs its SEEN frame, distance and radius")
            if abs(o["reappear_distance"] - o["reappear_radius"]) > 0.02 and \
                    (o["reappear_distance"] <= o["reappear_radius"]) != o["joined"]:
                raise ArtifactError(f"{where}: joined disagrees with distance / radius")
    starts = [o["first_frame"] for o in doc["occlusions"]] + [math.inf]
    for o, nxt in zip(doc["occlusions"], starts[1:]):
        n = sum(1 for fr in doc["frames"] if fr["state"] in INFERRED and o["first_frame"] <= fr["frame"] < nxt)
        if n != o["inferred_frames"]:
            raise ArtifactError(f"occlusion from frame {o['from_frame']}: inferred_frames disagrees with the frames")
        gap = [fr for fr in doc["frames"] if o["first_frame"] <= fr["frame"] < nxt and fr["state"] != "SEEN"]
        if sum(fr["reason"] in WITHDRAWN for fr in gap) < o["withdrawn_frames"]:
            raise ArtifactError(f"occlusion from frame {o['from_frame']}: withdrawn_frames disagrees with the frames")
        if any((fr["reason"] == "SHORT_GAP") != o["short_gap"] for fr in gap if fr["state"] in INFERRED):
            raise ArtifactError(f"occlusion from frame {o['from_frame']}: SHORT_GAP exactly on the inferred frames "
                                f"of a short gap")
    if doc["occlusions"] and any(fr["state"] in INFERRED and fr["frame"] < starts[0] for fr in doc["frames"]):
        raise ArtifactError("an inferred frame before the first occlusion")
    if not oc.enabled and doc["occlusions"]:
        raise ArtifactError("occlusions listed, but ball_occlusion.enabled is false")
    if (path is None) != (tracks is None):
        raise ArtifactError("give both the ball path and the tracks, or neither")
    if ball is not None and path is None:
        raise ArtifactError("the ball document is checked together with the ball path and the tracks")
    if path is not None:
        if sha256_doc(path) != doc["ball_path_sha256"] or sha256_doc(tracks) != doc["tracks_sha256"]:
            raise ArtifactError("ball state was made from a different ball path / tracks document")
        if (ball is None) != (doc["ball_sha256"] is None) or \
                (ball is not None and sha256_doc(ball) != doc["ball_sha256"]):
            raise ArtifactError("ball state was made from a different ball document (or from none)")
        if ball is not None and path.get("ball_sha256") != doc["ball_sha256"]:
            raise ArtifactError("the ball document is not the one the ball path was made from")
        if doc["video"] != path.get("video"):
            raise ArtifactError("ball state names another video than its ball path")
        seen = [(f["frame"], f["center"], f["stretch"]) for f in path["frames"] if f["state"] == "SEEN"]
        if seen != [(f["frame"], f["center"], f["stretch"]) for f in doc["frames"] if f["state"] == "SEEN"]:
            raise ArtifactError("ball state SEEN frames are not exactly the ball path's SEEN frames")
        try:
            frames, occs = ball_state(path, tracks, oc, ball)
        except ValueError as e:
            raise ArtifactError(str(e)) from e
        if frames != doc["frames"] or occs != doc["occlusions"]:
            raise ArtifactError("ball state frames / occlusions differ from a recomputation")


# --------------------------------------------------------------------------- keeper slots
KEEPERS_SCHEMA = ("spana.keepers", "1.2.0")
_KEEPERS_STATUS = {"ESTABLISHED": ("TWO_GROUPS", "TWO_ENDS"),
                   "UNKNOWN": ("FEWER_THAN_TWO_GROUPS", "TOO_LITTLE_EVIDENCE", "SLOTS_NOT_DISTINCT",
                               "THIRD_GROUP_TOO_LARGE", "ENDS_NOT_FOUND", "END_HAS_NO_CLEAR_KEEPER")}
_KEEPERS_STATES = {"HELD": ("SLOT_TRACK_OBSERVED",),
                   "UNCERTAIN": ("SLOT_TRACK_NOT_OBSERVED", "UNPLACED_GOALKEEPER_CLASS_TRACK"),
                   "OFF_SCREEN": ("NO_SLOT_TRACK_IN_VIEW",)}
_KEEPERS_UNPLACED = ("NO_SLOTS", "NOT_AT_ONE_END", "CROWDED", "NO_EMBEDDING", "BELOW_LINK_SIMILARITY", "MARGIN", "OVERLAPS_SLOT_TRACK",
                     "UNREACHABLE")
_KEEPERS_TRACK_KEYS = ("piece", "track_id", "frame", "frame_end", "observed_frames", "gk_share", "similarity", "margin")
_KEEPERS_RUN_KEYS = ("piece", "frame", "frame_end", "state", "reason", "track_id")


def validate_keepers(doc: Any) -> None:
    """spana.keepers 1.2.0 (+ views: the end-of-pitch decision; 1.2.0: views.sides): two keeper slots of one half (spana.identity.keepers). Every state has a reason; a slot
    is on at most one track per frame; a track is in at most one slot; with status UNKNOWN no slot holds anything."""
    _header(doc, KEEPERS_SCHEMA, ("schema", "schema_version", "provenance", "half", "inputs", "keepers_config",
                                  "model", "status", "reason", "groups", "views", "candidates", "slots",
                                  "unplaced"))
    if (doc["reason"] in ("TWO_ENDS", "ENDS_NOT_FOUND", "END_HAS_NO_CLEAR_KEEPER")) and doc["views"] is None:
        raise ArtifactError("keepers: a decision by end of pitch without views")
    if doc["views"] is not None:
        _keys(doc["views"], ("sampled_frames", "frames_per_group", "candidate_seconds_per_group", "ends", "sides", "backbone"),
              "keepers views")
        if (doc["views"]["ends"] is None) != (doc["reason"] == "ENDS_NOT_FOUND"):
            raise ArtifactError("keepers: views.ends is null exactly when the ends were not found")
        sd = doc["views"]["sides"]
        if (sd is None) != (doc["views"]["ends"] is None):
            raise ArtifactError("keepers: views.sides is null exactly when views.ends is")
        if sd is not None and (len(sd) != 2 or set(sd[0]) & set(sd[1]) or not sd[0] or not sd[1]
                               or doc["views"]["ends"][0] not in sd[0] or doc["views"]["ends"][1] not in sd[1]):
            raise ArtifactError("keepers: views.sides must be two disjoint non-empty lists of view groups holding the ends")
    if doc["status"] not in _KEEPERS_STATUS or doc["reason"] not in _KEEPERS_STATUS[doc["status"]]:
        raise ArtifactError(f"keepers: bad status / reason {doc['status']!r} {doc['reason']!r}")
    span = {}
    for i in doc["inputs"]:
        _keys(i, ("piece", "video_sha256", "tracks_sha256", "detections_sha256", "fps", "frame", "frame_end"),
              "keepers input")
        if i["piece"] in span:
            raise ArtifactError(f"keepers: piece {i['piece']} given twice")
        span[i["piece"]] = (i["frame"], i["frame_end"])
    if not span:
        raise ArtifactError("keepers: no inputs")
    if [s.get("slot") for s in doc["slots"]] != ["S1", "S2"]:
        raise ArtifactError("keepers: slots must be S1, S2")
    established = doc["status"] == "ESTABLISHED"
    owner: Dict[tuple, str] = {}
    for s in doc["slots"]:
        _keys(s, ("slot", "evidence_frames", "tracks", "timeline"), "keepers slot")
        ranges: Dict[str, list] = {}
        for t in s["tracks"]:
            _keys(t, _KEEPERS_TRACK_KEYS, "keepers slot track")
            k = (t["piece"], t["track_id"])
            if t["piece"] not in span or k in owner:
                raise ArtifactError(f"keepers: track {k} is in two slots, twice in one, or in an unknown piece")
            owner[k] = s["slot"]
            if not (isinstance(t["frame"], int) and isinstance(t["frame_end"], int) and t["frame"] <= t["frame_end"]):
                raise ArtifactError(f"keepers: bad range of track {k}")
            for a, b in ranges.setdefault(t["piece"], []):
                if a <= t["frame_end"] and t["frame"] <= b:
                    raise ArtifactError(f"keepers: two tracks of slot {s['slot']} overlap in piece {t['piece']}")
            ranges[t["piece"]].append((t["frame"], t["frame_end"]))
        if not established and s["tracks"]:
            raise ArtifactError("keepers: a slot holds tracks although no slot is established")
        if s["evidence_frames"] != sum(t["observed_frames"] for t in s["tracks"]):
            raise ArtifactError(f"keepers: evidence_frames of {s['slot']} is not the sum of its tracks")
        nxt = {p: a for p, (a, _) in span.items()}
        for r in s["timeline"]:
            _keys(r, _KEEPERS_RUN_KEYS, "keepers timeline run")
            p = r["piece"]
            if p not in span or r["frame"] != nxt[p] or r["frame_end"] < r["frame"] or r["frame_end"] > span[p][1]:
                raise ArtifactError(f"keepers: timeline of {s['slot']} is not contiguous in piece {p!r} at {r['frame']}")
            nxt[p] = r["frame_end"] + 1
            if not established:
                if (r["state"], r["reason"], r["track_id"]) != ("UNKNOWN", doc["reason"], None):
                    raise ArtifactError("keepers: without established slots every run is UNKNOWN with the reason")
                continue
            if r["state"] not in _KEEPERS_STATES or r["reason"] not in _KEEPERS_STATES[r["state"]]:
                raise ArtifactError(f"keepers: bad state / reason {r['state']!r} {r['reason']!r}")
            if (r["state"] == "HELD") != (r["track_id"] is not None):
                raise ArtifactError("keepers: exactly a HELD run names a track")
            if r["state"] == "HELD":
                if owner.get((p, r["track_id"])) != s["slot"]:
                    raise ArtifactError(f"keepers: {s['slot']} is HELD on a track that is not in the slot")
                t = next(t for t in s["tracks"] if (t["piece"], t["track_id"]) == (p, r["track_id"]))
                if r["frame"] < t["frame"] or r["frame_end"] > t["frame_end"]:
                    raise ArtifactError(f"keepers: a HELD run leaves the range of its track {r['track_id']}")
        if any(nxt[p] != span[p][1] + 1 for p in span):
            raise ArtifactError(f"keepers: timeline of {s['slot']} does not cover every piece")
    for u in doc["unplaced"]:
        _keys(u, ("piece", "track_id", "frame", "frame_end", "observed_frames", "gk_share", "reason"), "keepers unplaced")
        if u["reason"] not in _KEEPERS_UNPLACED or (u["piece"], u["track_id"]) in owner:
            raise ArtifactError(f"keepers: bad unplaced row {u['piece']} {u['track_id']} {u['reason']!r}")
        if (u["reason"] == "NO_SLOTS") == established:
            raise ArtifactError("keepers: reason NO_SLOTS exactly when no slot is established")
    if doc["candidates"] != len(owner) + len(doc["unplaced"]):
        raise ArtifactError("keepers: candidates != placed + unplaced")
