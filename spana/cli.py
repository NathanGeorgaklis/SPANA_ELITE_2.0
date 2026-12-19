"""Command-line runner.

  python -m spana.cli detect --video V --config C --model-record M --out detections.json
  python -m spana.cli detect --backend roboflow --video V --config C --dataset-config config/roboflow.yaml \
      --match-id DEV_MATCH_ID --out detections.json        # football detector as a person view (hosted, gated)
  python -m spana.cli detect --backend local --video V --config C --dataset-config config/roboflow.yaml \
      --model-record models/rfdetr_v1.json --runtime torch --device mps --out detections.json   # same, on this machine
      [--ball-out ball_detections.json]   # roboflow / local: the ball view from the same detector pass
  python -m spana.cli track  --video V --config C --detections detections.json --out tracks.json
  python -m spana.cli ball   --video V --config C --detections ball_detections.json --out ball.json
  python -m spana.cli embed  --video V --config C --tracks tracks.json --model-record models/spana_reid_v2.json \
      --out embeddings.json
  python -m spana.cli match-head --config C --head-config config/reid_match_head.yaml --piece V TRACKS [--piece ...] \
      --out head.npz   # per-match appearance head (an option, off); then: embed ... --match-head head.npz --head-config ...
  python -m spana.cli link   --video V --config C --linking-config config/tracking/linking.yaml --tracks tracks.json \
      --decisions tracks.decisions.jsonl --out linked.json   # offline tracklet linking (same tracks contract)
  python -m spana.cli teams  --match-id M --config C --clip VIDEO TRACKS DETECTIONS [--clip ...] --out teams.json
      # team classification v1 per match (spana.teams): every clip of the match in one model
  python -m spana.cli target --tracks tracks.json --config C --select-track T --select-frame F [--actions A.json] \
      --out target.json

Detection and tracking are separate passes joined by a versioned artifact, so tracking can be re-run on cached
detections without re-running the model. Every input is hash-checked; nothing falls back to a default.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
from pathlib import Path
from typing import List, Optional

from .artifacts import (BALL_SCHEMA, DETECTIONS_SCHEMA, TRACKS_SCHEMA, ball_frame, ball_hypothesis_rows,
                        is_ball_view, validate_ball, ArtifactError, detection_frame, detections_from_frame,
                        read_json, refuse_existing, sha256_doc, tracklet_rows, tracks_frame, validate_detections,
                        validate_target, validate_tracks,
                        write_json_atomic, write_jsonl_atomic)
from .appearance import describe
from .config import load_config
from .provenance import build_provenance
from .tracking.camera import CameraMotionEstimator
from .tracking.tracker import MultiPlayerTracker
from .video import VideoSource, sha256_file


def person_only_class_names(person_class_id: int) -> List[str]:
    """class_names of a person-only backend: its single class sits at the model's own class index."""
    return [f"unused_{i}" for i in range(person_class_id)] + ["person"]


class _FrameCache:
    """One detector call per frame shared by the person and ball views (same object -> same result)."""

    def __init__(self, det):
        self._det, self._frame, self._out = det, None, None
        self.class_names = det.class_names

    @property
    def model_id(self) -> dict:
        return self._det.model_id

    def detect(self, frame_bgr):
        if frame_bgr is not self._frame:
            self._frame, self._out = frame_bgr, self._det.detect(frame_bgr)
        return list(self._out)


def _request_confidence(a: argparse.Namespace, cfg) -> float:
    """The detector is asked down to the lowest floor of the views it feeds."""
    return min(cfg.detection.score_low, cfg.ball.score_min) if a.ball_out else cfg.detection.score_low


def _ball_view(a: argparse.Namespace, raw, dcfg, cfg, tile_detector=None):
    """tile_detector: the uncached detector for ball tiles (local backend); None for hosted inference, where tiling
    would multiply third-party requests (ball.tile_size_frac > 0 is then refused by the view)."""
    if not a.ball_out:
        return None
    from .detection.ball_view import BallView, BallViewError
    try:
        return BallView(raw, dcfg.detector.ball_classes, cfg.ball, tile_detector)
    except BallViewError as e:
        raise ArtifactError(str(e)) from e


def _onnx_detector(a: argparse.Namespace, cfg):
    from .detection.onnx_backend import ModelRecord, OnnxPersonDetector
    if not a.model_record:
        raise ArtifactError("--backend onnx needs --model-record")
    rec = ModelRecord.load(a.model_record)
    if a.ball_out:
        raise ArtifactError("--ball-out needs a multi-class backend (roboflow / local); onnx is person-only")
    return (OnnxPersonDetector(rec, cfg.detection), person_only_class_names(rec.person_class_id),
            {"model_record": sha256_file(a.model_record), "weights": rec.sha256}, None)


def _roboflow_detector(a: argparse.Namespace, cfg):
    """The football detector (config/roboflow.yaml `detector`) as a person view. Hosted inference sends frames to a
    third party: the match must be an allow-listed DEV match with third-party processing confirmed."""
    from urllib.parse import urlparse
    from .dataset.config import authorize, load_dataset_config
    from .detection.person_view import PersonView
    from .detection.roboflow_backend import RoboflowDetector
    from .secrets import load_secret
    if not (a.dataset_config and a.match_id):
        raise ArtifactError("--backend roboflow needs --dataset-config and --match-id")
    dcfg = load_dataset_config(a.dataset_config)
    hosted = urlparse(dcfg.detector.api_url).hostname not in dcfg.local_api_hosts
    authorize(dcfg, a.match_id, "dev", third_party=hosted)
    raw = _FrameCache(RoboflowDetector.from_detector_config(dcfg, load_secret(dcfg.roboflow.api_key_env),
                                                            confidence=_request_confidence(a, cfg)))
    det = PersonView(raw, dcfg.detector.person_classes, cfg.detection)
    return det, list(det.class_names), {"dataset_config_detector": dcfg.section_sha256("detector"),
                                        "match_id": a.match_id}, _ball_view(a, raw, dcfg, cfg)


def _local_detector(a: argparse.Namespace, cfg):
    """The football detector run on this machine (models/rfdetr_v1.json) as a person view. Frames never leave the
    machine, so no third-party-processing licence is involved (same as the onnx backend)."""
    from .dataset.config import load_dataset_config
    from .detection.person_view import PersonView
    from .detection.rfdetr_local import LocalModelRecord, LocalRFDETRDetector, make_runner
    if not (a.model_record and a.dataset_config and a.runtime and a.device):
        raise ArtifactError("--backend local needs --model-record, --dataset-config, --runtime and --device")
    dcfg = load_dataset_config(a.dataset_config)
    rec = LocalModelRecord.load(a.model_record)
    local = LocalRFDETRDetector(rec, make_runner(rec, a.runtime, a.device), dcfg.classes, _request_confidence(a, cfg))
    raw = _FrameCache(local)
    det = PersonView(raw, dcfg.detector.person_classes, cfg.detection)
    return det, list(det.class_names), {"model_record": sha256_file(a.model_record),
                                        "weights": rec.weights_sha256 if a.runtime == "torch" else rec.onnx_sha256,
                                        "dataset_config_detector": dcfg.section_sha256("detector")}, \
        _ball_view(a, raw, dcfg, cfg, tile_detector=local)


_BACKENDS = {"onnx": _onnx_detector, "roboflow": _roboflow_detector, "local": _local_detector}


def cmd_detect(a: argparse.Namespace) -> int:
    cfg = load_config(a.config)
    refuse_existing(*([a.out] + ([a.ball_out] if a.ball_out else [])))
    if a.stride < 1:
        raise ArtifactError("--stride must be >= 1")
    det, class_names, model_inputs, ball = _BACKENDS[a.backend](a, cfg)
    video = VideoSource(a.video, expected_sha256=a.video_sha256)
    frames, ball_frames = [], []
    for i, t, img in video.frames(a.start, a.stop):
        if (i - a.start) % a.stride:
            continue
        frames.append(detection_frame(i, t, det.detect(img), cfg.output))
        if ball is not None:
            ball_frames.append(detection_frame(i, t, ball.detect(img), cfg.output))
    if not frames:
        raise ArtifactError(f"no frames read from {a.video} in [{a.start}, {a.stop})")
    head = {
        "schema": DETECTIONS_SCHEMA[0], "schema_version": DETECTIONS_SCHEMA[1],
        "provenance": build_provenance(config_sha256=cfg.sha256(), argv=sys.argv,
                                       inputs={"video": video.meta.sha256, **model_inputs}),
        "video": video.meta.to_dict(), "frame_stride": a.stride,
    }
    doc = {**head, "model": det.model_id, "class_names": class_names,
           "detection_config": dataclasses.asdict(cfg.detection), "frames": frames}
    validate_detections(doc)
    if ball is not None:
        bdoc = {**head, "model": ball.model_id, "class_names": list(ball.class_names),
                "detection_config": dataclasses.asdict(cfg.ball), "frames": ball_frames}
        validate_detections(bdoc)
        print(write_json_atomic(a.ball_out, bdoc))
    print(write_json_atomic(a.out, doc))
    return 0


def cmd_track(a: argparse.Namespace) -> int:
    cfg = load_config(a.config)
    decisions_path = Path(a.out).with_suffix(".decisions.jsonl")
    refuse_existing(a.out, decisions_path)
    video = VideoSource(a.video, expected_sha256=a.video_sha256)
    ddoc = read_json(a.detections)
    validate_detections(ddoc)
    if is_ball_view(ddoc):
        raise ArtifactError("this is a ball-view detections artifact: use `spana.cli ball`")
    if ddoc["video"]["sha256"] != video.meta.sha256:
        raise ArtifactError("detections artifact was produced from a different video")
    if ddoc["detection_config"] != dataclasses.asdict(cfg.detection):
        raise ArtifactError("detections artifact was produced under a different detection config")
    det_frames = {fr["frame"]: fr for fr in ddoc["frames"]}
    cam = CameraMotionEstimator(cfg.camera, video.meta.width, video.meta.height, video.meta.fps)
    trk = MultiPlayerTracker(cfg, video.meta.width, video.meta.height)
    embedder = None
    if cfg.reid_resolve.enabled:               # re-ID evidence for IDENTITY_UNCERTAIN (pinned, calibrated model)
        from .identity.reid import ReidEmbedder, embed_boxes, load_pinned
        embedder = ReidEmbedder(load_pinned(cfg.reid_resolve.model_record, cfg.reid_resolve.model_sha256))
    frames, log = [], []
    first, last, stride = min(det_frames), max(det_frames), ddoc["frame_stride"]
    if sorted(det_frames) != list(range(first, last + 1, stride)):
        raise ArtifactError("detections artifact frames are not a contiguous run at its frame_stride")
    for i, t, img in video.frames(first, last + 1):
        if (i - first) % stride:
            continue
        dets = detections_from_frame(det_frames[i])
        boxes = [d.box for d in dets]
        reid_fn = (lambda idx, img=img, boxes=boxes: embed_boxes(embedder, img, [boxes[k] for k in idx])) \
            if embedder else None
        ft = trk.update(i, t, dets, cam.observe(img, boxes), describe(img, boxes, cfg.appearance), reid_fn)
        frames.append(tracks_frame(ft, cfg.output))
        log.extend({"frame": i, **d} for d in ft.decisions)
    if not frames or frames[-1]["frame"] != last:
        raise ArtifactError("video ended before the last detection frame")
    doc = {
        "schema": TRACKS_SCHEMA[0], "schema_version": TRACKS_SCHEMA[1],
        "provenance": build_provenance(config_sha256=cfg.sha256(), argv=sys.argv,
                                       inputs={"video": video.meta.sha256, "detections": sha256_doc(ddoc),
                                               **({"reid_model": embedder.rec.onnx_sha256} if embedder else {})}),
        "video": video.meta.to_dict(), "detections_sha256": sha256_doc(ddoc), "frames": frames,
        "tracklets": tracklet_rows(trk.summaries()),
    }
    validate_tracks(doc, ddoc)
    print(write_jsonl_atomic(decisions_path, log))   # log first: a tracks file never exists without its log
    print(write_json_atomic(a.out, doc))
    return 0


def cmd_ball(a: argparse.Namespace) -> int:
    """Ball tracker over a ball-view detections artifact. Camera motion is estimated on the video here, so the ball
    layer does not depend on the player tracks."""
    from .ball.grass import centers_on_grass
    from .ball.players import player_gaps
    from .ball.tracker import BallTracker
    cfg = load_config(a.config)
    decisions_path = Path(a.out).with_suffix(".decisions.jsonl")
    refuse_existing(a.out, decisions_path)
    video = VideoSource(a.video, expected_sha256=a.video_sha256)
    ddoc = read_json(a.detections)
    validate_detections(ddoc)
    if not is_ball_view(ddoc):
        raise ArtifactError("not a ball-view detections artifact (spana.cli detect --ball-out)")
    if ddoc["video"]["sha256"] != video.meta.sha256:
        raise ArtifactError("detections artifact was produced from a different video")
    from .detection.ball_view import VIEW_KEYS
    if not isinstance(ddoc["detection_config"], dict) or \
            any(ddoc["detection_config"].get(k) != getattr(cfg.ball, k) for k in VIEW_KEYS):
        raise ArtifactError(f"ball detections were produced under a different ball view ({', '.join(VIEW_KEYS)})")
    det_frames = {fr["frame"]: fr for fr in ddoc["frames"]}
    first, last, stride = min(det_frames), max(det_frames), ddoc["frame_stride"]
    if sorted(det_frames) != list(range(first, last + 1, stride)):
        raise ArtifactError("detections artifact frames are not a contiguous run at its frame_stride")
    tdoc, player_boxes = None, None
    if a.tracks:                       # player-aware re-acquisition (ball.feet_zone_h, ball.reacquire_max_d)
        tdoc = read_json(a.tracks)
        validate_tracks(tdoc)
        if tdoc["video"]["sha256"] != video.meta.sha256:
            raise ArtifactError("tracks artifact was produced from a different video")
        player_boxes = {fr["frame"]: [t["box"] for t in fr["tracks"] if t["source"] == "OBSERVED"]
                        for fr in tdoc["frames"]}
        if any(f not in player_boxes for f in det_frames):
            raise ArtifactError("tracks artifact does not cover every ball detection frame")
    cam = CameraMotionEstimator(cfg.camera, video.meta.width, video.meta.height, video.meta.fps)
    trk = BallTracker(cfg.ball, video.meta.width, video.meta.height)
    frames, log = [], []
    for i, t, img in video.frames(first, last + 1):
        if (i - first) % stride:
            continue
        dets = detections_from_frame(det_frames[i])
        bf = trk.update(i, t, dets, cam.observe(img, [d.box for d in dets]),
                        None if player_boxes is None else player_boxes[i])
        # grass under every sighting: evidence for the offline ball path only, the tracker never sees it
        # ... and the nearest observed player box (only with --tracks): the same, evidence for the path only
        centers = [s[1:3] for s in bf.sightings]
        frames.append(ball_frame(bf, cfg.output, centers_on_grass(img, centers, cfg.ball_grass),
                                 None if player_boxes is None else
                                 player_gaps(centers, player_boxes[i], video.meta.width, video.meta.height)))
        log.extend({"frame": i, **d} for d in bf.decisions)
    if not frames or frames[-1]["frame"] != last:
        raise ArtifactError("video ended before the last detection frame")
    doc = {
        "schema": BALL_SCHEMA[0], "schema_version": BALL_SCHEMA[1],
        "provenance": build_provenance(config_sha256=cfg.sha256(), argv=sys.argv,
                                       inputs={"video": video.meta.sha256, "detections": sha256_doc(ddoc),
                                               **({"tracks": sha256_doc(tdoc)} if tdoc else {})}),
        "video": video.meta.to_dict(), "detections_sha256": sha256_doc(ddoc),
        "tracks_sha256": sha256_doc(tdoc) if tdoc else None,
        "ball_config": dataclasses.asdict(cfg.ball),
        "grass_config": json.loads(json.dumps(dataclasses.asdict(cfg.ball_grass))), "frames": frames,
        "hypotheses": ball_hypothesis_rows(trk.summaries()),
    }
    validate_ball(doc, ddoc)
    print(write_jsonl_atomic(decisions_path, log))   # log first: a ball file never exists without its log
    print(write_json_atomic(a.out, doc))
    return 0


def cmd_target(a: argparse.Namespace) -> int:
    """Follow the user's selected player (a track at a frame) through a tracks artifact. No video needed."""
    from .identity.follower import Selection, target_document
    cfg = load_config(a.config)
    refuse_existing(a.out)
    tdoc = read_json(a.tracks)
    validate_tracks(tdoc)
    confs = read_json(a.actions) if a.actions else []
    if not isinstance(confs, list):
        raise ArtifactError("--actions must name a JSON list of user action records")
    emb = None
    if a.embeddings:
        from .artifacts import validate_track_embeddings
        emb = read_json(a.embeddings)
        validate_track_embeddings(emb, tdoc)
    crops = None
    if a.crops:
        from .identity.confirmation import CropFeatures
        crops = CropFeatures.load(a.crops, sha256_doc(tdoc))
    claims = None
    if a.claims:
        from .identity.confirmation import claims_from_targets
        others = [read_json(c) for c in a.claims]
        for o in others:
            validate_target(o, tdoc)
        claims = claims_from_targets((f"{o['selection']['track_id']}@{o['selection']['frame']}", o) for o in others)
    found = read_json(a.finds) if a.finds else {"finds": [], "find_again": None}
    doc = target_document(tdoc, Selection.track_at_frame(a.select_track, a.select_frame), cfg, sys.argv, confs, emb,
                          crops, claims,
                          bridges=read_json(a.bridges) if a.bridges else (),
                          finds=found["finds"], find_again=found["find_again"])
    print(write_json_atomic(a.out, doc))
    return 0


def cmd_embed(a: argparse.Namespace) -> int:
    """Re-ID signatures per track (spana.track_embeddings) for re-entry offers. Reads the video frames that hold a
    sample; the model is pinned by its record (sha256)."""
    from .identity.reid import ReidEmbedder, ReidModelRecord, embeddings_document
    cfg = load_config(a.config)
    refuse_existing(a.out)
    tdoc = read_json(a.tracks)
    validate_tracks(tdoc)
    video = VideoSource(a.video, expected_sha256=a.video_sha256)
    if a.match_head:
        embedder = _match_head_embedder(a.head_config, a.match_head)
    elif a.model_record:
        embedder = ReidEmbedder(ReidModelRecord.load(a.model_record))
    else:
        raise SystemExit("embed needs --model-record, or --match-head with --head-config")
    doc = embeddings_document(video, tdoc, embedder, cfg, sys.argv)
    print(write_json_atomic(a.out, doc))
    return 0


def _match_head_parts(head_config: str):
    """The per-match head's config and feature extractor; refused unless the option is switched on and the pinned
    backbone is the one its margin was calibrated with."""
    from .identity.match_head import MatchHeadError, StripeFeatures, load_head_config
    from .identity.views import ViewBackbone
    if not head_config:
        raise SystemExit("the match head needs --head-config (config/reid_match_head.yaml)")
    mc = load_head_config(head_config)
    if not mc.enabled:
        raise SystemExit(f"{head_config}: enabled is false - the per-match head is an option that is switched off")
    backbone = ViewBackbone(mc.backbone_record, mc.backbone_dir)
    if backbone.record["weights_sha256"] != mc.margin_backbone_sha256:
        raise MatchHeadError("the backbone is not the one the match-head margin was calibrated with")
    return mc, StripeFeatures(backbone, mc)


def _match_head_embedder(head_config: str, head_path: str):
    from .identity.match_head import MatchHead, MatchHeadEmbedder
    _mc, feats = _match_head_parts(head_config)
    return MatchHeadEmbedder(feats, MatchHead.load(head_path))


def cmd_match_head(a: argparse.Namespace) -> int:
    """Fit the per-match appearance head from the match's own pieces (video + tracks each; no labels). Writes the
    head (.npz) and prints its sha256 and what it was fitted on. Fails closed when the match gives too little."""
    from .identity.match_head import Material, collect, fit, wanted
    cfg = load_config(a.config)
    refuse_existing(a.out)
    mc, feats = _match_head_parts(a.head_config)
    parts = []
    for video_path, tracks_path in a.piece:
        tdoc = read_json(tracks_path)
        validate_tracks(tdoc)
        video = VideoSource(video_path, expected_sha256=tdoc["video"]["sha256"])
        want, _ = wanted(tdoc, mc, cfg.reid)
        if want:
            parts.append(collect(video.frames(min(want), max(want) + 1), tdoc, feats, mc, cfg.reid))
    if not parts:
        raise SystemExit("no clean track crop in any piece: no head")
    head = fit(Material.join(parts), mc)
    print(json.dumps({"out": a.out, "sha256": head.save(a.out), "embedding_dim": int(head.proj.shape[1]),
                      **head.stats}))
    return 0


def cmd_head_crops(a: argparse.Namespace) -> int:
    """The per-match head's embedding of every clean crop of a tracks artifact (spana.head_crops, .npz), read by
    find-again (target.find_again)."""
    from .identity.find_again import HeadCrops
    cfg = load_config(a.config)
    refuse_existing(a.out)
    tdoc = read_json(a.tracks)
    validate_tracks(tdoc)
    video = VideoSource(a.video, expected_sha256=tdoc["video"]["sha256"])
    embedder = _match_head_embedder(a.head_config, a.match_head)
    crops = HeadCrops.build(video.frames(0, tdoc["frames"][-1]["frame"] + 1), tdoc, embedder, cfg.reid,
                            sha256_doc(tdoc))
    print(json.dumps({"out": a.out, "sha256": crops.save(a.out), "crops": len(crops.emb)}))
    return 0


def cmd_find_again(a: argparse.Namespace) -> int:
    """Find the followed player again after his losses with the per-match appearance head (target.find_again,
    spana.target 2.14.0). Reads his spana.target document, the tracks, the head crops and, when given, the teams and
    keepers documents; writes {"finds", "find_again", "log"}: pass it to `target --finds`."""
    from .identity.find_again import HeadCrops, find_again, held_by_keepers, restore, team_labels
    from .identity.match_head import load_head_config
    cfg = load_config(a.config)
    if not cfg.target.find_again:
        raise SystemExit(f"{a.config}: target.find_again is false - finding him again is switched off")
    refuse_existing(a.out)
    tdoc = read_json(a.tracks)
    validate_tracks(tdoc)
    doc = read_json(a.target)
    validate_target(doc, tdoc)
    crops = HeadCrops.load(a.head_crops, sha256_doc(tdoc))
    teams = read_json(a.teams) if a.teams else None
    if teams is not None and not a.clip:
        raise SystemExit("--teams needs --clip (the clip's name in the teams document)")
    frames = restore(doc["frames"], doc.get("finds", []))
    held = {}
    if a.keepers:
        held = held_by_keepers(read_json(a.keepers), a.clip, {fr["track_id"] for fr in frames
                                                               if fr["state"] == "TARGET"})
    for o in a.claims or []:
        other = read_json(o)
        validate_target(other, tdoc)
        for fr in other["frames"]:
            if fr["state"] == "TARGET":
                held.setdefault(fr["track_id"], f"{other['selection']['track_id']}@{other['selection']['frame']}")
    margin = load_head_config(a.head_config).margin
    finds, log = find_again(tdoc, frames, crops, cfg.target, margin,
                            team_labels(teams, a.clip) if teams is not None else None, held)
    out = {"finds": finds, "log": log,
           "find_again": {"head_crops_sha256": crops.sha256(), "head_model": crops.meta["model"], "margin": margin,
                          "teams_sha256": None if teams is None else sha256_doc(teams), "held_tracks": len(held)}}
    print(write_json_atomic(a.out, out))
    print("finds", [(f["track_id"], f["from_frame"], f["to_frame"], f["ended"]) for f in finds])
    return 0


def cmd_keepers(a: argparse.Namespace) -> int:
    """Keeper slots of one half (spana.keepers): pieces in time order, each VIDEO TRACKS DETECTIONS."""
    from .identity.keepers import keepers_document
    from .identity.reid import ReidEmbedder, load_pinned
    cfg = load_config(a.config)
    refuse_existing(a.out)
    pieces = []
    for video_path, tracks_path, det_path in a.piece:
        tdoc, ddoc = read_json(tracks_path), read_json(det_path)
        validate_detections(ddoc)
        validate_tracks(tdoc, ddoc)
        pieces.append({"name": Path(video_path).stem, "tracks": tdoc, "detections": ddoc,
                       "video": VideoSource(video_path, expected_sha256=tdoc["video"]["sha256"])})
    embedder = ReidEmbedder(load_pinned(cfg.reid_resolve.model_record, cfg.reid_resolve.model_sha256))
    backbone = None
    if cfg.keepers.by_end:
        from .identity.views import ViewBackbone
        backbone = ViewBackbone(cfg.keepers.view_backbone_record, cfg.keepers.view_backbone_dir)
    doc = keepers_document({"match_id": a.match_id, "half": a.half}, pieces, cfg, embedder, sys.argv, backbone)
    print(write_json_atomic(a.out, doc))
    print(doc["status"], doc["reason"], doc["views"], doc["groups"][:6],
          {s["slot"]: (len(s["tracks"]), s["evidence_frames"]) for s in doc["slots"]}, "unplaced", len(doc["unplaced"]))
    return 0


def cmd_keeper_sides(a: argparse.Namespace) -> int:
    """Keeper side from slot (spana.teams 1.6.0 from 1.5.0, 1.8.0 from 1.7.0): one half's teams document + its keepers
    document + the tracks of every clip (read one at a time) -> the teams document with each slot's GK_A / GK_B, or
    neither."""
    from .artifacts import TEAMS_SLOTS_VERSIONS, validate_keepers, validate_teams
    from .teams.keeper_side import apply_keeper_sides, keeper_sides
    cfg = load_config(a.config)
    refuse_existing(a.out)
    teams, keepers = read_json(a.teams), read_json(a.keepers)
    validate_teams(teams)
    validate_keepers(keepers)
    if teams["schema_version"] not in TEAMS_SLOTS_VERSIONS:
        raise ArtifactError(f"keeper-sides: needs a spana.teams {' / '.join(TEAMS_SLOTS_VERSIONS)} document, "
                            f"got {teams['schema_version']}")
    of_clip = {i["clip"]: i["tracks_sha256"] for i in teams["inputs"]}
    if {i["piece"]: i["tracks_sha256"] for i in keepers["inputs"]} != of_clip:
        raise ArtifactError("keeper-sides: the teams and keepers documents were not made from the same tracks")
    paths = {Path(p).name.split(".")[0]: p for p in a.tracks}
    if set(paths) != set(of_clip):
        raise ArtifactError("keeper-sides: --tracks must name the tracks document of every clip")

    def tracks():
        for clip in sorted(paths):
            tdoc = read_json(paths[clip])
            if sha256_doc(tdoc) != of_clip[clip]:
                raise ArtifactError(f"keeper-sides: {clip} tracks differ from the ones the teams document was made from")
            yield clip, tdoc
    block = keeper_sides(keepers, teams, tracks(), cfg.team, sha256_doc(keepers))
    doc, changes = apply_keeper_sides(teams, keepers, block, cfg.team,
                                       TEAMS_SLOTS_VERSIONS[teams["schema_version"]])
    validate_teams(doc)
    print(write_json_atomic(a.out, doc))
    if a.changes:
        print(write_json_atomic(a.changes, {"keeper_slots": block, "changes": changes}))
    print(block["status"], block["reason"], block["order"], block["slots"], "changed segments", len(changes))
    return 0


def cmd_crops(a: argparse.Namespace) -> int:
    """Clean crop features of a tracks artifact (spana.identity.confirmation.CropFeatures, .npz): torso colour for
    every clean observed box and, with --reid, the pinned re-ID model's embedding (reid_resolve.model_record /
    model_sha256). Used by player confirmations (gallery, conflicts, gallery re-ID)."""
    from .identity.confirmation import CropFeatures
    cfg = load_config(a.config)
    refuse_existing(a.out)
    tdoc = read_json(a.tracks)
    validate_tracks(tdoc)
    ddoc = read_json(a.detections)
    if ddoc.get("video", {}).get("sha256") != tdoc["video"]["sha256"]:
        raise ArtifactError("detections and tracks come from different videos")
    video = VideoSource(a.video, expected_sha256=tdoc["video"]["sha256"])
    embedder = None
    if a.reid:
        from .identity.reid import ReidEmbedder, load_pinned
        embedder = ReidEmbedder(load_pinned(cfg.reid_resolve.model_record, cfg.reid_resolve.model_sha256))
    feats = CropFeatures.build(video, tdoc, ddoc, cfg, embedder, sha256_doc(tdoc))
    feats.save(a.out)
    print(a.out, len(feats.crops), "clean crops")
    return 0


def cmd_link(a: argparse.Namespace) -> int:
    """Offline global tracklet linking (spana/tracking/linking.py): reads the video for appearance signatures,
    writes the linked tracks (same contract), the renamed decision log and the link log."""
    from .tracking.linking import (LINK_LOG_SCHEMA, TorsoColourEmbedder, compute_signatures, link_document,
                                   load_linking_config, rename_decisions)
    cfg = load_config(a.config)
    lcfg = load_linking_config(a.linking_config)
    decisions_path = Path(a.out).with_suffix(".decisions.jsonl")
    links_path = Path(a.out).with_suffix(".links.jsonl")
    refuse_existing(a.out, decisions_path, links_path)
    tdoc = read_json(a.tracks)
    validate_tracks(tdoc)
    video = VideoSource(a.video, expected_sha256=a.video_sha256)
    if tdoc["video"]["sha256"] != video.meta.sha256:
        raise ArtifactError("tracks artifact was produced from a different video")
    decisions = [json.loads(l) for l in Path(a.decisions).read_text().splitlines() if l.strip()]
    embedder = TorsoColourEmbedder(cfg.appearance)
    first, last = tdoc["frames"][0]["frame"], tdoc["frames"][-1]["frame"]
    sig = compute_signatures(((i, img) for i, _, img in video.frames(first, last + 1)), tdoc, embedder,
                             lcfg.signature_samples)
    prov = build_provenance(config_sha256=lcfg.sha256(), argv=sys.argv,
                            inputs={"video": video.meta.sha256, "tracks": sha256_doc(tdoc),
                                    "decisions": hashlib.sha256(Path(a.decisions).read_bytes()).hexdigest(),
                                    "config": cfg.sha256()})
    doc, log, head_of = link_document(tdoc, sig, embedder.name, embedder.similarity, lcfg,
                                      confidence_window_s=cfg.tracking.confidence_window_s,
                                      score_decimals=cfg.output.score_decimals,
                                      box_decimals=cfg.output.box_decimals, provenance=prov)
    validate_tracks(doc)
    header = {"kind": "header", "schema": LINK_LOG_SCHEMA[0], "schema_version": LINK_LOG_SCHEMA[1],
              "tracks_in": sha256_doc(tdoc), "tracks_out": sha256_doc(doc), "linking_config": lcfg.sha256(),
              "embedder": embedder.name}
    print(write_jsonl_atomic(links_path, [header] + log))
    print(write_jsonl_atomic(decisions_path, rename_decisions(decisions, head_of) +
                             [{"kind": "link", "frame": e["to_first_frame"], "track_id": e["head"],
                               "from_track": e["from_track"], "to_track": e["to_track"]}
                              for e in log if e["kind"] == "link"]))
    print(write_json_atomic(a.out, doc))
    links = sum(e["kind"] == "link" for e in log)
    print(f"links {links}, abstentions {len(log) - links}")
    return 0


def cmd_teams(a: argparse.Namespace) -> int:
    """Team classification v1 over all clips of one match (records/design/TEAM_CLASSIFICATION_V1_DESIGN.md)."""
    from .artifacts import TEAMS_SCHEMA, validate_teams
    from .teams.classifier import classify, crowd_stretches, iter_frames, segments_of_clip
    cfg = load_config(a.config)
    refuse_existing(a.out)
    segments, inputs, tracks_by_clip, inputs_sha, stretches = [], [], {}, {}, []
    for video_path, tracks_path, det_path in a.clip:
        video = VideoSource(video_path)
        tdoc, ddoc = read_json(tracks_path), read_json(det_path)
        validate_detections(ddoc)
        validate_tracks(tdoc, ddoc)
        if tdoc["video"]["sha256"] != video.meta.sha256:
            raise ArtifactError(f"{tracks_path}: tracks were produced from a different video")
        clip = Path(video_path).stem
        if clip in tracks_by_clip:
            raise ArtifactError(f"clip {clip} given twice")
        first, last = tdoc["frames"][0]["frame"], tdoc["frames"][-1]["frame"]
        segments += segments_of_clip(clip, tdoc, ddoc, iter_frames(video, first, last), cfg.appearance, cfg.team)
        stretches += crowd_stretches(clip, tdoc)
        tracks_by_clip[clip] = tdoc
        inputs.append({"clip": clip, "video_sha256": video.meta.sha256, "tracks_sha256": sha256_doc(tdoc),
                       "detections_sha256": sha256_doc(ddoc)})
        inputs_sha[f"{clip}.tracks"] = sha256_doc(tdoc)
    model, tracks = classify(segments, cfg.team, cfg.output.score_decimals, stretches, cfg.appearance.hue_bins)
    doc = {"schema": TEAMS_SCHEMA[0], "schema_version": TEAMS_SCHEMA[1],
           "provenance": build_provenance(config_sha256=cfg.sha256(), argv=sys.argv, inputs=inputs_sha),
           "match_id": a.match_id, "inputs": inputs, "team_config": dataclasses.asdict(cfg.team),
           "appearance_config": dataclasses.asdict(cfg.appearance), "feature": "torso_colour_hs_hist_v1",
           "model": model, "tracks": tracks}
    validate_teams(doc, tracks_by_clip)
    print(write_json_atomic(a.out, doc))
    n = {}
    for t in tracks:
        for sg in t["segments"]:
            n[sg["label"]] = n.get(sg["label"], 0) + 1
    print(f"model {model['status']} {model['reason'] or ''} segments {dict(sorted(n.items()))}")
    return 0


def cmd_ball_path(a: argparse.Namespace) -> int:
    """Offline ball path (spana.ball_path) from one spana.ball 1.5.0 document: the ball decided over the whole clip."""
    from .artifacts import validate_ball, validate_ball_path
    from .ball.path import ball_path_document, summary
    cfg = load_config(a.config)
    refuse_existing(a.out)
    bdoc = read_json(a.ball)
    validate_ball(bdoc)
    sha = sha256_doc(bdoc)
    prov = build_provenance(config_sha256=cfg.sha256(), argv=sys.argv,
                            inputs={"video": bdoc["video"]["sha256"], "ball": sha})
    try:
        doc = ball_path_document(bdoc, cfg.ball_path, prov, sha)
    except ValueError as e:
        raise ArtifactError(str(e)) from e
    validate_ball_path(doc, bdoc)
    print(write_json_atomic(a.out, doc))
    print(summary(doc))
    return 0


def cmd_ball_state(a: argparse.Namespace) -> int:
    """Ball occlusion inference (spana.ball_state) from one ball path, the ball document it was made from and the
    player tracks of the same video."""
    from .artifacts import validate_ball, validate_ball_path, validate_ball_state, validate_tracks
    from .ball.occlusion import ball_state_document, summary
    cfg = load_config(a.config)
    refuse_existing(a.out)
    pdoc, tdoc, bdoc = read_json(a.path), read_json(a.tracks), read_json(a.ball)
    validate_ball(bdoc)
    validate_ball_path(pdoc, bdoc)
    validate_tracks(tdoc)
    shas = sha256_doc(pdoc), sha256_doc(tdoc)
    bsha = sha256_doc(bdoc)
    prov = build_provenance(config_sha256=cfg.sha256(), argv=sys.argv,
                            inputs={"video": pdoc["video"]["sha256"], "ball_path": shas[0], "tracks": shas[1],
                                    "ball": bsha})
    try:
        doc = ball_state_document(pdoc, tdoc, cfg.ball_occlusion, prov, *shas, bdoc, bsha)
    except ValueError as e:
        raise ArtifactError(str(e)) from e
    validate_ball_state(doc, pdoc, tdoc, bdoc)
    print(write_json_atomic(a.out, doc))
    print(summary(doc))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="spana")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("detect", "track", "ball"):
        s = sub.add_parser(name)
        s.add_argument("--video", required=True)
        s.add_argument("--video-sha256", default=None, help="refuse to run if the video hash differs")
        s.add_argument("--config", required=True)
        s.add_argument("--out", required=True)
    d = sub.choices["detect"]
    d.add_argument("--backend", choices=tuple(_BACKENDS), default="onnx",
                   help="onnx: pinned person detector (--model-record); roboflow: football detector as a person view, "
                        "hosted (--dataset-config, --match-id; licence-gated); local: football detector as a person "
                        "view on this machine (--model-record models/rfdetr_v1.json, --dataset-config, --runtime, "
                        "--device)")
    d.add_argument("--model-record")
    d.add_argument("--dataset-config")
    d.add_argument("--match-id")
    d.add_argument("--runtime", choices=("torch", "onnx"), help="local backend: torch (GPU / CPU) or onnx (CPU)")
    d.add_argument("--device", choices=("mps", "cpu"), help="local backend: mps (Apple GPU) or cpu")
    d.add_argument("--start", type=int, default=0)
    d.add_argument("--stop", type=int, default=None)
    d.add_argument("--stride", type=int, default=1, help="analyse every N-th frame (tracking is time-based)")
    d.add_argument("--ball-out", default=None,
                   help="roboflow / local backends: also write the ball view (detector.ball_classes) of the same "
                        "detector pass, for `spana.cli ball`")
    sub.choices["track"].add_argument("--detections", required=True)
    sub.choices["ball"].add_argument("--detections", required=True, help="ball-view detections (detect --ball-out)")
    sub.choices["ball"].add_argument("--tracks", default=None,
                                     help="player tracks of the same video: no ball is started or brought back on a "
                                          "player's body, or far from its predicted position")
    g = sub.add_parser("target", help="follow one user-selected track (spana.target)")
    g.add_argument("--tracks", required=True)
    g.add_argument("--config", required=True)
    g.add_argument("--select-track", required=True, help="track id the user selected (e.g. tapped box)")
    g.add_argument("--select-frame", required=True, type=int, help="video frame index of the selection")
    g.add_argument("--actions", "--confirm", dest="actions", default=None,
                   help="JSON list of the user's actions: confirm_candidate / confirm_relink / reject_candidate / "
                        "track_at_frame (re-selection) 1.0.0 records (spana.identity.follower)")
    g.add_argument("--embeddings", default=None,
                   help="spana.track_embeddings of these tracks (spana.cli embed): enables re-entry offers")
    g.add_argument("--crops", default=None,
                   help="clean crop features of these tracks (spana.cli crops): confirmation gallery, conflicts")
    g.add_argument("--claims", nargs="*", default=None,
                   help="other followed identities' spana.target documents (their CERTAIN answers: conflict rule)")
    g.add_argument("--bridges", default=None,
                   help="JSON list of automatic SAM 2 bridges of this player (tools/target_bridge_stage.py; "
                        "needs target.sam2_bridge true; spana.target 2.12.0)")
    g.add_argument("--finds", default=None,
                   help="the find-again result of this player (spana.cli find-again; needs target.find_again true; "
                        "spana.target 2.14.0)")
    g.add_argument("--out", required=True)
    c = sub.add_parser("crops", help="clean crop features of a tracks artifact (.npz) for player confirmations")
    c.add_argument("--video", required=True)
    c.add_argument("--tracks", required=True)
    c.add_argument("--detections", required=True)
    c.add_argument("--config", required=True)
    c.add_argument("--reid", action="store_true", help="also embed with the pinned re-ID model (reid_resolve)")
    c.add_argument("--out", required=True)
    e = sub.add_parser("embed", help="re-ID signatures per track (spana.track_embeddings)")
    e.add_argument("--video", required=True)
    e.add_argument("--video-sha256", default=None, help="refuse to run if the video hash differs")
    e.add_argument("--tracks", required=True)
    e.add_argument("--config", required=True)
    e.add_argument("--model-record", default=None, help="re-ID model record, e.g. models/spana_reid_v2.json")
    e.add_argument("--match-head", default=None, help="instead of --model-record: this match's head (spana.cli "
                                                      "match-head); needs --head-config with enabled: true")
    e.add_argument("--head-config", default=None, help="config/reid_match_head.yaml")
    e.add_argument("--out", required=True)
    mh = sub.add_parser("match-head", help="fit the per-match appearance head from the match's own pieces (option, off)")
    mh.add_argument("--config", required=True)
    mh.add_argument("--head-config", required=True, help="config/reid_match_head.yaml")
    mh.add_argument("--piece", nargs=2, action="append", required=True, metavar=("VIDEO", "TRACKS"))
    mh.add_argument("--out", required=True, help="the head (.npz)")
    hc = sub.add_parser("head-crops", help="the per-match head's embedding of every clean crop (.npz) for find-again")
    hc.add_argument("--video", required=True)
    hc.add_argument("--tracks", required=True)
    hc.add_argument("--config", required=True)
    hc.add_argument("--head-config", required=True, help="config/reid_match_head.yaml")
    hc.add_argument("--match-head", required=True, help="the match's head (.npz, spana.cli match-head)")
    hc.add_argument("--out", required=True)
    fa = sub.add_parser("find-again", help="find the followed player again after a loss (target.find_again)")
    fa.add_argument("--tracks", required=True)
    fa.add_argument("--target", required=True, help="his spana.target document")
    fa.add_argument("--head-crops", required=True, help="spana.cli head-crops of these tracks")
    fa.add_argument("--config", required=True)
    fa.add_argument("--head-config", required=True, help="config/reid_match_head.yaml (the pinned margin)")
    fa.add_argument("--teams", default=None, help="the match's spana.teams document (other team / referee ruled out)")
    fa.add_argument("--clip", default=None, help="this clip's name in the teams / keepers documents")
    fa.add_argument("--keepers", default=None, help="the half's spana.keepers document (slot tracks are held)")
    fa.add_argument("--claims", nargs="*", default=None, help="spana.target documents of other followed identities")
    fa.add_argument("--out", required=True)
    kp = sub.add_parser("keepers", help="the two keeper slots of one half (spana.keepers)")
    kp.add_argument("--match-id", required=True)
    kp.add_argument("--half", type=int, required=True)
    kp.add_argument("--config", required=True)
    kp.add_argument("--piece", nargs=3, action="append", required=True, metavar=("VIDEO", "TRACKS", "DETECTIONS"))
    kp.add_argument("--out", required=True)
    m = sub.add_parser("keeper-sides", help="keeper side from slot: GK_A / GK_B per keeper slot of one half (spana.teams 1.6.0)")
    m.add_argument("--teams", required=True)
    m.add_argument("--keepers", required=True)
    m.add_argument("--tracks", nargs="+", required=True)
    m.add_argument("--config", required=True)
    m.add_argument("--changes")
    m.add_argument("--out", required=True)
    m = sub.add_parser("teams", help="team classification v1 per match (spana.teams)")
    m.add_argument("--match-id", required=True)
    m.add_argument("--config", required=True)
    m.add_argument("--clip", nargs=3, action="append", required=True, metavar=("VIDEO", "TRACKS", "DETECTIONS"),
                   help="one clip of the match: video, its tracks, the detections the tracks were made from")
    m.add_argument("--out", required=True)
    k = sub.add_parser("link", help="offline global tracklet linking (same spana.tracks contract + link log)")
    k.add_argument("--video", required=True)
    k.add_argument("--video-sha256", default=None, help="refuse to run if the video hash differs")
    k.add_argument("--tracks", required=True)
    k.add_argument("--decisions", required=True, help="the tracker's decision log of --tracks")
    k.add_argument("--config", required=True)
    k.add_argument("--linking-config", required=True, help="e.g. config/tracking/linking.yaml")
    k.add_argument("--out", required=True)
    bp = sub.add_parser("ball-path", help="the ball decided offline over the whole clip (spana.ball_path)")
    bp.add_argument("--ball", required=True, help="spana.ball 1.5.0 document (spana.cli ball)")
    bp.add_argument("--config", required=True)
    bp.add_argument("--out", required=True)
    bs = sub.add_parser("ball-state", help="where the unseen ball most likely is (spana.ball_state); reads, never "
                                           "changes, the ball path")
    bs.add_argument("--path", required=True, help="spana.ball_path document (spana.cli ball-path)")
    bs.add_argument("--ball", required=True, help="spana.ball document the path was made from (read only: its "
                                                  "sightings can take an inference back, never place one)")
    bs.add_argument("--tracks", required=True, help="spana.tracks document of the same video (read only)")
    bs.add_argument("--config", required=True)
    bs.add_argument("--out", required=True)
    a = p.parse_args(argv)
    return {"ball-state": cmd_ball_state, "ball-path": cmd_ball_path, "detect": cmd_detect, "track": cmd_track, "ball": cmd_ball, "target": cmd_target, "embed": cmd_embed, "match-head": cmd_match_head, "head-crops": cmd_head_crops, "find-again": cmd_find_again,
            "link": cmd_link, "crops": cmd_crops, "teams": cmd_teams, "keepers": cmd_keepers,
            "keeper-sides": cmd_keeper_sides}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
