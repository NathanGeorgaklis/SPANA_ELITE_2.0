"""DEV probe for tracking.camera_unknown_carry (records/keep_ids_camera_unknown_2026-12-19). Measurement only.

Runs the tracker over a clip exactly as `spana.cli track` does and, beside it, asks "what would the carry do here?"
on copies of the tracker, without touching the real run:

  near   every --every-th frame f, for each step s in --steps: the tracker as it stood after frame f - s is given
         frame f's boxes with the camera forced UNKNOWN (s = 1 is one frame pair; s > 1 is a faster pan / lower
         frame rate). Tracks seen before and observed after are compared with the real run, which had the camera
         estimate on every frame: a kept track is RIGHT when the real run has that track on the same box on frame f, WRONG when the real run
         has that track on another box or that box under another track, and UNCHECKED when the real run lost or
         ended the track in between (it cannot say).
  far    the same with frame f - jump for each jump (seconds) in --jumps: the same camera a little later, which is
         the hardest thing a missed cut can look like. Every kept track here is a failure of the cut guard, unless
         the real run still has that track on that box (a player who really stood still).

With --force PERIOD,LENGTH the real run itself gets LENGTH frames of forced UNKNOWN every PERIOD frames (only where
the estimate was OK), and the tracks document is written (--out) so tools/benchmark.py can score it against the labels.

    PYTHONPATH=. python tools/dev/carry_probe.py --video V --detections D --config C --summary S.json
        [--every 5 --steps 1,2,3 --jumps 0.5,1,2,5] [--force 10,3 --out T.trk.json]
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import sys
from collections import Counter
from pathlib import Path

from spana.appearance import describe
from spana.artifacts import (TRACKS_SCHEMA, detections_from_frame, read_json, sha256_doc, tracklet_rows, tracks_frame,
                             validate_detections, validate_tracks, write_json_atomic, write_jsonl_atomic)
from spana.config import load_config
from spana.provenance import build_provenance
from spana.records import CameraObservation, CameraStatus
from spana.tracking.camera import CameraMotionEstimator
from spana.tracking.tracker import MultiPlayerTracker
from spana.video import VideoSource


def _probe(snap: MultiPlayerTracker, frame: int, t: float, dets, desc, real: dict, split: dict) -> dict:
    """One forced-UNKNOWN frame on a copy. `real` = the real run's {track_id: detection index} on this frame."""
    trk = copy.deepcopy(snap)
    before = {x.track_id for x in trk._tracks if x.observed_last_frame}
    ft = trk.update(frame, t, dets, CameraObservation.identity(CameraStatus.UNKNOWN), desc, None)
    row = {"tracks": len(before), "boxes": sum(d.score >= trk.cfg.detection.score_high for d in dets),
           "carried": ft.camera.status == CameraStatus.CARRIED, "kept": 0, "right": 0, "wrong": 0, "unchecked": 0,
           "reason": next((d["reason"] for d in ft.decisions if d["kind"] == "carry_refused"), None), "wrong_ids": [],
           "info": next(({k: d.get(k) for k in ("tracks", "boxes", "clear", "other_shift", "shift", "scatter_h")}
                         for d in ft.decisions if d["kind"] in ("carry", "carry_refused")), None)}
    if not row["carried"]:
        return row
    owner = {i: tid for tid, i in real.items()}
    for o in ft.tracks:
        if o.track_id not in before or o.detection_index is None:
            continue
        row["kept"] += 1
        tid, i = o.track_id, o.detection_index
        if real.get(tid) == i or tid in split.get(owner.get(i), ()):
            row["right"] += 1         # the same box under the same id, or under the id a settle split gave that body
        elif tid in real or i in owner:
            row["wrong"] += 1
            row["wrong_ids"].append([tid, i, real.get(tid), owner.get(i), o.identity.value])
            row["wrong_certain"] = row.get("wrong_certain", 0) + (o.identity.value == "CERTAIN")
        else:
            row["unchecked"] += 1
    return row


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--detections", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--steps", default="1,2,3")
    ap.add_argument("--jumps", default="0.5,1,2,5")
    ap.add_argument("--force", default=None, help="PERIOD,LENGTH in frames: force UNKNOWN in the real run")
    ap.add_argument("--carry-on", action="store_true", help="switch tracking.camera_unknown_carry on over the config")
    ap.add_argument("--out", default=None, help="tracks document of the real run (with --force or --carry-on)")
    ap.add_argument("--first", type=int, default=None)
    ap.add_argument("--last", type=int, default=None)
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    probe_cfg = dataclasses.replace(cfg, tracking=dataclasses.replace(cfg.tracking, camera_unknown_carry=True))
    if a.carry_on:
        cfg = probe_cfg
    video = VideoSource(a.video)
    ddoc = read_json(a.detections)
    validate_detections(ddoc)
    det_frames = {fr["frame"]: fr for fr in ddoc["frames"]}
    first, last = min(det_frames), max(det_frames)
    if a.first is not None or a.last is not None:
        if a.out:
            raise SystemExit("--out needs the whole clip")
        first, last = max(first, a.first or first), min(last, a.last or last)
    fps = video.meta.fps
    steps = [int(x) for x in a.steps.split(",") if x]
    jumps = {x: max(1, int(round(float(x) * fps))) for x in a.jumps.split(",") if x}
    force = tuple(int(x) for x in a.force.split(",")) if a.force else None

    cam = CameraMotionEstimator(cfg.camera, video.meta.width, video.meta.height, fps)
    trk = MultiPlayerTracker(cfg, video.meta.width, video.meta.height)
    snaps: dict = {}                      # frame -> (tracker after that frame with the carry on, its time)
    keep_for = max([0, *steps, *jumps.values()]) + 1
    frames, log, rows, forced = [], [], [], 0
    split: dict = {}
    for n, (i, t, img) in enumerate(video.frames(first, last + 1)):
        dets = detections_from_frame(det_frames[i])
        boxes = [d.box for d in dets]
        desc = describe(img, boxes, cfg.appearance)
        obs = cam.observe(img, boxes)
        if force and obs.status == CameraStatus.OK and n % force[0] < force[1] and n >= force[0]:
            obs = CameraObservation.identity(CameraStatus.UNKNOWN, hist_distance=obs.hist_distance)
            forced += 1
        ft = trk.update(i, t, dets, obs, desc, None)
        frames.append(tracks_frame(ft, cfg.output))
        log.extend({"frame": i, **d} for d in ft.decisions)
        real = {o.track_id: o.detection_index for o in ft.tracks if o.detection_index is not None}
        for d in ft.decisions:            # settle split: the new id continues the old id's body (chains followed)
            if d["kind"] == "spawn" and d.get("split_of"):
                split[d["track_id"]] = (d["split_of"], *split.get(d["split_of"], ()))
        if n % a.every == 0 and ft.camera.status == CameraStatus.OK:
            for kind, table in (("near", {str(s): s for s in steps}), ("far", jumps)):
                for name, back in table.items():
                    s = snaps.get(i - back)
                    if s is not None:
                        rows.append({"frame": i, "kind": kind, "back": name,
                                     **_probe(s[0], i, s[1] + 1.0 / fps, dets, desc, real, split)})
        snap = copy.deepcopy(trk)
        snap.cfg, snap.tc = probe_cfg, probe_cfg.tracking
        snaps[i] = (snap, t)
        snaps.pop(i - keep_for, None)

    def agg(sel):
        c = Counter()
        for r in sel:
            c["samples"] += 1
            c["carried_frames"] += r["carried"]
            for k in ("tracks", "kept", "right", "wrong", "unchecked"):
                c[k] += r[k]
            c["wrong_certain"] += r.get("wrong_certain", 0)
            if not r["carried"]:
                c["refused:" + str(r["reason"])] += 1
        return dict(c)

    summary = {"video": Path(a.video).name, "frames": len(frames), "fps": fps, "forced_unknown_frames": forced,
               "camera": dict(Counter(f["camera"]["status"] for f in frames)),
               "ended": dict(Counter(e[1] for f in frames for e in f["ended"])),
               "tracks": len(trk.summaries()),
               "carry_decisions": dict(Counter(
                   d["kind"] + (":" + d["reason"] if d["kind"] == "carry_refused" else "")
                   for d in log if d["kind"] in ("carry", "carry_refused"))),
               "probe": {f"{k}:{b}": agg([r for r in rows if r["kind"] == k and r["back"] == b])
                         for k, b in sorted({(r["kind"], r["back"]) for r in rows})},
               "wrong": [{k: r[k] for k in ("frame", "kind", "back", "wrong_ids")} for r in rows if r["wrong"]],
               "refused": [{k: r[k] for k in ("frame", "kind", "back", "reason", "info")}
                           for r in rows if not r["carried"] and r["kind"] == "near"],
               "carried": [{k: r[k] for k in ("frame", "kind", "back", "info", "kept", "wrong")}
                           for r in rows if r["carried"]]}
    Path(a.summary).write_text(json.dumps(summary, indent=1))
    if a.out:
        doc = {"schema": TRACKS_SCHEMA[0], "schema_version": TRACKS_SCHEMA[1],
               "provenance": build_provenance(config_sha256=cfg.sha256(), argv=sys.argv,
                                              inputs={"video": video.meta.sha256, "detections": sha256_doc(ddoc)}),
               "video": video.meta.to_dict(), "detections_sha256": sha256_doc(ddoc), "frames": frames,
               "tracklets": tracklet_rows(trk.summaries())}
        validate_tracks(doc, ddoc)
        write_jsonl_atomic(Path(a.out).with_suffix(".decisions.jsonl"), log)
        write_json_atomic(a.out, doc)
    print(json.dumps({k: summary[k] for k in ("video", "frames", "camera", "tracks", "carry_decisions")}))
    for k, v in summary["probe"].items():
        print(k, v)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
