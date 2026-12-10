"""Settle rule (tracking.settle_uncertain, DECISIONS 2026-12-10, records/track_settle_2026-12-10).

An IDENTITY_UNCERTAIN track that stands alone (observed, uncontested, no other live track's box over it, no new
trigger) for settle_s is one player from then on. A track born uncertain becomes CERTAIN in place (resolved_by
SETTLED). A track with a CERTAIN past ends IDENTITY_SETTLED and a new CERTAIN track continues on the same box, so
no track id joins the two sides of a possible swap. On by default since 2026-12-10. Generic synthetic scenes only.
"""
from __future__ import annotations

import copy
import dataclasses
import unittest
from pathlib import Path

from spana.artifacts import TRACKS_SCHEMA, ArtifactError, tracklet_rows, tracks_frame, validate_tracks
from spana.config import load_config
from spana.records import CameraObservation, CameraStatus, Detection, EndReason, FrameTracks, IdentityState
from spana.tracking.tracker import MultiPlayerTracker
from tests.synth import Player, kit, run

CFG = load_config(Path(__file__).resolve().parents[1] / "config" / "default.yaml")
FPS = 25


def with_tracking(**kw):
    return dataclasses.replace(CFG, tracking=dataclasses.replace(CFG.tracking, **kw))


ON = with_tracking(settle_uncertain=True)
OFF = with_tracking(settle_uncertain=False)


def _cam(f):
    return CameraObservation.identity(CameraStatus.FIRST if f == 0 else CameraStatus.OK, inliers=100)


def _crossed_pair(cfg, gap_px=10.0):
    """Two same-look confirmed tracks, CERTAIN for 0.4 s, then marked rivals by a nested (crossing) frame."""
    trk = MultiPlayerTracker(cfg, 1920, 1080)
    boxes = [(100.0, 100.0, 140.0, 180.0), (140.0 + gap_px, 100.0, 180.0 + gap_px, 180.0)]
    frames = []
    for f in range(10):
        frames.append(trk.update(f, f / FPS, [Detection(b, 0.9, 0) for b in boxes], _cam(f), [kit(0), kit(0)]))
    a, b = trk._tracks
    trk._mark_rivals(a, b, 9 / FPS)
    a.uncertain_episodes, b.uncertain_episodes = 1, 1
    return trk, boxes, frames


def _continue(trk, boxes, frames, seconds, start=10):
    for f in range(start, start + int(round(seconds * FPS))):
        frames.append(trk.update(f, f / FPS, [Detection(b, 0.9, 0) for b in boxes], _cam(f), [kit(0), kit(0)]))
    return frames


class SettleWithACertainPast(unittest.TestCase):
    def test_switched_off_the_pair_stays_uncertain(self):
        self.assertTrue(CFG.tracking.settle_uncertain)             # on by default (Nathan, 2026-12-10)
        trk, boxes, frames = _crossed_pair(OFF)
        _continue(trk, boxes, frames, 3.0)
        self.assertTrue(all(o.identity == IdentityState.IDENTITY_UNCERTAIN for o in frames[-1].tracks))
        self.assertEqual({o.track_id for o in frames[-1].tracks}, {"T000001", "T000002"})

    def test_standing_alone_splits_into_new_certain_tracks(self):
        trk, boxes, frames = _crossed_pair(ON)
        _continue(trk, boxes, frames, 3.0)
        ended = [(ft.frame_index, tid, r) for ft in frames for tid, r in ft.ended]
        self.assertEqual({(tid, r) for _, tid, r in ended},
                         {("T000001", EndReason.IDENTITY_SETTLED), ("T000002", EndReason.IDENTITY_SETTLED)})
        f_split = ended[0][0]
        # not before settle_s of standing alone after the trigger (frame 9)
        self.assertGreaterEqual((f_split - 10) / FPS, ON.tracking.settle_s - 1e-9)
        new = {o.track_id: o for o in frames[f_split].tracks}
        self.assertEqual(set(new), {"T000003", "T000004"})
        for o in new.values():
            self.assertEqual(o.identity, IdentityState.CERTAIN)
            self.assertTrue(o.confirmed)
            self.assertEqual((o.age_frames, o.observed_frames, o.uncertain_episodes), (0, 1, 0))
            self.assertIsNone(o.resolved_by)
            self.assertEqual(set(o.possible_predecessors), {"T000001", "T000002"})     # either side of the swap
        # before the split every row of the old ids was uncertain: no CERTAIN row joins the two sides
        for ft in frames[10:f_split]:
            self.assertTrue(all(o.identity == IdentityState.IDENTITY_UNCERTAIN for o in ft.tracks))
        self.assertTrue(all(o.identity == IdentityState.CERTAIN for o in frames[-1].tracks))

    def test_an_overlapping_neighbour_blocks_the_settle(self):
        trk, boxes, frames = _crossed_pair(ON, gap_px=-8.0)        # the two boxes overlap on every frame
        _continue(trk, boxes, frames, 3.0)
        self.assertFalse([e for ft in frames for e in ft.ended])
        self.assertTrue(all(o.identity == IdentityState.IDENTITY_UNCERTAIN for o in frames[-1].tracks))

    def test_a_new_trigger_restarts_the_run(self):
        trk, boxes, frames = _crossed_pair(ON)
        _continue(trk, boxes, frames, 0.8)                         # 20 frames alone: not yet settle_s
        a, b = trk._tracks
        trk._mark_rivals(a, b, 29 / FPS)                           # contested again
        _continue(trk, boxes, frames, 0.8, start=30)
        self.assertFalse([e for ft in frames for e in ft.ended])   # 0.8 s + 0.8 s is not one continuous second
        _continue(trk, boxes, frames, 0.4, start=50)
        self.assertTrue([e for ft in frames for e in ft.ended])


def _h1(cfg, seconds=5.0):
    """A hidden pair of same-look players: the track born next to them names both (ambiguous spawn), then the
    moving player walks away and stands alone."""
    a = Player("A", (700, 500), (0, 0), height=90, appearance=kit(0), visible=lambda t: not (1.2 <= t < 1.2 + 1.5 / 25))
    b = Player("B", (560, 495), (110, 0), appearance=kit(0), visible=lambda t: not (0.9 <= t < 1.2))
    return run([a, b], fps=FPS, duration_s=seconds, config=cfg)


class SettleBornUncertain(unittest.TestCase):
    def test_born_uncertain_clears_in_place_as_settled(self):
        res = _h1(ON)
        born = {o.track_id for ft in res.frames for o in ft.tracks
                if o.age_frames == 0 and o.identity == IdentityState.IDENTITY_UNCERTAIN}
        self.assertTrue(born)
        settled = [o for ft in res.frames for o in ft.tracks if o.resolved_by == "SETTLED"]
        self.assertTrue(settled)
        self.assertTrue({o.track_id for o in settled} <= born)     # same id: it never had a CERTAIN past
        self.assertFalse([e for ft in res.frames for e in ft.ended if e[1] == EndReason.IDENTITY_SETTLED])
        for o in settled:
            self.assertEqual(o.identity, IdentityState.CERTAIN)
            self.assertEqual(o.uncertain_episodes, 1)
            self.assertGreaterEqual(len(o.possible_predecessors), 2)   # who it was before stays open
        rows = [d for ft in res.frames for d in ft.decisions
                if d["kind"] == "identity_resolved" and d["resolved_by"] == "SETTLED"]
        self.assertTrue(rows and all(d["alone_s"] >= ON.tracking.settle_s - 1e-9 for d in rows))

    def test_off_never_settles(self):
        res = _h1(OFF)
        self.assertFalse([o for ft in res.frames for o in ft.tracks if o.resolved_by == "SETTLED"])


class Tracks240(unittest.TestCase):
    def _doc(self, frames, trk, version=TRACKS_SCHEMA[1]):
        return {"schema": "spana.tracks", "schema_version": version, "provenance": {}, "video": {},
                "detections_sha256": "0" * 64, "frames": [tracks_frame(f, CFG.output) for f in frames],
                "tracklets": tracklet_rows(trk.summaries())}

    def test_split_and_settled_documents_validate_only_as_2_4_0(self):
        self.assertEqual(TRACKS_SCHEMA[1], "2.4.0")
        trk, boxes, frames = _crossed_pair(ON)
        _continue(trk, boxes, frames, 3.0)
        doc = self._doc(frames, trk)
        validate_tracks(doc)
        old = copy.deepcopy(doc)
        old["schema_version"] = "2.3.0"
        with self.assertRaises(ArtifactError):                     # IDENTITY_SETTLED is not a 2.3.0 end reason
            validate_tracks(old)
        res = _h1(ON)
        doc = self._doc(res.frames, res.tracker)
        validate_tracks(doc)
        old = copy.deepcopy(doc)
        old["schema_version"] = "2.3.0"
        with self.assertRaises(ArtifactError):                     # resolved_by SETTLED is not a 2.3.0 value
            validate_tracks(old)

    def test_a_confirmed_start_needs_a_settled_split(self):
        trk, boxes, frames = _crossed_pair(ON)
        _continue(trk, boxes, frames, 3.0)
        doc = self._doc(frames, trk)
        bad = copy.deepcopy(doc)
        for fr in bad["frames"]:
            fr["ended"] = [[t, "LOST_EXPIRED" if r == "IDENTITY_SETTLED" else r] for t, r in fr["ended"]]
        for r in bad["tracklets"]:
            if r["end_reason"] == "IDENTITY_SETTLED":
                r["end_reason"] = "LOST_EXPIRED"
        with self.assertRaises(ArtifactError):
            validate_tracks(bad)


if __name__ == "__main__":
    unittest.main()
