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


# The mechanism tests use the values the rule was built with (1.0 s, overlap 0.0); the default is 0.5 s / 0.2 since
# 2026-12-15 (records/track_settle_split_fix_2026-12-15), checked in DefaultSetting.
ON = with_tracking(settle_uncertain=True, settle_s=1.0, settle_max_overlap_iou=0.0)
OFF = with_tracking(settle_uncertain=False, settle_s=1.0, settle_max_overlap_iou=0.0)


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
        self.assertIn(TRACKS_SCHEMA[1], ("2.4.0", "2.5.0"))       # 2.5.0 (+ CARRIED camera status) keeps these rules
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


def _hidden_behind_settler(cfg, n=60, visible=15, speed_px=1.5):
    """A stands still; B, same look, walks out from behind A's right edge and is marked A's rival. B is then missed
    behind A (occluded by A, sticky while A is observed) and its prediction drifts clear of A, so A stands alone and
    settles while B still names A as its occluder (demo-half finding 2026-12-15, settle_s < occlusion_max_s)."""
    trk = MultiPlayerTracker(cfg, 1920, 1080)
    a_box, frames = (100.0, 100.0, 140.0, 180.0), []
    for f in range(n):
        x = 104.0 + speed_px * f
        boxes = [a_box] + ([(x, 100.0, x + 40.0, 180.0)] if f < visible else [])
        frames.append(trk.update(f, f / FPS, [Detection(b, 0.9, 0) for b in boxes], _cam(f), [kit(0)] * len(boxes)))
        if f == visible - 1:
            a, b = trk._tracks[:2]
            trk._mark_rivals(a, b, f / FPS)
            a.uncertain_episodes, b.uncertain_episodes = 1, 1
    return trk, frames


class SettleSplitOfAnOccluder(unittest.TestCase):
    """The settle split ends the occluder's id and continues its body under a new id on the same frame: the hidden
    track's occluder follows the body to the new id (it must name a live track)."""

    def _doc(self, frames, trk):
        return {"schema": "spana.tracks", "schema_version": TRACKS_SCHEMA[1], "provenance": {}, "video": {},
                "detections_sha256": "0" * 64, "frames": [tracks_frame(f, CFG.output) for f in frames],
                "tracklets": tracklet_rows(trk.summaries())}

    def test_the_occluder_follows_the_split_to_the_new_id(self):
        for ov, s in ((0.2, 0.5), (0.1, 0.5), (0.0, 0.5)):
            with self.subTest(overlap=ov, settle_s=s):
                trk, frames = _hidden_behind_settler(with_tracking(settle_max_overlap_iou=ov, settle_s=s))
                split = [(ft.frame_index, d) for ft in frames for d in ft.decisions
                         if d["kind"] == "spawn" and d.get("split_of") == "T000001"]
                self.assertEqual(len(split), 1)
                f_split, new = split[0][0], split[0][1]["track_id"]
                rows = {o.track_id: o for o in frames[f_split].tracks}
                self.assertNotIn("T000001", rows)
                self.assertEqual(rows["T000002"].occluder, new)          # B is still hidden, behind the same body
                self.assertEqual(rows["T000002"].identity_rivals, ("T000001",))   # who B may be is not rewritten
                validate_tracks(self._doc(frames, trk))

    def test_at_1_0_s_the_hidden_track_is_lost_before_the_occluder_settles(self):
        trk, frames = _hidden_behind_settler(ON)                     # 0.0 / 1.0: settle_s >= occlusion_max_s
        self.assertGreaterEqual(ON.tracking.settle_s, ON.tracking.occlusion_max_s)
        f_split = next(ft.frame_index for ft in frames for t, r in ft.ended if r == EndReason.IDENTITY_SETTLED)
        self.assertTrue(all(o.occluder is None for o in frames[f_split].tracks))
        validate_tracks(self._doc(frames, trk))



class DefaultSetting(unittest.TestCase):
    def test_default_is_the_adopted_looser_settle(self):
        self.assertTrue(CFG.tracking.settle_uncertain)
        self.assertEqual((CFG.tracking.settle_max_overlap_iou, CFG.tracking.settle_s), (0.2, 0.5))   # 2026-12-15

    def test_default_splits_an_occluder_and_stays_valid(self):
        self.assertLess(CFG.tracking.settle_s, CFG.tracking.occlusion_max_s)     # the case the fix is for
        trk, frames = _hidden_behind_settler(CFG)
        self.assertTrue([1 for ft in frames for _, r in ft.ended if r == EndReason.IDENTITY_SETTLED])
        doc = {"schema": "spana.tracks", "schema_version": TRACKS_SCHEMA[1], "provenance": {}, "video": {},
               "detections_sha256": "0" * 64, "frames": [tracks_frame(f, CFG.output) for f in frames],
               "tracklets": tracklet_rows(trk.summaries())}
        validate_tracks(doc)


if __name__ == "__main__":
    unittest.main()
