"""Camera UNKNOWN carry (tracking.camera_unknown_carry, CODE TASK 2026-12-19, records/keep_ids_camera_unknown_2026-12-19).

A frame whose camera motion is UNKNOWN (never a CUT) used to end every track. With the switch on the tracker looks for
the one shift the boxes before and after agree on; accepted, that shift is the frame's camera motion (status CARRIED,
spana.tracks 2.5.0), no epoch starts and the ordinary association runs. It stays a break when the boxes do not support
one shift. One test per guard; generic synthetic scenes only.
"""
from __future__ import annotations

import copy
import dataclasses
import unittest
from pathlib import Path

import numpy as np

from spana.artifacts import TRACKS_SCHEMA, ArtifactError, tracklet_rows, tracks_frame, validate_tracks
from spana.config import ConfigError, load_config
from spana.records import CameraObservation, CameraStatus, Detection, EndReason, IdentityState
from spana.tracking.tracker import MultiPlayerTracker
from tests.synth import kit

CFG = load_config(Path(__file__).resolve().parents[1] / "config" / "default.yaml")
FPS = 25


def with_tracking(**kw):
    return dataclasses.replace(CFG, tracking=dataclasses.replace(CFG.tracking, **kw))


ON = with_tracking(camera_unknown_carry=True)
OFF = with_tracking(camera_unknown_carry=False)

# Eight players spread over the picture, irregularly (no shift maps the set onto itself), 100 px tall.
SPOTS = [(200, 300), (420, 520), (610, 260), (830, 610), (1010, 380), (1220, 700), (1400, 330), (1650, 560)]
H, W = 100.0, 40.0


def box(c, h=H, w=W):
    return (c[0] - w / 2, c[1] - h / 2, c[0] + w / 2, c[1] + h / 2)


def cam(status, f=1):
    return CameraObservation.identity(CameraStatus.FIRST if f == 0 else status, inliers=0)


def warm(cfg, spots=SPOTS, frames=10, kits=None):
    """Tracks confirmed on a still camera. Returns (tracker, list of FrameTracks)."""
    trk = MultiPlayerTracker(cfg, 1920, 1080)
    kits = kits or [kit(i % 3) for i in range(len(spots))]
    out = [trk.update(f, f / FPS, [Detection(box(c), 0.9, 0) for c in spots], cam(CameraStatus.OK, f), kits)
           for f in range(frames)]
    return trk, out, kits


def step(trk, f, spots, kits, status=CameraStatus.UNKNOWN, scores=None):
    dets = [Detection(box(c), 0.9 if scores is None else scores[i], 0) for i, c in enumerate(spots)]
    return trk.update(f, f / FPS, dets, cam(status), kits)


def ids(ft):
    return {o.track_id for o in ft.tracks if o.detection_index is not None}


def shifted(spots, dx, dy=0.0):
    return [(x + dx, y + dy) for x, y in spots]


def reason(ft):
    return next((d["reason"] for d in ft.decisions if d["kind"] == "carry_refused"), None)


class Carry(unittest.TestCase):
    def test_switched_off_an_unknown_frame_ends_every_track(self):
        trk, out, kits = warm(OFF)
        before = ids(out[-1])
        ft = step(trk, 10, shifted(SPOTS, 60), kits)
        self.assertEqual(ft.camera.status, CameraStatus.UNKNOWN)
        self.assertEqual({(t, r) for t, r in ft.ended}, {(t, EndReason.CAMERA_MOTION_UNKNOWN) for t in before})
        self.assertFalse(ids(ft) & before)
        self.assertTrue(all(o.epoch == 1 for o in ft.tracks))
        self.assertFalse(any(d["kind"] in ("carry", "carry_refused") for d in ft.decisions))

    def test_a_pan_keeps_every_number(self):
        trk, out, kits = warm(ON)
        before = {o.track_id: o.detection_index for o in out[-1].tracks}
        ft = step(trk, 10, shifted(SPOTS, 60, -12), kits)            # 0.6 body heights in one frame: outside any gate
        self.assertEqual(ft.camera.status, CameraStatus.CARRIED)
        self.assertEqual(ft.ended, [])
        self.assertEqual({o.track_id: o.detection_index for o in ft.tracks}, before)   # same id on the same player
        self.assertTrue(all(o.epoch == 0 and o.identity == IdentityState.CERTAIN and not o.contested
                            for o in ft.tracks))
        a = np.asarray(ft.camera.affine)
        np.testing.assert_allclose(a, [[1, 0, 60], [0, 1, -12]], atol=1e-6)
        self.assertEqual(ft.camera.inliers, len(SPOTS))
        self.assertEqual(next(d for d in ft.decisions if d["kind"] == "carry")["clear"], len(SPOTS))

    def test_a_run_of_unknown_frames_is_carried_frame_by_frame(self):
        trk, out, kits = warm(ON)
        before = ids(out[-1])
        for n in range(1, 26):                                      # one second of panning with no camera estimate
            ft = step(trk, 9 + n, shifted(SPOTS, 45 * n), kits) if 45 * n < 200 else \
                step(trk, 9 + n, shifted(SPOTS, 45 * (n % 4)), kits)
            self.assertEqual(ft.camera.status, CameraStatus.CARRIED)
        self.assertEqual(ids(ft), before)

    def test_a_cut_is_never_carried(self):
        trk, out, kits = warm(ON)
        before = ids(out[-1])
        ft = step(trk, 10, SPOTS, kits, status=CameraStatus.CUT)   # the very same boxes: still a cut
        self.assertEqual(ft.camera.status, CameraStatus.CUT)
        self.assertEqual({(t, r) for t, r in ft.ended}, {(t, EndReason.CAMERA_CUT) for t in before})
        self.assertFalse(any(d["kind"] in ("carry", "carry_refused") for d in ft.decisions))

    def test_most_boxes_not_matching_is_a_break(self):
        """A cut the cut detector missed: three players happen to line up under one shift, five do not."""
        trk, out, kits = warm(ON, frames=10)
        moved = shifted(SPOTS[:3], 30) + [(x + 30 + 170 * (-1) ** i, y + 140) for i, (x, y) in enumerate(SPOTS[3:])]
        before = ids(out[-1])
        ft = step(trk, 10, moved, kits)
        self.assertEqual(ft.camera.status, CameraStatus.UNKNOWN)
        self.assertIn(reason(ft), ("MOST_BOXES_DO_NOT_MATCH", "TOO_FEW_CLEAR"))
        self.assertEqual({t for t, _ in ft.ended}, before)
        self.assertTrue(all(o.epoch == 1 for o in ft.tracks))

    def test_more_boxes_than_tracks_is_a_break(self):
        """Every track finds a box, but the picture now holds twice as many people: not the same view."""
        trk, out, kits = warm(ON)
        extra = [(x + 95, y - 150) for x, y in SPOTS] + [(300, 900)]
        ft = step(trk, 10, shifted(SPOTS, 20) + extra, kits + kits + [kit(0)])
        self.assertEqual(ft.camera.status, CameraStatus.UNKNOWN)
        self.assertEqual(reason(ft), "MOST_BOXES_DO_NOT_MATCH")

    def test_too_few_boxes_is_a_break(self):
        trk, out, kits = warm(ON, spots=SPOTS[:3])
        self.assertEqual(CFG.tracking.carry_min_tracks, 4)
        ft = step(trk, 10, shifted(SPOTS[:3], 40), kits)
        self.assertEqual(ft.camera.status, CameraStatus.UNKNOWN)
        self.assertEqual(reason(ft), "TOO_FEW_BOXES")
        self.assertEqual(len(ft.ended), 3)

    def test_two_possible_shifts_is_a_break(self):
        """An evenly spaced line of same-looking players: a pan by one spacing fits almost as well as no pan."""
        line = [(300 + 150 * i, 500) for i in range(7)]
        trk, out, kits = warm(ON, spots=line, kits=[kit(0)] * 7)
        ft = step(trk, 10, line, kits)
        self.assertEqual(ft.camera.status, CameraStatus.UNKNOWN)
        self.assertEqual(reason(ft), "TWO_SHIFTS")
        self.assertEqual(len(ft.ended), 7)

    def test_boxes_that_each_moved_their_own_way_are_a_break(self):
        """A jump in time on the same view: every player is near where he was, none exactly. One frame apart the
        boxes agree to a few hundredths of a body height."""
        trk, out, kits = warm(ON)
        r = np.random.default_rng(3)
        ang = r.uniform(0, 2 * np.pi, len(SPOTS))
        moved = [(x + 20 * np.cos(a), y + 20 * np.sin(a)) for (x, y), a in zip(SPOTS, ang)]   # 0.2 body heights each
        ft = step(trk, 10, moved, kits)
        self.assertEqual(ft.camera.status, CameraStatus.UNKNOWN)
        self.assertEqual(reason(ft), "BOXES_DISAGREE")
        self.assertEqual(len(ft.ended), len(SPOTS))

    def test_a_neighbour_too_close_is_not_a_clear_fit_and_cannot_vote(self):
        """Pairs standing within the margin of each other do not count towards the shift: four clear tracks are
        needed, here only three are left."""
        pairs = SPOTS[:3] + [(1000, 500), (1018, 500), (1500, 800), (1518, 800)]
        trk = MultiPlayerTracker(ON, 1920, 1080)
        kits = [kit(0)] * len(pairs)
        for f in range(10):
            trk.update(f, f / FPS, [Detection(box(c), 0.9, 0) for c in pairs], cam(CameraStatus.OK, f), kits)
        ft = step(trk, 10, shifted(pairs, 50), kits)
        self.assertEqual(ft.camera.status, CameraStatus.UNKNOWN)
        self.assertEqual(reason(ft), "TOO_FEW_CLEAR")

    def test_two_tracks_fitting_one_box_are_uncertain_never_a_silent_pick(self):
        """After the shift two same-looking tracks stand over ONE box. The ordinary rules decide, as on any frame:
        whoever takes it is contested and both are IDENTITY_UNCERTAIN."""
        pair = [(1000, 500), (1020, 500)]
        spots = SPOTS + pair
        kits = [kit(i % 3) for i in range(len(SPOTS))] + [kit(1), kit(1)]
        trk, out, _ = warm(ON, spots=spots, kits=kits)
        a, b = [o.track_id for o in out[-1].tracks][-2:]
        now = shifted(SPOTS, 50) + [(1060, 500)]                      # the eight agree on +50; one box between the two
        ft = step(trk, 10, now, kits[:len(SPOTS)] + [kit(1)])
        self.assertEqual(ft.camera.status, CameraStatus.CARRIED)
        rows = {o.track_id: o for o in ft.tracks}
        holder = [t for t in (a, b) if t in rows and rows[t].detection_index is not None]
        self.assertEqual(len(holder), 1)
        self.assertTrue(rows[holder[0]].contested)
        self.assertEqual({rows[t].identity for t in (a, b) if t in rows}, {IdentityState.IDENTITY_UNCERTAIN})

    def test_nothing_is_learned_from_a_carried_frame(self):
        trk, out, kits = warm(ON)
        look = [t.appearance.copy() for t in trk._tracks]
        other = [kit(i % 3, seed=11 + i) for i in range(len(SPOTS))]   # the same kits, a little different
        step(trk, 10, shifted(SPOTS, 50), other)
        for t, a in zip(trk._tracks, look):
            np.testing.assert_array_equal(t.appearance, a)
        step(trk, 11, shifted(SPOTS, 50), other, status=CameraStatus.OK)
        self.assertTrue(any(not np.array_equal(t.appearance, a) for t, a in zip(trk._tracks, look)))

    def test_a_hidden_track_is_carried_along_and_comes_back_under_its_number(self):
        """A track unobserved on the frame before (missed detection) is moved by the shift like every other and is
        recovered by the ordinary short-gap rule; the carry itself only ever votes with tracks it saw."""
        trk, out, kits = warm(ON)
        last = [o.track_id for o in out[-1].tracks][-1]
        step(trk, 10, SPOTS[:-1], kits[:-1], status=CameraStatus.OK)             # the last player is missed once
        ft = step(trk, 11, shifted(SPOTS, 60), kits)                             # pan, estimate unknown, he is back
        self.assertEqual(ft.camera.status, CameraStatus.CARRIED)
        row = next(o for o in ft.tracks if o.track_id == last)
        self.assertIsNotNone(row.detection_index)
        self.assertEqual(row.recoveries, 1)


class Document(unittest.TestCase):
    def _doc(self, frames, trk, version=TRACKS_SCHEMA[1]):
        return {"schema": "spana.tracks", "schema_version": version, "provenance": {}, "video": {},
                "detections_sha256": "0" * 64, "frames": [tracks_frame(f, CFG.output) for f in frames],
                "tracklets": tracklet_rows(trk.summaries())}

    def _carried(self):
        trk, out, kits = warm(ON)
        out.append(step(trk, 10, shifted(SPOTS, 60), kits))
        out.append(step(trk, 11, shifted(SPOTS, 60), kits, status=CameraStatus.OK))
        return trk, out

    def test_a_carried_frame_validates_as_2_5_0_only(self):
        self.assertEqual(TRACKS_SCHEMA[1], "2.5.0")
        trk, out = self._carried()
        doc = self._doc(out, trk)
        self.assertEqual(doc["frames"][10]["camera"]["status"], "CARRIED")
        validate_tracks(doc)
        old = copy.deepcopy(doc)
        old["schema_version"] = "2.4.0"
        with self.assertRaises(ArtifactError):
            validate_tracks(old)

    def test_carried_must_be_a_translation_agreed_by_boxes(self):
        trk, out = self._carried()
        doc = self._doc(out, trk)
        bad = copy.deepcopy(doc)
        bad["frames"][10]["camera"]["affine"][0][0] = 1.01
        with self.assertRaises(ArtifactError):
            validate_tracks(bad)
        bad = copy.deepcopy(doc)
        bad["frames"][10]["camera"]["inliers"] = 1
        with self.assertRaises(ArtifactError):
            validate_tracks(bad)

    def test_unknown_still_means_every_track_ended(self):
        """A document may not call a frame UNKNOWN and let tracks live through it: UNKNOWN stays a break for every
        reader; only CARRIED continues."""
        trk, out = self._carried()
        bad = self._doc(out, trk)
        bad["frames"][10]["camera"]["status"] = "UNKNOWN"
        with self.assertRaises(ArtifactError):
            validate_tracks(bad)

    def test_a_refused_carry_writes_today_s_document(self):
        trk, out, kits = warm(ON, spots=SPOTS[:3])
        out.append(step(trk, 10, shifted(SPOTS[:3], 40), kits))
        doc = self._doc(out, trk)
        validate_tracks(doc)
        old = copy.deepcopy(doc)
        old["schema_version"] = "2.4.0"                                # nothing in it needs 2.5.0
        validate_tracks(old)


class Config(unittest.TestCase):
    def test_values_are_in_config_and_checked(self):
        t = CFG.tracking
        self.assertEqual((t.carry_gate_h, t.carry_clear_margin_h, t.carry_max_height_ratio, t.carry_min_tracks,
                          t.carry_min_share, t.carry_max_alt_share, t.carry_max_scatter_h),
                         (0.35, 0.25, 1.3, 4, 0.6, 0.5, 0.08))
        for bad in (dict(carry_min_share=0.5), dict(carry_min_tracks=1), dict(carry_max_height_ratio=0.9),
                    dict(carry_gate_h=0.0), dict(carry_clear_margin_h=0.0), dict(carry_max_alt_share=1.5),
                    dict(carry_max_scatter_h=0.5), dict(carry_max_scatter_h=0.0)):
            with self.assertRaises(ConfigError, msg=str(bad)):
                dataclasses.replace(t, **bad).validate()


if __name__ == "__main__":
    unittest.main()
