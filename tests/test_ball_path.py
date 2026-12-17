"""Ball path v1 (spana/ball/path.py, spana.ball_path 1.2.0): the ball decided offline over all sightings.
Every scene runs the real ball tracker on scripted candidates and builds the spana.ball 1.5.0 document the way
`spana.cli ball` does. The error patterns are those found on DEV (records/ball_*_2026-11-23)."""
from __future__ import annotations

import copy
import dataclasses
import json
import tempfile
import unittest
from pathlib import Path

from spana import cli
from spana.artifacts import (BALL_SCHEMA, ArtifactError, ball_frame, ball_hypothesis_rows, sha256_doc, validate_ball,
                             validate_ball_path)
from spana.ball.path import as_ball_answers, ball_path, ball_path_document, summary
from spana.ball.tracker import BallTracker
from spana.ball_labels import validate_record
from spana.records import CameraStatus
from tests.synth import CONFIG_PATH, cfg
from tests.test_ball_score import label_record
from tests.test_ball_tracker import ball, cam
from tools.ball_score import load_config as load_score_config
from tools.ball_score import score_clip

CFG = cfg()
PC = CFG.ball_path
FPS, W, H = 25.0, 1280, 720
SHA = "a" * 64


def ball_doc(frames, cams=None, players=None, fps=FPS, ball_cfg=None, grass=None, gap=None) -> dict:
    """spana.ball 1.5.0 of scripted candidate lists (one list per frame), built like `spana.cli ball`.
    grass: None = grass not measured; else a function (frame index, x, y) -> is that point on the grass.
    gap: None = no player tracks; else a function (frame index, x, y) -> pixels to the nearest player box."""
    bc = ball_cfg or CFG.ball
    trk = BallTracker(bc, W, H)
    rows = []
    for i, cands in enumerate(frames):
        c = cams[i] if cams else (cam(CameraStatus.FIRST) if i == 0 else cam())
        bf = trk.update(i, i / fps, cands, c, players)
        rows.append(ball_frame(bf, CFG.output, None if grass is None else [grass(i, s[1], s[2]) for s in bf.sightings],
                               None if gap is None else [gap(i, s[1], s[2]) for s in bf.sightings]))
    doc = {"schema": BALL_SCHEMA[0], "schema_version": BALL_SCHEMA[1], "provenance": {},
           "video": {"path": "synthetic", "sha256": SHA, "fps": fps, "width": W, "height": H,
                     "frame_count_reported": len(frames), "timestamp_source": "synthetic"},
           "detections_sha256": "0" * 64, "tracks_sha256": None if gap is None else "1" * 64,
           "ball_config": dataclasses.asdict(bc),
           "grass_config": None if grass is None else json.loads(json.dumps(dataclasses.asdict(CFG.ball_grass))),
           "frames": rows, "hypotheses": ball_hypothesis_rows(trk.summaries())}
    validate_ball(doc)
    return doc


def path_of(frames, pc=PC, **kw):
    bdoc = ball_doc(frames, **kw)
    doc = ball_path_document(bdoc, pc, {}, sha256_doc(bdoc))
    validate_ball_path(doc, bdoc)
    return doc, bdoc


def states(doc):
    return [(f["state"], f["reason"]) for f in doc["frames"]]


def moving(i, x0=100, y=300, step=6):
    return ball(x0 + step * i, y)


SEEN = ("SEEN", "CONFIDENT_STRETCH")


class ConfidentStretch(unittest.TestCase):
    def test_steady_ball_is_seen_on_every_frame_with_its_position(self):
        doc, bdoc = path_of([[moving(i)] for i in range(60)])
        self.assertEqual(set(states(doc)), {SEEN})                     # also the frames before online confirmation
        self.assertEqual(bdoc["frames"][0]["state"], "LOST")
        self.assertEqual([f["center"] for f in doc["frames"]], [[100.0 + 6 * i, 300.0] for i in range(60)])
        self.assertEqual((len(doc["stretches"]), doc["stretches"][0]["confident"], doc["gaps"]), (1, True, []))

    def test_short_false_objects_are_never_the_ball(self):
        cases = {"phantom, 2 sightings": [1, 1], "phantom answered on 2 frames (4 sightings)": [1] * 4,
                 "glove / jersey, 5 frames": [1] * 5, "boot, 6 of 8 frames": [1, 1, 0, 1, 1, 0, 1, 1]}
        for name, pattern in cases.items():
            frames = [[] for _ in range(10)] + [[ball(600, 400)] if on else [] for on in pattern] + \
                     [[] for _ in range(30)]
            with self.subTest(name):
                doc, bdoc = path_of(frames)
                self.assertEqual(set(states(doc)), {("UNKNOWN", "NO_BALL")})
                self.assertFalse(any(s["confident"] for s in doc["stretches"]))
                self.assertTrue(doc["stretches"])                                   # recorded, not hidden
        for n, answered in ((4, 2), (5, 3)):                                        # pass 1 alone answers them
            _, bdoc = path_of([[] for _ in range(10)] + [[ball(600, 400)]] * n + [[] for _ in range(30)])
            self.assertEqual(sum(f["state"] == "OBSERVED" for f in bdoc["frames"]), answered)

    def test_long_flicker_is_never_the_ball(self):
        # confirmed by 3 frames in a row, then seen every 4th frame for 3 s: one long stretch at ~25 %
        doc, _ = path_of([[ball(600, 400)] if i < 3 or i % 4 == 0 else [] for i in range(75)])
        self.assertNotIn(SEEN, set(states(doc)))
        longest = max(doc["stretches"], key=lambda s: s["duration_s"])
        self.assertGreater(longest["duration_s"], 2.5)
        self.assertLess(longest["density"], PC.min_density)

    def test_false_object_does_not_block_the_real_ball(self):
        # a false object is selected first; the real ball appears while it is still followed
        frames = [[ball(900, 500)] if i < 8 else [] for i in range(60)]
        for i in range(4, 60):
            frames[i] = frames[i] + [moving(i)]
        doc, bdoc = path_of(frames)
        self.assertNotIn("OBSERVED", {f["state"] for f in bdoc["frames"][8:14]})    # pass 1: ambiguous / waiting
        self.assertEqual(set(states(doc)[4:]), {SEEN})
        self.assertTrue(all(f["center"][1] == 300.0 for f in doc["frames"][4:]))

    def test_thresholds_come_from_config(self):
        five = [[] for _ in range(10)] + [[ball(600, 400)]] * 5 + [[] for _ in range(30)]
        short, _ = path_of(five, pc=dataclasses.replace(PC, min_stretch_s=0.1))
        self.assertIn(SEEN, set(states(short)))
        flicker = [[ball(600, 400)] if i < 3 or i % 4 == 0 else [] for i in range(75)]
        loose, _ = path_of(flicker, pc=dataclasses.replace(PC, min_density=0.2))
        self.assertIn(SEEN, set(states(loose)))


class HolesAndGaps(unittest.TestCase):
    def setUp(self):
        self.pre = [[] for _ in range(5)]

    def test_short_hole_stays_one_stretch_without_a_position(self):
        frames = [[moving(i)] if not 30 <= i < 35 else [] for i in range(60)]      # 0.2 s unseen
        doc, _ = path_of(frames)
        self.assertEqual({s for s in states(doc)[30:35]}, {("UNKNOWN", "HOLE")})
        self.assertTrue(all(f["center"] is None and f["stretch"] for f in doc["frames"][30:35]))
        self.assertEqual((len([s for s in doc["stretches"] if s["confident"]]), doc["gaps"]), (1, []))

    def test_long_hole_is_a_gap_recorded_from_both_ends(self):
        frames = self.pre + [[moving(i)] if not 30 <= i < 45 else [] for i in range(75)]   # 0.6 s unseen
        doc, _ = path_of(frames)
        st = states(doc)
        self.assertEqual(set(st[:5]), {("UNKNOWN", "NO_BALL")})
        self.assertEqual(set(st[35:50]), {("UNKNOWN", "GAP")})
        self.assertEqual(set(st[5:35]) | set(st[50:]), {SEEN})
        (g,) = doc["gaps"]
        self.assertEqual((g["from"]["frame"], g["to"]["frame"], g["frames"], g["kind"]), (34, 50, 15, "OPEN"))
        self.assertEqual(g["from"]["center"], doc["frames"][34]["center"])
        self.assertAlmostEqual(g["duration_s"], 16 / FPS)
        self.assertLess(g["distance_d"], g["allowed_d"])
        wide, _ = path_of(frames, pc=dataclasses.replace(PC, max_hole_s=1.0))
        self.assertEqual(wide["gaps"], [])                                         # one stretch: a hole, not a gap

    def test_implausible_gap_is_flagged(self):
        # with the default speed bound (150 d/s) almost any gap is reachable; a slow bound shows the rule itself
        slow = dataclasses.replace(CFG.ball, max_speed_d_per_s=20.0)                # allowed after 0.64 s: 15.8 d
        first = [[ball(100 + 2 * i, 300)] for i in range(30)]
        for x, kind in ((250, "OPEN"), (1250, "IMPLAUSIBLE")):                     # 9 d / 109 d from frame 29
            frames = first + [[] for _ in range(15)] + [[ball(x, 300)] for _ in range(30)]
            doc, _ = path_of(frames, ball_cfg=slow)
            with self.subTest(x=x):
                self.assertEqual([g["kind"] for g in doc["gaps"]], [kind])
                self.assertEqual({s for s in states(doc)[45:]}, {SEEN})             # both stretches stay answers
        doc, _ = path_of(first + [[] for _ in range(15)] + [[ball(1250, 300)] for _ in range(30)])
        self.assertEqual([g["kind"] for g in doc["gaps"]], ["OPEN"])               # default bound: reachable

    def test_false_tail_after_a_hole_is_not_the_ball(self):
        # real ball 40 frames; unseen 5; then the tracker rejoins a different object 150 px off the path for 5 frames
        frames = [[moving(i)] for i in range(40)] + [[] for _ in range(5)] + \
                 [[ball(100 + 6 * 45, 450)] for _ in range(5)] + [[] for _ in range(25)]
        doc, bdoc = path_of(frames)
        self.assertEqual(len({s["hypothesis"] for f in bdoc["frames"] for s in f["sightings"]}), 1)   # one hypothesis
        self.assertGreater(bdoc["frames"][45]["sightings"][0]["rejoin_d"], CFG.ball.reacquire_max_d)
        self.assertEqual(set(states(doc)[:40]), {SEEN})
        self.assertNotIn(SEEN, set(states(doc)[40:]))                              # the tail is never an answer
        self.assertEqual([s["confident"] for s in doc["stretches"]], [True, False])
        loose = dataclasses.replace(CFG.ball, reacquire_max_d=1000.0)             # without the split: the tail is SEEN
        tail, _ = path_of(frames, ball_cfg=loose)
        self.assertIn(SEEN, set(states(tail)[45:50]))

    def test_kicked_ball_that_goes_on_is_kept_with_a_gap_between(self):
        # real ball 40 frames; unseen 3; found 150 px off its path (a kick) and followed for another second
        frames = [[moving(i)] for i in range(40)] + [[], [], []] + [[ball(100 + 6 * 43 + 4 * k, 450 - 2 * k)]
                                                                     for k in range(27)]
        doc, _ = path_of(frames)
        self.assertEqual(set(states(doc)[:40]) | set(states(doc)[43:]), {SEEN})
        self.assertEqual([s["confident"] for s in doc["stretches"]], [True, True])
        (g,) = doc["gaps"]
        self.assertEqual((g["from"]["frame"], g["to"]["frame"], g["frames"], g["kind"]), (39, 43, 3, "OPEN"))
        self.assertEqual({s for s in states(doc)[40:43]}, {("UNKNOWN", "GAP")})

    def test_camera_cut_inside_a_gap(self):
        n = 75
        cams = [cam(CameraStatus.FIRST)] + [cam() for _ in range(n - 1)]
        cams[38] = cam(CameraStatus.CUT)
        frames = [[moving(i)] if not 30 <= i < 45 else [] for i in range(n)]
        doc, _ = path_of(frames, cams=cams)
        (g,) = doc["gaps"]
        self.assertEqual((g["kind"], g["distance_d"], g["allowed_d"]), ("CAMERA_BREAK", None, None))

    def test_unknown_camera_inside_a_gap_is_a_camera_break(self):
        n = 75
        cams = [cam(CameraStatus.FIRST)] + [cam() for _ in range(n - 1)]
        cams[38] = cam(CameraStatus.UNKNOWN)
        doc, _ = path_of([[moving(i)] if not 30 <= i < 45 else [] for i in range(n)], cams=cams)
        self.assertEqual([g["kind"] for g in doc["gaps"]], ["CAMERA_BREAK"])

    def test_cut_while_the_ball_is_seen_gives_adjacent_segments(self):
        n = 60
        cams = [cam(CameraStatus.FIRST)] + [cam() for _ in range(n - 1)]
        cams[30] = cam(CameraStatus.CUT)
        doc, _ = path_of([[moving(i)] for i in range(n)], cams=cams)
        self.assertEqual(set(states(doc)), {SEEN})
        (g,) = doc["gaps"]
        self.assertEqual((g["from"]["frame"], g["to"]["frame"], g["frames"], g["kind"]), (29, 30, 0, "CAMERA_BREAK"))

    def test_trailing_frames_after_the_last_stretch_are_no_ball(self):
        doc, _ = path_of([[moving(i)] for i in range(30)] + [[] for _ in range(20)])
        self.assertEqual(set(states(doc)[30:]), {("UNKNOWN", "NO_BALL")})
        self.assertEqual(doc["gaps"], [])

    def test_known_limit_a_near_rejoin_onto_another_object_is_accepted(self):
        # DESIGN "risks added after the review", item 1: unseen 3 frames, then something within 3 diameters of the
        # predicted position that then goes its own way. Nothing here can tell it from the ball: it stays SEEN.
        # Pinned so that a later change to this behaviour is visible.
        frames = [[moving(i)] for i in range(40)] + [[], [], []] + \
                 [[ball(100 + 6 * 43 + 5, 300 + 12 + 5 * k)] for k in range(20)]
        doc, bdoc = path_of(frames)
        self.assertLessEqual(bdoc["frames"][43]["sightings"][0]["rejoin_d"], CFG.ball.reacquire_max_d)
        self.assertEqual(set(states(doc)[43:]), {SEEN})
        self.assertEqual(len([s for s in doc["stretches"] if s["confident"]]), 1)

    def test_camera_pan_is_compensated_in_the_plausibility_check(self):
        # a ball at rest on the pitch while the camera pans 80 px per frame during the gap (1200 px in the picture)
        n, pan = 75, 80.0
        cams = [cam(CameraStatus.FIRST)] + [cam(dx=pan) if 30 <= i < 45 else cam() for i in range(1, n)]
        x = lambda i: 40.0 + pan * min(max(i - 29, 0), 15)        # noqa: E731
        frames = [[ball(x(i), 300)] if not 30 <= i < 45 else [] for i in range(n)]
        doc, _ = path_of(frames, cams=cams)
        (g,) = doc["gaps"]
        self.assertEqual(g["kind"], "OPEN")
        self.assertLess(g["distance_d"], 1.0)                                       # carried: it did not move


class Boundaries(unittest.TestCase):
    """Exactly at each setting (30 fps, where 0.4 s and 0.5 s are whole frames): >= keeps, > splits."""

    @staticmethod
    def frames(sighted, n, rejoin=None):
        return [{"frame": i, "t": round(i / 30.0, 6), "camera_status": "OK",
                 "camera_affine": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                 "sightings": [{"hypothesis": "B000001", "rejoin_d": (rejoin or {}).get(i), "center": [9.0 * i, 50.0],
                                "diameter": 10.0, "on_grass": None, "player_gap": None}] if i in sighted else []}
                for i in range(n)]

    def rows(self, sighted, n, rejoin=None):
        from spana.ball.path import stretches
        return stretches(self.frames(set(sighted), n, rejoin), PC, CFG.ball.reacquire_max_d, CFG.ball.min_diameter_px, CFG.ball.gate_base_d, CFG.ball.max_speed_d_per_s)

    def test_duration(self):
        self.assertEqual([r["confident"] for r in self.rows(range(16), 16)], [True])      # 15 / 30 = 0.5 s exactly
        self.assertEqual([r["confident"] for r in self.rows(range(15), 15)], [False])     # 0.4667 s

    def test_density(self):
        half = [0, 1, 3, 5, 7, 9, 11, 15]                                              # 8 of 16 frames
        self.assertEqual([(r["density"], r["confident"]) for r in self.rows(half, 16)], [(0.5, True)])
        self.assertEqual([r["confident"] for r in self.rows([0, 3, 5, 7, 9, 11, 15], 16)], [False])   # 7 of 16

    def test_hole(self):
        self.assertEqual(len(self.rows(list(range(5)) + [16, 17], 18)), 1)               # 12 frames = 0.4 s: one
        self.assertEqual(len(self.rows(list(range(5)) + [17, 18], 19)), 2)               # 13 frames: split

    def test_far_rejoin(self):
        at = CFG.ball.reacquire_max_d
        self.assertEqual(len(self.rows([0, 1, 2, 5, 6], 7, {5: at})), 1)                 # exactly the bound: near
        self.assertEqual(len(self.rows([0, 1, 2, 5, 6], 7, {5: at + 0.001})), 2)

    def test_unknown_camera_breaks_a_stretch_like_a_cut(self):
        from spana.ball.path import stretches
        for status in ("CUT", "UNKNOWN"):
            fr = self.frames(set(range(40)), 40)
            fr[20]["camera_status"] = status
            self.assertEqual(len(stretches(fr, PC, CFG.ball.reacquire_max_d, CFG.ball.min_diameter_px, CFG.ball.gate_base_d, CFG.ball.max_speed_d_per_s)), 2, status)


class Safeguards(unittest.TestCase):
    def test_a_stretch_never_spans_a_camera_break(self):
        # the tracker ends every hypothesis at a cut; the path must not rely on that
        from spana.ball.path import stretches
        frames = [{"frame": i, "t": i / FPS, "camera_status": "CUT" if i == 20 else "OK",
                   "camera_affine": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                   "sightings": [{"hypothesis": "B000001", "rejoin_d": None, "center": [50.0, 50.0], "diameter": 10.0,
                                  "on_grass": None, "player_gap": None}]} for i in range(40)]
        rows = stretches(frames, PC, CFG.ball.reacquire_max_d, CFG.ball.min_diameter_px, CFG.ball.gate_base_d, CFG.ball.max_speed_d_per_s)
        self.assertEqual([(r["first_frame"], r["last_frame"]) for r in rows], [(0, 19), (20, 39)])
        frames[20]["camera_status"] = "OK"
        self.assertEqual(len(stretches(frames, PC, CFG.ball.reacquire_max_d, CFG.ball.min_diameter_px, CFG.ball.gate_base_d, CFG.ball.max_speed_d_per_s)), 1)

    def test_no_frame_but_seen_ever_carries_a_position(self):
        scenes = ([[moving(i)] if not 30 <= i < 45 else [] for i in range(75)],
                  [[moving(i)] if i % 3 else [] for i in range(60)],
                  [[moving(i), ball(1100 - 3 * i, 600)] for i in range(40)])
        for frames in scenes:
            doc, _ = path_of(frames)
            for f in doc["frames"]:
                self.assertEqual(f["state"] == "SEEN", f["center"] is not None)
                self.assertEqual(f["state"] == "SEEN", f["score"] is not None)


class OneBall(unittest.TestCase):
    def test_two_confident_stretches_at_once_are_a_conflict(self):
        frames = [[moving(i)] if i < 50 else [] for i in range(80)]                 # A: frames 0-49
        for i in range(30, 80):
            frames[i] = frames[i] + [ball(1100 - 3 * i, 600)]                       # B: frames 30-79
        doc, _ = path_of(frames)
        st = states(doc)
        self.assertEqual(set(st[:30]) | set(st[50:]), {SEEN})
        self.assertEqual(set(st[30:50]), {("UNKNOWN", "CONFLICT")})
        self.assertTrue(all(f["center"] is None for f in doc["frames"][30:50]))
        self.assertEqual([g["kind"] for g in doc["gaps"]], ["CONFLICT"])
        self.assertEqual((doc["gaps"][0]["from"]["frame"], doc["gaps"][0]["to"]["frame"]), (29, 50))
        self.frames = frames

    def test_gap_kind_precedence(self):
        self.test_two_confident_stretches_at_once_are_a_conflict()
        slow = dataclasses.replace(CFG.ball, max_speed_d_per_s=20.0)                # the 29 -> 50 gap is also too far
        doc, _ = path_of(self.frames, ball_cfg=slow)
        (g,) = doc["gaps"]
        self.assertEqual(g["kind"], "CONFLICT")                                     # CONFLICT before IMPLAUSIBLE
        self.assertGreater(g["distance_d"], g["allowed_d"])
        # A on frames 0-59, B on 20-79, a cut at 40: conflict on 20-59, with the cut inside it
        frames = [[moving(i)] if i < 60 else [] for i in range(80)]
        for i in range(20, 80):
            frames[i] = frames[i] + [ball(1100 - 3 * i, 600)]
        cams = [cam(CameraStatus.FIRST)] + [cam() for _ in range(79)]
        cams[40] = cam(CameraStatus.CUT)
        doc, _ = path_of(frames, cams=cams)
        (g,) = doc["gaps"]
        self.assertEqual((g["from"]["frame"], g["to"]["frame"]), (19, 60))
        self.assertEqual(set(states(doc)[20:60]), {("UNKNOWN", "CONFLICT")})
        self.assertEqual((g["kind"], g["distance_d"]), ("CAMERA_BREAK", None))      # CAMERA_BREAK before CONFLICT


class OffPitchStatic(unittest.TestCase):
    """Rule 2b (records/ball_off_pitch_static_v1_2026-12-03/DESIGN.md): a stretch with every sighting off the grass
    that does not move is not the ball. The grass is everything below y = 200 px in these scenes."""
    BASE = dataclasses.replace(PC, spare_moving_rival=False)                 # this rule alone (default: on since 2026-12-06)
    ON = dataclasses.replace(BASE, off_pitch_static=True)
    GRASS = staticmethod(lambda i, x, y: y > 200)
    N = 40

    def one(self, frames, pc=None, grass=GRASS, **kw):
        doc, bdoc = path_of(frames, pc=pc or self.ON, grass=grass, **kw)
        return doc, doc["stretches"]

    def test_still_object_off_the_grass_is_not_the_ball(self):
        frames = [[ball(900 + (i % 2), 80)] for i in range(self.N)]              # 1 px of detector jitter
        doc, (st,) = self.one(frames)
        self.assertEqual((st["confident"], st["on_grass"], st["off_pitch_static"]), (True, 0, True))
        self.assertLess(st["extent_d"], 0.2)
        self.assertEqual(set(states(doc)), {("UNKNOWN", "NO_BALL")})             # no answer, no position, no stretch
        self.assertTrue(all(f["stretch"] is None and f["center"] is None for f in doc["frames"]))
        self.assertEqual((summary(doc)["seen"], summary(doc)["off_pitch_static"]), (0, 1))

    def test_default_config_keeps_the_rule_off_but_writes_the_evidence(self):
        self.assertFalse(PC.off_pitch_static)
        doc, (st,) = self.one([[ball(900, 80)] for _ in range(self.N)], pc=PC)
        self.assertEqual((st["on_grass"], st["extent_d"], st["off_pitch_static"]), (0, 0.0, False))
        self.assertEqual(set(states(doc)), {SEEN})
        self.assertEqual(summary(doc)["off_pitch_static"], 0)

    def test_ball_in_the_air_is_off_the_grass_but_moves(self):
        doc, (st,) = self.one([[moving(i, y=80)] for i in range(self.N)])
        self.assertEqual((st["on_grass"], st["off_pitch_static"]), (0, False))
        self.assertGreater(st["extent_d"], 20)
        self.assertEqual(set(states(doc)), {SEEN})

    def test_ball_at_rest_on_the_pitch_is_kept(self):
        doc, (st,) = self.one([[ball(600, 400)] for _ in range(self.N)])         # free kick, corner
        self.assertEqual((st["on_grass"], st["extent_d"], st["off_pitch_static"]), (self.N, 0.0, False))
        self.assertEqual(set(states(doc)), {SEEN})

    def test_one_sighting_on_the_grass_keeps_the_stretch(self):
        doc, (st,) = self.one([[ball(900, 80)] for _ in range(self.N)], grass=lambda i, x, y: i == 7)
        self.assertEqual((st["on_grass"], st["off_pitch_static"]), (1, False))
        self.assertEqual(set(states(doc)), {SEEN})

    def test_unmeasured_grass_blocks_the_rule(self):
        doc, (st,) = self.one([[ball(900, 80)] for _ in range(self.N)], grass=None)
        self.assertEqual((st["on_grass"], st["off_pitch_static"]), (None, False))
        self.assertEqual(set(states(doc)), {SEEN})

    def test_it_no_longer_blocks_the_real_ball_seen_at_the_same_time(self):
        frames = [[moving(i), ball(900, 80)] for i in range(self.N)]
        off, _ = self.one(frames, pc=self.BASE)
        self.assertEqual(set(states(off)), {("UNKNOWN", "CONFLICT")})            # two confident stretches at once
        on, rows = self.one(frames)
        self.assertEqual(set(states(on)), {SEEN})
        self.assertEqual([f["center"] for f in on["frames"]], [[100.0 + 6 * i, 300.0] for i in range(self.N)])
        self.assertEqual(sorted(r["off_pitch_static"] for r in rows), [False, True])

    def test_camera_motion_is_removed_before_stillness_is_judged(self):
        pan = 12.0
        cams = [cam(CameraStatus.FIRST)] + [cam(dx=pan) for _ in range(1, self.N)]
        fixed_in_the_world = [[ball(300 + pan * i, 80)] for i in range(self.N)]  # the picture slides, it does not
        _, (st,) = self.one(fixed_in_the_world, cams=cams)
        self.assertEqual((st["extent_d"], st["off_pitch_static"]), (0.0, True))
        fixed_in_the_picture = [[ball(300, 80)] for _ in range(self.N)]          # it travels with the camera
        doc, (st,) = self.one(fixed_in_the_picture, cams=cams)
        self.assertEqual((st["extent_d"], st["off_pitch_static"]), (pan * (self.N - 1) / 10.0, False))
        self.assertEqual(set(states(doc)), {SEEN})

    def test_extent_is_the_largest_distance_between_two_sightings_not_start_to_end(self):
        frames = [[ball(900 + 2 * min(i, self.N - 1 - i), 80)] for i in range(self.N)]   # out 38 px and back
        _, (st,) = self.one(frames)
        self.assertEqual((st["extent_d"], st["off_pitch_static"]), (3.8, False))

    def test_extent_is_in_ball_diameters_and_the_threshold_comes_from_config(self):
        drift = lambda d: [[ball(900 + 0.5 * i, 80, d=d)] for i in range(self.N)]    # noqa: E731  19.5 px in all
        _, (small,) = self.one(drift(10.0))
        _, (large,) = self.one(drift(30.0))
        self.assertEqual((small["extent_d"], small["off_pitch_static"]), (1.95, False))
        self.assertEqual((large["extent_d"], large["off_pitch_static"]), (0.65, True))
        _, (st,) = self.one(drift(10.0), pc=dataclasses.replace(self.ON, static_max_extent_d=2.0))
        self.assertTrue(st["off_pitch_static"])
        _, (st,) = self.one(drift(30.0), pc=dataclasses.replace(self.ON, static_max_extent_d=0.65))
        self.assertFalse(st["off_pitch_static"])                                 # below, not at

    def test_a_tiny_detection_is_measured_against_the_diameter_floor(self):
        d = CFG.ball.min_diameter_px / 2
        _, (st,) = self.one([[ball(900 + 0.1 * i, 80, d=d)] for i in range(self.N)])
        self.assertEqual(st["extent_d"], round(0.1 * (self.N - 1) / CFG.ball.min_diameter_px, 3))

    def test_validator_refuses_a_stretch_marked_against_the_rule(self):
        frames = [[moving(i), ball(900, 80)] for i in range(self.N)]
        doc, bdoc = path_of(frames, pc=self.ON, grass=self.GRASS)
        flip = lambda d, want: [{**r, "off_pitch_static": not r["off_pitch_static"]}     # noqa: E731
                                if r["off_pitch_static"] is want else r for r in d["stretches"]]
        with self.assertRaises(ArtifactError):                                   # the moving ball, marked
            validate_ball_path({**doc, "stretches": flip(doc, False)})
        with self.assertRaises(ArtifactError):                                   # unmarked: now two cover the frames
            validate_ball_path({**doc, "stretches": flip(doc, True)})
        off = {**doc, "ball_path_config": {**doc["ball_path_config"], "off_pitch_static": False}}
        with self.assertRaises(ArtifactError):                                   # marked, with the rule switched off
            validate_ball_path(off)
        bad = copy.deepcopy(doc)
        bad["stretches"][0]["extent_d"] = -1.0
        with self.assertRaises(ArtifactError):
            validate_ball_path(bad)
        fudged = copy.deepcopy(doc)                                              # a number changed: recomputation
        fudged["stretches"][0]["extent_d"] += 0.001
        validate_ball_path(doc, bdoc)
        with self.assertRaises(ArtifactError):
            validate_ball_path(fudged, bdoc)

    def test_measurement_configs_are_the_default_with_the_stated_changes_only(self):
        from spana.config import load_config
        base = load_config(CONFIG_PATH).to_dict()
        records = Path(__file__).resolve().parents[1] / "records"
        mine = "ball_off_pitch_static_v1_2026-12-03"
        frozen_off = {("ball_path", "still_jump_silent"): False,     # all measured before the freeze of 2026-12-07
                      ("ball_path", "outlier_silent"): False,        # switched these two on
                      ("keepers", "enabled"): False,                 # ... and before the keeper rules were on
                      ("team", "keeper_from_slots"): False,          #     (decision 2026-12-14)
                      ("team", "short_segments"): False,             # ... and before short segments were on (2026-12-14)
                      ("team", "start_fill"): False,                 # ... and before the start fill was on (2026-12-14)
                      ("team", "crowd_answers"): False,              # ... and before crowd answers were on (2026-12-14)
                      ("tracking", "keep_ambiguous_box"): False,     # ... and before the kept ambiguous box (2026-12-14)
                      ("tracking", "settle_s"): 1.0,                 # ... and before the looser settle (2026-12-15)
                      ("tracking", "settle_max_overlap_iou"): 0.0,
                      ("team", "kit_looks"): False,                  # ... and before the kit looks (2026-12-15)
                      ("target", "sam2_bridge"): False,              # ... and before the SAM 2 bridges (2026-12-17)
                      ("target", "reacquire_after_exit"): False}     # ... and before the automatic re-find (2026-12-17)
        still_off = {("ball_path", "still_rivals_silent"): False, **frozen_off}   # ... and before that rule was on
        rival_off = {("ball_path", "spare_moving_rival"): False, **still_off}   # ... and these before the moving rival
        spare_off = {("ball_path", "spare_ball"): False, **rival_off}  # ... and these before the spare-ball rule
        for name, want in ((f"{mine}/rule_on", {("ball_path", "off_pitch_static"): True, **spare_off}),
                           (f"{mine}/rule_on_tiled", {("ball_path", "off_pitch_static"): True,
                                                      ("ball", "tile_size_frac"): 1.0, **spare_off}),
                           ("ball_spare_ball_v1_2026-12-03/rule_on", rival_off),
                           ("ball_spare_ball_v2_2026-12-06/rule_on", still_off),
                           ("ball_hypothesis_link_2026-12-06/rule_on", {("ball_path", "link_same_hypothesis"): True, **still_off}),
                           ("ball_still_rivals_2026-12-06/rule_on", frozen_off),
                           ("ball_spare_ball_v1_2026-12-03/rule_on_tiled", {("ball", "tile_size_frac"): 1.0, **rival_off}),
                           ("ball_tiling_v1_2026-11-23/tiling_on", {("ball", "tile_size_frac"): 1.0, **spare_off})):
            got = load_config(records / f"{name}.config.yaml").to_dict()
            diff = {(sec, k): v for sec, body in got.items() if isinstance(body, dict)
                    for k, v in body.items() if base[sec][k] != v}
            self.assertEqual(diff, want, name)

    def test_bad_setting_refused(self):
        raw = __import__("yaml").safe_load(Path(CONFIG_PATH).read_text())
        from spana.config import ConfigError, config_from_dict
        for bad in ({"static_max_extent_d": 0}, {"off_pitch_static": 1}, {"spare_ball": 1}, {"still_window_s": 0},
                    {"still_max_move_d": 0}, {"link_max_wait_s": -1}, {"link_max_d": 0}, {"spare_min_player_gap_d": 0},
                    {"spare_moving_rival": 1}, {"spare_ball": False, "spare_moving_rival": True}):
            with self.subTest(bad), self.assertRaises(ConfigError):
                config_from_dict({**raw, "ball_path": {**raw["ball_path"], **bad}})
        with self.assertRaises(ConfigError):
            config_from_dict({**raw, "ball_path": {**raw["ball_path"], "still_jump_silent": 1}})
        for bad in ({"hsv_lower": [30, 40]}, {"hsv_upper": [20, 255, 255]}, {"dilate_frac": 1.5}, {"convex_hull": 1}):
            with self.subTest(bad), self.assertRaises(ConfigError):
                config_from_dict({**raw, "ball_grass": {**raw["ball_grass"], **bad}})


class SpareBall(unittest.TestCase):
    """Rule 2c (records/ball_spare_ball_v1_2026-12-03/DESIGN.md): a confident stretch that is still, never linked to
    a stretch that moved, with no player near on any sighting, is a spare ball and not the ball."""
    ON = dataclasses.replace(PC, spare_ball=True, spare_moving_rival=False)  # the guard rule alone (rival: MovingRival)
    OFF = dataclasses.replace(PC, spare_ball=False, spare_moving_rival=False)
    FAR = staticmethod(lambda i, x, y: 400.0)       # 40 ball diameters to the nearest player, everywhere
    N = 40

    def one(self, frames, pc=None, gap=FAR, **kw):
        doc, bdoc = path_of(frames, pc=pc or self.ON, gap=gap, **kw)
        return doc, doc["stretches"]

    # ------------------------------------------------------------------ the three conditions, through the tracker
    def test_still_ball_away_from_every_player_is_a_spare_ball(self):
        frames = [[ball(900 + (i % 2), 400)] for i in range(self.N)]             # 1 px of detector jitter
        doc, (st,) = self.one(frames)
        self.assertEqual((st["confident"], st["moved"], st["player_gap_d"], st["spare_ball"]), (True, False, 40.0, True))
        self.assertEqual(st["move_d"], 0.1)
        self.assertEqual(set(states(doc)), {("UNKNOWN", "NO_BALL")})             # no answer, no position, no stretch
        self.assertTrue(all(f["stretch"] is None and f["center"] is None for f in doc["frames"]))
        self.assertEqual((summary(doc)["seen"], summary(doc)["spare_ball"]), (0, 1))

    def test_the_rule_is_on_by_default_and_switched_off_still_writes_the_evidence(self):
        self.assertTrue(PC.spare_ball)                                           # DECISIONS 2026-12-04
        doc, (st,) = self.one([[ball(900, 400)] for _ in range(self.N)], pc=PC)
        self.assertTrue(st["spare_ball"])
        doc, (st,) = self.one([[ball(900, 400)] for _ in range(self.N)], pc=self.OFF)
        self.assertEqual((st["move_d"], st["player_gap_d"], st["moved"], st["spare_ball"]), (0.0, 40.0, False, False))
        self.assertEqual(set(states(doc)), {SEEN})
        self.assertEqual(summary(doc)["spare_ball"], 0)

    def test_a_ball_that_moves_is_never_a_spare_ball(self):
        doc, (st,) = self.one([[moving(i)] for i in range(self.N)])
        self.assertEqual((st["move_d"], st["moved"], st["spare_ball"]), (3.6, True, False))   # 6 px x 6 frames / 10
        self.assertEqual(set(states(doc)), {SEEN})

    def test_a_player_near_on_one_sighting_keeps_the_stretch(self):
        doc, (st,) = self.one([[ball(900, 400)] for _ in range(self.N)], gap=lambda i, x, y: 30.0 if i == 7 else 400.0)
        self.assertEqual((st["player_gap_d"], st["moved"], st["spare_ball"]), (3.0, False, False))
        self.assertEqual(set(states(doc)), {SEEN})

    def test_without_player_tracks_the_rule_removes_nothing(self):
        doc, (st,) = self.one([[ball(900, 400)] for _ in range(self.N)], gap=None)
        self.assertEqual((st["player_gap_d"], st["moved"], st["spare_ball"]), (None, False, False))
        self.assertEqual(set(states(doc)), {SEEN})

    def test_of_two_balls_the_one_that_moved_wins(self):
        frames = [[moving(i), ball(900, 400)] for i in range(self.N)]
        off, _ = self.one(frames, pc=self.OFF)
        self.assertEqual(set(states(off)), {("UNKNOWN", "CONFLICT")})            # two confident stretches at once
        on, rows = self.one(frames)
        self.assertEqual(set(states(on)), {SEEN})
        self.assertEqual([f["center"] for f in on["frames"]], [[100.0 + 6 * i, 300.0] for i in range(self.N)])
        self.assertEqual(sorted(r["spare_ball"] for r in rows), [False, True])

    def test_camera_motion_is_removed_before_stillness_is_judged(self):
        pan = 12.0
        cams = [cam(CameraStatus.FIRST)] + [cam(dx=pan) for _ in range(1, self.N)]
        fixed_in_the_world = [[ball(300 + pan * i, 400)] for i in range(self.N)]  # the picture slides, it does not
        _, (st,) = self.one(fixed_in_the_world, cams=cams)
        self.assertEqual((st["move_d"], st["spare_ball"]), (0.0, True))
        fixed_in_the_picture = [[ball(300, 400)] for _ in range(self.N)]         # it travels with the camera
        doc, (st,) = self.one(fixed_in_the_picture, cams=cams)
        self.assertEqual((st["move_d"], st["moved"], st["spare_ball"]), (7.2, True, False))    # 12 px x 6 frames / 10
        self.assertEqual(set(states(doc)), {SEEN})

    def test_slow_drift_over_a_long_stretch_is_still(self):
        # what the whole-stretch extent got wrong on FRESH_09: 0.5 px a frame adds up, but not within the window
        _, (st,) = self.one([[ball(900 + 0.5 * i, 400)] for i in range(self.N)])
        self.assertEqual((st["extent_d"], st["move_d"], st["spare_ball"]), (1.95, 0.3, True))

    def test_stillness_is_in_ball_diameters_and_the_settings_come_from_config(self):
        step = lambda d: [[ball(900 + 3.0 * i, 400, d=d)] for i in range(self.N)]    # noqa: E731  18 px in 0.24 s
        _, (small,) = self.one(step(10.0))
        _, (large,) = self.one(step(30.0), gap=lambda i, x, y: 1200.0)
        self.assertEqual((small["move_d"], small["spare_ball"]), (1.8, False))
        self.assertEqual((large["move_d"], large["player_gap_d"], large["spare_ball"]), (0.6, 40.0, True))
        _, (st,) = self.one(step(10.0), pc=dataclasses.replace(self.ON, still_max_move_d=2.0))
        self.assertTrue(st["spare_ball"])
        _, (st,) = self.one(step(10.0), pc=dataclasses.replace(self.ON, still_max_move_d=1.8))
        self.assertEqual((st["moved"], st["spare_ball"]), (True, False))         # below, not at
        _, (st,) = self.one(step(10.0), pc=dataclasses.replace(self.ON, still_window_s=0.12))   # 3 frames: 9 px
        self.assertEqual((st["move_d"], st["spare_ball"]), (0.9, True))

    def test_player_distance_is_in_ball_diameters_above_not_at_the_setting(self):
        still = lambda d=10.0: [[ball(900, 400, d=d)] for _ in range(self.N)]    # noqa: E731
        _, (st,) = self.one(still(), gap=lambda i, x, y: 100.0)
        self.assertEqual((st["player_gap_d"], st["spare_ball"]), (10.0, False))  # at the setting: a player is near
        _, (st,) = self.one(still(), gap=lambda i, x, y: 101.0)
        self.assertEqual((st["player_gap_d"], st["spare_ball"]), (10.1, True))
        _, (st,) = self.one(still(), gap=lambda i, x, y: 101.0, pc=dataclasses.replace(self.ON, spare_min_player_gap_d=12.0))
        self.assertFalse(st["spare_ball"])
        _, (st,) = self.one(still(30.0), gap=lambda i, x, y: 150.0)              # a big ball: 5 diameters
        self.assertEqual((st["player_gap_d"], st["spare_ball"]), (5.0, False))
        d = CFG.ball.min_diameter_px / 2                                         # a tiny detection: the diameter floor
        _, (st,) = self.one(still(d), gap=lambda i, x, y: 20.0)
        self.assertEqual((st["player_gap_d"], st["spare_ball"]), (20.0 / CFG.ball.min_diameter_px, False))

    # ------------------------------------------------------------------ links, on hand-built sightings at 30 fps
    @staticmethod
    def scene(parts, n, cuts=()):
        """parts: (hypothesis, first frame, last frame, x at first, px per frame, player gap px). y = 400."""
        frames = [{"frame": i, "t": round(i / 30.0, 6), "camera_status": "CUT" if i in cuts else "OK",
                   "camera_affine": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], "sightings": []} for i in range(n)]
        for hid, a, b, x, step, gap in parts:
            for i in range(a, b + 1):
                frames[i]["sightings"].append({"hypothesis": hid, "rejoin_d": None, "center": [x + step * (i - a), 400.0],
                                               "diameter": 10.0, "on_grass": True, "player_gap": gap})
        return frames

    def marks(self, parts, n, pc=None, cuts=()):
        from spana.ball.path import stretches
        rows = stretches(self.scene(parts, n, cuts), pc or self.ON, CFG.ball.reacquire_max_d, CFG.ball.min_diameter_px, CFG.ball.gate_base_d, CFG.ball.max_speed_d_per_s)
        return [(r["first_frame"], r["moved"], r["spare_ball"]) for r in rows]

    def test_a_ball_seen_moving_that_comes_to_rest_is_still_the_match_ball(self):
        # moves to x = 290, is lost for 0.5 s (15 frames > max_hole_s), found at rest 30 px = 3.0 diameters on
        rest = lambda x: [("B000001", 0, 19, 100.0, 10.0, 400.0), ("B000002", 34, 60, x, 0.0, 400.0)]   # noqa: E731
        self.assertEqual(self.marks(rest(320.0), 61), [(0, True, False), (34, True, False)])
        self.assertEqual(self.marks(rest(320.5), 61), [(0, True, False), (34, False, True)])     # beyond link_max_d
        self.assertEqual(self.marks(rest(320.5), 61, dataclasses.replace(self.ON, link_max_d=3.1))[1], (34, True, False))

    def test_the_wait_between_linked_stretches_is_bounded(self):
        rest = lambda a: [("B000001", 0, 19, 100.0, 10.0, 400.0), ("B000002", a, a + 30, 300.0, 0.0, 400.0)]  # noqa: E731
        self.assertEqual(self.marks(rest(34), 70)[1], (34, True, False))         # 15 frames = 0.5 s: at the setting
        self.assertEqual(self.marks(rest(35), 70)[1], (35, False, True))
        self.assertEqual(self.marks(rest(35), 70, dataclasses.replace(self.ON, link_max_wait_s=0.6))[1], (35, True, False))

    def test_a_ball_at_rest_that_is_then_played_is_the_match_ball(self):
        parts = [("B000001", 0, 30, 300.0, 0.0, 400.0), ("B000002", 44, 70, 310.0, 10.0, 400.0)]
        self.assertEqual(self.marks(parts, 71), [(0, True, False), (44, True, False)])

    def test_movement_is_passed_on_through_still_stretches_only_as_far_as_they_link(self):
        parts = [("B000001", 0, 19, 100.0, 10.0, 400.0),                         # moves, ends at 290
                 ("B000002", 30, 50, 300.0, 0.0, 400.0),                         # at rest 1 diameter on
                 ("B000003", 62, 90, 310.0, 0.0, 400.0),                         # still there after another hole
                 ("B000004", 62, 90, 900.0, 0.0, 400.0)]                         # another still ball, far away
        self.assertEqual(self.marks(parts, 91),
                         [(0, True, False), (30, True, False), (62, True, False), (62, False, True)])

    def test_two_still_stretches_linked_to_each_other_are_both_spare(self):
        parts = [("B000001", 0, 30, 900.0, 0.0, 400.0), ("B000002", 44, 70, 902.0, 0.0, 400.0)]
        self.assertEqual(self.marks(parts, 71), [(0, False, True), (44, False, True)])

    def test_a_camera_break_between_two_stretches_is_no_link(self):
        parts = [("B000001", 0, 19, 100.0, 10.0, 400.0), ("B000002", 30, 60, 300.0, 0.0, 400.0)]
        self.assertEqual(self.marks(parts, 61)[1], (30, True, False))
        self.assertEqual(self.marks(parts, 61, cuts=(25,))[1], (30, False, True))

    def test_stretches_seen_at_the_same_time_are_never_linked(self):
        parts = [("B000001", 0, 40, 100.0, 10.0, 400.0), ("B000002", 20, 60, 500.0, 0.0, 400.0)]   # where the other one ends
        self.assertEqual(self.marks(parts, 61), [(0, True, False), (20, False, True)])

    def test_only_confident_stretches_link_or_are_marked(self):
        short = [("B000001", 0, 9, 100.0, 10.0, 400.0), ("B000002", 20, 60, 200.0, 0.0, 400.0)]    # 0.3 s of movement
        self.assertEqual(self.marks(short, 61), [(0, True, False), (20, False, True)])
        flicker = [("B000001", 0, 5, 900.0, 0.0, 400.0)]                         # still, far from players, too short
        self.assertEqual(self.marks(flicker, 10), [(0, False, False)])

    def test_the_link_distance_is_measured_after_camera_motion_is_removed(self):
        parts = [("B000001", 0, 19, 100.0, 10.0, 400.0), ("B000002", 30, 60, 300.0, 0.0, 400.0)]
        frames = self.scene(parts, 61)
        for i in range(20, 31):                                                  # the picture slides 10 px a frame
            frames[i]["camera_affine"] = [[1.0, 0.0, 10.0], [0.0, 1.0, 0.0]]     # while the ball is not seen
        from spana.ball.path import stretches
        rows = stretches(frames, self.ON, CFG.ball.reacquire_max_d, CFG.ball.min_diameter_px, CFG.ball.gate_base_d, CFG.ball.max_speed_d_per_s)
        self.assertEqual([(r["moved"], r["spare_ball"]) for r in rows], [(True, False), (False, True)])   # 12 d away

    # ------------------------------------------------------------------ the document
    def test_validator_refuses_a_stretch_marked_against_the_rule(self):
        frames = [[moving(i), ball(900, 400)] for i in range(self.N)]
        doc, bdoc = path_of(frames, pc=self.ON, gap=self.FAR)
        flip = lambda d, want: [{**r, "spare_ball": not r["spare_ball"]}         # noqa: E731
                                if r["spare_ball"] is want else r for r in d["stretches"]]
        with self.assertRaises(ArtifactError):                                   # the moving ball, marked
            validate_ball_path({**doc, "stretches": flip(doc, False)})
        with self.assertRaises(ArtifactError):                                   # unmarked: now two cover the frames
            validate_ball_path({**doc, "stretches": flip(doc, True)})
        off = {**doc, "ball_path_config": {**doc["ball_path_config"], "spare_ball": False}}
        with self.assertRaises(ArtifactError):                                   # marked, with the rule switched off
            validate_ball_path(off)
        for key, value in (("move_d", -1.0), ("player_gap_d", -1.0), ("moved", 1), ("player_gap_d", 3.0),
                           ("player_gap_d", None)):
            bad = copy.deepcopy(doc)
            spare = next(r for r in bad["stretches"] if r["spare_ball"])
            spare[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ArtifactError):
                validate_ball_path(bad)
        unmoved = copy.deepcopy(doc)
        next(r for r in unmoved["stretches"] if r["moved"])["moved"] = False     # it moved 3.6 diameters
        with self.assertRaises(ArtifactError):
            validate_ball_path(unmoved)
        fudged = copy.deepcopy(doc)                                              # a number changed: recomputation
        fudged["stretches"][0]["move_d"] += 0.001
        validate_ball_path(doc, bdoc)
        with self.assertRaises(ArtifactError):
            validate_ball_path(fudged, bdoc)


class HypothesisLink(unittest.TestCase):
    """records/ball_hypothesis_link_2026-12-06/DESIGN.md: two confident stretches of the same tracker hypothesis are
    linked for `moved`, whatever the distance, when the wait is at most link_hypothesis_max_wait_s."""
    OFF = dataclasses.replace(PC, link_same_hypothesis=False, still_rivals_silent=False)   # this rule alone
    ON = dataclasses.replace(PC, link_same_hypothesis=True, still_rivals_silent=False)
    REST, FENCE = (600.0, 400.0), (1200.0, 700.0)

    @classmethod
    def kick(cls, hide=12):
        """A ball at rest beside a second still ball; it is covered for `hide` frames, then found again 250 px away
        in flight (a far rejoin). 25 fps: hide 12 = a wait of 0.52 s, beyond link_max_wait_s."""
        return ([[ball(*cls.REST), ball(*cls.FENCE)] for _ in range(30)] + [[ball(*cls.FENCE)] for _ in range(hide)]
                + [[ball(850 + 14 * i, 400 - 3 * i)] for i in range(30)])

    @staticmethod
    def rows(doc):
        return [(s["hypothesis"], s["first_frame"], s["moved"], s["hypothesis_link"], s["spare_ball"])
                for s in doc["stretches"]]

    def marks(self, parts, n, pc=None, cuts=()):
        from spana.ball.path import stretches
        rows = stretches(SpareBall.scene(parts, n, cuts), pc or self.ON, CFG.ball.reacquire_max_d, CFG.ball.min_diameter_px, CFG.ball.gate_base_d, CFG.ball.max_speed_d_per_s)
        return [(r["first_frame"], r["moved"], r["hypothesis_link"]) for r in rows]

    def test_built_off_with_the_trackers_own_patience_as_the_wait(self):
        self.assertFalse(PC.link_same_hypothesis)                                # until Nathan switches it on
        self.assertEqual(PC.link_hypothesis_max_wait_s, CFG.ball.lost_max_s)
        raw = __import__("yaml").safe_load(Path(CONFIG_PATH).read_text())
        from spana.config import ConfigError, config_from_dict
        with self.assertRaises(ConfigError):
            config_from_dict({**raw, "ball_path": {**raw["ball_path"], "link_hypothesis_max_wait_s": 0.0}})

    def test_today_the_other_still_ball_is_the_answer_while_the_ball_is_covered(self):
        doc, _ = path_of(self.kick(), pc=self.OFF, gap=lambda i, x, y: 0.0)
        self.assertEqual(self.rows(doc), [("B000001", 0, False, True, False), ("B000002", 0, False, False, False),
                                          ("B000001", 42, True, True, False)])   # the evidence is written, rule off
        self.assertEqual(set(states(doc)[:30]), {("UNKNOWN", "CONFLICT")})       # two still balls: silence
        self.assertEqual({tuple(f["center"]) for f in doc["frames"][30:42]}, {self.FENCE})   # 12 wrong answers

    def test_the_ball_at_rest_that_is_then_kicked_is_the_ball(self):
        doc, _ = path_of(self.kick(), pc=self.ON, gap=lambda i, x, y: 0.0)
        self.assertEqual(self.rows(doc), [("B000001", 0, True, True, False), ("B000002", 0, False, False, True),
                                          ("B000001", 42, True, True, False)])   # the other one: a moving rival's spare
        self.assertEqual({tuple(f["center"]) for f in doc["frames"][:30]}, {self.REST})      # was silence
        self.assertEqual(set(states(doc)[30:42]), {("UNKNOWN", "GAP")})          # covered: no answer, never the fence
        self.assertEqual(set(states(doc)[42:]), {SEEN})
        self.assertTrue(all(f["center"] != list(self.FENCE) for f in doc["frames"]))

    def test_no_link_once_the_tracker_gave_the_identity_up(self):
        for pc in (self.OFF, self.ON):                                           # 28 frames > ball.lost_max_s
            doc, _ = path_of(self.kick(hide=28), pc=pc, gap=lambda i, x, y: 0.0)
            self.assertEqual(self.rows(doc), [("B000001", 0, False, False, False), ("B000002", 0, False, False, False),
                                              ("B000003", 58, True, False, False)])

    def test_the_wait_comes_from_config(self):
        short = dataclasses.replace(self.ON, link_hypothesis_max_wait_s=0.5)     # the wait is 13 frames = 0.52 s
        doc, _ = path_of(self.kick(), pc=short, gap=lambda i, x, y: 0.0)
        self.assertEqual(self.rows(doc)[0], ("B000001", 0, False, False, False))
        exact = dataclasses.replace(self.ON, link_hypothesis_max_wait_s=0.52)
        self.assertEqual(self.rows(path_of(self.kick(), pc=exact, gap=lambda i, x, y: 0.0)[0])[0],
                         ("B000001", 0, True, True, False))

    def test_played_then_at_rest_far_away_is_linked_too(self):
        frames = ([[ball(100 + 14 * i, 300)] for i in range(30)] + [[] for _ in range(10)]
                  + [[ball(800, 500)] for _ in range(30)])
        for pc, moved in ((self.OFF, False), (self.ON, True)):
            doc, _ = path_of(frames, pc=pc, gap=lambda i, x, y: 400.0)
            self.assertEqual(self.rows(doc), [("B000001", 0, True, True, False),
                                              ("B000001", 40, moved, True, not moved)])

    def test_another_hypothesis_is_never_linked_by_it(self):                     # 30 fps, hand-built sightings
        parts = [("B1", 0, 29, 300, 0, 400.0), ("B2", 45, 80, 700, 6, 400.0)]    # 0.53 s later, 40 diameters away
        self.assertEqual(self.marks(parts, 81), [(0, False, False), (45, True, False)])
        same = [("B1", 0, 29, 300, 0, 400.0), ("B1", 45, 80, 700, 6, 400.0)]
        self.assertEqual(self.marks(same, 81), [(0, True, True), (45, True, True)])

    def test_a_camera_break_between_blocks_it(self):
        same = [("B1", 0, 29, 300, 0, 400.0), ("B1", 45, 80, 700, 6, 400.0)]
        self.assertEqual(self.marks(same, 81, cuts=(35,)), [(0, False, False), (45, True, False)])

    def test_overlapping_or_unconfident_stretches_are_not_linked(self):
        weak = [("B1", 0, 29, 300, 0, 400.0), ("B1", 45, 50, 700, 6, 400.0)]     # 0.17 s: not confident
        self.assertEqual(self.marks(weak, 81), [(0, False, False), (45, True, False)])

    def test_a_chain_through_a_still_stretch_reaches_the_movement(self):
        chain = [("B1", 0, 29, 300, 0, 400.0), ("B1", 45, 70, 600, 0, 400.0), ("B1", 85, 120, 900, 6, 400.0)]
        self.assertEqual(self.marks(chain, 121), [(0, True, True), (45, True, True), (85, True, True)])
        self.assertEqual(self.marks(chain, 121, pc=self.OFF), [(0, False, True), (45, False, True), (85, True, True)])

    def test_validator_refuses_a_wrong_hypothesis_link(self):
        doc, bdoc = path_of(self.kick(), pc=self.ON, gap=lambda i, x, y: 0.0)
        flipped = {**doc, "stretches": [{**s, "hypothesis_link": not s["hypothesis_link"]} for s in doc["stretches"]]}
        with self.assertRaises(ArtifactError):
            validate_ball_path(flipped, bdoc)
        weak = copy.deepcopy(doc)
        weak["stretches"][0].update(confident=False, moved=False, hypothesis_link=True)
        with self.assertRaises(ArtifactError):
            validate_ball_path(weak)
        with self.assertRaises(ArtifactError):
            validate_ball_path({**doc, "schema_version": "1.4.0"})


class StillRivals(unittest.TestCase):
    """records/ball_still_rivals_2026-12-06/DESIGN.md: a ball-answer stretch that never moved and shares a frame with
    another such stretch answers on none of its frames."""
    OFF = dataclasses.replace(PC, still_rivals_silent=False)
    ON = dataclasses.replace(PC, still_rivals_silent=True)
    REST, FENCE = (600, 400), (1200, 700)
    near = staticmethod(lambda i, x, y: 0.0)         # a person at every ball: the player guard keeps them all

    @classmethod
    def covered(cls):
        """Two still balls for 30 frames; one is covered for 28 frames (longer than the tracker keeps an identity),
        then flies off as a new hypothesis."""
        return ([[ball(*cls.REST), ball(*cls.FENCE)] for _ in range(30)] + [[ball(*cls.FENCE)] for _ in range(28)]
                + [[ball(850 + 14 * i, 400 - 3 * i)] for i in range(30)])

    @staticmethod
    def runs(doc):
        import itertools
        out = []
        for key, g in itertools.groupby(doc["frames"], key=lambda f: (f["state"], f["reason"], f["stretch"])):
            g = list(g)
            out.append((g[0]["frame"], g[-1]["frame"]) + key)
        return out

    @staticmethod
    def rivals(doc):
        return [(s["first_frame"], s["last_frame"], s["moved"], s["still_rival"]) for s in doc["stretches"] if s["confident"]]

    def test_on_by_default(self):
        self.assertTrue(PC.still_rivals_silent)                                  # DECISIONS 2026-12-07

    def test_today_the_ball_left_in_view_is_the_answer(self):
        doc, _ = path_of(self.covered(), pc=self.OFF, gap=self.near)
        self.assertEqual(self.rivals(doc), [(0, 29, False, True), (0, 57, False, True), (58, 87, True, False)])
        self.assertEqual(self.runs(doc), [(0, 29, "UNKNOWN", "CONFLICT", None), (30, 57, *SEEN, "S000002"),
                                          (58, 87, *SEEN, "S000003")])           # 28 answers with the wrong ball
        self.assertEqual(summary(doc)["still_rivals"], 2)                        # the evidence is written, rule off

    def test_neither_still_ball_answers_while_the_other_is_out_of_sight(self):
        doc, _ = path_of(self.covered(), pc=self.ON, gap=self.near)
        self.assertEqual(self.runs(doc), [(0, 57, "UNKNOWN", "CONFLICT", None), (58, 87, *SEEN, "S000003")])
        self.assertTrue(all(f["center"] is None for f in doc["frames"][:58]))    # never a position
        self.assertEqual(doc["gaps"], [])

    def test_a_single_still_ball_answers_as_before(self):
        frames = [[ball(*self.REST)] for _ in range(40)]
        for pc in (self.OFF, self.ON):
            doc, _ = path_of(frames, pc=pc, gap=self.near)
            self.assertEqual((self.rivals(doc), set(states(doc))), ([(0, 39, False, False)], {SEEN}))

    def test_a_ball_at_rest_that_is_then_played_is_not_a_still_rival(self):
        frames = ([[ball(*self.REST), ball(*self.FENCE)] for _ in range(30)] + [[ball(*self.REST)] for _ in range(20)]
                  + [[ball(600 + 14 * i, 400)] for i in range(1, 30)])
        for pc in (self.OFF, self.ON):
            doc, _ = path_of(frames, pc=pc, gap=self.near)
            self.assertEqual(self.rivals(doc), [(0, 78, True, False), (0, 29, False, False)])   # the other: spare ball
            self.assertEqual(set(states(doc)), {SEEN})

    def test_a_moving_ball_and_a_kept_still_one_are_not_still_rivals(self):
        guard = dataclasses.replace(self.ON, spare_moving_rival=False)           # the still one is kept by the guard
        frames = [[moving(i), ball(900, 400)] for i in range(40)] + [[ball(900, 400)] for _ in range(20)]
        doc, _ = path_of(frames, pc=guard, gap=self.near)
        self.assertEqual(self.rivals(doc), [(0, 39, True, False), (0, 59, False, False)])
        self.assertEqual(self.runs(doc), [(0, 39, "UNKNOWN", "CONFLICT", None), (40, 59, *SEEN, "S000002")])

    def test_rivals_through_a_chain_of_overlaps_are_all_silent(self):
        a, b, c = (600, 400), (900, 500), (1200, 700)
        frames = ([[ball(*a)] for _ in range(30)] + [[ball(*a), ball(*b)] for _ in range(30)] + [[ball(*b)] for _ in range(20)]
                  + [[ball(*b), ball(*c)] for _ in range(30)] + [[ball(*c)] for _ in range(30)])
        off, _ = path_of(frames, pc=self.OFF, gap=self.near)
        self.assertEqual(sum(s == SEEN for s in states(off)), 80)
        on, _ = path_of(frames, pc=self.ON, gap=self.near)
        self.assertEqual(self.runs(on), [(0, 139, "UNKNOWN", "CONFLICT", None)])

    def test_a_gap_across_a_silent_still_rival_is_a_conflict_gap(self):
        frames = ([[moving(i)] for i in range(30)] + [[] for _ in range(30)]
                  + [[ball(*self.REST), ball(*self.FENCE)] for _ in range(20)] + [[ball(*self.FENCE)] for _ in range(30)]
                  + [[] for _ in range(30)] + [[moving(i, x0=300, y=200)] for i in range(30)])
        off, _ = path_of(frames, pc=self.OFF, gap=self.near)
        self.assertEqual([g["kind"] for g in off["gaps"]], ["CONFLICT", "OPEN"])
        on, _ = path_of(frames, pc=self.ON, gap=self.near)
        self.assertEqual(self.runs(on)[2], (60, 109, "UNKNOWN", "CONFLICT", None))
        self.assertEqual([(g["from"]["frame"], g["to"]["frame"], g["kind"]) for g in on["gaps"]], [(29, 140, "CONFLICT")])

    def test_it_only_ever_turns_an_answer_into_silence(self):
        for frames in (self.covered(), [[moving(i), ball(900, 400)] for i in range(40)]):
            off, _ = path_of(frames, pc=self.OFF, gap=self.near)
            on, _ = path_of(frames, pc=self.ON, gap=self.near)
            for a, b in zip(off["frames"], on["frames"]):
                self.assertTrue(b["state"] == "UNKNOWN" or (b["state"], b["center"]) == (a["state"], a["center"]))

    def test_validator_refuses_a_wrong_mark_or_an_answer_from_a_silent_stretch(self):
        doc, bdoc = path_of(self.covered(), pc=self.ON, gap=self.near)
        for i in range(3):                                                       # each mark flipped, document alone
            bad = copy.deepcopy(doc)
            bad["stretches"][i]["still_rival"] = not bad["stretches"][i]["still_rival"]
            with self.subTest(i), self.assertRaises(ArtifactError):
                validate_ball_path(bad)
        off, _ = path_of(self.covered(), pc=self.OFF, gap=self.near)
        answered = {**doc, "frames": off["frames"], "gaps": off["gaps"]}         # the rule on, yet S000002 answers
        with self.assertRaises(ArtifactError):
            validate_ball_path(answered)
        silent = {**off, "frames": doc["frames"], "gaps": doc["gaps"]}           # the rule off, yet it is silent
        with self.assertRaises(ArtifactError):
            validate_ball_path(silent)
        with self.assertRaises(ArtifactError):
            validate_ball_path({**doc, "schema_version": "1.4.0"})


class StillJump(unittest.TestCase):
    """records/ball_unseen_g2_error_classes_2026-12-07/RECORD.md, class A: a never-moved stretch that begins out of
    the moving ball's reach answers on none of its frames."""
    OFF = dataclasses.replace(PC, still_jump_silent=False)
    ON = dataclasses.replace(PC, still_jump_silent=True)
    FAR = (1100, 650)                                # 83 ball diameters from where the moving ball is last seen
    near = staticmethod(lambda i, x, y: 0.0)         # a person at every ball: the player guard keeps them all

    @classmethod
    def scene(cls, wait=2, at=None, n=30):
        """The ball moves for 30 frames, nothing for `wait` frames, then a still thing beside a person for n frames."""
        return [[moving(i)] for i in range(30)] + [[] for _ in range(wait)] + [[ball(*(at or cls.FAR))] for _ in range(n)]

    @staticmethod
    def marks(doc):
        return [(s["first_frame"], s["moved"], s["still_jump"]) for s in doc["stretches"] if s["confident"]]

    def test_on_by_default_since_the_freeze(self):
        self.assertTrue(PC.still_jump_silent)                                    # DECISIONS 2026-12-07 (freeze)

    def test_today_the_still_thing_out_of_reach_is_answered(self):
        doc, _ = path_of(self.scene(), pc=self.OFF, gap=self.near)
        self.assertEqual(self.marks(doc), [(0, True, False), (32, False, True)])  # the evidence is written, rule off
        self.assertEqual(StillRivals.runs(doc)[-1], (32, 61, *SEEN, "S000002"))   # 30 answers far from the ball
        self.assertEqual(summary(doc)["still_jumps"], 1)

    def test_a_still_thing_out_of_the_moving_balls_reach_answers_nowhere(self):
        doc, _ = path_of(self.scene(), pc=self.ON, gap=self.near)
        self.assertEqual(StillRivals.runs(doc), [(0, 29, *SEEN, "S000001"), (30, 31, "UNKNOWN", "NO_BALL", None),
                                                 (32, 61, "UNKNOWN", "CONFLICT", None)])
        self.assertTrue(all(f["center"] is None for f in doc["frames"][30:]))    # never a position
        self.assertEqual(doc["gaps"], [])

    def test_a_real_ball_resting_beside_a_player_is_kept(self):
        rest = [[moving(i)] for i in range(30)] + [[ball(100 + 6 * 29, 300)] for _ in range(40)]   # rolled, came to rest
        within = self.scene(at=(100 + 6 * 29 + 60, 300))                         # 6 d on: too far to link, in reach
        waited = self.scene(wait=60)                                             # 2.4 s later: the ball can be there
        alone = [[ball(*self.FAR)] for _ in range(40)]                           # no moving ball before it
        first = [[ball(*self.FAR)] for _ in range(30)] + [[] for _ in range(2)] + [[moving(i)] for i in range(30)]
        for name, frames in (("rest", rest), ("within", within), ("waited", waited), ("alone", alone), ("first", first)):
            for pc in (self.OFF, self.ON):
                doc, _ = path_of(frames, pc=pc, gap=self.near)
                with self.subTest(name):
                    self.assertFalse(any(s["still_jump"] for s in doc["stretches"]))
                    self.assertEqual({st for st in states(doc) if st[0] == "SEEN" or st[1] == "CONFLICT"}, {SEEN})

    def test_a_slowly_rolling_ball_is_not_still(self):
        frames = [[moving(i)] for i in range(30)] + [[] for _ in range(2)] + [[ball(1100 + 3 * i, 650)] for i in range(30)]
        doc, _ = path_of(frames, pc=self.ON, gap=self.near)                      # 3 px a frame = 7.5 d/s
        self.assertEqual(self.marks(doc), [(0, True, False), (32, True, False)])
        self.assertEqual(sum(st == SEEN for st in states(doc)), 60)

    def test_the_reach_is_the_trackers_speed_bound_over_the_wait(self):
        d = 10.0                                                                 # hand-built sightings at 30 fps
        reach = (CFG.ball.gate_base_d + CFG.ball.max_speed_d_per_s * 3 / 30.0) * d   # mover ends frame 20, still from 23
        from spana.ball.path import stretches
        for off, want in ((-1.0, False), (1.0, True)):
            parts = [("B000001", 0, 20, 100.0, 5.0, 0.0), ("B000002", 23, 50, 200.0 + reach + off, 0.0, 0.0)]
            rows = stretches(SpareBall.scene(parts, 51), self.ON, CFG.ball.reacquire_max_d, CFG.ball.min_diameter_px,
                             CFG.ball.gate_base_d, CFG.ball.max_speed_d_per_s)
            self.assertEqual([r["still_jump"] for r in rows], [False, want], off)

    def test_only_the_last_mover_before_it_counts_and_never_across_a_camera_break(self):
        from spana.ball.path import stretches
        far = ("B000002", 23, 50, 900.0, 0.0, 0.0)
        cases = (([("B000001", 0, 20, 100.0, 5.0, 0.0), far], (), True),
                 ([("B000001", 0, 20, 100.0, 5.0, 0.0), far], (22,), False),                       # a cut between
                 ([("B000001", 0, 20, 100.0, 5.0, 0.0), ("B000003", 0, 21, 800.0, 5.0, 0.0), far], (), False),  # a later mover ends near
                 ([("B000001", 0, 5, 100.0, 5.0, 0.0), far], (), False),                           # that mover is not confident
                 ([("B000001", 0, 20, 100.0, 5.0, 0.0), ("B000002", 23, 30, 900.0, 0.0, 0.0)], (), False))   # nor is the still one
        for parts, cuts, want in cases:
            rows = stretches(SpareBall.scene(parts, 51, cuts), self.ON, CFG.ball.reacquire_max_d,
                             CFG.ball.min_diameter_px, CFG.ball.gate_base_d, CFG.ball.max_speed_d_per_s)
            self.assertEqual(any(r["still_jump"] for r in rows), want, (parts, cuts))

    def test_it_only_ever_turns_an_answer_into_silence(self):
        for frames in (self.scene(), self.scene(wait=60), StillRivals.covered()):
            off, _ = path_of(frames, pc=self.OFF, gap=self.near)
            on, _ = path_of(frames, pc=self.ON, gap=self.near)
            self.assertEqual(off["stretches"], on["stretches"])                  # the marks do not depend on the switch
            for a, b in zip(off["frames"], on["frames"]):
                self.assertTrue(b["state"] == "UNKNOWN" or (b["state"], b["center"]) == (a["state"], a["center"]))

    def test_validator_refuses_a_bad_mark_or_an_answer_from_a_silent_stretch(self):
        doc, bdoc = path_of(self.scene(), pc=self.ON, gap=self.near)
        bad = copy.deepcopy(doc)
        bad["stretches"][0]["still_jump"] = True                                 # a stretch that moved
        with self.assertRaises(ArtifactError):
            validate_ball_path(bad)
        flipped = copy.deepcopy(doc)
        flipped["stretches"][1]["still_jump"] = False                            # document alone: frames disagree
        with self.assertRaises(ArtifactError):
            validate_ball_path(flipped)
        off, _ = path_of(self.scene(), pc=self.OFF, gap=self.near)
        with self.assertRaises(ArtifactError):                                   # the rule on, yet S000002 answers
            validate_ball_path({**doc, "frames": off["frames"], "gaps": off["gaps"]})
        with self.assertRaises(ArtifactError):                                   # the rule off, yet it is silent
            validate_ball_path({**off, "frames": doc["frames"], "gaps": doc["gaps"]})
        with self.assertRaises(ArtifactError):
            validate_ball_path({**doc, "schema_version": "1.6.0"})


class OutlierSighting(unittest.TestCase):
    """records/ball_unseen_g2_error_classes_2026-12-07/RECORD.md, class B1: one sighting off the line that the two
    sightings before it and the two after it agree on is not answered."""
    OFF = dataclasses.replace(PC, outlier_silent=False)
    ON = dataclasses.replace(PC, outlier_silent=True)
    D = 10.0

    @classmethod
    def doc(cls, pts, fps=30.0, shifts=None):
        """A hand-built ball document: one hypothesis sighted at pts[i] on frame i (None = not sighted).
        shifts: per frame, the camera's (dx, dy) from the frame before."""
        frames = []
        for i, p in enumerate(pts):
            dx, dy = shifts[i] if shifts else (0.0, 0.0)
            frames.append({"frame": i, "t": round(i / fps, 6), "camera_status": "OK",
                           "camera_affine": [[1.0, 0.0, dx], [0.0, 1.0, dy]],
                           "sightings": [] if p is None else [{"hypothesis": "B000001", "rejoin_d": None, "score": 0.8,
                                                               "center": [float(p[0]), float(p[1])], "diameter": cls.D,
                                                               "on_grass": True, "player_gap": 0.0}]})
        return {"schema_version": "1.5.0", "ball_config": dataclasses.asdict(CFG.ball), "frames": frames}

    def run_(self, pts, pc=None, **kw):
        frames, rows, _ = ball_path(self.doc(pts, **kw), pc or self.ON)
        return [f["frame"] for f in frames if f["reason"] == "OUTLIER"], rows, frames

    @staticmethod
    def line(n=40, step=8.0, y=300.0):
        return [(100.0 + step * i, y) for i in range(n)]

    def swapped(self, at=20, by=(-90.0, -25.0)):
        pts = self.line()
        pts[at] = (pts[at][0] + by[0], pts[at][1] + by[1])                       # one frame on something else
        return pts

    def test_on_by_default_since_the_freeze(self):
        self.assertTrue(PC.outlier_silent)                                       # DECISIONS 2026-12-07 (freeze)

    def test_today_the_one_frame_on_something_else_is_answered(self):
        out, rows, frames = self.run_(self.swapped(), pc=self.OFF)
        self.assertEqual((out, rows[0]["outliers"]), ([], 1))                    # the evidence is written, rule off
        self.assertEqual((frames[20]["state"], frames[20]["center"]), ("SEEN", [170.0, 275.0]))

    def test_one_frame_off_the_line_of_its_neighbours_is_not_answered(self):
        out, rows, frames = self.run_(self.swapped())
        self.assertEqual((out, rows[0]["outliers"]), ([20], 1))
        f = frames[20]
        self.assertEqual((f["state"], f["reason"], f["stretch"], f["center"], f["diameter"], f["score"]),
                         ("UNKNOWN", "OUTLIER", "S000001", None, None, None))    # never a position
        self.assertEqual(sum(x["state"] == "SEEN" for x in frames), 39)          # every other frame as before

    def test_two_swaps_three_frames_apart_are_both_found(self):                  # FRESH_17 118 and 121
        pts = self.line()
        pts[20], pts[23] = (170.0, 275.0), (170.0, 276.0)
        self.assertEqual(self.run_(pts)[0], [20, 23])

    def test_a_real_ball_changing_its_motion_is_never_an_outlier(self):
        rest = [(300.0, 300.0)] * 20
        kick = rest + [(300.0 + 40.0 * i, 300.0 - 10.0 * i) for i in range(1, 20)]            # at rest, then struck
        stop = [(100.0 + 30.0 * i, 300.0) for i in range(20)] + [(670.0, 300.0)] * 20        # trapped dead
        back = [(100.0 + 30.0 * i, 300.0) for i in range(20)] + [(670.0 - 30.0 * i, 300.0) for i in range(1, 20)]
        turn = [(100.0 + 30.0 * i, 300.0) for i in range(20)] + [(670.0, 300.0 + 30.0 * i) for i in range(1, 20)]
        bounce = [(100.0 + 6.0 * i, 300.0 + 25.0 * i) for i in range(10)] + [(160.0 + 6.0 * i, 525.0 - 25.0 * i) for i in range(1, 12)] \
            + [(226.0 + 6.0 * i, 250.0 + 25.0 * i) for i in range(1, 12)]
        slow = [(300.0 + 1.0 * i, 300.0) for i in range(40)]                     # rolling slowly beside a player
        jitter = [(300.0 + (i % 3) - 1, 300.0 + (i % 2)) for i in range(40)]     # at rest, the box trembles
        slowing = [(100.0 + 40.0 * i - 0.9 * i * i, 300.0) for i in range(22)]   # friction
        for name, pts in (("kick", kick), ("stop", stop), ("back", back), ("turn", turn), ("bounce", bounce),
                          ("slow", slow), ("jitter", jitter), ("slowing", slowing)):
            out, rows, frames = self.run_(pts)
            with self.subTest(name):
                self.assertEqual((out, rows[0]["outliers"]), ([], 0))
                self.assertTrue(all(f["state"] == "SEEN" for f in frames))

    def test_a_touch_then_a_second_touch_two_frames_later_is_kept(self):
        """Two changes of motion close together: the sides do not agree with each other, so nothing is said."""
        pts = [(100.0 + 30.0 * i, 300.0) for i in range(20)] + [(700.0, 330.0)] + [(700.0 + 5.0 * i, 360.0 + 30.0 * i) for i in range(20)]
        self.assertEqual(self.run_(pts)[0], [])

    def test_it_needs_two_sightings_on_each_side_within_the_window(self):
        for at in (0, 1, 38, 39):                                                # the ends of the stretch
            self.assertEqual(self.run_(self.swapped(at=at))[0], [], at)
        self.assertEqual(self.run_(self.swapped(at=2))[0], [2])
        holes = self.swapped()
        for i in (14, 15, 16, 17, 18):                                             # 19 is its only close neighbour before
            holes[i] = None
        self.assertEqual(self.run_(holes)[0], [])
        one_hole = self.swapped()
        one_hole[19] = None                                                      # 17, 18 | 20 | 21, 22: within 0.2 s
        self.assertEqual(self.run_(one_hole)[0], [20])
        self.assertEqual(self.run_(self.swapped(), fps=8.0)[0], [])              # 2 frames = 0.25 s > the window

    def test_the_distance_and_agreement_limits(self):
        d = self.D
        for by, want in (((0.0, -(PC.outlier_min_d * d - 0.5)), []), ((0.0, -(PC.outlier_min_d * d + 0.5)), [20])):
            self.assertEqual(self.run_(self.swapped(by=by))[0], want, by)
        for lift, want in ((PC.outlier_agree_d * d - 0.5, [20]), (PC.outlier_agree_d * d + 0.5, [])):
            pts = self.swapped()                                                 # the line after it lies `lift` lower
            pts[21:] = [(x, y + lift) for x, y in pts[21:]]
            self.assertEqual(self.run_(pts)[0], want, lift)

    def test_camera_motion_is_removed(self):
        pan = [(0.0, 0.0)] + [(-25.0, 0.0)] * 39                                 # the picture slides 25 px a frame
        still = [(900.0 - 25.0 * i, 300.0) for i in range(40)]                   # a ball at rest on the pitch
        self.assertEqual(self.run_(still, shifts=pan)[0], [])
        jerk = [(0.0, 0.0)] * 20 + [(-60.0, 0.0)] + [(0.0, 0.0)] * 19            # one camera jerk, measured
        self.assertEqual(self.run_([(300.0, 300.0)] * 20 + [(240.0, 300.0)] * 20, shifts=jerk)[0], [])
        self.assertEqual(self.run_([(300.0, 300.0)] * 20 + [(240.0, 240.0)] + [(240.0, 300.0)] * 19, shifts=jerk)[0], [20])

    def test_it_only_ever_turns_an_answer_into_silence_and_changes_no_stretch(self):
        for pts in (self.swapped(), self.line()):
            f_off, r_off, _ = ball_path(self.doc(pts), self.OFF)
            f_on, r_on, _ = ball_path(self.doc(pts), self.ON)
            self.assertEqual(r_off, r_on)
            for a, b in zip(f_off, f_on):
                self.assertTrue(b["state"] == "UNKNOWN" or b == a)

    def test_through_the_tracker_and_the_validator(self):
        frames = [[moving(i)] for i in range(40)]
        frames[20] = [ball(100 + 6 * 20, 300 - 26)]                              # one frame 2.6 diameters off the line
        off, _ = path_of(frames, pc=self.OFF)
        on, bdoc = path_of(frames, pc=self.ON)                                   # path_of validates with recomputation
        self.assertEqual([f["frame"] for f in on["frames"] if f["reason"] == "OUTLIER"], [20])
        self.assertEqual((summary(off)["outlier_sightings"], summary(off)["outlier"], summary(on)["outlier"]), (1, 0, 1))
        with self.assertRaises(ArtifactError):                                   # the rule off, yet an OUTLIER frame
            validate_ball_path({**off, "frames": on["frames"]})
        bad = copy.deepcopy(on)
        bad["frames"][20].update(center=[1.0, 1.0], diameter=10.0, score=0.5)    # a position on an UNKNOWN frame
        with self.assertRaises(ArtifactError):
            validate_ball_path(bad)
        bad = copy.deepcopy(on)
        bad["stretches"][0]["outliers"] = 0                                      # more OUTLIER frames than marked
        with self.assertRaises(ArtifactError):
            validate_ball_path(bad)
        bad = copy.deepcopy(on)
        bad["frames"][20]["stretch"] = None
        with self.assertRaises(ArtifactError):
            validate_ball_path(bad)
        with self.assertRaises(ArtifactError):
            validate_ball_path({**on, "schema_version": "1.6.0"})

    def test_bad_settings_refused(self):
        raw = __import__("yaml").safe_load(Path(CONFIG_PATH).read_text())
        from spana.config import ConfigError, config_from_dict
        for bad in ({"outlier_silent": 1}, {"outlier_window_s": 0}, {"outlier_min_d": 0}, {"outlier_agree_d": -1}):
            with self.subTest(bad), self.assertRaises(ConfigError):
                config_from_dict({**raw, "ball_path": {**raw["ball_path"], **bad}})


class MovingRival(unittest.TestCase):
    """records/ball_spare_ball_v2_2026-12-06/DESIGN.md: a confident, still, never-moved stretch that shares a frame
    with a confident stretch that moved is a spare ball, whatever the player guard says."""
    GUARD = dataclasses.replace(PC, spare_ball=True, spare_moving_rival=False)
    ON = dataclasses.replace(PC, spare_ball=True, spare_moving_rival=True)
    NEAR = 0.0                                       # a person's box touches the ball: the guard keeps it

    def marks(self, parts, n, pc=None, cuts=()):
        from spana.ball.path import stretches
        rows = stretches(SpareBall.scene(parts, n, cuts), pc or self.ON, CFG.ball.reacquire_max_d, CFG.ball.min_diameter_px, CFG.ball.gate_base_d, CFG.ball.max_speed_d_per_s)
        return [(r["first_frame"], r["moved"], r["moving_rival"], r["spare_ball"]) for r in rows]

    def test_on_by_default_and_needs_the_spare_ball_rule(self):
        self.assertTrue(PC.spare_moving_rival)                                   # DECISIONS 2026-12-06
        raw = __import__("yaml").safe_load(Path(CONFIG_PATH).read_text())
        from spana.config import ConfigError, config_from_dict
        with self.assertRaises(ConfigError):
            config_from_dict({**raw, "ball_path": {**raw["ball_path"], "spare_ball": False, "spare_moving_rival": True}})

    def test_a_still_thing_beside_a_person_loses_to_a_ball_that_moves_at_the_same_time(self):
        frames = [[moving(i), ball(900, 400)] for i in range(40)]
        near = lambda i, x, y: 0.0 if x > 800 else 400.0                         # noqa: E731  a spectator on the still one
        guard, rows = path_of(frames, pc=self.GUARD, gap=near)[0], None
        self.assertEqual(set(states(guard)), {("UNKNOWN", "CONFLICT")})          # today: kept by the guard, so silence
        self.assertEqual(sorted((r["moving_rival"], r["spare_ball"]) for r in guard["stretches"]),
                         [(False, False), (True, False)])                        # the evidence is written, rule off
        on = path_of(frames, pc=self.ON, gap=near)[0]
        self.assertEqual(set(states(on)), {SEEN})
        self.assertEqual([f["center"] for f in on["frames"]], [[100.0 + 6 * i, 300.0] for i in range(40)])
        self.assertEqual(sorted((r["moved"], r["moving_rival"], r["spare_ball"]) for r in on["stretches"]),
                         [(False, True, True), (True, False, False)])
        self.assertEqual(summary(on)["spare_ball"], 1)

    def test_it_works_without_player_tracks(self):
        on = path_of([[moving(i), ball(900, 400)] for i in range(40)], pc=self.ON)[0]     # gap None: never measured
        self.assertEqual(set(states(on)), {SEEN})
        self.assertEqual(sorted(r["spare_ball"] for r in on["stretches"]), [False, True])
        self.assertEqual({r["player_gap_d"] for r in on["stretches"]}, {None})

    def test_one_shared_frame_is_enough_and_none_is_not(self):
        parts = lambda a: [("B000001", 0, 40, 100.0, 10.0, 400.0), ("B000002", a, a + 30, 900.0, 0.0, self.NEAR)]  # noqa: E731
        self.assertEqual(self.marks(parts(40), 80), [(0, True, False, False), (40, False, True, True)])
        self.assertEqual(self.marks(parts(41), 80), [(0, True, False, False), (41, False, False, False)])
        self.assertEqual(self.marks(parts(40), 80, self.GUARD)[1], (40, False, True, False))   # switch off: kept

    def test_a_still_ball_alone_beside_a_person_is_kept(self):
        self.assertEqual(self.marks([("B000001", 0, 40, 900.0, 0.0, self.NEAR)], 41), [(0, False, False, False)])

    def test_two_still_balls_at_once_are_both_kept(self):
        # FRESH_14: the match ball waits at the corner while a spare ball lies behind the fence; neither has moved
        parts = [("B000001", 0, 40, 300.0, 0.0, self.NEAR), ("B000002", 0, 40, 900.0, 0.0, self.NEAR)]
        self.assertEqual(self.marks(parts, 41), [(0, False, False, False), (0, False, False, False)])

    def test_a_ball_that_moved_and_came_to_rest_is_a_rival_not_a_victim(self):
        parts = [("B000001", 0, 19, 100.0, 10.0, 400.0),                         # moves, ends at 290
                 ("B000002", 30, 70, 300.0, 0.0, self.NEAR),                     # the same ball at rest (linked: moved)
                 ("B000003", 40, 70, 900.0, 0.0, self.NEAR)]                     # a spare ball lying still meanwhile
        self.assertEqual(self.marks(parts, 71),
                         [(0, True, False, False), (30, True, False, False), (40, False, True, True)])

    def test_only_a_confident_mover_is_a_rival_and_only_a_confident_stretch_is_marked(self):
        blip = [("B000001", 0, 9, 100.0, 10.0, 400.0), ("B000002", 0, 40, 900.0, 0.0, self.NEAR)]   # 0.3 s of movement
        self.assertEqual(self.marks(blip, 41), [(0, True, False, False), (0, False, False, False)])
        flicker = [("B000001", 0, 40, 100.0, 10.0, 400.0), ("B000002", 3, 8, 900.0, 0.0, self.NEAR)]
        self.assertEqual(self.marks(flicker, 41)[1], (3, False, False, False))

    def test_the_far_from_players_case_is_unchanged(self):
        self.assertEqual(self.marks([("B000001", 0, 40, 900.0, 0.0, 400.0)], 41), [(0, False, False, True)])
        self.assertEqual(self.marks([("B000001", 0, 40, 900.0, 0.0, 400.0)], 41, self.GUARD), [(0, False, False, True)])

    def test_validator_refuses_marks_against_the_rule(self):
        frames = [[moving(i), ball(900, 400)] for i in range(40)]
        near = lambda i, x, y: 0.0 if x > 800 else 400.0                         # noqa: E731
        doc, bdoc = path_of(frames, pc=self.GUARD, gap=near)
        still = next(r for r in doc["stretches"] if r["moving_rival"])
        bad = copy.deepcopy(doc)
        next(r for r in bad["stretches"] if r["stretch"] == still["stretch"])["spare_ball"] = True   # switch is off
        with self.assertRaises(ArtifactError):
            validate_ball_path(bad)
        bad = copy.deepcopy(doc)
        next(r for r in bad["stretches"] if r["moved"])["moving_rival"] = True                       # a mover has none
        with self.assertRaises(ArtifactError):
            validate_ball_path(bad)
        bad = copy.deepcopy(doc)
        del bad["stretches"][0]["moving_rival"]
        with self.assertRaises(ArtifactError):
            validate_ball_path(bad)


class Validation(unittest.TestCase):
    def setUp(self):
        self.doc, self.bdoc = path_of([[] for _ in range(5)] + [[moving(i)] if not 30 <= i < 45 else []
                                                                for i in range(75)])

    def refused(self, doc, *src):
        with self.assertRaises(ArtifactError):
            validate_ball_path(doc, *src)

    def test_deterministic_and_recomputed(self):
        again = ball_path_document(self.bdoc, PC, {}, sha256_doc(self.bdoc))
        self.assertEqual(again, self.doc)
        moved = copy.deepcopy(self.doc)
        moved["frames"][10]["center"][0] += 3.0                                     # plausible, but not the input
        validate_ball_path(moved)
        self.refused(moved, self.bdoc)
        self.refused(self.doc, ball_doc([[moving(i)] for i in range(60)]))          # another ball document

    def test_no_position_without_a_sighting(self):
        d = copy.deepcopy(self.doc)
        gap = next(f for f in d["frames"] if f["reason"] == "GAP")
        gap.update(center=[300.0, 300.0], diameter=10.0, score=0.5)                 # a guessed position
        self.refused(d)

    def test_stretch_and_gap_rules(self):
        d = copy.deepcopy(self.doc)
        d["stretches"][0].update(duration_s=0.2)                                    # too short to be confident
        self.refused(d)
        d = copy.deepcopy(self.doc)
        d["gaps"][0]["from"]["center"] = [0.0, 0.0]                                 # not the SEEN frame's position
        self.refused(d)
        d = copy.deepcopy(self.doc)
        d["gaps"][0].update(distance_d=500.0)                                       # OPEN beyond the bound
        self.refused(d)

    def test_alone_the_validator_still_enforces_the_central_rule(self):
        frames = [[moving(i)] if i < 50 else [] for i in range(80)]
        for i in range(30, 80):
            frames[i] = frames[i] + [ball(1100 - 3 * i, 600)]
        doc, _ = path_of(frames)                                                    # conflict on frames 30-49
        s1 = doc["frames"][0]["stretch"]
        d = copy.deepcopy(doc)
        d["frames"][35].update(state="SEEN", reason="CONFIDENT_STRETCH", stretch=s1, center=[1.0, 2.0],
                               diameter=10.0, score=0.5)                            # a conflict frame made SEEN
        self.refused(d)
        d = copy.deepcopy(doc)
        d["frames"][60].update(stretch=s1)                                          # SEEN outside its stretch's span
        self.refused(d)
        d = copy.deepcopy(doc)
        d["frames"][35].update(reason="GAP")                                        # two stretches cover it: CONFLICT
        self.refused(d)

    def test_alone_the_validator_checks_gaps_against_the_frames(self):
        base = self.doc
        end = lambda f: {k: f[k] for k in ("frame", "t", "center", "diameter", "stretch")}    # noqa: E731
        d = copy.deepcopy(base)
        a, b = d["frames"][10], d["frames"][12]                                     # two SEEN frames of one stretch
        d["gaps"].insert(0, {"from": end(a), "to": end(b), "frames": 1, "duration_s": round(b["t"] - a["t"], 6),
                             "kind": "OPEN", "distance_d": 0.0, "allowed_d": 9.0})
        self.refused(d)                                                             # a SEEN frame inside a "gap"
        for change in ({"frames": 3}, {"duration_s": 9.0}, {"allowed_d": None}, {"kind": "CONFLICT"},
                       {"kind": "CAMERA_BREAK"}, {"kind": "IMPLAUSIBLE"}):
            d = copy.deepcopy(base)
            d["gaps"][0].update(change)
            with self.subTest(change):
                self.refused(d)
        d = copy.deepcopy(base)
        d["gaps"][0]["from"]["frame"] = [34]                                        # refused, not a crash
        self.refused(d)

    def test_path_must_name_the_ball_documents_video(self):
        d = copy.deepcopy(self.doc)
        d["video"] = {**d["video"], "sha256": "b" * 64}
        validate_ball_path(d)
        self.refused(d, self.bdoc)

    def test_ball_document_without_the_needed_settings_is_refused(self):
        b = copy.deepcopy(self.bdoc)
        del b["ball_config"]["reacquire_max_d"]
        with self.assertRaises(ValueError):
            ball_path(b, PC)

    def test_older_ball_documents_are_refused(self):
        base = {k: v for k, v in self.bdoc.items() if k != "grass_config"}
        old = {**base, "schema_version": "1.2.0",
               "frames": [{k: v for k, v in f.items() if k not in ("sightings", "camera_affine")}
                          for f in self.bdoc["frames"]]}
        v13 = {**base, "schema_version": "1.3.0",                      # sightings, but no grass under them
               "frames": [{**f, "sightings": [{k: v for k, v in x.items() if k not in ("on_grass", "player_gap")}
                                              for x in f["sightings"]]} for f in self.bdoc["frames"]]}
        v14 = {**self.bdoc, "schema_version": "1.4.0",                # grass, but no player distance
               "frames": [{**f, "sightings": [{k: v for k, v in x.items() if k != "player_gap"} for x in f["sightings"]]}
                          for f in self.bdoc["frames"]]}
        for doc in (old, v13, v14):
            validate_ball(doc)
            with self.assertRaises(ValueError):
                ball_path(doc, PC)

    def test_bad_config_refused(self):
        raw = __import__("yaml").safe_load(Path(CONFIG_PATH).read_text())
        from spana.config import ConfigError, config_from_dict
        for bad in ({"min_density": 1.5}, {"max_hole_s": 0}, {"min_stretch_s": -1}):
            with self.subTest(bad), self.assertRaises(ConfigError):
                config_from_dict({**raw, "ball_path": {**raw["ball_path"], **bad}})


class Scoring(unittest.TestCase):
    def test_scored_like_a_ball_document_and_phantoms_do_not_count(self):
        # real ball frames 0-39 (labels every 3rd frame), ball out of the picture after; a 2-frame phantom at 60-61
        frames = [[moving(i)] for i in range(40)] + [[] for _ in range(20)] + [[ball(800, 500)]] * 2 + \
                 [[] for _ in range(10)]
        doc, bdoc = path_of(frames)
        script = {}
        for f in range(0, 72, 3):
            c = (100 + 6 * f, 300)
            script[f] = ({"state": "VISIBLE", "box": [c[0] - 8, c[1] - 8, c[0] + 8, c[1] + 8]} if f < 40
                         else {"state": "OUT"}, None)
        script[60] = ({"state": "OUT"}, None)
        rec = label_record(script)
        rec["clip"].update(width=W, height=H)
        sc = load_score_config()
        path_score = score_clip(rec, validate_record(rec), as_ball_answers(doc), sc)["summary"]
        raw_score = score_clip(rec, validate_record(rec), bdoc, sc)["summary"]
        self.assertEqual(path_score["wrong_answered"]["wrong"], 0)
        self.assertEqual(path_score["coverage_observed"], 1.0)
        self.assertLess(raw_score["coverage_observed"], 1.0)                        # pass 1 waits to confirm
        self.assertEqual(summary(doc)["seen"], 40)


class Cli(unittest.TestCase):
    def test_ball_path_command(self):
        bdoc = ball_doc([[moving(i)] for i in range(40)])
        with tempfile.TemporaryDirectory() as tmp:
            b, out = Path(tmp) / "b.json", Path(tmp) / "p.json"
            b.write_text(json.dumps(bdoc))
            argv = ["ball-path", "--ball", str(b), "--config", str(CONFIG_PATH), "--out", str(out)]
            self.assertEqual(cli.main(argv), 0)
            doc = json.loads(out.read_text())
            validate_ball_path(doc, json.loads(b.read_text()))
            self.assertEqual(doc["ball_sha256"], sha256_doc(bdoc))
            with self.assertRaises(Exception):
                cli.main(argv)                                                      # never overwrites

    def test_ball_score_scores_a_path_only_after_recomputing_it(self):
        from tools.ball_score import load_answers
        bdoc = ball_doc([[moving(i)] for i in range(40)])
        doc = ball_path_document(bdoc, PC, {}, sha256_doc(bdoc))
        with tempfile.TemporaryDirectory() as tmp:
            write = lambda name, d: (Path(tmp) / name).write_text(json.dumps(d)) and str(Path(tmp) / name)  # noqa
            b, p = write("b.json", bdoc), write("p.json", doc)
            kind, answers = load_answers(p, b)
            self.assertEqual(kind, "spana.ball_path")
            self.assertEqual({f["state"] for f in answers["frames"]}, {"OBSERVED"})
            self.assertEqual(load_answers(b)[0], "spana.ball")
            with self.assertRaisesRegex(SystemExit, "give its ball document"):      # a path alone is not scored
                load_answers(p)
            with self.assertRaises(SystemExit):                                     # a ball has no source document
                load_answers(b, b)
            moved = copy.deepcopy(doc)
            moved["frames"][10]["center"][0] += 3.0
            with self.assertRaises(ArtifactError):                                  # not what the ball document gives
                load_answers(write("moved.json", moved), b)
            loose_pc = dataclasses.replace(PC, min_stretch_s=0.1)
            loose = ball_path_document(bdoc, loose_pc, {}, sha256_doc(bdoc))
            with self.assertRaisesRegex(SystemExit, "recorded"):                    # made with other settings
                load_answers(write("loose.json", loose), b)


if __name__ == "__main__":
    unittest.main()
