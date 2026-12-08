"""Ball occlusion inference v1 + v2 (spana/ball/occlusion.py, spana.ball_state 1.1.0): hand-built ball paths and player
tracks at 30 fps. records/ball_occlusion_inference_2026-12-07/DESIGN.md."""
from __future__ import annotations

import copy
import dataclasses
import unittest
from pathlib import Path

from spana.artifacts import ArtifactError, sha256_doc, validate_ball_state
from spana.ball.occlusion import ball_state, ball_state_document, summary
from tests.synth import CONFIG_PATH, cfg

OC = cfg().ball_occlusion
ON = dataclasses.replace(OC, enabled=True)
FPS, W, H = 30.0, 1920, 1080
BH, BW, D = 200.0, 70.0, 20.0                        # player box height / width, ball diameter
VIDEO = {"path": "synthetic", "sha256": "a" * 64, "fps": FPS, "width": W, "height": H}


def box(cx, bottom, h=BH):
    return [cx - BW / 2, bottom - h, cx + BW / 2, bottom]


def scene(ball, players, n=None, cams=None, conflict=(), stretch=None, episodes=None, lost=()):
    """ball: frame -> (x, y) where the path sees it. players: track id -> frame -> (centre x, bottom[, height]).
    conflict: frames the path calls CONFLICT. stretch: frame -> stretch id (default one stretch).
    episodes: (track id, frame) -> uncertain_episodes. lost: (track id, frame) with track state LOST."""
    n = n or max(ball) + 1
    pframes, tframes = [], []
    for i in range(n):
        seen = i in ball
        pframes.append({"frame": i, "t": round(i / FPS, 6), "state": "SEEN" if seen else "UNKNOWN",
                        "reason": "CONFIDENT_STRETCH" if seen else ("CONFLICT" if i in conflict else "GAP"),
                        "stretch": ((stretch or {}).get(i, "S000001")) if seen else None,
                        "center": [float(ball[i][0]), float(ball[i][1])] if seen else None,
                        "diameter": D if seen else None, "score": 0.8 if seen else None})
        status, shift = (cams or {}).get(i, ("OK" if i else "FIRST", (0.0, 0.0)))
        rows = []
        for tid, where in players.items():
            if i in where:
                cx, bottom, *h = where[i]
                rows.append({"track_id": tid, "state": "LOST" if (tid, i) in lost else "ACTIVE", "confirmed": True,
                             "box": box(cx, bottom, *h), "uncertain_episodes": (episodes or {}).get((tid, i), 0)})
        tframes.append({"frame": i, "t": round(i / FPS, 6), "tracks": rows,
                        "camera": {"status": status, "affine": [[1.0, 0.0, shift[0]], [0.0, 1.0, shift[1]]]}})
    return {"video": VIDEO, "frames": pframes}, {"video": VIDEO, "frames": tframes}


def run(path, tracks, oc=ON, ball=None):
    if ball is None:
        doc = ball_state_document(path, tracks, oc, {}, sha256_doc(path), sha256_doc(tracks))
        validate_ball_state(doc, path, tracks)
        return doc
    path = {**path, "ball_sha256": sha256_doc(ball)}
    doc = ball_state_document(path, tracks, oc, {}, sha256_doc(path), sha256_doc(tracks), ball, sha256_doc(ball))
    validate_ball_state(doc, path, tracks, ball)
    return doc


def sightings(n, seen):
    """A ball document as far as the stage reads it. seen: frame -> [(x, y), ...] ball-tracker sightings."""
    return {"video": VIDEO, "frames": [{"frame": i, "sightings": [{"center": [float(x), float(y)], "hypothesis": "B000001"}
                                                                  for x, y in seen.get(i, ())]} for i in range(n)]}


def states(doc, a, b):
    return {(f["state"], f["reason"]) for f in doc["frames"][a:b + 1]}


def runner(x0=400.0, step=6.0, n=60, bottom=700.0):
    """A player running to the right."""
    return {i: (x0 + step * i, bottom) for i in range(n)}


def at_feet(player, frames, dx=25.0, up=12.0):
    return {i: (player[i][0] + dx, player[i][1] - up) for i in frames}


class Anchored(unittest.TestCase):
    def test_a_dribble_shielded_by_legs_follows_the_player_and_is_reacquired(self):
        p = runner()
        ball = at_feet(p, list(range(20)) + list(range(30, 40)))
        doc = run(*scene(ball, {"T1": p}))
        self.assertEqual(states(doc, 20, 29), {("OCCLUDED_ANCHORED", "AT_FEET")})
        for i in (20, 29):
            f = doc["frames"][i]
            self.assertEqual((f["anchor_track"], f["stretch"], f["since_seen_frames"]), ("T1", None, i - 19))
            self.assertEqual(f["center"], [p[i][0], 700.0 - OC.anchor_feet_y_h * BH])     # his feet, now
            self.assertAlmostEqual(f["radius"], (OC.anchored_radius0_h + OC.anchored_growth_h_per_s * (i - 19) / FPS) * BH, 1)
        self.assertLess(doc["frames"][20]["radius"], doc["frames"][29]["radius"])          # grows, slowly
        (o,) = doc["occlusions"]
        self.assertEqual((o["case"], o["reason"], o["anchor_track"], o["from_frame"], o["first_frame"], o["inferred_frames"]),
                         ("ANCHORED", "AT_FEET", "T1", 19, 20, 10))
        self.assertEqual((o["end"], o["joined"], o["reappear_frame"], o["wrong_anchor"]), ("REACQUIRED", True, 30, False))
        self.assertLessEqual(o["reappear_distance"], o["reappear_radius"])

    def test_a_held_ball_is_anchored_to_the_upper_region(self):
        p = runner(step=2.0)
        ball = at_feet(p, list(range(20)) + list(range(50, 60)), dx=10.0, up=0.65 * BH)    # at the chest
        doc = run(*scene(ball, {"T1": p}))
        self.assertEqual(states(doc, 20, 49), {("OCCLUDED_ANCHORED", "HIGH_ON_PLAYER")})
        self.assertEqual(doc["frames"][35]["center"], [p[35][0], 700.0 - OC.anchor_upper_y_h * BH])
        self.assertEqual((doc["occlusions"][0]["end"], doc["occlusions"][0]["joined"]), ("REACQUIRED", True))

    def test_the_radius_scales_with_the_player_box_not_with_pixels(self):
        for h in (100.0, 400.0):                                                  # the same scene at two zoom levels
            k = h / BH
            p = {i: ((400.0 + 6 * i) * k, 250.0 * k, h) for i in range(40)}
            ball = {i: (p[i][0] + 25 * k, p[i][1] - 12 * k) for i in list(range(20)) + [30]}
            doc = run(*scene(ball, {"T1": p}))
            self.assertEqual(states(doc, 20, 29), {("OCCLUDED_ANCHORED", "AT_FEET")}, h)
            self.assertAlmostEqual(doc["frames"][20]["radius"] / h, OC.anchored_radius0_h + OC.anchored_growth_h_per_s / FPS, 3)

    def test_longer_than_the_maximum_is_lost_and_never_inferred_for_ever(self):
        p = runner(step=1.0, n=200)
        ball = at_feet(p, range(20))
        doc = run(*scene(ball, {"T1": p}, n=200))
        last = 19 + int(OC.anchored_max_s * FPS)
        self.assertEqual(states(doc, 20, last), {("OCCLUDED_ANCHORED", "AT_FEET")})
        self.assertEqual(states(doc, last + 1, 199), {("LOST", "MAX_DURATION")})
        self.assertTrue(all(f["center"] is None and f["radius"] is None for f in doc["frames"][last + 1:]))
        (o,) = doc["occlusions"]
        self.assertEqual((o["end"], o["end_reason"], o["end_frame"], o["joined"]), ("LOST", "MAX_DURATION", last + 1, False))
        tight = dataclasses.replace(ON, anchored_max_radius_h=0.40)               # the radius limit comes first
        doc = run(*scene(ball, {"T1": p}, n=200), oc=tight)
        self.assertEqual(doc["occlusions"][0]["end_reason"], "MAX_RADIUS")
        self.assertEqual(states(doc, 40, 199), {("LOST", "MAX_RADIUS")})

    def test_a_lost_or_switched_anchor_track_is_not_followed(self):
        p = runner()
        ball = at_feet(p, list(range(20)) + [45])
        gone = {i: p[i] for i in range(26)}
        switched = {"T1": gone, "T9": {i: p[i] for i in range(26, 60)}}           # the same man under a new id
        for name, players, kw, why in (("gone", {"T1": gone}, {}, "ANCHOR_LOST"), ("new id", switched, {}, "ANCHOR_LOST"),
                                       ("state LOST", {"T1": p}, {"lost": {("T1", i) for i in range(26, 60)}}, "ANCHOR_LOST"),
                                       ("doubt", {"T1": p}, {"episodes": {("T1", i): 1 for i in range(26, 60)}}, "ANCHOR_UNCERTAIN")):
            doc = run(*scene(ball, players, **kw))
            with self.subTest(name):
                self.assertEqual(states(doc, 20, 25), {("OCCLUDED_ANCHORED", "AT_FEET")})
                self.assertEqual(states(doc, 26, 44), {("LOST", why)})
                (o,) = doc["occlusions"]
                self.assertEqual((o["end"], o["end_reason"], o["joined"], o["reappear_frame"], o["reappear_distance"]),
                                 ("LOST", why, False, 45, None))

    def test_a_doubt_that_was_there_before_does_not_end_it(self):
        p = runner()
        ball = at_feet(p, list(range(20)) + [30])
        doc = run(*scene(ball, {"T1": p}, episodes={("T1", i): 2 for i in range(60)}))
        self.assertEqual(doc["occlusions"][0]["end"], "REACQUIRED")

    def test_reappearing_at_another_player_is_a_wrong_anchor_and_not_joined(self):
        p, q = runner(), {i: (1400.0, 700.0) for i in range(60)}
        ball = {**at_feet(p, range(20)), 30: (1400.0 + 20.0, 690.0)}
        doc = run(*scene(ball, {"T1": p, "T2": q}))
        (o,) = doc["occlusions"]
        self.assertEqual((o["end"], o["joined"], o["wrong_anchor"]), ("REACQUISITION_MISS", False, True))
        self.assertGreater(o["reappear_distance"], o["reappear_radius"])
        free = {**at_feet(p, range(20)), 30: (1000.0, 300.0)}                     # in the air, at nobody
        self.assertEqual(run(*scene(free, {"T1": p, "T2": q}))["occlusions"][0]["wrong_anchor"], False)


class Free(unittest.TestCase):
    @staticmethod
    def flight(frames, x0=200.0, step=30.0, y=300.0):
        return {i: (x0 + step * i, y) for i in frames}

    def test_a_ball_crossing_behind_a_player_in_flight_keeps_its_line_and_is_reacquired(self):
        man = {i: (1000.0, 420.0) for i in range(40)}                             # box x 965-1035, y 220-420
        ball = self.flight(list(range(20)) + list(range(27, 40)))                 # last seen at x 770, hidden 6 frames
        doc = run(*scene(ball, {"T1": man}))
        self.assertEqual(states(doc, 20, 26), {("OCCLUDED_FREE", "BALL_ALONE")})
        f = doc["frames"][24]
        self.assertEqual((f["center"], f["anchor_track"]), ([200.0 + 30.0 * 24, 300.0], None))
        self.assertAlmostEqual(f["radius"], (OC.free_radius0_d + OC.free_growth_d_per_s * 5 / FPS) * D, 1)
        (o,) = doc["occlusions"]
        self.assertEqual((o["case"], o["end"], o["joined"], o["reappear_distance"], o["wrong_anchor"]),
                         ("FREE", "REACQUIRED", True, 0.0, None))

    def test_its_radius_grows_faster_than_an_anchored_one(self):
        anchored = (OC.anchored_growth_h_per_s * BH) / (OC.anchored_radius0_h * BH)
        free = (OC.free_growth_d_per_s * D) / (OC.free_radius0_d * D)
        self.assertGreater(free, 10 * anchored)

    def test_a_ball_struck_away_from_a_player_is_free_not_anchored(self):
        man = {i: (500.0, 420.0) for i in range(40)}
        ball = self.flight(list(range(8, 20)) + [24], x0=260.0, y=400.0)          # leaves his feet at 30 px a frame
        doc = run(*scene(ball, {"T1": man}))
        self.assertEqual(states(doc, 20, 23), {("OCCLUDED_FREE", "BALL_ALONE")})  # already clear of him at frame 19
        near = self.flight(list(range(8, 12)) + [16], x0=220.0, y=400.0)          # vanishes 15 px from his box
        doc = run(*scene(near, {"T1": man}))
        self.assertEqual(states(doc, 12, 15), {("OCCLUDED_FREE", "LEAVING_PLAYER")})
        self.assertEqual(doc["occlusions"][0]["end"], "REACQUIRED")

    def test_longer_than_the_maximum_or_out_of_the_picture_is_lost(self):
        doc = run(*scene(self.flight(range(20), step=8.0), {}, n=80))
        last = 19 + int(OC.free_max_s * FPS)
        self.assertEqual(states(doc, 20, last), {("OCCLUDED_FREE", "BALL_ALONE")})
        self.assertEqual(states(doc, last + 1, 79), {("LOST", "MAX_DURATION")})
        tight = dataclasses.replace(ON, free_max_radius_d=4.0)
        self.assertEqual(run(*scene(self.flight(range(20), step=8.0), {}, n=80), oc=tight)["occlusions"][0]["end_reason"], "MAX_RADIUS")
        out = run(*scene(self.flight(range(20), x0=1200.0), {}, n=40))            # x 1770 at frame 19, 30 px a frame
        self.assertEqual(states(out, 20, 22), {("OCCLUDED_FREE", "BALL_ALONE")})  # x 1860: 60 px from the edge
        self.assertEqual(states(out, 23, 39), {("LOST", "OUT_OF_PICTURE")})       # x 1890: within 2 diameters, going out
        self.assertEqual(out["occlusions"][0]["withdrawn_frames"], 0)
        along = {i: (1900.0, 200.0 + 20 * i) for i in range(20)}                  # near the edge, moving along it
        self.assertEqual(states(run(*scene(along, {}, n=30)), 20, 29), {("OCCLUDED_FREE", "BALL_ALONE")})

    def test_reappearing_far_away_is_not_joined(self):
        ball = {**self.flight(range(20)), 25: (1500.0, 900.0)}
        doc = run(*scene(ball, {}, stretch={25: "S000002"}))
        (o,) = doc["occlusions"]
        self.assertEqual((o["end"], o["joined"], o["from_stretch"], o["reappear_stretch"]),
                         ("REACQUISITION_MISS", False, "S000001", "S000002"))
        self.assertEqual(doc["frames"][25]["state"], "SEEN")                      # the new sighting is still the path's
        self.assertEqual(summary(doc)["ends"]["REACQUISITION_MISS"], 1)

    def test_camera_motion_is_removed(self):
        pan = {i: ("OK", (-10.0, 0.0)) for i in range(1, 40)}                     # the picture slides 10 px a frame
        ball = {i: (900.0 - 10.0 * i, 500.0) for i in list(range(20)) + [28]}     # a ball at rest on the pitch
        doc = run(*scene(ball, {}, cams=pan))
        self.assertEqual(doc["frames"][24]["center"], [900.0 - 10.0 * 24, 500.0])
        self.assertEqual((doc["occlusions"][0]["end"], doc["occlusions"][0]["reappear_distance"]), ("REACQUIRED", 0.0))


class Unknown(unittest.TestCase):
    def test_two_players_equally_close_is_unknown_and_no_player_is_picked(self):
        p, q = runner(), runner(x0=430.0)                                         # shoulder to shoulder
        ball = at_feet(p, list(range(20)) + [30], dx=15.0)
        doc = run(*scene(ball, {"T1": p, "T2": q}))
        self.assertEqual(states(doc, 20, 29), {("UNKNOWN", "PLAYERS_EQUALLY_CLOSE")})
        self.assertTrue(all(f["center"] is None and f["anchor_track"] is None for f in doc["frames"][20:30]))
        (o,) = doc["occlusions"]
        self.assertEqual((o["case"], o["anchor_track"], o["inferred_frames"], o["joined"]), ("UNKNOWN", None, 0, False))
        self.assertEqual(o["last_seen_center"], [p[19][0] + 15.0, 688.0])         # the last SEEN position is logged

    def test_a_clearly_nearer_player_is_picked_over_one_at_the_edge_of_reach(self):
        p = runner()
        q = {i: (p[i][0] + 25.0 + BW / 2 + 0.14 * BH, 700.0) for i in range(60)}  # his box 0.14 heights from the ball
        ball = at_feet(p, list(range(20)) + [30])
        doc = run(*scene(ball, {"T1": p, "T2": q}))
        self.assertEqual(doc["occlusions"][0]["anchor_track"], "T1")
        closer = {i: (q[i][0] - 0.06 * BH, 700.0) for i in range(60)}             # 0.08: inside the margin
        self.assertEqual(run(*scene(ball, {"T1": p, "T2": closer}))["occlusions"][0]["reason"], "PLAYERS_EQUALLY_CLOSE")

    def test_too_little_history_a_player_just_tracked_or_a_path_conflict_is_unknown(self):
        p = runner()
        short = at_feet(p, [18, 19, 30])
        self.assertEqual(run(*scene(short, {"T1": p}))["occlusions"][0]["reason"], "NO_HISTORY")
        new = {i: p[i] for i in range(19, 60)}                                    # tracked on the last frame only
        self.assertEqual(run(*scene(at_feet(p, list(range(20)) + [30]), {"T1": new}))["occlusions"][0]["reason"], "NO_PLAYER_HISTORY")
        ball = at_feet(p, list(range(20)) + [40])
        doc = run(*scene(ball, {"T1": p}, conflict=range(20, 30)))
        self.assertEqual(states(doc, 20, 39), {("UNKNOWN", "PATH_CONFLICT")})
        doc = run(*scene(ball, {"T1": p}, conflict=range(25, 30)))                # the conflict starts during it
        self.assertEqual(states(doc, 20, 24), {("OCCLUDED_ANCHORED", "AT_FEET")})
        self.assertEqual(states(doc, 25, 39), {("UNKNOWN", "PATH_CONFLICT")})
        self.assertEqual(doc["occlusions"][0]["joined"], False)

    def test_a_camera_break_ends_it_and_history_never_crosses_one(self):
        p = runner()
        ball = at_feet(p, list(range(20)) + [40])
        doc = run(*scene(ball, {"T1": p}, cams={25: ("CUT", (0.0, 0.0))}))
        self.assertEqual(states(doc, 25, 39), {("LOST", "CAMERA_BREAK")})
        doc = run(*scene(ball, {"T1": p}, cams={18: ("UNKNOWN", (0.0, 0.0))}))    # only 18, 19 after the break
        self.assertEqual(doc["occlusions"][0]["reason"], "NO_HISTORY")

    def test_before_the_first_sighting_nothing_is_said(self):
        p = runner()
        doc = run(*scene(at_feet(p, range(10, 30)), {"T1": p}))
        self.assertEqual(states(doc, 0, 9), {("UNKNOWN", "NO_BALL_YET")})
        self.assertTrue(all(f["since_seen_frames"] is None for f in doc["frames"][:10]))


class NeverSeen(unittest.TestCase):
    """Design rule 1: an inferred position is never SEEN and the path's SEEN frames are untouched."""
    SCENES = None

    @classmethod
    def setUpClass(cls):
        p = runner()
        cls.SCENES = [scene(at_feet(p, list(range(20)) + list(range(30, 40))), {"T1": p}),
                      scene(Free.flight(list(range(20)) + list(range(27, 40))), {}),
                      scene({**Free.flight(range(20)), 25: (1500.0, 900.0)}, {})]

    def test_seen_is_exactly_the_paths_seen_switch_off_or_on(self):
        for path, tracks in self.SCENES:
            want = [(f["frame"], f["center"], f["stretch"]) for f in path["frames"] if f["state"] == "SEEN"]
            for oc in (OC, ON):
                doc = run(path, tracks, oc)
                self.assertEqual([(f["frame"], f["center"], f["stretch"]) for f in doc["frames"] if f["state"] == "SEEN"], want)

    def test_off_by_default_and_switched_off_infers_nothing(self):
        self.assertFalse(OC.enabled)
        for path, tracks in self.SCENES:
            doc = run(path, tracks, OC)
            self.assertEqual({(f["state"], f["reason"]) for f in doc["frames"] if f["state"] != "SEEN"}, {("UNKNOWN", "DISABLED")})
            self.assertEqual(doc["occlusions"], [])

    def test_the_inputs_are_not_changed(self):
        path, tracks = self.SCENES[0]
        before = copy.deepcopy((path, tracks))
        ball_state(path, tracks, ON)
        self.assertEqual((path, tracks), before)

    def test_documents_of_different_videos_or_frames_are_refused(self):
        path, tracks = self.SCENES[0]
        with self.assertRaises(ValueError):
            ball_state(path, {**tracks, "video": {**VIDEO, "sha256": "b" * 64}}, ON)
        with self.assertRaises(ValueError):
            ball_state(path, {**tracks, "frames": tracks["frames"][:-1]}, ON)


class Release(unittest.TestCase):
    """v2: seen elsewhere, reappeared elsewhere, off the picture, short gaps."""

    def kick(self, seen):
        p = runner()
        return scene(at_feet(p, range(20)), {"T1": p}, n=40), sightings(40, seen)

    def test_a_kick_the_path_misses_releases_the_anchor_and_takes_the_inference_back(self):
        away = {i: (545.0 + 40 * (i - 19), 688.0 - 25 * (i - 19)) for i in (22, 23, 24, 25)}   # the blurred ball, flying
        (path, tracks), ball = self.kick({i: [c] for i, c in away.items()})
        doc = run(path, tracks, ball=ball)
        self.assertEqual(states(doc, 20, 39), {("LOST", "SEEN_ELSEWHERE")})       # 20-22 had been inferred: withdrawn
        (o,) = doc["occlusions"]
        self.assertEqual((o["case"], o["end"], o["end_reason"], o["end_frame"], o["inferred_frames"], o["withdrawn_frames"]),
                         ("ANCHORED", "LOST", "SEEN_ELSEWHERE", 23, 0, 3))
        self.assertTrue(all(f["center"] is None and f["radius"] is None for f in doc["frames"][20:]))

    def test_one_frame_alone_or_two_far_apart_in_time_never_release(self):
        for seen in ({22: [(700.0, 500.0)]}, {22: [(700.0, 500.0)], 22 + int(OC.release_window_s * FPS) + 1: [(900.0, 400.0)]}):
            (path, tracks), ball = self.kick(seen)
            doc = run(path, tracks, ball=ball)
            self.assertEqual(states(doc, 20, 39), {("OCCLUDED_ANCHORED", "AT_FEET")}, seen)
        (path, tracks), ball = self.kick({22: [(700.0, 500.0), (900.0, 400.0)]})  # two sightings on ONE frame
        self.assertEqual(states(run(path, tracks, ball=ball), 20, 39), {("OCCLUDED_ANCHORED", "AT_FEET")})

    def test_a_ball_glimpsed_at_the_feet_while_shielded_keeps_the_anchor(self):
        p = runner()
        frames = list(range(20)) + list(range(30, 40))
        glimpses = {i: [(p[i][0] + 25.0, p[i][1] - 12.0)] for i in range(20, 30)}  # inside the region every frame
        doc = run(*scene(at_feet(p, frames), {"T1": p}), ball=sightings(40, glimpses))
        self.assertEqual(states(doc, 20, 29), {("OCCLUDED_ANCHORED", "AT_FEET")})
        (o,) = doc["occlusions"]
        self.assertEqual((o["end"], o["joined"], o["inferred_frames"], o["withdrawn_frames"]), ("REACQUIRED", True, 10, 0))

    def test_a_free_ball_seen_off_its_line_is_released_too(self):
        ball = {i: (200.0 + 30 * i, 300.0) for i in range(20)}
        off = {i: [(770.0 + 30 * (i - 19), 300.0 + 60 * (i - 19))] for i in (21, 22)}           # deflected downwards
        doc = run(*scene(ball, {}, n=30), ball=sightings(30, off))
        self.assertEqual(states(doc, 20, 29), {("LOST", "SEEN_ELSEWHERE")})

    def test_reappearing_outside_the_region_takes_the_inference_back(self):
        p, q = runner(), {i: (1400.0, 700.0) for i in range(60)}
        doc = run(*scene({**at_feet(p, range(20)), 30: (1420.0, 690.0)}, {"T1": p, "T2": q}))
        self.assertEqual(states(doc, 20, 29), {("LOST", "REAPPEARED_ELSEWHERE")})
        (o,) = doc["occlusions"]
        self.assertEqual((o["end"], o["joined"], o["inferred_frames"], o["withdrawn_frames"], o["wrong_anchor"]),
                         ("REACQUISITION_MISS", False, 0, 9 + 1, True))

    def test_an_anchor_running_off_the_picture_is_lost_not_followed(self):
        p = {i: (1700.0 + 6 * i, 700.0) for i in range(40)}                       # margin 0.35 x 200 = 70 px: x >= 1850
        doc = run(*scene(at_feet(p, range(20)), {"T1": p}, n=40))
        self.assertEqual(states(doc, 20, 24), {("OCCLUDED_ANCHORED", "AT_FEET")})
        self.assertEqual(states(doc, 25, 39), {("LOST", "OUT_OF_PICTURE")})
        (o,) = doc["occlusions"]
        self.assertEqual((o["end_reason"], o["inferred_frames"], o["withdrawn_frames"]), ("OUT_OF_PICTURE", 5, 0))
        still = {i: (1880.0, 700.0) for i in range(40)}                           # at the edge, not nearing it
        doc = run(*scene({i: (1860.0, 688.0) for i in range(20)}, {"T1": still}, n=40))
        self.assertEqual(states(doc, 20, 39), {("OCCLUDED_ANCHORED", "AT_FEET")})

    def test_a_short_gap_is_tagged_and_placed_as_before(self):
        p = runner()
        n = int(round(OC.short_gap_s * FPS))                                      # 3 frames at 30 fps
        short = run(*scene(at_feet(p, [i for i in range(40) if not 20 <= i < 20 + n]), {"T1": p}))
        longer = run(*scene(at_feet(p, [i for i in range(40) if not 20 <= i < 21 + n]), {"T1": p}))
        self.assertEqual(states(short, 20, 19 + n), {("OCCLUDED_ANCHORED", "SHORT_GAP")})
        self.assertEqual(states(longer, 20, 20 + n), {("OCCLUDED_ANCHORED", "AT_FEET")})
        self.assertEqual((short["occlusions"][0]["short_gap"], short["occlusions"][0]["reason"], short["occlusions"][0]["end"]),
                         (True, "AT_FEET", "REACQUIRED"))
        self.assertFalse(longer["occlusions"][0]["short_gap"])
        self.assertEqual([f["center"] for f in short["frames"][20:20 + n]], [f["center"] for f in longer["frames"][20:20 + n]])
        self.assertEqual((summary(short)["short_gaps"], summary(longer)["short_gaps"]), (1, 0))
        end = run(*scene(at_feet(p, range(38)), {"T1": p}, n=40))                 # never seen again: not a short gap
        self.assertFalse(end["occlusions"][0]["short_gap"])

    def test_the_ball_document_must_be_the_paths_and_withdrawals_are_checked(self):
        away = {i: [(545.0 + 40 * (i - 19), 688.0 - 25 * (i - 19))] for i in (22, 23)}
        (path, tracks), ball = self.kick(away)
        with self.assertRaises(ValueError):
            ball_state(path, tracks, ON, {**ball, "frames": ball["frames"][:-1]})
        path = {**path, "ball_sha256": sha256_doc(ball)}
        doc = ball_state_document(path, tracks, ON, {}, sha256_doc(path), sha256_doc(tracks), ball, sha256_doc(ball))
        validate_ball_state(doc, path, tracks, ball)
        validate_ball_state(doc)
        other = sightings(40, {})
        for args in ((path, tracks), (path, tracks, other), ({**path, "ball_sha256": "0" * 64}, tracks, ball)):
            with self.assertRaises(ArtifactError):
                validate_ball_state(doc, *args)
        for change in (lambda d: d["occlusions"][0].update(withdrawn_frames=0, inferred_frames=3),
                       lambda d: d["occlusions"][0].update(withdrawn_frames=30),
                       lambda d: d["occlusions"][0].update(short_gap=True),
                       lambda d: d.update(ball_sha256=None),
                       lambda d: d["frames"][21].update(state="OCCLUDED_ANCHORED", reason="AT_FEET", center=[1.0, 1.0],
                                                        radius=5.0, anchor_track="T1")):
            d = copy.deepcopy(doc)
            change(d)
            with self.assertRaises(ArtifactError):
                validate_ball_state(d)


class Validation(unittest.TestCase):
    def test_validator_refuses_what_breaks_the_rules(self):
        p = runner()
        path, tracks = scene(at_feet(p, list(range(20)) + list(range(30, 40))), {"T1": p})
        doc = run(path, tracks)

        def bad(change, with_inputs=False):
            d = copy.deepcopy(doc)
            change(d)
            with self.assertRaises(ArtifactError):
                validate_ball_state(d, *((path, tracks) if with_inputs else ()))

        bad(lambda d: d["frames"][22].update(state="SEEN", reason="PATH_SEEN"))                 # an inference called SEEN
        bad(lambda d: d["frames"][22].update(state="SEEN", reason="PATH_SEEN", radius=None, anchor_track=None,
                                             stretch="S000001", since_seen_frames=0), with_inputs=True)
        bad(lambda d: d["frames"][22].update(radius=None))
        bad(lambda d: d["frames"][22].update(anchor_track=None))
        bad(lambda d: d["frames"][22].update(state="LOST", reason="MAX_DURATION"))              # LOST with a position
        bad(lambda d: d["frames"][22].update(since_seen_frames=1))
        bad(lambda d: d["frames"][5].update(center=[1.0, 2.0]), with_inputs=True)               # a SEEN position moved
        bad(lambda d: d["occlusions"][0].update(joined=False))
        bad(lambda d: d["occlusions"][0].update(inferred_frames=3))
        bad(lambda d: d["occlusions"][0].update(anchor_track=None))
        bad(lambda d: d["ball_occlusion_config"].update(enabled=False))                         # inferred, yet off
        bad(lambda d: d.update(schema_version="0.9.0"))
        bad(lambda d: d["frames"][22].update(center=[0.0, 0.0]), with_inputs=True)              # recomputation
        with self.assertRaises(ArtifactError):
            validate_ball_state(doc, path)                                                      # one input only

    def test_bad_settings_refused(self):
        raw = __import__("yaml").safe_load(Path(CONFIG_PATH).read_text())
        from spana.config import ConfigError, config_from_dict
        for b in ({"enabled": 1}, {"evidence_window_s": 0}, {"min_evidence_frames": 1}, {"anchor_max_gap_h": 0},
                  {"anchor_margin_h": -0.1}, {"anchor_high_min_h": 1.5}, {"anchored_max_s": 0}, {"free_max_s": 0},
                  {"anchored_radius0_h": 0.9}, {"free_radius0_d": 20.0}, {"free_growth_d_per_s": -1},
                  {"release_window_s": 0}, {"release_min_frames": 1}, {"edge_margin_h": -1}, {"edge_margin_d": -1},
                  {"short_gap_s": -0.1}):
            with self.subTest(b), self.assertRaises(ConfigError):
                config_from_dict({**raw, "ball_occlusion": {**raw["ball_occlusion"], **b}})
        missing = {k: v for k, v in raw.items() if k != "ball_occlusion"}
        with self.assertRaises(ConfigError):
            config_from_dict(missing)


if __name__ == "__main__":
    unittest.main()
