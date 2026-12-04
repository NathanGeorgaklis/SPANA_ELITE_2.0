"""spana.ball.grass: is a ball sighting's centre on the grass mask (evidence of the ball pass, spana.ball 1.4.0)."""
from __future__ import annotations

import dataclasses
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from spana import cli
from spana.artifacts import read_json
from spana.ball import grass
from tests.synth import CONFIG_PATH, cfg
from tests.test_cli_e2e import write_video

G = cfg().ball_grass
W, H = 320, 180
GREEN, GREY = (40, 160, 40), (120, 120, 120)                   # BGR


def picture(horizon=60):
    """Grey stand above `horizon`, grass below it."""
    img = np.full((H, W, 3), GREY, np.uint8)
    img[horizon:] = GREEN
    return img


class OnGrass(unittest.TestCase):
    def test_centres_below_the_horizon_are_on_the_grass(self):
        got = grass.centers_on_grass(picture(), [(160.0, 120.0), (160.0, 20.0), (5.0, 170.0)], G)
        self.assertEqual(got, [True, False, True])

    def test_an_object_on_the_pitch_does_not_hide_the_grass_under_it(self):
        img = picture()
        cv2.circle(img, (160, 120), 4, (255, 255, 255), -1)    # a white ball: not green itself
        cv2.rectangle(img, (200, 80), (212, 120), (0, 0, 200), -1)   # a red player
        self.assertEqual(grass.centers_on_grass(img, [(160.0, 120.0), (206.0, 100.0)], G), [True, True])

    def test_small_green_patch_in_the_stand_is_not_grass(self):
        img = picture()
        img[10:20, 100:120] = GREEN                            # a sign: 200 px < min_component_frac of the frame
        self.assertLess(200, G.min_component_frac * W * H)
        self.assertEqual(grass.centers_on_grass(img, [(110.0, 15.0)], G), [False])

    def test_centre_outside_the_picture_is_clamped(self):
        self.assertEqual(grass.centers_on_grass(picture(), [(-3.0, 500.0), (9999.0, -1.0)], G), [True, False])

    def test_settings_come_from_config(self):
        blue = dataclasses.replace(G, hsv_lower=(100, 40, 30), hsv_upper=(130, 255, 255))
        self.assertEqual(grass.centers_on_grass(picture(), [(160.0, 120.0)], blue), [False])

    def test_no_mask_is_built_without_centres(self):
        with mock.patch.object(grass, "grass_mask", side_effect=AssertionError("mask built")):
            self.assertEqual(grass.centers_on_grass(picture(), [], G), [])


class BallPass(unittest.TestCase):
    """`spana.cli ball` writes the grass under every sighting: from the video's own pictures, at the sighting's own
    centre, with the ball_grass settings; the answers themselves do not depend on it."""

    def test_on_grass_is_read_from_the_picture_at_the_sighting(self):
        from tests.test_ball_tracker import BallCli
        case = BallCli("test_ball_artifact_validation")
        case.setUp()
        try:
            bd = case.td / "bd.json"
            case.detect("--ball-out", str(bd))

            def run(name, mask_of):
                out = case.td / f"{name}.json"
                with mock.patch.object(grass, "grass_mask", side_effect=mask_of) as m:
                    self.assertEqual(cli.main(["ball", "--video", str(case.video), "--config", str(CONFIG_PATH),
                                               "--detections", str(bd), "--out", str(out)]), 0)
                    self.assertEqual(m.call_args[0][1], cfg().ball_grass)
                doc = read_json(out)
                rest = [{**f, "sightings": [{k: v for k, v in x.items() if k != "on_grass"} for x in f["sightings"]]}
                        for f in doc["frames"]]
                return [x["on_grass"] for f in doc["frames"] for x in f["sightings"]], rest, doc

            flags, rest, doc = run("all", lambda img, g: np.full(img.shape[:2], bool(img.any())))   # a real picture
            self.assertEqual(set(flags), {True})
            (cx, cy), = {tuple(x["center"]) for f in doc["frames"] for x in f["sightings"]}        # the still ball

            def window(img, g, inside=True):
                m = np.full(img.shape[:2], not inside)
                m[int(cy) - 2:int(cy) + 3, int(cx) - 2:int(cx) + 3] = inside
                return m

            near, rest_near, _ = run("near", window)                       # grass only under the ball
            away, rest_away, _ = run("away", lambda img, g: window(img, g, inside=False))   # grass everywhere else
            self.assertEqual((set(near), set(away)), ({True}, {False}))
            self.assertEqual((rest_near, rest_away), (rest, rest))         # the answers do not depend on the grass
        finally:
            case.tearDown()


if __name__ == "__main__":
    unittest.main()
