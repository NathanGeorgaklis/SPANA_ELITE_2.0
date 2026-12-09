"""tools/retrain_frames.py: frames of the Game 2 TRAIN clips, their buckets, spacing, proposed boxes and upload."""
from __future__ import annotations

import dataclasses
import hashlib
import tempfile
import unittest
from pathlib import Path

import yaml

from spana.ball_labels import BallLabel
from spana.config import ConfigError
from spana.dataset.config import load_dataset_config
from tools import retrain_frames as rf

CFG = rf.load_config()
DCFG = load_dataset_config(rf.REPO / "config" / "roboflow.yaml")
SCORE = yaml.safe_load((rf.REPO / "config" / "ball_score.yaml").read_text())
H = 1080
PERSON = [400.0, 300.0, 460.0, 480.0]


def vis(f, x, y, d=12.0, other=()):
    return BallLabel(f, "VISIBLE", (x - d / 2, y - d / 2, x + d / 2, y + d / 2), None, tuple(other))


def ball(x, y, score=0.6, d=12.0):
    return [x - d / 2, y - d / 2, x + d / 2, y + d / 2, score, 3, 0]


def buckets(lab, spd, balls=(), persons=(PERSON,)):
    return rf.frame_buckets(lab, spd, balls, persons, H, CFG, SCORE)


class Buckets(unittest.TestCase):
    def test_speed_is_diameters_per_video_frame_and_needs_two_visible_labels(self):
        labels = {0: vis(0, 100, 100), 2: vis(2, 148, 100), 4: BallLabel(4, "HIDDEN", None, None, ()), 6: vis(6, 300, 100)}
        self.assertAlmostEqual(rf.speed(labels, 2, 2), 2.0)                   # 48 px in 2 frames, 12 px ball
        self.assertIsNone(rf.speed(labels, 0, 2))
        self.assertIsNone(rf.speed(labels, 6, 2))                             # the frame before is HIDDEN

    def test_flight_and_ordinary_by_speed(self):
        self.assertEqual(buckets(vis(1, 900, 500), 1.0), ["flight"])
        self.assertEqual(buckets(vis(1, 900, 500), 0.2), ["ordinary"])
        self.assertEqual(buckets(vis(1, 900, 500), 0.7), [])                  # neither fast nor slow
        self.assertEqual(buckets(vis(1, 900, 500), None), [])

    def test_a_ball_box_on_a_person_that_is_not_the_labelled_ball_is_a_negative(self):
        on_shorts = ball(430, 400)
        self.assertEqual(buckets(vis(1, 900, 500), 0.2, [on_shorts]), ["negative"])     # not also "ordinary"
        self.assertEqual(buckets(vis(1, 900, 500), 2.0, [on_shorts]), ["flight", "negative"])
        self.assertEqual(buckets(BallLabel(1, "OUT", None, None, ()), None, [on_shorts]), ["negative"])
        self.assertEqual(buckets(vis(1, 900, 500), 0.2, [ball(900, 300)]), ["ordinary"])   # false, but on no person

    def test_the_labelled_ball_or_a_spare_ball_at_a_person_is_not_a_negative(self):
        self.assertEqual(buckets(vis(1, 430, 470), 0.2, [ball(431, 469)]), ["ordinary"])
        spare = (424.0, 394.0, 436.0, 406.0)
        self.assertEqual(buckets(vis(1, 900, 500, other=[spare]), 0.2, [ball(430, 400)]), ["ordinary"])

    def test_hidden_and_unsure_frames_are_never_taken(self):
        for state in ("HIDDEN", "UNSURE"):
            self.assertEqual(buckets(BallLabel(1, state, None, None, ()), None, [ball(430, 400)]), [])


class Thin(unittest.TestCase):
    def test_spacing_priority_and_caps(self):
        cands = {"A": {"flight": [10, 11, 12, 13, 14, 40], "negative": [13, 20, 25, 31], "ordinary": [12, 100, 110, 125]}}
        taken = rf.thin(cands, CFG)["A"]
        self.assertEqual([f for f, b in taken.items() if b[0] == "flight"], [10, 13, 40])       # 3 frames apart
        self.assertEqual(taken[13], ["flight", "negative"])                   # one frame, both reasons
        self.assertEqual(sorted(f for f, b in taken.items() if b == ["negative"]), [25])        # 20 < 10 after 13
        self.assertEqual(sorted(f for f, b in taken.items() if b == ["ordinary"]), [100, 125])  # 12 is beside 13
        small = dataclasses.replace(CFG, caps=("flight = 2", "negative = 0", "ordinary = 0"))
        self.assertEqual(sorted(rf.thin(cands, small)["A"]), [10, 13])        # picks 0 and 1 of 3

    def test_same_input_same_output(self):
        cands = {"B": {"flight": list(range(0, 90, 2))}, "A": {"ordinary": list(range(0, 300, 7))}}
        self.assertEqual(rf.thin(cands, CFG), rf.thin(cands, CFG))


class Boxes(unittest.TestCase):
    def test_persons_at_the_confidence_ball_from_the_label_only(self):
        names = ["player", "goalkeeper", "referee", "ball"]
        dets = [[0, 0, 50, 100, 0.9, 0, 0], [60, 0, 110, 100, 0.4, 0, 0], [200, 0, 250, 100, 0.8, 2, 0]]
        out = rf.proposed_boxes(vis(1, 900, 500), dets, names, DCFG.detector.person_classes, "ball", 0.5)
        self.assertEqual([b["class"] for b in out], ["player", "referee", "ball"])
        self.assertEqual(out[-1]["box"], [894.0, 494.0, 906.0, 506.0])
        out = rf.proposed_boxes(BallLabel(1, "OUT", None, None, ()), dets, names, DCFG.detector.person_classes, "ball", 0.5)
        self.assertNotIn("ball", [b["class"] for b in out])


class FakeUploader:
    def __init__(self):
        self.calls = []

    def single_upload(self, **kw):
        self.calls.append(kw)
        return {"image": {"id": f"id{len(self.calls)}", "duplicate": False}}


class FakeProject:
    def __init__(self):
        self.saved = []

    def save_annotation(self, image_id, **kw):
        self.saved.append((image_id, kw))
        return "saved"


def export_doc(d: Path, clip: str):
    (d / "x.jpg").write_bytes(b"jpeg")
    frame = {"name": "x.jpg", "clip": clip, "frame": 7, "match_id": CFG.match_id, "source_sha256": "v", "timestamp_s": 0.2,
             "width": 1920, "height": 1080, "sha256": hashlib.sha256(b"jpeg").hexdigest(), "tags": [CFG.tag_version],
             "boxes": [{"class": "player", "box": [0, 0, 96, 108], "score": 0.9}]}
    return {"classes": list(DCFG.classes), "frames": [frame]}


class Upload(unittest.TestCase):
    def test_goes_to_the_train_split_of_the_review_project_unreviewed(self):
        with tempfile.TemporaryDirectory() as t:
            doc, up, proj, log = export_doc(Path(t), next(iter(CFG.clips()))), FakeUploader(), FakeProject(), {}
            counts = rf.upload(doc, Path(t), DCFG, CFG, up, proj, log)
            self.assertEqual(counts["uploaded"], 1)
            call = up.calls[0]
            self.assertEqual(call["split"], "train")
            self.assertIn(f"match:{CFG.match_id}", call["tag_names"])
            self.assertIn("split:dev", call["tag_names"])                     # the licence split, unchanged
            self.assertNotIn(DCFG.review.reviewed_tag, call["tag_names"])
            self.assertFalse(proj.saved[0][1]["add_to_dataset"])
            self.assertTrue(proj.saved[0][1]["content"].startswith("0 0.025000 0.050000 0.050000 0.100000"))
            self.assertEqual(rf.upload(doc, Path(t), DCFG, CFG, up, proj, log)["skipped"], 1)   # second run: nothing

    def test_a_frame_of_any_other_clip_is_refused_before_anything_is_sent(self):
        for clip in ("FRESH_21_G2_1956_random", "FRESH_30_G2_1364_random", "FRESH_05_G2_5705_midfield_1v1_duel_backpass_keeper"):
            with tempfile.TemporaryDirectory() as t:
                up = FakeUploader()
                with self.assertRaises(SystemExit):
                    rf.upload(export_doc(Path(t), clip), Path(t), DCFG, CFG, up, FakeProject(), {})
                self.assertEqual(up.calls, [])

    def test_the_main_project_and_the_benchmark_project_are_refused(self):
        for project in (DCFG.roboflow.project, DCFG.dev_bench.project):
            with self.assertRaises(ConfigError):
                rf.check_project(dataclasses.replace(CFG, project=project), DCFG)


class Config(unittest.TestCase):
    def test_train_clips_are_the_ten_of_the_recorded_split(self):
        short = sorted("_".join(c.split("_")[:2]) for c in CFG.clips())
        self.assertEqual(short, [f"FRESH_{n:02d}" for n in (3, 11, 12, 13, 16, 17, 18, 19, 20, 22)])


if __name__ == "__main__":
    unittest.main()
