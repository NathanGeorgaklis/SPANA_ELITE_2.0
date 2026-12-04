"""tools/detector_select.py: which reviewed mined pictures become dataset frames (caps per object and per bucket)."""
from __future__ import annotations

import csv
import dataclasses
import json
import tempfile
import unittest
from pathlib import Path

from tools import detector_select as ds

CFG = ds.load_config()
SPLITS = {"M_A": "train", "M_B": "train", "M_V": "valid"}


def run(match, objects, sha="a" * 64, name=None):
    """objects: {object: (kind, [(frame, choice, diameter), ...])} -> (run name, report, picture rows)."""
    report = {"match_id": match, "video": {"sha256": sha}, "objects": []}
    rows = []
    for obj, (kind, pics) in objects.items():
        report["objects"].append({"object": obj, "kind": kind, "frames": [
            {"frame": f, "center": [10.0 * obj, 5.0], "w_px": d, "hint": kind == "missed_ball"} for f, _, d in pics]})
        rows += [{"object": obj, "frame": f, "kind": kind, "choice": c, "center": [10.0 * obj, 5.0], "diameter": d,
                  "hint": kind == "missed_ball"} for f, c, d in pics]
    return (name or f"run/{match}", report, rows)


def six(first, choice, d=12.0):
    return [(first + 15 * i, choice, d) for i in range(6)]


class Select(unittest.TestCase):
    def test_per_object_limits_spread_over_the_object(self):
        doc = ds.select([run("M_A", {1: ("tiled_only", six(0, "match ball")), 2: ("tiled_only", six(900, "spare ball")),
                                     3: ("tiled_only", six(1800, "head"))})], SPLITS, CFG)
        by = {}
        for f in doc["frames"]:
            by.setdefault(f["marks"][0]["bucket"], []).append(f["frame"])
        self.assertEqual(by["match ball"], [0, 75])                 # 2 of 6: first and last
        self.assertEqual(len(by["spare ball"]), 1)                  # 1 of 6
        self.assertEqual(len(by["head"]), 4)                        # a thin look-alike: 4 of 6
        self.assertEqual(doc["frames"][0]["name"], "M_A_m" + "a" * 8 + "_f0000000.jpg")
        self.assertEqual({f["split"] for f in doc["frames"]}, {"train"})

    def test_excluded_answers_are_never_selected_and_an_unsure_mark_drops_its_frame(self):
        doc = ds.select([run("M_A", {1: ("tiled_only", six(0, "not live play")), 2: ("missed_ball", [(5, "nothing there", 9.0)]),
                                     3: ("tiled_only", [(40, "match ball", 9.0)]), 4: ("tiled_only", [(40, "unclear", 9.0)]),
                                     5: ("tiled_only", [(60, "match ball", 9.0)])})], SPLITS, CFG)
        self.assertEqual([f["frame"] for f in doc["frames"]], [60])

    def test_cap_takes_every_objects_first_picture_before_a_second_and_alternates_matches(self):
        cfg = dataclasses.replace(CFG, caps=("train:crowd/background = 3", "train:default = 0"))
        a = run("M_A", {1: ("tiled_only", six(0, "crowd/background")), 2: ("tiled_only", six(900, "crowd/background"))})
        b = run("M_B", {1: ("tiled_only", six(0, "crowd/background"))}, sha="b" * 64)
        doc = ds.select([a, b], SPLITS, cfg)
        self.assertEqual(sorted((f["match_id"], f["frame"]) for f in doc["frames"]), [("M_A", 0), ("M_A", 900), ("M_B", 0)])
        c = doc["counts"]["train"]["crowd/background"]
        self.assertEqual((c["selected_frames"], c["cap"], c["objects"], c["objects_used"], c["pictures_reviewed"]), (3, 3, 3, 3, 18))

    def test_small_match_balls_first(self):
        cfg = dataclasses.replace(CFG, caps=("train:match ball = 1",))
        doc = ds.select([run("M_A", {1: ("tiled_only", [(0, "match ball", 20.0)]), 2: ("tiled_only", [(50, "match ball", 8.0)])})],
                        SPLITS, cfg)
        self.assertEqual([f["frame"] for f in doc["frames"]], [50])

    def test_split_follows_the_match_and_one_frame_carries_every_mark_on_it(self):
        v = run("M_V", {1: ("tiled_only", [(7, "match ball", 9.0)]), 2: ("tiled_only", [(7, "spare ball", 9.0)])})
        doc = ds.select([v], SPLITS, CFG)
        (f,) = doc["frames"]
        self.assertEqual((f["split"], sorted(m["bucket"] for m in f["marks"])), ("valid", ["match ball", "spare ball"]))
        self.assertEqual(doc["frames_per_split"], {"valid": 1})

    def test_same_frame_number_of_two_source_videos_is_two_frames(self):
        doc = ds.select([run("M_A", {1: ("tiled_only", [(7, "head", 9.0)])}, name="clip/M_A"),
                         run("M_A", {1: ("tiled_only", [(7, "head", 9.0)])}, sha="c" * 64, name="full/M_A")], SPLITS, CFG)
        self.assertEqual(len({f["name"] for f in doc["frames"]}), 2)

    def test_deterministic(self):
        runs = [run("M_A", {i: ("tiled_only", six(100 * i, "crowd/background")) for i in range(1, 9)})]
        self.assertEqual(json.dumps(ds.select(runs, SPLITS, CFG), sort_keys=True),
                         json.dumps(ds.select(list(runs), SPLITS, CFG), sort_keys=True))


class Files(unittest.TestCase):
    def test_load_run_joins_answers_to_marks_and_refuses_strangers(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            _, report, _ = run("M_A", {1: ("tiled_only", [(7, "head", 9.0)])})
            (d / "M_A.mine.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(SystemExit, "review-apply"):
                ds.load_run(d)

            def write(frame):
                with (d / "M_A.pictures.csv").open("w", newline="") as fh:
                    w = csv.writer(fh)
                    w.writerows([["match_id", "object", "kind", "frame", "choice"], ["M_A", 1, "tiled_only", frame, "head"]])
            write(7)
            _, rows = ds.load_run(d)
            self.assertEqual((rows[0]["choice"], rows[0]["diameter"], rows[0]["hint"]), ("head", 9.0, False))
            write(8)
            with self.assertRaisesRegex(SystemExit, "not a picture of this run"):
                ds.load_run(d)

    def test_dev_match_refused(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            _, report, _ = run("DEV_G2_NWS_SPIRIT_SD_RAIDERS", {1: ("tiled_only", [(7, "head", 9.0)])})
            (d / "DEV_G2_NWS_SPIRIT_SD_RAIDERS.mine.json").write_text(json.dumps(report))
            (d / "DEV_G2_NWS_SPIRIT_SD_RAIDERS.pictures.csv").write_text(
                "match_id,object,kind,frame,choice\nDEV_G2_NWS_SPIRIT_SD_RAIDERS,1,tiled_only,7,head\n")
            with self.assertRaises(Exception) as e:
                ds.main(["--run", str(d), "--out", str(d / "out")])
            self.assertFalse((d / "out" / "selection.json").exists(), e.exception)


if __name__ == "__main__":
    unittest.main()
