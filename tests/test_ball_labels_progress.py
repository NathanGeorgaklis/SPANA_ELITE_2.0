"""tools.ball_labels_progress: frozen ball labels -> a labeller progress file for the next version."""
from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from spana.ball_labels import BallLabelError, validate_record
from tests.test_ball_labels import fr, record
from tests.test_cli_e2e import write_video
from tests.test_labelling import _playwright
from tools import ball_labels_progress as blp
from tools.freeze_ball_labels import freeze
from tools.label_pack import make_pack

FRAMES = [fr(0, "VISIBLE", [10.5, 10, 16, 16.2], others=[[100, 50, 108, 58]]), fr(5, "HIDDEN", point=[40.5, 60.0]),
          fr(10, "OUT"), fr(15, "UNSURE")]
NOTES = [{"from_version": 1, "reason": "first correction", "at": "2026-11-23T00:00:00.000Z"}]


class Base(unittest.TestCase):
    def setUp(self):
        self.td = Path(tempfile.mkdtemp())
        self.video = self.td / "DEVCLIP.avi"
        write_video(self.video, 20, 25.0)
        self.pack = self.td / "pack"
        self.m = make_pack(str(self.video), "DEV", 0.2, str(self.pack), kind="ball")       # frames 0, 5, 10, 15
        self.rec = record(FRAMES, clip=self.m["clip"], label_version=2, version_notes=NOTES)
        (self.td / "rec.json").write_text(json.dumps(self.rec))
        self.dest = freeze(str(self.pack), str(self.td / "rec.json"), str(self.video), root=self.td / "repo")

    def tearDown(self):
        shutil.rmtree(self.td, ignore_errors=True)


class Progress(Base):
    def test_every_answer_as_the_next_version(self):
        doc = blp.progress(self.dest, " ball visible on 10 ", now="2026-12-03T00:00:00.000Z")
        self.assertEqual((doc["schema"], doc["schema_version"]), ("spana.ball_labels_progress", "1.0.0"))
        self.assertEqual((doc["label_version"], doc["frozen"], doc["annotator"]), (3, False, "QA"))
        self.assertEqual((doc["clip"], doc["frame_step"]), (self.m["clip"], 5))
        self.assertEqual(doc["version_notes"], NOTES + [{"from_version": 2, "reason": "ball visible on 10",
                                                         "at": "2026-12-03T00:00:00.000Z"}])
        self.assertEqual(doc["answers"]["0"], {"state": "VISIBLE", "box": {"x1": 10.5, "y1": 10, "x2": 16, "y2": 16.2},
                                               "point": None,
                                               "other_balls": [{"x1": 100, "y1": 50, "x2": 108, "y2": 58}]})
        self.assertEqual(doc["answers"]["5"], {"state": "HIDDEN", "box": None, "point": [40.5, 60.0],
                                               "other_balls": []})
        self.assertEqual({k: v["state"] for k, v in doc["answers"].items()},
                         {"0": "VISIBLE", "5": "HIDDEN", "10": "OUT", "15": "UNSURE"})

    def test_refusals_and_cli(self):
        with self.assertRaisesRegex(BallLabelError, "reason"):
            blp.progress(self.dest, "  ")
        out = self.td / "p.json"
        argv = ["--labels", str(self.dest), "--reason", "why", "--out", str(out)]
        self.assertEqual(blp.main(argv), 0)
        self.assertEqual(json.loads(out.read_text())["label_version"], 3)
        self.assertEqual(blp.main(argv), 3)                                     # never overwritten
        frozen_before = (self.dest / "ball_labels_frozen.json").read_bytes()
        (self.dest / "ball_labels_frozen.json").write_bytes(frozen_before + b" ")
        with self.assertRaisesRegex(BallLabelError, "changed after freezing"):
            blp.progress(self.dest, "why")


@unittest.skipIf(_playwright() is None or shutil.which("google-chrome") is None, "Playwright/Chrome not available")
class InTheLabeller(Base):
    def test_load_correct_one_frame_export_and_freeze(self):
        """The real page loads the file, shows v3 unfrozen with every answer, and its export of an untouched frame set
        equals the frozen frames; one corrected frame is the only difference; the export freezes as v3."""
        prog = self.td / "progress.json"
        self.assertEqual(blp.main(["--labels", str(self.dest), "--reason", "frame 10 was not OUT", "--out",
                                   str(prog)]), 0)
        frozen_bytes = (self.dest / "ball_labels_frozen.json").read_bytes()
        with _playwright()() as p:
            browser = p.chromium.launch(executable_path=shutil.which("google-chrome"), headless=True)
            page = browser.new_context(accept_downloads=True, viewport={"width": 1400, "height": 800}).new_page()
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto((self.pack / "index.html").resolve().as_uri())
            page.wait_for_function("window.SPANA_BALL_LABELLER !== undefined")
            page.set_input_files("#loadfile", str(prog))
            page.wait_for_function("window.SPANA_BALL_LABELLER.state.label_version === 3")
            self.assertIn("v3", page.locator("#clipname").inner_text())
            st = page.evaluate("window.SPANA_BALL_LABELLER.state")
            self.assertFalse(st["frozen"])
            got = page.evaluate("window.SPANA_BALL_LABELLER.records(window.SPANA_BALL_LABELLER.validate().frames)")
            self.assertEqual(got, self.rec["frames"])
            self.assertEqual(page.evaluate("window.SPANA_BALL_LABELLER.validate().problems"), [])
            page.evaluate("window.SPANA_BALL_LABELLER.go(2); window.SPANA_BALL_LABELLER.setBall(50, 50, 58, 58)")
            with page.expect_download() as dl:
                page.click("#export")
            exported = self.td / "export.json"
            dl.value.save_as(str(exported))
            browser.close()
        self.assertEqual(errors, [])
        rec = json.loads(exported.read_text())
        validate_record(rec)
        self.assertEqual((rec["label_version"], rec["annotator"]), (3, "QA"))
        self.assertEqual(rec["version_notes"][-1]["reason"], "frame 10 was not OUT")
        changed = [f["frame"] for f, g in zip(rec["frames"], self.rec["frames"]) if f != g]
        self.assertEqual(changed, [10])
        self.assertEqual(rec["frames"][2]["state"], "VISIBLE")
        dest3 = freeze(str(self.pack), str(exported), str(self.video), root=self.td / "repo")
        self.assertEqual(dest3.name, "v3")
        self.assertEqual((self.dest / "ball_labels_frozen.json").read_bytes(), frozen_bytes)   # v2 untouched


if __name__ == "__main__":
    unittest.main()
