"""tools.local_model_record: a record for another training of the same architecture, and local-vs-hosted agreement.
The model is the tiny constant ONNX graph of tests/test_rfdetr_local.py, run by the real ONNX runner."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from spana.dataset.config import load_dataset_config
from spana.detection.rfdetr_local import LocalModelError, LocalModelRecord
from tests.test_rfdetr_local import BOXES, LOGITS, OUTPUTS, tiny_onnx, write_record
from tools import local_model_record as lmr

REPO = Path(__file__).resolve().parents[1]
DCFG = load_dataset_config(REPO / "config" / "roboflow.yaml")
W, H = 320, 180
# what the tiny model answers on a 320 x 180 frame (BOXES / LOGITS): a player 0.9 (also a referee 0.3 in the same
# place), a ball 0.8, a player 0.05
PLAYER = [150.0, 64.8, 170.0, 115.2]
BALL = [60.8, 146.43, 67.2, 152.37]


def new_files(d: Path, tag: bytes = b"v2") -> tuple:
    (d / "new").mkdir(exist_ok=True)
    logits = LOGITS.copy()
    logits[0, 3, 3] = -19.0                                        # another graph, so another sha256
    tiny_onnx(d / "new" / "m.onnx", 32, BOXES, logits)
    (d / "new" / "w.pt").write_bytes(b"weights " + tag)
    return d / "new" / "w.pt", d / "new" / "m.onnx"


def like_record(d: Path) -> Path:
    tiny_onnx(d / "m.onnx", 32, BOXES, LOGITS)
    return write_record(d, d / "m.onnx", 32)


def write_args(d: Path, like: Path, w: Path, o: Path, **over) -> dict:
    return {"like": like, "out": d / "new.json", "weights": w, "onnx": o, "name": "tiny 2", "source": "test:t2",
            "version": "t2", "validation": "see the agreement report", **over}


class Write(unittest.TestCase):
    def test_record_from_files(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            like = like_record(d)
            w, o = new_files(d)
            data = lmr.write_record(**write_args(d, like, w, o))
            rec = LocalModelRecord.load(d / "new.json")            # the backend accepts it and finds the files
            self.assertEqual(rec.file("onnx").resolve(), o.resolve())
            self.assertEqual(rec.file("weights").resolve(), w.resolve())
            self.assertEqual(data["weights_sha256"], hashlib.sha256(w.read_bytes()).hexdigest())
            self.assertEqual(data["onnx_sha256"], hashlib.sha256(o.read_bytes()).hexdigest())
            self.assertEqual((data["weights_path"], data["onnx_path"]), ("new/w.pt", "new/m.onnx"))
            base = json.loads(like.read_text())
            for k in ("licence", "variant", "num_classes", "resolution", "output_classes"):
                self.assertEqual(data[k], base[k])
            self.assertEqual((data["name"], data["source"], data["version"]), ("tiny 2", "test:t2", "t2"))

    def test_output_order_can_be_stated(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            like = like_record(d)
            w, o = new_files(d)
            base = json.loads(like.read_text())["output_classes"]
            moved = base[1:] + base[:1]                            # the same classes, another output order
            data = lmr.write_record(**write_args(d, like, w, o, output_classes=moved))
            self.assertEqual(data["output_classes"], moved)
            self.assertEqual(list(LocalModelRecord.load(d / "new.json").output_classes), moved)
            with self.assertRaises(LocalModelError):               # another class list is refused
                lmr.write_record(**write_args(d, like, w, o, out=d / "x.json", output_classes=moved[:-1] + ["zz"]))

    def test_refusals(self):
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as other:
            d = Path(td)
            like = like_record(d)
            w, o = new_files(d)
            with self.assertRaisesRegex(LocalModelError, "that model's files"):       # the old model's own files
                lmr.write_record(**write_args(d, like, d / "w.pt", d / "m.onnx"))
            with self.assertRaisesRegex(LocalModelError, "onnx: same sha256"):         # new weights, old export
                lmr.write_record(**write_args(d, like, w, d / "m.onnx"))
            with self.assertRaisesRegex(LocalModelError, "names another model"):
                lmr.write_record(**write_args(d, like, w, o, version="t1"))
            with self.assertRaisesRegex(LocalModelError, "--validation must not be empty"):
                lmr.write_record(**write_args(d, like, w, o, validation=" "))
            with self.assertRaisesRegex(LocalModelError, "not found"):
                lmr.write_record(**write_args(d, like, d / "new" / "absent.pt", o))
            far = Path(other) / "w.pt"
            far.write_bytes(b"elsewhere")
            with self.assertRaisesRegex(LocalModelError, "must lie under"):
                lmr.write_record(**write_args(d, like, far, o))
            self.assertFalse((d / "new.json").exists())                                # nothing written by a refusal
            lmr.write_record(**write_args(d, like, w, o))
            with self.assertRaisesRegex(LocalModelError, "never overwritten"):
                lmr.write_record(**write_args(d, like, w, o))

    def test_cli_exit_codes(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            like = like_record(d)
            w, o = new_files(d)
            argv = ["write", "--like", str(like), "--out", str(d / "new.json"), "--weights", str(w), "--onnx", str(o),
                    "--name", "tiny 2", "--source", "test:t2", "--version", "t2", "--validation", "report"]
            self.assertEqual(lmr.main(argv), 0)
            self.assertEqual(lmr.main(argv), 3)


def pred(cls, box, score):
    return {"class": cls, "box": box, "score": score}


class Agreement(unittest.TestCase):
    def test_counts_both_ways(self):
        hosted = [{"name": "a", "pred": [pred("player", [0, 0, 10, 20], 0.9), pred("ball", [50, 50, 56, 56], 0.6),
                                         pred("referee", [100, 0, 110, 20], 0.7), pred("player", [200, 0, 210, 20], 0.2)]}]
        local = [{"name": "a", "pred": [pred("player", [0, 0, 10, 18], 0.8),          # IoU 0.9 with the hosted player
                                        pred("ball", [70, 50, 76, 56], 0.9),          # a ball elsewhere
                                        pred("player", [100, 0, 110, 20], 0.7)]}]     # the referee, as a player
        r = lmr.agreement(hosted, local, DCFG.classes, 0.5, 0.5)
        h, l = r["hosted_found_by_local"], r["local_found_by_hosted"]
        self.assertEqual((h["boxes"], h["matched"], h["share"]), (3, 1, 0.3333))       # the 0.2 player is not asked for
        self.assertEqual(h["by_class"]["player"], {"boxes": 1, "matched": 1})
        self.assertEqual(h["by_class"]["ball"], {"boxes": 1, "matched": 0})
        self.assertEqual(h["by_class"]["referee"], {"boxes": 1, "matched": 0})         # class must agree
        self.assertEqual((h["median_iou"], h["median_score_difference"]), (0.9, 0.1))
        self.assertEqual((l["boxes"], l["matched"]), (3, 1))

    def test_low_score_partner_counts(self):
        """A hosted box at 0.51 whose local twin scores 0.49 is the same detection, not a disagreement."""
        hosted = [{"name": "a", "pred": [pred("ball", [50, 50, 56, 56], 0.51)]}]
        local = [{"name": "a", "pred": [pred("ball", [50, 50, 56, 56], 0.49)]}]
        r = lmr.agreement(hosted, local, DCFG.classes, 0.5, 0.5)
        self.assertEqual(r["hosted_found_by_local"]["matched"], 1)
        self.assertEqual(r["local_found_by_hosted"]["boxes"], 0)


class AgreeCli(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.d = d = Path(self._td.name)
        tiny_onnx(d / "m.onnx", 32, BOXES, LOGITS)
        self.rec = write_record(d, d / "m.onnx", 32)                                  # version "t1"
        (d / "cache").mkdir()
        for i in ("id1", "id2", "id3"):
            cv2.imwrite(str(d / "cache" / f"{i}.jpg"), np.zeros((H, W, 3), np.uint8))
        frames = [{"name": f"{i}.jpg", "id": i, "gt": [],
                   "pred": [pred("player", PLAYER, 0.9), pred("ball", BALL, 0.8)]} for i in ("id1", "id2", "id3")]
        frames[2]["pred"].append(pred("goalkeeper", [10, 10, 30, 60], 0.9))           # hosted only
        self.doc = {"request": {"model_id": "ws/t1", "request_confidence": 0.1}, "frames": frames}
        self.pred = d / "predictions.json"
        self.pred.write_text(json.dumps(self.doc))

    def tearDown(self):
        self._td.cleanup()

    def argv(self, *extra, out="agree.json"):
        return ["agree", "--model-record", str(self.rec), "--pred", str(self.pred), "--runtime", "onnx", "--device",
                "cpu", "--image-cache", str(self.d / "cache"), "--out", str(self.d / out), *extra]

    def test_report(self):
        self.assertEqual(lmr.main(self.argv()), 0)
        doc = json.loads((self.d / "agree.json").read_text())
        h = doc["result"]["hosted_found_by_local"]
        self.assertEqual((doc["result"]["frames"], h["boxes"], h["matched"]), (3, 7, 6))
        self.assertEqual(h["by_class"]["goalkeeper"], {"boxes": 1, "matched": 0})
        self.assertGreater(h["median_iou"], 0.99)
        self.assertEqual(doc["result"]["local_found_by_hosted"]["share"], 1.0)
        self.assertEqual(doc["model_record"]["version"], "t1")
        self.assertEqual(doc["local"]["confidence"], 0.1)                              # asked as low as the hosted run
        self.assertEqual((doc["result"]["confidence"], doc["result"]["match_iou"]),
                         (DCFG.detector.confidence, DCFG.detector_eval.match_iou))
        self.assertEqual(lmr.main(self.argv()), 3)                                     # never overwritten

    def test_limit(self):
        self.assertEqual(lmr.main(self.argv("--limit", "2")), 0)
        doc = json.loads((self.d / "agree.json").read_text())
        self.assertEqual((doc["result"]["frames"], doc["frames_of"]), (2, 3))

    def test_other_model_refused(self):
        self.doc["request"]["model_id"] = "ws/t0"
        self.pred.write_text(json.dumps(self.doc))
        self.assertEqual(lmr.main(self.argv()), 3)
        self.assertFalse((self.d / "agree.json").exists())

    def test_missing_image_refused(self):
        (self.d / "cache" / "id2.jpg").unlink()
        self.assertEqual(lmr.main(self.argv()), 3)
        self.assertFalse((self.d / "agree.json").exists())

    def test_request_above_operating_point_refused(self):
        self.doc["request"]["request_confidence"] = DCFG.detector.confidence + 0.1
        self.pred.write_text(json.dumps(self.doc))
        self.assertEqual(lmr.main(self.argv()), 3)


if __name__ == "__main__":
    unittest.main()
