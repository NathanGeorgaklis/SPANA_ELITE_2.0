"""tools.label_prefill: a players label pack pre-filled from a tracks document (evaluation, 2026-12-15).

Generic synthetic documents only. Every guard has a test that fails when the guard is removed.
"""
from __future__ import annotations

import copy
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools.label_prefill import build_prefill, check_list, check_markdown

ROOT = Path(__file__).resolve().parents[1]
SHA = "ab" * 32


def _manifest(frames=(0, 12, 24, 36), windows=None):
    m = {"schema": "spana.label_pack", "schema_version": "1.0.0", "split": "DEV", "kind": "players",
         "clip": {"name": "piece", "sha256": SHA, "fps": 60.0, "width": 1920, "height": 1080}, "frame_step": 12,
         "frames": [{"index": f, "time_s": f / 60, "file": f"frames/{f:06d}.jpg"} for f in frames]}
    if windows:
        m["windows"] = windows
    return m


def _row(tid, box, source="OBSERVED", identity="CERTAIN", rivals=(), preds=()):
    return {"track_id": tid, "box": list(box), "source": source, "identity": identity,
            "identity_rivals": list(rivals), "possible_predecessors": list(preds)}


def _tracks():
    frames = []
    for f in range(0, 37):
        rows = [_row("T000001", (10, 10, 50, 110))]
        if f < 20:
            rows.append(_row("T000002", (200, 10, 240, 110)))
        else:
            rows.append(_row("T000003", (205, 10, 245, 110), preds=("T000002", "T000001")))
        if f == 24:
            rows.append(_row("T000004", (400, 10, 440, 110), source="PREDICTED"))
        if f >= 30:
            rows[0] = _row("T000001", (10, 10, 50, 110), identity="IDENTITY_UNCERTAIN", rivals=("T000003",))
        frames.append({"frame": f, "tracks": rows})
    return {"schema": "spana.tracks", "schema_version": "2.4.0", "video": {"sha256": SHA},
            "provenance": {"config_sha256": "cd" * 32}, "frames": frames, "tracklets": []}


class Prefill(unittest.TestCase):
    def test_boxes_ids_and_nothing_done(self):
        s = build_prefill(_manifest(), _tracks())
        self.assertEqual((s["schema"], s["schema_version"]), ("spana.labels_progress", "1.0.0"))
        self.assertEqual(s["done"], {})                       # the labeller checks and marks every frame
        self.assertFalse(s["frozen"])
        self.assertEqual(s["annotator"], "")
        self.assertEqual(sorted(s["boxes"]), ["0", "12", "24", "36"])
        # one label ID per track id, in order of first appearance; the same track keeps its ID
        self.assertEqual(s["prefill"]["label_ids"], {"1": "T000001", "2": "T000002", "3": "T000003"})
        self.assertEqual([b["id"] for b in s["boxes"]["0"]], [1, 2])
        self.assertEqual([b["id"] for b in s["boxes"]["36"]], [1, 3])
        self.assertEqual((s["ids"], s["next_id"]), ([1, 2, 3], 4))
        b = s["boxes"]["0"][0]
        self.assertEqual(b, {"id": 1, "x1": 10.0, "y1": 10.0, "x2": 50.0, "y2": 110.0, "occluded": False,
                             "ignore": False})

    def test_only_observed_rows(self):
        s = build_prefill(_manifest(), _tracks())
        self.assertNotIn("T000004", s["prefill"]["label_ids"].values())     # PREDICTED on frame 24
        self.assertEqual(len(s["boxes"]["24"]), 2)

    def test_refuses_a_pack_that_is_not_dev(self):
        m = _manifest()
        m["split"] = "EVAL"
        with self.assertRaises(SystemExit):
            build_prefill(m, _tracks())

    def test_refuses_a_ball_pack(self):
        m = _manifest()
        m["kind"] = "ball"
        with self.assertRaises(SystemExit):
            build_prefill(m, _tracks())

    def test_refuses_tracks_of_another_video(self):
        t = _tracks()
        t["video"]["sha256"] = "ef" * 32
        with self.assertRaises(SystemExit):
            build_prefill(_manifest(), t)

    def test_check_list_names_starts_swaps_and_ends(self):
        m, t = _manifest(), _tracks()
        s = build_prefill(m, t)
        items = check_list(m, t, s)
        self.assertIn((20, "ID 3 starts (could be ID 2 or ID 1)"), items)
        self.assertIn((20, "ID 2 ends"), items)
        self.assertIn((30, "ID 1 may have swapped with ID 3"), items)
        self.assertFalse([x for x in items if x[0] == 0])     # the window's first frame is not a start
        md = check_markdown(m, items)
        self.assertIn("- packed frame 3 of 4 (video frame 24): ID 3 starts (could be ID 2 or ID 1); ID 2 ends", md)

    def test_tracks_never_packed_are_counted_not_named(self):
        m, t = _manifest(frames=(0, 24, 36)), _tracks()
        for fr in t["frames"]:
            if fr["frame"] == 20:
                fr["tracks"][1]["possible_predecessors"] = ["T000002", "T000009"]
        s = build_prefill(m, t)
        self.assertIn((20, "ID 3 starts (could be ID 2 or 1 track(s) not on any packed frame)"), check_list(m, t, s))

    def test_check_list_stays_inside_the_windows(self):
        m, t = _manifest(frames=(0, 12), windows=[[0, 13]]), _tracks()
        s = build_prefill(m, t)
        self.assertEqual(check_list(m, t, s), [])            # the start at 20 and the swap at 30 are outside

    def test_the_labeller_accepts_the_state(self):
        """The progress file passes the labeller's own load test (schema and clip sha256) and its export check
        once frames are marked done: no ID twice on a frame, no empty box."""
        s = build_prefill(_manifest(), _tracks())
        self.assertEqual(s["clip"]["sha256"], SHA)
        for f, bs in s["boxes"].items():
            self.assertEqual(len({b["id"] for b in bs}), len(bs))
            self.assertTrue(all(b["x2"] > b["x1"] and b["y2"] > b["y1"] for b in bs))
        html = (ROOT / "tools/labeller.html").read_text()
        self.assertIn('PROGRESS_SCHEMA = "spana.labels_progress", PROGRESS_VERSION = "1.0.0"', html)

    def test_cli_refuses_to_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "pack").mkdir()
            (d / "pack/manifest.json").write_text(json.dumps(_manifest()))
            t = _tracks()
            (d / "t.json").write_text(json.dumps(t))
            (d / "out.json").write_text("{}")
            r = subprocess.run([sys.executable, "-m", "tools.label_prefill", "--pack", str(d / "pack"), "--tracks",
                                str(d / "t.json"), "--out", str(d / "out.json"), "--check", str(d / "c.md")],
                               cwd=ROOT, capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("refusing to overwrite", r.stderr)
            self.assertEqual((d / "out.json").read_text(), "{}")



def _node(script: str):
    node = shutil.which("node")
    html = (ROOT / "tools/labeller.html").read_text()
    a, b = html.index("// >>> renameForward"), html.index("// <<< renameForward")
    r = subprocess.run([node, "-e", html[a:b] + script], capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


@unittest.skipIf(shutil.which("node") is None, "node not available")
class RenameForward(unittest.TestCase):
    """tools/labeller.html '+ later frames': a pre-filled track that is a player already labelled gets that player's
    ID on this and every later frame, in one change."""

    BOXES = ('{"0": [{"id": 1}, {"id": 2}], "12": [{"id": 3}], "24": [{"id": 3}, {"id": 4}], '
             '"36": [{"id": 1}, {"id": 3}]}')

    def test_this_and_later_frames_only(self):
        out = _node(f"const B = {self.BOXES}; const r = renameForward(B, [0, 12, 24, 36], 1, 3, 2);"
                    "console.log(JSON.stringify([r, B]));")
        self.assertEqual(out[0], {"ok": True, "changed": 3})
        self.assertEqual([b["id"] for b in out[1]["0"]], [1, 2])       # earlier frames untouched
        self.assertEqual([b["id"] for b in out[1]["12"]], [2])
        self.assertEqual([b["id"] for b in out[1]["36"]], [1, 2])

    def test_earlier_frames_keep_the_old_id(self):
        out = _node('const B = {"0": [{"id": 3}], "12": [{"id": 3}]}; const r = renameForward(B, [0, 12], 1, 3, 2);'
                    "console.log(JSON.stringify([r, B]));")
        self.assertEqual(out[0], {"ok": True, "changed": 1})
        self.assertEqual((out[1]["0"][0]["id"], out[1]["12"][0]["id"]), (3, 2))

    def test_refused_as_a_whole_when_the_new_id_is_already_there(self):
        out = _node(f"const B = {self.BOXES}; const r = renameForward(B, [0, 12, 24, 36], 1, 3, 1);"
                    "console.log(JSON.stringify([r, B]));")
        self.assertEqual(out[0], {"ok": False, "frame": 36})
        self.assertEqual([b["id"] for b in out[1]["12"]], [3])          # nothing changed, not even frame 12

    def test_ignore_regions_are_not_renamed(self):
        out = _node('const B = {"0": [{"id": 5, "ignore": true}, {"id": 5}]}; const r = renameForward(B, [0], 0, 5, 7);'
                    "console.log(JSON.stringify([r, B]));")
        self.assertEqual(out[0], {"ok": True, "changed": 1})
        self.assertEqual([b["id"] for b in out[1]["0"]], [5, 7])

    def test_the_page_uses_it_only_when_ticked(self):
        html = (ROOT / "tools/labeller.html").read_text()
        self.assertIn('if ($("fwd").checked && v !== sel.id) {', html)
        self.assertIn('id="fwd" disabled', html)


if __name__ == "__main__":
    unittest.main()
