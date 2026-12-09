"""tools/target_highlight.py: a marker on TARGET frames only, plain footage on every other state, a trail that never
crosses a gap, a refusal below the coverage threshold, and nothing but marker / trail / watermark in the output.
Runs on the synthetic demo scene (tools/target_demo.py) with the real follower; no footage."""
from __future__ import annotations

import copy
import dataclasses
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import yaml

from spana.artifacts import ArtifactError
from spana.config import ConfigError, load_config, typed_from_dict
from spana.identity.follower import target_document
from spana.video import VideoSource
from tools.target_demo import ACTIONS, FPS, H, N_FRAMES, SELECTION, W, scene, tracks_artifact
import tools.target_highlight as th
from tools.target_highlight import (DEFAULT_CONFIG, HighlightConfig, Highlighter, REFUSED_EMPTY_WINDOW,
                                    REFUSED_LOW_COVERAGE, check_config, foot_point, summarize, window_frames)

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "config" / "default.yaml")
HCFG = th.load_config()
TRAIL_ON = None                                                   # set below: the default config with the trail on


def with_cfg(**sections) -> HighlightConfig:
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text())
    for k, v in sections.items():
        if isinstance(v, dict):
            raw[k].update(v)
        else:
            raw[k] = v
    return check_config(typed_from_dict(HighlightConfig, raw, "target_highlight"))


TRAIL_ON = with_cfg(trail={"enabled": True})


class Base(unittest.TestCase):
    def setUp(self):
        self.tracks = tracks_artifact()
        self.doc = target_document(self.tracks, SELECTION, CFG, ["test"], ACTIONS)
        self.answers = {f["frame"]: f for f in self.doc["frames"]}
        self.t = {f["frame"]: f["t"] for f in self.tracks["frames"]}

    def first(self, state: str) -> int:
        return next(f["frame"] for f in self.doc["frames"] if f["state"] == state)

    def changed(self, hl: Highlighter, f: int) -> np.ndarray:
        img = scene(f)
        return np.any(hl.draw(img, f, self.t[f]) != img, axis=2)


class MarkerOnlyOnTargetTest(Base):
    def test_every_state_occurs_in_the_scene(self):
        self.assertEqual({f["state"] for f in self.doc["frames"]}, {"TARGET", "CANDIDATE", "ABSTAIN", "LOST"})

    def test_plain_footage_on_every_non_target_frame(self):
        hl = Highlighter(self.doc, HCFG, W, H)
        seen = set()
        for f in range(N_FRAMES):
            a = self.answers.get(f)
            diff = self.changed(hl, f)
            if a is not None and a["state"] == "TARGET":
                self.assertTrue(diff.any(), f"no marker on TARGET frame {f}")
            else:
                seen.add("NO_ANSWER" if a is None else a["state"])
                self.assertFalse(diff.any(), f"frame {f} ({a and a['state']}) is not plain footage")
        self.assertEqual(seen, {"NO_ANSWER", "CANDIDATE", "ABSTAIN", "LOST"})

    def test_candidate_box_is_never_marked(self):
        f = self.first("CANDIDATE")
        self.assertIsNotNone(self.answers[f]["box"])              # an offer has a box, and still gets nothing
        self.assertFalse(self.changed(Highlighter(self.doc, HCFG, W, H), f).any())

    def test_a_non_target_answer_with_a_box_is_not_drawn(self):
        doc = copy.deepcopy(self.doc)
        f = self.first("TARGET")
        for fr in doc["frames"]:
            if fr["frame"] == f:
                fr["state"] = "ABSTAIN"                           # box left in place: state alone must decide
        self.assertFalse(self.changed(Highlighter(doc, HCFG, W, H), f).any())

    def test_marker_stays_at_the_target_feet(self):
        """Only pixels near the ring are touched: no panel, legend, timeline or text anywhere else."""
        hl = Highlighter(self.doc, with_cfg(marker={"shape": "ring"}, trail={"enabled": False}), W, H)
        for f in (fr["frame"] for fr in self.doc["frames"] if fr["state"] == "TARGET"):
            ys, xs = np.nonzero(self.changed(hl, f))
            b = self.answers[f]["box"]
            cx, cy = foot_point(b, HCFG.marker.offset_box_h)
            half = HCFG.marker.width_box_w * (b[2] - b[0]) / 2 + 6
            self.assertTrue(np.all(np.abs(xs - cx) <= half) and np.all(np.abs(ys - cy) <= half), f"frame {f}")

    def test_box_shape_is_the_default_and_frames_the_player(self):
        """Only a thin rectangle just outside the TARGET box is touched; the player inside it is not painted over."""
        self.assertEqual(HCFG.marker.shape, "box")
        hl = Highlighter(self.doc, with_cfg(trail={"enabled": False}), W, H)
        for f in (fr["frame"] for fr in self.doc["frames"] if fr["state"] == "TARGET"):
            ys, xs = np.nonzero(self.changed(hl, f))
            b = self.answers[f]["box"]
            bh = b[3] - b[1]
            pad = HCFG.marker.box_pad_box_h * bh
            thick = max(HCFG.marker.min_thickness_px, round(HCFG.marker.thickness_box_h * bh))
            out = pad + thick + 2
            self.assertTrue(xs.min() >= b[0] - out and xs.max() <= b[2] + out, f"frame {f}")
            self.assertTrue(ys.min() >= b[1] - out and ys.max() <= b[3] + out, f"frame {f}")
            inside = (xs > b[0] - pad + thick + 2) & (xs < b[2] + pad - thick - 2) & \
                     (ys > b[1] - pad + thick + 2) & (ys < b[3] + pad - thick - 2)
            self.assertFalse(inside.any(), f"frame {f}: pixels inside the box were changed")
            for edge in (abs(xs.min() - (b[0] - pad)), abs(xs.max() - (b[2] + pad)), abs(ys.min() - (b[1] - pad)),
                         abs(ys.max() - (b[3] + pad))):
                self.assertLessEqual(edge, thick + 2, f"frame {f}")

    def test_underline_shape(self):
        hl = Highlighter(self.doc, with_cfg(marker={"shape": "underline"}, trail={"enabled": False}), W, H)
        f = self.first("TARGET")
        ys, _ = np.nonzero(self.changed(hl, f))
        thick = max(HCFG.marker.min_thickness_px,
                    round(HCFG.marker.thickness_box_h * (self.answers[f]["box"][3] - self.answers[f]["box"][1])))
        self.assertLessEqual(ys.max() - ys.min(), thick + 2)


class TrailTest(Base):
    def test_trail_is_off_by_default(self):
        self.assertFalse(HCFG.trail.enabled)
        off = Highlighter(self.doc, with_cfg(trail={"enabled": False}), W, H)
        dflt = Highlighter(self.doc, HCFG, W, H)
        for f in self.runs()[0][:6]:
            np.testing.assert_array_equal(dflt.draw(scene(f), f, self.t[f]), off.draw(scene(f), f, self.t[f]))

    def runs(self):
        out, run = [], []
        for fr in self.doc["frames"]:
            if fr["state"] == "TARGET":
                run.append(fr["frame"])
            elif run:
                out.append(run)
                run = []
        return out + ([run] if run else [])

    def test_trail_grows_within_a_run_and_is_bounded(self):
        hl = Highlighter(self.doc, TRAIL_ON, W, H)
        run = self.runs()[0]
        for f in run:
            hl.draw(scene(f), f, self.t[f])
            self.assertTrue(all(self.t[f] - t <= HCFG.trail.length_s for t, _ in hl.trail))
        self.assertGreater(len(hl.trail), 2)
        self.assertLessEqual(len(hl.trail), HCFG.trail.length_s * FPS + 2)

    def test_trail_resets_after_a_gap(self):
        hl = Highlighter(self.doc, TRAIL_ON, W, H)
        runs = self.runs()
        self.assertGreater(len(runs), 1)
        for f in range(runs[1][0] + 1):
            hl.draw(scene(f), f, self.t[f])
            if f == runs[0][-1] + 1:
                self.assertEqual(hl.trail, [])                    # emptied on the first non-TARGET frame
        self.assertEqual(len(hl.trail), 1)                        # only the new run's first point
        gap_s = self.t[runs[1][0]] - self.t[runs[0][-1]]
        self.assertLess(gap_s, HCFG.trail.length_s, "the gap must be shorter than the trail to prove the reset")

    def test_first_frame_after_a_gap_draws_no_trail(self):
        on = Highlighter(self.doc, TRAIL_ON, W, H)
        off = Highlighter(self.doc, with_cfg(trail={"enabled": False}), W, H)
        runs = self.runs()
        for f in range(runs[1][0]):
            on.draw(scene(f), f, self.t[f])
        f = runs[1][0]
        np.testing.assert_array_equal(on.draw(scene(f), f, self.t[f]), off.draw(scene(f), f, self.t[f]))
        g = f + 1                                                 # ... and the second frame does
        self.assertTrue(np.any(on.draw(scene(g), g, self.t[g]) != off.draw(scene(g), g, self.t[g])))

    def test_trail_resets_when_the_answered_track_changes(self):
        doc = copy.deepcopy(self.doc)
        run = self.runs()[0]
        for fr in doc["frames"]:
            if fr["frame"] >= run[3]:
                fr["track_id"] = "OTHER"
        hl = Highlighter(doc, TRAIL_ON, W, H)
        for f in run[:4]:
            hl.draw(scene(f), f, self.t[f])
        self.assertEqual(len(hl.trail), 1)


class CoverageTest(Base):
    def test_summary_counts_hidden_frames_by_state(self):
        frames = window_frames(self.tracks, 0.0, 1e9)
        s = summarize(frames, self.answers, 0.0, 1e9, 0.01)
        states = [self.answers[f["frame"]]["state"] if f["frame"] in self.answers else "NO_ANSWER" for f in frames]
        self.assertEqual(s["target_frames"], states.count("TARGET"))
        self.assertEqual(s["marker_hidden"]["frames"], len(frames) - states.count("TARGET"))
        for st in ("CANDIDATE", "ABSTAIN", "LOST", "NO_ANSWER"):
            self.assertEqual(s["marker_hidden"]["by_state"][st]["frames"], states.count(st))
        self.assertNotIn("TARGET", s["marker_hidden"]["by_state"])
        self.assertAlmostEqual(s["target_coverage"], states.count("TARGET") / len(frames), places=5)
        self.assertTrue(s["rendered"])

    def test_refusal_below_threshold(self):
        frames = window_frames(self.tracks, 0.0, 1e9)
        cov = summarize(frames, self.answers, 0.0, 1e9, 0.01)["target_coverage"]
        s = summarize(frames, self.answers, 0.0, 1e9, min(1.0, cov + 0.01))
        self.assertFalse(s["rendered"])
        self.assertEqual(s["refusal"]["reason"], REFUSED_LOW_COVERAGE)
        self.assertTrue(summarize(frames, self.answers, 0.0, 1e9, cov)["rendered"])      # at the threshold: allowed

    def test_empty_window_refused(self):
        s = summarize(window_frames(self.tracks, 1e6, 2e6), self.answers, 1e6, 2e6, 0.5)
        self.assertEqual(s["refusal"]["reason"], REFUSED_EMPTY_WINDOW)

    def test_window_selects_by_time(self):
        fr = window_frames(self.tracks, 1.0, 2.0)
        self.assertTrue(fr and all(1.0 <= f["t"] <= 2.0 for f in fr))
        with self.assertRaises(SystemExit):
            window_frames(self.tracks, 2.0, 2.0)


class ConfigTest(unittest.TestCase):
    def test_no_debug_elements_in_the_config(self):
        """The config is a closed set (unknown keys are refused): marker, trail, watermark and the threshold."""
        self.assertEqual([f.name for f in dataclasses.fields(HighlightConfig)],
                         ["schema_version", "min_target_coverage", "marker", "trail", "watermark"])
        keys = json.dumps(dataclasses.asdict(HCFG)).lower()
        for word in ("hud", "legend", "timeline", "panel", "label", "text", "reason", "track_id", "debug", "caption",
                     "other_tracks", "boxes"):
            self.assertNotIn(word, keys)
        raw = yaml.safe_load(DEFAULT_CONFIG.read_text())
        raw["timeline"] = True
        with self.assertRaises(ConfigError):
            typed_from_dict(HighlightConfig, raw, "target_highlight")

    def test_tool_draws_no_text(self):
        src = Path(th.__file__).read_text()
        for call in ("putText", "getTextSize", "Renderer", "REASON_TEXT", "TARGET_LABEL"):
            self.assertNotIn(call, src)

    def test_bad_values_refused(self):
        for bad in ({"min_target_coverage": 0.0}, {"marker": {"shape": "circle"}}, {"marker": {"box_pad_box_h": -0.1}}, {"marker": {"colour_bgr": [1, 2]}},
                    {"watermark": {"position": "middle"}}, {"trail": {"length_s": 0.0}}, {"schema_version": "9"}):
            with self.assertRaises(ConfigError):
                with_cfg(**bad)


class WatermarkTest(Base):
    def test_watermark_in_its_corner_on_every_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            logo = np.zeros((40, 80, 4), np.uint8)
            logo[:, :, :3], logo[:, :40, 3] = 255, 255             # left half opaque, right half transparent
            path = str(Path(tmp) / "logo.png")
            cv2.imwrite(path, logo)
            hl = Highlighter(self.doc, with_cfg(watermark={"path": path, "position": "top_right"}), W, H)
            f = self.first("LOST")
            ys, xs = np.nonzero(self.changed(hl, f))
            ww, m = round(HCFG.watermark.width_frac * W), round(HCFG.watermark.margin_frac * H)
            self.assertGreaterEqual(xs.min(), W - m - ww)
            self.assertLess(xs.max(), W - m - ww // 2 + 2)        # the transparent half is untouched
            self.assertLess(ys.max(), m + ww)
        with self.assertRaises(SystemExit):
            Highlighter(self.doc, with_cfg(watermark={"path": "/nonexistent/logo.png"}), W, H)


@unittest.skipIf(shutil.which("ffmpeg") is None, "ffmpeg not installed")
class EndToEndTest(Base):
    """main() on a synthetic video file of the demo scene: a render with its sidecar, and a refusal without video."""

    def setUp(self):
        super().setUp()
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.video = str(d / "scene.mp4")
        th.encode((scene(f) for f in range(N_FRAMES)), self.video, FPS, W, H)
        src = VideoSource(self.video)
        self.tracks["video"]["sha256"] = src.meta.sha256
        times = {i: t for i, t, _ in src.frames()}
        self.assertEqual(len(times), N_FRAMES)
        doc = target_document(self.tracks, SELECTION, CFG, ["test"], ACTIONS)
        self.tp, self.gp = str(d / "tracks.json"), str(d / "target.json")
        Path(self.tp).write_text(json.dumps(self.tracks))
        Path(self.gp).write_text(json.dumps(doc))
        self.doc, self.d = doc, d

    def tearDown(self):
        self.tmp.cleanup()

    def run_main(self, start, end, name, cfg=None):
        out = str(self.d / name)
        args = ["--video", self.video, "--tracks", self.tp, "--target", self.gp, "--start", str(start), "--end",
                str(end), "--out", out]
        if cfg is not None:
            args += ["--config", cfg]
        return th.main(args), out

    def test_render_and_sidecar(self):
        run = [f for f in self.doc["frames"] if f["state"] == "TARGET"][:20]
        code, out = self.run_main(run[0]["t"], run[-1]["t"], "hl.mp4")
        self.assertEqual(code, 0)
        side = json.loads(Path(out + ".json").read_text())
        self.assertTrue(side["rendered"])
        self.assertEqual(side["window"]["frames"], side["target_frames"] + side["marker_hidden"]["frames"])
        self.assertGreaterEqual(side["target_coverage"], side["min_target_coverage"])
        self.assertEqual(sum(1 for _ in VideoSource(out).frames()), side["window"]["frames"])
        with self.assertRaises(ArtifactError):
            self.run_main(run[0]["t"], run[-1]["t"], "hl.mp4")    # never overwritten

    def test_refusal_writes_no_video_and_logs_why(self):
        lost = [f for f in self.doc["frames"] if f["state"] == "LOST"]
        with self.assertLogs("spana.target_highlight", level="WARNING") as logs:
            code, out = self.run_main(lost[0]["t"], lost[-1]["t"] if len(lost) > 1 else lost[0]["t"] + 0.2, "no.mp4")
        self.assertEqual(code, 2)
        self.assertFalse(Path(out).exists())
        side = json.loads(Path(out + ".json").read_text())
        self.assertFalse(side["rendered"])
        self.assertEqual(side["refusal"]["reason"], REFUSED_LOW_COVERAGE)
        self.assertIsNone(side["output"])
        self.assertIn(REFUSED_LOW_COVERAGE, logs.output[0])


if __name__ == "__main__":
    unittest.main()
