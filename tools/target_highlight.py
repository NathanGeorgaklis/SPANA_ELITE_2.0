"""Target highlight render: a clean video of ONE followed player over a time window. For people (showcase use), not
an input to any layer, and not clip generation: no events, labels or outcomes.

    python -m tools.target_highlight --video V --tracks TRK.json --target TARGET.json --start S --end E \
        --out HIGHLIGHT.mp4 [--config config/target_highlight.yaml]

What is drawn (style in config/target_highlight.yaml):
  TARGET frames                   a box around the player (or a ring at the feet, or an underline) and a short
                                  trail of the previous TARGET foot points of the same unbroken run
  CANDIDATE / ABSTAIN / LOST      nothing: plain footage (also on analysed frames before the selection)
  watermark (optional)            a corner image on every frame
Nothing else is ever drawn: no panel, legend, timeline, other tracks, ids, reasons or text.

Fail closed: when the share of TARGET frames in the window is below `min_target_coverage` no video is written; the
sidecar (`<out>.json`, spana.target_highlight) records the refusal and its reason, and the exit code is 2.
The trail empties on any non-TARGET frame and when the answered track changes (a relink / re-selection may be
somewhere else in the picture). Only analysed frames (those of the tracks document) are rendered, at real-time rate.
"""
from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

import cv2
import numpy as np
import yaml

from spana.artifacts import (read_json, refuse_existing, sha256_doc, validate_target, validate_tracks,
                             write_json_atomic)
from spana.config import ConfigError, typed_from_dict
from spana.provenance import build_provenance
from tools.target_render import encode, playback_fps

log = logging.getLogger("spana.target_highlight")

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "target_highlight.yaml"
CONFIG_VERSION = "1.1.0"
SCHEMA, SCHEMA_VERSION = "spana.target_highlight", "1.0.0"
SHAPES = ("box", "ring", "underline")
POSITIONS = ("top_left", "top_right", "bottom_left", "bottom_right")
DRAWN_STATE = "TARGET"                                            # the only state a marker is ever drawn for
NO_ANSWER = "NO_ANSWER"                                           # analysed frame before the selection
REFUSED_LOW_COVERAGE, REFUSED_EMPTY_WINDOW = "TARGET_COVERAGE_BELOW_THRESHOLD", "NO_ANALYSED_FRAME_IN_WINDOW"


@dataclass(frozen=True)
class MarkerConfig:
    shape: str
    colour_bgr: Tuple[int, ...]
    opacity: float
    box_pad_box_h: float
    width_box_w: float
    ring_flatten: float
    thickness_box_h: float
    min_thickness_px: int
    offset_box_h: float


@dataclass(frozen=True)
class TrailConfig:
    enabled: bool
    length_s: float
    colour_bgr: Tuple[int, ...]
    opacity: float
    thickness_box_h: float
    min_thickness_px: int


@dataclass(frozen=True)
class WatermarkConfig:
    path: str
    position: str
    width_frac: float
    margin_frac: float
    opacity: float


@dataclass(frozen=True)
class HighlightConfig:
    schema_version: str
    min_target_coverage: float
    marker: MarkerConfig
    trail: TrailConfig
    watermark: WatermarkConfig


def _colour(c: Tuple[int, ...], where: str) -> None:
    if len(c) != 3 or any(not 0 <= v <= 255 for v in c):
        raise ConfigError(f"{where} must be three values in 0..255 (B, G, R)")


def check_config(cfg: HighlightConfig) -> HighlightConfig:
    if cfg.schema_version != CONFIG_VERSION:
        raise ConfigError(f"target_highlight schema_version {cfg.schema_version!r} != {CONFIG_VERSION!r}")
    if not 0 < cfg.min_target_coverage <= 1:
        raise ConfigError("target_highlight.min_target_coverage must be in (0, 1]")
    m, t, w = cfg.marker, cfg.trail, cfg.watermark
    if m.shape not in SHAPES:
        raise ConfigError(f"target_highlight.marker.shape must be one of {SHAPES}")
    _colour(m.colour_bgr, "target_highlight.marker.colour_bgr")
    _colour(t.colour_bgr, "target_highlight.trail.colour_bgr")
    for name, v in (("marker.opacity", m.opacity), ("trail.opacity", t.opacity), ("watermark.opacity", w.opacity)):
        if not 0 < v <= 1:
            raise ConfigError(f"target_highlight.{name} must be in (0, 1]")
    for name, v in (("marker.width_box_w", m.width_box_w), ("marker.ring_flatten", m.ring_flatten),
                    ("marker.thickness_box_h", m.thickness_box_h), ("trail.thickness_box_h", t.thickness_box_h),
                    ("trail.length_s", t.length_s), ("watermark.width_frac", w.width_frac)):
        if not v > 0:
            raise ConfigError(f"target_highlight.{name} must be > 0")
    if m.min_thickness_px < 1 or t.min_thickness_px < 1:
        raise ConfigError("target_highlight min_thickness_px must be >= 1")
    if m.offset_box_h < 0 or m.box_pad_box_h < 0 or w.margin_frac < 0 or w.width_frac > 1:
        raise ConfigError("target_highlight: offset_box_h / box_pad_box_h / margin_frac must be >= 0 and width_frac <= 1")
    if w.position not in POSITIONS:
        raise ConfigError(f"target_highlight.watermark.position must be one of {POSITIONS}")
    return cfg


def load_config(path=DEFAULT_CONFIG) -> HighlightConfig:
    return check_config(typed_from_dict(HighlightConfig, yaml.safe_load(Path(path).read_text()), "target_highlight"))


# ------------------------------------------------------------------------------------------------- window

def window_frames(tracks_doc: dict, start_s: float, end_s: float) -> List[dict]:
    """The analysed frames (tracks rows) with start_s <= t <= end_s."""
    if not end_s > start_s:
        raise SystemExit("refusing: --end must be after --start")
    return [fr for fr in tracks_doc["frames"] if start_s <= fr["t"] <= end_s]


def summarize(frames: List[dict], answers: Dict[int, dict], start_s: float, end_s: float,
              min_coverage: float) -> dict:
    """Window, TARGET coverage and the frames left plain, by state. `refusal` is None when the window may render."""
    hidden: Dict[str, List[int]] = {}
    shown = 0
    for fr in frames:
        a = answers.get(fr["frame"])
        if drawable(a):
            shown += 1
        else:
            hidden.setdefault(NO_ANSWER if a is None else a["state"], []).append(fr["frame"])
    n = len(frames)
    coverage = shown / n if n else 0.0
    refusal = None
    if n == 0:
        refusal = {"reason": REFUSED_EMPTY_WINDOW, "detail": "the tracks document has no frame in the window"}
    elif coverage < min_coverage:
        refusal = {"reason": REFUSED_LOW_COVERAGE,
                   "detail": f"TARGET on {shown} of {n} analysed frames ({coverage:.3f}) < {min_coverage}"}
    return {"window": {"start_s": start_s, "end_s": end_s, "frames": n,
                       "first_frame": frames[0]["frame"] if n else None,
                       "last_frame": frames[-1]["frame"] if n else None,
                       "first_t": frames[0]["t"] if n else None, "last_t": frames[-1]["t"] if n else None},
            "target_frames": shown, "target_coverage": round(coverage, 6),
            "min_target_coverage": min_coverage, "rendered": refusal is None, "refusal": refusal,
            "marker_hidden": {"frames": n - shown,
                              "by_state": {s: {"frames": len(v), "frame_list": v} for s, v in sorted(hidden.items())}}}


def drawable(a: Optional[dict]) -> bool:
    """A marker may be drawn only for a TARGET answer with a box (fail closed on anything else)."""
    return a is not None and a.get("state") == DRAWN_STATE and a.get("box") is not None


# ------------------------------------------------------------------------------------------------ drawing

def _blend(img: np.ndarray, layer: np.ndarray, alpha: np.ndarray) -> None:
    """img <- img x (1 - alpha) + layer x alpha, only where alpha > 0 (other pixels are not touched at all)."""
    ys, xs = np.nonzero(alpha)
    if len(ys) == 0:
        return
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    a = alpha[y0:y1, x0:x1, None]
    roi = img[y0:y1, x0:x1].astype(np.float32)
    mixed = roi * (1 - a) + layer[y0:y1, x0:x1].astype(np.float32) * a
    img[y0:y1, x0:x1] = np.where(a > 0, np.rint(mixed), roi).astype(np.uint8)


def foot_point(box, offset_box_h: float) -> Tuple[float, float]:
    return (box[0] + box[2]) / 2.0, box[3] + offset_box_h * (box[3] - box[1])


class Highlighter:
    """Draws frame by frame, in order. Keeps the trail of the current unbroken TARGET run only."""

    def __init__(self, target_doc: dict, cfg: HighlightConfig, width: int, height: int):
        self.answers = {fr["frame"]: fr for fr in target_doc["frames"]}
        self.cfg, self.w, self.h = cfg, width, height
        self.trail: List[Tuple[float, Tuple[float, float]]] = []   # (t, foot point) of the run, oldest first
        self.track: Optional[str] = None
        self.mark = self._load_watermark()

    def _load_watermark(self) -> Optional[Tuple[np.ndarray, np.ndarray, int, int]]:
        wc = self.cfg.watermark
        if not wc.path:
            return None
        src = cv2.imread(wc.path, cv2.IMREAD_UNCHANGED)
        if src is None:
            raise SystemExit(f"refusing: watermark {wc.path} cannot be read")
        if src.ndim == 2:
            src = cv2.cvtColor(src, cv2.COLOR_GRAY2BGR)
        ww = max(1, int(round(wc.width_frac * self.w)))
        wh = max(1, int(round(src.shape[0] * ww / src.shape[1])))
        m = int(round(wc.margin_frac * self.h))
        if ww + 2 * m > self.w or wh + 2 * m > self.h:
            raise SystemExit("refusing: the watermark does not fit in the frame")
        src = cv2.resize(src, (ww, wh), interpolation=cv2.INTER_AREA)
        alpha = (src[:, :, 3].astype(np.float32) / 255.0 if src.shape[2] == 4
                 else np.ones((wh, ww), np.float32)) * wc.opacity
        x = m if wc.position.endswith("left") else self.w - m - ww
        y = m if wc.position.startswith("top") else self.h - m - wh
        return src[:, :, :3], alpha, x, y

    def reset(self) -> None:
        self.trail, self.track = [], None

    def draw(self, img: np.ndarray, frame: int, t: float) -> np.ndarray:
        out = img.copy()
        a = self.answers.get(frame)
        if not drawable(a):
            self.reset()                                          # the trail never crosses a non-TARGET frame
        else:
            if a["track_id"] != self.track:                       # relink / re-selection: another track
                self.reset()
                self.track = a["track_id"]
            mc, tc = self.cfg.marker, self.cfg.trail
            box = a["box"]
            bw, bh = box[2] - box[0], box[3] - box[1]
            foot = foot_point(box, mc.offset_box_h)
            self.trail = [(pt, p) for pt, p in self.trail if t - pt <= tc.length_s]
            if tc.enabled and self.trail:
                self._draw_trail(out, self.trail + [(t, foot)], t, bh)
            self._draw_marker(out, box, foot, bw, bh)
            self.trail.append((t, foot))
        if self.mark is not None:
            bgr, alpha, x, y = self.mark
            layer, full = np.zeros_like(out), np.zeros(out.shape[:2], np.float32)
            layer[y:y + bgr.shape[0], x:x + bgr.shape[1]] = bgr
            full[y:y + bgr.shape[0], x:x + bgr.shape[1]] = alpha
            _blend(out, layer, full)
        return out

    def _draw_marker(self, out: np.ndarray, box, foot, bw: float, bh: float) -> None:
        mc = self.cfg.marker
        thick = max(mc.min_thickness_px, int(round(mc.thickness_box_h * bh)))
        mask = np.zeros(out.shape[:2], np.uint8)
        c = (int(round(foot[0])), int(round(foot[1])))
        half = max(1, int(round(mc.width_box_w * bw / 2)))
        if mc.shape == "box":
            pad = mc.box_pad_box_h * bh
            cv2.rectangle(mask, (int(round(box[0] - pad)), int(round(box[1] - pad))),
                          (int(round(box[2] + pad)), int(round(box[3] + pad))), 255, thick, cv2.LINE_AA)
        elif mc.shape == "ring":
            cv2.ellipse(mask, c, (half, max(1, int(round(half * mc.ring_flatten)))), 0, 0, 360, 255, thick,
                        cv2.LINE_AA)
        else:
            cv2.line(mask, (c[0] - half, c[1]), (c[0] + half, c[1]), 255, thick, cv2.LINE_AA)
        layer = np.empty_like(out)
        layer[:] = mc.colour_bgr
        _blend(out, layer, mask.astype(np.float32) / 255.0 * mc.opacity)

    def _draw_trail(self, out: np.ndarray, pts, t: float, bh: float) -> None:
        tc = self.cfg.trail
        thick = max(tc.min_thickness_px, int(round(tc.thickness_box_h * bh)))
        alpha = np.zeros(out.shape[:2], np.float32)
        for (ta, pa), (tb, pb) in zip(pts, pts[1:]):
            seg = np.zeros(out.shape[:2], np.uint8)
            cv2.line(seg, (int(round(pa[0])), int(round(pa[1]))), (int(round(pb[0])), int(round(pb[1]))), 255,
                     thick, cv2.LINE_AA)
            fade = max(0.0, 1.0 - (t - tb) / tc.length_s)         # newest segment strongest
            alpha = np.maximum(alpha, seg.astype(np.float32) / 255.0 * tc.opacity * fade)
        layer = np.empty_like(out)
        layer[:] = tc.colour_bgr
        _blend(out, layer, alpha)


def rendered_frames(video_frames: Iterable[Tuple[int, float, np.ndarray]], frames: List[dict],
                    hl: Highlighter) -> Iterator[np.ndarray]:
    """The window's analysed frames, drawn in order. Times are the tracks document's (the answers' own clock)."""
    t_of = {fr["frame"]: fr["t"] for fr in frames}
    for i, _, img in video_frames:
        if i in t_of:
            yield hl.draw(img, i, t_of[i])


# ---------------------------------------------------------------------------------------------------- main

def sidecar_path(out: str) -> str:
    return out + ".json"


def main(argv=None) -> int:
    from spana.video import VideoSource
    logging.basicConfig(level=logging.INFO, format="%(name)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    for k in ("video", "tracks", "target", "out"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--start", type=float, required=True, help="window start, seconds of video time")
    p.add_argument("--end", type=float, required=True, help="window end, seconds of video time")
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    a = p.parse_args(argv)
    side = sidecar_path(a.out)
    refuse_existing(a.out, side)
    cfg = load_config(a.config)
    tdoc, gdoc = read_json(a.tracks), read_json(a.target)
    validate_tracks(tdoc)
    validate_target(gdoc, tdoc)
    frames = window_frames(tdoc, a.start, a.end)
    answers = {fr["frame"]: fr for fr in gdoc["frames"]}
    cfg_doc = asdict(cfg)
    doc = {"schema": SCHEMA, "schema_version": SCHEMA_VERSION,
           "provenance": build_provenance(config_sha256=sha256_doc(cfg_doc), argv=sys.argv if argv is None else argv,
                                          inputs={"tracks": sha256_doc(tdoc), "target": sha256_doc(gdoc)}),
           "video": {"sha256": tdoc["video"]["sha256"]}, "tracks_sha256": gdoc["tracks_sha256"],
           "highlight_config": cfg_doc, "output": None,
           **summarize(frames, answers, a.start, a.end, cfg.min_target_coverage)}
    if doc["refusal"] is not None:
        log.warning("refusing to render: %s (%s)", doc["refusal"]["reason"], doc["refusal"]["detail"])
        write_json_atomic(side, doc)
        print(side)
        return 2
    video = VideoSource(a.video, expected_sha256=tdoc["video"]["sha256"])
    hl = Highlighter(gdoc, cfg, video.meta.width, video.meta.height)
    fps = playback_fps([fr["frame"] for fr in frames], video.meta.fps)
    encode(rendered_frames(video.frames(frames[0]["frame"], frames[-1]["frame"] + 1), frames, hl), a.out, fps,
           video.meta.width, video.meta.height)
    doc["output"] = {"file": Path(a.out).name, "fps": fps, "width": video.meta.width, "height": video.meta.height}
    write_json_atomic(side, doc)
    log.info("rendered %s: TARGET on %d of %d frames (%.3f)", a.out, doc["target_frames"], len(frames),
             doc["target_coverage"])
    print(a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
