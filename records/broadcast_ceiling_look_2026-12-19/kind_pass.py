"""Step 1b, second reading of the whole file: per-frame numbers for the shot-kind rule (shot_kinds.py).

Per frame, on the picture scaled to camera.analysis_width_px: the share of grass pixels (ball_grass HSV range), the
height of the tallest thing standing on the grass (non-grass pixels inside spana.dataset.prefilter.grass_mask, pitch
lines opened away), as a share of the picture height, and a small hue x saturation histogram. No detection, no tracking.

    python records/broadcast_ceiling_look_2026-12-19/kind_pass.py --video FILE
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from spana.config import load_config  # noqa: E402
from spana.dataset.prefilter import grass_mask  # noqa: E402
from spana.video import VideoSource  # noqa: E402


def frame_numbers(small: np.ndarray, g, open_px: int, bins: int):
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, np.array(g.hsv_lower, np.uint8), np.array(g.hsv_upper, np.uint8)) > 0
    hull = grass_mask(small, g)
    on = (hull & ~green).astype(np.uint8)
    if open_px > 1:
        on = cv2.morphologyEx(on, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_px, open_px)))
    n, _, stats, _ = cv2.connectedComponentsWithStats(on, connectivity=8)
    tallest = float(stats[1:, cv2.CC_STAT_HEIGHT].max()) / small.shape[0] if n > 1 else 0.0
    hist = cv2.calcHist([hsv], [0, 1], None, [bins, bins], [0, 180, 0, 256]).ravel()
    return float(green.mean()), tallest, hist / max(hist.sum(), 1.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--config", default=str(ROOT / "config" / "default.yaml"))
    a = ap.parse_args()
    look = yaml.safe_load((HERE / "look.yaml").read_text())
    sk = look["shot_kinds"]
    out = Path(look["out_dir"]).expanduser() / "cuts"
    cfg = load_config(a.config)
    video = VideoSource(a.video)
    m = video.meta
    w = int(cfg.camera.analysis_width_px)
    size = (w, int(round(w * m.height / m.width)))
    open_px = int(round(sk["open_frac"] * size[1]))
    G, H, S = [], [], []
    t0 = time.time()
    for idx, _t, frame in video.frames():
        gshare, tallest, hist = frame_numbers(cv2.resize(frame, size, interpolation=cv2.INTER_AREA), cfg.ball_grass,
                                              open_px, int(sk["hist_bins"]))
        G.append(gshare)
        H.append(tallest)
        S.append(hist.astype(np.float16))
        if idx % 10000 == 0:
            print(idx, round(time.time() - t0), flush=True)
    np.savez_compressed(out / "kinds.npz", grass=np.array(G, dtype=np.float32), tallest=np.array(H, dtype=np.float32),
                        hist=np.array(S))
    print("done", len(G), flush=True)


if __name__ == "__main__":
    main()
