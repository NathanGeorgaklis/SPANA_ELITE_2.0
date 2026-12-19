"""Step 1b: the camera cuts of the whole file, by the EXISTING cut test and nothing else.

Runs `spana.tracking.camera.CameraMotionEstimator` (config/default.yaml `camera`) on every frame, read by
`spana.video.VideoSource`, with no person boxes: the cut test (HSV histogram distance of consecutive frames against
`camera.cut_hist_distance`) is taken before any box is used, so the CUT answers are the pipeline's own. No detection,
no tracking. Also keeps one small picture every `cut_pass.thumb_every_s` for the shot-kind rule (shot_kinds.py).

    python records/broadcast_ceiling_look_2026-12-19/cut_pass.py --video FILE
"""
import argparse
import json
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
from spana.records import CameraStatus  # noqa: E402
from spana.tracking.camera import CameraMotionEstimator  # noqa: E402
from spana.video import VideoSource  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--config", default=str(ROOT / "config" / "default.yaml"))
    a = ap.parse_args()
    look = yaml.safe_load((HERE / "look.yaml").read_text())
    out = Path(look["out_dir"]).expanduser() / "cuts"
    (out / "thumbs").mkdir(parents=True, exist_ok=True)
    cfg = load_config(a.config)
    video = VideoSource(a.video)
    m = video.meta
    cam = CameraMotionEstimator(cfg.camera, m.width, m.height, m.fps)
    cp = look["cut_pass"]
    tw = int(cp["thumb_width_px"])
    th = int(round(tw * m.height / m.width))
    next_thumb = 0.0
    codes = {s: i for i, s in enumerate(CameraStatus)}
    T, S, D, I, A = [], [], [], [], []
    t0 = time.time()
    for idx, t, frame in video.frames():
        o = cam.observe(frame, [])
        T.append(t)
        S.append(codes[o.status])
        D.append(o.hist_distance if o.hist_distance is not None else -1.0)
        I.append(o.inliers if o.inliers is not None else -1)
        A.append([v for row in o.affine for v in row])
        if t + 1e-9 >= next_thumb:
            cv2.imwrite(str(out / "thumbs" / f"{idx:06d}.jpg"), cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, int(cp["thumb_jpeg_quality"])])
            next_thumb += float(cp["thumb_every_s"])
        if idx % 5000 == 0:
            print(idx, round(time.time() - t0), flush=True)
    np.savez_compressed(out / "frames.npz", t=np.array(T), status=np.array(S, dtype=np.int8), hist=np.array(D, dtype=np.float32),
                        inliers=np.array(I, dtype=np.int32), affine=np.array(A, dtype=np.float32))
    (out / "meta.json").write_text(json.dumps({
        "video_sha256": m.sha256, "fps": m.fps, "width": m.width, "height": m.height, "frames_read": len(T),
        "frame_count_container": m.frame_count_reported, "status_codes": {s.value: i for s, i in codes.items()},
        "camera_config": {k: getattr(cfg.camera, k) for k in ("cut_hist_distance", "cut_hist_hue_bins", "cut_hist_sat_bins",
                                                              "analysis_width_px")},
        "seconds": round(time.time() - t0, 1)}, indent=1))
    print("done", len(T), flush=True)


if __name__ == "__main__":
    main()
