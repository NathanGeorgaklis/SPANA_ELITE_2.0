"""Step 1d: one sheet per proposed piece: the crowd picture with the proposed target marked, a zoom on him, and
pictures spread over the piece. Single frames only. Everything comes from manifest.json.

    python records/broadcast_ceiling_look_2026-12-19/proposal_sheets.py --video FILE
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
INK = (0, 255, 255)


def grab(cap, frame: int) -> np.ndarray:
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, im = cap.read()
    if not ok:
        raise SystemExit(f"cannot read frame {frame}")
    return im


def clock(frame: int, fps: float) -> str:
    s = int(frame / fps)
    return f"{s // 60}:{s % 60:02d}"


def sheet(cap, p: dict, fps: float, strip: int) -> np.ndarray:
    im = grab(cap, p["crowd_frame"])
    x1, y1, x2, y2 = (int(v) for v in p["target"]["box"])
    h = y2 - y1
    zx1, zy1 = max(0, x1 - 2 * h), max(0, y1 - h)
    zx2, zy2 = min(im.shape[1], x2 + 2 * h), min(im.shape[0], y2 + h)
    zoom = im[zy1:zy2, zx1:zx2].copy()
    cv2.rectangle(im, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), INK, 3)
    cv2.rectangle(zoom, (x1 - zx1 - 3, y1 - zy1 - 3), (x2 - zx1 + 3, y2 - zy1 + 3), INK, 2)
    main = cv2.resize(im, (1280, 720), interpolation=cv2.INTER_AREA)
    k = 720 / zoom.shape[0]
    zoom = cv2.resize(zoom, (int(zoom.shape[1] * k), 720), interpolation=cv2.INTER_CUBIC)
    top = np.hstack([main, zoom])
    cv2.putText(top, f"{p['name']}  target marked at {clock(p['crowd_frame'], fps)} ({p['target']['role']})", (16, 40), 0, 1.0,
                (255, 255, 255), 2)
    w = top.shape[1] // strip
    th = int(w * 9 / 16)
    tiles = []
    for f in np.linspace(p["first_frame"], p["last_frame"], strip).round().astype(int):
        t = cv2.resize(grab(cap, int(f)), (w, th), interpolation=cv2.INTER_AREA)
        cv2.putText(t, clock(int(f), fps), (8, th - 10), 0, 0.7, INK, 2)
        tiles.append(t)
    row = np.hstack(tiles)
    row = cv2.copyMakeBorder(row, 0, 0, 0, top.shape[1] - row.shape[1], cv2.BORDER_CONSTANT)
    return np.vstack([top, row])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--strip", type=int, default=8)
    a = ap.parse_args()
    man = json.loads((HERE / "manifest.json").read_text())
    cap = cv2.VideoCapture(a.video)
    for p in man["pieces"]:
        out = HERE / "sheets" / f"{p['name']}_proposal.jpg"
        cv2.imwrite(str(out), sheet(cap, p, float(man["video"]["fps"]), a.strip), [cv2.IMWRITE_JPEG_QUALITY, 82])
        print(out)


if __name__ == "__main__":
    main()
