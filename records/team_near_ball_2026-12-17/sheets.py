"""Contact sheet of every new near-ball answer of candidates (b) and (c) on DEV (Part A): one crop per answer (the
person's box on the moment's frame, the ball marked), captioned with clip, frame, rank, the label's side, the answer
and right / wrong. Looking only.

    python records/team_near_ball_2026-12-17/sheets.py OUT_DIR SHEET_DIR
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from candidates import CLIPS, V  # noqa: E402
from near_ball import latest_ball  # noqa: E402
from spana.ball_labels import load_frozen as load_ball  # noqa: E402

TILE = 220


def frames(video: str, want):
    cap, out, f = cv2.VideoCapture(video), {}, 0
    want = set(want)
    while want - set(out):
        ok, img = cap.read()
        if not ok:
            break
        if f in want:
            out[f] = img
        f += 1
    return out


def main(out: Path, sheet_dir: Path) -> None:
    sheet_dir.mkdir(parents=True, exist_ok=True)
    tracks = {}
    for variant, fn in (("b", "candidates.json"), ("c", "c_score.json")):
        rs = [r for r in json.loads((out / fn).read_text())["results"] if r.get("variant") == variant and r["answer"]]
        tiles = []
        for c, clip in CLIPS.items():
            mine = [r for r in rs if r["clip"] == c]
            if not mine:
                continue
            if c not in tracks:
                tracks[c] = json.loads((Path.home() / "spana-settle-fix/ov0.2_s0.5" / f"{c}.trk.json").read_text())
            _rec, balls = load_ball(latest_ball(clip))
            imgs = frames(str(V / f"{clip}.mp4"), [r["frame"] for r in mine])
            for r in mine:
                img = imgs[r["frame"]].copy()
                box = next(t["box"] for t in tracks[c]["frames"][r["frame"]]["tracks"] if t["track_id"] == r["track"])
                b = balls[r["frame"]].box
                x0, y0, x1, y1 = (int(v) for v in box)
                h = y1 - y0
                cx0, cy0 = max(0, x0 - h), max(0, y0 - h // 2)
                cx1, cy1 = min(img.shape[1], x1 + h), min(img.shape[0], y1 + h // 2)
                ok = r["right"]
                cv2.rectangle(img, (x0, y0), (x1, y1), (0, 200, 0) if ok else (0, 0, 255), 2)
                cv2.circle(img, (int((b[0] + b[2]) / 2), int((b[1] + b[3]) / 2)), 8, (0, 255, 255), 2)
                crop = img[cy0:cy1, cx0:cx1]
                crop = cv2.resize(crop, (TILE, int(TILE * crop.shape[0] / max(1, crop.shape[1]))))
                cap = np.zeros((40, TILE, 3), np.uint8)
                cv2.putText(cap, f"{c} f{r['frame']} {r['rank']}", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
                cv2.putText(cap, f"side {r['side']} -> {r['answer']} {'RIGHT' if ok else 'WRONG'}", (4, 33),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0) if ok else (0, 0, 255), 1)
                tiles.append(np.vstack([cap, crop]))
        if not tiles:
            continue
        hmax = max(t.shape[0] for t in tiles)
        tiles = [np.vstack([t, np.zeros((hmax - t.shape[0], TILE, 3), np.uint8)]) for t in tiles]
        per = 6
        tiles += [np.zeros((hmax, TILE, 3), np.uint8)] * (-len(tiles) % per)
        sheet = np.vstack([np.hstack(tiles[k:k + per]) for k in range(0, len(tiles), per)])
        cv2.imwrite(str(sheet_dir / f"dev_new_answers_{variant}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(variant, len(rs), "->", sheet_dir / f"dev_new_answers_{variant}.jpg")


if __name__ == "__main__":
    main(Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser())
