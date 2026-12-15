"""Contact sheets of the DEV episodes (looking at the one scoring run; nothing is tuned on them).

    python records/sam2_crowd_spike_2026-12-15/sheets.py EPISODES.json RESULTS.json SCORE.json VIDEO_DIR OUT_DIR
One image per episode: START (prompt boxes), middle, END (SAM 2 masks, the box each object chose, labelled player),
colour per object; title = verdict and per-object answers.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from tools.sam2_spike_plan import rle_decode

PAL = [(0, 0, 255), (255, 120, 0), (0, 220, 0), (0, 220, 255), (255, 0, 200), (255, 255, 0)]


def main(ep_p, res_p, score_p, video_dir, out):
    eps = {e["id"]: e for e in json.load(open(ep_p))["episodes"]}
    res = {r["id"]: r for r in json.load(open(res_p))["results"]}
    sc = {r["id"]: r for r in json.load(open(score_p))["episodes"]}
    Path(out).mkdir(parents=True, exist_ok=True)
    for i, ep in sorted(eps.items()):
        r, s = res[i], sc[i]
        cap = cv2.VideoCapture(str(Path(video_dir) / f"{ep['clip']}.mp4"))
        x0, y0, x1, y1 = ep["crop"]
        fs = sorted(int(k) for k in r["masks"])
        tiles = []
        for f in (fs[0], fs[len(fs) // 2], fs[-1]):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            _ok, img = cap.read()
            img = img.copy()
            for k, o in enumerate(ep["objects"]):
                c = PAL[k % len(PAL)]
                rle = r["masks"][str(f)].get(o["obj"])
                if rle is not None:
                    m = rle_decode(rle)
                    sub = img[y0:y1, x0:x1]
                    sub[m] = (0.5 * sub[m] + 0.5 * np.array(c)).astype(np.uint8)
                if f == fs[0]:
                    b = [int(v) for v in o["box"]]
                    cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), c, 2)
                    cv2.putText(img, o["player"], (b[0], b[1] - 4), 0, 0.6, c, 2)
                elif f == fs[-1]:
                    ch = s["check"][o["obj"]]["forward"]
                    if ch is not None:
                        b = [int(v) for v in ep["end_cands"][ch]]
                        cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), c, 2)
                        lab = ep["end_cand_player"].get(str(ch), "?")
                        cv2.putText(img, f"{lab}:{s['objects'][o['obj']]}", (b[0], b[1] - 4), 0, 0.6, c, 2)
            t = img[y0:y1, x0:x1]
            scale = 360 / t.shape[0]
            t = cv2.resize(t, (max(1, int(t.shape[1] * scale)), 360))
            cv2.putText(t, str(f), (5, 20), 0, 0.6, (255, 255, 255), 2)
            tiles.append(t)
        sheet = np.hstack(tiles)
        head = np.zeros((40, sheet.shape[1], 3), np.uint8)
        cv2.putText(head, f"{i} {ep['type']} {s['verdict']} {s['objects']}"[:110], (5, 28), 0, 0.55,
                    (255, 255, 255), 1)
        cv2.imwrite(str(Path(out) / f"{i}.jpg"), np.vstack([head, sheet]), [cv2.IMWRITE_JPEG_QUALITY, 80])


if __name__ == "__main__":
    main(*sys.argv[1:6])
