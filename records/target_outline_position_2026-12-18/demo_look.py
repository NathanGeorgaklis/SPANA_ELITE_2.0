"""Demo, LOOKING ONLY (no number fitted): his forward SAM 2 outline (yellow) drawn on the demo piece from the gap's
start, with the two later goalkeeper tracks' boxes (cyan) for the eye. Writes a half-size clip and a contact sheet.

    python demo_look.py LOOK.json VIDEO TRACKS.json OUT.mp4 SHEET.jpg TRACK [TRACK ...]
"""
import json
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np

LOOK, VIDEO, TRACKS, OUT, SHEET = sys.argv[1:6]
SHOW = set(sys.argv[6:])
meta = json.loads(Path(LOOK).expanduser().read_text())
n, h, w = meta["shape"]
raw = np.frombuffer(zlib.decompress(Path(LOOK).expanduser().with_suffix(".fwd").read_bytes()), np.uint8)
masks = np.unpackbits(raw)[:n * h * w].reshape(n, h, w).astype(bool)
frames = meta["job"]["frames"]
tr = {f["frame"]: {t["track_id"]: t for t in f["tracks"]} for f in json.loads(Path(TRACKS).expanduser().read_text())["frames"]
      if frames[0] <= f["frame"] <= frames[-1]}
cap = cv2.VideoCapture(str(Path(VIDEO).expanduser()))
cap.set(cv2.CAP_PROP_POS_FRAMES, frames[0])
vw = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w // 2, h // 2))
pos = {f: i for i, f in enumerate(frames)}
tiles, log = [], []
for f in range(frames[0], frames[-1] + 1):
    ok, img = cap.read()
    if f not in pos:
        continue
    m = masks[pos[f]]
    area = int(m.sum())
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cs, -1, (0, 255, 255), 2)
    held = None
    for tid in SHOW:
        t = tr[f].get(tid)
        if t is not None and t["source"] == "OBSERVED":
            b = [int(v) for v in t["box"]]
            cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), (255, 255, 0), 1)
            inside = int(m[max(b[1], 0):b[3], max(b[0], 0):b[2]].sum())
            held = (tid, round(inside / area, 3) if area else 0.0)
    log.append({"frame": f, "area": area, "keeper_track": held})
    cv2.putText(img, f"frame {f}  {f / 60.0:6.1f} s  outline {'yes' if area else 'NONE'}   DEMO, looking only", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    vw.write(cv2.resize(img, (w // 2, h // 2)))
    if pos[f] % 40 == 0:
        ys, xs = np.nonzero(m)
        if len(ys):
            cx, cy = int(xs.mean()), int(ys.mean())
        elif held is not None or any(t in tr[f] for t in SHOW):
            b = next(tr[f][t]["box"] for t in SHOW if t in tr[f])
            cx, cy = int((b[0] + b[2]) / 2), int((b[1] + b[3]) / 2)
        else:
            cx, cy = w // 2, h // 2
        x0, y0 = min(max(cx - 240, 0), w - 480), min(max(cy - 200, 0), h - 400)
        t = img[y0:y0 + 400, x0:x0 + 480].copy()
        cv2.putText(t, f"{f}{'' if area else ' NONE'}", (8, 390), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        tiles.append(t)
vw.release()
rows = [np.hstack(tiles[i:i + 5] + [np.zeros_like(tiles[0])] * (5 - len(tiles[i:i + 5]))) for i in range(0, len(tiles), 5)]
cv2.imwrite(SHEET, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
Path(OUT).with_suffix(".json").write_text(json.dumps(log))
runs, cur = [], None
for r in log:
    k = (r["area"] > 0, r["keeper_track"][0] if r["keeper_track"] else None, (r["keeper_track"][1] >= 0.5) if r["keeper_track"] else None)
    if cur is None or cur[0] != k:
        cur = [k, r["frame"], r["frame"]]
        runs.append(cur)
    cur[2] = r["frame"]
for k, a, b in runs:
    print(a, b, "outline" if k[0] else "NO outline", "| keeper track", k[1], "| most of the outline in its box:", k[2])
