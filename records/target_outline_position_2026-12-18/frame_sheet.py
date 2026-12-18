"""A sheet of one case: his forward outline (yellow) and backward outline (magenta) on chosen frames, with the labelled
boxes of him (green) and of one other player (red). Looking only.

    python frame_sheet.py MANIFEST CASES.json MASK_DIR VIDEO_DIR CLIP PLAYER S OTHER OUT.jpg FRAME [FRAME ...]
"""
import json
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.benchmark import load_frozen  # noqa: E402

MAN, CASES, MASKS, VID, CLIP, PID, S, OTHER, OUT = sys.argv[1:10]
FR = [int(x) for x in sys.argv[10:]]
c = next(x for x in json.loads(Path(CASES).expanduser().read_text())
         if x["clip"] == CLIP and x["player"] == PID and x["s"] == int(S) and x["kind"] == "today")
man = next(m for m in json.loads(Path(MAN).read_text())["dev"] if m["clip"] == CLIP)
_f, gt = load_frozen(ROOT / man["labels"])
meta = json.loads((Path(MASKS).expanduser() / f"{c['key']}.json").read_text())
n, K, h, w = meta["shape"]


def load(which, shape):
    raw = np.frombuffer(zlib.decompress((Path(MASKS).expanduser() / f"{c['key']}.{which}").read_bytes()), np.uint8)
    return np.unpackbits(raw)[:int(np.prod(shape))].reshape(shape).astype(bool)


fwd, bwd = load("fwd", (n, K, h, w)), load("bwd", (meta["last"] + 1, K, h, w))
x0, y0, x1, y1 = c["job"]["crop"]
pos = {f: i for i, f in enumerate(c["job"]["frames"])}
cap = cv2.VideoCapture(str(Path(VID).expanduser() / f"{Path(man['labels']).parent.name}.mp4"))
tiles = []
for f in FR:
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, img = cap.read()
    i = pos[f]
    ys, xs = np.nonzero(fwd[i, 0] | (bwd[i, 0] if i < len(bwd) else False))
    lab = gt.players.get(f, {})
    bx = [lab[q] for q in (PID, OTHER) if q in lab]
    ax0 = int(min([xs.min() + x0] + [b[0] for b in bx]) if len(xs) else bx[0][0]) - 40
    ay0 = int(min([ys.min() + y0] + [b[1] for b in bx]) if len(ys) else bx[0][1]) - 40
    ax1 = int(max([xs.max() + x0] + [b[2] for b in bx]) if len(xs) else bx[0][2]) + 40
    ay1 = int(max([ys.max() + y0] + [b[3] for b in bx]) if len(ys) else bx[0][3]) + 40
    ax0, ay0 = max(ax0, 0), max(ay0, 0)
    for m, col in ((fwd[i, 0], (0, 255, 255)), (bwd[i, 0] if i < len(bwd) else None, (255, 0, 255))):
        if m is None:
            continue
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cs, -1, col, 1, offset=(x0, y0))
    for q, col in ((PID, (0, 255, 0)), (OTHER, (0, 0, 255))):
        if q in lab:
            b = [int(v) for v in lab[q]]
            cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), col, 1)
    t = cv2.resize(img[ay0:ay1, ax0:ax1], None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    t = cv2.resize(t, (int(t.shape[1] * 640 / t.shape[0]), 640))
    cv2.putText(t, f"frame {f}{'' if f in lab or lab else ' (no labels)'}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    tiles.append(t)
cv2.imwrite(OUT, np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 90])
