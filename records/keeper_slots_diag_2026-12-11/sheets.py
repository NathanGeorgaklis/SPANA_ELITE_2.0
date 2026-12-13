"""Contact sheets of track fragments (one crop at the fragment's middle observed frame), in time order.

    PYTHONPATH=. python records/keeper_slots_diag_2026-12-11/sheets.py HALF_DIR LIST.json OUT_PREFIX [per_sheet]

LIST.json: [{"clip", "track", "frame", "frame_end", ...}]; tiles are numbered by list index."""
import json, sys
from pathlib import Path
import cv2, numpy as np

half, items, prefix = Path(sys.argv[1]), json.load(open(sys.argv[2])), sys.argv[3]
per = int(sys.argv[4]) if len(sys.argv) > 4 else 120
TW, TH, COLS = 110, 200, 20
tiles = []
cache = {}
for i, it in enumerate(items):
    n = it["clip"]
    if n not in cache:
        cache.clear()
        z = np.load(half / "compact" / f"{n}.npz")
        cache[n] = (z["rows"], list(z["ids"]), cv2.VideoCapture(str(half / "h264" / f"{n}.mp4")))
    r, ids, cap = cache[n]
    rr = r[r[:, 1] == ids.index(it["track"])]
    row = rr[len(rr) // 2] if "at" not in it else rr[np.abs(rr[:, 0] - it["at"]).argmin()]
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(row[0]))
    ok, img = cap.read()
    x1, y1, x2, y2 = row[2:6]
    px, py = 0.35 * (x2 - x1), 0.12 * (y2 - y1)
    crop = img[max(0, int(y1 - py)):int(y2 + py), max(0, int(x1 - px)):int(x2 + px)]
    crop = cv2.resize(crop, (TW, TH - 22), interpolation=cv2.INTER_CUBIC)
    tile = np.zeros((TH, TW, 3), np.uint8)
    tile[22:] = crop
    cv2.putText(tile, f"{i} {n[-5:]}", (2, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    tiles.append(tile)
for s in range(0, len(tiles), per):
    chunk = tiles[s:s + per]
    rows = [np.hstack(chunk[k:k + COLS] + [np.zeros((TH, TW, 3), np.uint8)] * (COLS - len(chunk[k:k + COLS])))
            for k in range(0, len(chunk), COLS)]
    cv2.imwrite(f"{prefix}_{s // per + 1}.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"{prefix}_{s // per + 1}.jpg", len(chunk))
