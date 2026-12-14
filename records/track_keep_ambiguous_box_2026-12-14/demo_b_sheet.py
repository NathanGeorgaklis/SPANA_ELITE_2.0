"""Rule B on the demo piece (looking only): every track that took a low-score box in S3L, one crop on that frame,
caption = track, frame, confirmed later or not, observed frames. For the eye: is it a person (player / referee / keeper /
other) or clutter (partial box, background)?

    python records/track_keep_ambiguous_box_2026-12-14/demo_b_sheet.py TRACKS VIDEO SHEET.jpg OUT.json
"""
import json, sys
from collections import defaultdict
import cv2
import numpy as np

tp, vp, sheet, outp = sys.argv[1:5]
tdoc = json.load(open(tp))
ev = [json.loads(x) for x in open(tp.replace(".tracks.json", ".tracks.decisions.jsonl"))]
first = {}
for e in ev:
    if e["kind"] == "match" and e.get("stage") == "S3L":
        first.setdefault(e["track_id"], e["frame"])
rows = defaultdict(dict)
for fr in tdoc["frames"]:
    for r in fr["tracks"]:
        if r["track_id"] in first:
            rows[r["track_id"]][fr["frame"]] = r
info = {t: {"s3l_frame": f, "confirmed": any(r["confirmed"] for r in rows[t].values()),
            "observed": sum(r["source"] == "OBSERVED" for r in rows[t].values())} for t, f in first.items()}
cap = cv2.VideoCapture(vp)
cells = []
for t, f in sorted(first.items(), key=lambda x: x[1]):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, img = cap.read()
    r = rows[t].get(f)
    cell = np.full((170, 110, 3), 255, np.uint8)
    if ok and r:
        x1, y1, x2, y2 = (int(round(v)) for v in r["box"])
        cr = img[max(0, y1 - 6):y2 + 6, max(0, x1 - 12):x2 + 12]
        if cr.size:
            cr = cv2.resize(cr, (max(1, int(cr.shape[1] * 140 / cr.shape[0])), 140))[:, :110]
            cell[:140, :cr.shape[1]] = cr
    i = info[t]
    cv2.putText(cell, f"{t[-4:]} f{f}", (2, 152), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(cell, f"{'CONF' if i['confirmed'] else 'unconf'} obs {i['observed']}", (2, 166),
                cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 120, 0) if i["confirmed"] else (0, 0, 200), 1, cv2.LINE_AA)
    cells.append(cell)
cells = cells[:60]
while len(cells) % 12:
    cells.append(np.full_like(cells[0], 255))
cv2.imwrite(sheet, np.vstack([np.hstack(cells[i:i + 12]) for i in range(0, len(cells), 12)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
json.dump({"tracks": len(info), "confirmed": sum(i["confirmed"] for i in info.values()), "per_track": info},
          open(outp, "w"), indent=1)
print(len(info), "tracks took an S3L box;", sum(i["confirmed"] for i in info.values()), "confirmed")
