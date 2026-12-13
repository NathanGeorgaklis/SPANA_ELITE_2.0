"""Keeper labelling sheets of one half: every goalkeeper-class track (share >= 0.5, as in keepers_v1) as one numbered
tile, ordered by look (re-ID groups, largest first) so one person's tiles sit together. Does not use the slot rule.
Usage: keeper_sheets.py HALF_DIR DET_SUBDIR OUT_DIR"""
import dataclasses, glob, json, os, sys
import cv2, numpy as np
from spana.config import load_config
from spana.identity.keepers import piece_candidates, embed_candidates, sample_rows, _groups
from spana.identity.reid import ReidEmbedder, load_pinned
from spana.video import VideoSource

H, D, OUT = sys.argv[1:4]
cfg = load_config("config/default.yaml")
kc = dataclasses.replace(cfg.keepers, gate_gk_share=0.5)
emb = ReidEmbedder(load_pinned(cfg.reid_resolve.model_record, cfg.reid_resolve.model_sha256))
os.makedirs(OUT, exist_ok=True)
cands, shots = [], {}
for t in sorted(glob.glob(f"{H}/tracks/*.tracks.json")):
    n = os.path.basename(t)[:-len(".tracks.json")]
    cs = piece_candidates(n, json.load(open(t)), json.load(open(f"{H}/modal/{D}/{n}.det.json")), kc)
    v = VideoSource(f"{H}/h264/{n}.mp4")
    embed_candidates(v, cs, emb, kc)
    want = {}
    for c in cs:
        k = sample_rows(c, kc); k = k[len(k) // 2]
        want.setdefault(int(c.frames[k]), []).append((c, c.boxes[k]))
    if want:
        for f, _, img in v.frames(min(want), max(want) + 1):
            for c, b in want.get(f, ()):
                x1, y1, x2, y2 = b; h = y2 - y1; cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                a, bb = int(max(cx - 1.2 * h, 0)), int(max(cy - 1.0 * h, 0))
                crop = img[bb:int(cy + 1.0 * h), a:int(cx + 1.2 * h)].copy()
                cv2.rectangle(crop, (int(x1) - a, int(y1) - bb), (int(x2) - a, int(y2) - bb), (0, 255, 255), 1)
                shots[c.key] = cv2.resize(crop, (192, 160))
    cands += cs
    print(n, len(cs), flush=True)
groups = _groups([c for c in cands if c.emb is not None], kc)
order, seen = [], set()
for gi, g in enumerate(groups):
    for c in sorted((c for c in cands if c.emb is not None and c.key not in seen), key=lambda c: (c.piece, int(c.frames[0]))):
        best = int(np.argmax([float(x["centre"] @ c.emb) for x in groups]))
        if best == gi:
            order.append((c, gi)); seen.add(c.key)
order += [(c, -1) for c in cands if c.key not in seen]
frags = []
for i, (c, g) in enumerate(order, 1):
    frags.append({"tile": i, "piece": c.piece, "track": c.track_id, "frame": int(c.frames[0]), "frame_end": int(c.frames[-1]),
                  "rows": c.rows, "gk_share": c.gk_share, "look_group": g})
json.dump(frags, open(f"{OUT}/tiles.json", "w"), indent=1)
PER, COLS = 60, 10
for s in range(0, len(order), PER):
    part = order[s:s + PER]
    sheet = np.zeros((int(np.ceil(len(part) / COLS)) * 180, COLS * 192, 3), np.uint8)
    for j, (c, g) in enumerate(part):
        im = shots.get(c.key, np.zeros((160, 192, 3), np.uint8))
        y, x = (j // COLS) * 180, (j % COLS) * 192
        sheet[y + 20:y + 180, x:x + 192] = im
        cv2.putText(sheet, f"{s + j + 1}  g{g}", (x + 4, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(f"{OUT}/sheet_{s // PER + 1}.jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
print("tiles", len(order), "groups", [(g["n"], round(g["seconds"])) for g in groups[:8]])
