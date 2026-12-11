"""Part A, step 3: re-ID embedding and camera-compensated movement for every track of the half (>= 30 rows).

    PYTHONPATH=. python records/keeper_slots_diag_2026-12-11/embed.py HALF_DIR MODEL_RECORD OUT_DIR

Per track: the mean of the pinned re-ID model's embeddings of 3 crops (the rows at 1/4, 1/2, 3/4 of the track; boxes
at least 40 px high where it has them), and its movement: the foot point one second later against where the camera
motion alone would have carried it, in box heights (median and 90th percentile of the per-second steps) and the
range of the compensated foot point over windows of 10 s (median, in box heights)."""
import sys
from pathlib import Path
import cv2, numpy as np
from spana.identity.reid import ReidEmbedder, ReidModelRecord, cut_crop

half, rec, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
emb = ReidEmbedder(ReidModelRecord.load(rec))
A = lambda M: np.vstack([M, [0, 0, 1]])
for p in sorted((half / "compact").glob("*.npz")):
    n = p.stem
    if (out / f"{n}.npz").exists():
        continue
    z = np.load(p)
    r, ids, cams = z["rows"], list(z["ids"]), z["cams"].reshape(-1, 2, 3)
    f0 = int(r[:, 0].min())
    inv = [np.linalg.inv(A(M)) for M in cams]
    want, keep, move = {}, [], []
    for i in range(len(ids)):
        rr = r[r[:, 1] == i]
        if len(rr) < 30:
            continue
        keep.append(i)
        tall = rr[(rr[:, 5] - rr[:, 3]) >= 40]
        src = tall if len(tall) >= 3 else rr
        for q in (0.25, 0.5, 0.75):
            row = src[int(q * (len(src) - 1))]
            want.setdefault(int(row[0]), []).append((i, row[2:6]))
        # movement, compensated: world foot point per row
        fr = rr[:, 0].astype(int) - f0
        foot = np.c_[(rr[:, 2] + rr[:, 4]) / 2, rr[:, 5], np.ones(len(rr))]
        h = np.maximum(rr[:, 5] - rr[:, 3], 1)
        byf = {f: k for k, f in enumerate(fr)}
        steps = []
        for k, f in enumerate(fr):
            j = byf.get(f + 60)
            if j is not None:
                pred = (A(cams[f + 60]) @ (inv[f] @ foot[k]))[:2]
                steps.append(np.hypot(*(foot[j, :2] - pred)) / h[k])
        rng = []
        for k in range(0, len(fr), 300):
            win = [j for j in range(k, len(fr)) if fr[j] - fr[k] <= 600]
            if len(win) >= 120 and fr[win[-1]] - fr[k] >= 480:
                ref = fr[win[len(win) // 2]]
                pts = np.array([(A(cams[ref]) @ (inv[fr[j]] @ foot[j]))[:2] for j in win[::10]])
                rng.append(np.ptp(pts[:, 0]) / np.median(h[win]))
        move.append((np.median(steps) if steps else np.nan, np.percentile(steps, 90) if steps else np.nan,
                     np.median(rng) if rng else np.nan))
    cap = cv2.VideoCapture(str(half / "h264" / f"{n}.mp4"))
    crops, owner, f = [], [], 0
    last = max(want)
    while f <= last - f0:
        ok, img = cap.read()
        if not ok:
            break
        for i, box in want.get(f + f0, ()):
            try:
                crops.append(cut_crop(img, box, emb.rec.crop_pad, emb.rec.input_size_hw)); owner.append(i)
            except ValueError:
                pass
        f += 1
    E = emb(crops)
    owner = np.array(owner)
    mean = np.zeros((len(keep), E.shape[1]))
    for k, i in enumerate(keep):
        m = E[owner == i]
        if len(m):
            v = m.mean(0); mean[k] = v / max(np.linalg.norm(v), 1e-12)
    np.savez_compressed(out / f"{n}.npz", ids=np.array([ids[i] for i in keep]), emb=mean, move=np.array(move))
    print(n, len(keep), len(crops), flush=True)
