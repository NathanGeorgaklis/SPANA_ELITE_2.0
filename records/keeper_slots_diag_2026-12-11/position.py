"""Part A, step 3 (position): is the keeper the deepest person at an end over a long window, in camera-compensated
coordinates?

    PYTHONPATH=. python records/keeper_slots_diag_2026-12-11/position.py HALF_DIR OUT.json

Once a second, every observed box of the surrounding +-W s (sampled every 0.5 s) is carried into the current frame by
the camera motion (spana/tracking/camera.py transforms as stored in the tracks document). A track present now is
DEEPEST when its foot point lies beyond every carried foot point of every other track on one side (left or right),
and at least MIN_OTHERS other tracks were seen in the window. Reported per track: share of its sampled seconds it is
deepest. Also: how far the camera estimate drifts over the window (scale ratio), since a drifting estimate makes the
carried positions wrong."""
import json, sys
from pathlib import Path
import numpy as np

half, outp = Path(sys.argv[1]), sys.argv[2]
TL = json.load(open(half / "timeline.json"))
who = {(f["clip"], f["track"]): ("MIX" if f["mixed"] else k) for k in ("K1", "K2") for f in TL[k]["list"]}
A = lambda M: np.vstack([M, [0, 0, 1]])
out = {}
for W in (10, 30):
    stat, drift = {}, []
    for p in sorted((half / "compact").glob("*.npz")):
        z = np.load(p)
        r, ids, cams = z["rows"], list(z["ids"]), z["cams"].reshape(-1, 2, 3)
        f0 = int(r[:, 0].min())
        fr = r[:, 0].astype(int) - f0
        foot = np.c_[(r[:, 2] + r[:, 4]) / 2, r[:, 5], np.ones(len(r))]
        inv = {}
        for f in range(0, len(cams), 60):
            lo, hi = max(0, f - W * 60), min(len(cams) - 1, f + W * 60)
            now = fr == f
            if not now.any():
                continue
            xs, tid = [], []
            for g in range(lo, hi + 1, 30):
                m = fr == g
                if not m.any():
                    continue
                if g not in inv:
                    inv[g] = np.linalg.inv(A(cams[g]))
                Tm = A(cams[f]) @ inv[g]
                xs.append((foot[m] @ Tm.T)[:, 0]); tid.append(r[m, 1])
            drift.append(abs(np.log(np.sqrt(abs(np.linalg.det((A(cams[f]) @ np.linalg.inv(A(cams[lo])))[:2, :2]))))))
            xs, tid = np.concatenate(xs), np.concatenate(tid)
            for i, x in zip(r[now, 1], foot[now, 0]):
                o = xs[tid != i]
                s = stat.setdefault((p.stem, ids[int(i)]), [0, 0])
                s[1] += 1
                if len(set(tid[tid != i])) >= 6 and (x < o.min() or x > o.max()):
                    s[0] += 1
    kp = [(v[0], v[1]) for k, v in stat.items() if who.get(k) in ("K1", "K2")]
    ot = [(v[0], v[1], k) for k, v in stat.items() if k not in who and v[1] >= 5]
    ks = sum(a for a, _ in kp) / sum(b for _, b in kp)
    res = {"keeper_seconds_deepest_share": round(ks, 3), "keeper_seconds": sum(b for _, b in kp),
           "other_tracks_deepest_ge_0.5": sum(1 for a, b, _ in ot if a / b >= 0.5),
           "other_tracks_deepest_ge_0.8": sum(1 for a, b, _ in ot if a / b >= 0.8),
           "other_seconds_deepest": sum(a for a, _, _ in ot), "other_tracks": len(ot),
           "keeper_tracks_deepest_ge_0.5": sum(1 for k, v in stat.items() if who.get(k) in ("K1", "K2") and v[1] >= 5 and v[0] / v[1] >= 0.5),
           "keeper_tracks": sum(1 for k, v in stat.items() if who.get(k) in ("K1", "K2") and v[1] >= 5),
           "camera_scale_drift_over_window_q50_q90": [round(float(np.exp(x)), 2) for x in np.percentile(drift, [50, 90])]}
    out[f"window_{W}s"] = res
    print(W, res, flush=True)
json.dump(out, open(outp, "w"), indent=1)
