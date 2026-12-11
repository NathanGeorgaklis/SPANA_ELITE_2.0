"""Part A, step 0: compact per-piece tables of the DEV Game 2 first half (read-only on ~/spana-half-run).

    PYTHONPATH=. python records/keeper_slots_diag_2026-12-11/extract.py HALF_DIR OUT_DIR

Per piece: every OBSERVED track row (frame, track index, box, identity certain?, detector class, score) and the
cumulative camera transform per frame (tracks document `camera.affine`, composed from the piece's first frame; a CUT
or UNKNOWN frame is counted and treated as no motion). World x of a point = the inverse cumulative transform applied
to it: picture coordinates of the piece's first frame, so a person standing still keeps his world position while the
camera pans. Pieces are chained by assuming no motion across the piece boundary (adjacent frames)."""
import json, sys
from pathlib import Path
import numpy as np

half, out = Path(sys.argv[1]), Path(sys.argv[2])
det_dir = sys.argv[3] if len(sys.argv) > 3 else "modal/DEV_G2_H1"
out.mkdir(parents=True, exist_ok=True)
for tp in sorted((half / "tracks").glob("*.tracks.json")):
    n = tp.name[:-12]
    if (out / f"{n}.npz").exists():
        continue
    t = json.loads(tp.read_text())
    d = json.loads((half / det_dir / f"{n}.det.json").read_text())
    names = d["model"]["class_names"]
    dets = {f["frame"]: f["detections"] for f in d["frames"]}
    ids, rows, cams, bad = {}, [], [], 0
    M = np.eye(3)
    for fr in t["frames"]:
        cam = fr["camera"]
        if cam["status"] == "OK" and cam["affine"] is not None:
            M = np.vstack([np.array(cam["affine"]), [0, 0, 1]]) @ M
        elif cam["status"] != "FIRST":
            bad += 1
        cams.append(M[:2].ravel())
        for r in fr["tracks"]:
            if r["source"] != "OBSERVED":
                continue
            det = dets[fr["frame"]][r["detection_index"]]
            rows.append((fr["frame"], ids.setdefault(r["track_id"], len(ids)), *r["box"],
                         1.0 if r["identity"] == "CERTAIN" else 0.0, det[5], det[4], 1.0 if r["confirmed"] else 0.0))
    np.savez_compressed(out / f"{n}.npz", rows=np.array(rows, dtype=np.float32), cams=np.array(cams),
                        ids=np.array(sorted(ids, key=ids.get)), names=np.array(names), bad=bad)
    print(n, len(rows), len(ids), "bad camera frames", bad, flush=True)
