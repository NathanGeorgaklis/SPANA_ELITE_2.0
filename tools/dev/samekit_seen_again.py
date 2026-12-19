"""DEV diagnostic (not product code): "the same player seen again later" - does his later track rank first?

    python -m tools.dev.samekit_seen_again cache OUT.pkl LABEL_DIR VIDEO TRACKS.json
    python -m tools.dev.samekit_seen_again onnx OUT.json MANIFEST.json MODEL.onnx    # the baseline re-ID model's rows

Ground truth and re-entries exactly as tools/dev/reid_reentry_eval.py (frozen DEV labels, NESTED_V2 attribution):
a player's consecutive attributed tracks A then B where B is born after A's last observation.
`cache` stores every clean crop of every track (spana.identity.match_head.clean_row; the bare box) with its track, frame
and time, the track owners and the re-entries. `cases` / `score` then work on any per-crop embedding:
  case        a re-entry with gap >= min_gap_s whose tracks A and B both have >= min_crops clean crops
  candidates  every track born after A's last observation and within window_s of it, with >= min_crops clean crops
  score       cosine( mean of A's last n_crops clean-crop embeddings, mean of the candidate's first n_crops )
  first       the best-scoring candidate is owned by the player
  margin      his best track's score - the best score of a track owned by somebody else (unowned tracks count as
              somebody else: fail closed)
"""
from __future__ import annotations

import collections
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

from spana.artifacts import read_json
from spana.config import load_config
from tools.benchmark import load_frozen
from spana.identity.match_head import clean_row
from tools.target_score import attributions


def cache(out, label_dir, video, tracks):
    cfg = load_config("config/default.yaml")
    _, gt = load_frozen(Path(label_dir))
    tdoc = read_json(Path(tracks).expanduser())
    attr = attributions(gt, tdoc)
    t_of = {fr["frame"]: fr["t"] for fr in tdoc["frames"]}
    born, last_obs, want = {}, {}, {}
    for fr in tdoc["frames"]:
        for t in fr["tracks"]:
            born.setdefault(t["track_id"], fr["frame"])
            if t["source"] == "OBSERVED":
                last_obs[t["track_id"]] = fr["frame"]
        rows = [t for t in fr["tracks"] if clean_row(t, cfg.reid)]
        if rows:
            want[fr["frame"]] = rows
    votes, seq = collections.defaultdict(collections.Counter), collections.defaultdict(list)
    for f in gt.frames:
        for tid, (p, amb) in attr[f].items():
            if p is not None and not amb:
                votes[tid][p] += 1
                seq[p].append((f, tid))
    owner = {tid: c.most_common(1)[0][0] for tid, c in votes.items()}
    events = []
    for p, s in seq.items():
        order = []
        for _, tid in sorted(s):
            if not order or order[-1] != tid:
                order.append(tid)
        for a, b in zip(order, order[1:]):
            if born[b] <= last_obs.get(a, -1):
                continue
            events.append({"player": p, "from": a, "to": b, "gap_s": t_of[born[b]] - t_of[last_obs[a]]})
    cap = cv2.VideoCapture(str(Path(video).expanduser()))
    crops, k = [], 0
    while k <= max(want):
        ok, img = cap.read()
        if not ok:
            break
        H, W = img.shape[:2]
        for t in want.get(k, ()):
            x1, y1, x2, y2 = (int(round(v)) for v in t["box"])
            c = img[max(0, y1):min(H, y2), max(0, x1):min(W, x2)]
            if c.size:
                crops.append({"track": t["track_id"], "frame": k, "t": t_of[k], "img": c.copy()})
        k += 1
    pickle.dump({"crops": crops, "owner": owner, "events": events, "born": born, "last_obs": last_obs, "t_of": t_of},
                open(out, "wb"))
    print(Path(video).name, len(crops), "clean crops,", len(events), "re-entries")


def score(doc: dict, emb: np.ndarray, min_gap_s: float, window_s: float, min_crops: int, n_crops: int):
    emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    rows = collections.defaultdict(list)
    for k, c in enumerate(doc["crops"]):
        rows[c["track"]].append(k)                       # in frame order
    born, last_obs, t_of, owner = doc["born"], doc["last_obs"], doc["t_of"], doc["owner"]

    def sig(tid, last):
        r = rows[tid][-n_crops:] if last else rows[tid][:n_crops]
        v = emb[r].mean(0)
        return v / max(np.linalg.norm(v), 1e-12)
    out = []
    for e in doc["events"]:
        a, b, p = e["from"], e["to"], e["player"]
        if e["gap_s"] < min_gap_s or e["gap_s"] > window_s or len(rows[a]) < min_crops or len(rows[b]) < min_crops:
            continue
        t0 = t_of[last_obs[a]]
        cands = [c for c in born if c != a and born[c] > last_obs[a] and t_of[born[c]] - t0 <= window_s
                 and len(rows[c]) >= min_crops]
        sa = sig(a, True)
        sims = {c: float(sa @ sig(c, False)) for c in cands}
        own = [v for c, v in sims.items() if owner.get(c) == p]
        other = [v for c, v in sims.items() if owner.get(c) != p]
        out.append({"player": p, "from": a, "to": b, "gap_s": round(e["gap_s"], 2), "candidates": len(cands),
                    "own": max(own), "best_other": max(other) if other else None,
                    "first": not other or max(own) > max(other),
                    "margin": max(own) - max(other) if other else None})
    return out


def onnx(out_json, manifest, onnx_path):
    import json
    from tools.dev import appearance_cue_eval as E
    man = json.loads(Path(manifest).read_text())
    emb = E.Embedder(str(Path(onnx_path).expanduser()), (224, 112), lambda y: y, None)
    rows = []
    for clip in man["clips"]:
        doc = pickle.load(open(Path(clip["again"]).expanduser(), "rb"))
        rows += [{**r, "clip": clip["key"]} for r in score(doc, emb([c["img"] for c in doc["crops"]]), **man["seen_again"])]
    Path(out_json).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    {"cache": cache, "onnx": onnx}[sys.argv[1]](*sys.argv[2:])
