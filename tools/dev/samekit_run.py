"""DEV diagnostic (not product code): run the per-match head through the PRODUCT code on the DEV clips.

    python -m tools.dev.samekit_run MANIFEST.json HEAD_CONFIG.yaml OUT_DIR

MANIFEST: {"dev_cache": DIR (tools.dev.samekit_eval cache), "clips": [{"key", "name", "pieces": [[VIDEO, TRACKS], ...],
"again": PKL (tools.dev.samekit_seen_again cache)}], "seen_again": {min_gap_s, window_s, min_crops, n_crops}}.
Per clip: the head is fitted from the pieces alone (spana.identity.match_head.collect / fit: no labels), then the
labelled crops of the rival tests and the clean track crops of the seen-again test are embedded with
(a) general features only (stripes, centred on the match's own mean) and (b) the head.
Writes OUT_DIR/emb_general.npz, emb_head.npz (one array per clip name, for samekit_eval tables), heads/<key>.npz,
again_<model>.json and timing.json (seconds for collecting features and fitting, crops, tracks).
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from spana.artifacts import read_json
from spana.config import load_config
from spana.identity import match_head as MH
from spana.identity.views import ViewBackbone
from spana.video import VideoSource
from tools.dev import samekit_seen_again as SA


def model_size(crop: np.ndarray, size_hw) -> np.ndarray:
    """A bare-box crop at the model's size, as spana.identity.reid.cut_crop resizes it."""
    return cv2.resize(crop, (size_hw[1], size_hw[0]),
                      interpolation=cv2.INTER_AREA if crop.shape[0] > size_hw[0] else cv2.INTER_LINEAR)


def main(manifest, head_config, out_dir):
    man = json.loads(Path(manifest).read_text())
    cfg = load_config("config/default.yaml")
    mc = MH.load_head_config(head_config)
    out = Path(out_dir).expanduser()
    (out / "heads").mkdir(parents=True, exist_ok=True)
    feats = MH.StripeFeatures(ViewBackbone(mc.backbone_record, mc.backbone_dir), mc)
    size = (mc.input_h, mc.input_w)
    dev = {}
    for p in sorted(Path(man["dev_cache"]).expanduser().glob("*.pkl")):
        c = pickle.load(open(p, "rb"))
        dev[c["name"]] = c
    emb = {"general": {}, "head": {}}
    again = {"general": [], "head": []}
    timing = {}
    for clip in man["clips"]:
        t0 = time.time()
        parts, seconds = [], 0.0
        for video_path, tracks_path in clip["pieces"]:
            tdoc = read_json(Path(tracks_path).expanduser())
            video = VideoSource(str(Path(video_path).expanduser()), expected_sha256=tdoc["video"]["sha256"])
            want, _ = MH.wanted(tdoc, mc, cfg.reid)
            parts.append(MH.collect(video.frames(min(want), max(want) + 1), tdoc, feats, mc, cfg.reid))
            seconds += len(tdoc["frames"]) / tdoc["video"]["fps"]
        t1 = time.time()
        m = MH.Material.join(parts)
        head = MH.fit(m, mc)
        t2 = time.time()
        sha = head.save(out / "heads" / f"{clip['key']}.npz")
        timing[clip["key"]] = {"footage_s": round(seconds, 1), "collect_s": round(t1 - t0, 1), "fit_s": round(t2 - t1, 1),
                               "head_sha256": sha, **head.stats}
        mean = m.X.mean(0)

        def both(crops):
            X = feats([model_size(c, size) for c in crops])
            g = X - mean
            return {"general": g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12), "head": head(X)}
        e = both([c["img"] for c in dev[clip["name"]]["crops"]])
        doc = pickle.load(open(Path(clip["again"]).expanduser(), "rb"))
        a = both([c["img"] for c in doc["crops"]])
        for k in emb:
            emb[k][clip["name"]] = e[k]
            again[k] += [{**r, "clip": clip["key"]} for r in SA.score(doc, a[k], **man["seen_again"])]
        print(clip["key"], timing[clip["key"]], flush=True)
    for k in emb:
        np.savez(out / f"emb_{k}.npz", **emb[k])
        (out / f"again_{k}.json").write_text(json.dumps(again[k], indent=1))
    (out / "timing.json").write_text(json.dumps(timing, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
