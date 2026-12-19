"""DEV diagnostic (not product code): score any crop-embedding model on exactly the rival tests of
tools/dev/appearance_cue_eval.py, and write its --dump-tables file, so tools/dev/reid_calibrate.py and the same-kit
script read it unchanged. The model's scores are written under the cue name `spana` (the name those tools read).

    python -m tools.dev.samekit_eval cache OUT_DIR CLIP_SPEC [CLIP_SPEC ...]      # labelled crops, once
    python -m tools.dev.samekit_eval tables OUT_DIR EMB.npz TABLES.json           # EMB.npz: one array per clip name
    python -m tools.dev.samekit_eval embed-onnx OUT_DIR EMB.npz MODEL.onnx        # the baseline re-ID model's EMB.npz

CLIP_SPEC as in appearance_cue_eval (label_dir:video:tracks.json:decisions.jsonl). `cache` stores every labelled crop
(pixels, box, flags) and the test lists (pairs, rival triplets), drawn with the same code and seed as the cue eval.
"""
from __future__ import annotations

import collections
import itertools
import json
import pickle
import sys
from pathlib import Path

import numpy as np

from spana.appearance import similarity as hist_sim
from spana.config import load_config
from tools.dev import appearance_cue_eval as E


def tests_of(crops, contact, rivals):
    """The cue eval's own test lists (same order, same subsample seed)."""
    by_player = collections.defaultdict(list)
    for k, c in enumerate(crops):
        by_player[c["player"]].append(k)
    hard = contact | rivals
    rng = np.random.default_rng(0)
    same = [(a, b) for ks in by_player.values() for a, b in itertools.combinations(ks, 2)
            if abs(crops[a]["t"] - crops[b]["t"]) >= E.MIN_GAP_S]
    diff_all = [(a, b) for a, b in itertools.combinations(range(len(crops)), 2)
                if crops[a]["player"] != crops[b]["player"]]
    diff_hard = [(a, b) for a, b in diff_all if tuple(sorted((crops[a]["player"], crops[b]["player"]))) in hard]
    hard_players = {p for pr in hard for p in pr}
    same_hard = [(a, b) for a, b in same if crops[a]["player"] in hard_players]
    pick = lambda xs, n: [xs[k] for k in rng.choice(len(xs), min(n, len(xs)), replace=False)] if xs else []  # noqa
    same, diff_all, diff_hard, same_hard = pick(same, 6000), pick(diff_all, 6000), pick(diff_hard, 6000), \
        pick(same_hard, 6000)
    return same, diff_all, same_hard, diff_hard, E.rival_triplets(hard, by_player, crops)


def cache(out_dir, *specs):
    cfg = load_config("config/default.yaml")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for s in specs:
        name, crops, contact, rivals = E.load_clip(s, cfg)
        pickle.dump({"name": name, "crops": crops, "contact": contact, "rivals": rivals,
                     "tests": tests_of(crops, contact, rivals)}, open(out / f"{name}.pkl", "wb"))
        print(name, len(crops), "crops")


def load(out_dir):
    return [pickle.load(open(p, "rb")) for p in sorted(Path(out_dir).glob("*.pkl"))]


def tables(out_dir, emb_npz, tables_json, order=None):
    emb = np.load(emb_npz)
    clips = load(out_dir)
    if order:
        clips = sorted(clips, key=lambda c: order.index(c["name"]))
    out = []
    for c in clips:
        crops, f = c["crops"], emb[c["name"]].astype(np.float64)
        f = f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12)

        def sim(cue, a, b):
            if cue == "hist":
                if crops[a]["hist"] is None or crops[b]["hist"] is None:
                    return float("nan")
                return hist_sim(crops[a]["hist"], crops[b]["hist"])
            return float(f[a] @ f[b])

        same, diff_all, same_hard, diff_hard, triplets = c["tests"]
        out.append(E.fusion_table(c["name"], crops, ["hist", "spana"], sim, same, diff_all, same_hard, diff_hard,
                                  triplets))

    def plain(x):
        if isinstance(x, dict):
            return {k: plain(v) for k, v in x.items()}
        if isinstance(x, (list, tuple, np.ndarray)):
            return [plain(v) for v in x]
        if isinstance(x, (float, np.floating)):
            return None if np.isnan(x) else float(x)
        if isinstance(x, (np.bool_, bool)):
            return bool(x)
        return x
    Path(tables_json).write_text(json.dumps({"schema": "spana.cue_tables", "schema_version": "1.1.0",
                                             "cues": ["hist", "spana"], "model_dir": str(emb_npz),
                                             "tables": plain(out)}))


def embed_onnx(out_dir, emb_npz, onnx_path):
    """The existing re-ID model (224 x 112 ONNX, as the cue eval loads it) on the cached crops."""
    emb = E.Embedder(str(Path(onnx_path).expanduser()), (224, 112), lambda y: y, None)
    np.savez(emb_npz, **{c["name"]: emb([x["img"] for x in c["crops"]]) for c in load(out_dir)})


if __name__ == "__main__":
    {"cache": cache, "tables": tables, "embed-onnx": embed_onnx}[sys.argv[1]](*sys.argv[2:])
