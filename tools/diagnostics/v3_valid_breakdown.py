"""Detector v1 against v2a on dataset version 3's valid split, broken down: version-2 frames against mined frames,
at detector.confidence (the adoption rule) and at ball.score_min (what the ball layer accepts), and check D of the
retraining plan: how often each detector puts a ball on the reviewer's marks of the mined valid frames. Reads the
cached predictions of tools.detector_eval and the export; nothing is tuned and nothing is sent anywhere.

    python -m tools.diagnostics.v3_valid_breakdown --export DIR --pred NAME=predictions.json [--pred ...]
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import re
from pathlib import Path

from spana.config import load_config as load_spana_config
from spana.dataset import det_metrics as dm
from spana.dataset.config import load_dataset_config
from tools import detector_select as ds

REPO = Path(__file__).resolve().parents[2]
MINED = re.compile(r"_m[0-9a-f]{8}_f\d+")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--export", required=True)
    p.add_argument("--pred", action="append", required=True, help="NAME=path to a predictions.json of detector_eval")
    a = p.parse_args()
    dcfg, cfg = load_dataset_config(REPO / "config" / "roboflow.yaml"), ds.load_config()
    ball_min = load_spana_config(REPO / "config" / "default.yaml").ball.score_min
    iou = dcfg.detector_eval.match_iou
    marks = {Path(f["name"]).stem: f["marks"] for f in json.loads((Path(a.export).expanduser() / "export.json").read_text())["frames"]}
    for item in a.pred:
        name, _, path = item.partition("=")
        frames = json.loads(Path(path).expanduser().read_text())["frames"]
        print(f"===== {name}: {len(frames)} valid frames")
        for conf, what in ((dcfg.detector.confidence, "detector.confidence (the rule)"), (ball_min, "ball.score_min")):
            at = dm.at_confidence(frames, conf)
            for label, sel in (("all", at), ("version-2 frames", [f for f in at if not MINED.search(f["name"])]),
                               ("mined frames", [f for f in at if MINED.search(f["name"])])):
                r = dm.precision_recall(sel, "ball", iou)
                print(f"  ball @ {conf:.2f} {what:30s} {label:17s} frames {len(sel):3d}  labels {r['labels']:3d}  found {r['tp']:3d}  "
                      f"recall {r['recall']}  false {r['fp']:3d}  precision {r['precision']}")
        for conf in (dcfg.detector.confidence, ball_min):
            hit, n = collections.Counter(), collections.Counter()
            for f in dm.at_confidence(frames, conf):
                for m in marks.get(Path(f["name"]).stem, []):
                    r = max(cfg.mark_radius_factor * m["diameter"], cfg.mark_radius_min_px)
                    on = any(q["class"] == "ball" and math.dist(((q["box"][0] + q["box"][2]) / 2, (q["box"][1] + q["box"][3]) / 2),
                                                                 m["center"]) <= r for q in f["pred"])
                    n[m["bucket"]] += 1
                    hit[m["bucket"]] += on
            print(f"  check D, a ball prediction on the reviewer's mark @ {conf:.2f} (mined valid frames; marks as in the mining review):")
            for b in sorted(n):
                print(f"     {b:18s} {hit[b]:3d} of {n[b]:3d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
