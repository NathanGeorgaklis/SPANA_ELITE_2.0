"""How the reviewed labels of the mined frames differ from the boxes proposed at export. Counts only; reads files.

    python -m tools.diagnostics.v3_prelabel_vs_labels --export DIR --labels LABELS.json
"""
from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--export", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--near-px", type=float, default=12.0)
    a = p.parse_args()
    d = Path(a.export).expanduser()
    doc, log = json.loads((d / "export.json").read_text()), json.loads((d / "upload_log.json").read_text())
    labels = {Path(f["name"]).stem: f for f in json.loads(Path(a.labels).expanduser().read_text())["frames"]}
    c = lambda b: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)                                          # noqa: E731
    ball, persons, exact = collections.Counter(), collections.Counter(), collections.Counter()
    for f in doc["frames"]:
        if log.get(f["name"], {}).get("status") == "duplicate":
            continue
        lab = labels.get(Path(f["name"]).stem)
        if lab is None:
            ball["frame not in labels"] += 1
            continue
        pb = [b for b in f["boxes"] if b["class"] == "ball"]
        lb = [b["box"] for b in lab["boxes"] if b["class"] == "ball"]
        src = pb[0]["source"].split(",")[0] if pb else None
        if not pb and not lb:
            ball["none proposed, none in labels"] += 1
        elif pb and not lb:
            ball[f"proposed ({src}), NONE in labels"] += 1
        elif not pb and lb:
            ball["none proposed, ball box in labels"] += 1
        else:
            dist = min(math.dist(c(pb[0]["box"]), c(x)) for x in lb)
            same = any(max(abs(u - v) for u, v in zip(pb[0]["box"], x)) <= 1.5 for x in lb)
            ball[f"proposed ({src}), labels have it " + ("UNCHANGED" if same else "adjusted" if dist <= a.near_px else "ELSEWHERE")] += 1
        pp = [b["box"] for b in f["boxes"] if b["class"] != "ball"]
        lp = [b["box"] for b in lab["boxes"] if b["class"] != "ball"]
        unchanged = sum(any(max(abs(u - v) for u, v in zip(x, y)) <= 1.5 for y in lp) for x in pp)
        persons["proposed person boxes"] += len(pp)
        persons["  of them unchanged in labels"] += unchanged
        persons["person boxes in labels"] += len(lp)
        exact["frames whose person boxes are all unchanged and none added" if unchanged == len(pp) == len(lp)
              else "frames with person boxes changed, removed or added"] += 1
    for title, t in (("BALL (frames)", ball), ("PERSONS (boxes)", persons), ("PERSONS (frames)", exact)):
        print(title)
        for k, v in sorted(t.items()):
            print(f"  {v:5d}  {k}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
