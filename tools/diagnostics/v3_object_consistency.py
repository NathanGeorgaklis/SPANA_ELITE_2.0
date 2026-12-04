"""Mined objects whose frames disagree: the reviewer's sheet answers / labels box the object's match-ball mark on some
frames and not on others. One line per frame of such an object. Reads files only.

    python -m tools.diagnostics.v3_object_consistency --export DIR --labels LABELS.json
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
    a = p.parse_args()
    d = Path(a.export).expanduser()
    doc = json.loads((d / "export.json").read_text())
    labels = {Path(f["name"]).stem: f for f in json.loads(Path(a.labels).expanduser().read_text())["frames"]}
    cands = json.loads((d / "fix" / "fix_candidates.json").read_text())["candidates"]
    plan = json.loads((d / "fix" / "fix_plan.json").read_text())
    answers = collections.defaultdict(list)
    for c in cands:
        answers[c["name"]].append(f"#{c['n']} {plan['answers'][str(c['n'])]}")
    objects = collections.defaultdict(list)
    for f in doc["frames"]:
        lab = labels.get(Path(f["name"]).stem)
        if lab is None:
            continue
        balls = [b["box"] for b in lab["boxes"] if b["class"] == "ball"]
        for m in f["marks"]:
            if m["bucket"] != "match ball":
                continue
            r = max(m["diameter"], 8.0)
            boxed = any(math.dist(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), m["center"]) <= r for b in balls)
            objects[(f["match_id"], m["run"], m["object"])].append((f["frame"], f["name"], boxed, [round(v) for v in m["center"]]))
    n = 0
    for key, rows in sorted(objects.items()):
        if len({r[2] for r in rows}) < 2:
            continue
        n += 1
        print(f"== {key[0]} {key[1]} object {key[2]}")
        for frame, name, boxed, centre in sorted(rows):
            print(f"   f{frame:07d} mark {centre} {'BOXED as ball' if boxed else 'no ball box '} | sheet: {', '.join(answers.get(name, ['not on a sheet']))}")
    print(f"{n} objects are boxed on some frames and not on others")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
