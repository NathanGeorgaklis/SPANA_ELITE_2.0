"""What changed on the frames tagged fix:* by `detector_frames repair`, between the repair plan and new labels.
Counts per tag; reads files only.

    python -m tools.diagnostics.v3_fix_frames_after --export DIR --labels NEW_LABELS.json
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--export", required=True)
    p.add_argument("--labels", required=True)
    a = p.parse_args()
    d = Path(a.export).expanduser()
    plan = json.loads((d / "repair_plan.json").read_text())["frames"]
    labels = {Path(f["name"]).stem: f for f in json.loads(Path(a.labels).expanduser().read_text())["frames"]}
    out = collections.Counter()
    for f in plan:
        lab = labels.get(Path(f["name"]).stem)
        was = [b["box"] for b in f["boxes"] if b["class"] == "ball"]
        now = [b["box"] for b in (lab or {}).get("boxes", []) if b["class"] == "ball"]
        same = len(was) == len(now) and all(any(max(abs(u - v) for u, v in zip(x, y)) <= 1.5 for y in now) for x in was)
        what = ("not in labels" if lab is None else "ball label UNCHANGED since the repair" if same
                else "ball box removed" if was and not now else "ball box added" if now and not was
                else "ball box moved / resized" if len(was) == len(now) else "number of ball boxes changed")
        for t in f["tags"] or ["(rewritten, not tagged)"]:
            out[(t, what)] += 1
    for (t, what), n in sorted(out.items()):
        print(f"{n:4d}  {t}: {what}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
