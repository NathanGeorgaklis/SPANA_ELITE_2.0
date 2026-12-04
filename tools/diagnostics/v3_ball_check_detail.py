"""Detail of the frames `tools.detector_frames check` reported: the reviewer's marks, the ball box proposed at export
and the ball boxes in the reviewed labels, one line per frame. Reads files only.

    python -m tools.diagnostics.v3_ball_check_detail --export DIR --labels LABELS.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--export", required=True)
    p.add_argument("--labels", required=True)
    a = p.parse_args()
    d = Path(a.export).expanduser()
    doc, chk = json.loads((d / "export.json").read_text()), json.loads((d / "check.json").read_text())
    labels = {Path(f["name"]).stem: f for f in json.loads(Path(a.labels).expanduser().read_text())["frames"]}
    frames = {f["name"]: f for f in doc["frames"]}
    r = lambda v: [round(x) for x in v]                                                           # noqa: E731
    for key, tag in (("two_ball_boxes", "TWO"), ("ball_on_marked_object", "ON"), ("match_ball_without_box", "MISSING")):
        names = sorted({n.split(" (")[0] for n in chk[key]})
        print(f"== {tag} {len(names)}")
        for n in names:
            n = n if n.endswith(".jpg") else n + ".jpg"
            f, lab = frames.get(n), labels.get(Path(n).stem, {})
            marks = "; ".join(f"{m['bucket']}@{r(m['center'])} d{m['diameter']:.0f}{' hint' if m['hint'] else ''} {m['kind']}"
                              for m in f["marks"]) if f else "not a mined frame"
            prop = [f"{r(b['box'])} {b['source']}" for b in (f["boxes"] if f else []) if b["class"] == "ball"]
            now = [r(b["box"]) for b in lab.get("boxes", []) if b["class"] == "ball"]
            print(f"{n[-28:-4]} | marks: {marks} | proposed: {prop or 'none'} | labels: {now or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
