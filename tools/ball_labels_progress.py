"""Start a new version of frozen DEV ball labels: a progress file for tools/ball_labeller.html holding every answer of
the frozen version, unfrozen, as the next version, with the reason for the correction.

    python -m tools.ball_labels_progress --labels data/ball_labels/<clip>/v2 --reason "why" --out PROGRESS.json

Open the clip's label pack, press "Load progress", pick the file, correct the frames, export, then freeze the export
with tools.freeze_ball_labels as the new version. The frozen version itself is only read (its sha256 is checked by
spana.ball_labels.load_frozen) and never changed. DEV only. Nothing is overwritten.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

from spana.ball_labels import BallLabelError, load_frozen

PROGRESS_SCHEMA, PROGRESS_VERSION = "spana.ball_labels_progress", "1.0.0"   # tools/ball_labeller.html


def _box(b):
    return {"x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3]}


def progress(label_dir, reason: str, now: Optional[str] = None) -> dict:
    if not reason.strip():
        raise BallLabelError("a new version needs a reason")
    load_frozen(label_dir)                                    # hash and rule checks; refuses a changed record
    rec = json.loads((Path(label_dir) / "ball_labels_frozen.json").read_text(encoding="utf-8"))
    if rec["split"] != "DEV":
        raise BallLabelError("only DEV labels can be relabelled")
    at = now or datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    answers = {str(f["frame"]): {"state": f["state"], "box": _box(f["box"]) if f["box"] else None,
                                 "point": f["point"], "other_balls": [_box(b) for b in f["other_balls"]]}
               for f in rec["frames"]}
    return {"schema": PROGRESS_SCHEMA, "schema_version": PROGRESS_VERSION, "clip": rec["clip"],
            "frame_step": rec["frame_step"], "label_version": rec["label_version"] + 1,
            "version_notes": [*rec["version_notes"],
                              {"from_version": rec["label_version"], "reason": reason.strip(), "at": at}],
            "frozen": False, "annotator": rec["annotator"], "answers": answers}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--labels", required=True, help="frozen label dir, e.g. data/ball_labels/<clip>/v2")
    ap.add_argument("--reason", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    try:
        if out.exists():
            raise BallLabelError(f"{out} exists; nothing is overwritten")
        doc = progress(a.labels, a.reason)
    except (BallLabelError, OSError, KeyError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 3
    out.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(f"{out}: v{doc['label_version']} started from v{doc['label_version'] - 1}, {len(doc['answers'])} answers")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
