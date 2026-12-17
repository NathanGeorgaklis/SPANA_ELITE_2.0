"""Target carry, Step 1 b / c (diagnosis only): the DEV abstains of today's bridge (the Part B stage of
records/target_through_crowds_2026-12-17), by reason, and the "alone" gaps of Part A. For each abstained gap, over the
frames the bridge looks at (after his last TARGET frame S, up to S + bridge_max_s, inside the clip), on the frozen DEV
labels: share of labelled frames where he is in the picture (labelled) and on a detected box (a person detection with
IoU >= 0.5 with his labelled box), and where he is out of the picture (not labelled).

    python records/target_carry_2026-12-17/diagnose.py STAGE_LOG PARTA_SCORE MANIFEST OUT.json
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from spana.artifacts import read_json  # noqa: E402
from tools.benchmark import load_frozen  # noqa: E402
from tools.sam2_spike_plan import PERSON, box_iou  # noqa: E402
from tools.target_bridge_plan import load_config  # noqa: E402

log, partA, man = (json.loads(Path(p).expanduser().read_text()) for p in sys.argv[1:4])
OUT = Path(sys.argv[4])
cfg = load_config(ROOT / "config/target_bridge.yaml")
clips = {c["clip"]: c for c in man["dev"]}
cache = {}


def inputs(code):
    if code not in cache:
        c = clips[code]
        _f, gt = load_frozen(ROOT / c["labels"])
        tdoc = read_json(Path(c["tracks"]).expanduser())
        ddoc = read_json(Path(c["dets"]).expanduser())
        cache[code] = (gt, float(tdoc["video"]["fps"]), len(tdoc["frames"]), ddoc)
    return cache[code]


def visibility(code, pid, s):
    gt, fps, n, ddoc = inputs(code)
    names = list(ddoc["class_names"])
    det = {d["frame"]: d["detections"] for d in ddoc["frames"]}
    hi = min(n - 1, s + int(round(cfg["bridge_max_s"] * fps)))
    lab = [f for f in gt.frames if s < f <= hi]
    on_box = out = in_no_box = 0
    for f in lab:
        b = gt.players.get(f, {}).get(pid)
        if b is None:
            out += 1
            continue
        boxes = [r[:4] for r in det.get(f, []) if names[int(r[5])] in PERSON]
        if any(box_iou(b, x) >= 0.5 for x in boxes):
            on_box += 1
        else:
            in_no_box += 1
    k = len(lab)
    kind = ("no labelled frame" if k == 0 else "mostly on a detected box" if on_box / k >= 0.5
            else "mostly out of the picture" if out / k >= 0.5 else "mixed")
    return {"labelled": k, "on_box": on_box, "in_picture_no_box": in_no_box, "out": out, "kind": kind}


rows = []
for r in log:
    if r["clip"] == "DEMO" or r["result"] != "ABSTAIN":
        continue
    rows.append({**r, **visibility(r["clip"], r["player"], r["s"])})
by_reason = defaultdict(Counter)
for r in rows:
    by_reason[r["reason"]][r["kind"]] += 1
alone = [r for r in partA["rows"] if r.get("kind") == "GAP" and r["part"] == "dev" and r["size"] == "alone"]
alone_rows = []
for r in alone:
    v = visibility(r["clip"], r["pid"], r["s"])
    alone_rows.append({"id": r["id"], "cause": r["cause"], "bridge": r["bridge"], "reason": r.get("reason"),
                       "verdict": r.get("verdict"), **v})
res = {"abstains": len(rows), "by_reason": {k: dict(v) for k, v in by_reason.items()}, "rows": rows,
       "alone": {"gaps": len(alone_rows), "by_outcome": dict(Counter((a["bridge"], a["reason"], a["kind"])
                                                                    .__str__() for a in alone_rows)),
                 "rows": alone_rows}}
OUT.write_text(json.dumps(res, indent=1))
print(json.dumps(res["by_reason"], indent=1))
for a in alone_rows:
    print(a["id"], a["cause"], a["bridge"], a["reason"], a["kind"], a["labelled"], a["on_box"], a["out"])
