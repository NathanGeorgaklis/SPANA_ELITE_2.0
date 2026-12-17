"""The bar (DECISIONS 2026-12-17) from the one run of run_score.sh: A today, B carry, C re-find, D both.

  - correct / wrong target frames on DEV (unaided and reviewer), and wrong TARGET frames by crowd size (labelled
    people, him included, within 2 of his labelled box heights of his labelled box on that frame: alone / 2-3 / 4-6 /
    7+; a wrong answer while he is not labelled is counted under "not in the picture");
  - today's right bridges: every labelled frame that today's run (A) answers correctly with reason SAM2_BRIDGE must
    still be answered correctly (not abstain, not wrong);
  - per switch: carries / automatic re-finds made and their labelled frames.

    python records/target_carry_2026-12-17/compare.py SCORE_DIR MANIFEST OUT.json
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from spana.artifacts import read_json  # noqa: E402
from tools.benchmark import load_frozen  # noqa: E402
from tools.target_score import attributions  # noqa: E402

S, MAN, OUT = Path(sys.argv[1]).expanduser(), json.loads(Path(sys.argv[2]).read_text()), Path(sys.argv[3])
clips = {}
for c in MAN["dev"]:
    _f, gt = load_frozen(ROOT / c["labels"])
    tdoc = read_json(Path(c["tracks"]).expanduser())
    clips[Path(c["labels"]).parent.name] = (gt, attributions(gt, tdoc))


def size_of(gt, f, pid):
    b = gt.players.get(f, {}).get(pid)
    if b is None:
        return "not in the picture"
    c, h = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), b[3] - b[1]
    n = sum(1 for q in gt.players[f].values()
            if math.dist(((q[0] + q[2]) / 2, (q[1] + q[3]) / 2), c) <= 2.0 * h)
    return "alone" if n <= 1 else "2-3" if n <= 3 else "4-6" if n <= 6 else "7+"


def judged(variant):
    """{(clip, pid): {frame: (verdict, reason, size)}} on labelled frames where the answer is TARGET."""
    out = {}
    for p in (S / variant / "docs").glob("*.target.json"):
        clip, pid = p.name.split(".player")[0], p.name.split(".player")[1].split(".target")[0]
        gt, attr = clips[clip]
        doc = json.loads(p.read_text())
        lab = set(gt.frames)
        rows = {}
        for fr in doc["frames"]:
            if fr["state"] != "TARGET" or fr["frame"] not in lab:
                continue
            q, amb = attr[fr["frame"]].get(fr["track_id"], (None, False))
            v = "correct" if (q == pid and not amb) else "wrong" if (q is not None and not amb) else "unverified"
            rows[fr["frame"]] = (v, fr["reason"], size_of(gt, fr["frame"], pid))
        out[(clip, pid)] = {"rows": rows, "carries": doc.get("carries", []),
                            "reacquired": [r for r in doc["relinks"] if (r.get("confirmation") or {}).get("kind") == "auto_reacquire"]}
    return out


res = {}
J = {v: judged(v) for v in ("A", "B", "C", "D")}
for v in ("A", "B", "C", "D"):
    tot, by_size, by_reason = Counter(), defaultdict(Counter), defaultdict(Counter)
    for k, d in J[v].items():
        for f, (verdict, reason, size) in d["rows"].items():
            tot[verdict] += 1
            by_size[size][verdict] += 1
            by_reason[reason][verdict] += 1
    sc = {m: json.loads((S / v / f"{m}.json").read_text()) for m in ("unaided", "reviewer")}
    pl = {m: {(c["clip"], p["player"]): p for c in sc[m]["clips"] for p in c["per_player"] if p.get("selected")}
          for m in sc}
    res[v] = {"unaided": {"correct": sum(p["correct"] for p in pl["unaided"].values()),
                          "wrong": sum(p["wrong"] for p in pl["unaided"].values()),
                          "wrong_while_absent": sum(p["answers_while_absent_on_other_player"] for p in pl["unaided"].values()),
                          "scored_frames": sum(p["scored_frames"] for p in pl["unaided"].values())},
              "reviewer": {"correct": sum(p["correct"] for p in pl["reviewer"].values()),
                           "wrong": sum(p["wrong"] for p in pl["reviewer"].values()),
                           "actions": sum(sum(p["actions"].values()) for p in pl["reviewer"].values())},
              "target_frames_by_size": {k: dict(x) for k, x in sorted(by_size.items())},
              "target_frames_by_reason": {k: dict(x) for k, x in sorted(by_reason.items())},
              "carries": sum(len(d["carries"]) for d in J[v].values()),
              "carried_frames": sum(len(c["frames"]) for d in J[v].values() for c in d["carries"]),
              "auto_reacquired": sum(len(d["reacquired"]) for d in J[v].values())}
# today's right bridges: labelled frames correct with SAM2_BRIDGE in A must stay correct
base = {(k, f) for k, d in J["A"].items() for f, (verdict, reason, _s) in d["rows"].items()
        if verdict == "correct" and reason == "SAM2_BRIDGE"}
for v in ("B", "C", "D"):
    lost = Counter()
    for k, f in base:
        got = J[v].get(k, {}).get("rows", {}).get(f)
        if got is None:
            lost["no TARGET"] += 1
        elif got[0] != "correct":
            lost[got[0]] += 1
    res[v]["today_right_bridge_frames"] = {"frames": len(base), "lost": dict(lost)}
    res[v]["players_lower"] = sorted(f"{c}:{p}" for (c, p) in J[v]
                                     if sum(x[0] == "correct" for x in J[v][(c, p)]["rows"].values())
                                     < sum(x[0] == "correct" for x in J["A"].get((c, p), {"rows": {}})["rows"].values()))
OUT.write_text(json.dumps(res, indent=1))
for v in ("A", "B", "C", "D"):
    r = res[v]
    print(v, "unaided", r["unaided"], "reviewer", r["reviewer"], "carries", r["carries"], r["carried_frames"],
          "re-finds", r["auto_reacquired"])
    print("   wrong by size:", {k: x.get("wrong", 0) for k, x in r["target_frames_by_size"].items()},
          " lost:", r.get("today_right_bridge_frames"), " lower:", r.get("players_lower"))
