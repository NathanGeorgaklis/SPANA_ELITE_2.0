"""Step 1 d: forward against backward outline on every carried grid frame of the 31 DEV carries of 2026-12-17.

Per carried grid frame: the forward outline's box (the carry's own choice) and the backward outline's box (clear by
the unchanged check min_box_iou / min_margin): SAME, DIFFERENT (clearly on another box), NOT_CLEAR (on no single box
clearly). Each frame is also judged by the frozen labels where it is labelled (the carried track's attribution).

    python records/target_rivals_refind_2026-12-18/carry_diag.py JOBS.json RESULTS.json MANIFEST OUT.json
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from spana.artifacts import read_json  # noqa: E402
from tools.benchmark import load_frozen  # noqa: E402
from tools.sam2_spike_plan import best_two, clear  # noqa: E402
from tools.target_score import attributions  # noqa: E402

jobs = json.loads(Path(sys.argv[1]).expanduser().read_text())
res = {r["id"]: r for r in json.loads(Path(sys.argv[2]).expanduser().read_text())["results"]}
man = json.loads(Path(sys.argv[3]).read_text())
clips = {}
for c in man["dev"]:
    _f, gt = load_frozen(ROOT / c["labels"])
    clips[c["clip"]] = (gt, attributions(gt, read_json(Path(c["tracks"]).expanduser())))

rows, tot, lab_tot = [], Counter(), Counter()
for j in jobs:
    r = res[j["id"]]
    if "error" in r:
        raise SystemExit(f"{j['id']}: {r['error']}")
    _r, _d, clip, pid, s = j["id"].split(":")
    gt, attr = clips[clip]
    chk = {"min_box_iou": j["min_box_iou"], "min_margin": j["min_margin"]}
    frames, first_bad = [], None
    for f, cand, tid, _b, _s2 in j["carry"]["frames"]:
        if f > j["last_stored"]:
            break
        back = r["backward"][str(f)]
        i, b, s2 = best_two(back["TARGET"])
        agree = "NOT_CLEAR" if (i is None or not clear(back["TARGET"], chk)) else "SAME" if i == cand else "DIFFERENT"
        rival_on = any(best_two(v)[0] == cand and clear(v, chk) for o, v in back.items() if o != "TARGET")
        lab = None
        if f in attr:
            p, amb = attr[f].get(tid, (None, False))
            lab = "correct" if (p == pid and not amb) else "wrong" if (p is not None and not amb) else "unverified"
            lab_tot[f"{lab}: {agree}"] += 1
        tot[agree] += 1
        if agree != "SAME" and first_bad is None:
            first_bad = f
        frames.append({"frame": f, "track": tid, "agree": agree, "backward_best": round(b, 4),
                       "backward_second": round(s2, 4), "backward_rival_on_his_box": rival_on, "label": lab})
    i0, b0, s0 = best_two(r["backward"][str(j["s"])]["TARGET"])
    rows.append({"clip": clip, "player": pid, "s": int(s), "last": j["last_stored"], "grid_frames": len(frames),
                 "agree": dict(Counter(x["agree"] for x in frames)), "first_disagreement": first_bad,
                 "labelled": dict(Counter(f"{x['label']}: {x['agree']}" for x in frames if x["label"])),
                 "back_at_s_same_as_stored": i0 == j["own"], "frames": frames})
wrong = [(r["clip"], r["player"], x) for r in rows for x in r["frames"] if x["label"] == "wrong"]
# what the per-frame rule would keep: frames before the first disagreement
kept = Counter()
for r in rows:
    for x in r["frames"]:
        if x["label"]:
            kept[("kept" if r["first_disagreement"] is None or x["frame"] < r["first_disagreement"] else "cut") + ": " + x["label"]] += 1
out = {"carries": len(rows), "grid_frames": dict(tot), "labelled_frames": dict(lab_tot),
       "carries_with_a_disagreement": sum(1 for r in rows if r["first_disagreement"] is not None),
       "labelled_frames_kept_or_cut_by_first_disagreement": dict(kept),
       "wrong_frames": [{"clip": c, "player": p, **x} for c, p, x in wrong],
       "backward_at_s_reproduced": sum(1 for r in rows if r["back_at_s_same_as_stored"]), "rows": rows}
Path(sys.argv[4]).write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
for r in rows:
    print(r["clip"], r["player"], r["s"], r["last"], r["grid_frames"], r["agree"], "first bad", r["first_disagreement"], r["labelled"])
