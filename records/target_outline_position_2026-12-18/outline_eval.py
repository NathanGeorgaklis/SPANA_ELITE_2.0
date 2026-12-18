"""Part A analysis (measurement only): the stored forward / backward outlines of every case against the frozen labels
and the three label-free checks. Definitions and numbers: RECORD.md "Priors", config/target_outline.yaml.

    python outline_eval.py MANIFEST CASES.json MASK_DIR TODAY_DOCS_DIR DIAGNOSIS.json OUT.json
"""
import json
import math
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from spana.artifacts import read_json  # noqa: E402
from spana.evaluation import NESTED_V2, _match  # noqa: E402
from tools.benchmark import load_frozen  # noqa: E402
from tools.sam2_spike_plan import box_iou, clear, mask_box_iou  # noqa: E402
from tools.target_outline_plan import (CHECK_SETS, NOT_LABELLED, NOT_ON_HIM, NOTHING, ON_HIM, accepted, geometry,  # noqa: E402
                                       mask_bbox, mask_iou, outline_class, rival_share, steady, upper95)
from tools.target_score import attributions  # noqa: E402

MAN, CASES, MASKS, DOCS, DIAG, OUT = sys.argv[1:7]
P = yaml.safe_load((ROOT / "config/target_outline.yaml").read_text())
SP = yaml.safe_load((ROOT / "config/sam2_spike.yaml").read_text())
assert (P["truth_clear"], P["truth_large"]) == (SP["min_margin"], SP["min_box_iou"])
CHK = {"min_box_iou": SP["min_box_iou"], "min_margin": SP["min_margin"]}
man = json.loads(Path(MAN).read_text())


def centre(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def size_of(gt, f, pid):
    b = gt.players.get(f, {}).get(pid)
    if b is None:
        return "not in the picture"
    c, h = centre(b), b[3] - b[1]
    n = sum(1 for q in gt.players[f].values() if math.dist(centre(q), c) <= 2.0 * h)
    return "alone" if n <= 1 else "2-3" if n <= 3 else "4-6" if n <= 6 else "7+"


def group(s):
    return "goalkeeper" if s in ("GK_A", "GK_B") else "outfield" if s in ("A", "B") else "referee / other"


clips = {}
for c in man["dev"]:
    tdoc = read_json(Path(c["tracks"]).expanduser())
    _f, gt = load_frozen(ROOT / c["labels"])
    clips[c["clip"]] = dict(gt=gt, attr=attributions(gt, tdoc), name=Path(c["labels"]).parent.name,
                            sides=json.loads((ROOT / c["labels"]).parent.joinpath("teams_v1/sides.json").read_text())["sides"])
_today = {}


def today(clip, pid):
    if (clip, pid) not in _today:
        d = json.loads((Path(DOCS).expanduser() / f"{clips[clip]['name']}.player{pid}.target.json").read_text())
        _today[(clip, pid)] = {f["frame"]: f for f in d["frames"]}
    return _today[(clip, pid)]


def load(key, which, shape):
    raw = np.frombuffer(zlib.decompress((Path(MASKS).expanduser() / f"{key}.{which}").read_bytes()), np.uint8)
    return np.unpackbits(raw)[:int(np.prod(shape))].reshape(shape).astype(bool)


cases = json.loads(Path(CASES).expanduser().read_text())
rows, case_rows = [], []
for c in cases:
    mp = Path(MASKS).expanduser() / f"{c['key']}.json"
    if not mp.exists():
        raise SystemExit(f"no masks for {c['key']}")
    meta = json.loads(mp.read_text())
    n, K, h, w = meta["shape"]
    fwd = load(c["key"], "fwd", (n, K, h, w))
    last = meta["last"]
    bwd = load(c["key"], "bwd", (last + 1, K, h, w)) if last else np.zeros((0, K, h, w), bool)
    frames, crop = c["job"]["frames"], c["job"]["crop"]
    org = (crop[0], crop[1])
    clip, pid = c["clip"], c["player"]
    C = clips[clip]
    gt, attr = C["gt"], C["attr"]
    # is this the stored forward pass? (box IoUs of his outline against the stored ones; the per-frame "clear" verdict)
    worst, flips = 0.0, 0
    for i, fr in enumerate(frames):
        got = [round(mask_box_iou(fwd[i, 0], b, org), 4) for b in c["cands"][str(fr)]]
        old = c["stored_forward_target"][str(fr)]
        worst = max([worst] + [abs(x - y) for x, y in zip(got, old)])
        flips += clear(got, CHK) != clear(old, CHK)
    geo = [geometry(fwd[i, 0]) for i in range(n)]
    chk = []
    for i in range(n):
        ex = geo[i] is not None
        a_iou = mask_iou(fwd[i, 0], bwd[i, 0]) if (ex and i < len(bwd)) else 0.0
        b_sh = rival_share(fwd[i, 0], [fwd[i, k] for k in range(1, K)]) if ex else 0.0
        chk.append({"exists": ex, "a": a_iou >= P["check_a_min_outline_iou"], "b": ex and b_sh <= P["check_b_max_rival_share"],
                    "c": ex and (i == 0 or steady(geo[i - 1], geo[i], P["check_c_max_area_ratio"], P["check_c_max_shift_h"])),
                    "a_iou": round(a_iou, 4), "b_share": round(b_sh, 4)})
    acc = {s: accepted(chk, s) for s in CHECK_SETS}
    pos = {fr: i for i, fr in enumerate(frames)}
    tdoc = today(clip, pid)
    for f in gt.frames:
        if f <= c["s"] or f > frames[-1]:
            continue
        i = pos.get(f, pos.get(f - 1))
        if i is None:
            continue
        lab = gt.players.get(f, {})
        cls, other, me, ov = outline_class(fwd[i, 0], org, lab, pid, P["truth_most"], P["truth_clear"], P["truth_large"])
        bcls = outline_class(bwd[i, 0] if i < len(bwd) else None, org, lab, pid, P["truth_most"], P["truth_clear"],
                             P["truth_large"])[0]
        bb = mask_bbox(fwd[i, 0], org)
        sc = "none"
        if bb is not None and lab:
            m, _ok, amb = _match(sorted(lab), lab, [bb], NESTED_V2, frozenset(gt.occluded.get(f, ())))
            q = m.get(0)
            sc = "correct" if (q == pid and 0 not in amb) else "wrong" if (q is not None and 0 not in amb) else "unverified"
        t = tdoc.get(f)
        tv = "no_answer"
        if t is not None and t["state"] == "TARGET":
            q, amb = attr[f].get(t["track_id"], (None, False))
            tv = "correct" if (q == pid and not amb) else "wrong" if (q is not None and not amb) else "unverified"
        rows.append({"key": c["key"], "kind": c["kind"], "clip": clip, "player": pid, "s": c["s"], "frame": f,
                     "grid_frame": frames[i], "result": c["result"], "reason": c["reason"], "class": cls, "other": other,
                     "share_him": round(me, 4), "share_other": round(ov, 4), "backward_class": bcls,
                     "label_iou_with_other": round(box_iou(lab[pid], lab[other]), 4) if (other in lab and pid in lab) else None,
                     "a_iou": chk[i]["a_iou"], "b_share": chk[i]["b_share"], "c": chk[i]["c"],
                     "accepted": {s: acc[s][i] for s in CHECK_SETS}, "outline_box": bb, "scorer": sc, "today": tv,
                     "today_reason": t["reason"] if t else None, "crowd": size_of(gt, f, pid),
                     "group": group(C["sides"].get(pid))})
    case_rows.append({"key": c["key"], "kind": c["kind"], "clip": clip, "player": pid, "s": c["s"], "result": c["result"],
                      "reason": c["reason"], "grid_frames": n, "last_forward_outline": frames[last] if last is not None else None,
                      "forward_gpu_s": meta["forward_gpu_s"], "backward_gpu_s": meta["backward_gpu_s"],
                      "stored_gpu_s": c["stored_gpu_s"], "max_iou_difference_to_stored": round(worst, 4),
                      "clear_verdict_flips": int(flips), "carry": c.get("carry"),
                      "accepted_grid_frames": {s: int(sum(acc[s])) for s in CHECK_SETS}})
    del fwd, bwd

# ------------------------------------------------------------------ the result: today's stage only, the later gap answers
main = {}
for r in rows:
    if r["kind"] != "today":
        continue
    k = (r["clip"], r["player"], r["frame"])
    if k not in main or r["s"] > main[k]["s"]:
        main[k] = r
main = list(main.values())
fill = [r for r in main if r["today"] == "no_answer"]
have = [r for r in main if r["today"] == "correct"]
SIZES = ("alone", "2-3", "4-6", "7+", "not in the picture")


def klass(rs):
    return dict(Counter(r["class"] for r in rs))


def per_set(rs):
    out = {}
    for s in CHECK_SETS:
        a = [r for r in rs if r["accepted"][s]]
        on = [r for r in a if r["class"] == ON_HIM]
        bad = [r for r in a if r["class"] in NOT_ON_HIM]
        unk = [r for r in a if r["class"] == NOT_LABELLED]
        out[s] = {"accepted": len(a), "on_him": len(on), "not_on_him": len(bad), "by_class": klass(a),
                  "he_is_not_labelled": len(unk), "on_him_and_scorer_correct": sum(r["scorer"] == "correct" for r in on),
                  "upper95_wrong_rate": upper95(len(bad), len(on) + len(bad)),
                  "not_on_him_by_crowd": {z: sum(r["crowd"] == z for r in bad) for z in SIZES},
                  "on_him_by_crowd": {z: sum(r["crowd"] == z for r in on) for z in SIZES},
                  "by_group": {g: {"on_him": sum(r["group"] == g for r in on), "not_on_him": sum(r["group"] == g for r in bad)}
                               for g in ("outfield", "goalkeeper", "referee / other")},
                  "players_with_new_correct": len({(r["clip"], r["player"]) for r in on})}
    return out


diag = json.loads(Path(DIAG).read_text())
exp = {(e["clip"], e["player"]): e for e in diag["ends_rows"]
       if e["end_reason"] != "LEFT_FRAME" and e["in_picture"] and not e["target_again"]}
exp_rows = [r for r in fill if (r["clip"], r["player"]) in exp and r["frame"] >= exp[(r["clip"], r["player"])]["end_frame"]]
tc = [c for c in case_rows if c["kind"] == "today"]
summary = {
    "cases": dict(Counter((c["kind"], c["reason"]) .__str__() for c in case_rows)),
    "reproduction": {"cases": len(case_rows), "max_iou_difference": max(c["max_iou_difference_to_stored"] for c in case_rows),
                     "median_of_case_max": float(np.median([c["max_iou_difference_to_stored"] for c in case_rows])),
                     "cases_with_a_clear_verdict_flip": sum(c["clear_verdict_flips"] > 0 for c in case_rows),
                     "frames_with_a_clear_verdict_flip": sum(c["clear_verdict_flips"] for c in case_rows),
                     "grid_frames": sum(c["grid_frames"] for c in case_rows)},
    "labelled_frames_in_windows": len(main), "today_on_them": dict(Counter(r["today"] for r in main)),
    "truth_all": klass(main), "truth_by_gap_kind": {k: klass([r for r in main if r["reason"] == k]) for k in sorted({r["reason"] for r in main})},
    "truth_by_crowd": {z: klass([r for r in main if r["crowd"] == z]) for z in SIZES},
    "truth_by_group": {g: klass([r for r in main if r["group"] == g]) for g in ("outfield", "goalkeeper", "referee / other")},
    "truth_where_today_has_no_answer": klass(fill), "truth_where_today_is_right": klass(have),
    "checks_all_frames": per_set(main), "result_fill_only": per_set(fill),
    "if_outline_replaced_todays_right_frames": {s: {"frames": len(have), "accepted_on_him": sum(r["accepted"][s] and r["class"] == ON_HIM for r in have),
                                                    "accepted_not_on_him": sum(r["accepted"][s] and r["class"] in NOT_ON_HIM for r in have),
                                                    "not_accepted": sum(not r["accepted"][s] for r in have)} for s in CHECK_SETS},
    "expired_in_picture": {"players": len(exp), "labelled_frames_after_the_end_in_a_window": len(exp_rows),
                           "players_with_a_window": len({(r["clip"], r["player"]) for r in exp_rows}),
                           "truth": klass(exp_rows), "result": per_set(exp_rows)},
    "result_by_gap_kind": {k: per_set([r for r in fill if r["reason"] == k]) for k in sorted({r["reason"] for r in fill})},
    "shared_frames_label_overlap": sorted(r["label_iou_with_other"] for r in fill if r["class"] == "SHARED" and r["label_iou_with_other"] is not None),
    "gpu": {"today_cases": len(tc), "forward_gpu_s": round(sum(c["forward_gpu_s"] for c in tc), 1),
            "backward_gpu_s": round(sum(c["backward_gpu_s"] for c in tc), 1),
            "stored_stage_gpu_s": round(sum(c["stored_gpu_s"] for c in tc), 1),
            "all_cases_gpu_s": round(sum(c["forward_gpu_s"] + c["backward_gpu_s"] for c in case_rows), 1)},
    "carry_cases": [{**{k: c[k] for k in ("clip", "player", "s", "kind", "carry")},
                     "labelled": klass([r for r in rows if r["key"] == c["key"] and c["carry"]["first"] <= r["frame"] <= c["carry"]["last"]]),
                     "accepted_abc": sum(r["accepted"]["abc"] for r in rows if r["key"] == c["key"] and c["carry"]["first"] <= r["frame"] <= c["carry"]["last"])}
                    for c in case_rows if c["carry"]],
}
Path(OUT).write_text(json.dumps({"summary": summary, "case_rows": case_rows, "rows": rows}, indent=1))
print(json.dumps({k: v for k, v in summary.items() if k not in ("carry_cases", "result_by_gap_kind", "checks_all_frames")}, indent=1))
