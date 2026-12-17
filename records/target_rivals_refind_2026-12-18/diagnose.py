"""Target rivals / re-find / carry, Step 1 a-c (diagnosis only; no code or config change, no SAM 2 run).

a) RIVALS. Today's stage (bridge ON, re-find after exit ON, carry OFF) is replayed on DEV from the stored SAM 2
   results (every job must be in the cache: nothing is run). For every gap tried, the rivals prompted at S (the k
   nearest other detections) and, when the bridge landed, at E: is the detection held by an OBSERVED track on that
   frame (tools.target_bridge_plan.holder_ids), and does it overlap the target's own box there by at least min_box_iou.
   By the frozen labels (linearly interpolated between the two neighbouring labelled frames when the frame itself is
   not labelled), with cov(q) = the share of player q's labelled box that lies inside the rival box:
     DUPLICATE_OF_HIM   cov(him) >= 0.5 and no other labelled person with cov >= 0.5
     MERGED_WITH_HIM    cov(him) >= 0.5 and at least one other labelled person with cov >= 0.5
     OTHER_PERSON       cov(him) < 0.5 and another labelled person with cov >= 0.5
     PART_OF_HIM / PART_OF_OTHER   none held; at least half of the rival box lies inside his / another's labelled box
     NO_LABEL           nothing of the above (an unlabelled person, or no person)
     HE_IS_NOT_LABELLED he has no label around that frame and the box holds no labelled person (when it holds one,
                        cov >= 0.5, it is OTHER_PERSON)
b) EXPIRY IN THE PICTURE. Today's unaided target documents: every end of a followed track that is not LEFT_FRAME and
   not CAMERA_CUT while he is still labelled (on the first labelled frame at or after the end); the re-ID re-entry
   offers made from that track and their verdict by the labels (tools.target_score.relink_verdict).
c) SECOND PIECE, for those offers (reported only, no threshold is chosen from it):
     position   his last box, carried by the camera to the candidate's first frame, is judged with the existing
                reentry_position_* values (available: no CUT / UNKNOWN frame, the carried point inside the picture, no
                pan beyond reentry_position_max_pan_frac, gap <= reentry_position_max_gap_s); agrees when the
                candidate's first box is within base_h + speed_h_per_s * gap of it AND no other track born after his
                last frame, up to the offer's frame, is within its own such reach;
     role slot  a keeper-slot document holds his track at his last TARGET frame and the candidate at the offer;
     ball       the ball is SEEN on his last frame and on the offer's frame; agrees when the observed box nearest to
                the ball is his on the first and the candidate's on the second (no distance threshold).

    python records/target_rivals_refind_2026-12-18/diagnose.py MANIFEST SCORE_DOCS_DIR OUT.json --cache DIR [...]
"""
import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from spana.artifacts import read_json, validate_track_embeddings  # noqa: E402
from spana.config import load_config as spana_config  # noqa: E402
from spana.geometry import affine_scale, apply_affine_points  # noqa: E402
from spana.identity.follower import Selection, follow  # noqa: E402
from spana.identity.reid import ReentryContext  # noqa: E402
from tools.benchmark import load_frozen  # noqa: E402
from tools.sam2_spike_plan import box_iou  # noqa: E402
from tools.target_bridge import _pid  # noqa: E402
from tools.target_bridge_plan import (backward_prompts, bridge_job, gaps, holder_ids, load_config, person_dets,  # noqa: E402
                                      verdict)
from tools.target_bridge_stage import evidence, job_key  # noqa: E402
from tools.target_score import attributions, relink_verdict  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("manifest")
ap.add_argument("docs")
ap.add_argument("out")
ap.add_argument("--cache", action="append", default=[])
ap.add_argument("--ball-dir", default="~/spana-ball-run/stillrivals")
a = ap.parse_args()
cfg = spana_config(ROOT / "config/default.yaml")
bcfg = load_config(ROOT / "config/target_bridge.yaml")
tc = cfg.target
MIN_IOU = bcfg["spike"]["min_box_iou"]
man = json.loads(Path(a.manifest).read_text())

cache = {}
for d in a.cache:
    d = Path(d).expanduser()
    pairs = [(d / "jobs.json", d / "results.json")] if (d / "jobs.json").exists() else []
    pairs += [(jp, jp.with_name(jp.name.replace(".jobs.json", ".json"))) for jp in sorted((d / "rounds").glob("*.jobs.json"))]
    for jp, rp in pairs:
        if rp.exists():
            res = {r["id"]: r for r in json.loads(rp.read_text())["results"] if "error" not in r}
            for j in json.loads(jp.read_text()):
                if j["id"] in res:
                    cache[job_key(j)] = res[j["id"]]


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def inter(p, q):
    return area([max(p[0], q[0]), max(p[1], q[1]), min(p[2], q[2]), min(p[3], q[3])])


def labels_at(gt, f):
    """{player: box} on frame f: the labels, or their linear interpolation between the neighbouring labelled frames
    (only players labelled on both)."""
    if f in gt.players or f in set(gt.frames):
        return dict(gt.players.get(f, {}))
    lo = max((x for x in gt.frames if x < f), default=None)
    hi = min((x for x in gt.frames if x > f), default=None)
    if lo is None or hi is None:
        return {}
    w = (f - lo) / (hi - lo)
    A, B = gt.players.get(lo, {}), gt.players.get(hi, {})
    return {q: [A[q][k] * (1 - w) + B[q][k] * w for k in range(4)] for q in A if q in B}


def kind_of(R, lab, pid):
    cov = {q: inter(R, L) / max(area(L), 1e-9) for q, L in lab.items()}
    if pid not in lab:
        held = sorted(q for q, v in cov.items() if v >= 0.5)
        return ("OTHER_PERSON" if held else "HE_IS_NOT_LABELLED"), held
    others = sorted(q for q, v in cov.items() if q != pid and v >= 0.5)
    if cov[pid] >= 0.5:
        return ("MERGED_WITH_HIM" if others else "DUPLICATE_OF_HIM"), others
    if others:
        return "OTHER_PERSON", others
    ins = {q: inter(R, L) / max(area(R), 1e-9) for q, L in lab.items()}
    q = max(ins, key=ins.get) if ins else None
    if q is not None and ins[q] >= 0.5:
        return ("PART_OF_HIM" if q == pid else "PART_OF_OTHER"), [q]
    return "NO_LABEL", []


def side_group(s):
    return "goalkeeper" if s in ("GK_A", "GK_B") else "outfield" if s in ("A", "B") else "referee / other"


# ------------------------------------------------------------------ a) replay today's stage, rivals at S and E
inputs, players, gts, sides = {}, [], {}, {}
for c in man["dev"]:
    tdoc = read_json(Path(c["tracks"]).expanduser())
    ddoc = read_json(Path(c["dets"]).expanduser())
    emb = read_json(Path(c["emb"]).expanduser())
    validate_track_embeddings(emb, tdoc)
    _f, gt = load_frozen(ROOT / c["labels"])
    name = Path(c["labels"]).parent.name
    inputs[c["clip"]] = (tdoc, ddoc, emb, name)
    gts[c["clip"]] = (gt, attributions(gt, tdoc))
    sides[c["clip"]] = json.loads((ROOT / c["labels"]).parent.joinpath("teams_v1/sides.json").read_text())["sides"]
    for dp in c["docs"]:
        sel = read_json(Path(dp).expanduser())["selection"]
        players.append((c["clip"], _pid(dp), c["video"], Selection.track_at_frame(sel["track_id"], sel["frame"])))

bridges = {(p[0], p[1]): [] for p in players}
tried = {(p[0], p[1]): set() for p in players}
rival_rows, gap_rows = [], []
for rnd in range(50):
    todo = []
    for clip, pid, video, sel in players:
        tdoc, ddoc, emb, _n = inputs[clip]
        frames, _info = follow(tdoc, sel, cfg, (), emb, None, None, bridges[(clip, pid)], ())
        after = max([b["frame"] for b in bridges[(clip, pid)]] + [-1])
        for g in gaps({"frames": frames}):
            if g["s"] < after or g["s"] in tried[(clip, pid)]:
                continue
            job, why = bridge_job(f"r{rnd:02d}:dev:{clip}:{pid}:{g['s']}", g, tdoc, ddoc, video, 0, bcfg, carry_on=False)
            tried[(clip, pid)].add(g["s"])
            if job is None:
                gap_rows.append({"clip": clip, "player": pid, "s": g["s"], "result": "NOT_ATTEMPTED", "reason": why})
                continue
            todo.append((clip, pid, g, job))
            break
    if not todo:
        break
    for clip, pid, g, job in todo:
        if job_key(job) not in cache:
            raise SystemExit(f"job {job['id']} is not in the cache: the diagnosis runs no SAM 2")
        res = cache[job_key(job)]
        tdoc, ddoc, emb, _n = inputs[clip]
        gt = gts[clip][0]
        names = list(ddoc["class_names"])
        det_at = {d["frame"]: d["detections"] for d in ddoc["frames"]}
        v = verdict(job, res["landing"], res["backward"])
        row = {"clip": clip, "player": pid, "group": side_group(sides[clip].get(pid)), "s": g["s"], "cause": g["cause"],
               "result": "CONFIDENT" if v["confident"] else "ABSTAIN", "reason": v["reason"], "rivals": []}
        ends = [("S", job["s"], job["objects"][0]["box"], [o["box"] for o in job["objects"][1:]])]
        if res["landing"].get("landed"):
            bp = backward_prompts(job, res["landing"])
            ends.append(("E", res["landing"]["frame"], bp[0]["box"], [o["box"] for o in bp[1:]]))
        for where, f, own, rivals in ends:
            dd = person_dets(det_at[f], names)
            hold = holder_ids(tdoc["frames"][f], dd)
            lab = labels_at(gt, f)
            for n, R in enumerate(rivals):
                at = next(k for k, (_i, b) in enumerate(dd) if box_iou(b, R) >= 0.999)
                k, who = kind_of(R, lab, pid)
                has_own = [q for q in who if q != pid and any(box_iou(b, lab[q]) >= 0.5 and m != at
                                                             for m, (_i, b) in enumerate(dd))]
                rr = {"where": where, "frame": f, "n": n, "box": [round(x, 1) for x in R], "tracked": hold[at] is not None,
                      "track": hold[at], "iou_own": round(box_iou(R, own), 4), "overlaps": box_iou(R, own) >= MIN_IOU - 1e-9,
                      "kind": k, "people": who, "others_with_own_box": has_own,
                      "labelled_exact": f in set(gt.frames)}
                row["rivals"].append(rr)
                rival_rows.append({**rr, "clip": clip, "player": pid, "result": row["result"], "reason": row["reason"]})
        row["untracked_overlap"] = sum(1 for r in row["rivals"] if not r["tracked"] and r["overlaps"])
        row["tracked_overlap"] = sum(1 for r in row["rivals"] if r["tracked"] and r["overlaps"])
        gap_rows.append(row)
        if v["confident"]:
            land = res["landing"]
            bridges[(clip, pid)].append({"frame": land["frame"], "track_id": land["track"], "from_track": g["track"],
                                         "last_target_frame": g["s"], "automatic": True,
                                         "evidence": evidence(job, res, v)})


def table(rows):
    t = defaultdict(Counter)
    for r in rows:
        key = ("untracked" if not r["tracked"] else "tracked") + (", overlaps him" if r["overlaps"] else ", no overlap")
        t[f"{r['where']}: {key}"][r["kind"]] += 1
        t[f"{r['where']}: {key}"]["all"] += 1
    return {k: dict(v) for k, v in sorted(t.items())}


tries = [r for r in gap_rows if r["result"] != "NOT_ATTEMPTED"]
abst = [r for r in tries if r["result"] == "ABSTAIN"]
part_a = {"gaps_tried": len(tries), "not_attempted": Counter(r["reason"] for r in gap_rows if r["result"] == "NOT_ATTEMPTED"),
          "results": Counter(f"{r['result']}/{r['reason']}" for r in tries),
          "rivals_prompted": len(rival_rows), "rivals": table(rival_rows),
          "abstains": len(abst),
          "abstains_with_untracked_overlap": Counter(r["reason"] for r in abst if r["untracked_overlap"]),
          "abstains_with_tracked_overlap_only": Counter(r["reason"] for r in abst if not r["untracked_overlap"]
                                                        and r["tracked_overlap"]),
          "confident_with_untracked_overlap": sum(1 for r in tries if r["result"] == "CONFIDENT" and r["untracked_overlap"]),
          "by_group": {grp: {"tried": sum(1 for r in tries if r["group"] == grp),
                             "abstain": sum(1 for r in abst if r["group"] == grp),
                             "abstain_with_untracked_overlap": sum(1 for r in abst if r["group"] == grp and r["untracked_overlap"])}
                       for grp in ("outfield", "goalkeeper", "referee / other")}}

# ------------------------------------------------------------------ b / c) expiry in the picture, offers, pieces
ball = {}
for c in man["dev"]:
    name = Path(c["labels"]).parent.name
    p = Path(a.ball_dir).expanduser() / f"{name}.path_on.json"
    ball[c["clip"]] = {f["frame"]: f for f in read_json(p)["frames"]} if p.exists() else None


def carried(ctx, box, i0, i1):
    """(centre, height) of `box` (frame index i0) carried by the camera to index i1, or (None, reason)."""
    x1, y1, x2, y2 = box
    p0 = np.array([[(x1 + x2) / 2, (y1 + y2) / 2]])
    p, h = p0.copy(), y2 - y1
    for k in range(i0 + 1, i1 + 1):
        cam = ctx.frames[k]["camera"]
        if cam["status"] in ("CUT", "UNKNOWN"):
            return None, "CAMERA_BREAK"
        A = np.asarray(cam["affine"], dtype=float)
        p = apply_affine_points(A, p)
        h *= affine_scale(A)
    if not (0.0 <= p[0, 0] <= ctx.width and 0.0 <= p[0, 1] <= ctx.height):
        return None, "OUT_OF_PICTURE"
    if float(np.hypot(*(p[0] - p0[0]))) > tc.reentry_position_max_pan_frac * ctx.width:
        return None, "PAN"
    return (p[0], h), None


def within_reach(ctx, box, i0, cand, max_gap=True):
    """(True / False / None = cannot judge, detail) for `cand` at its first frame."""
    b = ctx.birth[cand]
    gap = ctx.frames[b]["t"] - ctx.frames[i0]["t"]
    got, why = carried(ctx, box, i0, b)
    if got is None:
        return None, why
    if max_gap and gap > tc.reentry_position_max_gap_s + 1e-9:
        return None, "GAP_TOO_LONG"
    (p, h) = got
    cb = ctx.box_at[(cand, b)]
    d = float(np.hypot((cb[0] + cb[2]) / 2 - p[0], (cb[1] + cb[3]) / 2 - p[1])) / max(h, 1e-9)
    reach = tc.reentry_position_base_h + tc.reentry_position_speed_h_per_s * gap
    return d <= reach + 1e-9, {"d_h": round(d, 3), "reach_h": round(reach, 3), "gap_s": round(gap, 3)}


def position_piece(ctx, lost, i0, cand, now):
    box = ctx.box_at.get((lost, i0)) or next(t["box"] for t in ctx.frames[i0]["tracks"] if t["track_id"] == lost)
    ok, det = within_reach(ctx, box, i0, cand)
    if ok is None:
        return "unavailable", det, []
    if not ok:
        return "disagrees", det, []
    near = []
    for c, b in ctx.birth.items():
        if c in (lost, cand) or not (i0 < b <= now):
            continue
        o, _d = within_reach(ctx, box, i0, c, max_gap=False)
        if o is None or o:
            near.append(c)
    return ("agrees" if not near else "disagrees"), det, near


def nearest_to_ball(frame_row, bf):
    if bf is None or bf["state"] != "SEEN":
        return None
    cx, cy = bf["center"]
    obs = [t for t in frame_row["tracks"] if t["source"] == "OBSERVED"]
    if not obs:
        return None

    def dist(t):
        x1, y1, x2, y2 = t["box"]
        return math.hypot(max(x1 - cx, 0, cx - x2), max(y1 - cy, 0, cy - y2)) / max(y2 - y1, 1e-9)
    t = min(obs, key=dist)
    return t["track_id"], round(dist(t), 3)


ends_rows, offer_rows = [], []
name_to_code = {v[3]: k for k, v in inputs.items()}
ctxs = {k: ReentryContext.of(v[0]) for k, v in inputs.items()}
for p in sorted(Path(a.docs).expanduser().glob("*.target.json")):
    name, pid = p.name.split(".player")[0], p.name.split(".player")[1].split(".target")[0]
    clip = name_to_code[name]
    doc = json.loads(p.read_text())
    gt, attr = gts[clip]
    ctx = ctxs[clip]
    idx = {fr["frame"]: n for n, fr in enumerate(ctx.frames)}
    fps = float(inputs[clip][0]["video"]["fps"])
    state = {fr["frame"]: fr for fr in doc["frames"]}
    grp = side_group(sides[clip].get(pid))
    for e in doc["track_ends"]:
        after = [f for f in gt.frames if f >= e["frame"]]
        in_pic = bool(after) and pid in gt.players.get(after[0], {})
        nxt = next((fr for fr in doc["frames"] if fr["frame"] > e["frame"] and fr["state"] == "TARGET"), None)
        offers = [r for r in doc["relinks"] if r["from_track"] == e["track_id"] and r["evidence"].get("kind") == "reid"]
        last_log = next((x for x in reversed(doc["reentry_log"]) if x["from_track"] == e["track_id"]), None)
        row = {"clip": clip, "player": pid, "group": grp, "track": e["track_id"], "end_frame": e["frame"],
               "end_reason": e["reason"], "labelled_after": len(after), "in_picture": in_pic,
               "target_again": None if nxt is None else [nxt["frame"], nxt["reason"]],
               "offers": len(offers), "last_reentry_reason": None if last_log is None else last_log["reason"]}
        ends_rows.append(row)
        if e["reason"] in ("LEFT_FRAME", "CAMERA_CUT") or not in_pic:
            continue
        for r in offers:
            v, vf, vp = relink_verdict(r, doc["frames"], gt, attr, pid)
            i0, now = idx[r["lost_frame"]], idx[r["proposed_frame"]]
            pos, det, near = position_piece(ctx, r["from_track"], i0, r["to_track"], now)
            b0 = nearest_to_ball(ctx.frames[i0], (ball[clip] or {}).get(r["lost_frame"]))
            b1 = nearest_to_ball(ctx.frames[now], (ball[clip] or {}).get(r["proposed_frame"]))
            bl = "unavailable" if b0 is None or b1 is None else \
                "agrees" if (b0[0] == r["from_track"] and b1[0] == r["to_track"]) else "disagrees"
            ended_by_offer = e["frame"] <= r["proposed_frame"]
            offer_rows.append({"clip": clip, "player": pid, "group": grp, "from": r["from_track"], "to": r["to_track"],
                               "lost_frame": r["lost_frame"], "proposed_frame": r["proposed_frame"],
                               "end_frame": e["frame"], "end_reason": e["reason"], "track_ended_by_offer": ended_by_offer,
                               "gap_s": r["gap_s"], "outcome": r["outcome"], "dropped_reason": r["dropped_reason"],
                               "verdict": v, "verdict_frame": vf, "verdict_player": vp,
                               "similarity": r["evidence"]["similarity"], "combined": r["evidence"]["combined"],
                               "second_combined": r["evidence"]["second_combined"],
                               "margin_ok": r["evidence"]["second_combined"] is None or
                               r["evidence"]["combined"] - r["evidence"]["second_combined"] >= tc.reacquire_min_margin - 1e-9,
                               "position": pos, "position_detail": det, "position_others_in_reach": near,
                               "role_slot": "unavailable", "ball": bl, "ball_detail": [b0, b1]})


def gbin(s):
    return "< 1 s" if s < 1 else "1-3 s" if s <= 3 else "3-10 s"


exp = [r for r in ends_rows if r["end_reason"] not in ("LEFT_FRAME", "CAMERA_CUT") and r["in_picture"]]
part_b = {"track_ends": Counter(r["end_reason"] for r in ends_rows),
          "ends_not_left_frame": sum(1 for r in ends_rows if r["end_reason"] not in ("LEFT_FRAME", "CAMERA_CUT")),
          "expired_in_picture": len(exp),
          "expired_in_picture_by_group": Counter(r["group"] for r in exp),
          "expired_in_picture_target_again": Counter((r["target_again"] or [None, "never"])[1] for r in exp),
          "expired_in_picture_with_offer": sum(1 for r in exp if r["offers"]),
          "expired_in_picture_no_offer_reason": Counter(str(r["last_reentry_reason"]) for r in exp if not r["offers"]),
          "offers": len(offer_rows),
          "offers_by_verdict": Counter(r["verdict"] for r in offer_rows),
          "offers_by_group_verdict": Counter(f"{r['group']}: {r['verdict']}" for r in offer_rows),
          "offers_by_gap_verdict": Counter(f"{gbin(r['gap_s'])}: {r['verdict']}" for r in offer_rows)}
part_c = {piece: Counter(f"{r['verdict']}: {r[piece]}" for r in offer_rows) for piece in ("position", "role_slot", "ball")}
part_c["margin_ok"] = Counter(f"{r['verdict']}: {r['margin_ok']}" for r in offer_rows)
part_c["margin_and_position"] = Counter(f"{r['verdict']}: {r['margin_ok'] and r['position'] == 'agrees'}" for r in offer_rows)
part_c["keeper_slot_documents_on_dev"] = 0
out = {"a": part_a, "b": part_b, "c": part_c, "gap_rows": gap_rows, "rival_rows": rival_rows, "ends_rows": ends_rows,
       "offer_rows": offer_rows}
Path(a.out).write_text(json.dumps(out, indent=1, default=lambda o: dict(o)))
print(json.dumps({"a": part_a, "b": part_b, "c": part_c}, indent=1, default=lambda o: dict(o)))
