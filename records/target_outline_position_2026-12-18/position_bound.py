"""Part B (measurement only, no GPU): what a PERFECT position could separate. The frozen labels stand in for a perfect
position of every person; his last position (the centre of his TARGET box at S) is carried by the stored per-frame
camera transforms. Definitions and numbers: RECORD.md "Priors", config/target_outline.yaml.

    python position_bound.py MANIFEST CASES.json DIAGNOSIS.json TODAY_DOCS_DIR VIDEO_DIR OUT.json
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from spana.artifacts import read_json  # noqa: E402
from spana.config import load_config as spana_config  # noqa: E402
from tools.benchmark import load_frozen  # noqa: E402
from tools.target_bridge_plan import gap_bin  # noqa: E402
from tools.target_outline_plan import carry_point, reach_count  # noqa: E402
from tools.target_score import attributions  # noqa: E402

MAN, CASES, DIAG, DOCS, VID, OUT = sys.argv[1:7]
P = yaml.safe_load((ROOT / "config/target_outline.yaml").read_text())
tc = spana_config(ROOT / "config/default.yaml").target
assert (P["reach_base_h"], P["reach_speed_h_per_s"]) == (tc.reentry_position_base_h, tc.reentry_position_speed_h_per_s)
man = json.loads(Path(MAN).read_text())
BREAK = ("CUT", "UNKNOWN")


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
    name = Path(c["labels"]).parent.name
    sides = json.loads((ROOT / c["labels"]).parent.joinpath("teams_v1/sides.json").read_text())["sides"]
    clips[c["clip"]] = dict(tdoc=tdoc, gt=gt, attr=attributions(gt, tdoc), name=name, sides=sides,
                            fps=float(tdoc["video"]["fps"]), dets=c["dets"],
                            fr={f["frame"]: f for f in tdoc["frames"]})


def today(clip, pid):
    return json.loads((Path(DOCS).expanduser() / f"{clips[clip]['name']}.player{pid}.target.json").read_text())


# ------------------------------------------------------------------ cases
cases = {}
for c in json.loads(Path(CASES).expanduser().read_text()):
    if c["kind"] == "today" and c["reason"] == "OUT_OF_PICTURE":
        cases[(c["clip"], c["player"], c["s"])] = {"kinds": ["OUT_OF_PICTURE"]}
diag = json.loads(Path(DIAG).read_text())
expiries = [e for e in diag["ends_rows"] if e["end_reason"] != "LEFT_FRAME" and e["in_picture"] and not e["target_again"]]
for e in expiries:
    doc = today(e["clip"], e["player"])
    s = max((f["frame"] for f in doc["frames"] if f["state"] == "TARGET" and f["track_id"] == e["track"]
             and f["frame"] <= e["end_frame"]), default=None)
    never = s is None
    if never:      # he was never TARGET on this track (unsure from the selection on): its last observed box stands in
        s = max(f["frame"] for f in clips[e["clip"]]["tdoc"]["frames"] if f["frame"] <= e["end_frame"]
                and any(t["track_id"] == e["track"] and t["source"] == "OBSERVED" for t in f["tracks"]))
    m = cases.setdefault((e["clip"], e["player"], s), {"kinds": []})
    m["kinds"].append("EXPIRED_IN_PICTURE")
    m["track"], m["never_target"] = e["track"], never

rows = []
for (clip, pid, s), meta in sorted(cases.items()):
    C = clips[clip]
    gt, attr, fps = C["gt"], C["attr"], C["fps"]
    doc = {f["frame"]: f for f in today(clip, pid)["frames"]}
    after = [f for f in gt.frames if f > s]
    with_him = [f for f in after if pid in gt.players.get(f, {})]
    row = {"clip": clip, "player": pid, "s": s, "kinds": meta["kinds"], "group": group(C["sides"].get(pid)),
           "labelled_again": bool(with_him)}
    expired = "EXPIRED_IN_PICTURE" in meta["kinds"]
    absent = [f for f in after if pid not in gt.players.get(f, {})]
    start = s if (expired or not absent) else absent[0]
    back = [f for f in with_him if f > start]
    row["left_and_came_back"] = bool(absent) and not expired and bool(back)
    if not back:
        row["status"] = "NOT_LABELLED_AGAIN"
        rows.append(row)
        continue
    first = back[0]
    boxed = [f for f in back if any(p == pid and not amb for p, amb in attr[f].values())]
    row["first_labelled"] = first
    if not boxed:
        row["status"] = "NO_TRACKER_BOX_ON_HIM_AGAIN"
        rows.append(row)
        continue
    r = boxed[0]
    sbox = doc[s]["box"] if doc[s]["state"] == "TARGET" else next(
        t["box"] for t in C["fr"][s]["tracks"] if t["track_id"] == meta["track"])
    row["never_target"] = bool(meta.get("never_target"))
    aff = []
    for k in range(s + 1, r + 1):
        cam = C["fr"][k]["camera"]
        aff.append(None if cam["status"] in BREAK or cam["affine"] is None and cam["status"] != "FIRST" else cam["affine"])
    carried = carry_point(centre(sbox), sbox[3] - sbox[1], aff)
    gap_s = (r - s) / fps
    row.update(r=r, gap_s=round(gap_s, 3), gap_bin=gap_bin(gap_s, P["gap_bins_s"]), crowd=size_of(gt, r, pid),
               today_target_at_r=doc[r]["state"] == "TARGET")
    if carried is None:
        row["status"] = "CAMERA_BREAK"
        rows.append(row)
        continue
    people = {q: centre(b) for q, b in gt.players[r].items()}
    side = C["sides"].get(pid)
    same = [q for q in people if q != pid and C["sides"].get(q) == side]
    args = (carried[:2], carried[2], gap_s, people, pid, P["reach_base_h"], P["reach_speed_h_per_s"], P["separate_margin_h"])
    row["all"] = reach_count(*args)
    row["same_side"] = reach_count(*args, only=same)
    row["status"] = "MEASURED"
    row["inside_picture"] = 0 <= carried[0] <= C["tdoc"]["video"]["width"] and 0 <= carried[1] <= C["tdoc"]["video"]["height"]
    rows.append(row)

# ------------------------------------------------------------------ drift of the camera estimate
import cv2  # noqa: E402

drift = []
for clip, C in clips.items():
    vp = Path(VID).expanduser() / f"{C['name']}.mp4"
    ddoc = read_json(Path(C["dets"]).expanduser())
    det_at = {d["frame"]: d["detections"] for d in ddoc["frames"]}
    cap = cv2.VideoCapture(str(vp))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = C["fps"]
    W, H = C["tdoc"]["video"]["width"], C["tdoc"]["video"]["height"]
    heights = [b[3] - b[1] for f in C["gt"].frames for b in C["gt"].players.get(f, {}).values()]
    hmed = float(np.median(heights))
    starts = list(range(0, n, int(round(fps))))
    need = sorted({f for t in starts for f in [t] + [t + int(round(sp * fps)) for sp in P["drift_spans_s"]] if f < n
                   and f in C["fr"]})
    orb = cv2.ORB_create(4000)
    feats, f = {}, 0
    while f <= (need[-1] if need else -1):
        ok, img = cap.read()
        if not ok:
            break
        if f in need:
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            m = np.full(g.shape, 255, np.uint8)
            for d in det_at.get(f, []):
                m[max(0, int(d[1])):int(d[3]) + 1, max(0, int(d[0])):int(d[2]) + 1] = 0
            feats[f] = orb.detectAndCompute(g, m)
        f += 1
    cap.release()
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    pts = np.array([[W / 2, H / 2], [W / 4, H / 4], [3 * W / 4, H / 4], [W / 4, 3 * H / 4], [3 * W / 4, 3 * H / 4]])
    for t in starts:
        for sp in P["drift_spans_s"]:
            u = t + int(round(sp * fps))
            if t not in feats or u not in feats:
                continue
            row = {"clip": clip, "t": t, "span_s": sp}
            M, broken = np.eye(3), False
            for k in range(t + 1, u + 1):
                cam = C["fr"][k]["camera"]
                if cam["status"] in BREAK or cam["affine"] is None:
                    broken = True
                    break
                M = np.vstack([np.array(cam["affine"], float), [0, 0, 1]]) @ M
            (ka, da), (kb, db) = feats[t], feats[u]
            A = None
            if da is not None and db is not None and len(ka) and len(kb):
                mt = bf.match(da, db)
                # the broadcast graphics do not move with the camera: when the chain says the picture moved, matches
                # that stay in place are graphics, not the ground (found on the first run: 1,000 "inliers" at zero
                # motion); they are left out before RANSAC
                if not broken and math.hypot(M[0, 2] + (M[0, 0] - 1) * W / 2 + M[0, 1] * H / 2,
                                             M[1, 2] + M[1, 0] * W / 2 + (M[1, 1] - 1) * H / 2) >= 5.0:
                    mt = [x for x in mt if math.dist(ka[x.queryIdx].pt, kb[x.trainIdx].pt) >= 2.0]
                if len(mt) >= P["drift_min_inliers"]:
                    A, inl = cv2.estimateAffinePartial2D(np.float32([ka[x.queryIdx].pt for x in mt]),
                                                         np.float32([kb[x.trainIdx].pt for x in mt]), method=cv2.RANSAC,
                                                         ransacReprojThreshold=3.0)
                    row["inliers"] = int(inl.sum()) if inl is not None else 0
                    if A is None or row["inliers"] < P["drift_min_inliers"]:
                        A = None
            row["status"] = "CAMERA_BREAK" if broken else "NO_DIRECT_MATCH" if A is None else "MEASURED"
            if row["status"] == "MEASURED":
                a = (M[:2, :2] @ pts.T).T + M[:2, 2]
                b = (A[:, :2] @ pts.T).T + A[:, 2]
                row["drift_h"] = float(np.mean(np.hypot(*(a - b).T))) / hmed
                row["pan_frac"] = float(np.hypot(*(A[:, 2]))) / W
            drift.append(row)

# ------------------------------------------------------------------ summary
meas = [r for r in rows if r["status"] == "MEASURED"]


def tab(key):
    out = defaultdict(Counter)
    for r in meas:
        k = key(r)
        out[k]["cases"] += 1
        out[k]["separated_alone"] += r["all"]["separated"]
        out[k]["separated_with_team"] += r["same_side"]["separated"]
        out[k]["he_is_out_of_reach"] += not r["all"]["in_reach"]
    return {k: dict(v) for k, v in sorted(out.items())}


slack = sorted(r["all"]["slack_h"] for r in meas if r["all"]["separated"] and r["all"]["slack_h"] is not None)
slack_t = sorted(r["same_side"]["slack_h"] for r in meas if r["same_side"]["separated"] and r["same_side"]["slack_h"] is not None)
dsum = {}
for sp in P["drift_spans_s"]:
    dd = [d for d in drift if d["span_s"] == sp]
    v = sorted(d["drift_h"] for d in dd if d["status"] == "MEASURED")
    dsum[str(sp)] = {"tried": len(dd), "measured": len(v), "status": dict(Counter(d["status"] for d in dd)),
                     "median_h": float(np.median(v)) if v else None, "p90_h": float(np.percentile(v, 90)) if v else None,
                     "max_h": v[-1] if v else None}


def q(v, p):
    return float(np.percentile(v, p)) if v else None


summary = {"cases": len(rows), "by_kind": dict(Counter("+".join(r["kinds"]) for r in rows)),
           "status": dict(Counter(r["status"] for r in rows)),
           "status_by_kind": {k: dict(Counter(r["status"] for r in rows if "+".join(r["kinds"]) == k))
                              for k in sorted({"+".join(r["kinds"]) for r in rows})},
           "measured": len(meas), "separated_alone": sum(r["all"]["separated"] for r in meas),
           "separated_with_team": sum(r["same_side"]["separated"] for r in meas),
           "only_with_team": sum(r["same_side"]["separated"] and not r["all"]["separated"] for r in meas),
           "he_is_out_of_reach": sum(not r["all"]["in_reach"] for r in meas),
           "today_already_target_at_r": sum(r["today_target_at_r"] for r in meas),
           "by_gap": tab(lambda r: r["gap_bin"]), "by_crowd": tab(lambda r: r["crowd"]),
           "by_kind_measured": tab(lambda r: "+".join(r["kinds"])), "by_group": tab(lambda r: r["group"]),
           "others_in_reach_all": dict(Counter(r["all"]["others_in_reach"] for r in meas)),
           "others_in_reach_same_side": dict(Counter(r["same_side"]["others_in_reach"] for r in meas)),
           "slack_h_alone": {"n": len(slack), "min": slack[0] if slack else None, "p10": q(slack, 10), "median": q(slack, 50)},
           "slack_h_with_team": {"n": len(slack_t), "min": slack_t[0] if slack_t else None, "p10": q(slack_t, 10),
                                 "median": q(slack_t, 50)},
           "drift": dsum}
Path(OUT).write_text(json.dumps({"summary": summary, "rows": rows, "drift_rows": drift}, indent=1))
print(json.dumps(summary, indent=1))
