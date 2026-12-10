"""Part A diagnosis: where does a labelled player's track break on DEV, and which layer fails first?

    PYTHONPATH=. python records/track_breaks_2026-12-10/diagnose.py --tracks-dir DIR --det-dir DIR --out breaks.json

Read-only. A BREAK: on a labelled frame fa a track X is clearly on player p; on the NEXT labelled frame fb the player
is still labelled but X is not on them. g = the first frame after fa where X is not observed (X ended, hidden or
lost). The player's box on g is interpolated between the two labelled boxes (labels are every few frames). The
first failing layer on g is read from the detections and from the tracker's own `unmatched` decision for X:
  CAMERA             camera status on g is not OK / FIRST
  DETECTOR_MISSED    no detection overlaps the player's box (IoU >= IOU) and none contains it
  DETECTOR_MERGED    no own detection, but a detection contains the player's box (IoA >= IOA) together with another
                     labelled player's box, or is flagged multi-body
  MOTION_GATE        the player's detection exists; the tracker refused it for X on centre / mahalanobis / height
                     (or it lay beyond the logging radius)
  APPEARANCE_VETO    ... refused on appearance only
  LOW_SCORE          ... a low-score detection refused on its IoU
  GIVEN_TO_OTHER     ... passed X's gates but another existing track took it
  REFUSED:<rule>     ... passed X's gates but an ambiguity rule refused the match / recovery
  TRACK_MOVED        X stayed observed to fb but is on another player or on nobody there (no unobserved frame)
  OTHER:<reason>     anything else, with the tracker's reason
IOU / IOA are scoring conventions of this diagnosis, not tracker settings."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from tools.benchmark import load_frozen
from tools.target_score import attributions

IOU, IOA = 0.5, 0.5
CLIPS = {"F02": "FRESH_02_G1_3000_midfield_buildup_passing", "F05": "FRESH_05_G2_5705_midfield_1v1_duel_backpass_keeper",
         "F07": "FRESH_07_G3_1205_midfield_passing_switch", "F08": "FRESH_08_G3_2103_attack_into_box_clearance"}
MOTION = ("centre_ok", "mahalanobis_ok", "height_ok")


def iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = iw * ih
    return i / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i, 1e-9)


def ioa(inner, outer):
    iw = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    ih = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    return iw * ih / max((inner[2] - inner[0]) * (inner[3] - inner[1]), 1e-9)


def lerp(a, b, w):
    return [x + (y - x) * w for x, y in zip(a, b)]


def clip_breaks(short, labels, tracks, det, decisions):
    _frozen, gt = load_frozen(labels)
    attr = attributions(gt, tracks)
    rows = {fr["frame"]: {t["track_id"]: t for t in fr["tracks"]} for fr in tracks["frames"]}
    cam = {fr["frame"]: fr["camera"]["status"] for fr in tracks["frames"]}
    dets = {f["frame"]: f["detections"] for f in det["frames"]}
    born = {}
    for fr in tracks["frames"]:
        for t in fr["tracks"]:
            born.setdefault(t["track_id"], (fr["frame"], t["possible_predecessors"]))
    unm, owner = {}, {}
    for d in decisions:
        if d.get("kind") == "unmatched":
            unm[(d["frame"], d["track_id"])] = d
    for f, rs in rows.items():
        for tid, t in rs.items():
            if t["source"] == "OBSERVED" and t["detection_index"] is not None:
                owner[(f, t["detection_index"])] = tid
    lab = sorted(gt.frames)
    out, steps = [], 0
    for fa, fb in zip(lab, lab[1:]):
        pa, pb = gt.players.get(fa, {}), gt.players.get(fb, {})
        for p in sorted(set(pa) & set(pb)):
            xs = [tid for tid, (q, amb) in attr[fa].items() if q == p and not amb]
            if not xs:
                continue
            steps += 1
            x = xs[0]
            if any(q == p for tid, (q, _amb) in attr[fb].items() if tid == x):
                continue
            est = lambda f, who=p: lerp(gt.players[fa][who], gt.players[fb][who], (f - fa) / (fb - fa))   # noqa: E731
            others = sorted((set(pa) & set(pb)) - {p})
            crowd = max((iou(pa[p], pa[o]) for o in pa if o != p), default=0.0)
            g = next((f for f in range(fa + 1, fb + 1)
                      if x not in rows.get(f, {}) or rows[f][x]["source"] != "OBSERVED"), None)
            after = sorted({tid for tid, (q, _a) in attr[fb].items() if q == p})
            new = [t for t in after if born[t][0] > fa]
            b = {"clip": short, "player": p, "fa": fa, "fb": fb, "track": x, "g": g, "gt_overlap_at_fa": round(crowd, 3),
                 "tracks_on_player_at_fb": after, "new_track_predecessors": {t: born[t][1] for t in new},
                 "ambiguous_spawn_follows": any(len(born[t][1]) >= 2 for t in new)}
            if g is None:
                q = attr[fb].get(x, (None, False))
                b.update(cause="TRACK_MOVED", detail={"track_on_at_fb": q[0], "ambiguous": q[1]})
                out.append(b)
                continue
            box = est(g)
            ds = dets.get(g, [])
            own = max(range(len(ds)), key=lambda i: iou(box, ds[i][:4]), default=None)
            has = own is not None and iou(box, ds[own][:4]) >= IOU
            u = unm.get((g, x))
            b["tracker_reason"] = None if u is None else u["reason"]
            b["track_identity_at_fa"] = rows[fa][x]["identity"]
            if cam.get(g) not in ("OK", "FIRST"):
                b.update(cause="CAMERA", detail={"status": cam.get(g)})
            elif not has:
                holder = [i for i in range(len(ds)) if ioa(box, ds[i][:4]) >= IOA]
                merged = [i for i in holder if bool(ds[i][6]) or any(ioa(est(g, o), ds[i][:4]) >= IOA for o in others)]
                b.update(cause="DETECTOR_MERGED" if merged else "DETECTOR_MISSED",
                         detail={"best_iou": None if own is None else round(iou(box, ds[own][:4]), 3),
                                 "containing_detections": holder, "merged": merged,
                                 "taken_by": [owner.get((g, i)) for i in merged]})
            else:
                c = None if u is None else next((k for k in u["candidates"] if k["detection"] == own), None)
                took = owner.get((g, own))
                d = {"detection": own, "score": ds[own][4], "multi_body": bool(ds[own][6]), "taken_by": took,
                     "taker_is_new": took is not None and born[took][0] == g,
                     "failed": None if c is None else c["failed"],
                     "height_ratio": None if c is None else c["height_ratio"],
                     "dist_h": None if c is None else c["dist_h"], "gate_radius_h": None if c is None else c["gate_radius_h"]}
                if c is None:
                    cause = "MOTION_GATE" if u is not None else "OTHER:no_unmatched_decision"
                elif any(k in c["failed"] for k in MOTION):
                    cause = "MOTION_GATE"
                elif "low_score_iou_ok" in c["failed"]:
                    cause = "LOW_SCORE"
                elif "appearance_veto" in c["failed"]:
                    cause = "APPEARANCE_VETO"
                elif u["reason"].startswith("REFUSED:"):
                    cause = "REFUSED:" + u["reason"].split(":")[-1]
                elif took is not None and born[took][0] < g:
                    cause = "GIVEN_TO_OTHER"
                else:
                    cause = "OTHER:" + u["reason"]
                b.update(cause=cause, detail=d)
            out.append(b)
    return out, steps


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks-dir", required=True)
    ap.add_argument("--det-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    allb, steps = [], {}
    for short, name in CLIPS.items():
        td = Path(a.tracks_dir)
        tracks = json.loads((td / f"{short}.trk.json").read_text())
        det = json.loads((Path(a.det_dir) / f"{short}_local.det.json").read_text())
        dec = [json.loads(l) for l in (td / f"{short}.trk.decisions.jsonl").read_text().splitlines()]
        bs, n = clip_breaks(short, Path("data/labels") / name / "v1", tracks, det, dec)
        allb += bs
        steps[short] = n
    by = Counter(b["cause"] for b in allb)
    per = {c: dict(Counter(b["cause"] for b in allb if b["clip"] == c)) for c in CLIPS}
    doc = {"iou": IOU, "ioa": IOA, "labelled_steps_with_a_clear_track": steps, "breaks": len(allb),
           "by_cause": dict(by.most_common()), "by_clip": per,
           "ambiguous_spawn_follows_by_cause": dict(Counter(b["cause"] for b in allb if b["ambiguous_spawn_follows"])),
           "events": allb}
    Path(a.out).write_text(json.dumps(doc, indent=1, sort_keys=True))
    print(json.dumps({k: doc[k] for k in ("labelled_steps_with_a_clear_track", "breaks", "by_cause", "by_clip",
                                           "ambiguous_spawn_follows_by_cause")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
