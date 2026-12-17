"""Team near the ball, Part A (DECISIONS 2026-12-17), candidates (a) and (b) on DEV, for the near-ball people that are
UNKNOWN today (groups a-g; "no box at all" and two-person boxes cannot be answered). Looking only.

(a) event-local kit vote: the person's box on the moment's frame, followed frame to frame by box overlap alone (the
    one person detection of the next frame with IoU >= link_min_iou; none or two = the chain ends), the track's
    identity state ignored, over +/- event_window_s; cut at the first frame where another detection overlaps the box
    above the clean limit (appearance.clean_max_iou) and at the first frame voting the other team. Kit readings every
    team.sample_every_s (as the team layer samples), clean frames only, camera OK / FIRST, not truncated. The team X
    is the vote of the voting frame nearest the moment; answer X when at least team.min_votes frames vote X and the
    per-bin median of those readings is within team.outlier_distance of X's centre.
(b) as (a), but an overlapped frame does not cut: it gives the partial reading of the uncovered torso band
    (team.partial_min_visible_share / _px), as the team layer reads partial evidence.
Centres: today's, refitted from the match's raw segments with the team layer's own fit; they must reproduce the
teams document's model block (clusters, radii, separation) or the script stops.

    python records/team_near_ball_2026-12-17/candidates.py OUT_DIR TRK_DIR TEAMS_DIR
(OUT_DIR = the near_ball.py dev output: dev_units.json and the segs cache.)
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "records/team_unknown_coverage_v2_2026-12-14"))

import yaml  # noqa: E402

from diagnose import CLIPS, DETS, MATCH, V, raw_segments  # noqa: E402
from spana.appearance import torso_descriptor, torso_descriptor_visible  # noqa: E402
from spana.artifacts import read_json  # noqa: E402
from spana.config import frames_for, load_config  # noqa: E402
from spana.geometry import iou_matrix  # noqa: E402
from spana.teams.classifier import _fit, _vote, hellinger, iter_frames, model_verdict  # noqa: E402
from spana.video import VideoSource  # noqa: E402
from tools.team_score import score_dev  # noqa: E402

NB = yaml.safe_load((ROOT / "config/near_ball.yaml").read_text())
PERSON = ("player", "goalkeeper", "referee")
OK_CAMERA = ("OK", "FIRST")


def centres_of(segs, tcfg, decimals):
    """Today's two kit centres, by classify's own fit (spana/teams/classifier.py), with the model summary."""
    segs = sorted(segs, key=lambda s: s.key)
    elig = [s for s in segs if s.certain and s.eligible(tcfg)]
    desc = {id(s): s.descriptor() for s in elig}
    kept = list(elig)
    for _ in range(tcfg.trim_rounds):
        ca, cb, _a = _fit([desc[id(s)] for s in kept], [len(s.evidence) for s in kept], tcfg.outlier_distance,
                          tcfg.max_kmeans_iter)
        nxt = [s for s in kept if min(hellinger(desc[id(s)], ca), hellinger(desc[id(s)], cb)) <= tcfg.outlier_distance]
        if len(nxt) == len(kept) or len(nxt) < 2:
            break
        kept = nxt
    ca, cb, assign = _fit([desc[id(s)] for s in kept], [len(s.evidence) for s in kept], tcfg.outlier_distance,
                          tcfg.max_kmeans_iter)
    members = {0: [s for s, a in zip(kept, assign) if a == 0 and hellinger(desc[id(s)], ca) <= tcfg.outlier_distance],
               1: [s for s, a in zip(kept, assign) if a == 1 and hellinger(desc[id(s)], cb) <= tcfg.outlier_distance]}
    first = min((s for c in (0, 1) for s in members[c]), key=lambda s: s.key, default=None)
    if first is not None and first in members[1]:
        ca, cb, members = cb, ca, {0: members[1], 1: members[0]}
    r = lambda v: round(float(v), decimals)   # noqa: E731
    radii = [max((hellinger(desc[id(s)], cen) for s in members[c]), default=0.0) for c, cen in ((0, ca), (1, cb))]
    summ = {"separation": r(hellinger(ca, cb)),
            "clusters": [{"label": lab, "segments": len(members[c]), "evidence_frames": sum(len(s.evidence)
                                                                                           for s in members[c]),
                          "radius": r(radii[c])} for c, lab in ((0, "TEAM_A"), (1, "TEAM_B"))]}
    if model_verdict(hellinger(ca, cb), radii, (len(members[0]), len(members[1])), tcfg) is not None:
        raise SystemExit("the refitted model is not FITTED")
    return (ca, cb), summ


def person_rows(det_frame, names):
    return [k for k, r in enumerate(det_frame) if names[int(r[5])] in PERSON]


def chain(start_box, f0, det, names, fps, cfg, overlap_cuts: bool):
    """{frame: (detection row index, box, overlapped)} of the box followed by overlap alone from f0, both ways."""
    w = frames_for(NB["event_window_s"], fps)
    out = {}
    for direction in (1, -1):
        box, f = start_box, f0
        while abs(f - f0) <= w:
            rows = det.get(f, [])
            ks = person_rows(rows, names)
            if not ks:
                break
            bs = np.asarray([rows[k][:4] for k in ks], dtype=float)
            ious = iou_matrix(np.asarray([box], dtype=float), bs)[0]
            hit = [j for j in range(len(ks)) if ious[j] >= NB["link_min_iou"]]
            if len(hit) != 1:
                break
            j = hit[0]
            k = ks[j]
            others = [rows[x][:4] for x in range(len(rows)) if x != k]
            ov = iou_matrix(bs[j:j + 1], np.asarray(others, dtype=float))[0].max() if others else 0.0
            over = bool(ov > cfg.appearance.clean_max_iou)
            if over and overlap_cuts:
                break
            out[f] = (k, [float(x) for x in rows[k][:4]], over)
            box = out[f][1]
            f += direction
    return out


def answer(f0, readings, centres, tcfg):
    """(team or None, why, votes) from {frame: reading}; X = the vote nearest f0; each direction cut at the first
    vote for the other team."""
    votes = {f: _vote(u, centres, tcfg) for f, u in readings.items()}
    voting = sorted((abs(f - f0), f) for f, v in votes.items() if v != "abstain")
    if not voting:
        return None, "NO_VOTE", {}
    x = votes[voting[0][1]]
    keep = []
    for direction in (1, -1):
        fs = sorted((f for f in votes if (f - f0) * direction >= 0 and not (direction == -1 and f == f0)),
                    key=lambda f: abs(f - f0))
        for f in fs:
            if votes[f] not in ("abstain", x):
                break
            if votes[f] == x:
                keep.append(f)
    if len(keep) < tcfg.min_votes:
        return None, "TOO_FEW_VOTES", {"x": x, "n": len(keep)}
    med = np.median(np.stack([readings[f] ** 2 for f in keep]), axis=0)
    med = np.sqrt(med / med.sum()) if med.sum() > 0 else med
    cen = centres[0] if x == "TEAM_A" else centres[1]
    d = hellinger(med, cen)
    if d > tcfg.outlier_distance:
        return None, "MEDIAN_OUTSIDE_KIT", {"x": x, "n": len(keep), "dist": round(d, 3)}
    return x, "ANSWER", {"x": x, "n": len(keep), "dist": round(d, 3)}


def main(out: Path, trk: Path, teams_dir: Path) -> None:
    cfg = load_config(ROOT / "config/default.yaml")
    tcfg, acfg = cfg.team, cfg.appearance
    units = json.loads((out / "dev_units.json").read_text())
    todo = [u for u in units if u["group"] not in ("answered", "h_no_box", "h_shared_box")]
    cache = out / "segs"
    centres, perms, checks = {}, {}, {}
    raws = {}
    for c, clip in CLIPS.items():
        raws[c] = raw_segments(cache, clip, str(V / f"{clip}.mp4"), read_json(trk / f"{c}.trk.json"),
                               read_json(DETS / f"{c}_local.det.json"), cfg)
    for m in sorted(set(MATCH.values())):
        teams = read_json(teams_dir / f"{m}.teams.json")
        cs = [c for c in CLIPS if MATCH[c] == m]
        centres[m], summ = centres_of([s for c in cs for s in raws[c]], tcfg, cfg.output.score_decimals)
        same = (summ["separation"] == teams["model"]["separation"] and summ["clusters"] == teams["model"]["clusters"])
        checks[m] = {"refit": summ, "document": {"separation": teams["model"]["separation"],
                                                 "clusters": teams["model"]["clusters"]}, "identical": same}
        if not same:
            raise SystemExit(f"{m}: refitted centres do not reproduce the document's model: {checks[m]}")
        perms[m] = score_dev(teams, [(ROOT / "data/labels" / CLIPS[c] / "v1", read_json(trk / f"{c}.trk.json"))
                                     for c in cs])["permutation"]
    results = []
    for c, clip in CLIPS.items():
        tdoc = read_json(trk / f"{c}.trk.json")
        ddoc = read_json(DETS / f"{c}_local.det.json")
        names = list(ddoc["class_names"])
        det = {d["frame"]: d["detections"] for d in ddoc["frames"]}
        cams = {fr["frame"]: fr["camera"]["status"] for fr in tdoc["frames"]}
        rows = {fr["frame"]: {r["track_id"]: r for r in fr["tracks"]} for fr in tdoc["frames"]}
        fps = float(tdoc["video"]["fps"])
        step = frames_for(tcfg.sample_every_s, fps)
        mine = [u for u in todo if u["clip"] == c]
        need = defaultdict(list)        # frame -> [(unit index, variant, det row, box, partial)]
        chains = {}
        for n, u in enumerate(mine):
            box = rows[u["frame"]][u["track"]]["box"]
            for variant, cuts in (("a", True), ("b", False)):
                ch = chain(box, u["frame"], det, names, fps, cfg, cuts)
                chains[(n, variant)] = ch
                for f, (k, b, over) in ch.items():
                    if (f - u["frame"]) % step or cams.get(f) not in OK_CAMERA or bool(det[f][k][6]):
                        continue
                    need[f].append((n, variant, k, b, over))
        reads = defaultdict(dict)
        for fi, img in iter_frames(VideoSource(str(V / f"{clip}.mp4")), min(need), max(need)):
            for n, variant, k, b, over in need.get(fi, ()):
                rows_f = det[fi]
                if not over:
                    h = torso_descriptor(img, b, acfg)
                    if h is not None:
                        reads[(n, variant)][fi] = np.sqrt(h)
                elif variant == "b":
                    v = torso_descriptor_visible(img, b, [x[:4] for j, x in enumerate(rows_f) if j != k], acfg,
                                                 tcfg.partial_min_visible_share, tcfg.partial_min_visible_px)
                    if v is not None:
                        reads[(n, variant)][fi] = np.sqrt(v[0])
        for n, u in enumerate(mine):
            m = MATCH[c]
            for variant in ("a", "b"):
                x, why, info = answer(u["frame"], reads[(n, variant)], centres[m], tcfg)
                res = {**{k: u[k] for k in ("clip", "frame", "rank", "player", "side", "track", "group", "crowd")},
                       "variant": variant, "answer": x, "why": why, **info,
                       "chain_frames": len(chains[(n, variant)]), "readings": len(reads[(n, variant)])}
                if x is not None:
                    res["right"] = u["side"] in ("A", "B") and perms[m][u["side"]] == x
                    res["on_non_player"] = u["side"] not in ("A", "B")
                results.append(res)
    summary = {"centres_check": checks, "candidates": {}}
    for variant in ("a", "b"):
        rs = [r for r in results if r["variant"] == variant]
        ans = [r for r in rs if r["answer"] is not None]
        summary["candidates"][variant] = {
            "unknown_near_ball_people_tried": len(rs), "answered": len(ans),
            "right": sum(1 for r in ans if r["right"]),
            "wrong": sum(1 for r in ans if not r["right"] and not r["on_non_player"]),
            "on_non_player": sum(1 for r in ans if r["on_non_player"]),
            "by_rank": {k: dict(Counter(("right" if r["right"] else "non_player" if r["on_non_player"] else "wrong")
                                        for r in ans if r["rank"] == k)) for k in ("nearest", "second", "third")},
            "by_clip": {c: dict(Counter(("right" if r["right"] else "non_player" if r["on_non_player"] else "wrong")
                                        for r in ans if r["clip"] == c)) for c in CLIPS},
            "by_group": dict(Counter(r["group"] for r in ans)),
            "not_answered_why": dict(Counter(r["why"] for r in rs if r["answer"] is None))}
    (out / "candidates.json").write_text(json.dumps({"summary": summary, "results": results}, indent=1))
    print(json.dumps(summary["candidates"], indent=1))
    print({m: v["identical"] for m, v in checks.items()})


if __name__ == "__main__":
    main(Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser(), Path(sys.argv[3]).expanduser())
