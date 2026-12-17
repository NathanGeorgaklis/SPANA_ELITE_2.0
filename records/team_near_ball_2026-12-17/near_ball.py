"""Team near the ball, Part A (DECISIONS 2026-12-17), DEV: on every frame with player labels and a VISIBLE ball label,
the three labelled people nearest the ball, today's team / role answer on each, right or wrong against the frozen
side labels, and the first reason when UNKNOWN (groups a-g of records/team_unknown_coverage_v2_2026-12-14, plus h:
no box at all / the box holds two labelled people). Looking only: nothing in spana/ or config/ changes.

    python records/team_near_ball_2026-12-17/near_ball.py dev OUT_DIR TRK_DIR TEAMS_DIR

TRK_DIR holds F02/F05/F07/F08 .trk.json (the adopted tracks); TEAMS_DIR the DEV_G1/G2/G3 .teams.json made from them.
Priors: config/near_ball.yaml (nearest_n, near_radius_h).
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "records/team_unknown_coverage_v2_2026-12-14"))

import yaml  # noqa: E402

from diagnose import CLIPS, DETS, MATCH, V, Grouper, raw_segments  # noqa: E402
from spana.artifacts import read_json  # noqa: E402
from spana.ball_labels import load_frozen as load_ball  # noqa: E402
from spana.config import load_config  # noqa: E402
from spana.records import TeamLabel  # noqa: E402
from tools.benchmark import load_frozen  # noqa: E402
from tools.target_score import attributions  # noqa: E402
from tools.team_score import _label, _labels_by_track, _truth, load_sides, score_dev  # noqa: E402

NB = yaml.safe_load((ROOT / "config/near_ball.yaml").read_text())
RANKS = ("nearest", "second", "third")


def latest_ball(clip: str) -> Path:
    vs = sorted((ROOT / "data/ball_labels" / clip).glob("v*"), key=lambda p: int(p.name[1:]))
    return vs[-1]


def dist_h(ball, box) -> float:
    """Distance from the ball box centre to the person's box (0 inside), in that person's box heights."""
    cx, cy = (ball[0] + ball[2]) / 2.0, (ball[1] + ball[3]) / 2.0
    dx = max(box[0] - cx, 0.0, cx - box[2])
    dy = max(box[1] - cy, 0.0, cy - box[3])
    return math.hypot(dx, dy) / max(1e-6, box[3] - box[1])


def crowd_bin(n: int) -> str:
    return "0" if n == 0 else "1" if n == 1 else "2-3" if n <= 3 else "4+"


def moments(clip: str, gt, balls) -> list:
    """(frame, ball box, people sorted by distance [(pid, dist_h)], crowd at the ball)."""
    out = []
    for f in sorted(gt.frames):
        b = balls.get(f)
        if b is None or b.state != "VISIBLE":
            continue
        ppl = sorted(((dist_h(b.box, box), pid) for pid, box in gt.players.get(f, {}).items()), key=lambda x: (x[0], x[1]))
        out.append((f, b.box, [(p, d) for d, p in ppl], sum(1 for d, _ in ppl if d <= NB["near_radius_h"])))
    return out


def dev(out: Path, trk: Path, teams_dir: Path) -> None:
    cfg = load_config(ROOT / "config/default.yaml")
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "segs"
    cache.mkdir(exist_ok=True)
    perms, v12s = {}, {}
    for m in sorted(set(MATCH.values())):
        teams = read_json(teams_dir / f"{m}.teams.json")
        cl = [(ROOT / "data/labels" / CLIPS[c] / "v1", read_json(trk / f"{c}.trk.json")) for c in CLIPS if MATCH[c] == m]
        perms[m] = score_dev(teams, cl)["permutation"]
        v12s[m] = teams["schema_version"] not in ("1.0.0", "1.1.0")
    units = []
    for c, clip in CLIPS.items():
        tdoc = read_json(trk / f"{c}.trk.json")
        ddoc = read_json(DETS / f"{c}_local.det.json")
        teams = read_json(teams_dir / f"{MATCH[c]}.teams.json")
        raw = raw_segments(cache, clip, str(V / f"{clip}.mp4"), tdoc, ddoc, cfg)
        grp = Grouper(teams, clip, raw)
        segs = _labels_by_track(teams, clip)
        _fz, gt = load_frozen(ROOT / "data/labels" / clip / "v1")
        _s, sides = load_sides(ROOT / "data/labels" / clip / "v1")
        bdir = latest_ball(clip)
        _rec, balls = load_ball(bdir)
        attr = attributions(gt, tdoc)
        rows = {fr["frame"]: {r["track_id"]: r for r in fr["tracks"]} for fr in tdoc["frames"]}
        for f, ball, ppl, crowd in moments(clip, gt, balls):
            by_pid = defaultdict(list)
            for tid, (pid, amb) in attr[f].items():
                if pid is not None:
                    by_pid[pid].append((tid, amb))
            for rank, (pid, d) in zip(RANKS, ppl[:int(NB["nearest_n"])]):
                side = sides[pid]
                u = {"clip": c, "frame": f, "rank": rank, "player": pid, "side": side, "dist_h": round(d, 3),
                     "crowd": crowd_bin(crowd), "ball_version": bdir.name}
                hit = by_pid.get(pid, [])
                clean = [t for t, amb in hit if not amb]
                if not clean:
                    u.update(track=None, pred=TeamLabel.UNKNOWN.value, group="h_shared_box" if hit else "h_no_box")
                    units.append(u)
                    continue
                tid = clean[0]
                pred, why = _label(segs, tid, f)
                u.update(track=tid, pred=pred, reason=why)
                if pred != TeamLabel.UNKNOWN.value:
                    truth = _truth(side, perms[MATCH[c]], v12s[MATCH[c]])
                    u["group"] = "answered"
                    u["right"] = pred == truth
                    u["on_non_player"] = side not in ("A", "B") and pred in ("TEAM_A", "TEAM_B")
                else:
                    g = grp.group(rows[f][tid], f)
                    u["group"] = "g" if side not in ("A", "B") else g
                units.append(u)
    (out / "dev_units.json").write_text(json.dumps(units))
    res = summary(units)
    (out / "dev_summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["all"], indent=1))


def _sum(us) -> dict:
    ans = [u for u in us if u["group"] == "answered"]
    team = [u for u in us if u["side"] in ("A", "B")]
    team_ans = [u for u in team if u["group"] == "answered"]
    return {"people": len(us), "answered": len(ans), "wrong": sum(1 for u in ans if not u["right"]),
            "on_non_player": sum(1 for u in ans if u["on_non_player"]),
            "coverage": round(len(ans) / len(us), 4) if us else None,
            "team_players": len(team), "team_players_answered": len(team_ans),
            "team_player_coverage": round(len(team_ans) / len(team), 4) if team else None,
            "unknown_groups": dict(sorted(Counter(u["group"] for u in us if u["group"] != "answered").items()))}


def summary(units) -> dict:
    out = {"all": {r: _sum([u for u in units if u["rank"] == r]) for r in RANKS}}
    out["all"]["three"] = _sum(units)
    out["moments"] = {c: len({u["frame"] for u in units if u["clip"] == c}) for c in CLIPS}
    out["per_clip"] = {c: {r: _sum([u for u in units if u["clip"] == c and u["rank"] == r]) for r in RANKS}
                       for c in CLIPS}
    out["by_crowd"] = {b: {r: _sum([u for u in units if u["crowd"] == b and u["rank"] == r]) for r in RANKS}
                       for b in ("0", "1", "2-3", "4+")}
    return out


def demo(out: Path, half: Path, teams_path: Path, path_doc: Path) -> None:
    """Looking only (no labels): on every SEEN frame of the ball path, the three observed track boxes nearest the
    ball (distance from the ball centre to the box, in box heights), today's answer and the first reason when UNKNOWN.
    A keeper slot's HELD rows count as answered (drawn GK); (g) is a proxy: the detector calls the track referee /
    goalkeeper on at least team.role_min_share of its observed rows (the grass proxy of the earlier record is not
    used here)."""
    import pickle
    cfg = load_config(ROOT / "config/default.yaml")
    clip = "DEV_G2_2730_180s"
    tdoc = read_json(half / "tracks" / f"{clip}.tracks.json")
    ddoc = read_json(half / "modal/DEMO" / f"{clip}.det.json")
    teams = read_json(teams_path)
    keepers = read_json(half / "keepers.json")
    path = read_json(path_doc)
    if path["video"]["sha256"] != tdoc["video"]["sha256"]:
        raise SystemExit("the ball path is of another video")
    # our own cache, written by the settle-fix run on this machine (records/track_settle_split_fix_2026-12-15)
    _meta, raw = pickle.load(open(half / "segs" / f"{clip}.pkl", "rb"))
    grp = Grouper(teams, clip, raw)
    segs = _labels_by_track(teams, clip)
    held = set()
    slots = keepers["slots"].values() if isinstance(keepers["slots"], dict) else keepers["slots"]
    for slot in slots:
        for run in slot["timeline"]:
            if run["piece"] == clip and run["state"] == "HELD":
                held.update((f, run["track_id"]) for f in range(run["frame"], run["frame_end"] + 1))
    names = list(ddoc["class_names"])
    det = {fr["frame"]: fr["detections"] for fr in ddoc["frames"]}
    cls, obs = defaultdict(Counter), Counter()
    for fr in tdoc["frames"]:
        for r in fr["tracks"]:
            if r["source"] == "OBSERVED" and r["detection_index"] is not None:
                obs[r["track_id"]] += 1
                cls[r["track_id"]][names[det[fr["frame"]][r["detection_index"]][5]]] += 1
    share = cfg.team.role_min_share
    proxy_np = {t: (cls[t].get(cfg.team.referee_class, 0) + cls[t].get(cfg.team.goalkeeper_class, 0)) / n >= share
                for t, n in obs.items()}
    units = []
    for pf in path["frames"]:
        if pf["state"] != "SEEN":
            continue
        f = pf["frame"]
        cx, cy = pf["center"]
        ball = [cx, cy, cx, cy]
        ppl = sorted((dist_h(ball, r["box"]), r["track_id"], r) for r in tdoc["frames"][f]["tracks"]
                     if r["source"] == "OBSERVED")
        crowd = sum(1 for d, _t, _r in ppl if d <= NB["near_radius_h"])
        for rank, (d, tid, r) in zip(RANKS, ppl[:int(NB["nearest_n"])]):
            pred, _why = _label(segs, tid, f)
            if (f, tid) in held:
                g = "answered_keeper_slot"
            elif pred != TeamLabel.UNKNOWN.value:
                g = "answered"
            else:
                g = grp.group(r, f)
                if proxy_np.get(tid):
                    g = "g_proxy"
            units.append({"frame": f, "rank": rank, "track": tid, "dist_h": round(d, 3), "crowd": crowd_bin(crowd),
                          "pred": pred, "group": g})
    fps = float(tdoc["video"]["fps"])
    res = {"seen_frames": sum(1 for pf in path["frames"] if pf["state"] == "SEEN"), "fps": fps}
    for k in RANKS + ("three",):
        us = [u for u in units if k == "three" or u["rank"] == k]
        a = sum(1 for u in us if u["group"].startswith("answered"))
        res[k] = {"boxes": len(us), "answered": a, "coverage": round(a / len(us), 4) if us else None,
                  "seconds_unknown": round((len(us) - a) / fps, 1),
                  "unknown_groups": dict(sorted(Counter(u["group"] for u in us
                                                        if not u["group"].startswith("answered")).items()))}
    res["by_crowd_nearest"] = {b: {"boxes": len(us), "coverage": round(sum(1 for u in us if u["group"].startswith(
        "answered")) / len(us), 4) if us else None} for b in ("0", "1", "2-3", "4+")
        for us in [[u for u in units if u["crowd"] == b and u["rank"] == "nearest"]]}
    (out / "demo_summary.json").write_text(json.dumps(res, indent=1))
    (out / "demo_units.json").write_text(json.dumps(units))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "dev":
        dev(Path(sys.argv[2]).expanduser(), Path(sys.argv[3]).expanduser(), Path(sys.argv[4]).expanduser())
    elif cmd == "demo":
        demo(*(Path(x).expanduser() for x in sys.argv[2:6]))
