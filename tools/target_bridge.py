"""Target through crowds, Part A (DECISIONS 2026-12-17): diagnosis and the target-only SAM 2 bridge, measured on DEV.

    python -m tools.target_bridge prepare --manifest M.json --out DIR      # gaps.json + jobs.json
    python -m modal run -m tools.modal_target_bridge --jobs DIR/jobs.json --out DIR/results.json
    python -m tools.target_bridge score --manifest M.json --dir DIR       # DIR/score.json, tables printed

The manifest names, per clip, the tracks, the detections, the footage path on the volume and the spana.target
documents of the followed players (DEV: one per labelled player from tools/target_score --artifacts-dir, with the
frozen labels; demo: the one demo target, no labels). Nothing here is fitted; priors: config/target_bridge.yaml.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

from spana.artifacts import read_json, validate_tracks
from tools.target_bridge_plan import (SIZE_ORDER, before_first_target, bridge_frames, bridge_job, bridge_verdict,
                                      crowd_size, frame_counts, gap_bin, gaps, load_config, person_dets, size_name,
                                      verdict)

CONFIG = Path(__file__).resolve().parents[1] / "config" / "target_bridge.yaml"


def _pid(path: str) -> str:
    m = re.search(r"\.player(\d+)\.target\.json$", path)
    return m.group(1) if m else "target"


def _clip_inputs(c: dict):
    tdoc = read_json(Path(c["tracks"]).expanduser())
    validate_tracks(tdoc)
    ddoc = read_json(Path(c["dets"]).expanduser())
    if any(fr["frame"] != k for k, fr in enumerate(tdoc["frames"])):
        raise SystemExit(f"{c['clip']}: tracks frames are not 0..n-1")
    return tdoc, ddoc


def cmd_prepare(a, cfg) -> None:
    man = json.loads(Path(a.manifest).read_text())
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    rows, jobs = [], []
    for part in ("dev", "demo"):
        for c in man.get(part, []):
            tdoc, ddoc = _clip_inputs(c)
            names = list(ddoc["class_names"])
            det_at = {d["frame"]: d["detections"] for d in ddoc["frames"]}
            fps = float(tdoc["video"]["fps"])
            for dp in c["docs"]:
                doc = read_json(Path(dp).expanduser())
                if doc["tracks_sha256"] is None or doc["video"]["sha256"] != tdoc["video"]["sha256"]:
                    raise SystemExit(f"{dp}: not of these tracks")
                pid = _pid(dp)
                pre = before_first_target(doc)
                rows.append({"part": part, "clip": c["clip"], "pid": pid, "kind": "BEFORE_FIRST_TARGET",
                             "frames": pre, "seconds": round(pre / fps, 3), "followed_frames": len(doc["frames"])})
                for n, g in enumerate(gaps(doc)):
                    gid = f"{part}:{c['clip']}:{pid}:{n:03d}"
                    people = crowd_size(g["box"], person_dets(det_at[g["s"]], names), cfg["crowd_radius_h"])
                    frames_lost = g["last"] - g["first"] + 1
                    back = None if g["next_target"] is None else round((g["next_target"] - g["s"]) / fps, 3)
                    job, why = bridge_job(gid, g, tdoc, ddoc, c["video"], int(c.get("video_first", 0)), cfg)
                    rows.append({"part": part, "clip": c["clip"], "pid": pid, "kind": "GAP", "id": gid, **g,
                                 "people": people, "size": size_name(people), "frames": frames_lost,
                                 "seconds": round(frames_lost / fps, 3), "back_after_s": back,
                                 "length_bin": gap_bin(back, cfg["gap_bins_s"]), "not_attempted": why})
                    if job is not None:
                        jobs.append(job)
    (out / "gaps.json").write_text(json.dumps({"rows": rows}, indent=1))
    (out / "jobs.json").write_text(json.dumps(jobs))
    g = [r for r in rows if r["kind"] == "GAP"]
    print(f"{len(g)} gaps ({sum(r['part'] == 'dev' for r in g)} DEV), {len(jobs)} jobs -> {out}")


def _labels(c: dict, tdoc: dict):
    from tools.benchmark import load_frozen
    from tools.target_score import attributions
    frozen, gt = load_frozen(Path(c["labels"]))
    if tdoc["video"]["sha256"] != frozen["clip"]["sha256"]:
        raise SystemExit(f"{c['clip']}: labels are of another video")
    return gt, attributions(gt, tdoc)


def cmd_score(a, cfg) -> None:
    man = json.loads(Path(a.manifest).read_text())
    d = Path(a.dir).expanduser()
    rows = json.loads((d / "gaps.json").read_text())["rows"]
    res = {r["id"]: r for r in json.loads((d / "results.json").read_text())["results"]}
    jobs = {j["id"]: j for j in json.loads((d / "jobs.json").read_text())}
    clips = {(p, c["clip"]): c for p in ("dev", "demo") for c in man.get(p, [])}
    cache: Dict[tuple, tuple] = {}
    for r in rows:
        if r["kind"] != "GAP":
            continue
        key = (r["part"], r["clip"])
        if key not in cache:
            tdoc, _ = _clip_inputs(clips[key])
            lab = _labels(clips[key], tdoc) if r["part"] == "dev" else (None, None)
            cache[key] = (tdoc, lab)
        tdoc, (gt, attr) = cache[key]
        if r["not_attempted"]:
            r.update(bridge="NOT_ATTEMPTED", reason=r["not_attempted"], gpu_s=0.0)
            continue
        x = res.get(r["id"])
        if x is None or "error" in x:
            r.update(bridge="JOB_ERROR", reason=(x or {}).get("error", "missing"), gpu_s=0.0)
            continue
        j = jobs[r["id"]]
        v = verdict(j, x["landing"], x["backward"])
        r.update(gpu_s=x["gpu_s"], wall_s=x["wall_s"], crop_grows=len(x["attempts"]) - 1, landing=x["landing"],
                 check=v, reason=v["reason"])
        if not v["confident"]:
            r["bridge"] = "ABSTAIN"
            continue
        e, trk = x["landing"]["frame"], x["landing"]["track"]
        fr = bridge_frames(tdoc, trk, e, r["next_target"])
        r.update(bridge="CONFIDENT", landing_track=trk, bridge_frames=len(fr),
                 bridge_s=round(len(fr) / float(tdoc["video"]["fps"]), 3))
        if gt is not None:
            vd, at = bridge_verdict(fr, trk, gt.frames, attr, r["pid"])
            r.update(verdict=vd, verdict_frame=at, labelled=frame_counts(fr, trk, gt.frames, attr, r["pid"]))
    out = {"rows": rows, "tables": tables(rows, cfg), "cost": cost(rows, cfg, man, cache)}
    (d / "score.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["tables"]["bridge_dev"], indent=1))
    print(json.dumps(out["cost"], indent=1))


def _agg(rows, key) -> Dict[str, dict]:
    t: Dict[str, dict] = defaultdict(lambda: {"gaps": 0, "frames": 0, "seconds": 0.0, "target_again": 0, "never": 0})
    for r in rows:
        x = t[key(r)]
        x["gaps"] += 1
        x["frames"] += r["frames"]
        x["seconds"] = round(x["seconds"] + r["seconds"], 3)
        x["target_again" if r["next_target"] is not None else "never"] += 1
    return dict(t)


def _bridge(rows, key) -> Dict[str, dict]:
    t: Dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        b = r["bridge"]
        lab = (f"CONFIDENT_{r['verdict']}" if b == "CONFIDENT" and "verdict" in r else
               b if b == "CONFIDENT" else f"{b}:{r['reason']}")
        t[key(r)][lab] += 1
        t[key(r)]["gaps"] += 1
    return {k: dict(v) for k, v in t.items()}


def tables(rows: List[dict], cfg) -> dict:
    out = {}
    for part in ("dev", "demo"):
        g = [r for r in rows if r["kind"] == "GAP" and r["part"] == part]
        pre = [r for r in rows if r["kind"] == "BEFORE_FIRST_TARGET" and r["part"] == part]
        out[f"gaps_{part}"] = {
            "players": len(pre), "followed_frames": sum(r["followed_frames"] for r in pre),
            "before_first_target": {"frames": sum(r["frames"] for r in pre),
                                    "seconds": round(sum(r["seconds"] for r in pre), 3)},
            "by_cause": _agg(g, lambda r: r["cause"]),
            "by_size": {k: v for k, v in sorted(_agg(g, lambda r: r["size"]).items(),
                                                key=lambda kv: SIZE_ORDER.index(kv[0]))},
            "by_cause_and_size": _agg(g, lambda r: f"{r['cause']} | {r['size']}"),
            "by_length": _agg(g, lambda r: r["length_bin"])}
        out[f"bridge_{part}"] = {"all": _bridge(g, lambda r: "all")["all"] if g else {},
                                 "by_size": _bridge(g, lambda r: r["size"]),
                                 "by_length": _bridge(g, lambda r: r["length_bin"]),
                                 "by_cause": _bridge(g, lambda r: r["cause"])}
        conf = [r for r in g if r["bridge"] == "CONFIDENT"]
        out[f"bridge_{part}"]["confident_frames_added"] = sum(r["bridge_frames"] for r in conf)
        if part == "dev":
            lab = Counter()
            for r in conf:
                lab.update(r.get("labelled", {}))
            out["bridge_dev"]["labelled_frames_added"] = dict(lab)
            out["bridge_dev"]["wrong_confident"] = [r["id"] for r in conf if r.get("verdict") == "WRONG"
                                                    or r.get("labelled", {}).get("wrong", 0) > 0]
    return out


def cost(rows: List[dict], cfg, man: dict, cache) -> dict:
    """GPU-seconds per gap (jobs run), and a 90-minute match at the DEV and demo rates of gaps per followed minute."""
    rate = cfg["spike"]["usd_per_gpu_hour"] / 3600.0
    out = {"usd_per_gpu_s": rate, "rate_source": cfg["spike"]["usd_rate_source"]}
    for part in ("dev", "demo"):
        ran = [r for r in rows if r["kind"] == "GAP" and r["part"] == part and r.get("gpu_s")]
        g = [r for r in rows if r["kind"] == "GAP" and r["part"] == part]
        pre = [r for r in rows if r["kind"] == "BEFORE_FIRST_TARGET" and r["part"] == part]
        fps = {c: float(cache[(part, c)][0]["video"]["fps"]) for c in {r["clip"] for r in pre} if (part, c) in cache}
        minutes = sum(r["followed_frames"] / fps.get(r["clip"], 30.0) for r in pre) / 60.0
        if not ran or minutes == 0:
            continue
        per_gap = sum(r["gpu_s"] for r in ran) / len(ran)
        per_min = len(g) / minutes
        m = 90 * per_min * per_gap
        out[part] = {"jobs": len(ran), "gpu_s": round(sum(r["gpu_s"] for r in ran), 1), "gpu_s_per_gap":
                     round(per_gap, 2), "followed_minutes": round(minutes, 3), "gaps_per_followed_minute":
                     round(per_min, 2), "match_90min": {"gpu_s": round(m), "usd": round(m * rate, 2),
                                                        "hours_on_1_gpu": round(m / 3600, 2),
                                                        "hours_on_10_gpus": round(m / 36000, 2)}}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(CONFIG))
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("score")
    p.add_argument("--manifest", required=True)
    p.add_argument("--dir", required=True)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    {"prepare": cmd_prepare, "score": cmd_score}[a.cmd](a, cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
