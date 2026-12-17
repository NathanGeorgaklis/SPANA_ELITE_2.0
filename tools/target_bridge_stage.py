"""Target through crowds, Part B stage (DECISIONS 2026-12-17; `target.sam2_bridge`, spana.target 2.12.0): the offline
stage after the follower that bridges the followed player's gaps with SAM 2, automatically (no tap).

Per followed player, gaps in time order: follow (with the bridges so far); take the first gap after the last bridge
(or the selection) not yet tried; run the Part A bridge on it unchanged (tools.target_bridge_plan.bridge_job /
landing / verdict, priors config/target_bridge.yaml); a CONFIDENT bridge is kept with its evidence and the follower is
re-run with it; an ABSTAIN leaves the gap as it is. Rounds go on until no gap is left untried. A job identical to one
already run (same content, hashed) reuses its SAM 2 result.

    python -m tools.target_bridge_stage --manifest M.json --config C.yaml --cache DIR [--cache DIR ...] --out DIR

Writes DIR/bridges.json ({clip: {player: [bridge, ...]}}), DIR/rounds/*.json and DIR/stage_log.json. SAM 2 runs on
Modal through `python -m modal run -m tools.modal_target_bridge` (this task's volume).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from spana.artifacts import read_json, validate_tracks
from spana.config import load_config as spana_config
from spana.identity.follower import Selection, follow
from tools.sam2_spike_plan import best_two, clear
from tools.target_bridge import _pid
from tools.target_bridge_plan import bridge_job, gaps, load_config, verdict

CONFIG = Path(__file__).resolve().parents[1] / "config" / "target_bridge.yaml"


def job_key(job: dict) -> str:
    """Content hash of a job without its id (the same SAM 2 inputs give the same key)."""
    j = {k: v for k, v in job.items() if k != "id"}
    return hashlib.sha256(json.dumps(j, sort_keys=True).encode()).hexdigest()


def evidence(job: dict, res: dict, v: dict) -> dict:
    """What a bridge stores: both directions' best and second IoU, the frames, the crop, the rivals' IoUs on the two
    boxes, the longest stretch before E where his outline covered no box clearly, and the GPU time."""
    chk = {"min_box_iou": job["min_box_iou"], "min_margin": job["min_margin"]}
    land = res["landing"]
    e, cand = land["frame"], land["cand"]
    step = job["frames"][1] - job["frames"][0]
    run = longest = 0
    for f in job["frames"][1:]:
        if f > e:
            break
        if clear(res["forward"][str(f)]["TARGET"], chk):
            run = 0
        else:
            run += 1
            longest = max(longest, run)
    fwd_rivals = {o: round(ious[cand], 4) for o, ious in res["forward"][str(e)].items() if o != "TARGET"}
    bwd_rivals = {o: round(ious[job["own"]], 4) for o, ious in (res["backward"] or {}).items() if o != "TARGET"}
    return {"forward_best": land["forward_best"], "forward_second": land["forward_second"],
            "backward_best": v["backward_best"], "backward_second": v["backward_second"], "frames": [job["s"], e],
            "crop": res["crop"], "rivals_forward": fwd_rivals, "rivals_backward": bwd_rivals,
            "out_of_picture_s": round(longest * step / job["fps"], 4), "gpu_s": res["gpu_s"]}


def run_modal(jobs: List[dict], out: Path) -> Dict[str, dict]:
    jp = out.with_suffix(".jobs.json")
    jp.write_text(json.dumps(jobs))
    r = subprocess.run([sys.executable, "-m", "modal", "run", "-m", "tools.modal_target_bridge", "--jobs", str(jp),
                        "--out", str(out)], capture_output=True, text=True)
    if r.returncode != 0 or not out.exists():
        raise SystemExit(f"modal run failed: {r.stderr[-2000:]}")
    return {x["id"]: x for x in json.loads(out.read_text())["results"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--config", required=True, help="spana config with target.sam2_bridge true")
    ap.add_argument("--bridge-config", default=str(CONFIG))
    ap.add_argument("--cache", action="append", default=[], help="a dir with jobs.json + results.json to reuse")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-rounds", type=int, default=50)
    a = ap.parse_args(argv)
    cfg = spana_config(a.config)
    if not cfg.target.sam2_bridge:
        raise SystemExit("the stage needs target.sam2_bridge true")
    bcfg = load_config(a.bridge_config)
    if (bcfg["spike"]["min_box_iou"], bcfg["spike"]["min_margin"], bcfg["bridge_max_s"], bcfg["out_of_picture_max_s"]) \
            != (cfg.target.sam2_bridge_min_box_iou, cfg.target.sam2_bridge_min_margin, cfg.target.sam2_bridge_max_s,
                cfg.target.sam2_bridge_out_of_picture_max_s):
        raise SystemExit("config/target_bridge.yaml and target.sam2_bridge_* disagree")
    out = Path(a.out).expanduser()
    (out / "rounds").mkdir(parents=True, exist_ok=True)
    cache: Dict[str, dict] = {}
    for d in a.cache:
        d = Path(d).expanduser()
        res = {r["id"]: r for r in json.loads((d / "results.json").read_text())["results"] if "error" not in r}
        for j in json.loads((d / "jobs.json").read_text()):
            if j["id"] in res:
                cache[job_key(j)] = res[j["id"]]
    man = json.loads(Path(a.manifest).read_text())
    players = []        # (part, clip, pid, tdoc, ddoc, video, selection)
    inputs = {}
    name_of = {}        # manifest clip code -> the clip name the labels / target_score use (the labels' folder)
    for part in ("dev", "demo"):
        for c in man.get(part, []):
            tdoc = read_json(Path(c["tracks"]).expanduser())
            validate_tracks(tdoc)
            ddoc = read_json(Path(c["dets"]).expanduser())
            inputs[c["clip"]] = (tdoc, ddoc)
            name_of[c["clip"]] = Path(c["labels"]).parent.name if c.get("labels") else c["clip"]
            for dp in c["docs"]:
                sel = read_json(Path(dp).expanduser())["selection"]
                players.append((part, c["clip"], _pid(dp), c["video"], Selection.track_at_frame(sel["track_id"],
                                                                                              sel["frame"])))
    bridges: Dict[Tuple[str, str], List[dict]] = {(p[1], p[2]): [] for p in players}
    tried: Dict[Tuple[str, str], set] = {(p[1], p[2]): set() for p in players}
    log: List[dict] = []
    for rnd in range(a.max_rounds):
        todo, meta = [], {}
        for part, clip, pid, video, sel in players:
            tdoc, ddoc = inputs[clip]
            frames, _info = follow(tdoc, sel, cfg, (), None, None, None, bridges[(clip, pid)])
            after = bridges[(clip, pid)][-1]["frame"] if bridges[(clip, pid)] else -1
            for g in gaps({"frames": frames}):
                if g["s"] < after or g["s"] in tried[(clip, pid)]:
                    continue
                jid = f"r{rnd:02d}:{part}:{clip}:{pid}:{g['s']}"
                job, why = bridge_job(jid, g, tdoc, ddoc, video, 0, bcfg)
                if job is None:
                    tried[(clip, pid)].add(g["s"])
                    log.append({"round": rnd, "clip": clip, "player": pid, "s": g["s"], "result": "NOT_ATTEMPTED",
                                "reason": why})
                    continue
                todo.append(job)
                meta[jid] = (clip, pid, g)
                break
        if not todo:
            break
        fresh = [j for j in todo if job_key(j) not in cache]
        got = run_modal(fresh, out / "rounds" / f"round_{rnd:02d}.json") if fresh else {}
        for j in fresh:
            if j["id"] not in got or "error" in got[j["id"]]:
                raise SystemExit(f"job {j['id']} failed: {got.get(j['id'], {}).get('error')}")
            cache[job_key(j)] = got[j["id"]]
        for j in todo:
            clip, pid, g = meta[j["id"]]
            res = cache[job_key(j)]
            v = verdict(j, res["landing"], res["backward"])
            tried[(clip, pid)].add(g["s"])
            row = {"round": rnd, "clip": clip, "player": pid, "s": g["s"], "cause": g["cause"],
                   "reused": j not in fresh, "result": "CONFIDENT" if v["confident"] else "ABSTAIN",
                   "reason": v["reason"], "gpu_s": res["gpu_s"]}
            if v["confident"]:
                land = res["landing"]
                b = {"frame": land["frame"], "track_id": land["track"], "from_track": g["track"],
                     "last_target_frame": g["s"], "automatic": True, "evidence": evidence(j, res, v)}
                bridges[(clip, pid)].append(b)
                row.update(frame=land["frame"], track=land["track"])
            log.append(row)
        print(f"round {rnd}: {len(todo)} jobs ({len(fresh)} run, {len(todo) - len(fresh)} reused), "
              f"{sum(1 for r in log if r['round'] == rnd and r['result'] == 'CONFIDENT')} confident")
    by: Dict[str, Dict[str, List[dict]]] = {}
    for (clip, pid), bs in bridges.items():
        by.setdefault(name_of[clip], {})[pid] = bs
    (out / "bridges.json").write_text(json.dumps(by, indent=1))
    (out / "stage_log.json").write_text(json.dumps(log, indent=1))
    print(f"{sum(len(b) for b in bridges.values())} bridges; GPU-s run "
          f"{sum(r['gpu_s'] for r in log if r.get('gpu_s') and not r.get('reused')):.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
