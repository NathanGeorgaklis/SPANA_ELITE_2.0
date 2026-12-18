"""Part A cases (measurement only, nothing is run here). Today's stage (bridge ON, re-find after exit ON, carry OFF)
is replayed on DEV from the stored SAM 2 results; every gap tried becomes one case = the stored job's forward inputs
(frames, box prompts, the crop the stored result ended on). The 31 carries of the 12-17 carry run are added when their
forward inputs differ from every case of today's stage.

    python build_cases.py MANIFEST OUT.json --cache DIR [...] --carry-stage DIR
"""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from spana.artifacts import read_json, validate_track_embeddings  # noqa: E402
from spana.config import load_config as spana_config  # noqa: E402
from spana.identity.follower import Selection, follow  # noqa: E402
from tools.target_bridge import _pid  # noqa: E402
from tools.target_bridge_plan import bridge_job, gaps, load_config, verdict  # noqa: E402
from tools.target_bridge_stage import evidence, job_key  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("manifest")
ap.add_argument("out")
ap.add_argument("--cache", action="append", default=[])
ap.add_argument("--carry-stage", required=True)
a = ap.parse_args()
cfg = spana_config(ROOT / "config/default.yaml")
bcfg = load_config(ROOT / "config/target_bridge.yaml")
man = json.loads(Path(a.manifest).read_text())


def pairs_of(d):
    d = Path(d).expanduser()
    pairs = [(d / "jobs.json", d / "results.json")] if (d / "jobs.json").exists() else []
    return pairs + [(jp, jp.with_name(jp.name.replace(".jobs.json", ".json"))) for jp in sorted((d / "rounds").glob("*.jobs.json"))]


cache = {}
for d in a.cache:
    for jp, rp in pairs_of(d):
        if rp.exists():
            res = {r["id"]: r for r in json.loads(rp.read_text())["results"] if "error" not in r}
            for j in json.loads(jp.read_text()):
                if j["id"] in res:
                    cache[job_key(j)] = res[j["id"]]


def fkey(job, crop):
    return hashlib.sha256(json.dumps([job["video"], job["frames"], job["objects"], list(crop)]).encode()).hexdigest()[:16]


def case_of(kind, clip, pid, g, job, res, result, reason):
    return {"key": fkey(job, res["crop"]), "kind": kind, "clip": clip, "player": pid, "s": job["s"],
            "gap": {k: g[k] for k in ("first", "last", "next_target", "cause", "track")} if g else None,
            "result": result, "reason": reason,
            "landing": res["landing"] if result == "CONFIDENT" else None,
            "job": {"video": job["video"], "video_first": job["video_first"], "frames": job["frames"],
                    "objects": job["objects"], "crop": list(res["crop"]), "jpeg_quality": job["jpeg_quality"],
                    "fps": job["fps"]},
            "stored_gpu_s": res["gpu_s"],
            "stored_forward_target": {f: v["TARGET"] for f, v in res["forward"].items()}, "cands": job["cands"]}


inputs, players = {}, []
for c in man["dev"]:
    tdoc = read_json(Path(c["tracks"]).expanduser())
    ddoc = read_json(Path(c["dets"]).expanduser())
    emb = read_json(Path(c["emb"]).expanduser())
    validate_track_embeddings(emb, tdoc)
    inputs[c["clip"]] = (tdoc, ddoc, emb)
    for dp in c["docs"]:
        sel = read_json(Path(dp).expanduser())["selection"]
        players.append((c["clip"], _pid(dp), c["video"], Selection.track_at_frame(sel["track_id"], sel["frame"])))

bridges = {(p[0], p[1]): [] for p in players}
tried = {(p[0], p[1]): set() for p in players}
cases, missing = [], 0
for rnd in range(50):
    todo = []
    for clip, pid, video, sel in players:
        tdoc, ddoc, emb = inputs[clip]
        frames, _info = follow(tdoc, sel, cfg, (), emb, None, None, bridges[(clip, pid)], ())
        after = max([b["frame"] for b in bridges[(clip, pid)]] + [-1])
        for g in gaps({"frames": frames}):
            if g["s"] < after or g["s"] in tried[(clip, pid)]:
                continue
            job, why = bridge_job(f"today:{clip}:{pid}:{g['s']}", g, tdoc, ddoc, video, 0, bcfg, carry_on=False)
            tried[(clip, pid)].add(g["s"])
            if job is None:
                continue
            todo.append((clip, pid, g, job))
            break
    if not todo:
        break
    for clip, pid, g, job in todo:
        res = cache.get(job_key(job))
        if res is None:
            missing += 1
            continue
        v = verdict(job, res["landing"], res["backward"])
        if v["confident"]:
            land = res["landing"]
            bridges[(clip, pid)].append({"frame": land["frame"], "track_id": land["track"], "from_track": g["track"],
                                         "last_target_frame": g["s"], "automatic": True, "evidence": evidence(job, res, v)})
        cases.append(case_of("today", clip, pid, g, job, res, "CONFIDENT" if v["confident"] else "ABSTAIN", v["reason"]))
if missing:
    raise SystemExit(f"{missing} jobs of today's stage are not in the cache")
keys = {c["key"] for c in cases}
cd = Path(a.carry_stage).expanduser()
log = json.loads((cd / "stage_log.json").read_text())
cj, cr = {}, {}
for jp, rp in pairs_of(cd):
    for j in json.loads(jp.read_text()):
        cj[j["id"]] = j
    for r in json.loads(rp.read_text())["results"]:
        cr[r["id"]] = r
# a reused job keeps the id of the round that first ran it: look every carry up by its content
by_content = {}
for jid, j in cj.items():
    if jid in cr and "error" not in cr[jid]:
        by_content.setdefault((j["video"], j["s"], json.dumps(j["objects"])), (j, cr[jid]))
carries, same = 0, 0
for row in log:
    if row["result"] != "CARRY":
        continue
    carries += 1
    hit = [(j, r) for jid, j in cj.items() for r in [cr.get(jid)] if r and "error" not in r
           and j["id"].split(":")[2:] == [row["clip"], row["player"], str(row["s"])]]
    if not hit:
        hit = [v for k, v in by_content.items() if Path(k[0]).stem == row["clip"] and k[1] == row["s"]]
    j, r = hit[-1]
    c = case_of("carry", row["clip"], row["player"], None, j, r, "CARRY", row["reason"])
    c["carry"] = {"first": row["first"], "last": row["last"]}
    if c["key"] in keys:
        same += 1
        next(x for x in cases if x["key"] == c["key"]).setdefault("carry", c["carry"])
    else:
        keys.add(c["key"])
        cases.append(c)
Path(a.out).write_text(json.dumps(cases))
print(len(cases), "cases;", Counter((c["kind"], c["result"], c["reason"]) for c in cases))
print("carries", carries, "same forward input as a case of today's stage:", same)
print("grid frames", sum(len(c["job"]["frames"]) for c in cases), "stored GPU-s", round(sum(c["stored_gpu_s"] for c in cases)))
