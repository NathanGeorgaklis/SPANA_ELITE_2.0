"""Copy of records/team_crowd_answers_2026-12-14/demo_measure.py with the half directory as an argument (each half
re-tracked in its own directory), plus the number of tracks (confirmed tracks observed at least once) on the piece.

Demo piece (looking only): answered share, UNKNOWN box-seconds in total and on rows where two or more boxes overlap,
and drops from a team answer to UNKNOWN on a player who is alone (crowd.py's definition), for each teams document
given. Keeper-slot rows count as answered (drawn GK). `proxy` = tracks the detector calls referee / goalkeeper on
>= team.role_min_share of their rows (left out in the second set of numbers).

    python records/track_settle_looser_2026-12-14/demo_measure.py HALF_DIR [HALF_DIR ...]   (teams16.json in each)
"""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "records/team_crowd_answers_2026-12-14"))
from crowd import Clip, drops  # noqa: E402
from spana.artifacts import read_json  # noqa: E402
from spana.config import load_config  # noqa: E402

clip = "DEV_G2_2730_180s"
cfg = load_config(ROOT / "config/default.yaml")
out = {}
for half in sys.argv[1:]:
    H = Path(half).expanduser()
    tdoc = read_json(H / "tracks" / f"{clip}.tracks.json")
    ddoc = read_json(H / "modal/DEMO" / f"{clip}.det.json")
    dp = H / "tracks" / f"{clip}.tracks.decisions.jsonl"
    dec = [json.loads(x) for x in open(dp if dp.exists() else H / f"{clip}.tracks.decisions.jsonl")]
    keepers = read_json(H / "keepers.json")
    held = defaultdict(list)
    for s in keepers["slots"]:
        for r in s["timeline"]:
            if r["piece"] == clip and r["state"] == "HELD":
                held[r["track_id"]].append((r["frame"], r["frame_end"]))
    names = list(ddoc["class_names"])
    dcls = {fr["frame"]: [d[5] for d in fr["detections"]] for fr in ddoc["frames"]}
    path = str(H)
    n_tracks = len({r["track_id"] for fr in tdoc["frames"] for r in fr["tracks"] if r["confirmed"] and r["source"] == "OBSERVED"})
    teams = read_json(H / "teams16.json")
    cl = Clip(clip, tdoc, ddoc, dec, teams, [], None, cfg.team, cfg.appearance, held)
    cls, obs = defaultdict(Counter), Counter()
    for tid, rws in cl.rows.items():
        for f, r in rws.items():
            if r["source"] == "OBSERVED" and r["detection_index"] is not None:
                obs[tid] += 1
                cls[tid][names[dcls[f][r["detection_index"]]]] += 1
    proxy = {t for t in obs if (cls[t].get(cfg.team.referee_class, 0) + cls[t].get(cfg.team.goalkeeper_class, 0))
             / obs[t] >= cfg.team.role_min_share}

    def lab(t, f):
        if any(a <= f <= e for a, e in held.get(t, ())):
            return "GK_A"           # drawn as a keeper: answered
        return cl.label(t, f)[0]
    n = unk = unk_ov = unk_np = unk_ov_np = 0
    crowd_on_slot = 0
    for tid, rws in cl.rows.items():
        for f, r in rws.items():
            if r["source"] != "OBSERVED":
                continue
            n += 1
            if lab(tid, f) == "UNKNOWN":
                ov = (cl.overlap(tid, f) or 0) > 0
                unk += 1
                unk_ov += ov
                if tid not in proxy:
                    unk_np += 1
                    unk_ov_np += ov
    for t in teams["tracks"]:
        if t["clip"] == clip and t["track_id"] in held:
            crowd_on_slot += sum(1 for s in t["segments"] if s.get("crowd"))
    dr = drops(cl, answered=lab)
    fps = cl.fps
    out[path] = {"tracks": n_tracks, "observed_rows": n, "answered_share": round(1 - unk / n, 4), "unknown_s": round(unk / fps, 1),
                 "unknown_overlapped_s": round(unk_ov / fps, 1), "unknown_s_proxy_left_out": round(unk_np / fps, 1),
                 "unknown_overlapped_s_proxy_left_out": round(unk_ov_np / fps, 1), "drops_alone": len(dr),
                 "drops_alone_proxy_left_out": sum(1 for d in dr if d["tid"] not in proxy),
                 "drop_seconds_proxy_left_out": round(sum(d["seconds"] for d in dr if d["tid"] not in proxy), 1),
                 "crowd_segments_on_slot_tracks": crowd_on_slot}
print(json.dumps(out, indent=1))
