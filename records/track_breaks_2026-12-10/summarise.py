"""Before / after table for the lone-continuation DEV run (read-only).

    PYTHONPATH=. python records/track_breaks_2026-12-10/summarise.py --tracks DIR --teams DIR --target DIR

--tracks: F0x.trk.json, .trk.decisions.jsonl, .bench.json; --teams: DEV_G*.score.json; --target: new_default.json /
new_reviewer.json (tools.target_score with re-ID signatures)."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from tools.benchmark import load_frozen
from tools.target_score import attributions

CLIPS = {"F02": "FRESH_02_G1_3000_midfield_buildup_passing", "F05": "FRESH_05_G2_5705_midfield_1v1_duel_backpass_keeper",
         "F07": "FRESH_07_G3_1205_midfield_passing_switch", "F08": "FRESH_08_G3_2103_attack_into_box_clearance"}


def main() -> int:
    ap = argparse.ArgumentParser()
    for k in ("tracks", "teams", "target"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    out = {"clips": {}}
    tot = Counter()
    for c, name in CLIPS.items():
        td = Path(a.tracks)
        trk = json.loads((td / f"{c}.trk.json").read_text())
        bench = json.loads((td / f"{c}.bench.json").read_text())["summary"]
        dec = [json.loads(x) for x in (td / f"{c}.trk.decisions.jsonl").read_text().splitlines()]
        unc = obs = 0
        ids = set()
        for fr in trk["frames"]:
            for t in fr["tracks"]:
                ids.add(t["track_id"])
                if t["source"] == "OBSERVED" and t["confirmed"]:
                    obs += 1
                    unc += t["identity"] != "CERTAIN"
        _f, gt = load_frozen(Path("data/labels") / name / "v1")
        attr = attributions(gt, trk)
        rows = {fr["frame"]: {t["track_id"]: t for t in fr["tracks"]} for fr in trk["frames"]}
        held = defaultdict(set)
        for f, m in attr.items():
            for tid, (p, amb) in m.items():
                if p is not None and not amb and rows[f][tid]["identity"] == "CERTAIN":
                    held[tid].add(p)
        mixed = sorted(t for t, ps in held.items() if len(ps) > 1)
        r = {"identity_transfers": bench["identity_transfers"], "unflagged_transfers": bench["unflagged_transfers"],
             "fragments": bench["fragments_total"], "id_switches": bench["id_switches"], "tracks": len(ids),
             "confirmed_observed": obs, "uncertain": unc, "uncertain_share": round(unc / max(obs, 1), 4),
             "ambiguous_spawn_tracks": len({d["track_id"] for d in dec if d.get("kind") == "identity_uncertain"
                                            and d.get("rule") == "AMBIGUOUS_SPAWN"}),
             "lone_continuations": sum(d.get("kind") == "lone_continuation" for d in dec),
             "lone_continuation_tracks": len({d["track_id"] for d in dec if d.get("kind") == "lone_continuation"}),
             "certain_tracks_holding_two_players": mixed}
        out["clips"][c] = r
        for k, v in r.items():
            if isinstance(v, int):
                tot[k] += v
        tot["mixed"] += len(mixed)
    tot["uncertain_share"] = round(tot["uncertain"] / max(tot["confirmed_observed"], 1), 4)
    out["tracks_pooled"] = dict(tot)
    for mode in ("default", "reviewer"):
        d = json.loads((Path(a.target) / f"new_{mode}.json").read_text())
        s = Counter()
        rel = Counter()
        for cl in d["clips"]:
            for p in cl["per_player"]:
                for k in ("correct", "wrong", "abstain", "lost", "candidate_correct", "candidate_wrong", "scored_frames"):
                    s[k] += p.get(k, 0)
                for k, v in p.get("actions", {}).items():
                    s["actions"] += v
                for r in p.get("relinks", []):
                    rel[(r.get("kind") or r.get("evidence_kind") or "?", r.get("verdict"))] += 1
        out[f"target_{mode}"] = dict(s) | {"relinks": {f"{k[0]}:{k[1]}": v for k, v in rel.items()}}
    team = {}
    for g in ("DEV_G1", "DEV_G2", "DEV_G3"):
        d = json.loads((Path(a.teams) / f"{g}.score.json").read_text())
        for n, cl in d["clips"].items():
            team[n.split("_G")[0]] = {k: cl[k] for k in ("answered", "coverage", "wrong", "role_wrong", "wrong_bound_95")}
    out["teams"] = team
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
