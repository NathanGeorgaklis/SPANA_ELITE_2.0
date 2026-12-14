"""Pass-bar table for the four DEV runs (DECISIONS 2026-12-14): both off, rule A on, rule B on, both on.

Per run and clip (outputs of run_dev.sh): uncertain share of confirmed observed track-frames; ambiguous spawns
(identity_uncertain AMBIGUOUS_SPAWN events); identity transfers / unflagged (silent), ID switches, fragments
(tools/benchmark.py); tracks whose CERTAIN labelled frames hold two players (unambiguous attributions, NESTED_V2);
target correct / wrong unaided and with the simulated reviewer (tools/target_score.py, pooled); team wrong / role
wrong / team answers on labelled non-players / coverage / answered (tools/team_score.py).
Rule A: every `match_kept_ambiguous` row must be IDENTITY_UNCERTAIN and the track not CERTAIN from there until an
`identity_resolved` / `identity_settled_split` event of that track or its last row; the labelled real swap of the
12 DEV refusals (FRESH_08 frame 265, T000061 refused, the box was hidden T000059's player) is followed.
Rule B: S3L matches, the tracks that took one, and those on no labelled person (no attribution on any frame);
confirmed tracks on no labelled person per run.
Both off must reproduce ~/spana-unknown-v2/base: tracks frames and decisions log byte-identical.

    python records/track_keep_ambiguous_box_2026-12-14/summarise.py RUNS_DIR BASE_DIR OUT.json [cells...]
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.benchmark import load_frozen  # noqa: E402
from tools.target_score import attributions  # noqa: E402

CLIPS = {"F02": "FRESH_02_G1_3000_midfield_buildup_passing", "F05": "FRESH_05_G2_5705_midfield_1v1_duel_backpass_keeper",
         "F07": "FRESH_07_G3_1205_midfield_passing_switch", "F08": "FRESH_08_G3_2103_attack_into_box_clearance"}
MATCH = {"F02": "DEV_G1", "F05": "DEV_G2", "F07": "DEV_G3", "F08": "DEV_G3"}
CELLS = ("off", "a_on", "b_on", "ab_on")
# The labelled real swap among the 12 DEV refusals (Part A record): FRESH_08 frame 265, track T000061 (labelled player 8)
# refused, hidden T000059 (player 25); the box was player 25. Track ids differ between runs, so it is followed by frame
# and labelled player.
SWAP = ("F08", 265, "8", "25")
TEAMS = ("TEAM_A", "TEAM_B")


def events(path: Path):
    return [json.loads(x) for x in open(path)]


def clip_stats(d: Path, c: str, gt) -> dict:
    tdoc = json.load(open(d / f"{c}.trk.json"))
    ev = events(d / f"{c}.trk.decisions.jsonl")
    rows, by_track = {}, defaultdict(dict)
    unc = obs = 0
    for fr in tdoc["frames"]:
        for r in fr["tracks"]:
            rows[(fr["frame"], r["track_id"])] = r
            by_track[r["track_id"]][fr["frame"]] = r
            if r["confirmed"] and r["source"] == "OBSERVED":
                obs += 1
                unc += r["identity"] != "CERTAIN"
    att = attributions(gt, tdoc)
    players, seen = defaultdict(set), defaultdict(set)
    box_player, box_any = {}, {}
    for f, m in att.items():
        for tid, (pid, amb) in m.items():
            if pid is not None:
                seen[tid].add(pid)
                box_any[(f, tid)] = pid
            if pid is not None and not amb:
                box_player[(f, tid)] = pid
                r = rows[(f, tid)]
                if r["confirmed"] and r["identity"] == "CERTAIN":
                    players[tid].add(pid)
    major = {}
    for (g, t), p in box_player.items():
        major.setdefault(t, Counter())[p] += 1
    major = {t: v.most_common(1)[0][0] for t, v in major.items()}
    # rule A: flagged from the kept row until cleared
    clears = defaultdict(list)
    for e in ev:
        if e["kind"] in ("identity_resolved", "identity_settled_split"):
            clears[e["track_id"]].append(e["frame"])
    kept = [e for e in ev if e["kind"] == "match_kept_ambiguous"]
    bad_kept = []
    for e in kept:
        tid, f = e["track_id"], e["frame"]
        end = min([g for g in clears[tid] if g >= f], default=None)
        span = [g for g in sorted(by_track[tid]) if g >= f and (end is None or g < end)]
        if by_track[tid][f]["identity"] == "CERTAIN" or any(by_track[tid][g]["identity"] == "CERTAIN" for g in span):
            bad_kept.append((f, tid))
    kept_truth = Counter()
    for e in kept:      # the box's labelled player (ambiguous attributions allowed) against the tracks' majority player
        now, own = box_any.get((e["frame"], e["track_id"])), major.get(e["track_id"])
        hid = {major.get(h) for h in e["hidden_tracks"]} - {None}
        if now is None or own is None:
            kept_truth["unknown"] += 1
        elif now == own:
            kept_truth["own player (correct continuation)"] += 1
        elif now in hid:
            kept_truth["hidden player (a swap, flagged)"] += 1
        else:
            kept_truth["other player"] += 1
    # rule B
    s3l = [e for e in ev if e["kind"] == "match" and e.get("stage") == "S3L"]
    s3l_tracks = {e["track_id"] for e in s3l}
    confirmed = {tid for tid, fr in by_track.items() if any(r["confirmed"] for r in fr.values())}
    b = json.load(open(d / f"{c}.bench.json"))["summary"]
    s = json.load(open(d / f"{MATCH[c]}.score.json"))["clips"][CLIPS[c]]
    nonplayer = sum(n for k, n in s["confusion"].items() if k.split("->")[0] not in ("A", "B")
                    and k.split("->")[1] in TEAMS)
    out = {"uncertain_share": round(unc / obs, 4), "unc": unc, "obs": obs,
           "ambiguous_spawns": sum(1 for e in ev if e["kind"] == "identity_uncertain" and e["rule"] == "AMBIGUOUS_SPAWN"),
           "refusals_ambiguous": sum(1 for e in ev if e["kind"] == "match_refused"
                                     and e["reason"] == "AMBIGUOUS_WITH_HIDDEN_TRACK"),
           "kept_boxes": len(kept), "kept_not_flagged": bad_kept, "kept_truth": dict(kept_truth),
           "s3l_matches": len(s3l), "s3l_tracks": len(s3l_tracks),
           "s3l_tracks_on_no_person": sorted(t for t in s3l_tracks if not seen[t]),
           "s3l_confirmed_on_no_person": sorted(t for t in s3l_tracks & confirmed if not seen[t]),
           "confirmed_tracks": len(confirmed), "confirmed_on_no_person": sum(1 for t in confirmed if not seen[t]),
           "transfers": b["identity_transfers"], "silent": b["unflagged_transfers"], "id_switches": b["id_switches"],
           "fragments": b["fragments_total"],
           "two_player_certain_tracks": sorted(t for t, v in players.items() if len(v) > 1),
           "team_wrong": s["wrong"], "role_wrong": s["role_wrong"], "team_on_non_players": nonplayer,
           "team_coverage": s["coverage"], "team_answered": s["answered"]}
    if c == SWAP[0]:
        f0, pk, ph = SWAP[1], SWAP[2], SWAP[3]
        near = range(f0 - 2, f0 + 6)
        out["swap_case"] = {
            "frame": f0, "refused_player": pk, "hidden_player": ph,
            "rows": {g: sorted((r["track_id"], box_any.get((g, r["track_id"])), r["identity"], r["source"],
                                sorted(r.get("identity_rivals") or []))
                               for (gg, _), r in rows.items() if gg == g
                               and box_any.get((g, r["track_id"])) in (pk, ph)) for g in near},
            "decisions": [e for e in ev if f0 - 2 <= e["frame"] <= f0 + 2 and e["kind"] in
                          ("match_refused", "match_kept_ambiguous") and major.get(e["track_id"]) in (pk, ph)],
            "certain_rows_on_hidden_player_by_a_track_with_another_player": sorted(
                {(t, g) for (g, t), p in box_any.items() if p == ph and rows[(g, t)]["identity"] == "CERTAIN"
                 and any(q != ph for q in players[t])})}
    return out


def run(d: Path, gts) -> dict:
    tgt = {x["clip"]: x["pooled"] for x in json.load(open(d / "target_default.json"))["clips"]}
    rev = {x["clip"]: x["pooled"] for x in json.load(open(d / "target_reviewer.json"))["clips"]}
    out = {"clips": {}}
    for c, clip in CLIPS.items():
        x = clip_stats(d, c, gts[c])
        x.update(target_correct=tgt[clip]["correct"], target_wrong=tgt[clip]["wrong"],
                 reviewer_correct=rev[clip]["correct"], reviewer_wrong=rev[clip]["wrong"])
        out["clips"][c] = x
    cl = out["clips"].values()
    out["uncertain_share_pooled"] = round(sum(x["unc"] for x in cl) / sum(x["obs"] for x in cl), 4)
    for k in ("ambiguous_spawns", "refusals_ambiguous", "kept_boxes", "s3l_matches", "s3l_tracks", "transfers", "silent",
              "id_switches", "fragments", "team_wrong", "role_wrong", "team_on_non_players", "team_answered",
              "target_correct", "target_wrong", "reviewer_correct", "reviewer_wrong", "confirmed_tracks",
              "confirmed_on_no_person"):
        out[k] = sum(x[k] for x in cl)
    for k in ("kept_not_flagged", "two_player_certain_tracks", "s3l_tracks_on_no_person", "s3l_confirmed_on_no_person"):
        out[k] = sum(len(x[k]) for x in cl)
    return out


def identical(a: Path, b: Path) -> dict:
    res = {}
    for c in CLIPS:
        fa, fb = json.load(open(a / f"{c}.trk.json"))["frames"], json.load(open(b / f"{c}.trk.json"))["frames"]
        res[c] = {"frames": fa == fb, "decisions": (a / f"{c}.trk.decisions.jsonl").read_bytes()
                  == (b / f"{c}.trk.decisions.jsonl").read_bytes()}
    return res


def main(runs: Path, base: Path, out: Path, cells) -> None:
    gts = {c: load_frozen(ROOT / "data/labels" / clip / "v1")[1] for c, clip in CLIPS.items()}
    res = {x: run(runs / x, gts) for x in cells}
    if "off" in cells:
        res["off_reproduces_base"] = identical(runs / "off", base)
    json.dump(res, open(out, "w"), indent=1)
    keys = ("uncertain_share_pooled", "ambiguous_spawns", "refusals_ambiguous", "kept_boxes", "kept_not_flagged",
            "s3l_matches", "s3l_tracks", "s3l_tracks_on_no_person", "transfers", "silent", "two_player_certain_tracks",
            "target_correct", "target_wrong", "reviewer_correct", "reviewer_wrong", "team_wrong", "role_wrong",
            "team_on_non_players", "team_answered", "id_switches", "fragments", "confirmed_tracks",
            "confirmed_on_no_person")
    for x in cells:
        v = res[x]
        print(x, {k: v[k] for k in keys})
        print("   ", {c: (y["uncertain_share"], y["ambiguous_spawns"], y["team_coverage"], y["kept_truth"])
                      for c, y in v["clips"].items()})
        if "swap_case" in v["clips"]["F08"]:
            print("    swap", json.dumps(v["clips"]["F08"]["swap_case"]))
    if "off_reproduces_base" in res:
        print("off reproduces base:", res["off_reproduces_base"])


if __name__ == "__main__":
    main(Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser(), Path(sys.argv[3]).expanduser(),
         tuple(sys.argv[4:]) or CELLS)
