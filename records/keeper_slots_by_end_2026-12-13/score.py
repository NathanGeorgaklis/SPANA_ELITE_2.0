"""Score a spana.keepers document against frozen keeper fragment labels.

    PYTHONPATH=. python records/keeper_slots_2026-12-11/score.py KEEPERS.json LABELS.json [TEAMS.json] > score.json

Labels: fragments {piece, track, person} with person K1 / K2 / NOT_KEEPER (data/labels/<half>/keepers_v1).
A slot belongs to the keeper most of its labelled HELD frames are on. WRONG = HELD frames on a track labelled as
the other keeper or NOT_KEEPER. Tracks in a slot that carry no label are listed (they are not scored)."""
import json, sys
from collections import Counter, defaultdict

doc, lab = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
teams = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else None
person = {(f["piece"], f["track"]): f["person"] for f in lab["fragments"]}
mixed = {(f["piece"], f["track"]) for f in lab["fragments"] if f.get("mixed_crop")}
fps = {i["piece"]: i["fps"] for i in doc["inputs"]}
out = {"status": doc["status"], "reason": doc["reason"], "groups": doc["groups"][:5], "slots": {}}
both = set()
for s in doc["slots"]:
    held = Counter(); secs = Counter()
    for r in s["timeline"]:
        if r["state"] == "HELD":
            n = r["frame_end"] - r["frame"] + 1
            held[(r["piece"], r["track_id"])] += n
        secs[r["state"]] += (r["frame_end"] - r["frame"] + 1) / fps[r["piece"]]
    by = Counter()
    for k, n in held.items():
        by[person.get(k, "UNLABELLED")] += n
    owner = max(("K1", "K2"), key=lambda p: by[p]) if by["K1"] + by["K2"] else None
    wrong = {k: n for k, n in held.items() if person.get(k) not in (None, owner)}
    unl = {k: n for k, n in held.items() if k not in person}
    total = sum(1 for f in lab["fragments"] if f["person"] == owner)
    his = {k for k, p in person.items() if p == owner}
    his_frames = sum(f["frame_end"] - f["frame"] + 1 for f in lab["fragments"] if f["person"] == owner)
    gaps = [(r["frame_end"] - r["frame"] + 1) / fps[r["piece"]] for r in s["timeline"] if r["state"] != "HELD"]
    out["slots"][s["slot"]] = {
        "keeper": owner, "tracks": len(s["tracks"]), "held_frames_by_label": dict(by),
        "wrong_frames": sum(wrong.values()), "wrong_tracks": [[*k, n, person[k]] for k, n in sorted(wrong.items())],
        "unlabelled_tracks": [[*k, n] for k, n in sorted(unl.items())],
        "his_labelled_tracks_in_slot": sum(1 for k in held if k in his), "his_labelled_tracks": total,
        "mixed_crop_tracks_in_slot": sum(1 for k in held if k in mixed),
        "seconds_by_state": {k: round(v, 1) for k, v in secs.items()},
        "held_runs": sum(1 for r in s["timeline"] if r["state"] == "HELD"),
        "longest_not_held_s_within_a_piece": round(max(gaps), 1) if gaps else 0.0}
    both |= set(held)
    if teams is not None and owner:
        gk = 0
        for t in teams["tracks"]:
            if (t["clip"], t["track_id"]) in his:
                gk += sum(x["frame_end"] - x["frame"] + 1 for x in t["segments"] if x["label"] in ("GK_A", "GK_B"))
        out["slots"][s["slot"]]["before_frames_answered_GK_by_team_layer"] = gk
        out["slots"][s["slot"]]["his_labelled_track_span_frames"] = his_frames
out["unplaced_by_label"] = dict(Counter(f"{person.get((u['piece'], u['track_id']), 'UNLABELLED')}:{u['reason']}" for u in doc["unplaced"]))
out["wrong_frames_total"] = sum(s["wrong_frames"] for s in out["slots"].values())
out["slots_distinct_keepers"] = len({s["keeper"] for s in out["slots"].values()}) == 2 if doc["status"] == "ESTABLISHED" else None
json.dump(out, sys.stdout, indent=1)
