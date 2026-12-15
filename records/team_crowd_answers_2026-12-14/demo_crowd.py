"""Demo half (looking only): the team layer with a given config from the cached round-1 segments, each track's start
(`attach_heads`) and each piece's uncertain stretches (`crowd_stretches`) from its tracks document.

    python records/team_crowd_answers_2026-12-14/demo_crowd.py HALF_DIR CONFIG OUT
"""
import dataclasses, gc, json, pickle, sys
from pathlib import Path
from spana.artifacts import TEAMS_SCHEMA, read_json, validate_teams
from spana.config import load_config
from spana.teams.classifier import attach_heads, classify, crowd_stretches

D, cfgp, out = Path(sys.argv[1]).expanduser(), sys.argv[2], Path(sys.argv[3]).expanduser()
cfg = load_config(cfgp)
inputs, segments, stretches = [], [], []
for p in sorted((D / "segs").glob("*.pkl")):
    meta, segs = pickle.load(open(p, "rb"))      # our own cache (run_teams.py, round 1)
    tdoc = read_json(D / "tracks" / f"{meta['clip']}.tracks.json")
    attach_heads(segs, tdoc, cfg.team)
    stretches += crowd_stretches(meta["clip"], tdoc)
    del tdoc
    gc.collect()
    inputs.append(meta); segments += segs
model, tracks = classify(segments, cfg.team, cfg.output.score_decimals, stretches, cfg.appearance.hue_bins)
doc = {"schema": TEAMS_SCHEMA[0], "schema_version": TEAMS_SCHEMA[1], "provenance": {"note": "demo_crowd.py"},
       "match_id": "DEMO", "inputs": inputs, "team_config": dataclasses.asdict(cfg.team),
       "appearance_config": dataclasses.asdict(cfg.appearance), "feature": "torso_colour_hs_hist_v1",
       "model": model, "tracks": tracks}
validate_teams(doc)
out.write_text(json.dumps(doc))
print(model["status"], model["separation"], sum(bool(s["crowd"]) for t in tracks for s in t["segments"]), "crowd segments")
