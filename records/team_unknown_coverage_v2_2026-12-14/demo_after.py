"""Demo half, team layer with a given config, from the cached segments (a look, not a measurement)."""
import dataclasses, json, pickle, sys
from pathlib import Path
from spana.artifacts import TEAMS_SCHEMA, validate_teams
from spana.config import load_config
from spana.teams.classifier import classify
D, cfgp, out = Path(sys.argv[1]).expanduser(), sys.argv[2], Path(sys.argv[3]).expanduser()
cfg = load_config(cfgp)
inputs, segments = [], []
for p in sorted((D / "segs").glob("*.pkl")):
    meta, segs = pickle.load(open(p, "rb"))      # our own cache (run_teams.py)
    inputs.append(meta); segments += segs
model, tracks = classify(segments, cfg.team, cfg.output.score_decimals)
doc = {"schema": TEAMS_SCHEMA[0], "schema_version": TEAMS_SCHEMA[1], "provenance": {"note": "demo_after.py"},
       "match_id": "DEMO", "inputs": inputs, "team_config": dataclasses.asdict(cfg.team),
       "appearance_config": dataclasses.asdict(cfg.appearance), "feature": "torso_colour_hs_hist_v1",
       "model": model, "tracks": tracks}
validate_teams(doc)
out.write_text(json.dumps(doc))
print(model["status"], model["separation"])
