"""Demo half (looking only, nothing fitted for the rule): the team layer with a given config from the cached
segments of round 1 (`run_teams.py`), with each track's start computed from its piece's tracks document
(`attach_heads`, the function `segments_of_clip` calls). Writes the 1.9.0 half document.

    python records/team_unconfirmed_start_fill_2026-12-14/demo_fill.py HALF_DIR CONFIG OUT
"""
import dataclasses, gc, json, pickle, sys
from pathlib import Path
from spana.artifacts import TEAMS_SCHEMA, read_json, validate_teams
from spana.config import load_config
from spana.teams.classifier import attach_heads, classify

D, cfgp, out = Path(sys.argv[1]).expanduser(), sys.argv[2], Path(sys.argv[3]).expanduser()
cfg = load_config(cfgp)
inputs, segments = [], []
for p in sorted((D / "segs").glob("*.pkl")):
    meta, segs = pickle.load(open(p, "rb"))      # our own cache (run_teams.py, round 1)
    attach_heads(segs, read_json(D / "tracks" / f"{meta['clip']}.tracks.json"), cfg.team)
    gc.collect()
    inputs.append(meta); segments += segs
model, tracks = classify(segments, cfg.team, cfg.output.score_decimals)
doc = {"schema": TEAMS_SCHEMA[0], "schema_version": TEAMS_SCHEMA[1], "provenance": {"note": "demo_fill.py"},
       "match_id": "DEMO", "inputs": inputs, "team_config": dataclasses.asdict(cfg.team),
       "appearance_config": dataclasses.asdict(cfg.appearance), "feature": "torso_colour_hs_hist_v1",
       "model": model, "tracks": tracks}
validate_teams(doc)
out.write_text(json.dumps(doc))
print(model["status"], model["separation"], sum(s["start_fill"] for t in tracks for s in t["segments"]), "fills")
