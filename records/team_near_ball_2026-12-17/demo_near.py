"""Demo half (looking only): the team layer with a given config from the cached round-1 segments (as
records/team_crowd_answers_2026-12-14/demo_crowd.py), plus the near-ball answers on the 3-minute demo piece from its
ball path (spana.teams 1.15.0). Writes a 1.15.0 document for keeper-sides.

    python records/team_near_ball_2026-12-17/demo_near.py HALF_DIR CONFIG BALL_PATH OUT
"""
import dataclasses
import gc
import json
import pickle
import sys
from pathlib import Path

from spana.artifacts import TEAMS_SCHEMA, read_json, validate_ball_path, validate_teams
from spana.config import load_config
from spana.teams.classifier import attach_heads, classify, crowd_stretches, iter_frames, match_centres
from spana.teams.near_ball import near_ball_answers, needed_range
from spana.video import VideoSource

D, cfgp, pathp, out = Path(sys.argv[1]).expanduser(), sys.argv[2], Path(sys.argv[3]).expanduser(), Path(sys.argv[4]).expanduser()
cfg = load_config(cfgp)
path = read_json(pathp)
validate_ball_path(path)
inputs, segments, stretches = [], [], []
for p in sorted((D / "segs").glob("*.pkl")):
    meta, segs = pickle.load(open(p, "rb"))      # our own cache (the settle-fix run on this machine)
    tdoc = read_json(D / "tracks" / f"{meta['clip']}.tracks.json")
    attach_heads(segs, tdoc, cfg.team)
    stretches += crowd_stretches(meta["clip"], tdoc)
    del tdoc
    gc.collect()
    inputs.append(meta)
    segments += segs
model, tracks = classify(segments, cfg.team, cfg.output.score_decimals, stretches, cfg.appearance.hue_bins)
near = None
if cfg.team.near_ball_answers:
    clip = next(i["clip"] for i in inputs if i["video_sha256"] == path["video"]["sha256"])
    tdoc = read_json(D / "tracks" / f"{clip}.tracks.json")
    ddoc = read_json(D / "modal/DEMO" / f"{clip}.det.json")
    centres = match_centres(segments, cfg.team, cfg.output.score_decimals) if model["status"] == "FITTED" else None
    rng = needed_range(tdoc, path, cfg.team)
    near = near_ball_answers(clip, tdoc, ddoc, path, tracks, centres,
                             iter_frames(VideoSource(str(D / "h264" / f"{clip}.mp4")), rng[0], rng[1]),
                             cfg.appearance, cfg.team, cfg.output.score_decimals)
doc = {"schema": TEAMS_SCHEMA[0], "schema_version": TEAMS_SCHEMA[1], "provenance": {"note": "demo_near.py"},
       "match_id": "DEMO", "inputs": inputs, "team_config": dataclasses.asdict(cfg.team),
       "appearance_config": dataclasses.asdict(cfg.appearance), "feature": "torso_colour_hs_hist_v1",
       "model": model, "tracks": tracks, "near_ball": near}
validate_teams(doc)
out.write_text(json.dumps(doc))
print(model["status"], model["separation"], "near-ball answers", None if near is None else len(near))
