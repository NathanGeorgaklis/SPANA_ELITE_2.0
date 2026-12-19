"""Find-again stage (`target.find_again`, spana.target 2.14.0; DECISIONS 2026-12-19): the offline stage after the
follower (and its SAM 2 bridges) that finds the followed player again with the per-match appearance head.

    python -m tools.target_find_again --manifest M.json --config C.yaml --head-config H.yaml --out FINDS.json

M.json: {"clips": [{"clip": NAME, "tracks": TRK.json, "head_crops": CROPS.npz (spana.cli head-crops),
"teams": TEAMS.json or null, "keepers": KEEPERS.json or null, "targets": {PLAYER: TARGET.json}}]}. Each TARGET.json
is the player's spana.target document without finds (its frames are the answers searched). Writes
{clip: {player: {"finds": [...], "find_again": {...}, "log": [...]}}}: `finds` + `find_again` go to
spana.identity.follower.target_document (tools.target_score --finds); `log` is every search, across-cut ones included.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from spana.artifacts import read_json, sha256_doc, validate_tracks, write_json_atomic
from spana.config import load_config
from spana.identity.find_again import HeadCrops, find_again, held_by_keepers, restore, team_labels
from spana.identity.match_head import load_head_config


def stage(manifest: dict, cfg, margin: float) -> dict:
    out: dict = {}
    for c in manifest["clips"]:
        tdoc = read_json(Path(c["tracks"]).expanduser())
        validate_tracks(tdoc)
        crops = HeadCrops.load(Path(c["head_crops"]).expanduser(), sha256_doc(tdoc))
        teams = read_json(Path(c["teams"]).expanduser()) if c.get("teams") else None
        labels = team_labels(teams, c["clip"]) if teams is not None else None
        keepers = read_json(Path(c["keepers"]).expanduser()) if c.get("keepers") else None
        per = out.setdefault(c["clip"], {})
        for pid, path in sorted(c["targets"].items()):
            doc = read_json(Path(path).expanduser())
            if doc["tracks_sha256"] != sha256_doc(tdoc):
                raise SystemExit(f"{path}: made from another tracks document")
            frames = restore(doc["frames"], doc.get("finds", []))
            own = {fr["track_id"] for fr in frames if fr["state"] == "TARGET"}
            held = held_by_keepers(keepers, c["clip"], own) if keepers is not None else {}
            finds, log = find_again(tdoc, frames, crops, cfg.target, margin, labels, held)
            per[pid] = {"finds": finds, "log": log,
                        "find_again": {"head_crops_sha256": crops.sha256(), "head_model": crops.meta["model"],
                                       "margin": margin, "teams_sha256": None if teams is None else sha256_doc(teams),
                                       "held_tracks": len(held)}}
    return out


def main(argv: Optional[list] = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--head-config", required=True, help="config/reid_match_head.yaml: the pinned margin")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    if not cfg.target.find_again:
        raise SystemExit(f"{a.config}: target.find_again is false")
    mc = load_head_config(a.head_config)
    res = stage(json.loads(Path(a.manifest).read_text()), cfg, mc.margin)
    write_json_atomic(a.out, res)
    for clip, per in res.items():
        for pid, e in per.items():
            for fd in e["finds"]:
                print(clip, pid, fd["track_id"], fd["from_frame"], fd["to_frame"], fd["ended"],
                      fd["evidence"]["scores"], fd["evidence"]["seconds"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
