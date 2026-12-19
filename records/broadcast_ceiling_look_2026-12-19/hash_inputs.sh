#!/bin/zsh
# Adjacent-layer check: the DEV and demo documents hash the same before and after this task.
#     zsh records/broadcast_ceiling_look_2026-12-19/hash_inputs.sh > inputs_before.sha256   (and inputs_after.sha256)
{ ls ~/spana-settle-fix/ov0.2_s0.5/*.trk.json ~/spana-settle-fix/ov0.2_s0.5/*.teams.json ~/spana-target-carry/score/C/docs/*.json \
     ~/spana-target-carry/emb/*.json ~/spana-settle-fix/demo_ov0.2_s0.5/tracks/DEV_G2_2730_180s.tracks.json \
     ~/spana-settle-fix/demo_ov0.2_s0.5/teams16.json ~/spana-settle-fix/demo_ov0.2_s0.5/keepers.json \
     ~/spana-target-carry/demo_final/*.json } | sort | xargs shasum -a 256 | sed "s|$HOME|~|"
