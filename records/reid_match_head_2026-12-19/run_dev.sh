#!/bin/zsh
# DEV evaluation of the per-match appearance head beside re-ID v2 (records/reid_match_head_2026-12-19).
# DEV only: the four labelled clips and, per clip, three 180 s pieces of the same half (manifest.json). No EVAL.
set -e
cd "$(dirname "$0")/../.."
P=${PYTHON:-.venv/bin/python}; export PYTHONPATH=.
R=records/reid_match_head_2026-12-19; S=${OUT:-$HOME/spana-samekit}; V=$HOME/Downloads/SPANA_fresh_clips
mkdir -p $S/dev $S/again $S/final
# 1. the labelled crops and the test lists (the cue eval's own code and seed), and the seen-again cases
specs=(); for c in "F05 FRESH_05_G2_5705_midfield_1v1_duel_backpass_keeper" "F07 FRESH_07_G3_1205_midfield_passing_switch" \
                   "F02 FRESH_02_G1_3000_midfield_buildup_passing" "F08 FRESH_08_G3_2103_attack_into_box_clearance"; do
  set -- ${=c}; B=$HOME/spana-player-confirmation-run/base
  specs+=(data/labels/$2/v1:$V/$2.mp4:$B/${1}_ours.trk.json:$B/${1}_ours.trk.decisions.jsonl)
  $P -m tools.dev.samekit_seen_again cache $S/again/$1.pkl data/labels/$2/v1 $V/$2.mp4 $HOME/spana-settle-fix/ov0.2_s0.5/$1.trk.json
done
$P -m tools.dev.samekit_eval cache $S/dev $specs
# 2. per clip: fit the head from the match's own pieces (product code, no labels), embed the test crops
$P -m tools.dev.samekit_run $R/manifest.json $R/head_on.yaml $S/final
# 3. re-ID v2 on the same crops, then the side-by-side report
M=$HOME/spana-reid-v5-eval/models_v2/spana_reid.onnx
$P -m tools.dev.samekit_eval embed-onnx $S/dev $S/final/emb_reid_v2.npz $M
$P -m tools.dev.samekit_seen_again onnx $S/final/again_reid_v2.json $R/manifest.json $M
$P -m tools.dev.samekit_report $R/manifest.json $S/final reid_v2=$S/final/emb_reid_v2.npz:$S/final/again_reid_v2.json \
   general=$S/final/emb_general.npz:$S/final/again_general.json match_head=$S/final/emb_head.npz:$S/final/again_head.json
