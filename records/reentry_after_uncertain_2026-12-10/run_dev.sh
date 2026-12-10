#!/bin/zsh
# DEV target score with re-ID signatures on the settle-on tracks (TRK = ~/spana-track-settle-run/on_final).
# OUT = output dir outside the repo; NAME = prefix of the two score files.
set -e
cd "$(dirname "$0")/../.."
P=~/SPANA_ELITE_2.0/.venv/bin/python; V=~/Downloads/SPANA_fresh_clips; T=${TRK:?set TRK}; O=${OUT:?set OUT}; N=${NAME:-new}
CFG=${CFG:-config/default.yaml}; M=~/SPANA_ELITE_2.0/models/spana_reid_v2.json
typeset -A CLIP=(F02 FRESH_02_G1_3000_midfield_buildup_passing F05 FRESH_05_G2_5705_midfield_1v1_duel_backpass_keeper
                 F07 FRESH_07_G3_1205_midfield_passing_switch F08 FRESH_08_G3_2103_attack_into_box_clearance)
mkdir -p $O; args=()
for c in F02 F05 F07 F08; do
  [ -e $O/$c.emb.json ] || PYTHONPATH=. $P -m spana.cli embed --video $V/${CLIP[$c]}.mp4 --tracks $T/$c.trk.json \
    --config $CFG --model-record $M --out $O/$c.emb.json
  args+=(--clip data/labels/${CLIP[$c]}/v1 $T/$c.trk.json $O/$c.emb.json)
done
PYTHONPATH=. $P -m tools.target_score --config $CFG $args --out $O/${N}_default.json > $O/${N}_default.log 2>&1
PYTHONPATH=. $P -m tools.target_score --config $CFG $args --out $O/${N}_reviewer.json --simulate-reviewer > $O/${N}_reviewer.log 2>&1
