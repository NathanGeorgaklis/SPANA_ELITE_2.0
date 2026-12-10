#!/bin/zsh
# DEV team answers on the settle-on tracks (TRK = dir with F02/F05/F07/F08.trk.json from
# records/track_settle_2026-12-10/run_dev.sh). CFG selects the config; OUT the output dir (outside the repo).
set -e
cd "$(dirname "$0")/../.."
P=~/SPANA_ELITE_2.0/.venv/bin/python; D=~/SPANA_ELITE_2.0/runs/person_view_compare; V=~/Downloads/SPANA_fresh_clips
CFG=${CFG:-config/default.yaml}; O=${OUT:?set OUT}; T=${TRK:?set TRK}; L=data/labels
typeset -A CLIP=(F02 FRESH_02_G1_3000_midfield_buildup_passing F05 FRESH_05_G2_5705_midfield_1v1_duel_backpass_keeper
                 F07 FRESH_07_G3_1205_midfield_passing_switch F08 FRESH_08_G3_2103_attack_into_box_clearance)
mkdir -p $O
t() { PYTHONPATH=. $P -m spana.cli teams --match-id $1 --config $CFG ${@:2} --out $O/$1.teams.json > $O/$1.teams.log 2>&1 }
t DEV_G1 --clip $V/${CLIP[F02]}.mp4 $T/F02.trk.json $D/F02_local.det.json
t DEV_G2 --clip $V/${CLIP[F05]}.mp4 $T/F05.trk.json $D/F05_local.det.json
t DEV_G3 --clip $V/${CLIP[F07]}.mp4 $T/F07.trk.json $D/F07_local.det.json --clip $V/${CLIP[F08]}.mp4 $T/F08.trk.json $D/F08_local.det.json
PYTHONPATH=. $P -m tools.team_score dev --teams $O/DEV_G1.teams.json --clip $L/${CLIP[F02]}/v1 $T/F02.trk.json --out $O/DEV_G1.score.json
PYTHONPATH=. $P -m tools.team_score dev --teams $O/DEV_G2.teams.json --clip $L/${CLIP[F05]}/v1 $T/F05.trk.json --out $O/DEV_G2.score.json
PYTHONPATH=. $P -m tools.team_score dev --teams $O/DEV_G3.teams.json --clip $L/${CLIP[F07]}/v1 $T/F07.trk.json \
  --clip $L/${CLIP[F08]}/v1 $T/F08.trk.json --out $O/DEV_G3.score.json
