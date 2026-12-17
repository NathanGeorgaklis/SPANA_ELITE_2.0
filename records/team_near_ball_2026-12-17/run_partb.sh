#!/bin/zsh
# Part B (DECISIONS 2026-12-17): ONE run, the rule off (config/default.yaml) and on (rule_on.config.yaml), on the
# adopted tracks (DEV ~/spana-settle-fix/ov0.2_s0.5, demo half ~/spana-settle-fix/demo_ov0.2_s0.5), with the DEV ball
# paths made with today's config (~/spana-near-ball/dev_paths) and the demo piece's ball path. DEV: teams per match,
# team score. Demo half (looking only): teams + near-ball answers on the piece, keeper-sides. Outputs
# ~/spana-near-ball/partb/<off|on>; then compare_partb.py.
set -e
cd "$(dirname "$0")/../.."
P=~/SPANA_ELITE_2.0/.venv/bin/python; T=~/spana-settle-fix/ov0.2_s0.5; H=~/spana-settle-fix/demo_ov0.2_s0.5
D=~/SPANA_ELITE_2.0/runs/person_view_compare; V=~/Downloads/SPANA_fresh_clips; L=data/labels; BP=~/spana-near-ball/dev_paths
DP=~/spana-ball-run/demo/DEV_G2_2730_180s.path_main.json
typeset -A CLIP=(F02 FRESH_02_G1_3000_midfield_buildup_passing F05 FRESH_05_G2_5705_midfield_1v1_duel_backpass_keeper
                 F07 FRESH_07_G3_1205_midfield_passing_switch F08 FRESH_08_G3_2103_attack_into_box_clearance)
R=records/team_near_ball_2026-12-17
cell() {
  local c=$1 CFG=$2 O=~/spana-near-ball/partb/$1; mkdir -p $O/demo
  t() { PYTHONPATH=. $P -m spana.cli teams --match-id $1 --config $CFG ${@:2} --out $O/$1.teams.json > $O/$1.teams.log 2>&1 }
  t DEV_G1 --clip $V/${CLIP[F02]}.mp4 $T/F02.trk.json $D/F02_local.det.json --ball-path $BP/${CLIP[F02]}.path.json
  t DEV_G2 --clip $V/${CLIP[F05]}.mp4 $T/F05.trk.json $D/F05_local.det.json --ball-path $BP/${CLIP[F05]}.path.json
  t DEV_G3 --clip $V/${CLIP[F07]}.mp4 $T/F07.trk.json $D/F07_local.det.json --ball-path $BP/${CLIP[F07]}.path.json \
           --clip $V/${CLIP[F08]}.mp4 $T/F08.trk.json $D/F08_local.det.json --ball-path $BP/${CLIP[F08]}.path.json
  PYTHONPATH=. $P -m tools.team_score dev --teams $O/DEV_G1.teams.json --clip $L/${CLIP[F02]}/v1 $T/F02.trk.json --out $O/DEV_G1.score.json > /dev/null
  PYTHONPATH=. $P -m tools.team_score dev --teams $O/DEV_G2.teams.json --clip $L/${CLIP[F05]}/v1 $T/F05.trk.json --out $O/DEV_G2.score.json > /dev/null
  PYTHONPATH=. $P -m tools.team_score dev --teams $O/DEV_G3.teams.json --clip $L/${CLIP[F07]}/v1 $T/F07.trk.json \
    --clip $L/${CLIP[F08]}/v1 $T/F08.trk.json --out $O/DEV_G3.score.json > /dev/null
  PYTHONPATH=. $P $R/demo_near.py $H $CFG $DP $O/demo/half.teams.json > $O/demo/teams.log 2>&1
  PYTHONPATH=. $P -m spana.cli keeper-sides --teams $O/demo/half.teams.json --keepers $H/keepers.json --tracks $H/tracks/*.tracks.json \
    --config $CFG --changes $O/demo/changes.json --out $O/demo/teams16.json > $O/demo/sides.log 2>&1
  echo "$c done"
}
cell off config/default.yaml & cell on $R/rule_on.config.yaml & wait
