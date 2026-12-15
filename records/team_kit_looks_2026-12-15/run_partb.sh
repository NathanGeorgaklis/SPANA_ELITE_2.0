#!/bin/zsh
# Part B (DECISIONS 2026-12-15): one run, the rule off (config/default.yaml) and on (rule_on.config.yaml), on the
# adopted tracks (records/track_settle_split_fix_2026-12-15: DEV ~/spana-settle-fix/ov0.2_s0.5, demo half
# ~/spana-settle-fix/demo_ov0.2_s0.5). DEV: teams per match, team score, target (unaided + reviewer).
# Demo half (looking only): teams from the cached segments, the half's keepers (unchanged: they read tracks only),
# keeper-sides. Outputs ~/spana-kit-looks/partb/<off|on>.
set -e
cd "$(dirname "$0")/../.."
P=~/SPANA_ELITE_2.0/.venv/bin/python; T=~/spana-settle-fix/ov0.2_s0.5; H=~/spana-settle-fix/demo_ov0.2_s0.5
D=~/SPANA_ELITE_2.0/runs/person_view_compare; V=~/Downloads/SPANA_fresh_clips; L=data/labels
typeset -A CLIP=(F02 FRESH_02_G1_3000_midfield_buildup_passing F05 FRESH_05_G2_5705_midfield_1v1_duel_backpass_keeper
                 F07 FRESH_07_G3_1205_midfield_passing_switch F08 FRESH_08_G3_2103_attack_into_box_clearance)
R=records/team_kit_looks_2026-12-15
cell() {
  local c=$1 CFG=$2 O=~/spana-kit-looks/partb/$1; mkdir -p $O/demo
  t() { PYTHONPATH=. $P -m spana.cli teams --match-id $1 --config $CFG ${@:3} --out $O/$1.teams.json > $O/$1.teams.log 2>&1 }
  t DEV_G1 - --clip $V/${CLIP[F02]}.mp4 $T/F02.trk.json $D/F02_local.det.json
  t DEV_G2 - --clip $V/${CLIP[F05]}.mp4 $T/F05.trk.json $D/F05_local.det.json
  t DEV_G3 - --clip $V/${CLIP[F07]}.mp4 $T/F07.trk.json $D/F07_local.det.json --clip $V/${CLIP[F08]}.mp4 $T/F08.trk.json $D/F08_local.det.json
  PYTHONPATH=. $P -m tools.team_score dev --teams $O/DEV_G1.teams.json --clip $L/${CLIP[F02]}/v1 $T/F02.trk.json --out $O/DEV_G1.score.json > /dev/null
  PYTHONPATH=. $P -m tools.team_score dev --teams $O/DEV_G2.teams.json --clip $L/${CLIP[F05]}/v1 $T/F05.trk.json --out $O/DEV_G2.score.json > /dev/null
  PYTHONPATH=. $P -m tools.team_score dev --teams $O/DEV_G3.teams.json --clip $L/${CLIP[F07]}/v1 $T/F07.trk.json \
    --clip $L/${CLIP[F08]}/v1 $T/F08.trk.json --out $O/DEV_G3.score.json > /dev/null
  args=(); for k in F02 F05 F07 F08; do args+=(--clip $L/${CLIP[$k]}/v1 $T/$k.trk.json); done
  PYTHONPATH=. $P -m tools.target_score --config $CFG $args --out $O/target_default.json > /dev/null 2>&1
  PYTHONPATH=. $P -m tools.target_score --config $CFG $args --out $O/target_reviewer.json --simulate-reviewer > /dev/null 2>&1
  PYTHONPATH=. $P records/team_crowd_answers_2026-12-14/demo_crowd.py $H $CFG $O/demo/half.teams.json > $O/demo/teams.log 2>&1
  PYTHONPATH=. $P -m spana.cli keeper-sides --teams $O/demo/half.teams.json --keepers $H/keepers.json --tracks $H/tracks/*.tracks.json \
    --config $CFG --changes $O/demo/changes.json --out $O/demo/teams16.json > $O/demo/sides.log 2>&1
  echo "$c done"
}
cell off config/default.yaml & cell on $R/rule_on.config.yaml & wait
