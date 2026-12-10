#!/bin/zsh
# Settle rule (tracking.settle_uncertain) on DEV FRESH_02 / 05 / 07 / 08: tracker re-run on the cached local-detector
# detections, scored with tools/benchmark.py (transfers), tools/target_score.py (unaided + simulated reviewer) and
# tools/team_score.py. CFG selects the config (settle_on.config.yaml = rule on; rule off was default.yaml at f2eff91, since then
# default.yaml has the rule on and settle_off.config.yaml is the rule-off copy), OUT the
# output directory (outside the repo).
set -euo pipefail
cd "$(dirname "$0")/../.."
P=~/SPANA_ELITE_2.0/.venv/bin/python; D=~/SPANA_ELITE_2.0/runs/person_view_compare; V=~/Downloads/SPANA_fresh_clips
CFG=${CFG:-config/default.yaml}; O=${OUT:?set OUT}; L=data/labels
typeset -A CLIP=(F02 FRESH_02_G1_3000_midfield_buildup_passing F05 FRESH_05_G2_5705_midfield_1v1_duel_backpass_keeper
                 F07 FRESH_07_G3_1205_midfield_passing_switch F08 FRESH_08_G3_2103_attack_into_box_clearance)
mkdir -p $O
for c in F02 F05 F07 F08; do
  n=${CLIP[$c]}
  PYTHONPATH=. $P -m spana.cli track --video $V/$n.mp4 --config $CFG --detections $D/${c}_local.det.json \
    --out $O/$c.trk.json > $O/$c.track.log 2>&1
  PYTHONPATH=. $P tools/benchmark.py --labels $L/$n/v1 --detections $D/${c}_local.det.json --tracks $O/$c.trk.json \
    --decisions $O/$c.trk.decisions.jsonl --out $O/$c.bench.json --rule NESTED_V2 > $O/$c.bench.log 2>&1
done
args=(); for c in F02 F05 F07 F08; do args+=(--clip $L/${CLIP[$c]}/v1 $O/$c.trk.json); done
PYTHONPATH=. $P -m tools.target_score --config $CFG $args --out $O/target_default.json > $O/target_default.log 2>&1
PYTHONPATH=. $P -m tools.target_score --config $CFG $args --out $O/target_reviewer.json --simulate-reviewer > $O/target_reviewer.log 2>&1
t() { PYTHONPATH=. $P -m spana.cli teams --match-id $1 --config $CFG ${@:3} --out $O/$1.teams.json > $O/$1.teams.log 2>&1 }
t DEV_G1 - --clip $V/${CLIP[F02]}.mp4 $O/F02.trk.json $D/F02_local.det.json
t DEV_G2 - --clip $V/${CLIP[F05]}.mp4 $O/F05.trk.json $D/F05_local.det.json
t DEV_G3 - --clip $V/${CLIP[F07]}.mp4 $O/F07.trk.json $D/F07_local.det.json --clip $V/${CLIP[F08]}.mp4 $O/F08.trk.json $D/F08_local.det.json
PYTHONPATH=. $P -m tools.team_score dev --teams $O/DEV_G1.teams.json --clip $L/${CLIP[F02]}/v1 $O/F02.trk.json --out $O/DEV_G1.score.json > /dev/null
PYTHONPATH=. $P -m tools.team_score dev --teams $O/DEV_G2.teams.json --clip $L/${CLIP[F05]}/v1 $O/F05.trk.json --out $O/DEV_G2.score.json > /dev/null
PYTHONPATH=. $P -m tools.team_score dev --teams $O/DEV_G3.teams.json --clip $L/${CLIP[F07]}/v1 $O/F07.trk.json \
  --clip $L/${CLIP[F08]}/v1 $O/F08.trk.json --out $O/DEV_G3.score.json > /dev/null
echo DONE
