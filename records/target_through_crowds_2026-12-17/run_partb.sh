#!/bin/zsh
# Part B scoring (DECISIONS 2026-12-17): ONE run of tools/target_score on DEV, unaided and with the simulated reviewer,
# without the bridges (config/default.yaml, the rule off) and with them (rule_on.config.yaml + the stage's
# bridges.json, ~/spana-target-crowds/partB). Inputs are hashed before and after: the stage writes only target
# documents. Outputs ~/spana-target-crowds/score/<off|on>; then compare_partb.py.
set -e
cd "$(dirname "$0")/../.."
P=~/SPANA_ELITE_2.0/.venv/bin/python; T=~/spana-settle-fix/ov0.2_s0.5; L=data/labels; R=records/target_through_crowds_2026-12-17
B=~/spana-target-crowds/partB/bridges_dev.json; O=~/spana-target-crowds/score
typeset -A CLIP=(F02 FRESH_02_G1_3000_midfield_buildup_passing F05 FRESH_05_G2_5705_midfield_1v1_duel_backpass_keeper
                 F07 FRESH_07_G3_1205_midfield_passing_switch F08 FRESH_08_G3_2103_attack_into_box_clearance)
mkdir -p $O/off/docs $O/on/docs
hashes() { shasum -a 256 $T/F0?.trk.json $T/DEV_G?.teams.json ~/spana-settle-fix/demo_ov0.2_s0.5/keepers.json \
             ~/spana-settle-fix/demo_ov0.2_s0.5/tracks/DEV_G2_2730_180s.tracks.json ~/spana-kit-looks/partb/on/DEV_G?.teams.json }
hashes > $O/inputs_before.sha256
args=(); for k in F02 F05 F07 F08; do args+=(--clip $L/${CLIP[$k]}/v1 $T/$k.trk.json); done
PYTHONPATH=. $P -m tools.target_score --config config/default.yaml $args --out $O/off/unaided.json --artifacts-dir $O/off/docs > $O/off/unaided.log 2>&1
PYTHONPATH=. $P -m tools.target_score --config config/default.yaml $args --out $O/off/reviewer.json --simulate-reviewer > $O/off/reviewer.log 2>&1
PYTHONPATH=. $P -m tools.target_score --config $R/rule_on.config.yaml --bridges $B $args --out $O/on/unaided.json --artifacts-dir $O/on/docs > $O/on/unaided.log 2>&1
PYTHONPATH=. $P -m tools.target_score --config $R/rule_on.config.yaml --bridges $B $args --out $O/on/reviewer.json --simulate-reviewer > $O/on/reviewer.log 2>&1
hashes > $O/inputs_after.sha256
cmp $O/inputs_before.sha256 $O/inputs_after.sha256 && echo "inputs byte-identical"
