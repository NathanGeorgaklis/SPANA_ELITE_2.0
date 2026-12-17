#!/bin/zsh
# The one scoring run (DECISIONS 2026-12-17): tools/target_score on DEV (re-ID embeddings for every run), unaided
# (with the per-player documents) and with the simulated reviewer, for A today (bridges of today's stage), B carry,
# C re-find, D both (each with its own stage output). Inputs hashed before and after. Then compare.py.
set -e
cd "$(dirname "$0")/../.."
P=~/SPANA_ELITE_2.0/.venv/bin/python; T=~/spana-settle-fix/ov0.2_s0.5; L=data/labels; R=records/target_carry_2026-12-17
E=~/spana-target-carry/emb; O=~/spana-target-carry/score
typeset -A CLIP=(F02 FRESH_02_G1_3000_midfield_buildup_passing F05 FRESH_05_G2_5705_midfield_1v1_duel_backpass_keeper
                 F07 FRESH_07_G3_1205_midfield_passing_switch F08 FRESH_08_G3_2103_attack_into_box_clearance)
hashes() { shasum -a 256 $T/F0?.trk.json $T/DEV_G?.teams.json ~/spana-settle-fix/demo_ov0.2_s0.5/keepers.json \
             ~/spana-settle-fix/demo_ov0.2_s0.5/tracks/DEV_G2_2730_180s.tracks.json ~/spana-kit-looks/partb/on/DEV_G?.teams.json }
mkdir -p $O; hashes > $O/inputs_before.sha256
args=(); for k in F02 F05 F07 F08; do args+=(--clip $L/${CLIP[$k]}/v1 $T/$k.trk.json $E/$k.emb.json); done
typeset -A CFG=(A config/default.yaml B $R/carry_on.config.yaml C $R/reacquire_on.config.yaml D $R/both_on.config.yaml)
typeset -A STG=(A ~/spana-target-crowds/partB B ~/spana-target-carry/stage_carry C ~/spana-target-carry/stage_reacquire D ~/spana-target-carry/stage_both)
for v in A B C D; do
  S=${STG[$v]}; mkdir -p $O/$v/docs
  B=$S/bridges.json; [ -f $S/bridges_dev.json ] && B=$S/bridges_dev.json
  extra=(--bridges $B)
  [ -f $S/carries.json ] && extra+=(--carries $S/carries.json)
  PYTHONPATH=. $P -m tools.target_score --config ${CFG[$v]} $extra $args --out $O/$v/unaided.json --artifacts-dir $O/$v/docs > $O/$v/unaided.log 2>&1
  PYTHONPATH=. $P -m tools.target_score --config ${CFG[$v]} $extra $args --out $O/$v/reviewer.json --simulate-reviewer > $O/$v/reviewer.log 2>&1
  echo "$v done"
done
hashes > $O/inputs_after.sha256
cmp $O/inputs_before.sha256 $O/inputs_after.sha256 && echo "inputs byte-identical"
