#!/bin/zsh
# One DEV run of team.start_fill (DECISIONS 2026-12-14): teams + team scores + target records, before (config/default.yaml,
# rule off) and after (rule_on.config.yaml), on today's DEV tracks (~/spana-unknown-v2/base). Outputs outside the repo.
set -e
cd "$(dirname "$0")/../.."
P=~/SPANA_ELITE_2.0/.venv/bin/python; T=~/spana-unknown-v2/base; L=data/labels; R=records/team_unconfirmed_start_fill_2026-12-14
typeset -A CLIP=(F02 FRESH_02_G1_3000_midfield_buildup_passing F05 FRESH_05_G2_5705_midfield_1v1_duel_backpass_keeper
                 F07 FRESH_07_G3_1205_midfield_passing_switch F08 FRESH_08_G3_2103_attack_into_box_clearance)
for side in before after; do
  O=~/spana-unknown-v2/fill_$side
  [[ $side == before ]] && C=config/default.yaml || C=$R/rule_on.config.yaml
  CFG=$C OUT=$O TRK=$T zsh records/team_uncertain_2026-12-10/run_dev.sh
  args=(); for c in F02 F05 F07 F08; do args+=(--clip $L/${CLIP[$c]}/v1 $T/$c.trk.json); done
  PYTHONPATH=. $P -m tools.target_score --config $C $args --out $O/target_default.json > $O/target_default.log 2>&1
  echo $side done
done
