#!/bin/zsh
# Settle split fix (DECISIONS 2026-12-15): the settle grid once, tracker re-run with the fix.
# DEV FRESH_02 / 05 / 07 / 08 per cell (records/track_settle_2026-12-10/run_dev.sh), then the 17-piece demo half per
# cell (records/track_keep_ambiguous_box_2026-12-14/demo_half.sh: track, teams, keepers, keeper-sides; looking only).
# Outputs ~/spana-settle-fix/<cell> and ~/spana-settle-fix/demo_<cell>.
cd "$(dirname "$0")/../.."
R=records/track_settle_split_fix_2026-12-15; O=~/spana-settle-fix; mkdir -p $O
cells=(ov0.0_s1.0 ov0.1_s0.5 ov0.2_s0.5)
dev() { CFG=$R/$1.config.yaml OUT=$O/$1 zsh records/track_settle_2026-12-10/run_dev.sh > $O/$1.log 2>&1; echo "dev $1 exit $?" }
for c in $cells; do dev $c & done; wait
for c in $cells; do
  CFG=$R/$c.config.yaml DEMO_OUT=$O/demo_$c zsh records/track_keep_ambiguous_box_2026-12-14/demo_half.sh $c > $O/demo_$c.out 2>&1
  echo "demo $c exit $?"
done
echo ALL DONE
