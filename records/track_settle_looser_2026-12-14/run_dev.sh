#!/bin/zsh
# Looser settle on DEV (DECISIONS 2026-12-14), one run per setting on the Task 1 tracks config (rule A on):
# records/track_settle_2026-12-10/run_dev.sh with each cell's config. Outputs ~/spana-settle-looser/<cell>.
cd "$(dirname "$0")/../.."
R=records/track_settle_looser_2026-12-14
mkdir -p ~/spana-settle-looser
run() { CFG=$R/$1.config.yaml OUT=~/spana-settle-looser/$1 zsh records/track_settle_2026-12-10/run_dev.sh > ~/spana-settle-looser/$1.log 2>&1; echo "$1 exit $?" }
run ov0.0_s1.0 & run ov0.1_s0.5 & run ov0.2_s0.5 & wait
echo RUNS DONE
