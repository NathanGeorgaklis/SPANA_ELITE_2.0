#!/bin/zsh
# Settle grid on DEV (tracker re-run, not a simulation): settle_max_overlap_iou 0.0 / 0.1 / 0.2 x settle_s 1.0 / 0.5.
# Each cell = records/track_settle_2026-12-10/run_dev.sh (track, bench, target unaided + reviewer, teams, team score)
# with that cell's config (copy of config/default.yaml, only the two settle keys changed). Outputs ~/spana-crowd-track/<cell>.
cd "$(dirname "$0")/../.."
R=records/track_crowd_uncertainty_2026-12-14
run() { CFG=$R/$1.config.yaml OUT=~/spana-crowd-track/$1 zsh records/track_settle_2026-12-10/run_dev.sh > ~/spana-crowd-track/$1.log 2>&1; echo "$1 exit $?" }
run ov0.0_s1.0 & run ov0.1_s1.0 & run ov0.2_s1.0 & wait
run ov0.0_s0.5 & run ov0.1_s0.5 & run ov0.2_s0.5 & wait
echo GRID DONE
