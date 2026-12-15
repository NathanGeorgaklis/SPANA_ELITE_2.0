#!/bin/zsh
# The four DEV runs (DECISIONS 2026-12-14), one each, no tuning: tracker re-run on the cached local-detector detections,
# then benchmark, target (unaided + simulated reviewer), teams, team score (records/track_settle_2026-12-10/run_dev.sh).
# Outputs ~/spana-crowd-breaks/<cell>.
cd "$(dirname "$0")/../.."
R=records/track_keep_ambiguous_box_2026-12-14
run() { CFG=$R/$1.config.yaml OUT=~/spana-crowd-breaks/$1 zsh records/track_settle_2026-12-10/run_dev.sh > ~/spana-crowd-breaks/$1.log 2>&1; echo "$1 exit $?" }
run ${1:-off} & run ${2:-a_on} & run ${3:-b_on} & run ${4:-ab_on} & wait
echo RUNS DONE
