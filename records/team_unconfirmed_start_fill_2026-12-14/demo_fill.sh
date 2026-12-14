#!/bin/zsh
# Demo half with team.start_fill on (looking only): teams, keeper-sides, groups. Outputs ~/spana-unknown-v2/demo_fill.
set -e
cd "$(dirname "$0")/../.."
P=~/SPANA_ELITE_2.0/.venv/bin/python; S=~/spana-unknown-v2/demo; D=~/spana-unknown-v2/demo_fill
R=records/team_unconfirmed_start_fill_2026-12-14
mkdir -p $D; for x in h264 keepers.json modal segs tracks; do ln -sfn $S/$x $D/$x; done
PYTHONPATH=. $P $R/demo_fill.py $D $R/rule_on.config.yaml $D/half.teams.json
rm -f $D/teams_fill.json $D/changes.json
PYTHONPATH=. $P -m spana.cli keeper-sides --teams $D/half.teams.json --keepers $D/keepers.json --tracks $D/tracks/*.tracks.json \
  --config $R/rule_on.config.yaml --changes $D/changes.json --out $D/teams_fill.json
ln -sfn $D/teams_fill.json $D/teams16.json
PYTHONPATH=. $P records/team_unknown_coverage_v2_2026-12-14/diagnose.py demo ~/spana-unknown-v2/diag_demo_fill $D
