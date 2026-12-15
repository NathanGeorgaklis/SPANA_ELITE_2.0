#!/bin/zsh
# Demo half with team.crowd_answers on (looking only): teams, keeper-sides. Outputs ~/spana-crowd-answers/demo_crowd.
set -e
cd "$(dirname "$0")/../.."
P=~/SPANA_ELITE_2.0/.venv/bin/python; S=~/spana-unknown-v2/demo; D=~/spana-crowd-answers/demo_crowd
R=records/team_crowd_answers_2026-12-14
mkdir -p $D; for x in h264 keepers.json modal segs tracks; do ln -sfn $S/$x $D/$x; done
PYTHONPATH=. $P $R/demo_crowd.py $D $R/rule_on.config.yaml $D/half.teams.json
rm -f $D/teams_crowd.json $D/changes.json
PYTHONPATH=. $P -m spana.cli keeper-sides --teams $D/half.teams.json --keepers $D/keepers.json --tracks $D/tracks/*.tracks.json \
  --config $R/rule_on.config.yaml --changes $D/changes.json --out $D/teams_crowd.json
