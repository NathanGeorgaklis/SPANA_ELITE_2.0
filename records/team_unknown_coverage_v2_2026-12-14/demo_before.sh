#!/bin/zsh
# Demo "before" with today's defaults: the 3-minute piece re-tracked with config/default.yaml (settle rule on), the
# 16 other first-half pieces as used on 2026-12-13 (already settle-on); teams over the half, keepers, keeper sides.
set -e
cd /Users/nathangeorgaklis/SPANA_ELITE_2.0/runs/wt_unknown_v2
PY=/Users/nathangeorgaklis/SPANA_ELITE_2.0/.venv/bin/python; D=~/spana-unknown-v2/demo; N=DEV_G2_2730_180s
[[ -f $D/tracks/$N.tracks.json ]] || PYTHONPATH=. $PY -m spana.cli track --video $D/h264/$N.mp4 --config config/default.yaml \
   --detections $D/modal/DEMO/$N.det.json --out $D/tracks/$N.tracks.json > $D/track.log 2>&1
echo tracked
PYTHONPATH=. $PY ~/spana-keeper-slots/side/run_teams.py spana-unknown-v2/demo DEMO > $D/teams.log 2>&1
echo teams
args=()
for n in $(ls $D/tracks | sed 's/.tracks.json//' | sed 's/^DEV_G2_2730_180s$/G2_H1_02730 DEV_G2_2730_180s/' | sort -k1,1 | awk '{print $NF}'); do
  args+=(--piece $D/h264/$n.mp4 $D/tracks/$n.tracks.json $D/modal/DEMO/$n.det.json)
done
[[ -f $D/keepers.json ]] || PYTHONPATH=. $PY -m spana.cli keepers --match-id DEV_G2 --half 1 --config config/default.yaml --out $D/keepers.json $args > $D/keepers.log 2>&1
echo keepers
rm -f $D/teams16.json $D/changes.json
PYTHONPATH=. $PY -m spana.cli keeper-sides --teams $D/half.teams.json --keepers $D/keepers.json --tracks $D/tracks/*.tracks.json \
  --config config/default.yaml --changes $D/changes.json --out $D/teams16.json > $D/sides.log 2>&1
echo sides
