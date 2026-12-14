#!/bin/zsh
# Demo half (looking only, DECISIONS 2026-12-14 bar point 4): the 17 first-half pieces of DEV Game 2 (the 16 pieces of
# ~/spana-half-run and the 3-minute demo piece) re-tracked with CELL's config, then teams (crowd answers, as today),
# keepers and keeper-sides. Outputs ~/spana-crowd-breaks/demo_<CELL> (CFG / DEMO_OUT override the config and output).
#     zsh records/track_keep_ambiguous_box_2026-12-14/demo_half.sh CELL
set -e
cd "$(dirname "$0")/../.."
R=records/track_keep_ambiguous_box_2026-12-14; CFG=${CFG:-$R/$1.config.yaml}
P=~/SPANA_ELITE_2.0/.venv/bin/python; S=~/spana-unknown-v2/demo; D=${DEMO_OUT:-~/spana-crowd-breaks/demo_$1}
mkdir -p $D/tracks; for x in h264 modal; do ln -sfn $S/$x $D/$x; done
pieces=($(ls $S/modal/DEMO | sed 's/.det.json//'))
one() { [[ -f $D/tracks/$1.tracks.json ]] || PYTHONPATH=. $P -m spana.cli track --video $D/h264/$1.mp4 --config $CFG \
          --detections $D/modal/DEMO/$1.det.json --out $D/tracks/$1.tracks.json > $D/track_$1.log 2>&1
        [[ -f $D/segs/$1.pkl ]] || PYTHONPATH=. $P $R/demo_segs.py $D $CFG $1 >> $D/segs.log 2>&1 }
for i in {1..${#pieces}}; do one ${pieces[$i]} & (( i % 4 == 0 )) && wait; done; wait
echo tracked
PYTHONPATH=. $P records/team_crowd_answers_2026-12-14/demo_crowd.py $D $CFG $D/half.teams.json > $D/teams.log 2>&1
args=()
for n in $(ls $D/tracks | grep "\.tracks\.json$" | sed 's/.tracks.json//' | sed 's/^DEV_G2_2730_180s$/G2_H1_02730 DEV_G2_2730_180s/' | sort -k1,1 | awk '{print $NF}'); do
  args+=(--piece $D/h264/$n.mp4 $D/tracks/$n.tracks.json $D/modal/DEMO/$n.det.json)
done
PYTHONPATH=. $P -m spana.cli keepers --match-id DEV_G2 --half 1 --config $CFG --out $D/keepers.json $args > $D/keepers.log 2>&1
rm -f $D/teams16.json $D/changes.json
PYTHONPATH=. $P -m spana.cli keeper-sides --teams $D/half.teams.json --keepers $D/keepers.json --tracks $D/tracks/*.tracks.json \
  --config $CFG --changes $D/changes.json --out $D/teams16.json > $D/sides.log 2>&1
echo DONE $1
