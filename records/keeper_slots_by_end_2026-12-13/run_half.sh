#!/bin/zsh
# Keeper slots of one half from its pieces. Usage: run_half.sh HALF_DIR DET_SUBDIR MATCH_ID OUT.json HALF_NO [CONFIG]
# HALF_DIR holds h264/<piece>.mp4, tracks/<piece>.tracks.json and modal/<DET_SUBDIR>/<piece>.det.json.
H=$1; D=$2; M=$3; OUT=$4; HN=$5; CFG=${6:-config/default.yaml}
PY=/Users/nathangeorgaklis/SPANA_ELITE_2.0/.venv/bin/python
args=()
for t in $H/tracks/*.tracks.json; do
  n=$(basename $t .tracks.json)
  args+=(--piece $H/h264/$n.mp4 $t $H/modal/$D/$n.det.json)
done
PYTHONPATH=. $PY -m spana.cli keepers --match-id $M --half $HN --config $CFG --out $OUT $args
