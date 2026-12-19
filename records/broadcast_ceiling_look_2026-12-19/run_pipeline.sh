#!/bin/zsh
# Step 2 after detection: today's pipeline on the approved pieces with config/default.yaml unchanged (bridge ON,
# re-find after exit ON, carry OFF). Tracks, teams (the pieces as one match), keeper slots of the half from the pieces
# only, keeper sides, ball, ball path, re-ID embeddings. Every document is written to DOCS_DIR, outside the repository.
#     zsh records/broadcast_ceiling_look_2026-12-19/run_pipeline.sh PIECES_DIR DOCS_DIR PYTHON
set -e
cd "$(dirname "$0")/../.."
V=$1; D=$2; P=$3; CFG=config/default.yaml; M=BROADCAST_LOOK
pieces=($(ls $V | grep '\.mp4$' | sed 's/.mp4//'))
one() {
  [[ -f $D/$1.trk.json ]] || PYTHONPATH=. $P -m spana.cli track --video $V/$1.mp4 --config $CFG --detections $D/$1.det.json \
      --out $D/$1.trk.json > $D/$1.track.log 2>&1
  [[ -f $D/$1.ball.json ]] || PYTHONPATH=. $P -m spana.cli ball --video $V/$1.mp4 --config $CFG --detections $D/$1.balldet.json \
      --tracks $D/$1.trk.json --out $D/$1.ball.json > $D/$1.ball.log 2>&1
  [[ -f $D/$1.path.json ]] || PYTHONPATH=. $P -m spana.cli ball-path --ball $D/$1.ball.json --config $CFG --out $D/$1.path.json \
      > $D/$1.path.log 2>&1
  [[ -f $D/$1.emb.json ]] || PYTHONPATH=. $P -m spana.cli embed --video $V/$1.mp4 --tracks $D/$1.trk.json --config $CFG \
      --model-record models/spana_reid_v2.json --out $D/$1.emb.json > $D/$1.embed.log 2>&1
}
for n in $pieces; do one $n & done; wait
echo tracked
clips=(); parts=()
for n in $pieces; do clips+=(--clip $V/$n.mp4 $D/$n.trk.json $D/$n.det.json); parts+=(--piece $V/$n.mp4 $D/$n.trk.json $D/$n.det.json); done
PYTHONPATH=. $P -m spana.cli teams --match-id $M --config $CFG $clips --out $D/teams_before_slots.json > $D/teams.log 2>&1
PYTHONPATH=. $P -m spana.cli keepers --match-id $M --half 1 --config $CFG $parts --out $D/keepers.json > $D/keepers.log 2>&1
PYTHONPATH=. $P -m spana.cli keeper-sides --teams $D/teams_before_slots.json --keepers $D/keepers.json --tracks $D/*.trk.json \
  --config $CFG --changes $D/keeper_changes.json --out $D/teams.json > $D/sides.log 2>&1
echo DONE
