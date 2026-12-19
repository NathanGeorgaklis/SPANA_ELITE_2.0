#!/bin/sh
# Step 2: local detection (person view and ball view) of the approved pieces. Nothing is uploaded.
#   sh records/broadcast_ceiling_look_2026-12-19/run_detect.sh PIECES_DIR DOCS_DIR MODEL_RECORD PYTHON
set -e
for f in "$1"/*.mp4; do
  n=$(basename "$f" .mp4)
  [ -f "$2/$n.det.json" ] && continue
  PYTHONPATH=. "$4" -m spana.cli detect --backend local --video "$f" --config config/default.yaml \
    --dataset-config config/roboflow.yaml --model-record "$3" --runtime torch --device mps \
    --out "$2/$n.det.json" --ball-out "$2/$n.balldet.json"
  echo "done $n $(date)"
done
