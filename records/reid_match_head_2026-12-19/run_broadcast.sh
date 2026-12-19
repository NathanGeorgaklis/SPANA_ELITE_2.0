#!/bin/zsh
# BROADCAST_LOOK: ONE run, nothing changed after it. Local only, numbers only (see broadcast_check.py).
set -e
cd "$(dirname "$0")/../.."
R=records/reid_match_head_2026-12-19; B=$HOME/spana-broadcast-look
PYTHONPATH=. ${PYTHON:-.venv/bin/python} $R/broadcast_check.py $R/head_on.yaml $B/docs $B/pieces $B/review_key.json \
  records/broadcast_ceiling_look_2026-12-19/score/answers_frozen.json $R/manifest.json \
  $HOME/spana-samekit/broadcast_numbers.json $HOME/spana-samekit/broadcast_head.npz
