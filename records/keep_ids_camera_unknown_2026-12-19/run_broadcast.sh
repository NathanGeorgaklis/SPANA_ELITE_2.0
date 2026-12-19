#!/bin/zsh
# The ONE run on the four BROADCAST_LOOK pieces with tracking.camera_unknown_carry ON (carry_on.config.yaml = default
# with that one switch). Same steps as records/broadcast_ceiling_look_2026-12-19/run_pipeline.sh, the detections of
# that run reused (linked), every document written to DOCS_DIR outside the repository. Local only: no upload, so the
# SAM 2 bridge stage is NOT run and the target is followed without bridges ("unaided"), to be compared with the
# earlier unaided run as well as with the earlier bridged one.
# A step whose document exists is not run again (the first start stopped at the re-ID step: the model folder was
# not linked into this worktree; the tracks, ball and team documents of that start were kept as they were).
#     zsh records/keep_ids_camera_unknown_2026-12-19/run_broadcast.sh PIECES_DIR OLD_DOCS_DIR DOCS_DIR PYTHON
set -e
cd "$(dirname "$0")/../.."
V=$1; OLD=$2; D=$3; P=$4; CFG=records/keep_ids_camera_unknown_2026-12-19/carry_on.config.yaml; M=BROADCAST_LOOK
mkdir -p $D
pieces=($(ls $V | grep '\.mp4$' | sed 's/.mp4//'))
one() {
  ln -sf $OLD/$1.det.json $D/$1.det.json; ln -sf $OLD/$1.balldet.json $D/$1.balldet.json
  [[ -f $D/$1.trk.json ]] || PYTHONPATH=. $P -m spana.cli track --video $V/$1.mp4 --config $CFG --detections $D/$1.det.json \
      --out $D/$1.trk.json > $D/$1.track.log 2>&1
  [[ -f $D/$1.ball.json ]] || PYTHONPATH=. $P -m spana.cli ball --video $V/$1.mp4 --config $CFG --detections $D/$1.balldet.json \
      --tracks $D/$1.trk.json --out $D/$1.ball.json > $D/$1.ball.log 2>&1
  [[ -f $D/$1.path.json ]] || PYTHONPATH=. $P -m spana.cli ball-path --ball $D/$1.ball.json --config $CFG --out $D/$1.path.json > $D/$1.path.log 2>&1
  [[ -f $D/$1.emb.json ]] || PYTHONPATH=. $P -m spana.cli embed --video $V/$1.mp4 --tracks $D/$1.trk.json --config $CFG \
      --model-record models/spana_reid_v2.json --out $D/$1.emb.json > $D/$1.embed.log 2>&1
}
for n in $pieces; do one $n & done; wait
echo tracked
clips=(); parts=()
for n in $pieces; do clips+=(--clip $V/$n.mp4 $D/$n.trk.json $D/$n.det.json); parts+=(--piece $V/$n.mp4 $D/$n.trk.json $D/$n.det.json); done
[[ -f $D/teams_before_slots.json ]] || PYTHONPATH=. $P -m spana.cli teams --match-id $M --config $CFG $clips --out $D/teams_before_slots.json > $D/teams.log 2>&1
PYTHONPATH=. $P -m spana.cli keepers --match-id $M --half 1 --config $CFG $parts --out $D/keepers.json > $D/keepers.log 2>&1
PYTHONPATH=. $P -m spana.cli keeper-sides --teams $D/teams_before_slots.json --keepers $D/keepers.json --tracks $D/*.trk.json \
  --config $CFG --changes $D/keeper_changes.json --out $D/teams.json > $D/sides.log 2>&1
echo teams
# The same selection as before: the same piece frame, the track now under the box the selected track had then.
for n in $pieces; do
  sel=($($P - $OLD/$n.target.json $OLD/$n.trk.json $D/$n.trk.json <<'PY'
import json, sys
tgt, old, new = (json.load(open(p)) for p in sys.argv[1:4])
f, tid = tgt["selection"]["frame"], tgt["selection"]["track_id"]
box = next(t["box"] for fr in old["frames"] if fr["frame"] == f for t in fr["tracks"] if t["track_id"] == tid)
def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return 0.0 if w <= 0 or h <= 0 else w * h / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - w * h)
best = max((t for fr in new["frames"] if fr["frame"] == f for t in fr["tracks"]), key=lambda t: iou(t["box"], box))
assert iou(best["box"], box) > 0.99, "the selected box is not in the new tracks"
print(best["track_id"], f)
PY
))
  PYTHONPATH=. $P -m spana.cli target --tracks $D/$n.trk.json --config $CFG --select-track $sel[1] --select-frame $sel[2] \
      --embeddings $D/$n.emb.json --out $D/$n.target.json > $D/$n.target.log 2>&1
  echo "$n selection $sel"
done
echo DONE
