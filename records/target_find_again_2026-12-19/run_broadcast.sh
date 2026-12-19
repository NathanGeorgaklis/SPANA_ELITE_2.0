#!/bin/zsh
# BROADCAST_LOOK: ONE run of target.find_again on the four approved pieces, nothing changed after it. Local only;
# every output stays outside the repository (OUT_DIR). Uses the head of records/reid_match_head_2026-12-19
# (~/spana-samekit/broadcast_head.npz) and today's documents in ~/spana-broadcast-look/docs, which are only read.
#     zsh records/target_find_again_2026-12-19/run_broadcast.sh OUT_DIR
set -e
cd "$(dirname "$0")/../.."
R=records/target_find_again_2026-12-19; O=$1; P=~/SPANA_ELITE_2.0/.venv/bin/python
B=~/spana-broadcast-look; D=$B/docs; HEAD=~/spana-samekit/broadcast_head.npz
mkdir -p $O/crops $O/finds $O/docs
hashes() { shasum -a 256 $D/P?_*.trk.json $D/teams.json $D/keepers.json $D/P?_*.target.json }
hashes > $O/inputs_before.sha256
for n in P1_goalmouth P2_free_kick P3_corner P4_broadcast; do
  t0=$(date +%s)
  PYTHONPATH=. $P -m spana.cli head-crops --video $B/pieces/$n.mp4 --tracks $D/$n.trk.json --config config/default.yaml \
    --head-config records/reid_match_head_2026-12-19/head_on.yaml --match-head $HEAD --out $O/crops/$n.headcrops.npz 2>/dev/null | tail -1
  echo "$n head-crops $(( $(date +%s) - t0 )) s" | tee -a $O/timing.txt
  PYTHONPATH=. $P -m spana.cli find-again --tracks $D/$n.trk.json --target $D/$n.target.json --head-crops $O/crops/$n.headcrops.npz \
    --config $R/find_again_on.config.yaml --head-config config/reid_match_head.yaml --teams $D/teams.json --clip $n \
    --keepers $D/keepers.json --out $O/finds/$n.finds.json 2>/dev/null | tail -1
  args=($($P -c "
import json,sys
d=json.load(open('$D/$n.target.json')); a=d['provenance']['argv']
print(d['selection']['track_id'], d['selection']['frame'], a[a.index('--bridges')+1])"))
  PYTHONPATH=. $P -m spana.cli target --tracks $D/$n.trk.json --config $R/find_again_on.config.yaml --select-track $args[1] \
    --select-frame $args[2] --embeddings $D/$n.emb.json --bridges $args[3] --finds $O/finds/$n.finds.json \
    --out $O/docs/$n.target.json > /dev/null 2>&1
done
hashes > $O/inputs_after.sha256
cmp $O/inputs_before.sha256 $O/inputs_after.sha256 && echo "tracks, teams, keepers and today's target documents byte-identical"
PYTHONPATH=. $P $R/broadcast_numbers.py $D $O
