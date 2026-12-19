#!/bin/zsh
# The demo piece (DEV, looking only): the match head fitted on the piece itself, its head crops, find-again on the
# goalkeeper's document of records/target_carry_2026-12-17, and the new target document. Outputs outside the repo.
#     zsh records/target_find_again_2026-12-19/run_demo.sh OUT_DIR
set -e
cd "$(dirname "$0")/../.."
R=records/target_find_again_2026-12-19; O=$1; P=~/SPANA_ELITE_2.0/.venv/bin/python
S=~/spana-settle-fix/demo_ov0.2_s0.5; N=DEV_G2_2730_180s; TRK=$S/tracks/$N.tracks.json; V=$S/h264/$N.mp4
OLD=~/spana-target-carry/demo_final
HC=records/reid_match_head_2026-12-19/head_on.yaml
[[ -f $O/head.npz ]] || PYTHONPATH=. $P -m spana.cli match-head --config config/default.yaml --head-config $HC --piece $V $TRK --out $O/head.npz 2>/dev/null | tail -1
[[ -f $O/headcrops.npz ]] || PYTHONPATH=. $P -m spana.cli head-crops --video $V --tracks $TRK --config config/default.yaml --head-config $HC \
  --match-head $O/head.npz --out $O/headcrops.npz 2>/dev/null | tail -1
rm -f $O/finds.json $O/demo.target.json
PYTHONPATH=. $P -m spana.cli find-again --tracks $TRK --target $OLD/demo.target.json --head-crops $O/headcrops.npz \
  --config $R/find_again_on.config.yaml --head-config config/reid_match_head.yaml --teams $S/half.teams.json --clip $N \
  --keepers $S/keepers.json --out $O/finds.json 2>/dev/null | tail -1
PYTHONPATH=. $P -m spana.cli target --tracks $TRK --config $R/find_again_on.config.yaml --select-track T000336 --select-frame 4395 \
  --embeddings ~/spana-target-carry/emb/DEMO.emb.json --bridges $OLD/bridges_list.json --finds $O/finds.json \
  --out $O/demo.target.json > /dev/null 2>&1
$P - $O $OLD <<'PY'
import json, sys, collections
new = json.load(open(sys.argv[1] + "/demo.target.json")); old = json.load(open(sys.argv[2] + "/demo.target.json"))
fps = new["video"]["fps"]
n = lambda d: sum(f["state"] == "TARGET" for f in d["frames"])
log = json.load(open(sys.argv[1] + "/finds.json"))["log"]
print("demo TARGET s:", round(n(old) / fps, 1), "->", round(n(new) / fps, 1), "of", round(len(new["frames"]) / fps, 1))
print("finds:", [(f["track_id"], f["from_frame"], f["to_frame"], f["ended"], f["evidence"]["scores"], f["evidence"]["seconds"]) for f in new["finds"]])
for e in log:
    print("search", e["last_target_frame"], e["window"], e["across_cut"], e["outcome"], e["candidates"], e["ruled_out"], e["top"])
PY
