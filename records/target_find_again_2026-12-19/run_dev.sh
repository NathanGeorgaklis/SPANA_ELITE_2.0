#!/bin/zsh
# DEV run of target.find_again on the four labelled clips (records/target_find_again_2026-12-19).
#     zsh records/target_find_again_2026-12-19/run_dev.sh OUT_DIR [crops]
# "crops": first make each clip's head crops (spana.cli head-crops) with the heads of records/reid_match_head_2026-12-19.
# Then: today's score (base, with its per-player documents), the find-again stage on those documents, the score with
# the finds, and compare.py. Tracks / teams documents are hashed before and after.
set -e
cd "$(dirname "$0")/../.."
R=records/target_find_again_2026-12-19; O=$1; P=~/SPANA_ELITE_2.0/.venv/bin/python
T=~/spana-settle-fix/ov0.2_s0.5; L=data/labels; E=~/spana-target-carry/emb; V=~/Downloads/SPANA_fresh_clips
HEADS=~/spana-samekit/final/heads; B=~/spana-target-carry/stage_reacquire/bridges.json
typeset -A CLIP=(F02 FRESH_02_G1_3000_midfield_buildup_passing F05 FRESH_05_G2_5705_midfield_1v1_duel_backpass_keeper F07 FRESH_07_G3_1205_midfield_passing_switch F08 FRESH_08_G3_2103_attack_into_box_clearance)
typeset -A TEAMS=(F02 DEV_G1 F05 DEV_G2 F07 DEV_G3 F08 DEV_G3)
mkdir -p $O/crops $O/base $O/on
hashes() { shasum -a 256 $T/F0?.trk.json $T/DEV_G?.teams.json }
hashes > $O/inputs_before.sha256
if [[ "$2" == crops ]]; then
  for k in F02 F05 F07 F08; do
    rm -f $O/crops/$k.headcrops.npz
    PYTHONPATH=. $P -m spana.cli head-crops --video $V/${CLIP[$k]}.mp4 --tracks $T/$k.trk.json --config config/default.yaml \
      --head-config records/reid_match_head_2026-12-19/head_on.yaml --match-head $HEADS/$k.npz --out $O/crops/$k.headcrops.npz 2>/dev/null | tail -1
  done
fi
args=(); for k in F02 F05 F07 F08; do args+=(--clip $L/${CLIP[$k]}/v1 $T/$k.trk.json $E/$k.emb.json); done
if [[ ! -f $O/base/unaided.json ]]; then
  mkdir -p $O/base/docs
  PYTHONPATH=. $P -m tools.target_score --config config/default.yaml --bridges $B $args --out $O/base/unaided.json --artifacts-dir $O/base/docs > $O/base/unaided.log 2>&1
fi
$P - $O <<'PY'
import json, sys, glob, os
O = sys.argv[1]
clip = {"F02": "FRESH_02_G1_3000_midfield_buildup_passing", "F05": "FRESH_05_G2_5705_midfield_1v1_duel_backpass_keeper",
        "F07": "FRESH_07_G3_1205_midfield_passing_switch", "F08": "FRESH_08_G3_2103_attack_into_box_clearance"}
teams = {"F02": "DEV_G1", "F05": "DEV_G2", "F07": "DEV_G3", "F08": "DEV_G3"}
T = os.path.expanduser("~/spana-settle-fix/ov0.2_s0.5")
m = {"clips": [{"clip": n, "tracks": f"{T}/{k}.trk.json", "head_crops": f"{O}/crops/{k}.headcrops.npz",
                "teams": f"{T}/{teams[k]}.teams.json", "keepers": None,
                "targets": {p.split(".player")[1].split(".")[0]: p
                            for p in sorted(glob.glob(f"{O}/base/docs/{n}.player*.target.json"))}}
               for k, n in clip.items()]}
json.dump(m, open(f"{O}/manifest.json", "w"), indent=1)
PY
rm -f $O/on/finds.json $O/on/unaided.json; rm -rf $O/on/docs; mkdir -p $O/on/docs
PYTHONPATH=. $P -m tools.target_find_again --manifest $O/manifest.json --config $R/find_again_on.config.yaml \
  --head-config config/reid_match_head.yaml --out $O/on/finds.json > $O/on/stage.log 2>&1 || { tail -5 $O/on/stage.log; exit 1 }
cat $O/on/stage.log | grep -v "^W1\|Warn"
PYTHONPATH=. $P -m tools.target_score --config $R/find_again_on.config.yaml --bridges $B --finds $O/on/finds.json $args \
  --out $O/on/unaided.json --artifacts-dir $O/on/docs > $O/on/unaided.log 2>&1 || { tail -5 $O/on/unaided.log; exit 1 }
hashes > $O/inputs_after.sha256
cmp $O/inputs_before.sha256 $O/inputs_after.sha256 && echo "tracks and teams documents byte-identical"
PYTHONPATH=. $P $R/compare.py $O
