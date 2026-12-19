#!/bin/zsh
# DEV stress run on the four labelled clips (camera estimate is OK on every frame of them, so UNKNOWN is forced).
#     zsh records/keep_ids_camera_unknown_2026-12-19/run_dev.sh NAME "ARGS" OUT_DIR PYTHON CLIPS_DIR DETECTIONS_DIR
# ARGS for tools/dev/carry_probe.py: "" (today), "--carry-on", "--force 10,3", "--carry-on --force 10,3" (2,1 / 30,25
# / 5,4 / 131,1 likewise). Writes OUT_DIR/forced_NAME/{clip}.trk.json + decisions + benchmark (NESTED_V2) + target score.
set -e
cd "$(dirname "$0")/../.."
P=$4; V=$5; D=$6
typeset -A CLIP=(F02 FRESH_02_G1_3000_midfield_buildup_passing F05 FRESH_05_G2_5705_midfield_1v1_duel_backpass_keeper F07 FRESH_07_G3_1205_midfield_passing_switch F08 FRESH_08_G3_2103_attack_into_box_clearance)
O=$3/forced_$1; mkdir -p $O; L=data/labels
for c in F02 F05 F07 F08; do
 ( PYTHONPATH=. $P tools/dev/carry_probe.py --video $V/${CLIP[$c]}.mp4 --detections $D/${c}_local.det.json --config config/default.yaml \
     --summary $O/$c.probe.json --steps "" --jumps "" ${=2} --out $O/$c.trk.json > $O/$c.log 2>&1
   PYTHONPATH=. $P tools/benchmark.py --labels $L/${CLIP[$c]}/v1 --detections $D/${c}_local.det.json --tracks $O/$c.trk.json \
     --decisions $O/$c.trk.decisions.jsonl --out $O/$c.bench.json --rule NESTED_V2 > $O/$c.bench.log 2>&1 ) &
done; wait
$P - <<PY
import json,os
keys=["fragments_total","id_switches","identity_transfers","unflagged_transfers","track_coverage"]
tot={k:0 for k in keys[:4]}
for c in ["F02","F05","F07","F08"]:
    try:
        b=json.load(open(os.path.expanduser("$O/%s.bench.json"%c)))["summary"]; p=json.load(open(os.path.expanduser("$O/%s.probe.json"%c)))
    except Exception as e: print(c,"FAILED",e); continue
    for k in tot: tot[k]+=b[k]
    print(c,{k:b[k] for k in keys},"tracks",p["tracks"],p["camera"],p["carry_decisions"],{k:v for k,v in p["ended"].items() if "CAMERA" in k})
print("$1 TOTAL",tot)
PY
args=(); for c in F02 F05 F07 F08; do args+=(--clip $L/${CLIP[$c]}/v1 $O/$c.trk.json); done
PYTHONPATH=. $P -m tools.target_score --config config/default.yaml $args --out $O/target.json > $O/target.log 2>&1 || tail -3 $O/target.log
grep -o "^FRESH_[0-9]*\|'correct_time': [0-9.]*\|'wrong_time': [0-9.]*\|'candidate_wrong_time': [0-9.]*" $O/target.log | paste - - - - 
