#!/bin/zsh
# SAM 2 crowd test (DECISIONS 2026-12-15), as run. DEV tracks = main 7776f4a (`~/spana-release/dev_default`, config
# sha f45ea7d4); demo tracks = the same config (`~/spana-crowd-breaks/demo_a_on`). Footage went to the task's own Modal
# volume and was deleted afterwards (`modal volume delete spana-sam2-spike`). OUT is outside the repo.
set -euo pipefail
cd "$(dirname "$0")/../.."
P=~/SPANA_ELITE_2.0/.venv/bin/python; M=~/SPANA_ELITE_2.0/.venv/bin/modal; O=${OUT:-~/spana-sam2-spike}
R=~/spana-release/dev_default; D=~/SPANA_ELITE_2.0/runs/person_view_compare; L=data/labels; V=~/Downloads/SPANA_fresh_clips
DT=~/spana-crowd-breaks/demo_a_on/tracks/DEV_G2_2730_180s.tracks.json; DD=~/spana-ball-run/demo/DEV_G2_2730_180s.det.json
typeset -A CLIP=(F02 FRESH_02_G1_3000_midfield_buildup_passing F05 FRESH_05_G2_5705_midfield_1v1_duel_backpass_keeper
                 F07 FRESH_07_G3_1205_midfield_passing_switch F08 FRESH_08_G3_2103_attack_into_box_clearance)
# footage: the 4 DEV clips (H.264) and the demo piece re-encoded from AV1 to H.264 (the container's OpenCV has no AV1)
ffmpeg -v error -y -i ~/spana-ball-run/demo/DEV_G2_2730_180s.mp4 -map 0:v:0 -c:v libx264 -crf 12 -preset fast \
  -fps_mode passthrough -pix_fmt yuv420p $O/DEV_G2_2730_180s.mp4
$M volume create spana-sam2-spike
for c in F02 F05 F07 F08; do $M volume put spana-sam2-spike $V/${CLIP[$c]}.mp4 footage/${CLIP[$c]}.mp4; done
$M volume put spana-sam2-spike $O/DEV_G2_2730_180s.mp4 footage/DEV_G2_2730_180s.mp4
# episodes and jobs
args=(); for c in F02 F05 F07 F08; do n=${CLIP[$c]}
  args+=(--clip $L/$n/v1 $R/$c.trk.json $D/${c}_local.det.json $R/$c.trk.decisions.jsonl $R/$c.bench.json footage/$n.mp4); done
PYTHONPATH=. $P -m tools.sam2_spike episodes $args --out $O/dev
$P -c "import json,sys; p=sys.argv[1]; j=json.load(open(p)); [x.update(keep_masks=True) for x in j]; json.dump(j,open(p,'w'))" $O/dev/jobs.json
PYTHONPATH=. $P -m tools.sam2_spike demo-episodes --tracks $DT --dets $DD --video-rel footage/DEV_G2_2730_180s.mp4 --out $O/demo
a() { n=${CLIP[$1]}; echo --clip $L/$n/v1 $R/$1.trk.json $D/${1}_local.det.json $V/$n.mp4 footage/$n.mp4; }
eval "PYTHONPATH=. $P -m tools.sam2_spike colour-jobs --teams $R/DEV_G1.teams.json $(a F02) --out $O/colour/G1"
eval "PYTHONPATH=. $P -m tools.sam2_spike colour-jobs --teams $R/DEV_G2.teams.json $(a F05) --out $O/colour/G2"
eval "PYTHONPATH=. $P -m tools.sam2_spike colour-jobs --teams $R/DEV_G3.teams.json $(a F07) $(a F08) --out $O/colour/G3"
$P -c "import json,sys; o=sys.argv[1]; json.dump(sum((json.load(open(f'{o}/colour/{g}/colour_jobs.json')) for g in ('G1','G2','G3')),[]),open(f'{o}/colour/colour_jobs.json','w'))" $O
# SAM 2 on Modal: the one DEV scoring run, the demo, the colour side test
PYTHONPATH=. $M run -m tools.modal_sam2 --kind video --jobs $O/dev/jobs.json --out $O/dev/results.json
PYTHONPATH=. $M run -m tools.modal_sam2 --kind video --jobs $O/demo/jobs.json --out $O/demo/results.json
PYTHONPATH=. $M run -m tools.modal_sam2 --kind image --jobs $O/colour/colour_jobs.json --out $O/colour/results.json
$M volume delete -y spana-sam2-spike
# scores, sheets, video, cost
RD=records/sam2_crowd_spike_2026-12-15
PYTHONPATH=. $P -m tools.sam2_spike score --episodes $O/dev/episodes.json --results $O/dev/results.json --out $O/dev/score.json
for g in G1 G2 G3; do perm=$($P -c "import json;print(json.dumps(json.load(open('$R/DEV_$g.score.json'))['permutation']))")
  PYTHONPATH=. $P -m tools.sam2_spike colour-score --dir $O/colour/$g --results $O/colour/results.json --permutation "$perm" \
    --out $O/colour/$g/score.json; done
PYTHONPATH=. $P $RD/sheets.py $O/dev/episodes.json $O/dev/results.json $O/dev/score.json $V $RD/sheets
PYTHONPATH=. $P $RD/tracker_at_end.py $R $O/dev/episodes.json $O/dev/score.json $RD/tracker_at_end.json
PYTHONPATH=. $P -m tools.sam2_spike render --dir $O/demo --results $O/demo/results.json --video $O/DEV_G2_2730_180s.mp4 \
  --tracks $DT --out $O/sam2_test_raw.mp4
ffmpeg -v error -y -i $O/sam2_test_raw.mp4 -c:v libx264 -crf 26 -preset slow -pix_fmt yuv420p -movflags +faststart \
  ~/SPANA_ELITE_2.0/runs/ball_demo/sam2_crowd_test_2026-12-15.mp4
PYTHONPATH=. $P -m tools.sam2_spike cost --results $O/dev/results.json $O/demo/results.json --demo-dir $O/demo \
  --tracks $DT --out $O/cost.json
