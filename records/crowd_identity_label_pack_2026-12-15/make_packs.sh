#!/bin/zsh
# Crowd identity label pack (DECISIONS 2026-12-15): five windows of DEV Game 2 first half, every 0.2 s (12 frames at
# 60 fps), raw frames only (tools.label_pack), then a separate pre-fill from the adopted tracks (tools.label_prefill).
# Pieces: ~/spana-unknown-v2/demo/h264 (the half's pieces); tracks: the adopted 0.2 / 0.5 demo half of
# records/track_settle_split_fix_2026-12-15 (~/spana-settle-fix/demo_ov0.2_s0.5/tracks). Output ~/spana-crowd-label-pack.
set -e
cd "$(dirname "$0")/../.."
P=~/SPANA_ELITE_2.0/.venv/bin/python; H=~/spana-unknown-v2/demo/h264; T=${TRACKS:-~/spana-settle-fix/demo_ov0.2_s0.5/tracks}
O=${OUT:-~/spana-crowd-label-pack}; mkdir -p $O
for spec in "G2_H1_02370 3000:4200 a_stoppage" "G2_H1_00210 2400:3000 b_free_kick" "G2_H1_01290 3000:3600 c_attack_2054" \
            "G2_H1_01470 6000:6600 d_attack_2444" "G2_H1_02190 10200:10800 e_confrontation_start"; do
  set -- ${=spec}; d=$O/$3_$1
  PYTHONPATH=. $P -m tools.label_pack --video $H/$1.mp4 --split DEV --step-s 0.2 --window $2 --out $d
  PYTHONPATH=. $P -m tools.label_prefill --pack $d --tracks $T/$1.tracks.json --out $d/PREFILL_from_tracks.json --check $d/CHECK.md
done
