# Detector retraining task 3: dataset version 3 (2026-11-29, in progress)

## Selection (Nathan's Mac, `tools.detector_select`, rules of DECISIONS 2026-11-29)

Seven reviewed runs: the three 10-minute clips (clip reviews re-applied with the body/kit correction) and the four
full broadcasts. Output `Downloads/SPANA_v3_selection/selection.json`.

| split | bucket | reviewed pictures | objects | objects used | frames selected | cap |
|---|---|---|---|---|---|---|
| train | body/kit | 20 | 7 | 7 | 16 | 60 |
| train | boot/foot | 30 | 10 | 10 | 22 | 60 |
| train | crowd/background | 176 | 31 | 31 | 60 | 60 |
| train | equipment/cone | 18 | 3 | 3 | 12 | 60 |
| train | glove/hand | 18 | 3 | 3 | 12 | 60 |
| train | head | 13 | 3 | 3 | 9 | 60 |
| train | match ball | 535 | 165 | 165 | 200 | 200 |
| train | pitch marking | 6 | 1 | 1 | 4 | 60 |
| train | shin/sock | 19 | 9 | 9 | 15 | 60 |
| train | spare ball | 527 | 88 | 65 | 60 | 60 |
| valid | body/kit | 33 | 9 | 9 | 15 | 15 |
| valid | boot/foot | 5 | 5 | 5 | 5 | 15 |
| valid | crowd/background | 141 | 28 | 15 | 15 | 15 |
| valid | glove/hand | 6 | 1 | 1 | 4 | 15 |
| valid | head | 1 | 1 | 1 | 1 | 15 |
| valid | match ball | 167 | 64 | 64 | 60 | 60 |
| valid | shin/sock | 76 | 15 | 15 | 15 | 15 |
| valid | spare ball | 83 | 14 | 13 | 13 | 20 |

Sum of the bucket counts: train 410, valid 128 (a frame marked by two objects is in two buckets, so the number of
distinct frames is at most 538). Training look-alikes 150 frames from 67 objects; body/kit 16.

## Export (Nathan's Mac, `tools.detector_frames export`, 2026-11-30)

527 distinct frames (train 404, valid 123) written to `Downloads/SPANA_v3_export/` with proposed boxes from detector v1
(6453 boxes in all). Per source video: M001 clip 72, M002 clip 67, M003 clip 68, M001 full 51, M002 full 87, M003 full
37, M004 full 145. A ball box is proposed on 404 frames (54 of them an interpolated position, tagged
`mined:hint-ball`) and on none of 123 (tagged `mined:no-ball-proposed`). Nothing uploaded yet.

## Upload (Nathan's Mac, `tools.detector_frames upload`, 2026-11-30)

Trial of 5 frames checked by Nathan in the project (classes ball / player / goalkeeper / referee, boxes present), then
the rest. Upload log: 527 frames, 0 errors. 518 are new images with their proposed boxes saved (not added to the
dataset, not tagged reviewed). 9 were reported by the project as duplicates of images it already holds and already
annotated: byte-identical to frames of dataset version 2 (the clips are the footage version 2 was sampled from), so
they keep their existing reviewed labels and get no new tags. New frames for Nathan to review: 518.
Still to do in the project by hand: remove the spare-ball box of TRAIN_M001_MORETON_CITY_f0020508 (version 2) and tag
that frame `has-spare-ball`.
