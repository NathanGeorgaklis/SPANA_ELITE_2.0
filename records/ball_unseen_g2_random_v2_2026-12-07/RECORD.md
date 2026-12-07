# Ball bar on a frozen unseen draw: twelve random clips of DEV Game 2 (v2)

TASK of 2026-12-07 (Nathan). Owner: QA / Regression. Branch `evaluation/ball-unseen-g2-random-v2` from
`evaluation/freeze-sheet-v1` at ffa05b6. Primary: the ball bar. Secondary: the occlusion stage (side measurement).

THIS PROTOCOL IS WRITTEN AND COMMITTED BEFORE ANYTHING IS DRAWN, CUT, VIEWED OR RUN.

## Frozen configuration (step 1)

- Code and config: commit `7d1c2bc` (freeze commit, pushed before this record). `config/default.yaml` schema
  2.31.0, sha256 `7ca140b7d0d79e36a24112f2c521fa2d21c74ec0046584ea1977cf58be602837`.
- Switches (Nathan, 2026-12-07): `ball_path.still_rivals_silent` ON, `still_jump_silent` ON, `outlier_silent` ON,
  `ball_occlusion.enabled` OFF. Otherwise as the run of 2026-12-06: detector v1 (`models/rfdetr_v1.json`), local
  backend torch / mps, tiling off, `off_pitch_static` off, `spare_ball` on, `spare_moving_rival` on,
  `link_same_hypothesis` off. Scorer `config/ball_score.yaml` 1.1.0, unchanged.
- Full suite on the freeze commit: 1,012 passed, 12 skipped, 2 failed (the two known `test_botsort_compare`).
- Known, unmeasured quirk left in on purpose: a sighting the outlier rule silences still counts toward `move_d`.
- From the freeze commit on, no code, config, scorer or label changes until the result is written. Commits after
  it on this branch are records, the draw script and frozen labels only. If something breaks: stop and report,
  no patch and re-run.

## Draw

- Source and pool as `records/ball_unseen_g2_random_2026-12-06/RECORD.md`: Game 2 first half, stream 96-2700 s.
  Same limit: unseen FOOTAGE of a match whose other parts are design material, not an unseen match.
- Excluded: the spans excluded then (384 s) and the six clips of that draw with 5 s either side
  (376-399, 1201-1224, 1517-1540, 1680-1703, 1951-1974, 2526-2549). Left: 2,082 s = 34.7 min never drawn,
  viewed, labelled or run.
- TWELVE clips of 13 s, start seconds from `draw_clips.py` in this folder: `random.Random(2026120702)`, uniform
  over whole seconds of the pool, a draw thrown away only when it overlaps an excluded span or a kept clip.
  **Seed 2026120702, recorded here before the script is run.** One draw; no re-draw whatever it lands on
  (stoppages, replays, graphics are kept).
- Names `FRESH_23..34_G2_<start>_random` in order of start second. Cut as before:
  `ffmpeg -ss <start> -i SOURCE -t 13 -an -vf fps=30 -c:v libx264 -crf 12 -preset medium -pix_fmt yuv420p`.
  sha256 of every cut goes into this record.
- The rest of the pool (about 32 min) is not touched.

## Labels

- `tools.label_pack --kind ball --step-s 0.01` (every frame, 390 a clip). Labelled by Nathan in the labeller:
  VISIBLE (box) / HIDDEN / OUT / UNSURE as now; on a HIDDEN frame a best-guess point wherever he can judge it.
- The pipeline under test (detector v1 untiled, tracker, ball, path, ball-state) does not run on a clip before
  its labels are frozen and in git.
- Model assist, offered, his choice per clip: boxes pre-drawn by detector v2a WITH tiling
  (`models/rfdetr_v2a.json`, `records/ball_spare_ball_v1_2026-12-03/rule_on_tiled.config.yaml`), detector only,
  the highest-scoring ball box per frame, frames without one left empty; as on 2026-12-06. It is not the detector
  under test and its output is used for nothing else. It draws no HIDDEN points. Recorded per clip: by hand or
  model-assisted, and how many pre-drawn answers he changed (`runs/unseen_g2/prelabel_diff.py`).
- Stated with the result: on model-assisted clips a ball the assisting detector missed is easier to overlook and
  a box it drew on something else easier to accept; both make wrong answers look rarer.
- `tools.freeze_ball_labels`; frozen labels committed before any run.

## Run

One run per clip, from an export of the freeze commit next to the data:
`detect --backend local --ball-out` -> `track` -> `ball --tracks` -> `ball-path` -> `tools.ball_score`, all with
`config/default.yaml`. Then, side measurement: `ball-state --path --ball --tracks` twice, with
`config/default.yaml` (switch off) and with a run-time copy of it in which only `ball_occlusion.enabled` is true
(written by the run script next to the outputs; the default is not changed).

## Ball bar (primary, official, unchanged)

Pooled over these twelve clips only: the exact one-sided 95 % binomial upper bound on wrong SEEN / SEEN answers is
below 2 %. Fewer than 149 SEEN answers: "not shown", not met.

Reported with it, per clip and pooled: wrong SEEN / SEEN answers, binomial upper bound, correct SEEN, coverage
(correct SEEN / VISIBLE labels), UNKNOWN frames, every wrong frame, and whether one clip holds more than a third
of the wrong answers.

For information only, NOT the bar: a clip-level bootstrap 95 % upper bound, because wrong answers come in runs.
The twelve clips are resampled with replacement 10,000 times (`random.Random(2026120702)`), each time
wrong / SEEN answers pooled over the resample; the 95th percentile is the bound.

Every wrong answer is put in one class, by reading the saved documents and the frames:
- still object: the answering stretch never moved (`moved` false);
- single frame / short run: at most 3 wrong frames in a row on a stretch that moved, ball not just kicked;
- kick / flight: wrong on a ball in the air or in the 0.2 s after it was struck;
- other (named).

## Occlusion bar (secondary, side measurement; `ball_occlusion.enabled` on by the run-time copy)

Definitions of `records/ball_occlusion_anchor_release_2026-12-07/RECORD.md`, item 2 as corrected (DECISIONS
2026-12-07):

- 1a anchored, 1b free: checkable inferred frames (label VISIBLE, path not SEEN, a position inferred) with the
  label box centre inside the radius >= 90 %, each on its own.
- 2: wrong anchor = an anchored occlusion where the ball is next seen at a different player AND the occlusion
  still carries one or more inferred positions; <= 2 % of the anchored occlusions where the ball was seen again.
- 3: inferred positions on frames labelled OUT: 0.
- 4: SEEN frames, positions and path score identical switch off vs on.

Each item split anchored / free and short gap (unseen run of 1-3 frames) / real occlusion. Coverage given up:
VISIBLE-label frames the path misses and HIDDEN-label frames, with / without a position. HIDDEN best-guess points
(information; DECISIONS 2026-11-22: never scored as ball positions): of the HIDDEN frames that carry a point and
an inferred position, the share with the point inside the radius, and the median distance. With fewer than 30
checkable frames in a case, the item is reported as "not shown".

## Afterwards

Whatever the result, the twelve clips are design material once scored.
