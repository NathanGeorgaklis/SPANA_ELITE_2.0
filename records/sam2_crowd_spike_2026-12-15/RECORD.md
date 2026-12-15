# SAM 2 crowd test, go / no-go measurement, 2026-12-15

Branch `evaluation/sam2-crowd-spike` from main 7776f4a. Nothing in `spana/tracking`, `spana/teams` or
`config/default.yaml` changed. Decisions, method, priors and bar: `docs/DECISIONS.md` 2026-12-15. The first row
(licence, Modal, $30) and the bar were committed in 0ddc1dc before any code. The episode amendment, 7327664, was
committed before any SAM 2 run. Tool: `tools/sam2_spike.py`, `tools/sam2_spike_plan.py`, `tools/modal_sam2.py`.
Priors: `config/sam2_spike.yaml`, read only by the tool. Everything is reproduced by `run_all.sh`.

## Result in the bar's words: **GO** (on a small and easy sample; read "What this does not show")

| DEV, labelled episodes (one scoring run) | |
|---|---|
| episodes scored | 21 (FRESH_02 2, FRESH_07 9, FRESH_08 10; FRESH_05 has no uncertainty) |
| **RIGHT / WRONG / ABSTAIN** | **17 / 0 / 4** (81 % right; GO needs >= 50 % and 0 wrong) |
| objects (players followed) right / wrong / abstain | 37 / 0 / 5 |
| forward pass alone, without the check (episodes) | 19 RIGHT / **1 WRONG** / 1 ABSTAIN |
| forward pass alone (objects) | 39 right / **1 wrong** / 2 no box |
| what the check caught | the 1 wrong forward answer (FRESH_08_005, player 13: FORWARD_NOT_CLEAR); 4 right forward answers were also held back |
| abstain reasons (objects) | FORWARD_NOT_CLEAR 2, NO_FORWARD_BOX 2, BACKWARD_NOT_CLEAR 1 |
| 95 % upper bound on confident wrong | 0 / 21 episodes: 13 %; 0 / 37 confident objects: 8 % |

By clip: FRESH_02 2 / 2 right, FRESH_07 9 / 9, FRESH_08 6 / 10 (4 abstain).

By type:

| type | n | RIGHT | ABSTAIN |
|---|---|---|---|
| AMBIGUOUS_SPAWN | 6 | 6 | 0 |
| CONTESTED_MATCH | 8 | 8 | 0 |
| CROSSING | 1 | 0 | 1 |
| KEPT_AMBIGUOUS_BOX | 1 | 1 | 0 |
| REAL_SWAP | 5 | 2 | 3 |

By number of players: all 21 episodes have **2** followed players.

By length (START to END):

| length | n | RIGHT |
|---|---|---|
| < 1 s | 7 | 6 |
| 1–2 s | 7 | 7 |
| 2–4 s | 6 | 4 |
| >= 4 s | 1 | 0 |

**Real swaps.** 4 of the 10 transfers `tools/benchmark.py` reports on main's tracks are in a scored episode:
- **FRESH_07 T000018 at 66 / 72** (swap and return): FRESH_07_000, RIGHT.
- **FRESH_08 T000038 at 258** (19 -> 18): FRESH_08_003, ABSTAIN. The tracker's tracks of both players end, and the
  crop is built from those tracks. The players walk out of the crop, still apart and held at frame 294, so at END no
  box is found.
- **FRESH_08 T000062 at 270** (the hidden-player case, player 8's track takes player 25's box) is in three runs:
  - FRESH_08_007: RIGHT. Players 8 and 10 are kept, while the tracker's own T000062 is on another player at END.
  - FRESH_08_005: ABSTAIN. Player 13's forward answer was wrong and the check caught it.
  - FRESH_08_006: ABSTAIN, on BACKWARD_NOT_CLEAR.

  In all three, player 8 was followed right.

The other 6 transfers have no scorable episode, all excluded by definition, not by SAM 2:
- **No START:** the FRESH_02 crossing of players 8 / 9 / 10 (270 / 276), FRESH_07 366 and FRESH_08 342. Their involved
  tracks were already uncertain or hidden.
- **No END:** FRESH_02 282.

**Context, added after the scoring and not part of the bar** (`tracker_at_end.json`): on the END frame, each object's own
tracker track is:

| tracker track at END | objects | SAM 2 right | SAM 2 abstain |
|---|---|---|---|
| on the same player | 9 | 9 | 0 |
| on no player box | 24 | 23 | 1 |
| ended | 6 | 2 | 4 |
| on another player | 3 | 3 | 0 |

So in most episodes SAM 2 carries the player where the tracker has lost them.

## What this does not show

- **The sample is small and easy.** 21 episodes, every one with exactly 2 players and none longer than 5.6 s.
  51 of the 72 uncertainty runs were not scorable:
  - 41 had no START: an involved track was already uncertain, or was hidden, in the 2 s before the onset.
  - 10 had no END: the players were not labelled apart within 10 s.

  Those are the big chained crowds (FRESH_02 at 245–300 has runs with 4–7 involved tracks), and they are exactly the
  case the task is about. "Keeps the right player in a 2-player crossing" is shown. "Keeps the right player in a
  6-player crowd" is not measured.
- **The episodes are not independent.** The hidden-player swap appears in 3 episodes; FRESH_07 60–84 in 4.
- **No new footage.** All four DEV clips are the design clips used for every tracking decision so far.
- **The crop is a weakness.** It is built from the tracker's boxes. When the tracker loses the players, the crop can
  lose them too (FRESH_08_003). Leaving a crop ends as ABSTAIN, never as wrong. On the demo, the episodes at the
  picture's edge end the same way.

## Shirt colour side test (DEV, not in the bar)

Segments that are COLOUR_OUTLIER today on outfield players, and every eligible segment on labelled keepers and
referees. The torso band is read from the SAM 2 image mask pixels instead of the whole band, on the same evidence
frames, with the same bins and the same per-bin median. "Inside" means Hellinger distance to the kit centre at most
`team.outlier_distance` 0.45. The centres are recomputed with classify's fit, and they reproduce today's model block
(segments and radii) exactly in all three matches.

| | segments | inside own kit (mask) | inside the other kit | inside any kit (box band, today) |
|---|---|---|---|---|
| outfield colour outliers | 8 | **5** (all 5 on G3) | 0 | 0 |
| labelled keepers and referees | 8 | **0** inside any kit (must be 0: met) | – | 0 |

- **G3:** all 5 outliers come inside their own kit. The distance drops from 0.46–0.70 to 0.37–0.43; for example,
  FRESH_08 T000028 (B) goes from 0.70 to 0.42.
- **G1 and G2:** the 3 outliers stay outside both kits (0.56–0.62 to the nearest).
- **Keepers and referees:** the nearest kit is 0.62–0.95 away.

This is a hint that a mask reading helps the shirt-colour group. It is 8 segments, and it is not a measurement of a
team rule.

## Demo (looking only, nothing fitted)

- **Episodes:** the same method without labels found 92 episodes (START requires every involved track CERTAIN and
  observed) out of 266 uncertainty runs, 8,728 frames at 30 fps. The 3 "most crowded" by the stated rule have only 3,
  3 and 2 players. Big demo crowds never have a clean START either.
- **Video:** `runs/ball_demo/sam2_crowd_test_2026-12-15.mp4` (5.6 MB, 16 s, "TEST, not a measurement"). Left: today's
  boxes, green CERTAIN, orange uncertain. Right: the SAM 2 outlines, one colour per player.
- **Smoke runs:** before the DEV run, three short demo episodes were used to test the pipeline.
  - First, the container crash-looped (config missing from the image): 13 failed starts.
  - Second, it could not decode the AV1 demo. The demo was re-encoded to H.264, keeping all 10,800 frames, and
    checked frame by frame on 5 frames.
  - Third, masks became empty within 0.3 s. The cause was players running out of the picture's left edge, not a bug.

  Nothing on DEV was seen before the scoring run.

## Cost (`cost.json`; GPU: NVIDIA A10 / A10G on Modal, US$1.10 / GPU-hour, modal.com/pricing 2026-12-15)

| players followed | jobs | GPU s | video s | GPU s per video s |
|---|---|---|---|---|
| 2 | 110 | 2,342 | 323 | 7.3 |
| 3 | 3 | 58 | 9 | 6.7 |

The GPU time is the first frame plus the forward and backward propagation. It leaves out frame decoding and model
loading. About 0.12 GPU s per followed player per frame (forward and backward together), at 30 fps.

**A 90-minute match**, at the demo's crowd density, with one A10:
- **(a) uncertain stretches only:** on average 4.8 tracks per frame are uncertain or a rival of one, so about
  **26 GPU-hours, about US$28**.
- **(b) everything:** 8.6 people tracked per frame, so about **46 GPU-hours, about US$51**.

Both are far from real time: a match would need many GPUs side by side to finish in a few hours.

**Spent on this task:** Modal billed US$0.92 at the time of writing; that report lags. GPU time in all runs is about
2,650 s (about US$0.81 at the A10 rate), plus CPU, memory and container starts, so the total is about US$1–2. The
limit was US$30.

## Footage and licences

- **Sent to Modal:** only the four labelled DEV clips and the demo piece, on the task's own volume
  `spana-sam2-spike`. The demo piece was sent twice, as AV1 and then as H.264. The volume was **deleted** with
  `modal volume delete spana-sam2-spike` on 2026-12-15, after all results were local.
- **Not touched:** the older volumes `spana-dev-footage`, `spana-detector` and `spana-reid`, which hold footage from
  earlier tasks.
- **SAM 2.1** (`sam2.1_hiera_large.pt`, sha256 2647878d…dd318, repo commit 2b90b9f): Apache 2.0, code and checkpoints.
- **SAM 3:** "SAM License", not used. It does not name commercial use, and its grant is not limited to non-commercial
  use. See DECISIONS for the clauses.

## If GO is acted on: what building it into the pipeline would involve

The scored episodes say SAM 2 is a safe referee for 2-player crowds. The open question is big crowds. In order:

1. **Measure big crowds first.** A labelled set of 4+ player crowds is needed (the crowd label pack of 2026-12-15 is
   that material once corrected). Score it with the same tool and bar before building.
2. **A separate offline stage after the tracker,** like `spana/tracking/linking.py`. For each uncertainty run, follow
   the involved tracks with SAM 2 from the last CERTAIN frame. Clear the doubt only when the check is CONFIDENT;
   anything else stays IDENTITY_UNCERTAIN. Output is a new resolution reason (e.g. `resolved_by: MASK_FOLLOW`) in a
   versioned tracks document. No identity switch on ABSTAIN.
3. **A crop that moves with the masks** instead of the tracker's boxes, and prompts for hidden players when they
   reappear.
4. **GPU infrastructure:** Modal or a local GPU, about 26 GPU-hours per match for the uncertain stretches. That means
   batching many GPUs per match, or a smaller SAM 2 model measured against the same bar.
5. **Kit colour from masks (team layer),** as its own task under its own bar: 5 of 8 outliers came inside their own
   kit, and 0 of 8 keepers and referees came inside any kit.

## Files

- **Episodes and results:**
  - `dev_episodes.json` (episodes and the 51 excluded runs with reasons);
  - `dev_results_no_masks.json` (SAM 2 IoUs per object and candidate);
  - `dev_score.json` (per episode and object, the check, the tables).
- **Comparisons and sheets:**
  - `tracker_at_end.json`;
  - `sheets/` (one image per DEV episode: START prompts, middle, END masks and chosen box with the labelled player);
  - `sheets.py`, `tracker_at_end.py`.
- **Demo:** `demo_episodes.json`, `demo_results_no_masks.json`.
- **Colour:** `colour_G1/G2/G3_score.json`, `colour_results_summary.json`.
- **Cost and reproduction:** `cost.json`, `run_all.sh`.
- **Tests:** `tests/test_sam2_spike.py` (11; synthetic masks and documents): config fails closed; mask-box IoU and
  RLE; every CONFIDENT / ABSTAIN reason; the 0.30 / 0.10 priors at their edges; right / wrong / abstain and
  forward-only scoring; the bar's words at exactly a half and a quarter; runs, rule lookup, START / END / objects /
  candidates, a NO_START case and a real-swap typing.
