# Target through crowds, 2026-12-17

Branch `identity/target-through-crowds` (owner layer target identity) on `team/kit-looks-from-decided` 4256d1f +
`evaluation/sam2-big-crowds` fd0cfda. `team/not-a-player-set` does not exist on the remote. Tracks are read only.
Decisions, method, priors and pass bar: `docs/DECISIONS.md` 2026-12-17, committed in ced34c5 before any code.

## Part A: diagnosis and the target-only SAM 2 bridge (nothing in `spana/` or `config/default.yaml` changed)

**Inputs:**
- **DEV:** every labelled player followed by `tools/target_score` on the adopted tracks
  (`~/spana-settle-fix/ov0.2_s0.5`), one `spana.target` document per player. That is 72 players on FRESH_02 / 05 /
  07 / 08, 30,192 followed frames.
- **Demo (looking only):** the same selection as before (the goalkeeper, T000353 at frame 4395 on the 12-03 tracks),
  mapped to today's demo tracks by its box (T000336, IoU 1.0).
- **Run:**
  - `tools/target_bridge.py prepare | score` and `tools/modal_target_bridge.py`;
  - priors in `config/target_bridge.yaml`; the SAM 2 check, grid and rate come unchanged from
    `config/sam2_spike.yaml`, and the moving crop from `config/sam2_big_crowds.yaml`;
  - manifest `manifest.json`; scores `partA_score.json`.

**Smoke test before the run** (2 jobs: the demo gap and the shortest DEV gap). Only errors, timings and crop
attempts were looked at. The demo file was AV1, so the 2026-12-15 H.264 copy was used instead: the same frame
differs from it by 1.1 / 0.4 grey levels on frames 4417 / 9000, against 3.6 / 3.0 for the next frame.

### 1. Where the followed player stops being TARGET (DEV, today)

58 gaps after a TARGET frame. In addition, 2,238 frames (73.6 s of player time) come before a player's first TARGET
frame, with no TARGET frame to bridge from.

| cause (first frame of the gap) | gaps | frames | player-seconds | TARGET again | never |
|---|---|---|---|---|---|
| LOST / TRACK_LOST | 27 | 8,139 | 199.3 | 2 | 25 |
| ABSTAIN / IDENTITY_UNCERTAIN | 18 | 3,647 | 121.6 | 0 | 18 |
| ABSTAIN / TRACK_OCCLUDED | 8 | 1,811 | 60.4 | 1 | 7 |
| LOST / TRACK_ENDED | 5 | 1,715 | 50.8 | 0 | 5 |

| people around him at his last TARGET frame (within 2 of his box heights) | gaps | player-seconds | TARGET again |
|---|---|---|---|
| alone | 11 | 88.0 | 0 |
| 2–3 | 24 | 161.0 | 2 |
| 4–6 | 18 | 147.5 | 1 |
| 7+ | 5 | 35.6 | 0 |

**Length:** 3 gaps are under 1 s (all come back by themselves); **55 of 58 never come back** in the clip (DEV clips
are 13–26 s). Today a lost player stays lost: with no taps, an offer (CANDIDATE) never becomes TARGET.

**Demo:** one gap. The goalkeeper is TARGET for 23 frames from the selection, then:
- occluded at frame 4418 (4 people around him);
- a CANDIDATE predecessor offer for 3,531 frames that no one confirms;
- lost to the end, 106 s.

### 2. The bridge, measured once (DEV, one scoring run)

| | gaps | CONFIDENT RIGHT | CONFIDENT WRONG | CONFIDENT undecided | ABSTAIN |
|---|---|---|---|---|---|
| **all** | 58 | **19** | **0** | 3 | 36 |
| alone | 11 | 2 | 0 | 0 | 9 |
| 2–3 | 24 | 8 | 0 | 3 | 13 |
| 4–6 | 18 | 8 | 0 | 0 | 10 |
| 7+ | 5 | 1 | 0 | 0 | 4 |
| gap < 1 s | 3 | 0 | 0 | 0 | 3 |
| gap > 10 s or never back | 55 | 19 | 0 | 3 | 33 |

- **Stop rule not triggered:** no confident bridge is wrong on DEV. The judgement is the relink-offer one: the
  first labelled frame where the landing track is clearly attributed.
- **Frames added:**
  - the 22 confident bridges add 2,427 TARGET frames (80.9 player-seconds);
  - their labelled frames are judged **378 correct, 0 wrong, 3 unverified**;
  - by crowd size the frames added are: alone 623, 2–3 778, 4–6 939, 7+ 87.
- **Undecided (3):** the landing track is never clearly attributed on a labelled frame within its 1–8 answered
  frames (F07 player 19, F08 players 14 and 19).
- **By cause:**
  - IDENTITY_UNCERTAIN 10 / 18 right;
  - TRACK_LOST 7 / 27;
  - TRACK_OCCLUDED 2 / 8;
  - TRACK_ENDED 0 / 5.
- **By clip (confident / gaps):** FRESH_02 7 / 13, FRESH_05 1 / 11, FRESH_07 7 / 14, FRESH_08 7 / 20.
- **Abstain reasons:**
  - OUT_OF_PICTURE 23: his outline covers no box for more than 1 s; mostly players leaving the picture, which is
    the right answer;
  - NO_LANDING 7: no CERTAIN box his outline lands on within 10 s;
  - BACKWARD_NOT_CLEAR 6.
- **Landing time:** E comes 0.1–5.0 s after his last TARGET frame (median 0.8 s).
- **The crop grew** in 47 of 58 jobs, 33 of them to its cap (3). It never produced a wrong answer.
- **Honest size:**
  - 19 confident-and-judged bridges with 0 wrong bound the wrong rate at about 15 % (95 %).
  - The 378 / 0 labelled frames are not independent: they come from 19 bridges.

**Demo (looking only):** the one gap is bridged with confidence.
- It lands at frame 4449, 0.5 s after his last TARGET frame (forward 0.54 vs 0.00, backward 0.55 vs 0.00), on
  T000373. That is the track of today's unconfirmed offer.
- It adds 3,531 TARGET frames (58.9 s).
- By eye (`sheets/demo_bridge.jpg`, frames 4400–7900) it is the same purple goalkeeper throughout.

### 3. Cost of target-only SAM 2

| | jobs | GPU-s | GPU-s per gap | gaps per followed minute | 90 minutes: GPU-s | US$ | 1 GPU | 10 GPUs |
|---|---|---|---|---|---|---|---|---|
| DEV rate | 58 | 8,382 | 144.5 | 4.04 | 52,485 | **16.04** | 14.6 h | 1.5 h |
| demo rate | 1 | 235 | 235.2 | 0.56 | 11,899 | **3.64** | 3.3 h | 0.3 h |

- Rate: US$0.000306 per GPU-second (A10G). Part A spent about US$2.6 on Modal.
- **Caveat on the DEV rate:** DEV clips are crowd-picked and short, so each followed player has many gaps per
  minute. A whole match for one target lies between the two rates, and a chained run (Part B) re-runs after each
  bridge.

## Part B: `target.sam2_bridge`, built, scored once, **ON**

The rule and the stage were written in DECISIONS before the scoring run: 26320a5; the bar was committed in ced34c5.

**Versions:** config 2.49.0 (2.48.0 is `team.near_ball_*` on `team/near-ball`); `spana.target` 2.12.0.

**Code:**
- `spana/identity/follower.py`: `follow(..., bridges=)` and `target_document(..., bridges=)`.
- `spana/records.py`: TARGET reason SAM2_BRIDGE.
- `spana/artifacts.py`: the `bridges` key and every check on it.
- `spana.cli target --bridges`.
- `tools/target_bridge_stage.py`: the chained stage.
- `tools/target_score.py --bridges`, which fails closed on bridges naming clips or players that are not scored.

### The stage (`~/spana-target-crowds/partB`, `stage_log.json`)

- **What it does:** per followed player, gaps in time order. It follows with the bridges so far, tries the first
  untried gap after the last bridge, and keeps a CONFIDENT bridge and re-follows.
- **Rounds:** 6 rounds; 34 bridges (DEV 33, demo 1); 49 abstains (OUT_OF_PICTURE 24, NO_LANDING 16,
  BACKWARD_NOT_CLEAR 9).
- **SAM 2 runs:**
  - round 0 reused all 56 of Part A's identical jobs (same content hash);
  - rounds 1–5 ran 24 new jobs, 2,272 GPU-seconds.

### The one scoring run (`run_partb.sh`, `compare_partb.py`, `partb_compare.json`)

**Disclosure:** the first invocation of `run_partb.sh` applied no bridge. The stage keyed its file by the manifest's
short clip code (F02…), and the scorer looked up the labels' clip name (FRESH_02…). Its "on" numbers were identical to
"off" (1,753 / 2,365), and its scored documents held 0 bridges, so nothing about the bridges was seen in it. It is kept
as `~/spana-target-crowds/score_void_no_bridges_applied`.
- The stage now writes the labels' clip names.
- `target_score` refuses a bridges file that names a clip or player it does not score.
- The run was then made once, with 33 bridges in the scored documents.

| DEV (72 players, 3,449 labelled frames) | without bridges | **with bridges** |
|---|---|---|
| unaided: correct target frames | 1,753 (0.508) | **2,294 (0.665)**, +541 |
| unaided: wrong (and wrong while he is out of the picture) | 0 (0) | **0 (0)** |
| reviewer: correct | 2,365 | **2,599**, +234 |
| reviewer: wrong | 0 | **0** |
| reviewer: actions | 60 | 47 |

- **Per clip, unaided correct:**
  - FRESH_02 486 → 594;
  - FRESH_05 322 → 347;
  - FRESH_07 757 → 976;
  - FRESH_08 188 → 377.
- **Per clip, reviewer:** 710 → 746, 434 → 434, 841 → 991, 380 → 428.

**The bar:**
- wrong target frames on DEV 0, unaided and with the reviewer: **met**;
- every target record's correct frames not lower: **met**; no player lower in either mode; 20 players higher
  unaided, 11 with the reviewer;
- correct unaided before and after: 1,753 → 2,294;
- no CERTAIN track changes, and tracks, teams and keeper documents byte-identical: **met**. The stage reads them
  only; the DEV tracks, DEV teams, demo keepers and demo tracks were hashed before and after the run
  (`inputs_before/after.sha256`, identical).
- **Switch ON:** `target.sam2_bridge: true`.

**Honest size:**
- The gain rests on 33 bridges in 72 players on 4 short DEV clips.
- 0 wrong in 3,449 labelled frames does not prove 0 wrong on a whole match. 19 judged bridges with 0 wrong bound the
  bridge wrong rate at about 15 % (95 %).
- Each automatic bridge is listed in `bridges` for a later review.

### Demo, looking only (`~/spana-target-crowds/partB/demo.target.json`)

| goalkeeper from frame 4395 (106.8 s) | today | with the bridge |
|---|---|---|
| seconds TARGET | 0.4 s | **59.2 s** |
| gaps | 1 (106.4 s) | 2 (0.5 s, 47.0 s) |

- The second gap starts at an uncertainty episode (frame 7979). Its bridge abstained (NO_LANDING): no CERTAIN box
  that his outline lands on within 10 s.
- By eye (`sheets/demo_bridge.jpg`) the bridged track is the same purple goalkeeper.

### Cost in production

- SAM 2 runs only on the target's gaps.
- At the DEV gap rate, a 90-minute match costs about US$16, or 14.6 h on 1 GPU / 1.5 h on 10. At the demo rate,
  about US$3.6.
- The chain adds about one more job per confident bridge.

## Tests

`tests/test_target_sam2_bridge.py` (8):
- a confident bridge answers TARGET SAM2_BRIDGE on the far side, marked, and nothing before E changes; switched off,
  there are no bridges;
- refused with the switch off, and onto a box that cannot be TARGET;
- the validator needs both directions clear (never forward alone);
- it refuses a bridge out of the picture too long, or later than `sam2_bridge_max_s`;
- it refuses bridges with the switch off, and SAM2_BRIDGE without a bridge;
- it refuses a bridge across a camera break;
- the config fails closed;
- the stage reuses a job only when its inputs are the same.

**Mutation checks**, with no bytecode cache: removing each of these makes its test fail:
- the two-direction check;
- the out-of-picture / late check;
- the camera-break check;
- the switch check in the validator and in `target_document`;
- the "landing box can be TARGET" check;
- the SAM2_BRIDGE reason.

**Other test changes:**
- version pins 2.11.0 → 2.12.0;
- `tests/target_versions.py` downgrades 2.12.0;
- `tests/test_ball_path.py` lists `target.sam2_bridge` among the switches its measurement configs predate.

**Not unit-tested:** `target_score`'s refusal of stray bridges; it was exercised by the scoring run itself.

**Full suite:** 1,176 passed, 14 skipped.
