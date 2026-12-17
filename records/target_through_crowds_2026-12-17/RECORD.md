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
