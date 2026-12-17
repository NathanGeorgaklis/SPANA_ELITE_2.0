# SAM 2 on big crowds, 2026-12-16: FINAL, MAYBE (0 No; right on 33 of 88 people in 4+ crowds, tracker 32)

## Final scoring (2026-12-17)

**Verdict, by the bar as committed in 6a5ed8a: MAYBE.** On the 14 items with 4 or more people (88 people), SAM 2
had 0 answers marked No and was confident and right on 33 of 88 (37.5 %): above a quarter, under half. The tracker,
on the same people, 32 of 88. "Right clearly more often than the tracker" does not apply (33 vs 32); the MAYBE is
the "0 No but under half" branch.

- **The export:** `~/Downloads/crossing_review_d256ef5e.json` (the only export there, 17 Dec 17:27), 132 of 132
  answers, review id matching the page. Frozen as `score/answers_frozen.json`, sha256 `cd792317…f1e3b9`. One
  scoring run (`python -m tools.sam2_big score`), output `score/score.json`.
- **Every answer was Yes** (132 Yes, 0 No, 0 Can't tell), SAM 2's and the tracker's alike. I asked Nathan before
  freezing (holding Y on the page repeats the key and moves on); he confirmed it is what he judged. So no
  placement by either source was judged wrong, and **0 tracker silent swaps** were seen. What separates the two
  is how many people each one places.
- **Honest limits:**
  - A Yes from pictures is weaker than frame-by-frame labels. The pictures show BEFORE, five in-between frames
    and END, not every frame.
  - With 0 No in 132, the review shows no wrong placement. That is not evidence that none would turn up under
    frame-by-frame labels.
  - The five windows are crowd-heavy, about 60 s of one half of one DEV game.

### Every person, by crowd size (94 items, 195 people; right / not placed; wrong = 0 everywhere)

Answers that placed nobody were not on the page. Their people count here as not placed, with 0 right (the bar's rule).

| size | items | people | SAM 2 right | SAM 2 not placed | tracker right | tracker not placed |
|---|---|---|---|---|---|---|
| 1 | 55 | 55 | 41 | 14 | 23 | 32 |
| 2–3 | 25 | 52 | 36 | 16 | 38 | 14 |
| 4–6 | 9 | 41 | **24** | 17 | 18 | 23 |
| 7+ | 5 | 47 | **9** | 38 | 14 | 33 |
| **4+ (the bar)** | 14 | 88 | **33** | 55 | 32 | 56 |
| all | 94 | 195 | 110 | 85 | 93 | 102 |

- **On the 88 people in 4+ crowds, person by person:**
  - both right: 19;
  - only SAM 2 right: 14;
  - only the tracker right: 13;
  - neither placed: 42.
- **SAM 2 compared with the tracker:**
  - SAM 2 does better at 4–6 people.
  - It does worse at 7+.
  - It does better on single-person items, mostly the RESTARTs below.

### By kind (right / people)

| kind | items | SAM 2 | tracker |
|---|---|---|---|
| CROWD | 58 | 75 / 149 | 76 / 149 |
| PASS_BY | 10 | 17 / 20 | 17 / 20 |
| RESTART | 24 | 16 / 24 | 0 / 24 |
| KEPT_AMBIGUOUS_BOX | 1 | 1 / 1 | 0 / 1 |
| SETTLE_SPLIT | 1 | 1 / 1 | 0 / 1 |

On a RESTART the person's track has ended, so by construction the tracker cannot place it. Its 0 there says nothing
about tracker quality. On crowds the two are level.

### Clean start vs late start (answers judged Yes / No only; right / people)

| | SAM 2 clean | SAM 2 late | tracker clean | tracker late |
|---|---|---|---|---|
| all sizes | 73 / 93 | 37 / 73 | 58 / 82 | 35 / 64 |
| 1 | 30 / 30 | 11 / 11 | 17 / 17 | 6 / 6 |
| 2–3 | 32 / 39 | 4 / 5 | 34 / 41 | 4 / 5 |
| 4–6 | 9 / 16 | 15 / 25 | 6 / 16 | 12 / 21 |
| 7+ | 2 / 8 | 7 / 32 | 1 / 8 | 13 / 32 |

(The counts differ between the two sources because an answer that placed nobody was not judged. The table over
every person is above.)

### Late starts by followed time (answers judged Yes / No; right / people)

| group | SAM 2 | tracker |
|---|---|---|
| clean start | 73 / 93 | 58 / 82 |
| late, under 1 s | 17 / 28 | 22 / 27 |
| late, 1–3 s | 15 / 28 | 11 / 20 |
| late, over 3 s | 5 / 17 | 2 / 17 |

**The bar without the late starts followed under 1 s** (20 people dropped from the 88):
- SAM 2: 25 of 68 (36.8 %), 0 No.
- Tracker: 19 of 68 (27.9 %).
- Counted the same way, this still reads **MAYBE**.

The committed verdict is the one with everyone.

### Why people were not placed (every not-placed person, whatever the answer)

| size | SAM 2 not placed | two outlines, one box | no clear box | empty mask / no box | fwd / bwd disagree | crop at limit | late |
|---|---|---|---|---|---|---|---|
| 1 | 14 | 0 | 9 | 5 | 0 | 3 | 2 |
| 2–3 | 16 | 4 | 9 | 2 | 1 | 1 | 1 |
| 4–6 | 17 | 5 | 9 | 3 | 0 | 0 | 10 |
| 7+ | 38 | **22** | 5 | 10 | 1 | 0 | 27 |
| all | 85 | 31 | 32 | 20 | 2 | 4 | 40 |

| size | tracker not placed | track ended | not observed at END | late |
|---|---|---|---|---|
| 1 | 32 | 9 | 23 | 7 |
| 2–3 | 14 | 1 | 13 | 1 |
| 4–6 | 23 | 11 | 12 | 13 |
| 7+ | 33 | 23 | 10 | 21 |
| all | 102 | 44 | 58 | 42 |

**Reading:** the shortfall in big crowds is SAM 2 and its check, not the crop.
- The crop was at its limit for only 4 of 85 not-placed people, and for none at 7+.
- At 7+, 22 of 38 are "two outlines claim one box": two masks end on the same detection, so both abstain. Most are
  late starts (27 of 38). The method row foresaw this: a late person can be a second id of someone already
  followed.
- Next come "no clear box" (32 in all) and empty masks (20).

### Cost

- Rate: US$0.000306 per GPU-second (A10, `config/sam2_spike.yaml`, read 2026-12-15).
- This task: 94 items ran, 3,045 SAM 2 GPU-seconds and 3,087 container-seconds for 60 s of footage, which is
  51.45 container-seconds per footage second.
- 90 minutes at that rate: about 277,848 GPU-seconds, **about US$85**, **77.2 h on 1 GPU** or **7.7 h on 10 GPUs**.
  These windows are crowd-heavy, so this is a high-side estimate for a whole match.
- Spend for the task: about US$1.60 of the US$30 limit. Nothing was run after STOP 2.

### Volume

- The Modal volume `spana-sam2-big-crowds` (the DEV clips and the five windows) **was deleted on 2026-12-17**.
  `modal volume list` no longer shows it.
- Local copies outside the repo:
  - the review page `~/spana-crossing-review/`;
  - the items, results and key in `~/spana-sam2-big/`.

## STOP 2

Nathan (DECISIONS 2026-12-16, after STOP 1): the sheets are right; run the rest, build the page, test it, STOP 2.
Added, reporting only: late-start people split by followed time (< 1 s, 1–3 s, > 3 s) and the bar's numbers with
and without the late starts followed under 1 s; the committed bar and verdict unchanged.

- **SAM 2 on all 94 items:** the other 91 ran with 0 errors (1,003 s wall on up to 4 A10s). Total 3,045 SAM 2
  GPU-seconds, 3,087 container-seconds (`cost.json`). Modal billed about US$1.32 today; about US$1.60 for the task.
- **Review page** `~/spana-crossing-review/index.html` (`review_summary.json`):
  - 81 items, **132 answers to judge** (an answer that placed nobody has nothing to judge and is not asked).
  - **Left out: 13 items where neither answer placed anyone**: 5 CROWD (one of them 7+ people, one 2–3) and 8
    RESTART (1 person). They still count in the scoring: their people count with 0 right (the bar's rule).
  - No item was left out by the cap (94 items < 100). Left out before selection (no person followed, inside a crowd
    item, runs past the window, shallower pass-by): `items_summary.json`.
  - Each item: BEFORE pictures (outline + big letter per person, others greyed, late starts named, each letter's
    followed time beneath: the same for both answers, so it gives nothing away), Answer 1 | Answer 2 in the blind
    order with Yes / No / Can't tell and, on No, the letters to tap, then a replay of the in-between frames.
    Keys Y / N / U, ← →, Space. Saves in the browser at every answer; one Export button.
- **Browser check** (`browser_check.json`, `tools/sam2_review_browser_check.mjs`): real Chrome (headless, its own
  throwaway profile), 10 answers by real key presses and mouse clicks (7 Yes, 1 Can't tell, 2 No each with a
  tapped letter), Chrome closed and reopened: "10 of 132 answers done" both times; Export downloaded a file equal
  to the answers given, read back by the scorer's `answers_of`. Not tested: a double-click from Finder by a person
  (the check opens the same file:// address).
- **Seen before the scoring run, disclosed:** the review summary counts above, the cost, and the first item's page
  in a layout screenshot (item_000, already seen at STOP 1). No answer was judged. The key
  (`~/spana-sam2-big/key.json`) and the SAM 2 results stay out of the repo and off the page until the export is in.
- **Scoring is written and tested, not run:** `python -m tools.sam2_big score` freezes the export (copy + sha256)
  and refuses a second run.



## STOP 1 (added after Nathan's decision to continue)

Nathan (DECISIONS 2026-12-16): accept 16 / 0 / 5 and go on with the method unchanged; record the cause of every
ABSTAIN / not-placed person and report clean-start and late-start people separately (reporting only).

- **Three items, picked by the seed** (`stop1_pick`: one each of 7+, 4–6 and 2–3 people): item_000 (7 people, 6 late,
  70 frames), item_079 (5 people, 4 late, 290 frames, cut at 10 s) and item_013 (2 people, 1 late, 16 frames). Run on
  Modal (A10): 0 errors, 284 GPU-seconds in all (`stop1_runs.json`). item_000's crop grew once; item_079's crop was
  the whole frame from the start (its starts are spread over the picture).
- **Sheets** (local only, not committed: footage frames): `~/spana-sam2-big/stop1/item_000.png`, `item_079.png`,
  `item_013.png`. Each: one BEFORE picture per start frame (that person's outline and big letter, everyone else
  greyed; late starts named), a strip of 5 in-between frames, then Answer 1 | Answer 2 at END in the item's blind
  order, letters only where that answer is sure, the rest listed as "not placed". Both answers are drawn the same
  way (the outline of the END detection chosen), so a sheet does not say which answer is SAM 2.
- **Seen before the scoring run, disclosed:** I looked at these three sheets to check the drawing (two fixes: rows
  padded to full width, strip captions made readable). I did not judge any answer. The answer key for these three
  items exists (`~/spana-sam2-big/key_stop1.json`, off the page and off the repo).
- **Things Nathan will notice on the sheets:** the camera pans, so the same crop shows a different part of the
  pitch at BEFORE and at END; late starts can be very close to END (item_079 A starts 0.4 s before END), which makes
  them easy; "people" are every person detection the tracker followed, so staff on the touchline can be a letter.



Branch `evaluation/sam2-big-crowds`: `evaluation/sam2-crowd-spike` 233e7f4 with
`evaluation/crowd-identity-label-pack` 9389378 and `tracking/settle-split-fix` merged in. Nothing in `spana/tracking`,
`spana/teams` or `config/default.yaml` changed. Decisions and bar: `docs/DECISIONS.md` 2026-12-16, committed in
6a5ed8a before any code. The method row was committed with this record and written before any SAM 2 run.

## Why it stopped

The task says: re-run the 21 two-player DEV episodes with the per-person start; "the result must not be worse than
the last record (17 right, 0 wrong, 4 abstain), or stop and report."

| DEV, 21 episodes | RIGHT | WRONG | ABSTAIN | objects right / wrong / abstain | forward pass alone |
|---|---|---|---|---|---|
| record 2026-12-15 (common START, crop from the tracker's boxes) | 17 | 0 | 4 | 37 / 0 / 5 | 19 / 1 / 1 |
| **this run (per-person start, moving crop)** | **16** | **0** | **5** | 34 / 0 / 8 | 18 / 1 / 2 |

It is one RIGHT worse, so the task stops here. No item in the five windows was given to SAM 2. No picture or
review page was made.

**Still true:** 0 confident wrong. The forward pass alone had 1 wrong player, the same one as before (FRESH_08_000),
and the check caught it again.

## What changed, episode by episode (3 of 21; the other 18 have the same verdict)

| episode | before | now | why |
|---|---|---|---|
| FRESH_08_002 | RIGHT | ABSTAIN (NO_FORWARD_BOX on both) | **Moving crop.** Some mask touched the crop edge on every attempt, so the crop grew all 3 times allowed, from 240×364 to 732×856 px. At END, both masks were empty. The fixed crop of the record kept both players. FRESH_08_001 (same start, same growth) stayed RIGHT. |
| FRESH_08_007 | RIGHT | ABSTAIN (FORWARD_SHARED_BOX on both) | **Per-person start.** T000055's own start moved to frame 282 (30 frames after the common START 252), where it is CERTAIN and alone. Its forward mask ended on the same player as T000062's (the hidden-player swap case), so both abstain. Not wrong: the check held. |
| FRESH_08_006 | ABSTAIN (BACKWARD_NOT_CLEAR) | RIGHT | Per-person start 234 and the grown crop: both directions now clear. |

Other facts:
- **Starts:** 33 of 42 objects got their own start. 8 kept the common START: they were never alone in the 2 s
  before the onset on a labelled frame.
- **Crop growth:** the crop grew in 9 of 21 episodes. On FRESH_08 it grew to the cap (3 times) in 3 episodes:
  001, 002 and 003.
  - 003 was ABSTAIN before, for the same reason (the players leave the picture).
  - Each growth added the padding on every side not at the frame border, not only on the side touched.

**My reading:** the loss of FRESH_08_002 comes from the moving crop, where repeated growth makes the players small.
The FRESH_08_007 change comes from the per-person start, which can pick a later frame where SAM 2 then merges two
players. Neither gave a wrong answer. Changing either rule now would be tuning on these 21 episodes after seeing them,
so that is Nathan's call.

## What exists (built, tested, not run on the windows)

- **Items from the five windows,** tracks only, no SAM 2 (`items_summary.json`):
  - 94 items: 55 with 1 person, 25 with 2–3, 9 with 4–6 and 5 with 7 or more.
  - By kind: CROWD 58, PASS_BY 10, RESTART 24, KEPT_AMBIGUOUS_BOX 1, SETTLE_SPLIT 1.
  - Big crowds are mostly late people. The tracker starts many new ids inside a crowd. For example, the stoppage's
    first 10 s has 73 track ids, of which 5 people can be followed.
- **Looked at before any SAM 2 run, and disclosed:**
  - the item counts above;
  - two corrections to the item rules made after seeing those counts (tracks already on screen at a window's first
    frame are people, not "born in the crowd"; a crowd still on at the window's end is cut there);
  - the reading that tracks born inside a crowd are late people.

  All three are in the DECISIONS method row, which was written before any SAM 2 output.
- **Smoke test** (2 DEV episodes, FRESH_07_000 and FRESH_08_000): only errors, timings and crop attempts were looked
  at. Both are in the DEV check above.

## Footage, volume and spend

- **Modal volume `spana-sam2-big-crowds`** (this task's own) holds:
  - the 3 DEV clips with episodes (FRESH_02, FRESH_07, FRESH_08);
  - the five label-pack windows, cut to H.264 with every frame kept: 1,200 + 4 × 600 frames, about 60 s.

  Each window was checked against the piece on 3 frames: the same frame matches better than the next one.
- **The volume is NOT deleted yet,** because the task is paused, not ended. It will be deleted when the task ends, or
  now if Nathan prefers.
- **Spend:** Modal billed about US$0.28 for this task so far (the report lags). The limit is US$30.

## Files

- `dev_check_episodes.json`: the per-person START per object.
- `dev_check_results.json`: SAM 2 IoUs, crops and attempts.
- `dev_check_score.json`.
- `items_summary.json`.
- Tools:
  - `tools/sam2_big.py`, `tools/sam2_big_plan.py` and `tools/modal_sam2_big.py`;
  - `config/sam2_big_crowds.yaml` (the SAM 2 priors are read unchanged from `config/sam2_spike.yaml`).
- Tests: `tests/test_sam2_big.py`, 9 tests on synthetic data:
  - config fails closed and reuses the spike priors;
  - the crowd item, per-person start and END;
  - PASS_BY / CROWD;
  - born-in-crowd;
  - selection deterministic, keeping big items;
  - the tracker's answer;
  - the blind order;
  - the scorer and bar with the blind order;
  - the crop edge test.
- Not built yet: the review page and its round-trip tests, which come after STOP 1.
