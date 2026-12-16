# SAM 2 on big crowds, 2026-12-16: at STOP 2 (review page ready, waiting for Nathan's export)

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
