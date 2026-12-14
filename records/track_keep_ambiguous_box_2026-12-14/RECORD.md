# Keep the ambiguous box (rule A) and unconfirmed low-score boxes (rule B), 2026-12-14

Branch `tracking/keep-ambiguous-box` (worktree `runs/wt_keep_box`), based on `team/crowd-answers` 6c225fa with
`tracking/crowd-uncertainty` 597d262 merged in (neither is on main). Continues
`records/track_crowd_uncertainty_2026-12-14` (break causes) and `records/team_crowd_answers_2026-12-14`.
Decisions and pass bar: DECISIONS 2026-12-14, committed 2862ec4 before any code. **Result: rule A ON, rule B OFF.**

Scripts: `run_dev.sh` + `off / a_on / b_on / ab_on.config.yaml` (the four DEV runs), `summarise.py` (the table,
`summary.json`), `demo_half.sh` + `demo_segs.py` (demo half re-tracked, teams, keepers, keeper-sides),
`demo_keepers.py` (keeper comparison and eye sheets, `demo_keepers_a_on.json`), `demo_b_sheet.py` (rule B on the demo
piece, `demo_rule_b_s3l_tracks.json`), `crowd_windows.py` (evidence gap, `crowd_windows.json`). Outputs
`~/spana-crowd-breaks/`.

## Rules (as built)

- **A `tracking.keep_ambiguous_box`**: in the hidden-rival check, a CONFIRMED continuing track whose match would be
  refused as AMBIGUOUS_WITH_HIDDEN_TRACK keeps the box when no other track observed on the previous frame and still
  without a box gates it. The match is CONTESTED, and the track and every hidden track that fits within
  `contest_margin` (appearance not separating them by `min_margin`) become IDENTITY_UNCERTAIN rivals of each other.
  Logged as `match_kept_ambiguous` and `identity_uncertain` KEPT_AMBIGUOUS_BOX. HIDDEN_TRACK_EXPLAINS_BETTER still
  refuses, and so does any pair whose ordinary cost (centre, Kalman, height, colour) is not finite. That last case
  never reaches the rule: it is the explains-better branch, so the code has no separate check for it (a test covers
  it).
- **B `tracking.unconfirmed_low_score`**: stage S3L after S3. An unconfirmed track still without a box may take a
  low-score box that S2 left, under S2's rule (IoU >= `low_score_min_iou`, colour veto).
- No new values: `contest_margin`, `appearance.min_margin` and `low_score_min_iou` are the stated priors.

## The four DEV runs (one each, no tuning; FRESH_02 / 05 / 07 / 08)

Both off reproduces `~/spana-unknown-v2/base` **byte for byte** (tracks frames and decisions logs, every clip).

| | both off (today) | A on | B on | both on |
|---|---|---|---|---|
| silent transfers (all transfers) | 0 (7) | **0** (10) | **2** (9) | **2** (12) |
| wrong-player target frames unaided / reviewer | 0 / 0 | 0 / 0 | **47 / 47** | **47 / 47** |
| target correct unaided / reviewer | 1,753 / 2,348 | 1,753 / **2,362** | 1,705 / 2,374 | 1,705 / 2,388 |
| two-player CERTAIN tracks | 0 | 0 | 0 | 0 |
| kept boxes / not flagged until cleared | - | 36 / 0 | - | 36 / 0 |
| wrong team / role / team on non-players | 0 / 0 / 0 | 0 / 0 / 0 | **1** / 0 / 0 | **1** / 0 / 0 |
| ambiguous spawns | 83 | 60 | 63 | 42 |
| uncertain share (pooled) | 0.138 | 0.132 | 0.126 | 0.120 |
| fragments / ID switches | 104 / 106 | 95 / 96 | 105 / 107 | 96 / 97 |
| team answered units | 2,685 | 2,670 | 2,686 | 2,677 |

Per clip (uncertain share / ambiguous spawns / team coverage):

| clip | both off | A on | B on | both on |
|---|---|---|---|---|
| FRESH_02 | 0.200 / 21 / 0.907 | 0.186 / 19 / 0.901 | 0.148 / 12 / 0.900 | 0.136 / 9 / 0.903 |
| FRESH_05 | 0 / 0 / 0.868 | 0 / 0 / 0.868 | 0 / 0 / 0.868 | 0 / 0 / 0.868 |
| FRESH_07 | 0.118 / 16 / 0.822 | 0.120 / 12 / 0.824 | 0.118 / 15 / 0.818 | 0.120 / 11 / 0.820 |
| FRESH_08 | 0.269 / 46 / 0.715 | 0.252 / 29 / 0.697 | 0.272 / 36 / 0.718 | 0.254 / 22 / 0.700 |

(Today's team coverage is higher than in the crowd-uncertainty record because crowd answers are on.)

### Rule A, pass bar

1. Silent transfers 0. The 3 new transfers are flagged. Wrong target frames 0 / 0.
2. 0 CERTAIN tracks holding two labelled players.
3. All 36 kept boxes sit on a row that is IDENTITY_UNCERTAIN, and the track stays uncertain until an
   `identity_resolved` or `identity_settled_split` event, or its end.
   - Against the labels: 3 kept the own player, 1 was the hidden player (a swap, flagged), 32 are unknown (no
     labelled frame on the kept row; labels are every 6th frame).
   - **The labelled real swap** (FRESH_08 frame 265; player 8's track refused, hidden track = player 25, the box was
     player 25). With A on, player 8's track (T000062) keeps the box on frames 265–266. From frame 270 it is on
     player 25 and stays IDENTITY_UNCERTAIN, naming the hidden track, until it ends (frame 390). It is never CERTAIN.
     No CERTAIN row of a track with another player's past is on player 25.
4. Team wrong / role / non-players 0 / 0 / 0. Demo half: see below.
5. Target correct unaided unchanged, reviewer +14; wrong 0.

**Met.**

- **Cost, reported but not in the bar:** team answered −15 units. FRESH_08 coverage 0.715 → 0.697 and FRESH_02
  0.907 → 0.901: tracks that used to break and re-spawn now continue uncertain, and the team layer answers less on
  uncertain rows.

### Rule B: failed

- **FRESH_07:** on frame 1 a new track took a low-score box. By frame 6 two CERTAIN tracks had swapped players
  (13 ↔ 14), unflagged: 2 silent transfers, the 47 wrong target frames and 1 wrong team answer.
- **False tracks:** 42 DEV tracks took a low-score box; 20 of them are on no labelled person (7 of those
  confirmed). Confirmed tracks on no labelled person go from 15 to 17.
- **Demo piece by eye** (`sheets/demo_rule_b_s3l_tracks.jpg`, first 60 of 185 tracks): mostly real, motion-blurred
  people. About a dozen are clutter (edge slivers, blur, a foreground blob); 4–5 of those became confirmed tracks.

### Both on

It fails on exactly B's failures (the same 2 silent transfers and 47 wrong frames). The rule-A checks inside it pass.

**Strictly, the bar as committed ("its own run AND the both-on run") rejects A too.** Asked after the run, Nathan
chose to adopt A with B off: the both-on run failed only through B. So: `keep_ambiguous_box: true`,
`unconfirmed_low_score: false`.

## Demo half (looking only; 17 pieces re-tracked with both off and with A on; teams, keepers, keeper-sides re-run)

- **Keepers:** status ESTABLISHED / TWO_ENDS in both runs. Keeper sides are identical: S1 at the HIGH end is GK_A,
  S2 at the LOW end is GK_B. Keeper-sides changes: 97 off, 98 with A on.
- **Slot holding** (`sheets/demo_keepers_a_on.jpg`), 3 differences, each checked by eye:
  - S1 in G2_H1_02010 stops holding the purple keeper for 104 frames (UNKNOWN: the safe direction).
  - S2 in G2_H1_01290 newly holds the green keeper for 234 frames (correct; an outfield player overlaps).
  - S2 in G2_H1_01470 newly holds the green keeper for 54 frames (correct).
- **Keeper labels** (`sheets/demo_keeper_label_gains_a_on.jpg`), 5 per-piece differences:
  - The frames labelled GK only with A on (01290 S2: 107, 01470 S2: 1,184, 02910 S2: 2) are all the green keeper.
  - The losses (DEV piece S1 −142, 02010 S1 −136, 02550 S1 −1,766) fall back to UNKNOWN: the keeper's track is now
    uncertain on those rows.
  - Every change is listed and checked; none is a wrong label.

## Tests

`tests/test_track_crowd_breaks.py`, 9 tests on synthetic frames:

- A keeps the box and flags both tracks, with one spawn fewer.
- Two live claimants: nothing changes.
- An unconfirmed track is refused as today.
- Only hidden tracks within the margin and alike in look are named.
- An explains-better box is never kept.
- B takes the low-score box.
- B: a new track's high-score box still wins (S3 before S3L).
- B: the colour veto applies.
- Config types.

**Mutation check:** removing each guard makes a test fail: confirmed, claimant, margin, appearance, B's switch, B's
colour veto, B's order.

**Changed tests:**

- `tests/test_tracker.py` h1 front swap: with A on, B re-emerging where A drops now gives a flagged one-frame
  transfer by design. Kept strict:
  - A off: no transfer at all;
  - distinct looks: no transfer.
  - A on, same or unknown look: every transfer flagged, none silent, no duplicate.
- `tests/test_ball_path.py`: the frozen measurement configs list the new key.

## Evidence gap (report only, nothing labelled)

DEV has 7 identity transfers and 12 hidden-track refusals; only 1 refusal is a labelled real swap. "0 problems
found" bounds little.

The most crowded already-processed DEV footage is the first half of DEV Game 2 (`crowd_windows.py`: new
uncertainty pairs per 10 s on the A-on tracks; frames in `sheets/crowd_windows.jpg`):

- `G2_H1_02370` +10–80 s (38:14–39:14 match clock): a stoppage around an injured player, 15–25 players packed
  together, the densest window of the half;
- `G2_H1_02190` +160–180 s (37:44): the start of that confrontation;
- `G2_H1_00210` +40 s (02:44): a free kick setup in front of the goal;
- `G2_H1_01290` +50 s (20:54) and `G2_H1_01470` +100 s (24:44): live attacks into the box.

**Smallest useful labelling:**

- **What:** 60 s in total. 20 s of the stoppage (02370 +50–70 s), plus 10 s each of the free kick, the two attacks
  and the start of the confrontation.
- **How:** in the DEV identity-label format (v1, every 6th frame, about 250 frames).
- **What you would check by eye:** on each sampled frame, which player (shirt number or a stable id) is in each
  box. Mainly, where two boxes merge and split: does each box come out as the same player it went in as?

On the A-on tracks these windows hold several hundred uncertainty pairs, against the 12 refusals DEV has today.
