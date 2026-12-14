# Looser settle on the Task 1 tracks, 2026-12-14: NOT ADOPTED (nothing changed)

Branch `tracking/settle-looser`, on `tracking/keep-ambiguous-box` d487275 (rule A on, rule B off). Pass bar: DECISIONS
2026-12-14, committed 0612ea5 before any run. Scripts: `run_dev.sh` + `ov*_s*.config.yaml` (DEV, tracker re-run),
`summarise.py` (`summary.json`), `demo_measure.py` (demo piece numbers), and the Task 1 demo-half scripts
(`demo_half.sh` with `CFG` / `DEMO_OUT`, `demo_keepers.py`). Outputs in `~/spana-settle-looser/`.

**Result: neither looser setting can be adopted. `settle_max_overlap_iou` stays 0.0 and `settle_s` stays 1.0.**

- Both meet every DEV point.
- But on the demo half, the tracker refuses its own output with overlap > 0 (an existing settle bug, below).
- So the keeper / demo point of the bar cannot be met. As the task says, nothing changes.

## DEV (FRESH_02 / 05 / 07 / 08; one run each, rule A on)

Today's setting (0.0 / 1.0) reproduces the Task 1 A-on run byte for byte (tracks frames and decisions logs).

| | 0.0 / 1.0 (today) | 0.1 / 0.5 | 0.2 / 0.5 |
|---|---|---|---|
| silent transfers (all transfers) | 0 (10) | 0 (10) | 0 (11) |
| wrong-player target frames unaided / reviewer | 0 / 0 | 0 / 0 | 0 / 0 |
| target correct unaided / reviewer | 1,753 / 2,362 | 1,753 / 2,365 | 1,753 / 2,365 |
| two-player CERTAIN tracks | 0 | 0 | 0 |
| kept boxes / not flagged | 36 / 0 | 36 / 0 | 30 / 0 |
| wrong team / role / team on non-players | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| uncertain share (pooled) | 0.132 | 0.114 | 0.106 |
| ambiguous spawns | 60 | 60 | 59 |
| fragments / ID switches | 95 / 96 | 101 / 102 | 106 / 107 |
| team coverage FRESH_02 / 05 / 07 / 08 | 0.901 / 0.868 / 0.824 / **0.697** | 0.915 / 0.868 / 0.854 / **0.706** | 0.916 / 0.868 / 0.855 / **0.700** |
| team answered units | 2,670 | 2,724 | 2,722 |

The labelled real swap (FRESH_08 frame 265) stays IDENTITY_UNCERTAIN in every setting, and no CERTAIN row of a track
with another player's past is on the hidden player.

On DEV alone both looser settings meet the bar: FRESH_08 coverage is not below 0.697, and reviewer-correct frames
are not below 2,362.

### Every labelled identity transfer on DEV, per setting (all flagged in every setting)

| clip | frame | from -> to | 0.0 / 1.0 | 0.1 / 0.5 | 0.2 / 0.5 |
|---|---|---|---|---|---|
| FRESH_02 | 270 | 8 -> 9 | flagged | flagged | flagged |
| FRESH_02 | 276 | 10 -> 8 | flagged | flagged | flagged |
| FRESH_02 | 276 | 9 -> 10 | flagged | flagged | flagged |
| FRESH_02 | 282 | 16 -> 15 | flagged | flagged | flagged |
| FRESH_07 | 66 | 14 -> 15 | flagged | flagged | flagged |
| FRESH_07 | 72 | 15 -> 14 | flagged | flagged | flagged |
| FRESH_07 | 366 | 18 -> 17 | flagged | flagged | flagged |
| FRESH_08 | 258 | 19 -> 18 | flagged | flagged | flagged |
| FRESH_08 | 270 | 8 -> 25 (the kept real swap, rule A) | flagged | flagged | flagged |
| FRESH_08 | 342 | 8 -> 10 | flagged | flagged | flagged |
| FRESH_08 | 378 | 25 -> 10 | none | none | **flagged (new)** |

**How thin this is:**

- DEV has 7 labelled swaps in today's run without rule A, and 10 transfers with it. The 3 extra are flagged
  consequences of keeping the box.
- No setting changed what happened to any of them, apart from one extra flagged transfer at 0.2.
- "0 problems found" on 4 short clips rules out only a frequent failure. It says nothing about a rare one. The demo
  half below found one that DEV could not show.

## Demo half: the tracker fails closed with overlap > 0

- **0.2 / 0.5:** `spana.cli track` refused its own output on **12 of 17** pieces (`demo_ov0.2_s0.5_track_results.txt`).
  Each time it is the tracks validator: `<track> occluder <other> is not live`.
- **0.1 / 0.5:** fails the same way on 2 of the 3 pieces tried (the demo piece and G2_H1_00210).
- **Rule A off:** the same failure on G2_H1_00030 with 0.2 / 0.5 and `keep_ambiguous_box` off. It is not caused by
  rule A.
- Because pieces were missing, the half's team model, keeper slots and keeper sides changed wholesale (frames held
  48,332 -> 13,118; `demo_keepers_ov0.2_s0.5.json`). The keeper point of the bar fails.

**Cause** (`spana/tracking/tracker.py`, `_settle`, the settle split): a hidden track gets its OCCLUDER in
`_lifecycle`. On the same frame, `_settle` can end that occluder (IDENTITY_SETTLED) and put a new id on the same
body, and the hidden track still names the old id.

- With `settle_max_overlap_iou` 0.0 this cannot happen. To occlude, a box must cover the hidden track's predicted
  box, so it overlaps it, and an overlapping track never settles. That is why today and every DEV run are unaffected.
- With overlap 0.1 / 0.2, a settling track may be an occluder.

**Proposed fix (NOT built; a code change that needs its own bar):** in the settle split, point the `occluder` of every
track that names the old id at the new id (the same body and box). After that, re-run this bar.

## Demo piece numbers (looking only; the re-render uses Task 1's adopted config: rule A on, settle unchanged)

`demo_measure.py` (a copy of the round-3 measure with the half as an argument; it reproduces round 3's numbers on round
3's inputs exactly), `demo_measure.json`, `demo_groups_after.json` (`records/team_unknown_coverage_v2_2026-12-14/
diagnose.py demo`):

| demo piece (3 min) | previous video | both off, re-tracked | adopted (rule A on) |
|---|---|---|---|
| tracks | 414 | 414 | **383** |
| UNKNOWN box-seconds | 483.7 s | 483.8 s | **466.6 s** |
| ... players in groups (boxes overlap) | 314.1 s | 314.8 s | **302.1 s** |
| drops to UNKNOWN on players alone (detector-hint non-players left out / all) | 53 / 68 | 53 / 69 | **49 / 63** |
| answered share | 0.697 | 0.697 | 0.708 |

**Groups still left (adopted):**

- (e) colour outliers: 8,463 track-frames, 141.1 s (was 148.3 s);
- (c) crowd frames outside a kit reading: 104.0 s (was 116.8 s);
- (g) non-player proxy: 81.0 s;
- (d): 57.0 s;
- (a): 36.5 s.
