# Settle split fix and the looser settle, 2026-12-15: FIXED, 0.2 / 0.5 ADOPTED

Branch `tracking/settle-split-fix`, on main 7776f4a (the release merge `release/unknown-boxes-v1`: rule A on, rule B
off). Pass bar: DECISIONS 2026-12-15, committed 6d893c3 before any code. Script: `run_all.sh` (the grid once: DEV
FRESH_02 / 05 / 07 / 08 with `records/track_settle_2026-12-10/run_dev.sh`, then the 17-piece demo half with
`records/track_keep_ambiguous_box_2026-12-14/demo_half.sh`). Outputs `~/spana-settle-fix/`.

**Result: the occluder follows the settle split to the new id; `settle_max_overlap_iou` 0.2 and `settle_s` 0.5 are
the new defaults (the loosest Nathan allowed). Every point of the bar is met.**

## 1. Reproduced

Demo piece G2_H1_00030 at 0.2 / 0.5 (`spana.cli track` refused its own output, record of 2026-12-14). Re-tracked with
the validator switched off (scratch only), first bad frame 3230:

| frame | T001590 | T001592 |
|---|---|---|
| 3228-3229 | ACTIVE, observed, IDENTITY_UNCERTAIN (rival T001592) | OCCLUDED behind T001590, predicted, max overlap 0.0 |
| 3230 | ends IDENTITY_SETTLED (alone 0.5 s); T001596 continues the body | still OCCLUDED, still names T001590 -> refused |

Two more on the same piece (frames 5468 and 9720), same pattern.

**Correction of the 2026-12-14 record** ("unreachable at overlap 0.0"): the trigger is `settle_s` <
`occlusion_max_s`, not the overlap bound.
- The occluder is sticky while it is observed (`_lifecycle`). So the hidden track's predicted box need not overlap
  the settling track: the overlap is 0.0 on the frame above.
- The synthetic scene fails at 0.0 / 0.5 as well.
- At the old 0.0 / 1.0 it cannot happen. Standing alone starts after the hidden track's last observation, so once
  `settle_s` (1.0) has passed, the hidden track is past `occlusion_max_s` (1.0). `_lifecycle` has already made it
  LOST before `_settle` runs on that frame.

Unit test (`tests/test_track_settle.py::SettleSplitOfAnOccluder`):
- **The scene:** A stands still. B, same look, walks out from behind A's right edge, becomes A's rival, then is missed
  behind A while its prediction drifts clear. A stands alone and settles while B still names A as its occluder.
- **Before the fix**, it fails at 0.2 / 0.5, 0.1 / 0.5 and 0.0 / 0.5. It passes at 0.0 / 1.0 (kept as a test).

## 2. Fix

`spana/tracking/tracker.py` `_settle`, the split: every live track whose `occluder` is the ended id names the new id
(the same body and box). Who the hidden track may be (`identity_rivals`) is not rewritten. No schema change.

**Every other place a track id is ended or continued:**

| place | what happens to references | finding |
|---|---|---|
| `_settle` split (end IDENTITY_SETTLED + new id on the same body) | occluder named the old id | **the bug; fixed** |
| camera CUT / UNKNOWN (`update`) | every track ends together | nothing live can name them |
| `_lifecycle` ends (UNCONFIRMED_TIMEOUT, UNCONFIRMED_MISSED, LOST_EXPIRED, LEFT_FRAME) | occluder chosen only among this frame's survivors; the sticky occluder is re-checked against survivors every frame | already safe (fix of 2026-11, `tracking/occluder-live-fix`) |
| `spana/tracking/linking.py` (`spana.cli link`, not in the default pipeline) | renames chain members and already renames `occluder` | already safe |
| `identity_rivals` / `possible_predecessors` naming an ended id | kept: they say who the track may have been, and need not be live (validator) | by design, unchanged |
| `_clean_crops` / re-ID references keyed by the old id | evidence of the old track's own look, used for its rivals | by design, unchanged |

## 3. Bar

### (1) Old setting (0.0 / 1.0) byte-identical before and after the fix

- **DEV:** all four clips identical to `~/spana-release/dev_default` (the release run): tracks frames, tracklets,
  decisions logs and team score files.
- **Demo half:** all 17 pieces identical to `~/spana-crowd-breaks/demo_a_on` (frames, tracklets, decisions logs).
  Keepers, keeper-sides changes and teams are identical apart from input hashes.

### (2) Tracks validator

| | DEV clips | demo-half pieces |
|---|---|---|
| 0.1 / 0.5 | 4 / 4 | **17 / 17** (2 of 3 tried refused before the fix) |
| 0.2 / 0.5 | 4 / 4 | **17 / 17** (12 of 17 refused before the fix) |

### (3) The settle-looser bar

**DEV:** every track, decisions and score file at 0.1 / 0.5 and 0.2 / 0.5 is byte-identical to the 2026-12-14 runs
(the bug never fired on DEV). So `summary_dev.json` equals `records/track_settle_looser_2026-12-14/summary.json`:

| | 0.0 / 1.0 | 0.1 / 0.5 | 0.2 / 0.5 |
|---|---|---|---|
| silent transfers (all) | 0 (10) | 0 (10) | 0 (11) |
| wrong-player target frames unaided / reviewer | 0 / 0 | 0 / 0 | 0 / 0 |
| two-player CERTAIN tracks | 0 | 0 | 0 |
| kept boxes / not flagged | 36 / 0 | 36 / 0 | 30 / 0 |
| wrong team / role / on non-players | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| target correct unaided / reviewer | 1,753 / 2,362 | 1,753 / 2,365 | 1,753 / 2,365 |
| FRESH_08 team coverage (bar 0.6973) | 0.697 | 0.706 | 0.700 |
| uncertain share | 0.132 | 0.114 | 0.106 |
| team answered units | 2,670 | 2,724 | 2,722 |

The labelled real swap (FRESH_08 frame 265) stays IDENTITY_UNCERTAIN in every setting. Every labelled transfer is
flagged in every setting; 0.2 / 0.5 adds one flagged transfer (FRESH_08 frame 378, 25 -> 10).

**Demo half, keepers** (`demo_keepers_ov*.json`, sheets in `sheets/`; looking only):
- **Keeper sides:** unchanged in both settings: DECIDED, S1 at the HIGH end GK_A, S2 at the LOW end GK_B.
- **Slot holding:** 4 differences per setting, all frames a slot no longer holds (`sheets/demo_keepers_ov*.jpg`,
  checked by eye). Each is the real keeper, who falls back to no slot (UNKNOWN). This is the safe direction, but a
  cost: a settled split gives the keeper a new id and the slot takes time to hold it again.

  | slot | piece | frames no longer held (0.1 / 0.2) |
  |---|---|---|
  | S1 | DEV_G2_2730_180s | 54 / 54 |
  | S1 | G2_H1_02190 | 78 / 68 |
  | S2 | G2_H1_01290 | 234 / 234 |
  | S2 | G2_H1_02910 | 121 / 115 |

  The 01290 stretch is the one rule A gained on 2026-12-14.

- **Keeper-side labels** (per piece and slot, frames old -> new at 0.2 / 0.5):

  | piece | slot | change | frames |
  |---|---|---|---|
  | DEV_G2_2730_180s | none | GK_A (no slot) -> UNKNOWN | 175 -> 0 |
  | DEV_G2_2730_180s | S1 | UNKNOWN -> GK_A | 5,085 -> 5,004 |
  | G2_H1_00210 | S2 | TEAM_B -> GK_B | 1,011 -> 1,176 |
  | G2_H1_00210 | S2 | UNKNOWN -> GK_B | 3,481 -> 3,315 |
  | G2_H1_00750 | S2 | UNKNOWN -> GK_B | 2,496 -> 2,502 |
  | G2_H1_01290 | S2 | UNKNOWN -> GK_B | 1,913 -> 1,715 |
  | G2_H1_01470 | S2 | TEAM_B -> UNKNOWN | 0 -> 27 |
  | G2_H1_01470 | S2 | UNKNOWN -> GK_B | 2,646 -> 2,647 |
  | G2_H1_02190 | S1 | UNKNOWN -> GK_A | 6,081 -> 6,019 |
  | G2_H1_02550 | S1 | UNKNOWN -> GK_A | **310 -> 2,076** |
  | G2_H1_02910 | S2 | UNKNOWN -> GK_B | 4,183 -> 4,081 |

  0.1 / 0.5 is the same apart from small counts.
- **The eye check** (`sheets/demo_gains_ov*.jpg`, crops of every gained run): every frame labelled GK only in the new
  setting is the right keeper (purple GK_A, green GK_B). The 27 frames on 01470 that newly go TEAM_B -> UNKNOWN
  are a team answer withdrawn next to the slot: the safe direction. Every loss falls back to UNKNOWN. No wrong label.

**Met at 0.2 / 0.5 and at 0.1 / 0.5. The loosest, 0.2 / 0.5, is adopted** (`config/default.yaml`; the measured
`ov0.2_s0.5.config.yaml` equals the new default apart from comments).

How thin the evidence is: DEV's 7 labelled swaps (10-11 transfers with rule A) and 4 short clips. The demo half adds
only the validator and the keepers (no identity labels). The crowd label pack (`evaluation/crowd-identity-label-pack`)
is the planned test.

## 4. Tests

- **`tests/test_track_settle.py`:**
  - `SettleSplitOfAnOccluder` (3 settings + the 0.0 / 1.0 case);
  - `DefaultSetting`: the default is 0.2 / 0.5, and the scene validates under it.
  - The mechanism tests pin the values the rule was built with (1.0 / 0.0).
  - Mutation check: removing the fix fails 4 checks.
- **`tests/test_tracker.py::test_two_players_crossing`:** a same-look crossing now settles inside the 2 s scene, so
  the only fragments allowed are the IDENTITY_SETTLED splits (none for distinct looks). `assert_safe` (no transfer)
  is unchanged.
- **`tests/test_ball_path.py`:** the frozen measurement configs predate the looser settle.
- **Full suite:** 1,100 passed, 14 skipped.
