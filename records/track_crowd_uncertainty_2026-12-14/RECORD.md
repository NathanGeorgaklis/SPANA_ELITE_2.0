# Fewer uncertain tracks in crowds: diagnosis (Task 2, Part A only), 2026-12-14

Branch `tracking/crowd-uncertainty` (worktree `runs/wt_crowd_track`), based on `team/unconfirmed-start-fill` 4476330
(not merged into main). **Part A only: nothing in `spana/` or `config/` changed, no default changed.** Changing the
settle bound or a gate is Nathan's decision.

Scripts here: `break_causes.py` (A.1, from the tracker's decisions logs), `refusal_truth.py` (the biggest cause
against the DEV identity labels), `run_grid.sh` + `ov*_s*.config.yaml` (A.2, the tracker re-run per cell),
`summarise_grid.py` (A.2 table). Outputs: `breaks.json`, `refusals.json`, `grid.json` (copies of
`~/spana-crowd-track/`).

## 1. Why tracks break in crowds and are reborn as AMBIGUOUS_SPAWN

Link (stated in `break_causes.py` before counting): an AMBIGUOUS_SPAWN episode of track S at frame fs names its
candidates in S's `spawn` event (`possible_predecessors`). For each candidate p, its BREAK is the first `unmatched`
event of p's current unobserved gap (no match / recovery of p in between). The spawn's uncertain frames (rows of S not
CERTAIN from fs until the first CERTAIN row or the track's end) are attributed to its PRIMARY break, the candidate gap
that started last before fs. The REBIRTH reason is why no candidate took the box on fs (`recovery_refused` /
`match_refused` reasons of the candidates on that frame).

Break causes (reason of the breaking `unmatched` event):

| cause | DEV spawns | DEV uncertain frames | demo spawns | demo uncertain frames |
|---|---|---|---|---|
| ambiguous with a hidden track (`match_refused AMBIGUOUS_WITH_HIDDEN_TRACK`: the track's own next box was refused because a hidden player fits it within `contest_margin` and colour does not tell them apart) | 24 | 1,109 | **102** | **17,497** |
| unconfirmed track, low-score box unused (`PASSING_CANDIDATE_UNUSED`: always an unconfirmed track whose box that frame is a low-score detection; the low-score stage S2 only serves confirmed tracks) | 17 | 700 | 101 | 11,664 |
| motion / size gate refused the next box | 4 (+3 with colour veto) | 112 (+32) | 37 | 5,026 |
| torso-colour veto | **25** | **1,135** | 27 | 2,914 |
| box taken by another track | 9 | 506 | 19 | 1,027 |
| two players in one merged box (taker logged `contested_multi_body`) | 0 | 0 | 5 | 721 |
| low score | 0 | 0 | 3 | 46 |
| detector miss (`NO_DETECTION_NEARBY`) | 1 | 7 | 0 | 0 |
| total | 83 | 3,601 | 294 | 38,895 |

DEV per clip: FRESH_02 21 spawns / 1,404 frames (colour veto 11), FRESH_05 0, FRESH_07 16 / 834 (ambiguous 7),
FRESH_08 46 / 1,363 (ambiguous 16, low-score unused 12). Unique breaks (each (candidate, gap) once): DEV colour veto
32, low-score unused 16, taken 16, ambiguous 12, motion gate 13; demo low-score unused 97, ambiguous 70, motion gate 65,
colour veto 41, taken 34, low score 8, merged 6.

Rebirth (why the box was not given back to a candidate), spawns / uncertain frames: DEV RIVAL_TRACK 42 / 2,016
(several hidden candidates fit), AMBIGUOUS_DETECTIONS 24 / 1,416, AMBIGUOUS_WITH_HIDDEN_TRACK 11 / 542,
CONTESTED_NEIGHBOUR 7 / 283; demo RIVAL_TRACK 197 / 27,538, AMBIGUOUS_DETECTIONS 108 / 13,767,
AMBIGUOUS_WITH_HIDDEN_TRACK 49 / 9,987. Once two or more players are hidden near a box, the recovery step refuses on
purpose; the break before it is what can be reduced.

**Biggest cause: the refusal of a continuing track's own box because a hidden player fits it as well
(AMBIGUOUS_WITH_HIDDEN_TRACK)**: 45 % of the demo's spawn uncertainty, second on DEV (31 %, a hair behind the colour
veto). Second overall: unconfirmed tracks that lose their box when its detector score dips.

The biggest cause against the DEV identity labels (`refusal_truth.py`; who holds the refused box afterwards, players
by majority label per track): 12 refusals on DEV. 5 broke a correct continuation (the box was the continuing player),
1 stopped a real swap (the box was the hidden player), 1 another player, 5 unknown (a track without a labelled
player).

## 2. The settle grid on DEV (tracker re-run per cell, `run_grid.sh`)

Every cell re-runs the tracker, benchmark, target score (unaided and simulated reviewer), teams and team score with a
copy of `config/default.yaml` where only `tracking.settle_max_overlap_iou` / `settle_s` differ (team settings of
today: short segments and start fill on). **Today's cell reproduces today exactly**: tracks frames byte-identical to
`~/spana-unknown-v2/base`, team score files byte-identical to the start-fill record's after run, transfers 7 / 0,
target 1,753 / 2,348 as in `records/track_settle_2026-12-10`.

| overlap / settle_s | uncertain share pooled | FRESH_02 / 05 / 07 / 08 | transfers / silent | wrong-player frames unaided / reviewer | two-player CERTAIN tracks | wrong team / role | team coverage FRESH_02 / 05 / 07 / 08 | team answered | target correct unaided / reviewer | ID switches |
|---|---|---|---|---|---|---|---|---|---|---|
| **0.0 / 1.0 (today)** | 0.138 | 0.200 / 0 / 0.118 / 0.269 | 7 / 0 | 0 / 0 | 0 | 0 / 0 | 0.885 / 0.868 / 0.818 / 0.706 | 2,655 | 1,753 / 2,348 | 106 |
| 0.1 / 1.0 | 0.129 | 0.170 / 0 / 0.118 / 0.261 | 7 / 0 | 0 / 0 | 0 | 0 / 0 | 0.913 / 0.868 / 0.818 / 0.694 | 2,673 | 1,753 / 2,348 | 106 |
| 0.2 / 1.0 | 0.124 | 0.159 / 0 / 0.115 / 0.255 | 7 / 0 | 0 / 0 | 0 | 0 / 0 | 0.911 / 0.868 / 0.848 / 0.692 | 2,703 | 1,753 / 2,348 | 107 |
| 0.0 / 0.5 | 0.132 | 0.182 / 0 / 0.112 / 0.270 | 7 / 0 | 0 / 0 | 0 | 0 / 0 | 0.901 / 0.868 / 0.848 / 0.700 | 2,700 | 1,753 / **2,315** | 107 |
| 0.1 / 0.5 | 0.117 | 0.149 / 0 / 0.111 / 0.237 | 7 / 0 | 0 / 0 | 0 | 0 / 0 | 0.911 / 0.868 / 0.847 / 0.702 | 2,709 | 1,753 / 2,348 | 110 |
| 0.2 / 0.5 | **0.109** | 0.132 / 0 / 0.108 / 0.224 | 7 / 0 | 0 / 0 | 0 | 0 / 0 | 0.912 / 0.868 / 0.848 / 0.700 | **2,710** | 1,753 / 2,348 | 112 |

- Every cell keeps 0 silent transfers, 0 wrong-player frames, 0 two-player CERTAIN tracks and 0 wrong team / role
  answers on DEV. The gain is modest: the uncertain share falls from 0.138 to at most 0.109 (a fifth), team answers
  +55 units (+2 %).
- FRESH_08 team coverage drops slightly in every looser cell (0.706 -> 0.692 - 0.702): more splits make more short
  successor tracks. ID switches rise with looser settings (106 -> 112), as expected from more splits.
- settle_s 0.5 with overlap 0.0 loses 33 reviewer-correct target frames; the other cells do not.
- DEV has only 7 identity transfers and 5 labelled mid-episode player changes (settle record): 0 wrong here bounds
  little. The demo (3 min, 294 spawns) is where the uncertainty is, and it has no labels.

## 3. Proposal for the biggest cause (not built)

**Smallest generic fix:** when the refusal of a continuing track's box is only AMBIGUOUS (a hidden track fits within
`contest_margin`, it does not fit better), keep the box on the continuing track and mark that track
IDENTITY_UNCERTAIN with the hidden track as its rival, instead of refusing the match. Today the refusal leaves the
continuing track hidden too, the box spawns a new track naming both, and the next refusals cascade (RIVAL_TRACK,
AMBIGUOUS_DETECTIONS). With the change the doubt is the same and is still flagged (no silent transfer by
construction), but one track id keeps the box, so there is no new spawn and no extra hidden candidate for the next
boxes. `HIDDEN_TRACK_EXPLAINS_BETTER` keeps refusing.

**Risk:** in the one DEV case where the refused box really was the hidden player, the box would stay on the wrong
id, flagged uncertain; consumers that read identity (team layer, target) already stop at uncertainty, and the settle
rule splits such a track before it is trusted again. The DEV sample is small (12 refusals, 5 correct continuations
broken, 1 swap stopped), so a run on DEV must show 0 silent transfers and 0 two-player CERTAIN tracks, and the demo
must be looked at for new long uncertain tracks.

Second, cheaper candidate (the second cause, 101 demo spawns): let an UNCONFIRMED continuing track take a low-score
box in the low-score stage under the same `low_score_min_iou` rule confirmed tracks use. Risk: low-score clutter and
partial boxes keeping a false new track alive; `confirm_nested_ioa` and `confirm_min_observed_frames` still guard
confirmation.
