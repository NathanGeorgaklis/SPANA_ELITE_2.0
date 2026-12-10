# Target re-entry on the DEV Game 2 demo segment: diagnosis, 2026-12-10

CODE TASK identity/target-reentry-demo (owner layer: target; tracks layer read only). Diagnosis only: **no code,
config or threshold changed.** The demo segment (`DEV_G2_2730_180s`, 180 s from 2730 s, 60 fps, 10,800 frames;
video sha256 `db274c5b…5067`, tracks sha256 `3979acf8…f553`) is for looking only; nothing was fitted or measured as a
score on it. Code: main `b35e32b`.

## 1. Rerun with the inputs the target supports

- `spana.cli embed` (re-ID v2, `models/spana_reid_v2.json`) -> track embeddings, sha256 `46580669…ddcd`.
- `spana.cli target --embeddings …`, same selection (T000353 at frame 4395) -> sha256 `ee0c8f55…9a21`.
- `spana.cli crops --reid` was started and stopped after 20 minutes: the crop features feed only player
  confirmations (gallery, conflict rule), never an offer, so they cannot change this answer.

**Result: identical to the run without embeddings.** TARGET 3,585 frames, ABSTAIN / IDENTITY_UNCERTAIN 129, LOST /
TRACK_ENDED 2,691. `relinks` is empty and `reentry_log` is empty: no REENTRY_REID and no RELINK_PREDECESSOR offer,
for T000596, T000587, T000591 or any other track. One review gap, frames 7980-10799.

Who the tracks are (checked on crops): T000596 (frames 8136-9461) IS the goalkeeper. T000587 and T000591 are outfield
players of the other kit, not him.

## 2. Which rule blocked the offer

None of the five tuned rules (max gap, similarity, margin, exit edge, mutual) was reached. Two fail-closed
preconditions stopped it first, both because the tracker marked the tracks IDENTITY_UNCERTAIN:

1. **The search never started.** The follower searches for a relink or a re-entry only if the answered track was
   confirmed, CERTAIN and untainted at its last observation (`follower.py`, `relinkable`). T000353 became
   IDENTITY_UNCERTAIN at frame 7980 (rule CONTESTED_MATCH, rivals T000510 and T000523) and its last observation is
   frame 7988, still uncertain. So `reentry_log` has no row at all.
2. **His next track could not be offered anyway.** T000596 was born IDENTITY_UNCERTAIN (rule AMBIGUOUS_SPAWN: it
   named five possible predecessors, T000550 / 557 / 559 / 583 / 595) and stayed uncertain for its whole life:
   1,316 observed frames (22 s), 0 CERTAIN. Then:
   - it has no re-ID signature (`first_crops` is empty: crops are taken only from CERTAIN, uncontested rows), so
     it is never a candidate (NO_SIGNATURE);
   - an offer needs a track that is ACTIVE, confirmed and CERTAIN now (`_usable`), which it never is;
   - a TARGET answer needs a CERTAIN track, so even an accepted offer would answer on **0 frames**.

What the rule would have said, the first precondition set aside (simulation, nothing changed): the candidates with a
signature were T000610 (appearance 0.573), T000587 (0.408), T000624 (0.170), T000627 (0.164), T000574 (0.150). Every
decision was BELOW_MIN_SIMILARITY (floor 0.65) or NO_CANDIDATE. Position was silenced (PAN) from frame 8265. The floor
did its job: none of those tracks is the goalkeeper.

The appearance evidence itself is good. Embedding T000596's first ten uncontested crops (the crop-set rule without
the CERTAIN requirement) against T000353's last crop set gives **0.801**; the other tracks born in the window give
0.19-0.48 (T000555 0.481, T000553 0.397, T000607 0.395, T000587 0.337, T000591 0.293). So re-ID separates him
clearly here; the offer is blocked by certainty, not by similarity.

### What the user can do today

| action on T000596 | TARGET frames gained |
|---|---|
| accept a re-entry offer | not possible: no offer is made |
| tap (`track_at_frame`, frame 8140) | 0 (ABSTAIN / IDENTITY_UNCERTAIN on 1,322 frames) |
| player confirmation IS_ME, frames 8140-9461 | **1,309** (TARGET / PLAYER_CONFIRMED; APPLIED, no conflict) |

After frame 9461 T000596 leaves the picture (LEFT_FRAME); the last 1,338 frames were not examined.

### Proposal (not built, not measured: Nathan's decision)

No target rule is loosened in this task. The first failing layer is tracking (section 3): fix it there first.

If a target-side change is still wanted afterwards, the candidate is: *offer* (never answer) a returning track that
is uncertain only by an ambiguous spawn, scored with crop sets taken without the CERTAIN requirement, with the lost
track's last CERTAIN crops as reference; accepting it is a player confirmation (PLAYER_CONFIRMED on the confirmed
range only, as today). It stays a user-confirmed offer, so it is not an identity switch on uncertainty. It needs
`spana.track_embeddings` to carry crops of uncertain tracks (schema change) and a follower change. Pass bar to
record before building it: on the four DEV clips with `tools/target_score.py`, wrong TARGET time 0 before and after,
wrong offers 0 (today: 0), right offers reported before and after. **Wrong answers before / after in this task: no
change was made, so the existing DEV target records stand** (reviewer 0.879, 0 wrong; STATUS).

## 3. Why the tracker split him (tracks layer, read only; a finding for a separate tracking task)

- **The split.** Up to frame 7988 the goalkeeper's detection matched T000353. At frame 7989 (a dive in a crowd at the
  goal) his detection was still there (score 0.62, IoU 0.60 with the predicted box) but failed the motion gate
  (`mahalanobis_ok` false, mahalanobis² 11.6; 13.1, 14.9, 13.5 on the next frames). A new track, T000556, was spawned
  on that detection the same frame. T000353 then had no free detection: 120 frames OCCLUDED / LOST, LOST_EXPIRED at
  8108.
- **The crowd.** Frames 7980-8140: 44 spawns and 44 track ends in 2.7 s; 475 refused recoveries (170
  NO_UNEXPLAINED_DETECTION, 128 RIVAL_TRACK, 103 AMBIGUOUS_DETECTIONS, 59 LOW_SCORE); 278 identity-uncertain marks.
  The ten-second block holding it (frames 7800-8399) has 110 new tracks.
- **Uncertainty never clears.** Whole segment: 777 tracklets in 180 s, 401 confirmed, 334 ended UNCONFIRMED_MISSED;
  confirmed tracks are observed for a median of 99 frames (1.65 s). 167 of the 401 confirmed tracks are uncertain at
  their first confirmed observation and only 10 of them ever become CERTAIN. 52 % of all observed confirmed
  track-frames are IDENTITY_UNCERTAIN (48,032 of 92,323), and 40 % sit on tracks that are never CERTAIN.
- **Not a demo artefact.** Same count on the four labelled DEV clips (13 s each, tracks of 2026-11-23): born
  uncertain / never certain = 15 / 12 (FRESH_02), 0 / 0 (FRESH_05), 14 / 11 (FRESH_07), 24 / 21 (FRESH_08); 44 of 53
  never clear. Uncertain share of observed frames 0.22 / 0.00 / 0.15 / 0.39. On a 13 s clip that costs 10-19 % of the
  frames; over 180 s it accumulates to 40 %, because a track born uncertain stays so until it ends.
- **The goalkeeper's case is the clearest.** T000596's named predecessors are outfield players in another kit, and
  re-ID puts him at 0.80 against his own earlier track. Nothing in the tracker used that: the AMBIGUOUS_SPAWN mark
  clears only when appearance rules out every named predecessor for `tracking.identity_resolve_s`, and it did not
  clear in 22 s of mostly unoccluded play (median overlap 0).

Questions for the tracking task: (1) why the ambiguous-spawn mark does not clear when the predecessors are a
different kit; (2) whether the motion gate should reject a detection overlapping the prediction at IoU 0.60 during
a sudden change of posture; (3) the cost of spawn-on-refusal in a crowd. Team classification is hit by the same
cause (`records/team_unknown_diagnosis_2026-12-10`).

## Files (not in git: `runs/target_reentry_demo/` in the main checkout)

`demo.emb.json`, `demo.target_emb.json`, `actions_tap.json`, `demo.target_tap.json`, `actions_isme.json`,
`demo.target_isme.json`.
