# Track breaks in crowds: Part A diagnosis, 2026-12-10

Branch `tracking/crowd-continuity` (based on `identity/reentry-after-uncertain`, 642a734). Nothing in code or
config was changed for this part. Input: the stored DEV tracks of `records/track_settle_2026-12-10/run_dev.sh`
with the settle rule on (config 2.33.0 values; the later config versions do not change the tracker), their
decision logs, and the cached local-detector detections. Tool: `diagnose.py` (read-only), output `breaks.json`
(every event with frames, track ids and the tracker's logged reason).

    PYTHONPATH=. python records/track_breaks_2026-12-10/diagnose.py --tracks-dir ~/spana-track-settle-run/on_final \
        --det-dir runs/person_view_compare --out breaks.json

## Method

A break: on a labelled frame a track is clearly on a player; on the next labelled frame (labels are every 6
frames) the player is still labelled and that track is not on them. The first frame in between where the track
is not observed is the break frame. The player's box there is interpolated between the two labelled boxes. The
first failing layer is read from the detections on that frame and from the tracker's own `unmatched` decision
for that track (its per-candidate gate report). IoU / IoA 0.5 are conventions of this diagnosis.

3,153 labelled steps had a clear track on the player; 95 broke.

## Result

| first failing layer | owner | FRESH_02 | FRESH_05 | FRESH_07 | FRESH_08 | all |
|---|---|---|---|---|---|---|
| APPEARANCE_VETO: the player's detection is there, passes every motion check, the track refuses it on torso colour | tracking | 6 | 0 | 8 | 12 | **26** |
| track stays observed but is no longer on the player's labelled box (18 on nobody, 8 on another player of which 5 ambiguous) | mixed, see below | 7 | 0 | 9 | 10 | 26 |
| DETECTOR_MISSED: no detection on the player | detection | 4 | 1 | 6 | 4 | 15 |
| DETECTOR_MERGED: one box holds the player and another labelled player | detection | 1 | 0 | 3 | 5 | 9 |
| GIVEN_TO_OTHER: detection passed the track's gates, an existing track took it | tracking | 1 | 0 | 1 | 5 | 7 |
| REFUSED AMBIGUOUS_WITH_HIDDEN_TRACK (fail-closed rule) | tracking | 1 | 0 | 3 | 2 | 6 |
| MOTION_GATE (centre / mahalanobis / height) | tracking | 0 | 0 | 2 | 2 | 4 |
| other (no unmatched decision logged for the frame) | tracking | 0 | 0 | 0 | 2 | 2 |
| **all** | | 20 | 1 | 32 | 42 | 95 |

Of the 69 breaks where the track really stopped being observed: tracker 45 (appearance veto 26), detector 24.
**The leading cause is tracker-owned: the appearance veto.** The motion gate, named in the task context as a
suspect, is the smallest cause (4).

### The appearance veto breaks (all 26 listed in `breaks.json`)

- In all 26 the refused detection is high-score or near it, overlaps the track's predicted box (IoU 0.46 - 0.97,
  median about 0.78) and overlaps no other detection by more than 0.05. In 22 of 26 a NEW track is then born on
  that same detection; in 4 an existing track takes it.
- 19 of 26 are refused with a similarity between 0.60 and 0.70 against the limit `appearance.min_similarity`
  0.70: a single-frame dip of the torso histogram on the same body. 16 of 26 happen with the player's labelled
  box overlapping no other labelled player (not in a crowd at all).
- 13 of the 26 are followed by an AMBIGUOUS_SPAWN (the new track names two or more hidden tracks, one of them
  the track that just refused its own body), so they feed the uncertain share directly. Chains exist: one
  FRESH_02 player goes through four tracks in 28 frames (T000039, T000040, T000043, T000047), alone on the
  pitch, each refused at similarity 0.64 - 0.69.
- 3 of 26 are real "different content" refusals (similarity 0.17 - 0.36), each with a second track gating the
  same detection.

### Track still observed but off the player (26)

18: the track's box no longer matches any labelled player on the next labelled frame and no track is on the
player (partial or shifted boxes in overlaps; 14 of 18 with the player's box overlapping another by more than
0.05). 8: the track is on another labelled player, 5 of them ambiguous attributions inside merged boxes, 3
clear (FRESH_02 T000048 and FRESH_07 T000018 twice, both known and flagged IDENTITY_UNCERTAIN). These are box
quality in overlaps first (detection), not a track ending.

### Existing mechanism for the leading cause

`tracking.appearance_doubt_link` (DECISIONS 2026-11-18) already lets a continuing track take its only, exclusive,
overlapping detection through a colour veto, but always as IDENTITY_UNCERTAIN, and the doubt almost never
clears. It was measured (fragments 120 to 108, 0 silent transfers) and left OFF because every doubt costs the
user a tap. Part B therefore does not turn it on; it looks for the subset where the continuation needs no flag.

---

# Part B: lone continuation (`tracking.lone_continuation`), 2026-12-10

Pass bar: `docs/DECISIONS.md` 2026-12-10, committed (ad3d93b) before any code or config change. Config 2.36.0;
`spana.tracks` stays 2.4.0 (no document change; one new decision-log kind `lone_continuation`).

## Rule (stage S3a, before the doubt link)

A track observed on the previous frame on a single-body box that overlapped no other detection, still unmatched
after the ordinary stages, whose ONLY motion-gated detection is a remaining high-score single-body detection that
no other track gates (hidden tracks included), that overlaps no other detection of this frame and overlaps the
predicted box by >= `appearance_doubt_min_iou`, takes it as an ordinary match although the torso colour vetoes
the pair. One body alone on two consecutive frames is the same body. The identity state is not touched. No
threshold of its own: overlap limit = `appearance.clean_max_iou` (0.05), IoU = `appearance_doubt_min_iou` (0.40).
The 2026-11-18 doubt link is unchanged and stays off.

DISCLOSED: the Part A per-break list was seen before the rule was stated. One DEV run was made with the rule on
(`run_dev.sh`); nothing was changed after it. Before = the stored runs of the three earlier records on the same
code path (tracker unchanged since `records/track_settle_2026-12-10`).

## DEV result (`dev_before.json`, `dev_after.json`)

| | before | after |
|---|---|---|
| identity transfers / silent (unflagged) | 7 / 0 | 6 / **0** |
| tracks whose CERTAIN labelled frames hold two players | 0 | **0** |
| wrong-player TARGET frames, unaided / simulated reviewer | 0 / 0 | **0 / 0** |
| wrong team / wrong role answers | 0 / 0 | **0 / 0** |
| fragments / ID switches | 104 / 106 | **95** / 97 |
| ... fragments FRESH_02 / 05 / 07 / 08 | 24 / 7 / 26 / 47 | 24 / 7 / 23 / 41 |
| tracks | 261 | 243 |
| lone continuations (frames / tracks) | 0 | 58 / 20 |
| uncertain share (pooled) | 3,146 / 22,749 = 0.138 | 3,164 / 22,793 = 0.139 |
| tracks with an AMBIGUOUS_SPAWN episode | 83 | 79 |
| Part A breaks / of them appearance veto | 95 / 26 | 86 / 17 |
| target correct frames, unaided / reviewer | 1,753 / 2,425 | 1,841 / 2,422 |
| target LOST frames, unaided | 908 | 859 |
| reviewer actions | 63 | 58 |
| re-ID offers unaided, right / wrong | 17 / 0 | 14 / **2** |
| predecessor offers unaided, right / undecided | 5 / 2 | 3 / 1 |
| team coverage FRESH_02 / 05 / 07 / 08 | 0.800 / 0.841 / 0.760 / 0.538 | 0.798 / 0.841 / 0.759 / 0.588 |

**Pass bar MET** (a) to (e): the key ships ON.

## What the table also says (read before trusting the gain)

1. **Two wrong re-ID offers appeared, both FRESH_08** (player 13: T000005 to T000052, similarity 0.67, on player
   8, dropped after 4 frames; player 15: T000016 to T000047, similarity 0.78, on player 12, pending). They are
   offers (CANDIDATE), never TARGET; the simulated reviewer rejects them and its wrong frames stay 0. The bar
   counted TARGET frames, so it is met, but the offer quality of `records/reentry_after_uncertain_2026-12-10`
   (17 right / 0 wrong) does not hold on these tracks. The tracks themselves are clean (no CERTAIN track holds
   two players). Cause not established: the candidate tracks now live longer and carry different signatures. The
   offer thresholds were fitted on the earlier tracks (DEV, small sample).
2. **The uncertain share did not move** (0.138 to 0.139). The rule removes 9 breaks and 4 ambiguous births; the
   other 17 veto breaks fail one of its conditions (another track, often a hidden one, gates the box; or a
   second detection overlaps). Longer tracks also carry their uncertainty longer.
3. Unaided target correct time rises 5 % (1,753 to 1,841 frames); with the simulated reviewer it is flat.
4. FRESH_08 team coverage rises 0.538 to 0.588; the others are flat.

## Remaining break causes after the change (86)

Track off the player's labelled box 26, appearance veto 17, detector missed 15, detector merged 10, given to
another track 7, hidden-track refusal 5, motion gate 4, other 2. The detection layer (missed + merged + most of
the box-quality group) is now the larger share; that is not a tracker task.

## Tests

`tests/test_lone_continuation.py` (7): on by default; off reproduces the break; an alone player keeps one CERTAIN
track; a second detection on this frame, a second detection on the previous frame, a hidden track gating the box,
and a jump away from the prediction each keep the veto. `tests/test_appearance_doubt_link.py` runs with the rule
off (it pins the doubt link on single-player scenes). Full suite: 1,039 passed, 14 skipped.
