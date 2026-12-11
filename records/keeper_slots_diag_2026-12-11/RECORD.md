# Keeper slots, Part A: diagnosis (2026-12-11). Nothing built.

Material: first half of DEV Game 2 (`~/spana-half-run`, 16 pieces of 180 s, cloud detections, tracks, team segments).
No EVAL data. Scripts here: `extract.py`, `table.py`, `sheets.py`, `timeline.py`, `embed.py`, `cues.py`,
`position.py`. Results: `timeline.json`, `cues.json`, `position.json`, `clusters.json`. Contact sheets:
`sheet_K1_1.jpg`, `sheet_K2_1.jpg` (each keeper's fragments in time order), `sheet_gk_other_1.jpg`.

## 1. The two keepers' timelines (set by eye)

252 candidate tracks were gathered (near a keeper colour, or detector class goalkeeper in half of the frames) and
sorted by eye from contact sheets into K1, K2 and neither. A crop certifies the middle frame of a fragment only; 10
fragments also show another player in the crop and are counted as "mixed". Tracks under 30 boxed frames are not in.

| | K1 | K2 |
|---|---|---|
| track fragments | 63 (6 mixed) | 73 (4 mixed) |
| frames with a box | 24,608 (410 s) | 29,919 (499 s) |
| pieces he appears in (of 16) | 13 | 15 |
| his fragments labelled by the team layer today | 58 UNKNOWN, 5 GK_A | 61 UNKNOWN, 10 GK_B, 2 TEAM_B |
| boxed frames the detector calls goalkeeper | 96.7 % | 92.5 % |
| boxed frames IDENTITY CERTAIN | 82.9 % | 89.0 % |
| longest gap | 445 s | 261 s |

Frames he is visible without a box were NOT counted by hand. Lower bound for "visible" is the boxed time; the
in-view gaps below (UNCERTAIN, NO_BOX, OTHER_BOX) add at most 132 s (K1) and 281 s (K2).

## 2. Breaks by cause

| cause | K1 breaks (gap s) | K2 breaks (gap s) |
|---|---|---|
| (a) camera panned away from his end | 20 (362) | 23 (742) |
| (b) IDENTITY_UNCERTAIN in a crowd | 7 (22) | 8 (144) |
| (c) no box at his place in the gap | 1 (110) | 3 (130) |
| (d) boxed, but on a track not in his list | 0 | 1 (7) |
| (e) track id changed with no gap (under 0.5 s) | 22 | 23 |
| (f) piece boundary of this run (tracking restarts every 180 s) | 12 (1,984) | 14 (1,393) |

(d) as a class error inside his own tracks: 3.3 % (K1) and 7.5 % (K2) of his boxed frames carry another class.
The largest single cause by count is (e): the tracker gives him a new id although he never left. By time it is the
camera being away, and the piece boundaries, which are an artefact of how this half was run.

## 3. Cues

Others = the 6,779 other tracks of the half with at least 30 boxed frames.

| cue | keepers | others | verdict |
|---|---|---|---|
| detector class goalkeeper in >= 50 % of the track's frames | 98.6 % of keeper frames (125 of 126 tracks) | 20 tracks, 7,195 frames | strong, but not alone: 15 of the 20 are ONE bystander standing behind a goal (6,566 frames), 3 are an outfield player at the post |
| re-ID similarity, K1 | same keeper median 0.79 | 99.9th percentile of others 0.62 | separates |
| re-ID similarity, K2 | same keeper median 0.77 | 95th percentile of others 0.67, 99th 0.74 | does NOT separate alone (one outfield team wears a similar green) |
| re-ID, K1 against K2 | | 99th percentile 0.51 | the two keepers are never confused |
| position: deepest person at an end over +-10 s, camera-compensated | deepest in 4.6 % of his seconds (1.4 % over +-30 s) | 11 other tracks deepest half of the time | FAILS. The camera estimate drifts (scale changes by 1.13x median and 2.2x at the 90th percentile over 10 s), and a bystander, assistant referee or wide player is usually further out than he is |
| movement: 1 s step and 10 s range, camera-compensated | median step 0.35 box heights | median 0.26 | FAILS: no difference from outfield players as measured |
| appearance differing from both teams (distance to a keeper colour <= 0.45) | 80.6 % of keeper frames | 197 other tracks | weak, supporting at most |

Clustering the goalkeeper-class tracks by re-ID (greedy, similarity 0.6): three people come out. K2: 74 tracks,
28,964 of 29,489 frames his. K1: 62 tracks, all his (plus mixed). The bystander: 15 tracks. At 0.5 the two
keepers merge into one cluster; at 0.7 they stay apart.

Bridging the 98 breaks that lie inside a piece (candidates: every track starting between the last box and 30 s
after his true return):

| rule | right | wrong | no answer |
|---|---|---|---|
| best re-ID match | 88 | 10 | 0 |
| best match, similarity >= 0.6 and 0.05 ahead of the runner-up | 48 | 2 | 48 |
| the same among goalkeeper-class tracks only | 61 | 0 | 37 |
| mutual best with the margin | 26 | 1 | 71 |

## 4. Recommendation

Use: detector goalkeeper class as the gate for who may enter a slot, re-ID similarity with a margin to decide which
slot and to bridge, never two tracks of one slot in the same frame. Kit colour only as a tie-break. Position and
movement cannot be used with the present camera estimate: "reachable at keeper speed" and OFF_SCREEN by camera
position need a pitch reference the project does not have yet. Without it, OFF_SCREEN can only mean "no track of
the slot in the picture", and the reach test can only be applied over short gaps.

Open risks, all seen in this one half: (1) the bystander behind the goal is a third "goalkeeper" for the detector
and must be kept out by the minimum of evidence and by re-ID, not by position; (2) K2 against the look-alike team
rests on the detector class alone; (3) the thresholds above (0.6, 0.05, 0.5) were looked at on this half, so this
half cannot be the score for them; (4) one match, one venue, one pair of kits.
