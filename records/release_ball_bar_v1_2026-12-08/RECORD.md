# Release `ball-bar-v1` — merge plan, merge, verification (2026-12-08)

One release point on `main` after the ball bar was met (records/ball_unseen_g2_random_v2_2026-12-07).
Target: `main` carries exactly the code and config of the freeze commit `7d1c2bc`
(config/default.yaml canonical hash `7ca140b7d0d79e36a24112f2c521fa2d21c74ec0046584ea1977cf58be602837`)
plus all records and labels. Nothing of the pipeline was run for this release.

## 1. Merge plan (written before merging)

`main` was at `44c9b03`. Nine branches were not on it.

| # | Branch | Head | Ahead of main | Contains |
|---|---|---|---|---|
| 1 | ball/hypothesis-link | c2fbb20 | 2 | hypothesis link in ball-path (built, measured, NOT adopted; switch off) |
| 2 | ball/still-rivals | 2239aaa | 5 | still-rivals rule (adopted, on) |
| 3 | evaluation/ball-unseen-g2-random-v1 | fb3818f | 13 | first random unseen draw (FRESH_17..22), labels, result (bar not met) |
| 4 | ball/unseen-g2-error-classes | c08e8a9 | 16 | still-jump and outlier rules + measurement on 23 files |
| 5 | ball/occlusion-inference | 5bc0b49 | 18 | occlusion stage v1 (ball-state) |
| 6 | ball/occlusion-anchor-release | 7a1fbab | 21 | occlusion stage v2 (release / withdrawal / edge / short gap) |
| 7 | evaluation/freeze-sheet-v1 | ffa05b6 | 22 | decision sheet, corrected wrong-anchor definition |
| 8 | evaluation/ball-unseen-g2-random-v2 | c23fd57 | 29 | freeze (7d1c2bc), draw v2, labels FRESH_23..34, result: bar met |
| 9 | evaluation/ball-unseen-g2-labels-v1 | a64f279 | 2 | the Mac's label-export branch (FRESH_17..22, FRESH_23..34 label commits) |

Stacking: 1 → 8 are one straight line, each branch contains the one before it. Branch 9 is a side branch
off main; its label files are byte-identical to the ones already in the line (they were brought over by
cherry-pick), so it adds no content, only its two commit hashes.

Order: 1 to 8 bottom-up, then 9. Each with a merge commit (no squash, no fast-forward) so every recorded
commit hash stays reachable from `main`.

Superseded / should it reach main?
- Nothing is superseded in a way that must be kept off main: later branches only add to earlier ones.
- hypothesis-link code is dead weight (switch off, not adopted — DECISIONS 2026-12-06). It is part of the
  frozen state `7d1c2bc`, so it reaches main with the merge. See section 4.
- Branch 9 is redundant in content; merged anyway to keep `4f26e7f` and `a64f279` reachable.

## 2. Merge

Release branch `release/ball-bar-v1` from `main` (`44c9b03`). Merge commits, in order:
`433afb1`, `41c01b6`, `f11c8e0`, `eb2ea42`, `e8a8284`, `43b8237`, `c4e7895`, `19e5d62`, `6779d5b`.

**Conflicts: none** in any of the nine merges.

Checks on `6779d5b`:
- whole tree identical to `c23fd57` (head of branch 8): 0 files differ;
- `git diff 7d1c2bc -- spana tools tests config`: 0 files — code, tests and config identical to the freeze;
- config/default.yaml canonical hash = `7ca140b7…2837`.

## 3. Verification

Full suite on `6779d5b`: 5 failed, 1012 passed, 12 skipped. The 2 known `test_botsort_compare` failures
plus 3 sub-failures of `tests/test_ball_score.py::FrozenDevLabels::test_perfect_tracker_on_each_clip`
on FRESH_28, FRESH_33 and FRESH_34. Cause: those three label sets are OUT on every frame, so there is
no coverage figure (`None`), and the test assumed every frozen clip has a visible ball. This has been
so since the draw-v2 labels were committed (`6657275`); it was not seen then because only the label
tests were run after adding labels (the 1,012 / 2 baseline was measured on the freeze commit, before
those labels existed). The scorer is right; the test expectation was wrong.

Fix `b05b2e0` (test only, 2 lines, no product code, no config): expect coverage 1.0 when the clip has a
visible frame, otherwise `None`. NOTE: the task said no code change beyond the hypothesis-link removal;
this test-only change is outside that wording and is reported for Nathan's approval (revert = one commit).

Full suite on `b05b2e0`: **2 failed, 1012 passed, 12 skipped** — only the 2 known failures.
No tests removed (hypothesis-link not removed, section 4).

Adjacent — re-score only (Mac, export of `b05b2e0`, `tools.ball_score` with the frozen config; no
detect / track / ball / ball-path / ball-state run):

| Set | Saved paths | Compared with | Result |
|---|---|---|---|
| 12 draw-v2 clips | `unseen_g2_random_v2/run/*.path.json` | `run/score.json` | identical (every clip, pooled, every key); 23 / 2,161, bound 1.51 % |
| 23 design files | `errclasses/*.path_both.json` | `errclasses/score_both.json` | identical (every clip, pooled, every key); 16 / 4,982, bound 0.49 % |

## 4. Tidy: hypothesis-link — NOT removed, conflict reported

DECISIONS 2026-12-06: "The hypothesis link is NOT adopted … `ball_path.link_same_hypothesis` stays OFF
(code and evidence key kept)". No planned use is recorded, so by the task's rule it would be removed.
Removing it cannot be done inside this release without breaking the release's own conditions:

- it deletes two keys from config/default.yaml → the config hash is no longer `7ca140b7…2837`;
- it deletes the `hypothesis_link` evidence key from the path document → every saved path document
  (the 12 draw clips, the 23 design files, all earlier records) is refused by the scorer, which
  validates and recomputes the path before scoring → the exact re-score is impossible without
  re-running ball-path, which this task forbids;
- main would no longer be "exactly the code and config at the freeze commit".

So it stays in this release, untouched. Removal, if wanted, is a separate task after the tag
(schema bump of spana.ball_path, new config hash, saved paths regenerated or a reader for old documents).

Not touched, as instructed: the occlusion stage, the outlier quirk, the FRESH_27 frame 26 label, EVAL,
every config value.

## 5. Nathan's decisions (2026-12-08)

- Hypothesis-link: keep it, release as frozen.
- Test-only fix `b05b2e0`: keep it.
