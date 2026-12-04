"""tools/detector_frames.py: proposed boxes for the selected mined frames, and their upload as unreviewed frames."""
from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from spana.dataset.config import load_dataset_config
from tools import detector_frames as df
from tools import detector_select as ds

CFG = ds.load_config()
DCFG = load_dataset_config(df.REPO / "config" / "roboflow.yaml")
BALL = ("ball",)
W, H = 1280, 720


def det(cls, x, y, score, size=12.0):
    return {"class": cls, "box": [x - size / 2, y - size / 2, x + size / 2, y + size / 2], "score": score}


def mark(bucket, x, y, d=12.0, hint=False):
    return {"bucket": bucket, "center": [x, y], "diameter": d, "hint": hint, "run": "r", "object": 1, "kind": "k"}


def propose(dets, marks):
    out = df.propose(dets, marks, BALL, 0.5, CFG, W, H)
    return [b for b in out["boxes"] if b["class"] == "ball"], out


class Propose(unittest.TestCase):
    def test_persons_at_the_confidence_and_one_free_ball(self):
        balls, out = propose([det("player", 100, 100, 0.9, 40), det("referee", 300, 100, 0.4, 40),
                              det("ball", 500, 500, 0.6), det("ball", 700, 500, 0.8)], [mark("head", 50, 50)])
        self.assertEqual([b["class"] for b in out["boxes"]], ["player", "ball"])
        self.assertEqual(balls[0]["score"], 0.8)                               # one ball only: the best one
        self.assertIn("mined:head", out["tags"])
        self.assertIn(CFG.tag_version, out["tags"])
        self.assertNotIn(DCFG.review.reviewed_tag, out["tags"])

    def test_a_ball_on_a_spare_ball_or_lookalike_mark_is_never_proposed(self):
        for bucket in ("spare ball", "crowd/background", "body/kit"):
            balls, out = propose([det("ball", 500, 500, 0.95)], [mark(bucket, 503, 498)])
            self.assertEqual(balls, [], bucket)
            self.assertIn(CFG.tag_no_ball_box, out["tags"])
        balls, _ = propose([det("ball", 500, 500, 0.95), det("ball", 900, 300, 0.6)], [mark("spare ball", 500, 500)])
        self.assertEqual([b["box"][0] for b in balls], [894.0])               # the other ball, not the spare one

    def test_match_ball_mark_takes_the_detection_there_even_a_weak_one(self):
        balls, out = propose([det("ball", 500, 500, 0.2), det("ball", 900, 300, 0.9)], [mark("match ball", 502, 501)])
        self.assertEqual((len(balls), balls[0]["score"]), (1, 0.2))
        self.assertNotIn(CFG.tag_hint_ball, out["tags"])

    def test_match_ball_mark_without_a_detection_proposes_the_mark(self):
        balls, out = propose([det("ball", 900, 300, 0.9)], [mark("match ball", 500, 400, d=10.0, hint=True)])
        self.assertEqual(balls[0]["box"], [495.0, 395.0, 505.0, 405.0])
        self.assertIn(CFG.tag_hint_ball, out["tags"])
        balls, out = propose([], [mark("match ball", 3, 716, d=10.0)])        # clipped to the frame, a tiled detection
        self.assertEqual(balls[0]["box"], [0.0, 711.0, 8.0, 720.0])
        self.assertNotIn(CFG.tag_hint_ball, out["tags"])

    def test_match_ball_mark_on_top_of_a_negative_mark_proposes_nothing(self):
        balls, out = propose([det("ball", 500, 500, 0.9)], [mark("match ball", 500, 500), mark("spare ball", 502, 500)])
        self.assertEqual(balls, [])
        self.assertIn(CFG.tag_no_ball_box, out["tags"])

    def test_yolo(self):
        content, labelmap = df.yolo([{"class": "ball", "box": [0, 0, 128, 72]}], DCFG.classes, W, H)
        self.assertEqual(content, "3 0.050000 0.050000 0.100000 0.100000\n")
        self.assertEqual(labelmap["3"], "ball")


class FakeUploader:
    def __init__(self):
        self.calls = []

    def single_upload(self, **kw):
        self.calls.append(kw)
        return {"image": {"id": f"id{len(self.calls)}", "duplicate": False}}


class FakeProject:
    def __init__(self, fail_on=None):
        self.saved, self.fail_on = [], fail_on

    def save_annotation(self, image_id, **kw):
        if image_id == self.fail_on:
            self.fail_on = None
            raise RuntimeError("network")
        self.saved.append((image_id, kw))
        return "saved"


class Upload(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.images = Path(self.tmp.name)
        self.frames = [self.frame("TRAIN_M002_EASTERN_SUBURBS", "train", 10, [det("ball", 5, 5, 0.9)]),
                       self.frame("TRAIN_M001_MORETON_CITY", "valid", 20, [])]
        self.doc = {"classes": list(DCFG.classes), "frames": self.frames}

    def frame(self, match, split, n, boxes):
        name = f"{match}_m{'a' * 8}_f{n:07d}.jpg"
        (self.images / name).write_bytes(name.encode())
        return {"name": name, "match_id": match, "split": split, "frame": n, "timestamp_s": 1.0, "width": W, "height": H,
                "source_sha256": "a" * 64, "sha256": hashlib.sha256(name.encode()).hexdigest(), "boxes": boxes,
                "tags": [CFG.tag_version, "mined:head"], "marks": []}

    def run_upload(self, up, pr, log, **kw):
        return df.upload(self.doc, self.images, DCFG, CFG, up, pr, log, **kw)

    def test_frames_go_up_unreviewed_with_match_and_split_tags(self):
        up, pr, log = FakeUploader(), FakeProject(), {}
        counts = self.run_upload(up, pr, log)
        self.assertEqual(counts["uploaded"], 2)
        by = {c["split"]: c for c in up.calls}
        self.assertEqual(set(by), {"train", "valid"})
        self.assertEqual(by["valid"]["tag_names"][:2], ["match:TRAIN_M001_MORETON_CITY", "split:valid"])
        self.assertEqual(by["train"]["batch_name"], f"{CFG.batch_prefix}_TRAIN_M002_EASTERN_SUBURBS")
        self.assertEqual(by["train"]["metadata"]["image_sha256"], self.frames[0]["sha256"])
        self.assertTrue(all(DCFG.review.reviewed_tag not in c["tag_names"] for c in up.calls))
        self.assertEqual(len(pr.saved), 1)                                     # the frame without boxes: no annotation
        self.assertFalse(pr.saved[0][1]["add_to_dataset"])
        self.assertEqual(sorted(e["annotation"] for e in log.values()), ["none", "saved"])

    def test_a_second_run_skips_what_is_done_and_retries_a_failed_annotation_without_a_second_upload(self):
        up, pr, log = FakeUploader(), FakeProject(fail_on="id1"), {}
        self.assertEqual(self.run_upload(up, pr, log)["failed"], 1)
        counts = self.run_upload(up, pr, log)
        self.assertEqual((counts["skipped"], counts["failed"], len(up.calls), len(pr.saved)), (1, 0, 2, 1))

    def test_limit_and_dry_run(self):
        up, pr, log = FakeUploader(), FakeProject(), {}
        self.run_upload(up, pr, log, limit=1)
        self.assertEqual(len(up.calls), 1)
        up2, log2 = FakeUploader(), {}
        self.run_upload(up2, FakeProject(), log2, dry_run=True)
        self.assertEqual((len(up2.calls), {e["status"] for e in log2.values()}), (0, {"dry_run"}))

    def test_refusals(self):
        for change, why in (({"match_id": "DEV_G2_NWS_SPIRIT_SD_RAIDERS"}, None), ({"split": "train"}, "its match is"),
                            ({"sha256": "0" * 64}, "sha256 differs"),
                            ({"tags": [DCFG.review.reviewed_tag]}, "reviewed tag")):
            with self.subTest(change):
                self.doc = {"classes": list(DCFG.classes), "frames": [{**self.frames[1], **change}]}
                up = FakeUploader()
                with self.assertRaises(BaseException) as e:
                    self.run_upload(up, FakeProject(), {})
                if why:
                    self.assertIn(why, str(e.exception))
                self.assertEqual(up.calls, [])


class Tagger:
    def __init__(self):
        self.calls = []

    def update_tags(self, image_id, add=(), remove=()):
        self.calls.append((image_id, list(add)))


class SignOff(unittest.TestCase):
    def setUp(self):
        m = "TRAIN_M002_EASTERN_SUBURBS"
        self.doc = {"frames": [{"name": "a.jpg", "match_id": m, "marks": [mark("spare ball", 1, 1)]},
                               {"name": "b.jpg", "match_id": m, "marks": [mark("match ball", 1, 1)]},
                               {"name": "c.jpg", "match_id": m, "marks": [mark("head", 1, 1)]}]}
        self.log = {"a.jpg": {"id": "A", "status": "uploaded"}, "b.jpg": {"id": "B", "status": "uploaded"},
                    "c.jpg": {"id": "C", "status": "duplicate"}}

    def go(self, pr, done, confirm=CFG.signoff_phrase, reviewer="Nathan"):
        return df.sign_off(self.doc, self.log, DCFG, CFG, pr, reviewer=reviewer, confirm=confirm, done=done)

    def test_review_tag_and_spare_ball_tag_on_the_new_frames_only(self):
        pr, done = Tagger(), {}
        counts = self.go(pr, done)
        self.assertEqual(pr.calls, [("A", [DCFG.review.reviewed_tag, CFG.tag_spare_ball]), ("B", [DCFG.review.reviewed_tag])])
        self.assertEqual((counts["tagged"], counts["spare_ball"], counts["already_in_project"]), (2, 1, 1))
        self.assertEqual(self.go(pr, done)["skipped"], 2)                       # a second run does nothing
        self.assertEqual(len(pr.calls), 2)

    def test_needs_the_exact_statement_and_a_name(self):
        for kw in ({"confirm": "yes"}, {"reviewer": " "}):
            pr = Tagger()
            with self.assertRaisesRegex(SystemExit, "sign-off needs"):
                self.go(pr, {}, **kw)
            self.assertEqual(pr.calls, [])

    def test_a_frame_that_was_never_uploaded_refuses(self):
        self.log.pop("b.jpg")
        with self.assertRaisesRegex(SystemExit, "never uploaded"):
            self.go(Tagger(), {})


class Repair(unittest.TestCase):
    """Ball labels rebuilt from the reviewer's marks after a model overwrote the uploaded boxes."""
    def fix(self, marks, label_balls, proposed=None):
        boxes = [det("player", 50, 50, 0.9, 40)] + ([proposed] if proposed else [])
        return df.repair_frame({"marks": marks, "boxes": boxes}, label_balls, CFG)

    def prop(self, x, y, source, size=10.0):
        return {**det("ball", x, y, None, size), "source": source}

    def test_lost_ball_is_restored_at_the_match_ball_mark_and_strays_removed(self):
        r = self.fix([mark("match ball", 500, 400)], [[100, 100, 110, 110]], self.prop(500, 400, "detector at the match-ball mark"))
        self.assertEqual((r["balls"], r["tags"]), ([[495.0, 395.0, 505.0, 405.0]], []))
        r = self.fix([mark("match ball", 500, 400, hint=True)], [], self.prop(500, 400, "interpolated mark"))
        self.assertEqual((r["balls"], r["tags"]), ([[495.0, 395.0, 505.0, 405.0]], [CFG.tag_fix_position]))

    def test_a_reviewed_box_at_the_mark_is_kept_as_it_is(self):
        mine = [497, 396, 508, 407]
        r = self.fix([mark("match ball", 500, 400)], [mine, [900, 100, 910, 110]], self.prop(500, 400, "detector at the match-ball mark"))
        self.assertEqual((r["balls"], r["tags"]), ([mine], []))
        r = self.fix([mark("match ball", 500, 400)], [mine], self.prop(500, 400, "detector at the match-ball mark"))
        self.assertEqual((r["balls"], r["actions"]), ([mine], []))             # nothing to do

    def test_an_untouched_interpolated_box_goes_back_to_the_reviewer(self):
        r = self.fix([mark("match ball", 500, 400, hint=True)], [[495, 395, 505, 405]], self.prop(500, 400, "interpolated mark"))
        self.assertEqual(r["tags"], [CFG.tag_fix_position])

    def test_ball_box_on_a_marked_lookalike_or_spare_ball_is_removed(self):
        for bucket in ("spare ball", "body/kit"):
            r = self.fix([mark(bucket, 300, 300)], [[295, 295, 306, 306], [700, 200, 710, 210]], self.prop(705, 205, "detector, on no mark"))
            self.assertEqual((r["balls"], r["tags"]), ([[700, 200, 710, 210]], []), bucket)

    def test_disagreement_without_a_match_ball_mark_is_for_a_person(self):
        r = self.fix([mark("head", 300, 300)], [], self.prop(705, 205, "detector, on no mark"))
        self.assertEqual((r["balls"], r["tags"]), ([], [CFG.tag_fix_check]))
        r = self.fix([mark("head", 300, 300)], [[100, 100, 110, 110]], self.prop(705, 205, "detector, on no mark"))
        self.assertEqual(r["tags"], [CFG.tag_fix_check])
        r = self.fix([mark("head", 300, 300)], [[100, 100, 110, 110], [600, 100, 610, 110]])
        self.assertEqual(r["tags"], [CFG.tag_fix_check])
        r = self.fix([mark("head", 300, 300)], [[100, 100, 110, 110]])          # one ball, nothing to compare: left
        self.assertEqual((r["balls"], r["tags"]), ([[100, 100, 110, 110]], []))

    def test_coinciding_or_contradicting_marks_are_left_and_tagged(self):
        balls = [[495, 395, 505, 405]]
        r = self.fix([mark("match ball", 500, 400), mark("boot/foot", 503, 401)], balls)
        self.assertEqual((r["balls"], r["tags"]), (balls, [CFG.tag_fix_ambiguous]))
        r = self.fix([mark("match ball", 500, 400), mark("match ball", 900, 400)], balls)
        self.assertEqual((r["balls"], r["tags"]), (balls, [CFG.tag_fix_ambiguous]))

    def test_plan_keeps_person_boxes_and_skips_untouched_and_duplicate_frames(self):
        f = lambda n, marks, boxes: {"name": n + ".jpg", "marks": marks, "boxes": boxes}       # noqa: E731
        doc = {"frames": [f("a", [mark("match ball", 500, 400)], [self.prop(500, 400, "tiled detection at the mark")]),
                          f("b", [mark("match ball", 500, 400)], [self.prop(500, 400, "tiled detection at the mark")]),
                          f("c", [mark("match ball", 500, 400)], [self.prop(500, 400, "tiled detection at the mark")])]}
        person = {"class": "player", "box": [0, 0, 40, 90]}
        lab = lambda n, *balls: {"name": n, "width": W, "height": H, "boxes": [person] + [{"class": "ball", "box": b} for b in balls]}  # noqa: E731
        labels = {"frames": [lab("a"), lab("b", [497, 396, 508, 407]), lab("c")]}
        log = {"a.jpg": {"id": "A", "status": "uploaded"}, "b.jpg": {"id": "B", "status": "uploaded"},
               "c.jpg": {"id": "C", "status": "duplicate"}}
        (p,) = df.repair_plan(doc, labels, log, BALL, CFG)
        self.assertEqual((p["id"], p["rewrite"], p["boxes"][0], p["boxes"][1]["box"]), ("A", True, person, [495.0, 395.0, 505.0, 405.0]))


class FixSheets(unittest.TestCase):
    """The frames repair leaves for a person, settled by answers on numbered crops."""
    def setUp(self):
        prop = lambda x, y, src: {**det("ball", x, y, None, 10.0), "source": src}                 # noqa: E731
        self.doc = {"frames": [
            {"name": "pos.jpg", "frame": 1, "marks": [mark("match ball", 500, 400, hint=True)], "boxes": [prop(500, 400, "interpolated mark")]},
            {"name": "chk.jpg", "frame": 2, "marks": [mark("head", 100, 100)], "boxes": [prop(705, 205, "detector, on no mark")]},
            {"name": "fine.jpg", "frame": 3, "marks": [mark("match ball", 500, 400)], "boxes": [prop(500, 400, "detector at the match-ball mark")]}]}
        lab = lambda n, *balls: {"name": n, "width": W, "height": H, "boxes": [{"class": "player", "box": [0, 0, 40, 90]}] + [  # noqa: E731
            {"class": "ball", "box": b} for b in balls]}
        self.labels = {"frames": [lab("pos", [495, 395, 505, 405]), lab("chk", [300, 300, 310, 310]), lab("fine", [496, 396, 506, 406])]}
        self.log = {n: {"id": n[:3].upper(), "status": "uploaded"} for n in ("pos.jpg", "chk.jpg", "fine.jpg")}
        self.cands = df.fix_candidates(self.doc, self.labels, self.log, BALL, CFG)

    def test_candidates_are_the_label_balls_plus_the_export_ball_the_labels_lack(self):
        self.assertEqual([(c["n"], c["name"], c["source"].split(":")[0]) for c in self.cands],
                         [(1, "pos.jpg", "label"), (2, "chk.jpg", "label"), (3, "chk.jpg", "export")])

    def plan(self, text):
        ans = df.parse_fix_answers(text, [c["n"] for c in self.cands], CFG)
        return {p["name"]: p for p in df.fix_plan(self.cands, ans, self.labels, BALL, CFG)}

    def test_answers_set_the_ball_label(self):
        p = self.plan("#1 match ball, #2 not a ball, #3 match ball")
        self.assertEqual((p["pos.jpg"]["rewrite"], p["pos.jpg"]["manual"]), (False, False))          # confirmed as it is
        self.assertTrue(p["chk.jpg"]["rewrite"])
        self.assertEqual([b["box"] for b in p["chk.jpg"]["boxes"] if b["class"] == "ball"], [[700.0, 200.0, 710.0, 210.0]])
        self.assertEqual(p["chk.jpg"]["boxes"][0]["class"], "player")                                 # persons kept
        p = self.plan("#2 spare ball, rest not a ball")
        self.assertEqual([b for b in p["chk.jpg"]["boxes"] if b["class"] == "ball"], [])

    def test_off_unsure_or_two_different_match_balls_go_to_a_person_with_the_label_kept(self):
        for text in ("#1 off, rest not a ball", "#1 unsure, rest not a ball"):
            p = self.plan(text)["pos.jpg"]
            self.assertEqual((p["manual"], p["rewrite"], p["tags"]), (True, False, [CFG.tag_fix_position]))
        p = self.plan("rest match ball")["chk.jpg"]                                  # two rings far apart: two balls
        self.assertEqual((p["manual"], len([b for b in p["boxes"] if b["class"] == "ball"])), (True, 1))

    def test_off_or_unsure_next_to_a_match_ball_answer_is_just_not_this_one(self):
        for other in ("off", "unsure"):
            p = self.plan(f"#1 match ball, #2 {other}, #3 match ball")["chk.jpg"]
            self.assertEqual((p["manual"], [b["box"] for b in p["boxes"] if b["class"] == "ball"]),
                             (False, [[700.0, 200.0, 710.0, 210.0]]))

    def test_two_rings_on_the_same_ball_are_one_ball_and_the_label_box_is_kept(self):
        self.cands[2]["box"] = [312.0, 301.0, 322.0, 311.0]                          # 12 px from the label's box
        p = self.plan("rest match ball")["chk.jpg"]
        self.assertEqual((p["manual"], p["rewrite"], [b["box"] for b in p["boxes"] if b["class"] == "ball"]),
                         (False, False, [[300, 300, 310, 310]]))

    def test_a_spare_ball_answer_tags_the_frame(self):
        p = self.plan("#1 match ball, #2 spare ball, #3 match ball")
        self.assertEqual((p["chk.jpg"]["tags"], p["pos.jpg"]["tags"]), ([CFG.tag_spare_ball], []))

    def test_siblings_of_a_rejected_mark_same_object_or_close_in_time(self):
        f = lambda n, t, obj, sha="s": {"name": n + ".jpg", "frame": 1, "timestamp_s": t, "source_sha256": sha,   # noqa: E731
                                        "marks": [{**mark("match ball", 500, 400), "object": obj}], "boxes": []}
        doc = {"frames": [f("rejected", 10.0, 1), f("same_object", 99.0, 1), f("near", 11.5, 2), f("far", 20.0, 3),
                          f("other_video", 10.5, 4, sha="t"), f("boxed_on_sheet", 50.0, 5), f("near_boxed", 50.5, 6)]}
        lab = lambda n, *balls: {"name": n, "width": W, "height": H, "boxes": [{"class": "ball", "box": b} for b in balls]}  # noqa: E731
        labels = {"frames": [lab(x["name"]) for x in doc["frames"][:5]] + [lab("boxed_on_sheet", [495, 395, 505, 405]), lab("near_boxed")]}
        got = df.sibling_names(doc, labels, ["rejected.jpg", "boxed_on_sheet.jpg"], BALL, CFG)
        self.assertEqual(got, ["same_object.jpg", "near.jpg"])
        log = {x["name"]: {"id": x["name"][:4], "status": "uploaded"} for x in doc["frames"]}
        cands = df.fix_candidates(doc, labels, log, BALL, CFG, names=got)
        self.assertEqual([(c["name"], c["source"]) for c in cands], [("same_object.jpg", "match-ball mark"), ("near.jpg", "match-ball mark")])

    def test_every_crop_needs_one_valid_answer(self):
        for bad in ("#1 match ball", "#1 match ball, #1 off, rest off", "#9 off, rest off", "#1 a ball, rest off"):
            with self.subTest(bad), self.assertRaises(SystemExit):
                df.parse_fix_answers(bad, [1, 2, 3], CFG)


class DuplicatePairs(unittest.TestCase):
    def setUp(self):
        lab = lambda n, *balls: {"name": n, "width": W, "height": H, "boxes": [{"class": "ball", "box": b} for b in balls]}  # noqa: E731
        self.labels = {"frames": [lab("k1_f0000001"), lab("x1_f0000002"), lab("k2_f0000001", [100, 100, 110, 110]),
                                  lab("x2_f0000002", [101, 100, 111, 110]), lab("x3_f0000003", [300, 100, 310, 110]),
                                  lab("x4_f0000004")]}
        g = lambda k, *xs: {"keep": k.upper(), "keep_name": k + ".jpg", "exclude": [x.upper() for x in xs],        # noqa: E731
                            "exclude_names": [x + ".jpg" for x in xs]}
        self.audit = {"near_duplicates": {"groups": [g("k1_f0000001", "x1_f0000002", "gone_f0000009"),
                                                     g("k2_f0000001", "x2_f0000002", "x3_f0000003", "x4_f0000004")]}}
        self.pairs = df.duplicate_pairs(self.audit, self.labels, BALL, CFG)

    def test_relations(self):
        self.assertEqual([(p["exclude"][:2], p["relation"]) for p in self.pairs],
                         [("x1", "none"), ("x2", "same"), ("x3", "moved"), ("x4", "one")])

    def test_one_sided_pairs_get_a_crop_on_each_frame_unless_the_box_was_confirmed(self):
        cands = df.pair_candidates(self.pairs, {})
        self.assertEqual([(c["name"][:2], c["id"], c["source"][:5], c["box"]) for c in cands],
                         [("k2", "K2_F0000001", "label", [100.0, 100.0, 110.0, 110.0]),
                          ("x4", "X4_F0000004", "ball ", [100.0, 100.0, 110.0, 110.0])])
        cands = df.pair_candidates(self.pairs, {"k2_f0000001.jpg": [100, 100, 110, 110]})
        self.assertEqual([c["name"][:2] for c in cands], ["x4"])


class CheckLabels(unittest.TestCase):
    def lab(self, name, *balls, annotated=True):
        return {"name": name, "annotated": annotated, "boxes": [{"class": "player", "box": [0, 0, 40, 90]}] + [
            {"class": "ball", "box": [x - 6, y - 6, x + 6, y + 6]} for x, y in balls]}

    def check(self, frames, labels, log=None):
        return df.check_labels({"frames": frames}, {"frames": labels}, log or {}, BALL, CFG)

    def frame(self, name, *marks):
        return {"name": name + ".jpg", "marks": list(marks)}

    def test_clean_labels_pass(self):
        res = self.check([self.frame("a", mark("match ball", 100, 100)), self.frame("b", mark("spare ball", 300, 300))],
                         [self.lab("a.jpg", (101, 99)), self.lab("b", (700, 200))])
        self.assertTrue(res["ok"])
        self.assertEqual((res["checked"], res["with_ball_box"]), (2, 2))

    def test_ball_box_on_a_marked_spare_ball_or_lookalike_fails(self):
        for bucket in ("spare ball", "body/kit"):
            res = self.check([self.frame("a", mark(bucket, 300, 300))], [self.lab("a", (303, 298))])
            self.assertFalse(res["ok"])
            self.assertEqual(res["ball_on_marked_object"], [f"a.jpg ({bucket})"])

    def test_a_box_confirmed_on_a_fix_sheet_may_lie_on_another_mark_but_only_that_box(self):
        frames = [self.frame("a", mark("boot/foot", 300, 300), mark("match ball", 304, 301))]
        labels = [self.lab("a", (303, 298))]
        self.assertFalse(self.check(frames, labels)["ok"])
        res = df.check_labels({"frames": frames}, {"frames": labels}, {}, BALL, CFG, {"a.jpg": [297, 292, 309, 304]})
        self.assertEqual((res["ok"], res["confirmed_on_sheet"]), (True, 1))
        res = df.check_labels({"frames": frames}, {"frames": labels}, {}, BALL, CFG, {"a.jpg": [600, 600, 612, 612]})
        self.assertFalse(res["ok"])                                             # a different box was confirmed

    def test_two_ball_boxes_fail_on_any_frame_of_the_labels(self):
        res = self.check([], [self.lab("old_frame", (10, 10), (500, 500))])
        self.assertEqual((res["ok"], res["two_ball_boxes"]), (False, ["old_frame"]))

    def test_left_out_duplicates_and_unboxed_match_balls_are_reported_not_failed(self):
        res = self.check([self.frame("gone", mark("match ball", 1, 1)), self.frame("dup", mark("head", 1, 1)),
                          self.frame("nobox", mark("match ball", 100, 100)), self.frame("raw", mark("head", 5, 5))],
                         [self.lab("nobox"), self.lab("raw", annotated=False)], {"dup.jpg": {"status": "duplicate"}})
        self.assertTrue(res["ok"])
        self.assertEqual((res["not_in_labels"], res["already_in_project"], res["match_ball_without_box"]),
                         (["gone.jpg", "raw.jpg"], ["dup.jpg"], ["nobox.jpg"]))


if __name__ == "__main__":
    unittest.main()
