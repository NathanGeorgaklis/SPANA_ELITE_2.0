"""tools/demo_layers_render.py: lookups and drawing on synthetic documents (no footage)."""
import numpy as np

from tools.demo_layers_render import BallLookup, DemoRenderer, TeamLookup, load_style, output_size

STYLE = "config/demo_layers_render.yaml"


def _tracks(n=20):
    frames = []
    for f in range(n):
        frames.append({"frame": f, "t": f / 10.0, "tracks": [
            {"track_id": "T000001", "source": "OBSERVED", "box": [100, 100, 200, 300]},
            {"track_id": "T000002", "source": "PREDICTED", "box": [400, 100, 500, 300]}]})
    return {"video": {"fps": 10.0, "height": 1080, "width": 1920, "path": "/x/clipA.mp4"}, "frames": frames}


def _teams():
    return {"model": {"status": "FITTED"}, "tracks": [
        {"clip": "clipA", "track_id": "T000001", "segments": [{"frame": 5, "frame_end": 9, "label": "TEAM_A"}]}]}


def _path(n=20):
    rows = []
    for f in range(n):
        if f < 8 or f > 12:
            rows.append({"frame": f, "state": "SEEN", "reason": "CONFIDENT_STRETCH", "center": [300 + f, 500],
                         "diameter": 20.0, "stretch": "S1" if f < 8 else "S2"})
        else:
            rows.append({"frame": f, "state": "UNKNOWN", "reason": "GAP", "center": None, "diameter": None,
                         "stretch": None})
    return {"frames": rows, "gaps": [{"from": {"frame": 7}, "to": {"frame": 13}, "kind": "OPEN"}]}


def _target(n=20):
    rows = [{"frame": f, "state": "TARGET", "reason": "TRACK_OBSERVED", "box": [100, 100, 200, 300],
             "track_id": "T000001"} for f in range(3, 10)]
    rows += [{"frame": f, "state": "LOST", "reason": "TRACK_ENDED", "box": None, "track_id": "T000001"}
             for f in range(10, n)]
    return {"frames": rows}


def test_team_lookup_fails_closed_outside_segments():
    t = TeamLookup(_teams(), "clipA")
    assert t.label("T000001", 5) == "TEAM_A" and t.label("T000001", 9) == "TEAM_A"
    assert t.label("T000001", 4) == "UNKNOWN" and t.label("T000001", 10) == "UNKNOWN"
    assert t.label("T000099", 6) == "UNKNOWN"


def test_ball_gap_and_trail_stay_inside_one_stretch():
    b = BallLookup(_path(), trail_frames=8, max_step=2)
    assert b.gap_kind(10) == "OPEN" and b.gap_kind(7) is None and b.gap_kind(13) is None
    assert b.trail(10) == []                              # no position claimed on an UNKNOWN frame
    tr = b.trail(14)                                       # only S2 frames 13-14, never back across the gap
    assert tr == [[(313, 500), (314, 500)]]


def test_draw_produces_frames_with_every_layer_and_without():
    style = load_style(STYLE)
    w, h = output_size(1920, 1080, style["output_height"])
    img = np.zeros((1080, 1920, 3), np.uint8)
    full = DemoRenderer(_tracks(), style, w, h, _teams(), _target(), _path(), "t")
    bare = DemoRenderer(_tracks(), style, w, h)
    for f in (0, 5, 10, 15):
        a, b = full.draw(img, f), bare.draw(img, f)
        assert a.shape == (h, w, 3) and b.shape == (h, w, 3)
        assert a.any() and not np.array_equal(a, b)


def test_role_labels_have_their_own_colour_and_legend_entry():
    from tools.demo_layers_render import TEAM_TAG
    style = load_style(STYLE)
    cols = style["colours_bgr"]
    roles = ("GK_A", "GK_B", "REFEREE_OTHER")
    assert all(r in cols and r in TEAM_TAG for r in roles)
    assert len({cols[k] for k in ("TEAM_A", "TEAM_B", "UNKNOWN_TEAM") + roles}) == 6


def test_keeper_slot_is_boxed_on_held_frames_only():
    """A keeper slot (spana.keepers) draws its GK box on every HELD frame of this clip, nothing on UNCERTAIN /
    OFF_SCREEN frames, and a slot without a team is drawn as a keeper without a team."""
    from tools.demo_layers_render import KeeperLookup
    keepers = {"slots": [{"slot": "S1", "timeline": [
        {"piece": "clipA", "frame": 0, "frame_end": 4, "state": "OFF_SCREEN", "track_id": None},
        {"piece": "clipA", "frame": 5, "frame_end": 9, "state": "HELD", "track_id": "T000001"},
        {"piece": "clipA", "frame": 10, "frame_end": 19, "state": "UNCERTAIN", "track_id": None},
        {"piece": "other", "frame": 0, "frame_end": 19, "state": "HELD", "track_id": "T000001"}]}]}
    k = KeeperLookup(keepers, None, "clipA")
    assert k.held(4) == {} and k.held(5) == {"T000001": None} and k.held(9) == {"T000001": None} and k.held(10) == {}
    style = load_style(STYLE)
    w, h = output_size(1920, 1080, style["output_height"])
    img = np.zeros((1080, 1920, 3), np.uint8)
    with_k = DemoRenderer(_tracks(), style, w, h, keepers_doc=keepers)
    assert [x[1] for x in with_k._keeper_lines(2) + with_k._keeper_lines(6) + with_k._keeper_lines(12)] == \
        ["OFF_SCREEN", "HELD", "UNCERTAIN"]
    assert not np.array_equal(with_k.draw(img, 6), DemoRenderer(_tracks(), style, w, h).draw(img, 6))
