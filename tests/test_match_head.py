"""Per-match appearance head (spana/identity/match_head.py): synthetic material only, no backbone, no footage."""
import dataclasses
from pathlib import Path

import numpy as np
import pytest
import yaml

from spana.config import ConfigError, load_config
from spana.identity import match_head as MH

ROOT = Path(__file__).resolve().parents[1]
HEAD_CFG = ROOT / "config" / "reid_match_head.yaml"


def small_cfg(**kw):
    mc = MH.load_head_config(HEAD_CFG)
    return dataclasses.replace(mc, min_tracks=4, pca_dim=16, out_dim=16, heads=2, steps=150, tracks_per_batch=4,
                               crops_per_track=4, pca_max_rows=5000, **kw)


def material(players=6, tracks_per_player=4, crops=12, dim=40, seed=0, nuisance=3.0, identity=1.0):
    """Same-kit players: a small identity offset, drowned by a large nuisance that changes inside every track
    (pose). Tracks of one stint (same index) are co-visible; the tracks of one player never are."""
    rng = np.random.default_rng(seed)
    ident = rng.normal(size=(players, dim)) * identity
    noise_dirs = rng.normal(size=(3, dim))
    X, track, owner = [], [], []
    for p in range(players):
        for s in range(tracks_per_player):
            x = ident[p] + rng.normal(size=(crops, 3)) @ noise_dirs * nuisance + rng.normal(size=(crops, dim)) * 0.1
            X.append(x); track += [p * tracks_per_player + s] * crops; owner += [p] * crops
    covis = [(a * tracks_per_player + s, b * tracks_per_player + s)
             for s in range(tracks_per_player) for a in range(players) for b in range(a + 1, players)]
    return MH.Material(np.concatenate(X).astype(np.float32), np.array(track), np.array(covis)), np.array(owner)


def rival_accuracy(emb, track, owner, tracks_per_player=4):
    """Query from a player's last track against the mean of his first track and of every other player's first."""
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    players = sorted(set(owner))
    ref = {p: emb[track == p * tracks_per_player].mean(0) for p in players}
    right = total = 0
    for p in players:
        for q in emb[track == p * tracks_per_player + tracks_per_player - 1]:
            s = {r: float(q @ v) for r, v in ref.items()}
            right += max(s, key=s.get) == p
            total += 1
    return right / total


def test_config_is_off_by_default_and_strict(tmp_path):
    mc = MH.load_head_config(HEAD_CFG)
    assert mc.enabled is False and mc.margin > 0
    data = yaml.safe_load(HEAD_CFG.read_text())
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump({**data, "surprise": 1}))
    with pytest.raises(ConfigError):
        MH.load_head_config(bad)
    bad.write_text(yaml.safe_dump({k: v for k, v in data.items() if k != "margin"}))
    with pytest.raises(ConfigError):
        MH.load_head_config(bad)
    bad.write_text(yaml.safe_dump({**data, "temperature": 0}))
    with pytest.raises(ConfigError):
        MH.load_head_config(bad)


def test_head_separates_same_look_players_better_than_raw_features():
    m, owner = material()
    head = MH.fit(m, small_cfg())
    raw = rival_accuracy(m.X - m.X.mean(0), m.track, owner)
    learned = rival_accuracy(head(m.X), m.track, owner)
    assert learned >= 0.95 and learned > raw + 0.2
    assert head.stats["tracks"] == 24 and head.stats["tracks_with_covisible"] == 24


def test_tracks_never_seen_together_are_not_pushed_apart():
    # one player's four tracks are never co-visible: nothing in the training says they differ
    m, owner = material()
    e = head_emb = MH.fit(m, small_cfg())(m.X)
    cent = np.stack([e[m.track == t].mean(0) for t in range(24)])
    cent /= np.linalg.norm(cent, axis=1, keepdims=True)
    same = np.mean([cent[p * 4 + a] @ cent[p * 4 + b] for p in range(6) for a in range(4) for b in range(a + 1, 4)])
    diff = np.mean([cent[a * 4] @ cent[b * 4] for a in range(6) for b in range(a + 1, 6)])
    assert same > 0.8 and same > diff + 0.5
    assert head_emb.shape == (len(m.X), 32)


def test_fail_closed_on_too_little_material():
    m, _ = material(players=2, tracks_per_player=1)
    with pytest.raises(MH.MatchHeadError):
        MH.fit(m, small_cfg())
    m, _ = material()
    with pytest.raises(MH.MatchHeadError):                      # tracks, but none seen together
        MH.fit(MH.Material(m.X, m.track, np.zeros((0, 2), np.int64)), small_cfg())
    with pytest.raises(MH.MatchHeadError):                      # every track too short to count as one player
        MH.fit(m, small_cfg(min_track_crops=50))


def test_fit_is_deterministic_and_round_trips(tmp_path):
    m, _ = material()
    a, b = MH.fit(m, small_cfg()), MH.fit(m, small_cfg())
    assert a.sha256() == b.sha256()
    assert MH.fit(m, small_cfg(seed=1)).sha256() != a.sha256()
    sha = a.save(tmp_path / "head.npz")
    c = MH.MatchHead.load(tmp_path / "head.npz")
    assert c.sha256() == sha and np.allclose(c(m.X[:5]), a(m.X[:5]))
    assert np.allclose(np.linalg.norm(a(m.X[:5]), axis=1), 1.0)


def test_join_keeps_pieces_apart():
    m, _ = material(players=3, tracks_per_player=2)
    j = MH.Material.join([m, m])
    assert len(set(j.track)) == 12 and len(j.covis) == 2 * len(m.covis)
    assert set(j.covis[len(m.covis):].ravel()) <= set(range(6, 12))


def _row(tid, box, **kw):
    r = {"track_id": tid, "box": box, "state": "ACTIVE", "source": "OBSERVED", "confirmed": True,
         "identity": "CERTAIN", "contested": False, "max_overlap_iou": 0.0}
    r.update(kw)
    return r


def test_clean_rows_and_covisible_pairs():
    cfg = load_config(ROOT / "config" / "default.yaml")
    mc = MH.load_head_config(HEAD_CFG)
    tall = [0, 0, 30, 100]
    assert MH.clean_row(_row("A", tall), cfg.reid)
    for bad in ({"identity": "UNCERTAIN"}, {"contested": True}, {"source": "PREDICTED"}, {"confirmed": False},
                {"max_overlap_iou": 0.5}, {"state": "LOST"}):
        assert not MH.clean_row(_row("A", tall, **bad), cfg.reid)
    assert not MH.clean_row(_row("A", [0, 0, 10, 20]), cfg.reid)             # too small
    doc = {"video": {"fps": 10.0}, "tracklets": [{"track_id": t} for t in "ABC"],
           "frames": [{"frame": 0, "t": 0.0, "tracks": [_row("A", tall), _row("B", tall, contested=True)]},
                      {"frame": 1, "t": 0.1, "tracks": [_row("A", tall), _row("C", tall)]},
                      {"frame": 2, "t": 0.2, "tracks": [_row("C", tall), _row("B", tall, source="PREDICTED")]}]}
    want, covis = MH.wanted(doc, mc, cfg.reid)
    assert sorted(want) == [0, 2]                                            # every 0.2 s at 10 fps
    assert [t["track_id"] for t in want[0]] == ["A"]                         # the contested row is not training material
    assert covis == {(0, 1), (0, 2)}                                         # ... but it was SEEN beside A; B/C never


def test_embedder_is_a_drop_in_and_switch_is_respected(tmp_path):
    m, _ = material()
    head = MH.fit(m, small_cfg())

    class Feats:
        mc = small_cfg()
        backbone = type("B", (), {"record": {"weights_sha256": "0" * 64}})()

        def __call__(self, crops):
            return m.X[:len(crops)]
    emb = MH.MatchHeadEmbedder(Feats(), head)
    out = emb([np.zeros((224, 112, 3), np.uint8)] * 3)
    assert out.shape == (3, 32) and emb.rec.embedding_dim == 32 and emb.rec.crop_pad == 0.0
    assert set(emb.model_id()) == {"name", "version", "sha256"} and len(emb.model_id()["sha256"]) == 64
    assert emb([]).shape == (0, 32)
    from spana import cli
    with pytest.raises(SystemExit):                                          # enabled: false in the shipped config
        cli._match_head_parts(str(HEAD_CFG))
