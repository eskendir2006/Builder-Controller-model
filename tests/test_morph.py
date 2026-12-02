import numpy as np
import pytest

from codesign.morph import (BEAM_MOTOR, BEAM_WELD, MAX_WHEELS, N_MAX, SPRING_SOFT,
                            STATIC_DIM, WHEEL, Design, mutate, overlap_depth,
                            box_verts, random_design)


def car():
    d = Design()
    d = d.add(0, 4, WHEEL, 1)
    return d.add(0, 5, WHEEL, 1)


def test_overlap_depths():
    a = ("poly", box_verts((0, 0), 0.0, 1.0, 1.0))
    b = ("poly", box_verts((1.5, 0), 0.0, 1.0, 1.0))
    c = ("poly", box_verts((2.5, 0), 0.3, 0.4, 0.4))
    assert overlap_depth(a, b) == pytest.approx(0.5)
    assert overlap_depth(a, c) == 0.0
    assert overlap_depth(("circle", (0, 0), 1.0), ("circle", (1.5, 0), 1.0)) == pytest.approx(0.5)
    assert overlap_depth(("circle", (1.5, 0), 1.0), a) == pytest.approx(0.5)
    assert overlap_depth(("circle", (3.0, 0), 1.0), a) == 0.0
    # centre inside the polygon: radius plus distance to the nearest edge
    assert overlap_depth(("circle", (0.5, 0), 0.2), a) == pytest.approx(0.7)
    # corner case: nearest feature is a vertex
    assert overlap_depth(("circle", (2.0, 2.0), 1.5), a) == pytest.approx(1.5 - 2 ** 0.5)


def test_occupied_slot_and_overlap_are_masked():
    d = Design().add(0, 4, WHEEL, 1)
    mask = d.valid_mask()
    assert not mask[0, 4].any()  # slot taken
    assert mask[0, 5, WHEEL - 1, 1]  # other bottom corner is free
    # a big wheel on the centre-bottom slot would run into the corner wheel
    assert not mask[0, 3, WHEEL - 1, 2]
    assert not mask[1].any()  # wheels have no slots
    assert not mask[2:].any()  # nodes that do not exist yet


def test_sibling_beams_at_one_joint_are_allowed():
    d = Design().add(0, 0, BEAM_WELD, 1)
    d = d.add(1, 1, BEAM_MOTOR, 0)
    assert d.can_add(1, 2, BEAM_MOTOR, 0)
    assert d.can_add(1, 0, SPRING_SOFT, 0)


def test_wheel_quota_and_part_budget():
    d = Design().add(0, 0, BEAM_WELD, 2).add(0, 1, BEAM_WELD, 2)
    d = d.add(0, 4, WHEEL, 0).add(0, 5, WHEEL, 0).add(1, 0, WHEEL, 0).add(2, 0, WHEEL, 0)
    assert sum(k == WHEEL for k in d.kind) == MAX_WHEELS
    assert not d.valid_mask()[:, :, WHEEL - 1].any()
    assert d.valid_mask()[:, :, BEAM_WELD - 1].any()
    d = d.add(0, 2, BEAM_MOTOR, 0)
    assert d.n == N_MAX and not d.valid_mask().any()


def test_illegal_add_raises():
    with pytest.raises(ValueError):
        car().add(0, 4, WHEEL, 0)


def test_key_ignores_build_order_but_not_structure():
    a = Design().add(0, 4, WHEEL, 1).add(0, 5, WHEEL, 0)
    b = Design().add(0, 5, WHEEL, 0).add(0, 4, WHEEL, 1)
    c = Design().add(0, 4, WHEEL, 0).add(0, 5, WHEEL, 1)
    assert a == b and hash(a) == hash(b)
    assert a != c


def test_features_and_tree_distance():
    d = Design().add(0, 0, BEAM_WELD, 1).add(1, 0, BEAM_MOTOR, 0).add(0, 4, WHEEL, 0)
    feats = d.static_features()
    assert feats.shape == (N_MAX, STATIC_DIM)
    assert not feats[d.n:].any()
    assert list(d.node_mask()) == [True] * 4 + [False] * 4
    assert list(d.act_mask()[:4]) == [False, False, True, True]
    dist = d.tree_dist()
    assert dist[0, 2] == 2 and dist[2, 3] == 3 and dist[1, 3] == 2
    assert (dist == dist.T).all() and not dist[4:].any()
    assert d.descriptor() == (3, 1, 1, 0)


def test_random_designs_and_mutations_are_legal():
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(60):
        d = random_design(rng)
        assert 2 <= d.n <= N_MAX and d.n_actuators() > 0
        assert Design.from_nodes(d.nodes()) == d
        m = mutate(d, rng)
        assert Design.from_nodes(m.nodes()) == m
        seen.add(d)
    assert len(seen) > 40


def test_pickle_roundtrip():
    import pickle
    d = car()
    d.valid_mask()
    assert pickle.loads(pickle.dumps(d)) == d
