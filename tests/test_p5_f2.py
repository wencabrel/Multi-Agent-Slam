"""F2 trajectory-consistent verification: pose algebra on an analytically exact scene."""

import importlib.util
from pathlib import Path

import numpy as np

_s = importlib.util.spec_from_file_location(
    "f2", Path(__file__).resolve().parents[1] / "experiments/prototypes/p5_snail/f2_verify.py"
)
f2 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(f2)


def _scene():
    """Query session drives +x along y=0; database drives -x along y=3 (opposite lane), both every
    10 m, each odometry expressed relative to its own first keyframe."""
    n = 12
    qx = np.arange(n) * 10.0
    dx = qx[::-1] + 2.0  # database keyframes offset 2 m along the road
    q_world = np.c_[qx, np.zeros(n)], np.zeros(n)
    d_world = np.c_[dx, np.full(n, 3.0)], np.full(n, np.pi)

    def rel(xy, yaw):
        R = f2.rot(-yaw[0])
        return dict(xy=(xy - xy[0]) @ R.T, yaw=yaw - yaw[0])

    oq, od = rel(*q_world), rel(*d_world)
    # exact registered transform for every pair: x_d_local = R(theta) x_q_local + s
    nq = nd = n
    rot_deg = np.zeros((nq, nd))
    shift = np.zeros((nq, nd, 2))
    for a in range(nq):
        for b in range(nd):
            th = d_world[1][b] - q_world[1][a]
            th = -th  # map q-local -> world (R(yaw_q)) then world -> d-local (R(-yaw_d))
            th_rel = q_world[1][a] - d_world[1][b]
            rot_deg[a, b] = np.degrees(th_rel) % 360
            shift[a, b] = f2.rot(-d_world[1][b]) @ (q_world[0][a] - d_world[0][b])
    return oq, od, rot_deg, shift


def test_true_match_keeps_full_score_and_decoy_is_rejected():
    oq, od, rot_deg, shift = _scene()
    n = len(oq["xy"])
    score = np.full((n, n), 0.3)
    true_c = {q: n - 1 - q for q in range(n)}  # nearest opposite keyframe
    for q, c in true_c.items():
        score[q, c] = 0.6
    q = 8
    decoy = 2  # a look-alike far away with a high score but geometry from another place
    score[q, decoy] = 0.9
    rot_deg_dec = rot_deg.copy()
    rot_deg_dec[q, decoy] = (rot_deg[q, decoy] + 90) % 360  # inconsistent transform
    # Registration of NON-overlapping places returns arbitrary transforms (not their true relative
    # pose); only genuinely overlapping pairs (|index offset| <= 1 around the true match) carry
    # the true transform. That arbitrariness is what F2 exploits.
    g = np.random.default_rng(0)
    shift = shift.copy()
    for a in range(n):
        for b in range(n):
            if abs(b - true_c[a]) > 1:
                rot_deg_dec[a, b] = g.uniform(0, 360)
                shift[a, b] = g.uniform(-20, 20, 2)
    rot_deg_dec[q, decoy] = (rot_deg[q, decoy] + 90) % 360
    out = f2.f2_scores(score, rot_deg_dec, shift, oq, od, topk=n, w=6)
    assert np.isclose(out[q, true_c[q]], 0.6)  # every term consistent -> full mean
    assert out[q, decoy] < out[q, true_c[q]]  # the decoy loses its sequence support
    assert np.argmax(out[q]) == true_c[q]


def _arbitrary(oq, od, rot_deg, shift, true_c, seed=0):
    """Non-overlapping registrations return arbitrary transforms (see the F2 test)."""
    g = np.random.default_rng(seed)
    rot_deg, shift = rot_deg.copy(), shift.copy()
    n = len(oq["xy"])
    for a in range(n):
        for b in range(n):
            if abs(b - true_c[a]) > 1:
                rot_deg[a, b] = g.uniform(0, 360)
                shift[a, b] = g.uniform(-20, 20, 2)
    return rot_deg, shift


def test_f8_matches_f2_on_exact_scene_and_rejects_decoy():
    oq, od, rot_deg, shift = _scene()
    n = len(oq["xy"])
    true_c = {q: n - 1 - q for q in range(n)}
    score = np.full((n, n), 0.3)
    for q, c in true_c.items():
        score[q, c] = 0.6
    rot_deg, shift = _arbitrary(oq, od, rot_deg, shift, true_c)
    q, decoy = 8, 2
    score[q, decoy] = 0.9
    out = f2.f8_scores(score, rot_deg, shift, oq, od, tol_m=5.0, topk=n, w=3, step=3)
    assert np.isclose(out[q, true_c[q]], 0.6)
    assert np.argmax(out[q]) == true_c[q]


def test_f8_absorbs_anchor_rotation_error_that_breaks_f6():
    """A 3 deg error in the anchor's registered rotation moves a 60 m-away prediction by ~3 m with
    lever arm; with a 1.5 m tolerance F6 rejects the true terms, F8's per-hop delta recovers them."""
    oq, od, rot_deg, shift = _scene()
    n = len(oq["xy"])
    true_c = {q: n - 1 - q for q in range(n)}
    score = np.full((n, n), 0.3)
    for q, c in true_c.items():
        score[q, c] = 0.6
    rot_deg, shift = _arbitrary(oq, od, rot_deg, shift, true_c)
    q = 9
    for c in range(true_c[q] - 1, true_c[q] + 2):  # every overlapping candidate carries the error
        if 0 <= c < n:
            rot_deg[q, c] = (rot_deg[q, c] + 3.0) % 360
    saved = f2.TOL_M
    try:
        f2.TOL_M = 1.5
        f6 = f2.f2_scores(score, rot_deg, shift, oq, od, topk=n, w=3, step=3)
    finally:
        f2.TOL_M = saved
    f8 = f2.f8_scores(score, rot_deg, shift, oq, od, tol_m=1.5, topk=n, w=3, step=3)
    assert f8[q, true_c[q]] > f6[q].max()
    assert np.isclose(f8[q, true_c[q]], 0.6)


def test_f9_symmetric_uses_future_terms_and_rejects_decoy():
    """At the start of the query session no past terms exist; F9 verifies with future terms."""
    oq, od, rot_deg, shift = _scene()
    n = len(oq["xy"])
    true_c = {q: n - 1 - q for q in range(n)}
    score = np.full((n, n), 0.3)
    for q, c in true_c.items():
        score[q, c] = 0.6
    rot_deg, shift = _arbitrary(oq, od, rot_deg, shift, true_c)
    q, decoy = 1, 4
    score[q, decoy] = 0.9
    f9 = f2.f2_scores(score, rot_deg, shift, oq, od, topk=n, w=3, step=3, symmetric=True)
    assert np.isclose(f9[q, true_c[q]], 0.6)  # anchor + both future terms verified
    assert np.argmax(f9[q]) == true_c[q]
    # with an inconsistent future term the true match's mean drops: future terms are really used
    rot_deg[q + 3, true_c[q + 3]] = (rot_deg[q + 3, true_c[q + 3]] + 90) % 360
    for c in (true_c[q + 3] - 1, true_c[q + 3] + 1):
        rot_deg[q + 3, c] = (rot_deg[q + 3, c] + 90) % 360
    f9b = f2.f2_scores(score, rot_deg, shift, oq, od, topk=n, w=3, step=3, symmetric=True)
    assert f9b[q, true_c[q]] < f9[q, true_c[q]]


def test_f11_common_delta_absorbs_anchor_rotation_error_and_rejects_decoy():
    oq, od, rot_deg, shift = _scene()
    n = len(oq["xy"])
    true_c = {q: n - 1 - q for q in range(n)}
    score = np.full((n, n), 0.3)
    for q, c in true_c.items():
        score[q, c] = 0.6
    rot_deg, shift = _arbitrary(oq, od, rot_deg, shift, true_c)
    q, decoy = 6, 1
    score[q, decoy] = 0.9
    for c in range(true_c[q] - 1, true_c[q] + 2):
        rot_deg[q, c] = (rot_deg[q, c] + 3.0) % 360
    saved = f2.TOL_M
    try:
        f2.TOL_M = 1.5
        f9 = f2.f2_scores(score, rot_deg, shift, oq, od, topk=n, w=2, step=3, symmetric=True)
        f11 = f2.f2_scores(
            score, rot_deg, shift, oq, od, topk=n, w=2, step=3, symmetric=True, delta=True
        )
    finally:
        f2.TOL_M = saved
    assert f11[q, true_c[q]] > f9[q, true_c[q]]
    assert np.argmax(f11[q]) == true_c[q]


def _f12_scene(seed=0):
    oq, od, rot_deg, shift = _scene()
    n = len(oq["xy"])
    true_c = {q: n - 1 - q for q in range(n)}
    g = np.random.default_rng(seed)
    score = g.uniform(0.1, 0.4, (n, n))
    for q, c in true_c.items():
        score[q, c] = 0.6
    rot_deg, shift = _arbitrary(oq, od, rot_deg, shift, true_c, seed)
    return oq, od, rot_deg, shift, score, true_c


def test_f12_pool0_equals_f11():
    oq, od, rot_deg, shift, score, _ = _f12_scene(seed=3)
    for topk in (3, 12):
        f11 = f2.f2_scores(
            score, rot_deg, shift, oq, od, topk=topk, w=2, step=3, symmetric=True, delta=True
        )
        f12 = f2.f12_scores(score, rot_deg, shift, oq, od, pool=0, topk=topk, w=2, step=3)
        assert np.allclose(f11, f12)


def test_f12_pool_recovers_query_whose_shortlist_misses_the_true_place():
    oq, od, rot_deg, shift, score, true_c = _f12_scene(seed=1)
    n = len(oq["xy"])
    q = 6
    for c in range(true_c[q] - 1, true_c[q] + 2):  # true place drops out of q's top-3 shortlist
        score[q, c] = 0.05
    f11 = f2.f2_scores(score, rot_deg, shift, oq, od, topk=3, w=2, step=3, symmetric=True, delta=True)
    f12 = f2.f12_scores(score, rot_deg, shift, oq, od, pool=1, topk=3, w=2, step=3)
    assert np.argmax(f11[q]) != true_c[q]
    assert np.argmax(f12[q]) == true_c[q]  # neighbour q+-1's correct anchor, transported to q


def test_f15_local_association_ignores_loop_seam_in_drifted_odometry():
    oq, od, rot_deg, shift, score, true_c = _f12_scene(seed=4)
    n = len(oq["xy"])
    od = dict(xy=od["xy"].copy(), yaw=od["yaw"].copy())
    od["xy"][0] = od["xy"][n - 1] + 0.5  # drifted loop: start coincides with end in odometry frame
    glob = f2.f12_scores(score, rot_deg, shift, oq, od, pool=1, topk=3, w=2, step=3)
    loc = f2.f12_scores(score, rot_deg, shift, oq, od, pool=1, topk=3, w=2, step=3, local=True)
    assert np.argmax(glob[0]) == 0  # bug reproduced: global nearest snaps across the seam
    for q in range(0, 3):  # true places near the database's end (n-1-q)
        assert np.argmax(loc[q]) == true_c[q]
