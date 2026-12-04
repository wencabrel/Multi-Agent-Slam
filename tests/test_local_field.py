import numpy as np

from core.consensus.central_field import optimise_fields
from core.consensus.drift_field import apply_field
from core.consensus.riemannian_admm import Edge
from core.consensus.trajectory_pgo import relative


def _path(n=60, step=10.0):
    """an L-shaped drive: 30 keyframes east, then 30 north (keyframes 10 m apart)"""
    p = np.zeros((n, 3))
    for k in range(1, n):
        th = 0.0 if k <= n // 2 else np.pi / 2
        p[k, :2] = p[k - 1, :2] + step * np.array([np.cos(th), np.sin(th)])
        p[k, 2] = th
    return p


def test_local_field_is_independent_of_where_the_origin_is():
    x0 = _path()
    knots = np.array([0, 20, 40, 59])
    c = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, np.radians(0.3)], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])          # a 0.3 deg heading correction at one knot
    for shift in (0.0, 300.0):
        x = x0.copy(); x[:, 0] += shift
        world = apply_field(x, knots, c, local=False)
        loc = apply_field(x, knots, c, local=True)
        # how much the correction moves keyframe positions
        mw = np.linalg.norm(world[:, :2] - x[:, :2], axis=1).max()
        ml = np.linalg.norm(loc[:, :2] - x[:, :2], axis=1).max()
        if shift == 0.0:
            mw0, ml0 = mw, ml
    assert ml == ml0 == 0.0                                                     # local: heading only, positions untouched wherever the origin is
    assert mw > 1.4 and mw > 2 * mw0                                            # world form: grows with the distance from the origin (1.05 m unshifted, 2.6 m shifted 300 m)


def test_fusion_does_not_bend_a_session_far_from_the_origin():
    """two sessions that agree except for a 1 m lateral offset of session B, placed 300 m from the origin: the local field must move B by ~1 m and keep its odometry (relative steps) intact"""
    a = _path(); a[:, 0] += 300.0
    b = a.copy(); b[:, 1] += 1.0
    odo = [[(k, k + 1, relative(p[k], p[k + 1]), 0.141, np.radians(0.578)) for k in range(len(p) - 1)] for p in (a, b)]
    inter = [Edge(0, k, 1, k, relative(a[k], a[k]), 1.39, np.radians(0.91)) for k in range(0, len(a), 2)]  # B node k should sit exactly on A node k
    for local in (False, True):
        F = optimise_fields([a.copy(), b.copy()], odo, inter, 10, local_field=local)
        step_change = max(np.abs(relative(F[1][k], F[1][k + 1]) - relative(b[k], b[k + 1]))[:2].max() for k in range(len(b) - 1))
        resid = np.linalg.norm(F[1][:, :2] - F[0][:, :2], axis=1).mean()
        if local:
            assert resid < 0.3, resid                                           # B moved onto A
            assert step_change < 0.05, step_change                              # without bending B's own geometry
