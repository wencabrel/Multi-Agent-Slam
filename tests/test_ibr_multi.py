import numpy as np

from core.rendering.ibr_multi import choose_sources, ground_plane, regularise_depth

K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])


def _road(h=1.5, tilt=0.0):
    """depth image of a flat road h metres under a forward camera (y down): z = h / (n . ray)"""
    vs, us = np.mgrid[0:480, 0:640]
    n = np.array([0.0, np.cos(tilt), np.sin(tilt)])
    ndr = n[0] * (us - 320) / 500 + n[1] * (vs - 240) / 500 + n[2]
    with np.errstate(divide="ignore"):
        z = np.where(ndr > 0.03, h / ndr, 1e3)
    return z.astype(np.float32), n


def test_ground_plane_is_recovered_with_noise_and_holes():
    z, n = _road(1.5, 0.05)
    rng = np.random.default_rng(0)
    d = z * (1 + 0.01 * rng.standard_normal(z.shape)).astype(np.float32)
    valid = rng.random(z.shape) > 0.4
    got = ground_plane(d, valid, K, np.ones((480, 640), bool))
    assert got is not None
    assert abs(got[1] - 1.5) < 0.05 and np.degrees(np.arccos(np.clip(got[0] @ n, -1, 1))) < 1.0


def test_regularised_depth_fills_the_road_and_keeps_objects():
    z, n = _road(1.5)
    valid = np.ones_like(z, bool)
    d = z.copy()
    d[300:400, 100:200] = 3.0  # a pole / car standing on the road: much nearer than the plane
    valid[350:450, 400:500] = False  # holes in the flow depth on the road
    out, v = regularise_depth(d, valid, (n, 1.5, 1000), K, np.ones((480, 640), bool))
    assert np.allclose(
        out[350:450, 400:500][z[350:450, 400:500] < 50],
        z[350:450, 400:500][z[350:450, 400:500] < 50],
        rtol=1e-3,
    )
    assert v[350:450, 400:500].mean() > 0.9
    assert (out[300:400, 100:200] == 3.0).mean() > 0.9


def test_choose_sources_spreads_cameras_and_respects_heading():
    cams = []
    for k in range(40):
        c = np.eye(4)
        c[:3, 3] = [0, 0, 0.4 * k]
        cams.append(c)
    back = np.eye(4)
    back[:3, :3] = np.diag([-1, 1, -1])  # opposite heading
    back[:3, 3] = [0, 0, 6.0]
    cams.append(back)
    tgt = np.eye(4)
    tgt[:3, 3] = [0.3, 0, 6.0]
    got = choose_sources(cams, tgt, max_dist=4.0, n_src=4, min_spacing=1.0)
    assert len(got) == 4 and 40 not in got
    pos = np.array([cams[i][2, 3] for i in got])
    assert np.all(np.diff(np.sort(pos)) >= 0.99)


def test_refine_depth_corrects_a_wrong_prior_from_sources_only():
    import cv2
    import torch

    from core.rendering.ibr_multi import refine_depth

    def cam(yaw, t):
        c = np.eye(4)
        c[:3, :3] = cv2.Rodrigues(np.array([0, np.radians(yaw), 0.0]))[0]
        c[:3, 3] = t
        return c

    def view(tex, cam_src, cam_t, plane_z=6.0):
        gx, gy = np.meshgrid(np.arange(640, dtype=np.float64), np.arange(480, dtype=np.float64))
        rays = (
            np.stack([(gx - 320) / 500, (gy - 240) / 500, np.ones_like(gx)], -1) @ cam_t[:3, :3].T
        )
        s = (plane_z - cam_t[2, 3]) / rays[..., 2]
        P = cam_t[:3, 3] + rays * s[..., None]
        pc = (P - cam_src[:3, 3]) @ cam_src[:3, :3]
        return cv2.remap(
            tex,
            (500 * pc[..., 0] / pc[..., 2] + 320).astype(np.float32),
            (500 * pc[..., 1] / pc[..., 2] + 240).astype(np.float32),
            cv2.INTER_LINEAR,
        )

    rng = np.random.default_rng(0)
    tex = cv2.GaussianBlur((rng.random((480, 640, 3)) * 255).astype(np.uint8), (0, 0), 1.5)
    ref = cam(0, [0, 0, 0])
    cams = [cam(0, [-0.4, 0, 0]), cam(0, [0.4, 0, 0.2]), cam(0, [0.0, 0.3, -0.3])]
    imgs = torch.stack(
        [
            torch.from_numpy(np.ascontiguousarray(view(tex, ref, c)[..., ::-1]))
            .permute(2, 0, 1)
            .float()
            .cuda()
            / 255
            for c in cams
        ]
    )
    target = cam(0, [0.1, 0.0, 0.0])
    true = 6.0 - target[2, 3]
    prior = torch.full((480, 640), true * 1.15, device="cuda")  # 15 % too far
    got = refine_depth(prior, target, cams, imgs, K, None, rel_range=0.3, n_cand=31)
    inner = got[100:380, 100:540]
    assert float((inner - true).abs().median()) < 0.3 * float((prior[0, 0] - true))


def test_ground_fill_puts_holes_on_the_road_plane_and_leaves_the_sky():
    import torch

    from core.rendering.ibr_multi import ground_fill_depth

    K_ = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
    D = torch.full((480, 640), 200.0, device="cuda")  # nothing has depth: all far
    plane = (np.array([0.0, 1.0, 0.0]), 1.5)  # road 1.5 m below a forward camera (y down)
    cam = np.eye(4)
    tgt = np.eye(4)
    tgt[0, 3] = (
        0.3  # target 0.3 m to the side: same plane equation (the plane is parallel to the motion)
    )
    out = ground_fill_depth(D, plane, cam, tgt, K_).cpu().numpy()
    v = np.arange(480)[:, None] * np.ones((1, 640))
    dz = (v - 240) / 500.0
    road = (dz > 0.06) & (1.5 / np.maximum(dz, 1e-6) < 55) & (1.5 / np.maximum(dz, 1e-6) > 1.6)
    assert np.allclose(out[road], (1.5 / dz)[road], rtol=1e-3)
    assert (out[:230] == 200.0).all()  # above the horizon: sky stays far


def test_session_plane_ignores_garbage_per_frame_fits():
    from core.rendering.ibr_multi import session_plane

    rng = np.random.default_rng(0)
    good = [
        (
            np.array([0.0, 1.0, 0.0]) + 0.03 * rng.standard_normal(3),
            1.4 + 0.2 * rng.standard_normal(),
            2000,
        )
        for _ in range(30)
    ]
    bad = [(np.array([-0.05, 0.96, -0.28]), -0.8, 1700)] * 12 + [
        (np.array([0.1, 0.95, 0.3]), 2.9, 1500)
    ] * 6  # negative height, tilted, too high
    n, h, used = session_plane(bad + good)
    assert abs(h - 1.4) < 0.15 and abs(n[1]) > 0.99 and used >= 25
    assert session_plane(bad) is None


def test_merge_depths_fills_occlusions_and_prefers_the_longer_baseline():
    from core.rendering.ibr_multi import merge_depths

    a = np.full((20, 20), 10.0, np.float32)
    b = np.full((20, 20), 10.0, np.float32)
    va = np.ones((20, 20), bool)
    vb = np.ones((20, 20), bool)
    va[:, :5] = False  # hidden from partner A
    vb[:, 15:] = False  # hidden from partner B
    b[10:, 5:10] = 14.0  # the two partners disagree here: the longer baseline (B) wins
    d, v = merge_depths([a, b], [va, vb], [0.5, 1.5])
    assert v.all()
    assert np.allclose(d[:, :5], 10.0) and np.allclose(d[:, 15:], 10.0)
    assert np.allclose(d[10:, 5:10], 14.0)
