"""core.rendering.ibr.render_view: a held-out view of a synthetic textured scene (a plane wall and a nearer box face) is rendered from its neighbours only, accurately (GPU test)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def _scene(N=5, H=120, W=160):
    return _scene_k(np.array([[140.0, 0, 80.0], [0, 140.0, 60.0], [0, 0, 1.0]]), H, W, N)


def _scene_k(K, H, W, N=5):
    """camera i at x = 0.4 i looking along +z; the world is a textured wall at z = 12 plus a textured box face at z = 6 covering x in [-1, 1.5], y in [-1, 1]; images are rendered by ray casting."""
    rng = np.random.default_rng(0)
    tex1 = torch.tensor(rng.random((1, 3, 48, 48)), dtype=torch.float32, device="cuda")
    tex1 = torch.nn.functional.interpolate(
        tex1, scale_factor=4, mode="bicubic", align_corners=False
    ).clamp(0, 1)
    tex2 = torch.tensor(rng.random((1, 3, 24, 24)), dtype=torch.float32, device="cuda")
    tex2 = torch.nn.functional.interpolate(
        tex2, scale_factor=6, mode="bicubic", align_corners=False
    ).clamp(0, 1)
    vs, us = torch.meshgrid(
        torch.arange(H, device="cuda").float(),
        torch.arange(W, device="cuda").float(),
        indexing="ij",
    )
    ray = torch.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], torch.ones_like(us)], -1)
    poses, imgs = [], []
    for n in range(N):
        T = np.eye(4)
        T[0, 3] = 0.4 * n
        o = torch.tensor(T[:3, 3], dtype=torch.float32, device="cuda")
        Pw = o + ray * 12.0  # wall hit
        Pb = o + ray * 6.0  # box-face hit (if inside the face)
        inbox = (Pb[..., 0] > -1.0) & (Pb[..., 0] < 1.5) & (Pb[..., 1] > -1.0) & (Pb[..., 1] < 1.0)
        cw = torch.nn.functional.grid_sample(
            tex1, torch.stack([Pw[..., 0] / 8.0, Pw[..., 1] / 6.0], -1)[None], align_corners=True
        )[0]
        cb = torch.nn.functional.grid_sample(
            tex2,
            torch.stack([(Pb[..., 0] - 0.25) / 1.25, Pb[..., 1]], -1)[None],
            align_corners=True,
        )[0]
        imgs.append(torch.where(inbox[None], cb, cw))
        poses.append(T)
    return K, poses, torch.stack(imgs)


def test_held_out_view_is_rendered_accurately_from_its_neighbours():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    from core.rendering.ibr import render_view

    K, poses, imgs = _scene()
    t = 2  # the middle view is held out
    src = [0, 1, 3, 4]
    img, depth = render_view(
        poses[t],
        [poses[s] for s in src],
        imgs[src],
        K,
        d_min=2.0,
        d_max=60.0,
        n_planes=128,
        win=3,
        return_depth=True,
    )
    gt = imgs[t]
    e = ((img - gt) ** 2).mean(0).cpu().numpy()
    inner = np.zeros(e.shape, bool)
    inner[6:-6, 6:-6] = True  # image borders: the sources do not see them
    box = np.zeros(e.shape, bool)
    box[37:84, 38:97] = True  # the box face in the target view
    near_edge = np.zeros(e.shape, bool)
    near_edge[33:88, 34:101] = True
    near_edge[41:80, 42:93] = False  # a 4 px band around the box outline (occlusion boundary)
    away = inner & ~near_edge
    assert (
        -10 * np.log10(e[away].mean()) > 35.0
    )  # measured 40 dB: the method is exact away from depth discontinuities
    assert (
        -10 * np.log10(e[inner].mean()) > 25.0
    )  # measured 27.6 dB overall; the loss is at the outline (resampling + depth error there)
    d = depth.cpu().numpy()
    assert (
        abs(np.median(d[45:75, 50:85]) - 6.0) < 0.3
        and abs(np.median(d[5:25, 120:150]) - 12.0) < 0.5
    )


def _analytic_flows(poses, K, a, b, H, W):
    """exact flow a -> b and b -> a of the synthetic scene (wall z = 12, box face z = 6 over x in [-1, 1.5], y in [-1, 1]); the cameras only translate along x."""
    vs, us = np.mgrid[0:H, 0:W].astype(np.float64)
    ray = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones_like(us)], -1)

    def flow(src, dst):
        o_s, o_d = poses[src][:3, 3], poses[dst][:3, 3]
        Pb = o_s + ray * 6.0
        inbox = (Pb[..., 0] > -1.0) & (Pb[..., 0] < 1.5) & (Pb[..., 1] > -1.0) & (Pb[..., 1] < 1.0)
        P = np.where(inbox[..., None], Pb, o_s + ray * 12.0)
        Q = P - o_d
        u = K[0, 0] * Q[..., 0] / Q[..., 2] + K[0, 2]
        v = K[1, 1] * Q[..., 1] / Q[..., 2] + K[1, 2]
        return np.stack([u - us, v - vs], -1).astype(np.float32)

    return flow(a, b), flow(b, a)


def _truth(H, W, K):
    vs, us = np.mgrid[0:H, 0:W]
    x = (us - K[0, 2]) / K[0, 0] * 6 + 0.8
    y = (vs - K[1, 2]) / K[1, 1] * 6
    box = (x > -1) & (x < 1.5) & (y > -1) & (y < 1)
    return box, np.where(box, 6.0, 12.0)


def test_triangulation_with_exact_flow_recovers_both_surfaces_and_renders_them():
    """validates the triangulation and the pose conventions independently of the flow estimator."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    import cv2

    from core.rendering.flow_depth import triangulated_depth
    from core.rendering.ibr import blend_at_depth

    K = np.array([[280.0, 0, 160.0], [0, 280.0, 120.0], [0, 0, 1.0]])
    _, poses, imgs = _scene_k(K, 240, 320)
    t, a, b = 2, 1, 3
    gray = lambda x: (x.mean(0).cpu().numpy() * 255).astype(np.uint8)
    d = triangulated_depth(
        poses[t],
        poses[a],
        poses[b],
        gray(imgs[a]),
        gray(imgs[b]),
        K,
        flows=_analytic_flows(poses, K, a, b, 240, 320),
    )
    box, true = _truth(240, 320, K)
    core = np.zeros(true.shape, bool)
    core[20:-20, 20:-20] = True
    # the midpoint approximation (flow taken at the target position) is exact except in a band around a depth discontinuity of about half the local motion: measured 100 % of both
    # surfaces within 15 % outside +-20 px of the outline (the box moves 37 px), 95 % / 77 % when only 7 px are excluded
    edge = cv2.dilate(box.astype(np.uint8), np.ones((41, 41))) - cv2.erode(
        box.astype(np.uint8), np.ones((41, 41))
    )
    away = core & (edge == 0)
    within = np.abs(d - true) < 0.15 * true
    assert within[away & box].mean() > 0.97 and within[away & ~box].mean() > 0.97, (
        within[away & box].mean(),
        within[away & ~box].mean(),
    )
    img = blend_at_depth(
        torch.tensor(d, device="cuda"), poses[t], [poses[a], poses[b]], imgs[[a, b]], K
    )
    e = ((img - imgs[t]) ** 2).mean(0).cpu().numpy()
    assert -10 * np.log10(e[away].mean()) > 28.0


def test_estimated_flow_recovers_the_far_surface():
    """DIS flow loses the large motion of the smooth synthetic near surface (measured: 0 % of the box), but must get the wall right (measured 97.9 % within 15 %, 31 dB)."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    import cv2

    from core.rendering.flow_depth import triangulated_depth
    from core.rendering.ibr import blend_at_depth

    K = np.array([[280.0, 0, 160.0], [0, 280.0, 120.0], [0, 0, 1.0]])
    _, poses, imgs = _scene_k(K, 240, 320)
    t, a, b = 2, 1, 3
    gray = lambda x: (x.mean(0).cpu().numpy() * 255).astype(np.uint8)
    d = triangulated_depth(poses[t], poses[a], poses[b], gray(imgs[a]), gray(imgs[b]), K)
    box, true = _truth(240, 320, K)
    core = np.zeros(true.shape, bool)
    core[20:-20, 20:-20] = True
    edge = cv2.dilate(box.astype(np.uint8), np.ones((15, 15))) - cv2.erode(
        box.astype(np.uint8), np.ones((15, 15))
    )
    wall = core & ~box & (edge == 0)
    assert (np.abs(d - true) < 0.15 * true)[wall].mean() > 0.95
    img = blend_at_depth(
        torch.tensor(d, device="cuda"), poses[t], [poses[a], poses[b]], imgs[[a, b]], K
    )
    e = ((img - imgs[t]) ** 2).mean(0).cpu().numpy()
    assert -10 * np.log10(e[wall].mean()) > 28.0


def _cast(K, H, W, o, tex1, tex2):
    """image of the synthetic scene seen from a camera at world position o (no rotation), plus its exact depth."""
    vs, us = torch.meshgrid(
        torch.arange(H, device="cuda").float(),
        torch.arange(W, device="cuda").float(),
        indexing="ij",
    )
    ray = torch.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], torch.ones_like(us)], -1)
    o = torch.tensor(o, dtype=torch.float32, device="cuda")
    Pb = o + ray * ((6.0 - o[2]))
    inbox = (Pb[..., 0] > -1.0) & (Pb[..., 0] < 1.5) & (Pb[..., 1] > -1.0) & (Pb[..., 1] < 1.0)
    Pw = o + ray * ((12.0 - o[2]))
    cw = torch.nn.functional.grid_sample(
        tex1, torch.stack([Pw[..., 0] / 8.0, Pw[..., 1] / 6.0], -1)[None], align_corners=True
    )[0]
    cb = torch.nn.functional.grid_sample(
        tex2, torch.stack([(Pb[..., 0] - 0.25) / 1.25, Pb[..., 1]], -1)[None], align_corners=True
    )[0]
    depth = torch.where(inbox, torch.full_like(us, 6.0) - o[2], torch.full_like(us, 12.0) - o[2])
    return torch.where(inbox[None], cb, cw), depth


def test_target_off_the_path_of_the_sources_is_rendered_by_forward_warping_their_depth():
    """sources a, b on the x axis; the target is 0.35 m to the side and 0.3 m forward of them: not between them.  Exact source depth, so this tests the forward warp, the z-buffer and the fill."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    import cv2

    from core.rendering.ibr import blend_at_depth, splat_depth

    K = np.array([[280.0, 0, 160.0], [0, 280.0, 120.0], [0, 0, 1.0]])
    H, W = 240, 320
    rng = np.random.default_rng(0)
    tex1 = torch.nn.functional.interpolate(
        torch.tensor(rng.random((1, 3, 48, 48)), dtype=torch.float32, device="cuda"),
        scale_factor=4,
        mode="bicubic",
        align_corners=False,
    ).clamp(0, 1)
    tex2 = torch.nn.functional.interpolate(
        torch.tensor(rng.random((1, 3, 24, 24)), dtype=torch.float32, device="cuda"),
        scale_factor=6,
        mode="bicubic",
        align_corners=False,
    ).clamp(0, 1)
    pos = {"a": (0.4, 0.0, 0.0), "b": (1.2, 0.0, 0.0), "t": (0.75, 0.35, 0.3)}
    pose = lambda o: np.array([[1, 0, 0, o[0]], [0, 1, 0, o[1]], [0, 0, 1, o[2]], [0, 0, 0, 1.0]])
    img, dep = {}, {}
    for k, o in pos.items():
        img[k], dep[k] = _cast(K, H, W, o, tex1, tex2)
    refs = [(pose(pos[k]), dep[k].cpu().numpy(), np.ones((H, W), bool)) for k in ("a", "b")]
    D = splat_depth(refs, pose(pos["t"]), K, (H, W))
    out = blend_at_depth(
        D, pose(pos["t"]), [pose(pos["a"]), pose(pos["b"])], torch.stack([img["a"], img["b"]]), K
    )
    e = ((out - img["t"]) ** 2).mean(0).cpu().numpy()
    td = dep["t"].cpu().numpy()
    box = td < 7.0
    core = np.zeros((H, W), bool)
    core[25:-25, 25:-25] = True
    band = cv2.dilate(box.astype(np.uint8), np.ones((41, 41))) - cv2.erode(
        box.astype(np.uint8), np.ones((41, 41))
    )
    away = core & (band == 0)
    within = np.abs(D.cpu().numpy() - td) < 0.1 * td
    assert within[away].mean() > 0.97, within[away].mean()
    assert -10 * np.log10(e[away].mean()) > 28.0, -10 * np.log10(e[away].mean())


def test_raft_flow_recovers_a_known_shift():
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    import cv2

    from core.rendering.flow_depth import raft_flow

    rng = np.random.default_rng(0)
    a = cv2.GaussianBlur((rng.random((480, 640)) * 255).astype(np.uint8), (0, 0), 2.0)
    b = cv2.warpAffine(
        a, np.float32([[1, 0, 7.3], [0, 1, -4.1]]), (640, 480), borderMode=cv2.BORDER_REFLECT
    )
    f = raft_flow(a, b)[100:380, 100:540]
    assert abs(np.median(f[..., 0]) - 7.3) < 0.6 and abs(np.median(f[..., 1]) + 4.1) < 0.6
