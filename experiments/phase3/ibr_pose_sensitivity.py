"""Phase 3: how accurate must the target camera pose be for the image-based renderer?  Same-session loop2 with ground-truth poses; the target pose is then perturbed on purpose
(a rotation about the camera y axis, or a sideways shift) and the render is scored against the real photograph.  Sources: the two photographs after the target (a pure extrapolation: the target is
NOT between them), so the forward-warp path used across sessions (reference_depth + splat_depth) is the one tested.

usage: PYTHONPATH=. python experiments/phase3/ibr_pose_sensitivity.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ms_common as mc  # noqa: E402
import ms_dvs as md  # noqa: E402

from core.map_optimizer.geometry import CpRig, undistort_maps  # noqa: E402
from core.rendering.flow_depth import reference_depth  # noqa: E402
from core.rendering.ibr import blend_at_depth, splat_depth  # noqa: E402

repo = Path(".").resolve()
rig, grig = CpRig(repo), CpRig(repo, "loop2")
c = mc.load_cache(repo, "loop2")
Rg, pg = c["R"].astype(float).copy(), c["p"].astype(float).copy()
for f, tt in enumerate(c["t"]):
    W_ = grig.world_radar(tt)
    if W_ is not None:
        Rg[f], pg[f] = W_[:3, :3], W_[:3, 3]
at = md.radar_pose_fn(Rg, pg, c["t"])
it = np.load(repo / "outputs/phase3/ms/loop2/img_t.npy")
mx, my = undistort_maps(rig.K, rig.dist, rig.size)
hood = np.load(repo / "outputs/phase3/ms/hood_mask_arc.npy")
keep = ~hood
hood_t = torch.tensor(hood, device="cuda")
imc = {}


def im(i):
    if i not in imc:
        imc[i] = cv2.remap(cv2.imread(str(repo / f"outputs/phase3/ms/loop2/img/{i:05d}.jpg")), mx, my, cv2.INTER_LINEAR)
    return imc[i]


cam = lambda i: at(it[i] + 0.2) @ np.linalg.inv(rig.C)
gray = lambda x: cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
T = lambda x: torch.from_numpy(np.ascontiguousarray(x[..., ::-1])).permute(2, 0, 1).float().cuda() / 255.0
psnr = lambda a, b: float(-10 * np.log10((((a - b) ** 2).mean(2))[keep].mean()))


def roty(deg):
    r = np.radians(deg)
    M = np.eye(4)
    M[:3, :3] = [[np.cos(r), 0, np.sin(r)], [0, 1, 0], [-np.sin(r), 0, np.cos(r)]]
    return M


def shiftx(m):
    M = np.eye(4)
    M[0, 3] = m
    return M


frames = list(range(4, 270, 22))
perturb = [("none", np.eye(4))] + [(f"rotation {d} deg", roty(d)) for d in (0.25, 0.5, 1.0, 2.0, 4.5)] + [(f"sideways shift {s} m", shiftx(s)) for s in (0.1, 0.25, 0.5, 1.0)]
res = {k: [] for k, _ in perturb}
copy = []
for i in frames:
    a, b = i + 1, i + 3
    ca, cb = cam(a), cam(b)
    ia, ib = im(a), im(b)
    da, va = reference_depth(ca, cb, gray(ia), gray(ib), rig.K)
    db, vb = reference_depth(cb, ca, gray(ib), gray(ia), rig.K)
    gt = im(i).astype(np.float32) / 255
    S = torch.stack([T(ia), T(ib)])
    copy.append(psnr(gt, ia.astype(np.float32) / 255))
    for name, M in perturb:
        Tt = cam(i) @ M
        D = splat_depth([(ca, da, va & keep), (cb, db, vb & keep)], Tt, rig.K, (480, 640))
        out = blend_at_depth(D, Tt, [ca, cb], S, rig.K, src_masks=hood_t[None].expand(2, -1, -1)).permute(1, 2, 0).cpu().numpy()[..., ::-1]
        res[name].append(psnr(gt, out))
print(f"loop2, ground-truth poses, target i with sources i+1 and i+3 (extrapolation), {len(frames)} frames; copy the nearest photo: {np.mean(copy):.2f} dB")
for name, _ in perturb:
    print(f"  target pose error: {name:20s} -> {np.mean(res[name]):.2f} dB")
