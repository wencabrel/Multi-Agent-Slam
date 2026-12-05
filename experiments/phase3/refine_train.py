"""Phase 3: train and evaluate the learned refinement (core/rendering/refine_net.py) of the image-based rendering.

Pairs come from `ibr_cross2.py --dump2` (render, three warped source photographs, visibility, real frame).  HELD-OUT TEST: the cross-session pairs (target loop2, sources loop1) of loop2 frames >= --test-from.
Every training pair whose camera is within --exclude m of ANY test camera (any session) is dropped, so the network never sees the trees at the test locations.  Fixed schedule, no model selection on the test
set (the curve is only printed).  Score: PSNR on the non-bonnet pixels, render alone vs refined, same frames.

usage: PYTHONPATH=. python experiments/phase3/refine_train.py --pairs <dir> --out outputs/phase3/ms/refine
"""

from __future__ import annotations

import argparse
import glob
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from core.rendering.refine_net import RefineNet, make_input


def load(paths):
    D = []
    for p in paths:
        z = np.load(p)
        D.append({"name": Path(p).stem, "gt": z["gt"], "render": z["render"], "warps": z["warps"], "vis": z["vis"], "pos": z["pos"], "frame": int(z["frame"]), "session": str(z["session"])})
    return D


def to_t(d, dev):
    bgr2rgb = lambda a: a[..., ::-1]
    r = torch.from_numpy(np.ascontiguousarray(bgr2rgb(d["render"]))).permute(2, 0, 1).float() / 255
    g = torch.from_numpy(np.ascontiguousarray(bgr2rgb(d["gt"]))).permute(2, 0, 1).float() / 255
    return r, g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--test-from", type=int, default=168)
    ap.add_argument("--exclude", type=float, default=12.0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--crop", type=int, nargs=2, default=[256, 320])
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = "cuda"
    keep = ~np.load("outputs/phase3/ms/hood_mask_arc.npy")
    keep_t = torch.tensor(keep, device=dev)[None, None].float()
    data = load(sorted(glob.glob(str(a.pairs / "*.npz"))))
    test = [d for d in data if d["name"].startswith("loop2_loop1_") and d["frame"] >= a.test_from]
    tpos = np.array([d["pos"][:2] for d in test])
    train = [d for d in data if d not in test and np.min(np.linalg.norm(tpos - d["pos"][:2], axis=1)) > a.exclude]
    print(f"{len(data)} pairs | test {len(test)} (cross-session loop2 frames >= {a.test_from}) | train {len(train)} after dropping everything within {a.exclude} m of a test camera ({len(data) - len(test) - len(train)} dropped)", flush=True)
    print("   train sources:", {s: sum(d['session'] == s for d in train) for s in ('loop1', 'loop2', 'loop3')}, flush=True)

    def inp(d):
        r, g = to_t(d, dev)
        w = torch.from_numpy(np.ascontiguousarray(d["warps"].transpose(0, 1, 2, 3))).float() / 255          # [S, 3, H, W] RGB already
        v = torch.from_numpy(d["vis"]).float()
        return make_input(r[None], w[None], v[None])[0], g

    cache_tr = [inp(d) for d in train]
    cache_te = [inp(d) for d in test]
    net = RefineNet().to(dev)
    steps_per_epoch = max(1, len(train) * 4 // a.batch)
    total = a.epochs * steps_per_epoch
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=total, pct_start=0.1)
    keep_c = keep_t.cpu()
    psnr_img = lambda x, g: float(-10 * torch.log10((((x - g) ** 2).mean(0) * keep_c[0, 0]).sum() / keep_c.sum()))

    def evaluate():
        net.eval()
        base, ref = [], []
        with torch.no_grad():
            for x, g in cache_te:
                o = net(x[None].to(dev))[0].cpu()
                base.append(psnr_img(x[:3], g))
                ref.append(psnr_img(o, g))
        net.train()
        return np.mean(base), np.mean(ref)

    H, W = a.crop
    t0 = time.time()
    step = 0
    for ep in range(a.epochs):
        run = 0.0
        for _ in range(steps_per_epoch):
            xs, gs, ms = [], [], []
            for _ in range(a.batch):
                x, g = cache_tr[rng.integers(len(cache_tr))]
                y0, x0 = rng.integers(0, 480 - H + 1), rng.integers(0, 640 - W + 1)
                xc, gc, mc = x[:, y0:y0 + H, x0:x0 + W], g[:, y0:y0 + H, x0:x0 + W], torch.tensor(keep[y0:y0 + H, x0:x0 + W])[None].float()
                if rng.random() < 0.5:
                    xc, gc, mc = xc.flip(-1), gc.flip(-1), mc.flip(-1)
                xs.append(xc); gs.append(gc); ms.append(mc)
            x, g, m = torch.stack(xs).to(dev), torch.stack(gs).to(dev), torch.stack(ms).to(dev)
            o = net(x)
            loss = (((o - g).abs() + 0.5 * (o - g) ** 2) * m).sum() / (3 * m.sum()).clamp_min(1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            run += float(loss)
            step += 1
        if ep % 5 == 4 or ep == a.epochs - 1:
            b, r = evaluate()
            print(f"epoch {ep + 1:3d}/{a.epochs} train loss {run / steps_per_epoch:.4f} | held-out cross-session: render {b:.2f} dB -> refined {r:.2f} dB | {time.time() - t0:.0f} s", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), a.out / "refine_net.pt")
    net.eval()
    rows = []
    with torch.no_grad():
        for (x, g), d in zip(cache_te, test):
            o = net(x[None].to(dev))[0].cpu()
            rows.append((d["frame"], psnr_img(x[:3], g), psnr_img(o, g)))
            if len(rows) <= 40:
                t = lambda z: (z.permute(1, 2, 0).numpy()[..., ::-1] * 255).astype(np.uint8)
                pic = np.concatenate([t(g), t(x[:3]), t(o)], 1)
                pic = cv2.resize(pic, (960, 240))
                for x0, txt in ((6, f"real #{d['frame']}"), (326, f"render {rows[-1][1]:.1f} dB"), (646, f"refined {rows[-1][2]:.1f} dB")):
                    cv2.putText(pic, txt, (x0, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                cv2.imwrite(str(a.out / f"test_{d['frame']:04d}.jpg"), pic)
    r = np.array(rows)
    print(f"FINAL held-out ({len(r)} frames): render {r[:, 1].mean():.2f} dB -> refined {r[:, 2].mean():.2f} dB | improved on {int((r[:, 2] > r[:, 1]).sum())}/{len(r)} frames")


if __name__ == "__main__":
    main()
