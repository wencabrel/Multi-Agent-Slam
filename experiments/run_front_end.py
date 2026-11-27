"""Phase 2: train and evaluate the Super4DR front end (self-supervised radar odometry).

GUIDELINE Phase 2 step 6; paper §V-B2: Adam, lr 1e-3, decay 0.9 per epoch, batch 24, 60 epochs,
equal weights for the self-supervised terms. NTU4DRadLM split (§V-A2): train garden, nyl, loop1;
val loop2; test loop3, cp. Data: experiments/front_end/cache_frames.py (preprocessed frames).

Sources / choices:
  * clips of L = 5 consecutive pairs (upstream CAO-RONet mini_clip_len); GRU state carried inside
    a clip, reset at each clip start; L_cm on the last three poses of the clip prefix (Eq. 19:
    T_{k-2}, T_{k-1}, T_k). Loss = mean over the clip's steps.
  * lambda_cm decays x0.9 per epoch like the lr (our choice; paper: "gradual decay").
  * epoch = non-overlapping clips with a random offset (our choice); clips never span a failed
    frame or a gap > 1.0 s (loader guard).
  * inference: sequential over the whole trajectory, GRU state carried; at a failed frame or gap
    the previous relative pose is reused (constant velocity, counted) and the state is reset.
GT (gt_odom.txt) is used only by the evaluation.

usage:
  python experiments/run_front_end.py --repo . --name sanity --train garden --val garden --epochs 5
  python experiments/run_front_end.py --repo . --name ntu --train garden nyl loop1 --val loop2
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch

from core.pipeline.datasets.reference import read_gt_odom
from core.radar.cluster_encoder import ClusterAwareEncoder
from core.radar.doppler import ego_velocity, translation_from_doppler
from core.radar.ego_motion import EgoMotionDecoder
from core.radar.losses import LossHyperparams, LossInputs, compute_losses
from core.radar.preprocess import BatchedPreprocessedFrame
from core.utils.seed import set_seed

L_CLIP, MAX_DT = 5, 1.0
HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("traj_eval", HERE / "front_end/traj_eval.py")
traj_eval = importlib.util.module_from_spec(_s)
_s.loader.exec_module(traj_eval)


def load_cache(repo: Path, traj: str) -> dict:
    z = np.load(repo / f"outputs/front_end/cache/ntu_{traj}.npz")
    d = {k: z[k] for k in z.files}
    d["pair_ok"] = d["ok"][:-1] & d["ok"][1:] & (np.diff(d["t"]) <= MAX_DT)
    return d


def clip_starts(d: dict) -> np.ndarray:
    """Starts s such that pairs s..s+L-1 are all valid."""
    ok = d["pair_ok"].astype(int)
    c = np.r_[0, np.cumsum(ok)]
    s = np.arange(len(ok) - L_CLIP + 1)
    return s[(c[s + L_CLIP] - c[s]) == L_CLIP]


def frames(d: dict, idx: np.ndarray, dev) -> BatchedPreprocessedFrame:
    n = d["points"].shape[1]
    return BatchedPreprocessedFrame(
        points=torch.from_numpy(d["points"][idx]).to(dev),
        cluster_ids=torch.from_numpy(d["cluster_ids"][idx].astype(np.int64)).to(dev),
        n_clusters=torch.from_numpy(d["n_clusters"][idx].astype(np.int64)).to(dev),
        source_indices=torch.arange(n, device=dev).expand(len(idx), n),
        is_duplicate=torch.from_numpy(d["is_dup"][idx]).to(dev),
    )


def clip_loss(enc, dec, d, starts, hp, dev):
    hidden, Rs, ts, total, logs = None, [], [], 0.0, []
    for k in range(L_CLIP):
        src, tgt = frames(d, starts + k, dev), frames(d, starts + k + 1, dev)
        e = enc(src, tgt)
        o = dec(
            e.f_src, e.motion, hidden, src.points[..., :3], tgt.points[..., :3],
            ~src.is_duplicate, ~tgt.is_duplicate,
        )  # fmt: skip
        hidden = o.hidden
        Rs, ts = (Rs + [o.R])[-3:], (ts + [o.t])[-3:]
        out = compute_losses(
            LossInputs(
                src.points[..., :3], tgt.points[..., :3], src.cluster_ids, tgt.cluster_ids,
                e.f_src, e.f_tgt, o.R, o.t, R_seq=torch.stack(Rs, 1), t_seq=torch.stack(ts, 1),
                valid_src=~src.is_duplicate, valid_tgt=~tgt.is_duplicate,
            ),  # fmt: skip
            hp=hp,
        )
        total = total + out.total
        logs.append({k: float(getattr(out, k)) for k in ("cd", "co", "tg", "ga", "fc", "cm")})
        logs[-1]["M"] = float(out.tg_mask.float().mean())
    return total / L_CLIP, {k: float(np.mean([g[k] for g in logs])) for k in logs[0]}


@torch.no_grad()
def infer(enc, dec, d, dev, doppler: bool = False) -> tuple[np.ndarray, int]:
    """Relative poses for every consecutive pair [F-1, 4, 4]; failed pairs reuse the last one."""
    enc.eval(), dec.eval()
    T = np.tile(np.eye(4), (len(d["t"]) - 1, 1, 1))
    hidden, last, filled = None, np.eye(4), 0
    for k in range(len(d["t"]) - 1):
        if not d["pair_ok"][k]:
            T[k], hidden, filled = last, None, filled + 1
            continue
        src, tgt = frames(d, np.array([k]), dev), frames(d, np.array([k + 1]), dev)
        e = enc(src, tgt)
        o = dec(
            e.f_src, e.motion, hidden, src.points[..., :3], tgt.points[..., :3],
            ~src.is_duplicate, ~tgt.is_duplicate,
        )  # fmt: skip
        hidden = o.hidden
        T[k] = last = o.T[0].double().cpu().numpy()
        if doppler:  # translation from the Doppler ego-velocity, rotation from the registration
            v = ego_velocity(src.points, ~src.is_duplicate)
            dt = torch.tensor([d["t"][k + 1] - d["t"][k]], device=dev, dtype=v.dtype)
            T[k, :3, 3] = translation_from_doppler(v, dt, o.R)[0].double().cpu().numpy()
            last = T[k]
    return T, filled


def evaluate(enc, dec, repo, traj, d, dev, doppler: bool = False) -> dict:
    T_rel, filled = infer(enc, dec, d, dev, doppler)
    W = traj_eval.integrate(T_rel)
    g = read_gt_odom(repo / f"data/ntu4dradlm/{traj}/gt_odom.txt")
    T_gt = traj_eval.interp_gt(g.t, g.xyz, g.quat_xyzw, d["t"])
    m = traj_eval.evaluate(W, T_gt)
    m.update(traj=traj, filled_pairs=filled)
    return m, W


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--val", nargs="+", required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-batches", type=int, default=None, help="smoke tests only")
    ap.add_argument("--teacher-iters", type=int, default=1, help="Eq. 13 Kabsch steps (paper: n/a)")
    ap.add_argument("--rot-weight", type=float, default=1.0, help="Eq. 15 rotation weight (rad=1)")
    ap.add_argument("--doppler-trans", action="store_true", help="evaluate with Doppler translation")
    ap.add_argument("--icp-head", action="store_true", help="learned ICP: network predicts W only")
    ap.add_argument("--kabsch-head", action="store_true", help="per-point flow + weighted Kabsch pose")
    ap.add_argument("--scaled-pose", action="store_true", help="rotvec x 0.01 rad, t x 0.5 m, identity init")
    ap.add_argument("--lr-decay", type=float, default=0.9, help="per-epoch lr factor (paper 0.9)")
    ap.add_argument("--pos-feat", action="store_true", help="absolute position in point features")
    ap.add_argument("--init", type=Path, default=None, help="start from a checkpoint (diagnostics)")
    a = ap.parse_args()
    repo = a.repo.resolve()
    set_seed(a.seed)
    dev = "cuda"
    run = repo / "outputs/front_end/runs" / a.name
    run.mkdir(parents=True, exist_ok=True)
    data = {t: load_cache(repo, t) for t in sorted(set(a.train) | set(a.val))}
    starts = {t: clip_starts(data[t]) for t in a.train}
    enc, dec = ClusterAwareEncoder(pos_feat=a.pos_feat).to(dev), EgoMotionDecoder(
        **(dict(rot_scale=0.01, trans_scale=0.5, init_identity=True) if a.scaled_pose else {}),
        kabsch_head=a.kabsch_head,
        icp_head=a.icp_head,
    ).to(dev)
    if a.init is not None:
        ck = torch.load(a.init)
        enc.load_state_dict(ck["enc"]), dec.load_state_dict(ck["dec"])
    params = list(enc.parameters()) + list(dec.parameters())
    opt = torch.optim.Adam(params, lr=a.lr)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, a.lr_decay)
    hp = LossHyperparams(
        dataset="ntu4dradlm", teacher_iters=a.teacher_iters, rot_weight=a.rot_weight
    )
    log = open(run / "train.jsonl", "a")
    rng = np.random.default_rng(a.seed)
    print(json.dumps({"run": a.name, "clips": {t: len(s) for t, s in starts.items()}}), flush=True)
    for ep in range(a.epochs):
        enc.train(), dec.train()
        hp.lambda_cm = 0.1 * a.lr_decay**ep
        items = [
            (t, s) for t, ss in starts.items() for s in ss[(ss % L_CLIP) == rng.integers(L_CLIP)]
        ]
        rng.shuffle(items)
        t0, agg = time.time(), []
        nb = (len(items) // a.batch) if a.max_batches is None else min(a.max_batches, len(items) // a.batch)
        for b in range(0, nb * a.batch, a.batch):  # full batches (BatchNorm)
            chunk = items[b : b + a.batch]
            loss, parts, n = 0.0, {}, 0
            for t in {t for t, _ in chunk}:  # one sub-batch per trajectory (same cache)
                s = np.array([s for tt, s in chunk if tt == t])
                lt, pt = clip_loss(enc, dec, data[t], s, hp, dev)
                loss = loss + lt * len(s)
                parts = {k: parts.get(k, 0) + v * len(s) for k, v in pt.items()}
                n += len(s)
            loss = loss / n
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            agg.append({"loss": float(loss), **{k: v / n for k, v in parts.items()}})
        sched.step()
        row = {"epoch": ep + 1, "s": round(time.time() - t0), "lr": sched.get_last_lr()[0]}
        row.update({k: round(float(np.mean([g[k] for g in agg])), 4) for k in agg[0]})
        if (ep + 1) % a.eval_every == 0 or ep + 1 == a.epochs:
            row["val"] = [evaluate(enc, dec, repo, t, data[t], dev, a.doppler_trans)[0] for t in a.val]
        print(json.dumps(row), flush=True)
        log.write(json.dumps(row) + "\n")
        log.flush()
        torch.save({"enc": enc.state_dict(), "dec": dec.state_dict(), "epoch": ep + 1}, run / "last.pt")
    for t in a.val:
        m, W = evaluate(enc, dec, repo, t, data[t], dev, a.doppler_trans)
        np.save(run / f"traj_{t}.npy", W)
        print(json.dumps({"final": m}), flush=True)


if __name__ == "__main__":
    main()
