"""Verify a downloaded dataset exists and is readable; write a BEV smoke PNG.

Usage: python scripts/verify_dataset.py --dataset {ntu4dradlm,tj4dradset} --data-root data/<dir>

Reports observed counts. It does NOT assert paper frame counts: the paper's
per-trajectory counts are not in GUIDELINE.md, so none are invented here.
Exits non-zero on any missing/corrupt file (GUIDELINE.md §8.6: fail loudly).
"""

import argparse
import sys
from pathlib import Path

import numpy as np

NTU_TRAJ_BAGS = {
    "cp": 1,
    "garden": 2,
    "loop1": 4,
    "loop2": 3,
    "loop3": 2,
    "nyl": 2,
}  # minimum number of full-size bags; extra short tail bags are allowed
NTU_RADAR_TOPIC = "/radar_enhanced_pcl"  # only radar cloud topic in every trajectory
NTU_RAW_TOPIC = "/radar_pcl"  # absent in cp and nyl
NTU_CHANNELS = ["Doppler", "Range", "Power", "Alpha", "Beta"]
TJ_COLS = ["X", "Y", "Z", "V_r", "Range", "Power", "Alpha", "Beta"]  # repo README


def fail(msg: str) -> None:
    print(f"FAIL: {msg}", file=sys.stderr)
    sys.exit(1)


def need(path: Path) -> Path:
    if not path.exists():
        fail(f"missing {path} - download it first (see scripts/download_*.sh)")
    return path


def bev_png(xy: np.ndarray, title: str, out: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        fail("matplotlib not installed: pip install matplotlib==3.8.2")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(xy[:, 1], xy[:, 0], s=1)
    ax.invert_xaxis()  # y points left: driver's-eye view, not mirrored
    ax.set_xlabel("y (m, left)")
    ax.set_ylabel("x (m, forward)")
    ax.set_title(title)
    ax.set_aspect("equal")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"wrote {out}")


def verify_ntu(root: Path, out_dir: Path) -> None:
    try:
        from rosbags.rosbag1 import Reader
        from rosbags.typesys import Stores, get_typestore
    except ImportError:
        fail("rosbags not installed: pip install rosbags==0.9.22")
    ts = get_typestore(Stores.ROS1_NOETIC)
    for f in ["calib/calib_radar_to_imu.txt", "calib/calib_radar_to_rgb.txt"]:
        need(root / f)
    first_xy = None
    for traj, min_bags in NTU_TRAJ_BAGS.items():
        d = need(root / traj)
        bags = sorted(d.glob("*.bag"))
        if len(bags) < min_bags:
            fail(f"{traj}: found {len(bags)} bags, expected >= {min_bags}")
        gt = need(d / "gt_odom.txt")
        n_gt = sum(1 for ln in gt.read_text().splitlines() if ln and not ln.startswith("#"))
        n_radar = 0
        n_raw = 0
        for b in bags:
            with Reader(b) as r:
                conns = [c for c in r.connections if c.topic == NTU_RADAR_TOPIC]
                if not conns:
                    fail(f"{b}: no {NTU_RADAR_TOPIC} topic")
                n_radar += sum(c.msgcount for c in conns)
                n_raw += sum(c.msgcount for c in r.connections if c.topic == NTU_RAW_TOPIC)
                if first_xy is None:
                    for c, _, raw in r.messages(connections=conns):
                        m = ts.deserialize_ros1(raw, c.msgtype)
                        names = [ch.name for ch in m.channels]
                        if names != NTU_CHANNELS:
                            fail(f"{b}: channels {names} != {NTU_CHANNELS}")
                        first_xy = np.array([[p.x, p.y] for p in m.points])
                        break
        print(
            f"{traj}: {len(bags)} bags, {n_radar} {NTU_RADAR_TOPIC} frames ({n_raw} {NTU_RAW_TOPIC}), {n_gt} gt poses"
        )
    bev_png(first_xy, f"NTU4DRadLM {NTU_RADAR_TOPIC} frame 0", out_dir / "ntu4dradlm.png")


def verify_tj(root: Path, out_dir: Path) -> None:
    tr = need(root / "training")
    ids = sorted(p.stem for p in need(tr / "velodyne").glob("*.bin"))
    calib = {p.stem for p in need(tr / "calib").glob("*.txt")}
    if set(ids) != calib:
        fail("velodyne and calib frame ids differ")
    for p in ids:
        sz = (tr / "velodyne" / f"{p}.bin").stat().st_size
        if sz == 0 or sz % (8 * 4):
            fail(f"velodyne/{p}.bin size {sz} is not a multiple of 8 float32")
    n_label = len(list(need(tr / "label_2").glob("*.txt")))
    for name in ["train", "val", "test", "trainval"]:
        need(root / "ImageSets" / f"{name}.txt")
    pts = np.fromfile(tr / "velodyne" / f"{ids[0]}.bin", dtype=np.float32).reshape(-1, 8)
    print(f"tj4dradset: {len(ids)} frames, {n_label} labels, columns {TJ_COLS}")
    bev_png(pts[:, :2], f"TJ4DRadSet velodyne/{ids[0]}", out_dir / "tj4dradset.png")


def verify_super4dr(root: Path, out_dir: Path) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from core.pipeline.datasets.super4dr import NPZ_NAME, SEQUENCES

    for s in SEQUENCES:
        need(root / s / f"{s}.bag")
        need(root / s / NPZ_NAME)
    with np.load(root / "parking1" / NPZ_NAME, allow_pickle=False) as z:
        xyz = z["xyz"][z["offsets"][100] : z["offsets"][101]]
    print(
        f"super4dr: {len(SEQUENCES)} sequences, bag + {NPZ_NAME} present (Fog0/Fog1 not in release)"
    )
    bev_png(xyz[:, :2], "Super4DR parking1 frame 100 (canonical frame)", out_dir / "super4dr.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["ntu4dradlm", "tj4dradset", "super4dr"])
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/dataset_verify"))
    ap.add_argument(
        "--loaders",
        action="store_true",
        help="also iterate every frame through core/pipeline/datasets (slow: reads all bags)",
    )
    a = ap.parse_args()
    need(a.data_root)
    {"ntu4dradlm": verify_ntu, "tj4dradset": verify_tj, "super4dr": verify_super4dr}[a.dataset](
        a.data_root, a.out_dir
    )
    if a.loaders:
        verify_loaders(a.dataset, a.data_root)
    print("OK")


def _frame_stats(name: str, frames, expected: int) -> None:
    """Consume a frame iterator (RadarFrame validates shape/dtype/finiteness itself)."""
    n, npts, ts = 0, [], []
    for f in frames:
        n += 1
        npts.append(f.num_points)
        ts.append(f.timestamp)
    if n != expected:
        fail(f"{name}: loader yielded {n} frames, len() said {expected}")
    msg = f"{name}: {n} frames OK, points/frame min {min(npts)} median {int(np.median(npts))} max {max(npts)}"
    if ts[0] is not None:
        dt = np.diff(ts)
        msg += f", span {ts[-1] - ts[0]:.1f} s, median dt {np.median(dt):.4f} s, max dt {dt.max():.3f} s"
    print(msg)


def verify_loaders(dataset: str, root: Path) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    if dataset == "ntu4dradlm":
        from core.pipeline.datasets.ntu4dradlm import TRAJECTORIES, NTU4DRadLMLoader

        for traj in TRAJECTORIES:
            loader = NTU4DRadLMLoader(root, traj)
            _frame_stats(f"loader {traj}", iter(loader), len(loader))
    elif dataset == "super4dr":
        from core.pipeline.datasets.super4dr import SEQUENCES, Super4DRLoader

        for s in SEQUENCES:
            loader = Super4DRLoader(root, s)
            _frame_stats(f"loader {s}", iter(loader), len(loader))
            n_pairs = sum(1 for _ in loader.pairs())
            print(f"   pairs(stride=1): {n_pairs}, skipped (gap > 1 s): {loader.skipped_pairs}")
    else:
        from core.pipeline.datasets.tj4dradset import TJ4DRadSetLoader

        for split in ("all", "train", "val"):
            loader = TJ4DRadSetLoader(root, split)
            print(f"loader tj4dradset split {split}: {len(loader)} ids")
        loader = TJ4DRadSetLoader(root)
        _frame_stats("loader tj4dradset all", iter(loader), len(loader))
        print(f"loader tj4dradset pairs(stride=1): {sum(1 for _ in loader.pairs())}")


if __name__ == "__main__":
    main()
