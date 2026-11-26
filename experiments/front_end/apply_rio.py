"""Overwrite outputs/p5_snail/odometry/odom_{name}.npz with Phase 2 refined attitude from rio.py.
Keeps pts/offsets/v_radar/t unchanged so make_odom_cache.py picks up the refined poses automatically.

For NTU: uses saved rio output. For SNAIL: skipped (SNAIL IMU not extracted yet — refinement
would need separate SNAIL extraction, but SNAIL baseline RIO is already excellent).

usage: python -I experiments/front_end/apply_rio.py --repo . --session ntu_loop1_oculii ...
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np


def apply(repo: Path, session: str) -> dict:
    odom_path = repo / f"outputs/p5_snail/odometry/odom_{session}.npz"
    traj = session.replace("_oculii", "").replace("ntu_", "")
    rio_path = repo / f"outputs/front_end/rio/ntu_{traj}.npz"
    if not rio_path.exists():
        return dict(session=session, status="no rio (likely SNAIL or not refined)", skipped=True)
    orig = dict(np.load(odom_path))
    rio = np.load(rio_path)
    assert np.allclose(orig["t"], rio["t"]), f"{session}: timestamps differ"
    # Back up original if not already
    bkp = odom_path.with_suffix(".npz.baseline")
    if not bkp.exists():
        np.savez(bkp, **orig)
    # Replace R, p
    orig["R"] = rio["R"]
    orig["p"] = rio["p"]
    np.savez(odom_path, **orig)
    return dict(session=session, status="refined", backup=str(bkp.name))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--session", nargs="+", required=True)
    a = ap.parse_args()
    import json
    for s in a.session:
        print(json.dumps(apply(a.repo.resolve(), s)), flush=True)


if __name__ == "__main__":
    main()
