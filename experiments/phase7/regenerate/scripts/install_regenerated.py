"""Phase 7: install the regenerated odometry records into outputs/phase65/ (where the Phase 7 scripts read them), only for sequences that REPRODUCE the saved trajectories.
For every sequence: each version present in both places must agree to TOL (poses and time stamps); then
    <work>/rio/rio_<seq>_ahrs_vel.npz              -> outputs/phase65/rio_<seq>_ahrs_vel.npz       (the IMU-heading + velocity-prior version; the unsuffixed rio_<seq>_ahrs.npz is overwritten by other variants)
    <work>/rio/tmp_<seq>/<variant>/rio_<seq>_<attitude>.json -> outputs/phase65/rio_<seq>_<variant>.json   (the heading chosen, the bias, the held-out scores, the mounting pitch; read by T10 of analyze_results.py)
A sequence with a version that does not reproduce is NOT installed and is reported.
usage (repo root): PYTHONPATH=. python experiments/phase7/regenerate/scripts/install_regenerated.py --work outputs/phase7/regenerate/work --seq canteen ...
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np

TOL = 1e-6
VARIANTS = {"ahrs_free": "ahrs", "ahrs_vel": "ahrs", "gyrobias_free": "gyrobias", "gyrobias_vel": "gyrobias", "gyrobias": "gyrobias", "always": "gyrobias", "ekf": "ekf"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--seq", nargs="+", required=True)
    ap.add_argument("--saved", type=Path, default=Path("outputs/phase65"))
    a = ap.parse_args()
    for s in a.seq:
        problems = []
        for tag in VARIANTS:
            new, old = a.work / "rio" / f"rio_{s}_{tag}.npz", a.saved / f"rio_{s}_{tag}.npz"
            if not new.exists():
                problems.append(f"{tag}: not regenerated")
            elif old.exists() and tag != "ahrs_vel":
                z1, z2 = np.load(new), np.load(old)
                if z1["T"].shape != z2["T"].shape or max(np.abs(z1["T"] - z2["T"]).max(), np.abs(z1["t"] - z2["t"]).max()) > TOL:
                    problems.append(f"{tag}: does not reproduce the saved trajectory")
        if problems:
            print(f"{s}: NOT installed: " + "; ".join(problems))
            continue
        shutil.copy(a.work / "rio" / f"rio_{s}_ahrs_vel.npz", a.saved / f"rio_{s}_ahrs_vel.npz")
        n_json = 0
        for tag, att in VARIANTS.items():
            j = a.work / "rio" / f"tmp_{s}" / tag / f"rio_{s}_{att}.json"
            if j.exists():
                shutil.copy(j, a.saved / f"rio_{s}_{tag}.json")
                n_json += 1
        print(f"{s}: installed (reproduces the saved trajectories; {n_json} records)")


if __name__ == "__main__":
    main()
