from pathlib import Path

import numpy as np
import pytest

from core.map_optimizer.geometry import CpRig, EstimatedRig

DATA = Path("data/ntu4dradlm/cp/gt_odom.txt")


@pytest.mark.skipif(not DATA.exists(), reason="NTU4DRadLM cp not available")
def test_estimated_rig_fed_the_reference_reproduces_the_reference_rig():
    ref = CpRig(".")
    ts = np.linspace(ref.t_gt[10], ref.t_gt[-10], 200)
    T = np.stack([ref.world_radar(t) for t in ts])
    est = EstimatedRig(".", ts, T)
    for t in ts[1:-1:17]:
        a, b = ref.world_radar(t), est.world_radar(t)
        assert np.linalg.norm(a[:3, 3] - b[:3, 3]) < 0.05
        assert (
            np.degrees(np.arccos(np.clip((np.trace(a[:3, :3].T @ b[:3, :3]) - 1) / 2, -1, 1))) < 0.5
        )
        assert np.allclose(ref.world_cam(t)[:3, 3], est.world_cam(t)[:3, 3], atol=0.05)
    assert est.G(ts[0] - 1.0) is None and est.G(ts[-1] + 1.0) is None
