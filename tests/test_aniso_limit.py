"""GaussianModel.limit_anisotropy: needles are thickened to the allowed ratio, everything else is untouched (GPU test)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def test_needles_are_limited_and_round_gaussians_untouched():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    from core.map_optimizer.gaussians import GaussianModel

    xyz = np.random.default_rng(0).random((3, 3)) * 5
    m = GaussianModel(xyz, np.ones((3, 3)), 10.0)
    with torch.no_grad():
        m.scaling[0] = torch.log(torch.tensor([1.0, 0.01, 0.01], device="cuda"))        # a needle: ratio 100
        m.scaling[1] = torch.log(torch.tensor([0.5, 0.2, 0.2], device="cuda"))          # ratio 2.5: allowed
        m.scaling[2] = torch.log(torch.tensor([0.3, 0.3, 0.3], device="cuda"))          # round
    before = m.scaling.detach().clone()
    m.limit_anisotropy(4.0)
    s = torch.exp(m.scaling.detach())
    ratio = (s.max(1).values / s.min(1).values).cpu().numpy()
    assert ratio.max() <= 4.0 + 1e-4
    assert np.allclose(s[0].cpu().numpy(), [1.0, 0.25, 0.25], atol=1e-4)                  # longest axis unchanged, short ones raised
    assert torch.allclose(m.scaling[1:], before[1:])                                      # allowed and round Gaussians untouched
