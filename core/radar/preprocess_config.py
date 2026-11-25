"""Dataset-specific preprocessing constants. Design: docs/design/preprocess.md.

Paper (arXiv:2512.09608v2 §V-B1): height filter [-3 m, 3 m]; DBSCAN 3 m / 3 points for VoD
and the self-collected (Super4DR) data, 1.5 m / 5 points for NTU4DRadLM. TJ4DRadSet and
Dual Radar are not in the paper: VoD defaults, to validate empirically (do not invent).
"""

from __future__ import annotations

HEIGHT_RANGE_M: tuple[float, float] = (-3.0, 3.0)

DBSCAN_PARAMS: dict[str, tuple[float, int]] = {  # (eps_m, min_samples)
    "vod": (3.0, 3),
    "super4dr": (3.0, 3),
    "ntu4dradlm": (1.5, 5),
    "tj4dradset": (3.0, 3),  # TODO: validate empirically (paper gives no value)
    "dual_radar": (3.0, 3),  # TODO: validate empirically (paper gives no value)
}

# Upstream CAO-RONet configs.yaml num_points (ADR 0009). Paper: "same number N", value not given.
DEFAULT_TARGET_N = 256

# Our choice (preprocess.md step 1): fewer points after the height filter is a degenerate frame.
MIN_POINTS_AFTER_FILTER = 50
