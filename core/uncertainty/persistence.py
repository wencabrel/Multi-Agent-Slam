"""Design: docs/design/radar_fim.md.  Persistence weighting of the information (Phase 7): the guideline's 'persistence count feeds the FIM trace'.  The covariance of a cluster seen in n of K keyframes is divided by n / K
(implemented in core.uncertainty.radar_fim.cluster_covariance); this module only maps an appearance count to the weight."""

from __future__ import annotations


def persistence_weight(appearances: int, k: int = 5) -> float:
    return appearances / k
