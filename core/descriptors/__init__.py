"""Phase 5 descriptor stack: cluster descriptor head, global pool, triplet loss, place recognition.

Design: docs/design/cluster_descriptor.md (ADR 0011 D1-D7, ADR 0014, ADR 0015, ADR 0016).
"""

from core.descriptors.cluster_descriptor import ClusterDescriptor
from core.descriptors.global_pool import NetVLADPool
from core.descriptors.triplet_loss import MARGIN, triplet_loss

__all__ = ["ClusterDescriptor", "NetVLADPool", "triplet_loss", "MARGIN"]
