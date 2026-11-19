#!/usr/bin/env bash
# Prints the NTU4DRadLM download info. Per GUIDELINE.md §7.1 the exact host
# URL and md5s are not yet confirmed in this guideline — ask Ken before
# treating anything below as final, and do not invent a URL here.
set -euo pipefail
cat <<'EOF'
NTU4DRadLM (PRIMARY, ~40 GB, 6 trajectories: Garden, Nyl, Loop1, Loop2, Loop3, Cp)

GUIDELINE.md §7.1 does not pin an exact download URL or md5 set yet.
Ask Ken for:
  - the dataset's direct download URL (likely NTU-hosted)
  - expected md5 checksums per trajectory archive
Do not substitute a guessed URL — this script intentionally stops here
until that's confirmed (see 4D-SUPER_GUIDELINE.md §0 rule 1).
EOF
