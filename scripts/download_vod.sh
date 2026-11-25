#!/usr/bin/env bash
# Prints the VoD (View-of-Delft) access info per GUIDELINE.md §7.3.
# Ken confirmed (2026-11-19) this is reachable from mainland China, so VoD
# reproduction stays in scope for Phase 2 — see LOG.md.
# Access procedure checked 2026-11-25 against the official README
# (github.com/tudelft-iv/view-of-delft-dataset): changed on 2026-08-19, the old
# Google form is no longer used.
set -euo pipefail
cat <<'EOF'
VoD / View-of-Delft (SECONDARY, Netherlands-hosted, 24 sequences, ~30 GB per GUIDELINE §7.3)

Request access (personal, per researcher): https://viewofdelft-dataset.tudelft.nl/
License: https://intelligent-vehicles.org/datasets/view-of-delft/view-of-delft-dataset-research-use-license/
  - non-commercial research only; eligible: MS/PhD students and staff of academic /
    non-profit institutions; data must stay on academic compute (not a company's).
  - sharing the download links or passwords is forbidden by the license.

After access is granted: download yourself, then place sequences under data/vod/
(gitignored). Used for the Phase 2 reproduction check against Super4DR Table I
(VoD seq 03: t_rel=0.04, r_rel=0.07, within ±20%).
EOF
