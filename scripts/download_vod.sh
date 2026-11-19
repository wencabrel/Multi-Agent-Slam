#!/usr/bin/env bash
# Prints the VoD (View-of-Delft) signup info per GUIDELINE.md §7.3.
# Ken confirmed (2026-11-19) this is reachable from mainland China, so VoD
# reproduction stays in scope for Phase 2 — see LOG.md.
set -euo pipefail
cat <<'EOF'
VoD / View-of-Delft (SECONDARY, Netherlands-hosted, 24 sequences, ~30 GB)

Signup: https://intelligent-vehicles.org/datasets/view-of-delft/

Ken confirmed reachability from mainland China (2026-11-19). Sign up, follow
the dataset's own access instructions, then place sequences under
data/vod/ (gitignored). Used for Phase 2/3 reproduction against
Super4DR Table I/IV.
EOF
