#!/usr/bin/env bash
# Prints TJ4DRadSet (Tongji University, Chinese-hosted backup) access info.
# This is NOT a direct download — it's an application process. Confirmed from
# https://github.com/TJRadarLab/TJ4DRadSet (2026-11-19).
set -euo pipefail
cat <<'EOF'
TJ4DRadSet (BACKUP, Tongji University) — application required, no direct download

1. Open the NDA (Non-Disclosure Agreement) on Baidu Netdisk:
     https://pan.baidu.com/s/1Dfh8NVHwHj7F667nefJuCA?pwd=tj4d   (code: tj4d)
2. Fill it in IN CHINESE, confirming university-student eligibility.
3. Email the completed NDA from your tutor's (Prof. Zhu's) email address
   to the address given INSIDE the NDA document (not public on GitHub).
4. Requests are processed on Mondays only.

Dataset: 7757 frames, 44 sequences, LiDAR+camera+4D radar — but only the
4D radar portion is currently released (LiDAR listed as "on going").
No file size given. Repo: https://github.com/TJRadarLab/TJ4DRadSet

This script cannot automate any of this — it's an email/NDA process that
only Ken can complete.
EOF
