#!/usr/bin/env bash
# GUIDELINE rule 11 / §8.7: every implemented core/*.py needs its docs/design/*.md.
# Run locally (pre-commit hook): design docs are kept on disk and are never committed,
# so this cannot run in CI on a clean checkout.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
ALLOWLIST='(^|/)__init__\.py$|(^|/)types\.py$|(^|/)utils/seed\.py$'
missing=0
while IFS= read -r f; do
  if echo "$f" | grep -qE "$ALLOWLIST"; then continue; fi
  if grep -q '"""Stub\. Not yet implemented' "$f"; then continue; fi
  # Covered by docs/design/<stem>.md, or by the doc(s) its docstring names.
  refs=$(grep -oE 'docs/design/[A-Za-z0-9_]+\.md' "$f" | sort -u || true)
  if [ -n "$refs" ]; then
    for r in $refs; do
      if [ ! -f "$r" ]; then echo "$f names $r, which does not exist" >&2; missing=1; fi
    done
  elif [ ! -f "docs/design/$(basename "$f" .py).md" ]; then
    echo "Missing docs/design/$(basename "$f" .py).md (or a 'Design: docs/design/x.md' line) for $f" >&2
    missing=1
  fi
done < <(find core -name "*.py")
exit $missing
