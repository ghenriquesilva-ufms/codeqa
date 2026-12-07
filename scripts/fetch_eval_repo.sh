#!/usr/bin/env bash
# Fetch the pinned commit of pallets/click that evals/click_questions.jsonl was written against.
set -euo pipefail
DEST="${1:-.cache/click}"
COMMIT=08b803cf32ceb2ae6a772c62d5da42757a897d44
if [ ! -d "$DEST/.git" ]; then
  git clone --quiet https://github.com/pallets/click "$DEST"
fi
git -C "$DEST" fetch --quiet origin "$COMMIT" 2>/dev/null || true
git -C "$DEST" checkout --quiet "$COMMIT"
echo "Click @ $COMMIT ready in $DEST"
