#!/bin/bash
# Put the original normalization factors into a run's cache dir, so the dataset loads them
# instead of recomputing them from a random sample (BSCCM: the paper runs used per-task files).
#   seed_norm_factors.sh <norm_factors.json> <cache_dir>
# The dataset reads <cache_dir>/<basename of cache_dir>_norm_factors.json.
# Fails if that file already exists with different content.
set -euo pipefail
SRC=$1 CACHE=$2
DEST="$CACHE/$(basename "$CACHE")_norm_factors.json"
mkdir -p "$CACHE"
if [[ -e $DEST ]]; then
    cmp -s "$SRC" "$DEST" || { echo "$DEST exists and differs from $SRC" >&2; exit 1; }
else
    cp "$SRC" "$DEST"
fi
echo "Norm factors: $DEST from $SRC"
