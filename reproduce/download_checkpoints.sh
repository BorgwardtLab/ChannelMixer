#!/bin/bash
# Download and unpack the model checkpoints from Zenodo (doi:10.5281/zenodo.24886172).
#
# Usage: reproduce/download_checkpoints.sh <tokenizers|supervised|notebooks|dino|all> [--root <dir>]
#   --root  directory that receives channelmixer_checkpoints/ (default: the repository root,
#           which is where the default paths.checkpoints_path points)
#
#   tokenizers   0.9 GB  pretrained tokenizers, including the Table 2b depth ablation
#   supervised  23.5 GB  75 models for evaluating Tables 4, 5 and 2c
#   notebooks    4.0 GB  models for the analysis notebooks
#   dino         1.6 GB  Table 3 DINOv2 models
#
# Each archive is checked against its MD5, unzipped into <root>/channelmixer_checkpoints/ and
# then deleted. Files that already exist are not overwritten.
set -euo pipefail

RECORD=24886172
declare -A MD5=(
    [tokenizers]=8cae3b5a8222ef8ad05112165971501f
    [supervised]=cada3d8d49271b7453eb448ae06a84de
    [notebooks]=ba43f44978061a81335f17218d05720c
    [dino]=0d3b4da745eec2223aac542582306292
)
USAGE="Usage: $0 <tokenizers|supervised|notebooks|dino|all> [--root <dir>]"

WHICH=${1:-}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
if [[ ${2:-} == --root ]]; then
    ROOT=${3:?--root needs a directory}
elif [[ -n ${2:-} ]]; then
    echo "$USAGE" >&2; exit 1
fi
if [[ $WHICH == all ]]; then
    ARCHIVES=(tokenizers dino notebooks supervised)
elif [[ -n $WHICH && -n ${MD5[$WHICH]:-} ]]; then
    ARCHIVES=("$WHICH")
else
    echo "$USAGE" >&2; exit 1
fi
mkdir -p "$ROOT"

for name in "${ARCHIVES[@]}"; do
    file="channelmixer_$name.zip"
    archive="$ROOT/$file"
    if ! echo "${MD5[$name]}  $archive" | md5sum -c --status - 2>/dev/null; then
        wget -c -O "$archive" "https://zenodo.org/api/records/$RECORD/files/$file/content"
        echo "${MD5[$name]}  $archive" | md5sum -c --status - || { echo "Checksum mismatch: $archive" >&2; exit 1; }
    fi
    unzip -q -n "$archive" -d "$ROOT"
    rm "$archive"
    echo "$file -> $ROOT/channelmixer_checkpoints/"
done
