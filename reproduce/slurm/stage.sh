#!/bin/bash
# Stage a dataset into node-local storage: unpack its tar shards (built by reproduce/download_data.sh),
# or copy a data dir of a few large files as is (to <dest>/<dir name>).
#   stage.sh <shards_dir | data_dir> <dest>
# Run once per node. Fails if the unpacked file count differs from the shards' MANIFEST,
# or if the copied files' names and sizes differ from the source.
set -euo pipefail
SRC=$1 DEST=$2
mkdir -p "$DEST"
start=$SECONDS
if [[ -f $SRC/MANIFEST ]]; then
    ls "$SRC"/part_*.tar | xargs -P "${SLURM_CPUS_PER_TASK:-8}" -I{} tar -xf {} -C "$DEST"
    expected=$(awk '$1 == "files" {print $2}' "$SRC/MANIFEST")
    found=$(find "$DEST" -type f | wc -l)
    if [[ $found != "$expected" ]]; then
        echo "Staging $SRC failed on $(hostname): $found files in $DEST, expected $expected" >&2
        exit 1
    fi
else
    cp -r "$SRC" "$DEST/"
    listing() { (cd "$1" && find . -type f -printf '%P %s\n' | sort); }
    if [[ $(listing "$SRC") != "$(listing "$DEST/$(basename "$SRC")")" ]]; then
        echo "Staging $SRC failed on $(hostname): copied files differ from the source" >&2
        exit 1
    fi
    found=$(find "$DEST" -type f | wc -l)
fi
echo "Staged $found files from $SRC to $DEST on $(hostname) in $((SECONDS - start)) s"
