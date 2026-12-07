#!/bin/bash
# ChannelMixer e3d1 tokenizer pretraining for the Table 4 / 2c CM cells.
# "cells" (CHAMMI WTC/HPA/CP, PBMC, BSCCM) needs the full BSCCM dataset (BSCCM_images.zarr).
#   reproduce/pretrain.sh e3d1 [cells|so2sat] [--dry-run] [--smoke | --smoke-ddp | --short]
# --short trains the first 3 epochs of seed 42 (full schedule) as a quick check.
set -euo pipefail
source "$(dirname "$0")/lib.sh"
arch=${1:?architecture}
shift
data=cells
if [[ ${1:-} == cells || ${1:-} == so2sat ]]; then data=$1; shift; fi
repro_launch pretrain "$arch" "$data" "$@"
