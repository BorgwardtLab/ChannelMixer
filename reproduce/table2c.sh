#!/bin/bash
# Table 2c: training modes, seeds 42-44 ("trainable" reuses the Table 4 CM runs).
#   reproduce/table2c.sh <scratch|frozen|trainable> <chammi|pbmc|so2sat|bsccm3|bsccm10> [--dry-run] [--smoke|--smoke-ddp]
set -euo pipefail
source "$(dirname "$0")/lib.sh"
repro_launch t2c "${1:?mode}" "${2:?dataset}" "${@:3}"
