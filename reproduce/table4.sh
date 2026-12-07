#!/bin/bash
# Table 4 (and the training runs behind Table 5): one method on one dataset, seeds 42-44.
#   reproduce/table4.sh <standard|rolledout|cm> <chammi|pbmc|so2sat|bsccm3|bsccm10> [--dry-run] [--smoke|--smoke-ddp] [--pretrained <dir>]
set -euo pipefail
source "$(dirname "$0")/lib.sh"
repro_launch t4 "${1:?method}" "${2:?dataset}" "${@:3}"
