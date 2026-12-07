#!/bin/bash
# Table 5: CHAMMI out-of-distribution tasks. Trains nothing; evaluates the finished
# Table 4 CHAMMI runs that have no 1-NN result yet, then use the collector.
#   reproduce/table5.sh <standard|rolledout|cm> [--dry-run]
set -euo pipefail
source "$(dirname "$0")/lib.sh"
repro_evaluate t4 "${1:?method}" chammi "${@:2}"
