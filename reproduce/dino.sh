#!/bin/bash
# Table 3: one BSCCM DINOv2 run and both held-out linear probes.
#   reproduce/dino.sh <standard|rolledout|cm> [--dry-run] [--smoke|--smoke-ddp] [--pretrained <dir>]
# --pretrained (cm only) names the tokenizer pretraining run to start from.
set -euo pipefail
source "$(dirname "$0")/lib.sh"
repro_launch dino "${1:?expected standard, cm or rolledout}" bsccm "${@:2}"
