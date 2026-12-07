#!/bin/bash
# Re-evaluate a paper checkpoint from the checkpoint archive (paths.checkpoints_path, read-only)
# with the current code: reproduces the paper's numbers by prediction only, without training.
#   reproduce/verify_eval.sh <table> <method> <variant> [seed] [--dry-run] [--local]
# Examples: verify_eval.sh t4 cm chammi 42; verify_eval.sh t4 cm pbmc 42
# Results go to <repro_root>/_verify_eval/...; compare with
#   python -m channel_mixer.repro.collect <table> --root <repro_root>/_verify_eval
# PBMC note: normalisation factors are recomputed from a fresh 10% sample because the
# original factors are not available, so PBMC scores can differ slightly from the paper.
set -euo pipefail
source "$(dirname "$0")/lib.sh"

table=${1:?table} method=${2:?method} variant=${3:?variant}
seed=42 dry_run=0
export REPRO_LOCAL=0
for arg in "${@:4}"; do
    case $arg in
    --dry-run) dry_run=1 ;;
    --local) export REPRO_LOCAL=1 ;;
    --*) echo "Unknown option: $arg" >&2; exit 1 ;;
    *) seed=$arg ;;
    esac
done

_repro_resolve "$table" "$method" "$variant" --verify-eval
read -r -a seeds <<< "$REPRO_SEEDS"
read -r -a archived <<< "$REPRO_ARCHIVE_DIRS"
index=-1
for i in "${!seeds[@]}"; do [[ ${seeds[$i]} == "$seed" ]] && index=$i; done
((index >= 0)) || { echo "Seed $seed is not a seed of $REPRO_KEY ($REPRO_SEEDS)" >&2; exit 1; }
run=${archived[$index]}
[[ -f $run/model.ckpt ]] || { echo "No checkpoint $run/model.ckpt; unpack the checkpoint archive into paths.checkpoints_path" >&2; exit 1; }
out=$(_repro_run_dir "$seed")
[[ -e $out ]] && { echo "Output already exists: $out (move it aside to redo)" >&2; exit 1; }

[[ $REPRO_EVALUATION == chammi_1nn || $REPRO_EVALUATION == test || $REPRO_EVALUATION == last_bootstrap ]] \
    || { echo "No evaluation check for $REPRO_EVALUATION cells" >&2; exit 1; }
evaluation=$REPRO_EVALUATION

echo "Cell       : $REPRO_KEY seed $seed ($evaluation, $REPRO_CHECKPOINT checkpoint)"
echo "Checkpoint : $run/model.ckpt (read-only)"
echo "Output     : $out"
if [[ $REPRO_LOCAL == 1 ]]; then
    echo "Execution  : local, active Python environment; no SLURM submission or staging"
else
    echo "Resources  : 1 GPU, time $REPRO_EVAL_TIME"
fi
((dry_run)) && { echo "Dry run, nothing submitted."; exit 0; }

mkdir -p "$REPRO_CELL_DIR/logs"
# Reserve the output dir (mkdir fails if it exists) and release it if nothing gets to run,
# so that a failed submission can be retried.
mkdir "$out"
trap 'rm -r "$out"' ERR
if [[ $evaluation != chammi_1nn ]]; then
    # eval_bootstrap.py reads data locations from the run config; the archived config has
    # placeholders, so score with a copy that points at this machine's data.
    mkdir -p "$out/.hydra"
    _repro_python - "$run/config.yaml" "$out" "$REPRO_BASE_DATA_PATH" "${REPRO_DATA%% *}" <<'EOF'
import sys
from omegaconf import OmegaConf
src, out, base_data_path, image_path = sys.argv[1:]
cfg = OmegaConf.load(src)
cfg.paths.base_data_path = base_data_path
cfg.data.image_path = image_path  # this machine's data location
cfg.data.cache_path = f"{out}/cache"
# The paper runs sized the ViT pos_embed for 224 px (So2Sat checkpoints
# hold the 28x28 grid); a no-op for the 224 px datasets.
cfg.model.pos_embed_image_size = 224
OmegaConf.save(cfg, f"{out}/.hydra/config.yaml")
EOF
    export REPRO_EVAL_CONFIG_PATTERN="$out/.hydra"
fi
export REPRO_SEEDS=$seed REPRO_EVALUATION=$evaluation REPRO_EVAL_SOURCE_PATTERN=$run
if [[ $REPRO_LOCAL == 1 ]]; then
    trap - ERR  # keep the outputs of a failed local evaluation for inspection
    bash "$REPRO_DIR/slurm/eval.sbatch"
else
    eval_id=$(_repro_submit_eval 0)
    trap - ERR
    echo "Submitted evaluation job $eval_id"
fi
