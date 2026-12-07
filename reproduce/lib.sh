# Shared launcher logic for the reproduction scripts (sourced by reproduce/*.sh).
#
#   repro_launch   <table> <method> <variant> [--dry-run] [--smoke | --smoke-ddp | --short] [--pretrained <dir>]
#   repro_evaluate <table> <method> <variant> [--dry-run]
#
# repro_launch submits one cell: a training array (one task per seed) and, for cells
# with a separate evaluation, a single-GPU evaluation array that starts per seed
# once its training task succeeds. repro_evaluate submits only the evaluation for
# finished runs (Table 5). Nothing is submitted when a check fails or with --dry-run.

REPRO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# Environment of the training/evaluation jobs. REPRO_PATHS names your paths config under
# channel_mixer/conf/paths (copy example.yaml). REPRO_CONDA_SH defaults to the active conda install.
# Set WANDB_ENTITY to pick the W&B entity; pretraining logs to W&B only when it is set.
: "${REPRO_CONDA_SH:=${CONDA_EXE:+${CONDA_EXE%/bin/conda}/etc/profile.d/conda.sh}}"
: "${REPRO_CONDA_ENV:=channel_mixer}"
: "${REPRO_EVAL_TIME:=06:00:00}"  # wall time of one single-GPU evaluation job
# Set REPRO_TRAIN_TIME to override the training wall time from the registry (e.g. a slow file system).
# Scheduler settings of your site:
#   REPRO_PARTITION    SLURM partition (unset: the site's default partition)
#   REPRO_GPU_TYPE     GPU type to request, --gres=gpu:<type>:N (unset: --gres=gpu:N)
#   REPRO_MEM_PER_GPU  memory per GPU in MB, for training and evaluation jobs
#   REPRO_STAGE_DIR    node-local directory (e.g. /dev/shm) into which jobs copy CHAMMI and
#                      So2Sat before reading them (unset: read from the data directory)
: "${REPRO_MEM_PER_GPU:=125000}"
export REPRO_CONDA_SH REPRO_CONDA_ENV

_repro_python() {
    if [[ ${REPRO_LOCAL:-0} == 1 ]]; then
        (cd "$REPRO_DIR/.." && python "$@")
        return
    fi
    [[ -f $REPRO_CONDA_SH ]] || { echo "Set REPRO_CONDA_SH to the conda.sh of your conda install" >&2; return 1; }
    (source "$REPRO_CONDA_SH" && conda activate "$REPRO_CONDA_ENV" \
        && cd "$REPRO_DIR/.." && PYTHONPATH="$PWD" python "$@")
}

# Load the REPRO_* variables of one cell (see channel_mixer/repro/resolve.py).
_repro_resolve() {
    local out
    [[ -n ${REPRO_PATHS:-} ]] || { echo "Set REPRO_PATHS to your paths config (copy channel_mixer/conf/paths/example.yaml)" >&2; return 1; }
    out=$(_repro_python -m channel_mixer.repro.resolve "$@" --paths "$REPRO_PATHS") || return 1
    set -a
    eval "$out"
    set +a
}

# True if the cell's dataset is staged into node-local storage: the cell has a staging
# source and REPRO_STAGE_DIR is set (train.sbatch and eval.sbatch test the same).
_repro_staging() { [[ -n ${REPRO_STAGE_DIR:-} && -n ${REPRO_STAGE_SRC:-} ]]; }

_repro_run_dir() { echo "${REPRO_RUN_DIR_PATTERN//\{seed\}/$1}"; }

# Set SITE_ARGS to the sbatch arguments that depend on the site, for <GPUs per node>.
_repro_site_args() {
    SITE_ARGS=(--gres="gpu:${REPRO_GPU_TYPE:+$REPRO_GPU_TYPE:}$1")
    if [[ -n ${REPRO_PARTITION:-} ]]; then SITE_ARGS+=(--partition="$REPRO_PARTITION"); fi
}

# Fail (return 1) with one message per problem; checks only, no side effects.
_repro_check() {
    local problems=() seed dir path results
    results=$(realpath -m "$REPRO_RESULTS_PATH")
    for path in $REPRO_DATA; do
        [[ -e $path ]] || problems+=("missing input data: $path")
    done
    if _repro_staging && [[ ! -e $REPRO_STAGE_SRC ]]; then
        problems+=("missing staging source: $REPRO_STAGE_SRC (built by reproduce/download_data.sh)")
    fi
    for path in ${REPRO_TOKENIZER_FILES:-}; do
        [[ -e $path ]] || problems+=("missing tokenizer file: $path (unpack its checkpoint archive into paths.checkpoints_path, README: Pretrained models; or pass --pretrained <run dir>)")
    done
    for seed in $REPRO_SEEDS; do
        dir=$(realpath -m "$(_repro_run_dir "$seed")")
        [[ $dir == "$results"/* ]] && problems+=("output $dir is inside the original results $results")
        [[ -e $dir ]] && problems+=("output already exists: $dir (move it aside to rerun this seed)")
    done
    if ((${#problems[@]})); then
        printf 'CHECK FAILED: %s\n' "${problems[@]}" >&2
        return 1
    fi
}

_repro_print_plan() {
    local seed
    echo "Cell          : $REPRO_KEY  ($REPRO_OVERRIDES)"
    echo "Script        : channel_mixer/scripts/$REPRO_SCRIPT"
    echo "Seeds         : $REPRO_SEEDS"
    echo "Resources     : $REPRO_NODES node(s) x $REPRO_GPUS GPU(s), --ntasks-per-node=$REPRO_GPUS, time $REPRO_TIME, partition ${REPRO_PARTITION:-(site default)}"
    echo "Est. GPU-h    : $REPRO_EST_GPU_H (training)"
    echo "Evaluation    : $REPRO_EVALUATION ($REPRO_CHECKPOINT checkpoint)"
    _repro_staging && echo "Staging       : $REPRO_STAGE_SRC -> $REPRO_STAGE_DIR on each node"
    [[ -n $REPRO_EXTRA ]] && echo "Extra args    : $REPRO_EXTRA"
    for seed in $REPRO_SEEDS; do echo "Output        : $(_repro_run_dir "$seed")"; done
}

_repro_submit_eval() {  # <array indices> [sbatch args...] -> prints the job id
    local indices=$1 SITE_ARGS
    shift
    _repro_site_args 1
    sbatch --parsable --job-name="eval_${REPRO_KEY//\//_}" --array="$indices" \
        "${SITE_ARGS[@]}" --mem="$REPRO_MEM_PER_GPU" --time="$REPRO_EVAL_TIME" \
        --output="$REPRO_CELL_DIR/logs/eval_%A_%a.log" --export=ALL "$@" "$REPRO_DIR/slurm/eval.sbatch"
}

repro_launch() {
    local table=$1 method=$2 variant=$3 dry_run=0 smoke=() pretrained=""
    shift 3
    while (($#)); do
        case $1 in
        --dry-run) dry_run=1 ;;
        --smoke | --smoke-ddp | --short) smoke=("$1") ;;
        --pretrained) pretrained=${2:?--pretrained needs a pretraining run dir}; shift ;;
        *) echo "Unknown option: $1" >&2; return 1 ;;
        esac
        shift
    done
    _repro_resolve "$table" "$method" "$variant" "${smoke[@]}" || return 1
    REPRO_TIME=${REPRO_TRAIN_TIME:-$REPRO_TIME}
    if [[ -n $REPRO_REUSES ]]; then
        echo "$REPRO_KEY reuses the runs of $REPRO_REUSES; launch that cell, then collect with:"
        echo "  python -m channel_mixer.repro.collect $table"
        return 0
    fi
    if [[ -n $pretrained ]]; then
        [[ $pretrained != *[[:space:]]* ]] || { echo "--pretrained: paths with whitespace are not supported" >&2; return 1; }
        local tokenizer_ckpt=best_model
        if [[ $table == dino ]]; then
            [[ $method == cm ]] || { echo "--pretrained applies only to DINO cm" >&2; return 1; }
            tokenizer_ckpt=last
        fi
        REPRO_TOKENIZER_FILES="$pretrained/checkpoints/$tokenizer_ckpt.ckpt $pretrained/.hydra/config.yaml"
        REPRO_EXTRA+=" training.pretrained_tokenizer_ckpt=$pretrained/checkpoints/$tokenizer_ckpt.ckpt"
        REPRO_EXTRA+=" training.pretrained_tokenizer_config=$pretrained/.hydra/config.yaml"
        export REPRO_EXTRA
    fi
    _repro_print_plan
    local has_eval=0
    [[ $REPRO_EVALUATION == chammi_1nn || $REPRO_EVALUATION == last_bootstrap || $REPRO_EVALUATION == dino_probe ]] && has_eval=1
    if ((has_eval)) && ((${#smoke[@]})); then
        has_eval=0
        echo "Chained eval  : skipped for smoke runs (check the evaluation path with verify_eval.sh)"
    fi
    ((has_eval)) && echo "Chained eval  : 1 GPU per seed after its training succeeds (time $REPRO_EVAL_TIME)"
    _repro_check || return 1
    local n_seeds SITE_ARGS
    n_seeds=$(wc -w <<< "$REPRO_SEEDS")
    _repro_site_args "$REPRO_GPUS"
    local train_args=(--parsable --job-name="${REPRO_KEY//\//_}" --array="0-$((n_seeds - 1))"
        --nodes="$REPRO_NODES" --ntasks-per-node="$REPRO_GPUS" "${SITE_ARGS[@]}"
        --mem="$((REPRO_MEM_PER_GPU * REPRO_GPUS))" --time="$REPRO_TIME"
        --output="$REPRO_CELL_DIR/logs/train_%A_%a.log" --export=ALL)
    if ((dry_run)); then
        echo "Dry run, would submit: sbatch ${train_args[*]} $REPRO_DIR/slurm/train.sbatch"
        ((has_eval)) && echo "Dry run, would submit: eval.sbatch array 0-$((n_seeds - 1)) --dependency=aftercorr:<train>"
        return 0
    fi
    mkdir -p "$REPRO_CELL_DIR/logs"
    # Reserve the seed dirs now (mkdir fails if one exists), so a second launch of a
    # cell that is still queued is refused by _repro_check instead of sharing its outputs.
    local seed reserved=()
    for seed in $REPRO_SEEDS; do
        mkdir "$(_repro_run_dir "$seed")" || { rmdir "${reserved[@]}" 2>/dev/null; return 1; }
        reserved+=("$(_repro_run_dir "$seed")")
    done
    local train_id eval_id
    train_id=$(sbatch "${train_args[@]}" "$REPRO_DIR/slurm/train.sbatch") \
        || { rmdir "${reserved[@]}"; return 1; }
    echo "Submitted training job $train_id"
    if ((has_eval)); then
        eval_id=$(_repro_submit_eval "0-$((n_seeds - 1))" --dependency="aftercorr:$train_id") || return 1
        echo "Submitted evaluation job $eval_id (starts per seed after training succeeds)"
    fi
}

repro_evaluate() {
    local table=$1 method=$2 variant=$3 dry_run=0
    [[ ${4:-} == --dry-run ]] && dry_run=1
    _repro_resolve "$table" "$method" "$variant" || return 1
    local i=0 seed dir todo=() missing=0 partial=0
    for seed in $REPRO_SEEDS; do
        dir=$(_repro_run_dir "$seed")
        # 05_train_supervised.py writes supervised_metrics.csv only after training and testing.
        if [[ ! -e $dir/supervised_metrics.csv ]]; then
            missing=1
            [[ -d $dir ]] && echo "Skipping seed $seed: training not finished in $dir" >&2
        elif [[ -e $dir/CLS_merged || -e $dir/chammi_benchmark ]]; then
            if [[ ! -e $dir/chammi_benchmark/knn_l2_full_results.csv ]]; then
                partial=1
                echo "Skipping seed $seed: evaluation running or incomplete in $dir (move CLS_merged/chammi_benchmark aside to redo it)" >&2
            fi
        else
            todo+=("$i")
        fi
        ((i += 1))
    done
    if ((missing)) && ((${#todo[@]} == 0)); then
        echo "No finished training runs for $REPRO_KEY; run reproduce/table4.sh $method $variant first." >&2
        return 1
    fi
    if ((${#todo[@]} == 0)) && ((partial)); then
        echo "Nothing submitted: $REPRO_KEY has evaluations without a result." >&2
        return 1
    fi
    if ((${#todo[@]} == 0)); then
        echo "All evaluations of $REPRO_KEY exist; collect with: python -m channel_mixer.repro.collect $table"
        return 0
    fi
    local indices
    indices=$(IFS=,; echo "${todo[*]}")
    echo "Evaluating $REPRO_KEY ($REPRO_EVALUATION, $REPRO_CHECKPOINT checkpoint), array tasks $indices of seeds ($REPRO_SEEDS)"
    if ((dry_run)); then
        echo "Dry run, would submit eval.sbatch array $indices (1 GPU, $REPRO_EVAL_TIME)"
        return 0
    fi
    local eval_id
    eval_id=$(_repro_submit_eval "$indices") || return 1
    echo "Submitted evaluation job $eval_id"
}
