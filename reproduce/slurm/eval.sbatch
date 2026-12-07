#!/bin/bash -l
# Single-GPU evaluation job for one reproduction cell; one array task per seed.
#   chammi_1nn      03_extract_CLS (merged partition) + 04b 1-NN CHAMMI benchmark
#   last_bootstrap  eval_bootstrap.py on last.ckpt (BSCCM cells)
#   test            eval_bootstrap.py on a paper checkpoint (reproduce/verify_eval.sh only;
#                   training runs score their best checkpoint themselves)
#   dino_probe      03_extract_CLS + 04a linear probe on both BSCCM tasks (DINO cells)
# REPRO_EVAL_SOURCE_PATTERN names a checkpoint-archive run dir holding model.ckpt (default: the
# output dir's checkpoints/), so reproduce/verify_eval.sh can score the paper checkpoints read-only.
# Submitted by reproduce/lib.sh, which passes --gres=gpu:1, --mem and the partition.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
set -euo pipefail

if [[ ${REPRO_LOCAL:-0} != 1 ]]; then
    source "$REPRO_CONDA_SH"
    conda activate "$REPRO_CONDA_ENV"
fi
cd "$REPRO_PROJECT_DIR"
export PYTHONPATH="$PWD:${PYTHONPATH:-}" WANDB_MODE=disabled

read -r -a SEEDS <<< "$REPRO_SEEDS"
if [[ ${REPRO_LOCAL:-0} == 1 ]]; then
    SEED=${SEEDS[0]}
else
    SEED=${SEEDS[${SLURM_ARRAY_TASK_ID:-0}]}
fi
OUT=${REPRO_RUN_DIR_PATTERN//\{seed\}/$SEED}
SRC=${REPRO_EVAL_SOURCE_PATTERN:-$REPRO_RUN_DIR_PATTERN}
SRC=${SRC//\{seed\}/$SEED}
if [[ -n ${REPRO_EVAL_SOURCE_PATTERN:-} ]]; then
    CKPT="$SRC/model.ckpt"  # a run dir of the checkpoint archive
else
    case "$REPRO_CHECKPOINT" in
    best) CKPT="$SRC/checkpoints/best_model.ckpt" ;;
    last) CKPT="$SRC/checkpoints/last.ckpt" ;;
    esac
fi
mkdir -p "$OUT"
echo "cell=$REPRO_KEY seed=$SEED checkpoint=$CKPT out=$OUT"

case "$REPRO_EVALUATION" in
dino_probe)
    read -r -a recipe <<< "$REPRO_OVERRIDES"
    splits="$REPRO_PROJECT_DIR/channel_mixer/repro/reference/bsccm"
    for task in three_classes ten_classes; do
        dir="$OUT/offline_probes/last/$task"
        python channel_mixer/scripts/03_extract_CLS.py "${recipe[@]}" "paths=$REPRO_PATHS" \
            "paths.repro_run_dir=$dir" "extraction.checkpoint_path=$CKPT" \
            extraction.data_partition=train-test "extraction.include_labels=$task" \
            "data.include_labels=$task" data.bsccm_exclude_labeled=false \
            "+data.supervised_split_file=$splits/${task}_stratified_splits_80_5_15.json" \
            "+data.label_map_file=$splits/${task}_cellid_to_label.json" \
            data.batch_size=128 data.num_workers=12 model.local_crops_number=0
        python channel_mixer/scripts/04a_train_probes.py \
            --train-embeddings-path "$dir/CLS/train_CLS_X.npy" --train-labels-path "$dir/CLS/train_CLS_y.npy" \
            --eval-embeddings-path "$dir/CLS/test_CLS_X.npy" --eval-labels-path "$dir/CLS/test_CLS_y.npy" \
            --output-dir "$dir" --models lr --fast-mode --random-state "$SEED" --n-bootstrap 1000
    done
    ;;
chammi_1nn)
    IMAGE_PATH=()
    if [[ ${REPRO_LOCAL:-0} != 1 && -n ${REPRO_STAGE_DIR:-} && -n ${REPRO_STAGE_SRC:-} ]]; then
        # Read CHAMMI from node-local storage instead of the shared file system (see reproduce/slurm/stage.sh).
        STAGE=$REPRO_STAGE_DIR/repro_$SLURM_JOB_ID
        trap 'rm -rf "$STAGE"' EXIT
        reproduce/slurm/stage.sh "$REPRO_STAGE_SRC" "$STAGE"
        IMAGE_PATH=("data.image_path=$STAGE/$(basename "${REPRO_STAGE_SRC%_shards}")")
    fi
    # Same overrides as the original CM extraction (CLS_merged/.hydra/overrides.yaml);
    # architecture-critical settings are taken from the checkpoint by 03_extract_CLS.py.
    python channel_mixer/scripts/03_extract_CLS.py \
        "paths=$REPRO_PATHS" data=chammi model=channel_mixer \
        model.local_crops_number=0 \
        model.tokenizer_kwargs.channel_embed_mode=learned \
        model.tokenizer_kwargs.use_ada_norm=true \
        model.tokenizer_kwargs.shared_patch_embed=true \
        model.tokenizer_kwargs.masking=null \
        data.channel_embed_sharing=separate \
        "extraction.checkpoint_path=$CKPT" \
        extraction.data_partition=merged \
        extraction.include_labels=true \
        "paths.output_path=$OUT/CLS_merged" "${IMAGE_PATH[@]}"
    python channel_mixer/scripts/04b_train_CHAMMI_probes.py \
        --combined-embeddings "$OUT/CLS_merged/CLS/CLS_X.npy" \
        --hpa-metadata "$REPRO_CHAMMI_DIR/HPA/enriched_meta.csv" \
        --allen-metadata "$REPRO_CHAMMI_DIR/Allen/enriched_meta.csv" \
        --cp-metadata "$REPRO_CHAMMI_DIR/CP/enriched_meta.csv" \
        --output-dir "$OUT/chammi_benchmark" \
        --n-bootstrap 1000 --random-state "$SEED"
    ;;
last_bootstrap | test)
    # Config dir holding the run's resolved config.yaml (verify_eval.sh passes a patched copy).
    CONFIG_DIR=${REPRO_EVAL_CONFIG_PATTERN:-$SRC/.hydra}
    CONFIG_DIR=${CONFIG_DIR//\{seed\}/$SEED}
    if [[ -n ${REPRO_NORM_FACTORS:-} ]]; then
        reproduce/slurm/seed_norm_factors.sh "$REPRO_NORM_FACTORS" "$OUT/cache"
    fi
    OUTPUT="$OUT/supervised_metrics.csv"
    [[ $REPRO_EVALUATION == last_bootstrap ]] && OUTPUT="$OUT/supervised_metrics_last.csv"
    SPLITS=(val test)
    # The paper's PBMC runs took their validation split from a cache that is not archived.
    # Scoring "val" of an archived PBMC checkpoint would use a new random split that
    # overlaps its training data, so only the fixed test set is scored.
    if [[ -n ${REPRO_EVAL_SOURCE_PATTERN:-} && $REPRO_EVAL_DATASET == pbmc ]]; then SPLITS=(test); fi
    python channel_mixer/scripts/eval_bootstrap.py \
        --checkpoint "$CKPT" --config-dir "$CONFIG_DIR" --dataset "$REPRO_EVAL_DATASET" \
        --splits "${SPLITS[@]}" --output "$OUTPUT" --n-bootstrap 1000 --seed "$SEED" \
        --cache-path "$OUT/cache" ${REPRO_EVAL_ARGS:-}
    ;;
*)
    echo "No separate evaluation for $REPRO_EVALUATION" >&2
    exit 1
    ;;
esac
