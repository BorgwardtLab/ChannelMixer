#!/bin/bash -l
# Training job for one reproduction cell; one array task per seed.
# Submitted by reproduce/lib.sh, which passes --nodes, --gres=gpu:N, --ntasks-per-node=N
# (N = GPUs per node), --mem and the partition.
# Multi-GPU DDP needs one task per GPU: never --ntasks=1 with several GPUs (training silently degrades).
#SBATCH --cpus-per-task=12
#SBATCH --threads-per-core=1
set -euo pipefail

source "$REPRO_CONDA_SH"
conda activate "$REPRO_CONDA_ENV"
cd "$REPRO_PROJECT_DIR"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=$(expr 10000 + $(echo -n "$SLURM_JOBID" | tail -c 4) + ${SLURM_ARRAY_TASK_ID:-0})
export WORLD_SIZE=$((${SLURM_NNODES:-1} * ${SLURM_NTASKS_PER_NODE:-1}))

read -r -a SEEDS <<< "$REPRO_SEEDS"
SEED=${SEEDS[${SLURM_ARRAY_TASK_ID:-0}]}
OUT=${REPRO_RUN_DIR_PATTERN//\{seed\}/$SEED}
read -r -a OVERRIDES <<< "$REPRO_OVERRIDES"
read -r -a EXTRA <<< "${REPRO_EXTRA:-}"
mkdir -p "$OUT"

if [[ -n ${REPRO_STAGE_DIR:-} && -n ${REPRO_STAGE_SRC:-} ]]; then
    # Read the dataset from node-local storage instead of the shared file system (see reproduce/slurm/stage.sh).
    STAGE=$REPRO_STAGE_DIR/repro_$SLURM_JOB_ID
    trap 'srun --ntasks-per-node=1 --ntasks="${SLURM_NNODES:-1}" rm -rf "$STAGE"' EXIT
    srun --ntasks-per-node=1 --ntasks="${SLURM_NNODES:-1}" \
        "$REPRO_PROJECT_DIR/reproduce/slurm/stage.sh" "$REPRO_STAGE_SRC" "$STAGE"
    DATASET_DIR=$(basename "${REPRO_STAGE_SRC%_shards}")
    EXTRA+=("data.image_path=$STAGE/$DATASET_DIR")
fi

if [[ -n ${REPRO_NORM_FACTORS:-} ]]; then
    # data.cache_path of the repro configs is <run dir>/cache.
    reproduce/slurm/seed_norm_factors.sh "$REPRO_NORM_FACTORS" "$OUT/cache"
fi

echo "cell=$REPRO_KEY overrides=$REPRO_OVERRIDES seed=$SEED out=$OUT"
srun python "channel_mixer/scripts/$REPRO_SCRIPT" \
    "${OVERRIDES[@]}" "paths=$REPRO_PATHS" "training.seed=$SEED" "paths.repro_run_dir=$OUT" "${EXTRA[@]}" \
    2>&1 | tee "$OUT/train.log"
