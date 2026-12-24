#!/bin/bash

# ====================================================================================
# CM-SSL - Universal Experiment Launcher
#
# Usage:
#   ./run_finetuning.sh -m "encoder simclr" -e "bidmc_hr uci_sbp" -s "41 42 43" -g "0,1"
# ====================================================================================

set -euo pipefail

BASE_PORT=29500
GPU_IDS="${CUDA_VISIBLE_DEVICES:-0,1}"
SEEDS="42"
MODELS_TO_RUN=""
EXPERIMENTS_TO_RUN=""
MAX_PARALLEL=1

declare -A MODEL_TO_SCRIPT=(
    [simclr]="baselines.SimCLR.run_simclr_finetuning"
    [byol]="baselines.BYOL.run_byol_finetuning"
    [simsiam]="baselines.SimSiam.run_simsiam_finetuning"
    [tfc]="baselines.TFC.run_tfc_finetuning"
    [encoder]="src.modules.encoder_finetuning"
    [mocov3]="baselines.MoCo-v3.run_mocov3_finetuning"
    [heartlang]="baselines.HeartLang.run_heartlang_finetuning"
    [papagei]="baselines.PaPaGei.run_papagei_finetuning"
)

while getopts "m:e:s:g:p:h" opt; do
  case ${opt} in
    m ) MODELS_TO_RUN="$OPTARG" ;;
    e ) EXPERIMENTS_TO_RUN="$OPTARG" ;;
    s ) SEEDS="$OPTARG" ;;
    g ) GPU_IDS="$OPTARG" ;;
    p ) BASE_PORT="$OPTARG" ;;
    h )
      echo "Usage: $0 -m \"model1 model2\" -e \"exp1 exp2\" [-s \"41 42 43\"] [-g \"0,1\"] [-p 29500]"
      exit 0
      ;;
    \? )
      echo "Invalid option: $OPTARG" 1>&2
      exit 1
      ;;
  esac
done

if [ -z "$MODELS_TO_RUN" ] || [ -z "$EXPERIMENTS_TO_RUN" ]; then
    echo "ERROR: Both -m (models) and -e (experiments) are required."
    echo "Usage: $0 -m \"encoder simclr\" -e \"bidmc_hr uci_sbp\" [-s \"41 42 43\"] [-g \"0,1\"]"
    exit 1
fi

IFS=',' read -ra GPU_ARRAY <<< "$GPU_IDS"
NPROC_PER_NODE=${#GPU_ARRAY[@]}

echo "================================================="
echo "Models      : $MODELS_TO_RUN"
echo "Experiments : $EXPERIMENTS_TO_RUN"
echo "Seeds       : $SEEDS"
echo "GPUs        : $GPU_IDS (nproc_per_node=${NPROC_PER_NODE})"
echo "================================================="

job_counter=0

for model in $MODELS_TO_RUN; do
    if [ -z "${MODEL_TO_SCRIPT[$model]:-}" ]; then
        echo "ERROR: Unknown model '$model'. Supported: ${!MODEL_TO_SCRIPT[*]}"
        exit 1
    fi
    script_module="${MODEL_TO_SCRIPT[$model]}"

    for experiment in $EXPERIMENTS_TO_RUN; do
        for seed in $SEEDS; do
            port=$((BASE_PORT + job_counter + 10))
            echo "--> [Job ${job_counter}] model=${model}, experiment=${experiment}, seed=${seed} @ localhost:${port}"

            CUDA_VISIBLE_DEVICES="${GPU_IDS}" \
            torchrun --nproc_per_node="${NPROC_PER_NODE}" \
                     --rdzv_endpoint="localhost:${port}" \
                     -m "${script_module}" \
                     hydra.job.chdir=True \
                     model="${model}" \
                     experiment="${experiment}" \
                     data.split_seed="${seed}"

            job_counter=$((job_counter + 1))
        done
    done
done

echo "================================================="
echo "Completed ${job_counter} fine-tuning jobs."
echo "================================================="
