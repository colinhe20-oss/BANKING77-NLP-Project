#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME="$PWD/.cache/huggingface"
export PATH="$PWD/.venv/bin:$PATH" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export CUDA_DEVICE_ORDER=PCI_BUS_ID
umask 077
name=$1
gpu=$2
shift 2
[[ "$name" =~ ^[A-Za-z0-9_-]+$ && "$gpu" =~ ^GPU-[0-9a-f-]+$ ]]
[[ ! -e "logs/$name.log" ]]
exec 9>logs/experiment.lock
flock -n 9
export CUDA_VISIBLE_DEVICES="$gpu"
{
  echo "start=$(date -Is) host=$(hostname) pid=$$ gpu=$gpu"
  printf 'python -B -u '
  printf '%q ' "$@"; echo
  nvidia-smi --query-gpu=index,name,uuid,memory.free,utilization.gpu --format=csv
  python -B -u "$@"
  echo "finish=$(date -Is)"
} > "logs/$name.log" 2>&1
