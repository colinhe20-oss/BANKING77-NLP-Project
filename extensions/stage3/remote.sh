#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ "$(uname -s)" == Linux && "$1" =~ ^GPU-[a-fA-F0-9-]+$ ]]
umask 077
export CUDA_VISIBLE_DEVICES="$1" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
exec .venv/bin/python -B -u -m extensions.stage3.pipeline "$2" --worker "${3:-all}"
