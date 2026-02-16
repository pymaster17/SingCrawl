#!/bin/bash
# ============================================================
# Stage 2d: 质量评估 (MSST-WebUI)
# ============================================================
# SingMOS 客观质量评分
#
# 输入: {song_folder}/stage2/*.flac
# 输出: {song_folder}/stage3/scores.json
#
# Usage: bash run_2d_quality_assess.sh [input_dir] [gpu_ids]
# Example: bash run_2d_quality_assess.sh /path/to/processed "0 1 2"
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR/MSST-WebUI"
source "$SCRIPT_DIR/.venv/bin/activate"

INPUT_DIR=${1:-/path/to/processed-dataset}

if [ -z "$2" ]; then
    NUM_GPUS=$(python -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo "1")
    GPU_IDS=$(seq -s ' ' 0 $((NUM_GPUS - 1)))
else
    GPU_IDS="$2"
fi

echo "======================================================================"
echo "Stage 2d: SingMOS Quality Evaluation"
echo "======================================================================"
echo "Input: ${INPUT_DIR}"
echo "Output: {song_folder}/stage3/scores.json"
echo "GPUs: ${GPU_IDS}"
echo "Checkpoint: enabled (use --no_checkpoint to disable)"
echo "======================================================================"

python scripts/stage3_singmos.py "${INPUT_DIR}" \
    --stages stage2:noreverb \
    --gpu-ids ${GPU_IDS} \
    --max-batch-seconds 320 \
    --max-batch-size 64 \
    --max-duration 30 \
    --checkpoint_dir checkpoints
