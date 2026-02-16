#!/bin/bash
# ============================================================
# Stage 2b: 人声提取 + 智能切片 (MSST-WebUI)
# ============================================================
# 从完整歌曲中提取人声，并根据歌词时间戳进行智能切片
#
# 输入: 包含 metadata.json 的歌曲文件夹
# 输出: {song_folder}/stage1/*.flac
#
# Usage: bash run_2b_vocal_extract.sh [input_dir] [source_dir] [gpu_ids]
# Example: bash run_2b_vocal_extract.sh /path/to/processed /path/to/raw "0 1 2 3"
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR/MSST-WebUI"
source "$SCRIPT_DIR/.venv/bin/activate"

INPUT_DIR=${1:-/path/to/processed-dataset}
SOURCE_DIR=${2:-/path/to/raw-dataset}

if [ -z "$3" ]; then
    NUM_GPUS=$(python -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo "1")
    GPU_IDS=$(seq -s ' ' 0 $((NUM_GPUS - 1)))
else
    GPU_IDS="$3"
fi

echo "======================================================================"
echo "Stage 2b: Vocal Extraction + Smart Slicing"
echo "======================================================================"
echo "Input (metadata): ${INPUT_DIR}"
echo "Source (audio): ${SOURCE_DIR}"
echo "Output: {song_folder}/stage1/"
echo "GPUs: ${GPU_IDS}"
echo "Checkpoint: enabled (use --no_checkpoint to disable)"
echo "======================================================================"

python scripts/stage1_vocal_slice.py \
    --model_path pretrain/vocal_models/big_beta6x.ckpt \
    --config_path configs/vocal_models/big_beta6x.yaml \
    --input_dir "${INPUT_DIR}" \
    --source_dir "${SOURCE_DIR}" \
    --output_subdir stage1 \
    --device_ids ${GPU_IDS} \
    --pre_crop --pre_crop_padding 2.0 \
    --slice_threshold -40.0 \
    --slice_min_duration 2.0 \
    --slice_max_duration 20.0 \
    --output_format flac \
    --checkpoint_dir checkpoints \
    --debug
