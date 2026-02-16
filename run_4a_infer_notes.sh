#!/bin/bash
# ============================================================
# Stage 4a: 音高推理 (ROSVOT)
# ============================================================
# 使用 RMVPE 模型对音频进行音高推理，需要 GPU
#
# 输入: 含有字级时间戳的数据集目录
# 输出: 每首歌的音高标注
#
# Usage: bash run_4a_infer_notes.sh <data_dir> [gpu_ids]
# Example: bash run_4a_infer_notes.sh /path/to/filtered "0,1,2"
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR/ROSVOT"
source "$SCRIPT_DIR/.venv/bin/activate"
export PYTHONPATH="$SCRIPT_DIR/ROSVOT"

DATA_DIR=${1:?请指定数据集目录}
GPU_IDS=${2:-0}

echo "======================================================================"
echo "Stage 4a: 音高推理 (infer_notes)"
echo "======================================================================"
echo "Data: ${DATA_DIR}"
echo "GPUs: ${GPU_IDS}"
echo "======================================================================"

CUDA_VISIBLE_DEVICES=${GPU_IDS} python scripts/infer_notes.py --data_dir "${DATA_DIR}"
