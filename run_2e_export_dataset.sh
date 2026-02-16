#!/bin/bash
# ============================================================
# Stage 2e: 数据集导出 (MSST-WebUI)
# ============================================================
# 根据 SingMOS 分数筛选并导出高质量音频片段
#
# 输入: 含有 stage3/scores.json 的歌曲文件夹
# 输出: 过滤后的数据集（每首歌独立文件夹 + metadata.json）
#
# Usage: bash run_2e_export_dataset.sh <input_dir> <output_dir> [min_score]
# Example: bash run_2e_export_dataset.sh /path/to/processed /path/to/filtered 3.5
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR/MSST-WebUI"
source "$SCRIPT_DIR/.venv/bin/activate"

INPUT_DIR=${1:?请指定输入目录}
OUTPUT_DIR=${2:?请指定输出目录}
MIN_SCORE=${3:-3.5}

echo "======================================================================"
echo "Stage 2e: Export Filtered Dataset"
echo "======================================================================"
echo "Input: ${INPUT_DIR}"
echo "Output: ${OUTPUT_DIR}"
echo "Min Score: ${MIN_SCORE}"
echo "======================================================================"

python utils/export_filtered_dataset.py \
    "${INPUT_DIR}" \
    "${OUTPUT_DIR}" \
    --min-score "${MIN_SCORE}"
