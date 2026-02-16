#!/bin/bash
# ============================================================
# Stage 2a: 歌词清洗 + 元数据导出 (MSST-WebUI)
# ============================================================
# 清洗 YRC 逐字歌词，过滤非中文/元数据行，导出到新目录
#
# 输入: 爬虫输出的歌曲文件夹 (含 metadata.json)
# 输出: 清洗后的歌曲文件夹 (含 metadata.json, lyric 字段已清洗)
#
# Usage: bash run_2a_clean_metadata.sh <input_dir> [output_dir]
# Example: bash run_2a_clean_metadata.sh /path/to/raw-dataset /path/to/clean-dataset
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR/MSST-WebUI"
source "$SCRIPT_DIR/.venv/bin/activate"

INPUT_DIR=${1:?请指定输入目录 (爬虫输出)}
OUTPUT_DIR=${2:-}

echo "======================================================================"
echo "Stage 2a: 歌词清洗 + 元数据导出"
echo "======================================================================"
echo "Input: ${INPUT_DIR}"
if [ -n "${OUTPUT_DIR}" ]; then
    echo "Output: ${OUTPUT_DIR}"
else
    echo "Output: ${INPUT_DIR}-clean (默认)"
fi
echo "======================================================================"

if [ -n "${OUTPUT_DIR}" ]; then
    python utils/generate_clean_metadata.py --input_dir "${INPUT_DIR}" --output_dir "${OUTPUT_DIR}"
else
    python utils/generate_clean_metadata.py --input_dir "${INPUT_DIR}"
fi
