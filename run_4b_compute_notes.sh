#!/bin/bash
# ============================================================
# Stage 4b: 音符量化 (ROSVOT)
# ============================================================
# 将音高推理结果量化为 MIDI 音符，纯 CPU 计算
#
# 输入: 含有音高标注的数据集目录
# 输出: 每首歌的 notes.json
#
# Usage: bash run_4b_compute_notes.sh <data_dir>
# Example: bash run_4b_compute_notes.sh /path/to/filtered
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR/ROSVOT"
source "$SCRIPT_DIR/.venv/bin/activate"
export PYTHONPATH="$SCRIPT_DIR/ROSVOT"

DATA_DIR=${1:?请指定数据集目录}

echo "======================================================================"
echo "Stage 4b: 音符量化 (compute_notes)"
echo "======================================================================"
echo "Data: ${DATA_DIR}"
echo "======================================================================"

python scripts/compute_notes.py --data_dir "${DATA_DIR}"
