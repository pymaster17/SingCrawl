#!/bin/bash
# ============================================================
# Stage 3: 歌词对齐 (SOFA)
# ============================================================
# 将歌词与音频对齐，生成字级时间戳
#
# 步骤:
#   1. 生成 SCP 文件 (SOFA scripts)
#   2. Binarize 预处理数据
#   3. 执行对齐推理
#
# Usage: bash run_3_align.sh <dataset_dir> <checkpoint>
# Example: bash run_3_align.sh /path/to/filtered ckpt/model.ckpt
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/.venv/bin/activate"

DATASET_DIR=${1:?请指定数据集目录}
CKPT=${2:?请指定checkpoint文件路径}

echo "======================================================================"
echo "Stage 3: Forced Alignment (SOFA)"
echo "======================================================================"
echo "Dataset: ${DATASET_DIR}"
echo "Checkpoint: ${CKPT}"
echo "======================================================================"

cd "$SCRIPT_DIR/SOFA"

# Step 1: 生成 SCP 文件
echo "[Step 1/3] 生成 SCP 文件..."
python scripts/generate_scp.py "${DATASET_DIR}" -o cloudmusic.scp --absolute-path

# Step 2: Binarize (预处理 Mel 频谱等)
echo "[Step 2/3] Binarize 预处理..."
python binarize_for_infer.py

# Step 3: 执行对齐推理
echo "[Step 3/3] 执行对齐推理..."
sed -i "s|^ckpt:.*|ckpt: ${CKPT}|" configs/infer_config.yaml
python infer.py -c configs/infer_config.yaml
