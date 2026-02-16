#!/bin/bash
# ============================================================
# Stage 2c: 去混响 (MSST-WebUI)
# ============================================================
# 对人声切片进行去混响处理
#
# 输入: {song_folder}/stage1/*.flac
# 输出: {song_folder}/stage2/*.flac
#
# Usage: bash run_2c_dereverb.sh [input_dir] [gpu_ids]
# Example: bash run_2c_dereverb.sh /path/to/processed "0 1 2 3"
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
echo "Stage 2c: Dereverberation"
echo "======================================================================"
echo "Input: {song_folder}/stage1/"
echo "Output: {song_folder}/stage2/"
echo "GPUs: ${GPU_IDS}"
echo "Checkpoint: enabled (use --no_checkpoint to disable)"
echo "======================================================================"

python scripts/stage2_dereverb.py \
    --model_path pretrain/single_stem_models/dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt \
    --config_path configs/single_stem_models/dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt.yaml \
    --extract_stems noreverb \
    --input_dir "${INPUT_DIR}" \
    --input_subdir stage1 \
    --output_subdir stage2 \
    --device_ids ${GPU_IDS} \
    --output_format flac \
    --flac_bit_depth PCM_16 \
    --checkpoint_dir checkpoints \
    --mono
