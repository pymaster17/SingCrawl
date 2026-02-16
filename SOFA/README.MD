# SOFA: Singing-Oriented Forced Aligner

English | [简体中文](README_zh.MD)

![example](example.png)

# Introduction

SOFA (Singing-Oriented Forced Aligner) is a forced alignment tool designed specifically for singing voice.

On singing data, SOFA has the following advantages over MFA (Montreal Forced Aligner):

* Easier installation
* Better performance
* Faster inference speed

# Key Improvements

This project includes several improvements over the original SOFA:

1.  **Simplified G2P**: Uses `pypinyin` by default for direct G2P, eliminating complex phoneme dictionary operations.
2.  **SCP Input Support**: Fully supports SCP format input, compatible with various dataset structures.
3.  **Mixed Training**: Supports mixed training with `full_label`, `weak_label`, and `no_label` data.
4.  **Multiple Inputs**: Supports multiple SCP files for each data type.
5.  **Large-scale Data Support**: Optimized `binarize` and `infer` processes with parallelization, supporting processing of millions of audio files.
6.  **Multi-Backbone Architecture**: Supports UNet (default), Conformer, and ConvNeXt backbones. Configure via `backbone_type` in training config.
7.  **InverseSquareRoot LR Scheduler**: Replaces OneCycleLR with linear warmup + inverse square root decay, configurable via `lr_warmup_steps`.
8.  **Alignment Metrics**: Validates with MeanIoU and VlabelerEditRatio (20ms/50ms tolerance) for full-label samples.
9.  **JSON Output**: Exports alignment results in GTSinger-compatible JSON format (`ph`, `ph_dur`, `word`, `word_dur`, `ph2word`).
10. **Checkpoint Management**: Uses Lightning `ModelCheckpoint` callback with `--resume_from` for resuming from specific checkpoints.
11. **Batch Inference Pipeline**: Two-step inference: binarize audio to HDF5, then batch infer for maximum throughput.

## Backbone Architectures

SOFA supports three backbone architectures, configurable via `backbone_type` in the training config:

| Backbone | Description | Characteristics |
|----------|-------------|-----------------|
| **UNet** (default) | Original SOFA architecture using `ResidualBasicBlock` | Fastest convergence; recommended for most use cases |
| **ConvNeXt** | UNet backbone with `ResidualBasicBlock` replaced by modern `ConvNeXt1DBlock` | Higher peak performance; more stable in late training with less fluctuation |
| **Conformer** | Experimental hybrid architecture with ConformerBlocks in deeper layers | Currently experimental; underperforms compared to UNet and ConvNeXt |

**Empirical findings** (large-scale weak-label + small-scale full-label training):
- **UNet** converges faster in early training, making it a strong default choice.
- **ConvNeXt** achieves better ultimate performance and exhibits more stable behavior in later training stages with smaller loss fluctuations.
- **Conformer** is experimental and not yet recommended for production use.

# How to Use

## Environment Setup

1. Use `git clone` to download the code
2. Install [uv](https://docs.astral.sh/uv/getting-started/installation/)
3. Sync dependencies (Python `3.10`, automatically managed by uv):
    ```bash
    uv sync
    ```
4. Activate the virtual environment:
    ```bash
    source .venv/bin/activate
    ```

## Inference

1. Download model file (`.ckpt`) from [pretrained model sharing](https://github.com/qiuqiao/SOFA/discussions/categories/pretrained-model-sharing)

2. Prepare SCP file (format: `<audio_path>|<lyrics>`):
   ```text
   # This is a comment
   /path/to/audio1.wav|lyrics text here
   /path/to/audio2.wav|more lyrics
   ```

3. Run inference:
   ```bash
   python infer.py -c checkpoint.ckpt --scp data.scp -of textgrid
   ```

### Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--ckpt`, `-c` | (Required) Model checkpoint path | - |
| `--scp`, `-s` | (Required) SCP file path | - |
| `--g2p`, `-g` | G2P converter | `Pypinyin` |
| `--out_formats`, `-of` | Output formats, comma-separated | `textgrid` |
| `--save_confidence` | Save confidence to JSONL file | `False` |
| `--confidence_out` | Confidence output path | `confidence.jsonl` |
| `--mode`, `-m` | Alignment mode (`force` or `match`) | `force` |

### Confidence Output

With `--save_confidence`, outputs JSONL format (one JSON per line):
```jsonl
{"path": "/path/to/audio1.wav", "confidence": 0.95}
{"path": "/path/to/audio2.wav", "confidence": 0.88}
```

Suitable for millions of files.

## ONNX Inference

```bash
pip install onnxruntime-gpu

python onnx_infer.py \
  --onnx /path/to/model.onnx \
  --scp data.scp \
  --g2p Pypinyin \
  --out_formats textgrid
```

## Training

1. Follow environment setup above

2. Prepare SCP data files:

   **weak_label.scp** (weak labels):
   ```text
   /path/to/audio1.wav|lyrics text here
   ```

   **full_label.scp** (full labels):
   ```text
   /path/to/audio1.wav|SP ph1 ph2 SP|0.1 0.05 0.1 0.05
   ```

3. Modify `configs/binarize_config.yaml`:
   ```yaml
   weak_label_scp: /path/to/weak_label.scp
   weak_label_format: text # supports "text" (lyrics) or "ph" (phonemes)
   full_label_scp: /path/to/full_label.scp
   g2p: Pypinyin
   ```

4. Binarize: `python binarize.py`

5. Train: `python train.py -p path_to_pretrained_model`

6. Visualize: `tensorboard --logdir=ckpt/`

## Export ONNX

```bash
python export_onnx.py --ckpt_path checkpoint.ckpt --onnx_path model.onnx
```

## Evaluation

```bash
python evaluate.py <PRED_DIR> <TARGET_DIR> -r -s
```

## G2P Modules

Default is `PypinyinG2P`, which converts Chinese characters to initial+final phonemes without dictionary.

See [G2P documentation](modules/g2p/readme_g2p.md) for details.
