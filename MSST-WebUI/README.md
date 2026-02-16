# Singing Voice Dataset Processing Pipeline

English | [简体中文](README_zh.md)

A **large-scale song dataset batch processing toolkit** built on the [MSST-WebUI](https://github.com/SUC-DriverOld/MSST-WebUI) audio separation framework. Automatically extracts high-quality vocal segments from web-crawled song audio to build datasets for downstream Singing Voice Synthesis (SVS) training.

## About MSST-WebUI

[MSST-WebUI](https://github.com/SUC-DriverOld/MSST-WebUI) is a WebUI frontend for [Music-Source-Separation-Training (MSST)](https://github.com/ZFTurbo/Music-Source-Separation-Training), supporting inference with multiple source separation models (MSST models, VR models, etc.) and providing preset processing workflows, model installation, MIDI extraction, and more. This project reuses its model inference capabilities and adds a batch processing pipeline for large-scale datasets.

## Batch Processing Pipeline

### Pipeline Overview

```
generate_clean_metadata.py → stage1_vocal_slice.sh → stage2_dereverb.sh → stage3_singmos.sh → export_filtered_dataset.py
      Metadata cleaning       Vocal extraction +      Dereverberation    Quality assessment    Export high-quality samples
                               smart slicing
```

```mermaid
flowchart LR
    A[Raw Song Dataset] --> B[Metadata Cleaning]
    B --> C["Stage 1<br/>Vocal Extraction + Smart Slicing"]
    C --> D["Stage 2<br/>Dereverberation"]
    D --> E["Stage 3<br/>SingMOS Quality Assessment"]
    E --> F{Score Analysis &<br/>Threshold Setting}
    F --> G[High-Quality Sample Export]
```

### Stage Details

#### 0. Metadata Cleaning — `utils/generate_clean_metadata.py`

Cleans lyrics information from raw song metadata (e.g., NetEase Cloud Music `metadata.json`) and generates a structurally identical clean dataset.

- Parses YRC word-level lyrics, generating sentence-level (`coarseLyric`) and word-level (`fineLyric`) lyrics
- Filters non-lyric content (composer/arranger info, copyright notices, etc.)
- Removes unnecessary fields (`plLevel`, `lrc`, `yrc`)

```bash
python utils/generate_clean_metadata.py --input_dir cloudmusic-sample --output_dir cloudmusic-sample-clean
```

---

#### 1. Vocal Extraction + Smart Slicing — `scripts/stage1_vocal_slice.sh`

Extracts vocal tracks using audio separation models and performs smart slicing based on lyrics timestamps.

- **Vocal Extraction**: Uses MSST models to separate accompaniment from vocals
- **Smart Slicing** (`utils/smart_slicer.py`): Combines lyrics timestamps, RMS energy, and F0 features to fine-tune split points, avoiding mid-word cuts
- **Multi-GPU Parallel**: Supports specifying multiple GPUs for parallel processing
- **Async I/O**: Background preloading and async saving to maximize GPU utilization

```bash
bash scripts/stage1_vocal_slice.sh <input_dir> <source_dir> [gpu_ids]
# Example
bash scripts/stage1_vocal_slice.sh cloudmusic-clean cloudmusic "0 1 2 3"
```

Output: `{song_folder}/stage1/*.flac`

---

#### 2. Dereverberation — `scripts/stage2_dereverb.sh`

Removes residual room reverb from Stage 1 vocal segments using a dereverberation model.

- Uses Mel-Band RoFormer dereverberation model
- Multi-GPU parallel + async I/O
- Outputs mono 16-bit FLAC

```bash
bash scripts/stage2_dereverb.sh <input_dir> [gpu_ids]
# Example
bash scripts/stage2_dereverb.sh cloudmusic-clean "0 1 2 3"
```

Output: `{song_folder}/stage2/*.flac`

---

#### 3. SingMOS Quality Assessment — `scripts/stage3_singmos.sh`

Uses the [SingMOS](https://github.com/South-Twilight/SingMOS) model to score Stage 2 audio quality objectively (1–5 scale).

- Dynamic batching: sorts audio by duration to reduce padding waste
- Multi-GPU parallel inference
- Per-song score saving

```bash
bash scripts/stage3_singmos.sh <input_dir> [gpu_ids]
# Example
bash scripts/stage3_singmos.sh cloudmusic-clean "0 1 2"
```

Output: `{song_folder}/stage3/scores.json`

---

#### 4. Score Analysis & Threshold Setting

Two utilities help analyze SingMOS score distributions and determine filtering thresholds:

| Tool | Function |
|------|----------|
| `utils/analyze_singmos.py` | Score distribution statistics, histogram generation, quality tier classification |
| `utils/sample_by_score.py` | Stratified audio sampling for manual listening, threshold determination |

```bash
# Analyze score distribution
python utils/analyze_singmos.py <input_dir> --plot

# Stratified sampling for listening
python utils/sample_by_score.py <input_dir> <output_dir> --samples_per_tier 10
```

---

#### 5. High-Quality Sample Export — `utils/export_filtered_dataset.py`

Exports audio segments exceeding the score threshold to a new directory, forming the final dataset.

- Score threshold filtering
- Metadata preservation (song info, lyrics, etc.)
- Multi-threaded parallel copying
- Dry-run preview support

```bash
python utils/export_filtered_dataset.py <input_dir> <output_dir> --min_score 3.5 --stage_key stage2:noreverb
```

---

### Checkpoint Resume — `utils/checkpoint.py`

Stages 1, 2, and 3 include built-in checkpoint resume (`CheckpointManager`), designed for long-running processing of large-scale datasets:

- Automatically records completed tasks; resume from last position on restart
- Generates unique checkpoint IDs based on input directory and stage name
- Periodic auto-save (atomic writes) to minimize progress loss on crashes
- Thread-safe, supports concurrent writes from multiple GPU workers

```bash
# Checkpoint resume (default behavior, no extra arguments)
bash scripts/stage1_vocal_slice.sh ...

# Disable checkpoint resume
python scripts/stage1_vocal_slice.py ... --no_checkpoint

# Reset checkpoint, start from scratch
python scripts/stage1_vocal_slice.py ... --reset_checkpoint
```

## Project Structure

```
MSST-WebUI/
├── scripts/
│   ├── stage1_vocal_slice.py    # Stage 1: Vocal extraction + smart slicing
│   ├── stage1_vocal_slice.sh    # Stage 1 launch script
│   ├── stage2_dereverb.py       # Stage 2: Dereverberation
│   ├── stage2_dereverb.sh       # Stage 2 launch script
│   ├── stage3_singmos.py        # Stage 3: SingMOS quality assessment
│   └── stage3_singmos.sh        # Stage 3 launch script
├── utils/
│   ├── generate_clean_metadata.py  # Metadata cleaning
│   ├── smart_slicer.py             # Smart slicing algorithm
│   ├── checkpoint.py               # Checkpoint resume manager
│   ├── analyze_singmos.py          # SingMOS score analysis
│   ├── sample_by_score.py          # Stratified sampling tool
│   └── export_filtered_dataset.py  # High-quality sample export
├── inference/                   # MSST model inference (original)
├── configs/                     # Model configs (included in repo)
│   ├── vocal_models/            #   Vocal extraction model configs
│   └── single_stem_models/      #   Dereverberation model configs
└── pretrain/                    # Pretrained model weights (manual download)
    ├── vocal_models/            #   Vocal extraction models
    └── single_stem_models/      #   Dereverberation models
```

## Model Downloads

Model configuration files (`configs/`) are included in the repository, but pretrained weight files are large and **must be downloaded manually** and placed in the corresponding `pretrain/` subdirectories.

### Required Models

| Purpose | Model File | Path | Source |
|---------|-----------|------|--------|
| Vocal Extraction (Stage 1) | `big_beta6x.ckpt` | `pretrain/vocal_models/` | [HuggingFace (pcunwa)](https://huggingface.co/pcunwa/Mel-Band-Roformer-big/tree/main) |
| Dereverberation (Stage 2) | `dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt` | `pretrain/single_stem_models/` | [HuggingFace (MSST-WebUI)](https://huggingface.co/Sucial/MSST-WebUI/tree/main) |

> [!NOTE]
> These models were selected for their state-of-the-art separation performance. For alternative models, refer to the [MSST-WebUI GitHub repository](https://github.com/SUC-DriverOld/MSST-WebUI) and its [documentation](https://my.feishu.cn/wiki/JSp3wk7zuinvIXkIqSUcCXY1nKc).

Place the downloaded `.ckpt` files in the corresponding directories shown above.

## Environment Setup

This project uses the unified Python virtual environment in the SingCrawl root directory — no separate setup needed:

```bash
# In the SingCrawl root directory
uv sync
source .venv/bin/activate
```

See the [global README](../README.md#environment-setup) for details.

## Acknowledgements

- [MSST-WebUI](https://github.com/SUC-DriverOld/MSST-WebUI) — Audio separation WebUI framework
- [Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training) — Music source separation model training
- [SingMOS](https://github.com/South-Twilight/SingMOS) — Singing voice quality assessment model
- [Ultimate Vocal Remover](https://github.com/Anjok07/ultimatevocalremovergui) — Vocal removal tool
