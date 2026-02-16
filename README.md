# SingCrawl

English | [简体中文](README_zh.md)

A large-scale singing voice dataset construction pipeline for Singing Voice Synthesis (SVS) model training. Integrates web data crawling, audio processing, data cleaning, automatic alignment, and pitch annotation to transform raw online songs into high-quality SVS training data end-to-end.

## Pipeline Overview

```mermaid
flowchart LR
    A["🎵 CloudMusicApiCrawler<br/>Song Crawling + Metadata Collection"] --> B["🎤 MSST-WebUI<br/>Vocal Extraction + Dereverb + Quality Assessment"]
    B --> C["📝 SOFA<br/>Lyrics-Audio Forced Alignment<br/>Word-level Timestamps"]
    C --> D["🎼 ROSVOT<br/>Pitch Annotation + Note Quantization"]
    D --> E["📦 SVS Training Dataset"]
```

| Stage | Tool | Input | Output | Language |
|-------|------|-------|--------|----------|
| 1. Data Crawling | CloudMusicApiCrawler | NetEase Cloud Music API | Song audio + metadata (JSON) | Node.js |
| 2. Audio Processing | MSST-WebUI | Raw song audio | High-quality dry vocal segments (FLAC) | Python |
| 3. Lyrics Alignment | SOFA | Dry vocal audio + lyrics (SCP) | Word-level timestamps (TextGrid/JSON) | Python |
| 4. Pitch Annotation | ROSVOT | Dry vocal audio + word timestamps | Pitch/note annotations (JSON) | Python |

---

## Stage Details

### Stage 1: CloudMusicApiCrawler — Song Crawling

An efficient crawler based on the NetEase Cloud Music API, supporting batch retrieval of artist information, song metadata, and audio files.

```
getAllSinger.js → getSingerAllSong.js → getSongMeta.js → getAudio.js
   Artist list       Song ID list         Metadata         Audio download
```

**Key Features**:
- Filter artists by region/type/fan count
- Smart deduplication, word-level lyrics requirement, popularity/favorite filtering
- Resume from breakpoint, VIP song download, genre filtering

See [CloudMusicApiCrawler/README.MD](CloudMusicApiCrawler/README.MD) for details.

---

### Stage 2: MSST-WebUI — Audio Processing

A batch processing pipeline based on the MSST audio separation framework for extracting high-quality vocal segments from songs.

```
generate_clean_metadata.py → stage1_vocal_slice.sh → stage2_dereverb.sh → stage3_singmos.sh → export_filtered_dataset.py
      Metadata cleaning         Vocal extraction       Dereverberation     Quality assessment      Export high-quality samples
                                + smart slicing
```

**Key Features**:
- YRC word-level lyrics parsing and metadata cleaning
- MSST model vocal extraction + lyrics-timestamp-based smart slicing
- Mel-Band RoFormer dereverberation
- SingMOS objective quality scoring with threshold filtering
- Multi-GPU parallel + async I/O + checkpoint resume

See [MSST-WebUI/README.md](MSST-WebUI/README.md) for details.

---

### Stage 3: SOFA — Lyrics Alignment

A singing-oriented forced alignment tool that aligns lyrics text with audio to generate word-level timestamps.

**Key Features**:
- Multi-backbone architecture: UNet (default), ConvNeXt, Conformer
- Mixed training with weak-label/full-label/no-label data
- SCP format input, compatible with various dataset structures
- Batch inference + confidence estimation + low-confidence cleaning

See [SOFA/README.MD](SOFA/README.MD) for details.

---

### Stage 4: ROSVOT — Pitch Annotation

A robust singing voice transcription model that takes audio and word-level timestamps as input and outputs synchronized pitch annotations and quantized notes.

```
infer_notes.py → compute_notes.py
   Pitch inference    Note quantization
```

**Key Features**:
- ROSVOT model for pitch extraction
- BPM-based note duration quantization
- Multi-GPU parallel batch inference
- Supports with/without word boundary conditions

See [ROSVOT/README.md](ROSVOT/README.md) for details.

---

## Environment Setup

### Node.js (CloudMusicApiCrawler)

```bash
cd CloudMusicApiCrawler
npm install
```

### Python (MSST-WebUI / SOFA / ROSVOT)

The three Python tools share a single virtual environment, managed at the project root:

```bash
# In the SingCrawl root directory
uv sync
source .venv/bin/activate
```

> [!NOTE]
> All Python scripts should be run after activating the virtual environment in the project root directory.

### Model Downloads

The following pretrained model weights are large and need to be downloaded manually:

#### MSST-WebUI (Audio Processing)

Configuration files (`MSST-WebUI/configs/`) are included in the repository. Pretrained weights must be downloaded manually:

| Purpose | Model File | Path | Source |
|---------|-----------|------|--------|
| Vocal Extraction (Stage 2b) | `big_beta6x.ckpt` | `MSST-WebUI/pretrain/vocal_models/` | [HuggingFace (pcunwa)](https://huggingface.co/pcunwa/Mel-Band-Roformer-big/tree/main) |
| Dereverberation (Stage 2c) | `dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt` | `MSST-WebUI/pretrain/single_stem_models/` | [HuggingFace (MSST-WebUI)](https://huggingface.co/Sucial/MSST-WebUI/tree/main) |

> [!NOTE]
> These models were selected for their state-of-the-art separation performance. For alternative models, refer to the [MSST-WebUI GitHub repository](https://github.com/SUC-DriverOld/MSST-WebUI) and its [documentation](https://my.feishu.cn/wiki/JSp3wk7zuinvIXkIqSUcCXY1nKc).

#### SOFA (Lyrics Alignment)

Download pretrained checkpoints from [Google Drive](https://drive.google.com/drive/folders/17lB0-Tu_xzecg-CRJAP4bPv-rgsf9mBT?usp=sharing) and place them in `SOFA/ckpt/`. Specify the `.ckpt` path when running `run_3_align.sh`. See the [SOFA README](SOFA/README.MD) for training your own model.

#### ROSVOT (Pitch Annotation)

Download [checkpoints.zip](https://drive.google.com/file/d/1JNtNT37KiLq9uFQqHk7JFs-3trxd3bRh/view?usp=sharing) and unzip it under `ROSVOT/`:

| Model | Description | Path |
|-------|-------------|------|
| ROSVOT | MIDI extraction model | `ROSVOT/checkpoints/rosvot/` |
| RWBD | Word boundary prediction model | `ROSVOT/checkpoints/rwbd/` |
| RMVPE | Pitch extraction model | `ROSVOT/checkpoints/rmvpe/` |

> [!IMPORTANT]
> Make sure to download and place the required model weights before running any stage scripts.

---

## Quick Start

All stages can be executed via top-level scripts:

```bash
# Stage 1: Song Crawling
bash run_1a_get_singers.sh            # Get artist list
bash run_1b_get_songs.sh              # Get song ID list
bash run_1c_get_metadata.sh           # Get metadata (lyrics/BPM/genre)
bash run_1d_download_audio.sh         # Download audio files
bash run_1e_distribute_metadata.sh    # Distribute metadata to song folders

# Stage 2: Audio Processing Pipeline
bash run_2a_clean_metadata.sh <raw_dir> [clean_dir]
bash run_2b_vocal_extract.sh <clean_dir> <raw_dir> "0 1 2 3"
bash run_2c_dereverb.sh <clean_dir> "0 1 2 3"
bash run_2d_quality_assess.sh <clean_dir> "0 1 2"
bash run_2e_export_dataset.sh <clean_dir> <filtered_dataset> 3.5

# Stage 3: Lyrics Alignment
bash run_3_align.sh <filtered_dataset> [checkpoint]

# Stage 4: Pitch Annotation
bash run_4a_infer_notes.sh <filtered_dataset> "0,1,2"
bash run_4b_compute_notes.sh <filtered_dataset>
```

| Script | Description | Input | Output |
|--------|-------------|-------|--------|
| `run_1a_get_singers.sh` | Get artist list | singerConfig | singer.json |
| `run_1b_get_songs.sh` | Get song list | songConfig | songs.json |
| `run_1c_get_metadata.sh` | Metadata collection | songMetaConfig | song-meta.jsonl |
| `run_1d_download_audio.sh` | Audio download | audioConfig | audio files |
| `run_1e_distribute_metadata.sh` | Distribute metadata | download_history + jsonl | metadata.json |
| `run_2a_clean_metadata.sh` | Lyrics cleaning + export | Raw dataset | Cleaned dataset |
| `run_2b_vocal_extract.sh` | Vocal extraction + slicing | Cleaned dataset | `stage1/*.flac` |
| `run_2c_dereverb.sh` | Dereverberation | `stage1/` | `stage2/*.flac` |
| `run_2d_quality_assess.sh` | Quality assessment | `stage2/` | `stage3/scores.json` |
| `run_2e_export_dataset.sh` | Dataset export | Score data | Filtered dataset |
| `run_3_align.sh` | Lyrics alignment | Filtered dataset | TextGrid/JSON |
| `run_4a_infer_notes.sh` | Pitch inference (GPU) | Aligned data | Pitch annotations |
| `run_4b_compute_notes.sh` | Note quantization (CPU) | Pitch annotations | notes.json |

---

## Project Structure

```
SingCrawl/
├── run_1a_get_singers.sh             # Stage 1a: Get artist list
├── run_1b_get_songs.sh               # Stage 1b: Get song list
├── run_1c_get_metadata.sh            # Stage 1c: Get metadata
├── run_1d_download_audio.sh          # Stage 1d: Download audio
├── run_1e_distribute_metadata.sh     # Stage 1e: Distribute metadata
├── run_2a_clean_metadata.sh          # Stage 2a: Lyrics cleaning
├── run_2b_vocal_extract.sh           # Stage 2b: Vocal extraction
├── run_2c_dereverb.sh                # Stage 2c: Dereverberation
├── run_2d_quality_assess.sh          # Stage 2d: Quality assessment
├── run_2e_export_dataset.sh          # Stage 2e: Dataset export
├── run_3_align.sh                    # Stage 3: Lyrics alignment
├── run_4a_infer_notes.sh             # Stage 4a: Pitch inference
├── run_4b_compute_notes.sh           # Stage 4b: Note quantization
├── pyproject.toml                    # Unified Python environment
├── CloudMusicApiCrawler/             # Crawler tool (Node.js)
│   ├── crawler/                      # Core crawler scripts
│   ├── module/                       # NetEase Cloud Music API modules
│   └── util/                         # Request/encryption utilities
├── MSST-WebUI/                       # Audio processing tool (Python)
│   ├── scripts/                      # Batch processing Python scripts
│   ├── utils/                        # Utilities (metadata cleaning, SCP, export, etc.)
│   ├── inference/                    # Model inference core
│   ├── modules/                      # Audio separation models
│   ├── configs/                      # Model configs (included in repo)
│   └── pretrain/                     # Pretrained model weights (manual download)
├── SOFA/                             # Lyrics alignment tool (Python)
│   ├── modules/                      # Alignment models
│   ├── configs/                      # Training/inference configs
│   └── scripts/                      # Confidence analysis
└── ROSVOT/                           # Pitch annotation tool (Python)
    ├── scripts/                      # Pitch inference + note quantization
    ├── inference/                    # ROSVOT inference
    ├── modules/                      # Model architectures
    └── tasks/                        # Training tasks
```

## Acknowledgements

- [NeteaseCloudMusicApi](https://gitlab.com/Binaryify/NeteaseCloudMusicApi) — NetEase Cloud Music API
- [MSST-WebUI](https://github.com/SUC-DriverOld/MSST-WebUI) — Audio separation WebUI framework
- [SingMOS](https://github.com/South-Twilight/SingMOS) — Singing voice quality assessment
- [SOFA](https://github.com/qiuqiao/SOFA) — Singing-oriented forced alignment
- [ROSVOT](https://github.com/RickyL-2000/ROSVOT) — Robust singing voice transcription
- [NATSpeech](https://github.com/NATSpeech/NATSpeech) / [DiffSinger](https://github.com/MoonInTheRiver/DiffSinger)

## License

[GNU Affero General Public License v3.0 (AGPL-3.0)](LICENSE)
