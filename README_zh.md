# SingCrawl

[English](README.md) | 简体中文

面向歌声合成 (SVS) 模型训练的大规模歌声数据集构建流水线工具库。集成了网络数据爬取、音频处理、数据清洗、自动对齐和音高标注等功能，端到端地将原始网络歌曲转化为高质量的 SVS 训练数据。

## 流水线概览

```mermaid
flowchart LR
    A["🎵 CloudMusicApiCrawler<br/>歌曲爬取 + 元数据采集"] --> B["🎤 MSST-WebUI<br/>人声提取 + 去混响 + 质量评估"]
    B --> C["📝 SOFA<br/>歌词-音频强制对齐<br/>字级时间戳"]
    C --> D["🎼 ROSVOT<br/>音高标注 + 音符量化"]
    D --> E["📦 SVS 训练数据集"]
```

| 阶段 | 工具 | 输入 | 输出 | 语言 |
|------|------|------|------|------|
| 1. 数据爬取 | CloudMusicApiCrawler | 网易云音乐 API | 歌曲音频 + 元数据 (JSON) | Node.js |
| 2. 音频处理 | MSST-WebUI | 原始歌曲音频 | 高质量干声片段 (FLAC) | Python |
| 3. 歌词对齐 | SOFA | 干声音频 + 歌词文本 (SCP) | 字级时间戳 (TextGrid/JSON) | Python |
| 4. 音高标注 | ROSVOT | 干声音频 + 字级时间戳 | 音高/音符标注 (JSON) | Python |

---

## 各阶段详细说明

### 阶段 1: CloudMusicApiCrawler — 歌曲爬取

基于网易云音乐 API 的高效爬虫，支持批量抓取歌手信息、歌曲元数据和音频文件。

```
getAllSinger.js → getSingerAllSong.js → getSongMeta.js → getAudio.js
   歌手列表         歌曲ID列表           元数据采集        音频下载
```

**核心功能**:
- 按地区/类型/粉丝数筛选歌手
- 智能去重、逐字歌词要求、热度/红心过滤
- 断点续传、VIP 歌曲下载、风格过滤

详见 [CloudMusicApiCrawler/README_zh.MD](CloudMusicApiCrawler/README_zh.MD)

---

### 阶段 2: MSST-WebUI — 音频处理

基于 MSST 音频分离框架的批处理流水线，从歌曲中提取高质量人声片段。

```
generate_clean_metadata.py → stage1_vocal_slice.sh → stage2_dereverb.sh → stage3_singmos.sh → export_filtered_dataset.py
      元数据清洗                人声提取+智能切片          去混响处理          质量评估              导出高质量样本
```

**核心功能**:
- YRC 逐字歌词解析与元数据清洗
- MSST 模型人声提取 + 基于歌词时间戳的智能切片
- Mel-Band RoFormer 去混响
- SingMOS 客观质量评分与阈值筛选
- 多 GPU 并行 + 异步 I/O + 断点恢复

详见 [MSST-WebUI/README_zh.md](MSST-WebUI/README_zh.md)

---

### 阶段 3: SOFA — 歌词对齐

面向歌声的强制对齐工具，将歌词文本与音频对齐，生成字级时间戳。

**核心功能**:
- 多 Backbone 架构: UNet (默认)、ConvNeXt、Conformer
- 支持弱标签/全标签/无标签混合训练
- SCP 格式输入，兼容多种数据集结构
- 批量推理 + 置信度评估 + 低置信度清洗

详见 [SOFA/README_zh.MD](SOFA/README_zh.MD)

---

### 阶段 4: ROSVOT — 音高标注

鲁棒的歌声转录模型，输入音频和字级时间戳，输出同步的音高标注和量化音符。

```
infer_notes.py → compute_notes.py
   音高推理         音符量化
```

**核心功能**:
- ROSVOT 模型提取音高
- 基于 BPM 估算的音符时值量化
- 多 GPU 并行批量推理
- 支持有/无字边界条件

详见 [ROSVOT/README_zh.md](ROSVOT/README_zh.md)

---

## 环境配置

### Node.js (CloudMusicApiCrawler)

```bash
cd CloudMusicApiCrawler
npm install
```

### Python (MSST-WebUI / SOFA / ROSVOT)

三个 Python 工具共享同一个虚拟环境，在项目根目录下统一管理：

```bash
# 在 SingCrawl 根目录
uv sync
source .venv/bin/activate
```

> [!NOTE]
> 所有 Python 工具的脚本都应在项目根目录的虚拟环境激活后运行。

### 模型下载

以下预训练模型权重体积较大，需要手动下载并放置到对应目录中：

#### MSST-WebUI (音频处理)

配置文件 (`MSST-WebUI/configs/`) 已随仓库提供，预训练权重需手动下载：

| 用途 | 模型文件 | 放置路径 | 下载来源 |
|------|----------|----------|----------|
| 人声提取 (Stage 2b) | `big_beta6x.ckpt` | `MSST-WebUI/pretrain/vocal_models/` | [HuggingFace (pcunwa)](https://huggingface.co/pcunwa/Mel-Band-Roformer-big/tree/main) |
| 去混响 (Stage 2c) | `dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt` | `MSST-WebUI/pretrain/single_stem_models/` | [HuggingFace (MSST-WebUI)](https://huggingface.co/Sucial/MSST-WebUI/tree/main) |

> [!NOTE]
> 本项目选用上述模型是因为它们在各自任务上具有目前最优的分离性能。如需使用其他模型，可参考 [MSST-WebUI GitHub 仓库](https://github.com/SUC-DriverOld/MSST-WebUI) 及其[官方说明文档](https://my.feishu.cn/wiki/JSp3wk7zuinvIXkIqSUcCXY1nKc)。

#### SOFA (歌词对齐)

从 [Google Drive](https://drive.google.com/drive/folders/17lB0-Tu_xzecg-CRJAP4bPv-rgsf9mBT?usp=sharing) 下载预训练 checkpoint，放置到 `SOFA/ckpt/` 目录下，运行 `run_3_align.sh` 时通过参数指定 `.ckpt` 文件路径。也可参考 [SOFA README](SOFA/README_zh.MD) 自行训练模型。

#### ROSVOT (音高标注)

下载 [checkpoints.zip](https://drive.google.com/file/d/1JNtNT37KiLq9uFQqHk7JFs-3trxd3bRh/view?usp=sharing) 并解压到 `ROSVOT/` 目录下：

| 模型 | 说明 | 放置路径 |
|------|------|----------|
| ROSVOT | MIDI 提取模型 | `ROSVOT/checkpoints/rosvot/` |
| RWBD | 词边界预测模型 | `ROSVOT/checkpoints/rwbd/` |
| RMVPE | 音高提取模型 | `ROSVOT/checkpoints/rmvpe/` |

> [!IMPORTANT]
> 运行各阶段的脚本前，请确保已下载并放置所需的模型权重文件。

---

## 快速开始

所有阶段均可通过顶层脚本一键执行：

```bash
# 阶段 1: 歌曲爬取
bash run_1a_get_singers.sh            # 获取歌手列表
bash run_1b_get_songs.sh              # 获取歌曲ID列表
bash run_1c_get_metadata.sh           # 获取元数据 (歌词/BPM/风格)
bash run_1d_download_audio.sh         # 下载音频文件
bash run_1e_distribute_metadata.sh    # 分发元数据到歌曲文件夹

# 阶段 2: 音频处理流水线
bash run_2a_clean_metadata.sh <原始目录> [清洗目录]
bash run_2b_vocal_extract.sh <清洗目录> <原始目录> "0 1 2 3"
bash run_2c_dereverb.sh <清洗目录> "0 1 2 3"
bash run_2d_quality_assess.sh <清洗目录> "0 1 2"
bash run_2e_export_dataset.sh <清洗目录> <过滤数据集> 3.5

# 阶段 3: 歌词对齐
bash run_3_align.sh <过滤数据集> [checkpoint]

# 阶段 4: 音高标注
bash run_4a_infer_notes.sh <过滤数据集> "0,1,2"
bash run_4b_compute_notes.sh <过滤数据集>
```

| 脚本 | 说明 | 输入 | 输出 |
|------|------|------|------|
| `run_1a_get_singers.sh` | 获取歌手列表 | singerConfig | singer.json |
| `run_1b_get_songs.sh` | 获取歌曲列表 | songConfig | songs.json |
| `run_1c_get_metadata.sh` | 元数据采集 | songMetaConfig | song-meta.jsonl |
| `run_1d_download_audio.sh` | 音频下载 | audioConfig | audio files |
| `run_1e_distribute_metadata.sh` | 分发元数据 | download_history + jsonl | metadata.json |
| `run_2a_clean_metadata.sh` | 歌词清洗 + 导出 | 原始数据集 | 清洗后数据集 |
| `run_2b_vocal_extract.sh` | 人声提取 + 切片 | 清洗后数据集 | `stage1/*.flac` |
| `run_2c_dereverb.sh` | 去混响 | `stage1/` | `stage2/*.flac` |
| `run_2d_quality_assess.sh` | 质量评估 | `stage2/` | `stage3/scores.json` |
| `run_2e_export_dataset.sh` | 数据集导出 | 评分数据 | 过滤后数据集 |
| `run_3_align.sh` | 歌词对齐 | 过滤数据集 | TextGrid/JSON |
| `run_4a_infer_notes.sh` | 音高推理 (GPU) | 对齐数据 | 音高标注 |
| `run_4b_compute_notes.sh` | 音符量化 (CPU) | 音高标注 | notes.json |

---

## 项目结构

```
SingCrawl/
├── run_1a_get_singers.sh             # 阶段 1a: 获取歌手列表
├── run_1b_get_songs.sh               # 阶段 1b: 获取歌曲列表
├── run_1c_get_metadata.sh            # 阶段 1c: 获取元数据
├── run_1d_download_audio.sh          # 阶段 1d: 下载音频
├── run_1e_distribute_metadata.sh     # 阶段 1e: 分发元数据
├── run_2a_clean_metadata.sh          # 阶段 2a: 歌词清洗
├── run_2b_vocal_extract.sh           # 阶段 2b: 人声提取
├── run_2c_dereverb.sh                # 阶段 2c: 去混响
├── run_2d_quality_assess.sh          # 阶段 2d: 质量评估
├── run_2e_export_dataset.sh          # 阶段 2e: 数据集导出
├── run_3_align.sh                    # 阶段 3: 歌词对齐
├── run_4a_infer_notes.sh             # 阶段 4a: 音高推理
├── run_4b_compute_notes.sh           # 阶段 4b: 音符量化
├── pyproject.toml                    # 统一 Python 环境
├── CloudMusicApiCrawler/             # 爬虫工具 (Node.js)
│   ├── crawler/                      # 爬虫核心脚本
│   ├── module/                       # 网易云音乐 API 模块
│   └── util/                         # 请求/加密工具
├── MSST-WebUI/                       # 音频处理工具 (Python)
│   ├── scripts/                      # 批处理 Python 脚本
│   ├── utils/                        # 工具 (元数据清洗, SCP, 导出等)
│   ├── inference/                    # 模型推理核心
│   ├── modules/                      # 音频分离模型
│   ├── configs/                      # 模型配置文件 (随仓库提供)
│   └── pretrain/                     # 预训练模型权重 (需手动下载)
├── SOFA/                             # 歌词对齐工具 (Python)
│   ├── modules/                      # 对齐模型
│   ├── configs/                      # 训练/推理配置
│   └── scripts/                      # 置信度分析
└── ROSVOT/                           # 音高标注工具 (Python)
    ├── scripts/                      # 音高推理 + 音符量化
    ├── inference/                    # ROSVOT 推理
    ├── modules/                      # 模型架构
    └── tasks/                        # 训练任务
```

## 致谢

- [NeteaseCloudMusicApi](https://gitlab.com/Binaryify/NeteaseCloudMusicApi) — 网易云音乐 API
- [MSST-WebUI](https://github.com/SUC-DriverOld/MSST-WebUI) — 音频分离 WebUI 框架
- [SingMOS](https://github.com/South-Twilight/SingMOS) — 歌声质量评估
- [SOFA](https://github.com/qiuqiao/SOFA) — 歌声强制对齐
- [ROSVOT](https://github.com/RickyL-2000/ROSVOT) — 鲁棒歌声转录
- [NATSpeech](https://github.com/NATSpeech/NATSpeech) / [DiffSinger](https://github.com/MoonInTheRiver/DiffSinger)

## License

[GNU Affero General Public License v3.0 (AGPL-3.0)](LICENSE)
