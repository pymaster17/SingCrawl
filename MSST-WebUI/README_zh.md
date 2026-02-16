# Singing Voice Dataset Processing Pipeline

[English](README.md) | 简体中文

基于 [MSST-WebUI](https://github.com/SUC-DriverOld/MSST-WebUI) 音频分离框架，构建的**大规模歌曲数据集批处理工具链**。用于从网络爬取的歌曲音频中自动提取高质量人声片段，形成可用于下游歌声合成（SVS）训练的数据集。

## 关于 MSST-WebUI

[MSST-WebUI](https://github.com/SUC-DriverOld/MSST-WebUI) 是 [Music-Source-Separation-Training (MSST)](https://github.com/ZFTurbo/Music-Source-Separation-Training) 的 WebUI 前端，支持多种音源分离模型（MSST 模型、VR 模型等）的推理，并提供预设处理流程、模型安装、MIDI 提取等功能。本项目复用其模型推理能力，新增了面向大规模数据集的批处理 Pipeline。

## 新增功能：批处理 Pipeline

### Pipeline 总览

```
generate_clean_metadata.py → stage1_vocal_slice.sh → stage2_dereverb.sh → stage3_singmos.sh → export_filtered_dataset.py
        元数据清洗             人声提取 + 智能切片        去混响处理           质量评估             高质量样本导出
```

```mermaid
flowchart LR
    A[原始歌曲数据集] --> B[元数据清洗]
    B --> C["Stage 1<br/>人声提取 + 智能切片"]
    C --> D["Stage 2<br/>去混响"]
    D --> E["Stage 3<br/>SingMOS 质量评估"]
    E --> F{分数分析 &<br/>阈值设定}
    F --> G[高质量样本导出]
```

### 各阶段详细说明

#### 0. 元数据清洗 — `utils/generate_clean_metadata.py`

从歌曲原始元数据（如网易云音乐 `metadata.json`）中清洗歌词信息，生成结构相同的干净数据集。

- 解析 YRC 逐字歌词，生成句级（`coarseLyric`）和词级（`fineLyric`）两种粒度的歌词
- 过滤非歌词内容（作曲/编曲信息、版权声明等）
- 移除无用字段（`plLevel`、`lrc`、`yrc`）

```bash
python utils/generate_clean_metadata.py --input_dir cloudmusic-sample --output_dir cloudmusic-sample-clean
```

---

#### 1. 人声提取 + 智能切片 — `scripts/stage1_vocal_slice.sh`

调用音频分离模型提取人声音轨，并结合歌词时间戳对音频进行智能切片。

- **人声提取**：使用 MSST 模型将伴奏与人声分离
- **智能切片** (`utils/smart_slicer.py`)：结合歌词时间戳、RMS 能量和基频 (F0) 特征，对切分点进行精细调整，避免在词中间切断
- **多 GPU 并行**：支持指定多个 GPU 并行处理
- **异步 I/O**：后台预加载与异步保存，最大化 GPU 利用率

```bash
bash scripts/stage1_vocal_slice.sh <input_dir> <source_dir> [gpu_ids]
# 示例
bash scripts/stage1_vocal_slice.sh cloudmusic-clean cloudmusic "0 1 2 3"
```

输出：`{song_folder}/stage1/*.flac`

---

#### 2. 去混响 — `scripts/stage2_dereverb.sh`

使用去混响模型去除 Stage 1 人声切片中残留的房间混响。

- 使用 Mel-Band RoFormer 去混响模型
- 多 GPU 并行 + 异步 I/O
- 输出单声道 16-bit FLAC

```bash
bash scripts/stage2_dereverb.sh <input_dir> [gpu_ids]
# 示例
bash scripts/stage2_dereverb.sh cloudmusic-clean "0 1 2 3"
```

输出：`{song_folder}/stage2/*.flac`

---

#### 3. SingMOS 质量评估 — `scripts/stage3_singmos.sh`

使用 [SingMOS](https://github.com/South-Twilight/SingMOS) 模型对 Stage 2 的音频进行客观质量评分（1–5 分）。

- 动态 batch：按音频时长排序组 batch，减少 padding 浪费
- 多 GPU 并行推理
- 逐歌曲保存评分结果

```bash
bash scripts/stage3_singmos.sh <input_dir> [gpu_ids]
# 示例
bash scripts/stage3_singmos.sh cloudmusic-clean "0 1 2"
```

输出：`{song_folder}/stage3/scores.json`

---

#### 4. 分数分析与阈值设定

两个辅助工具帮助分析 SingMOS 评分分布，确定筛选阈值：

| 工具 | 功能 |
|------|------|
| `utils/analyze_singmos.py` | 统计分数分布、生成直方图、按质量等级分类 |
| `utils/sample_by_score.py` | 从各分数段采样音频供人工试听，辅助设定阈值 |

```bash
# 分析分数分布
python utils/analyze_singmos.py <input_dir> --plot

# 分层采样试听
python utils/sample_by_score.py <input_dir> <output_dir> --samples_per_tier 10
```

---

#### 5. 高质量样本导出 — `utils/export_filtered_dataset.py`

根据 SingMOS 评分，将超过阈值的高质量音频片段导出到新目录，形成最终数据集。

- 按分数阈值筛选有效片段
- 保留元数据（歌曲信息、歌词等）
- 多线程并行复制
- 支持 dry-run 预览

```bash
python utils/export_filtered_dataset.py <input_dir> <output_dir> --min_score 3.5 --stage_key stage2:noreverb
```

---

### 断点恢复 — `utils/checkpoint.py`

Stage 1、2、3 均内置断点恢复机制 (`CheckpointManager`)，适用于大规模数据集的长时间处理：

- 自动记录已完成的任务，程序中断后重新运行即可从上次位置继续
- 基于输入目录和阶段名生成唯一 checkpoint ID
- 定期自动保存（原子写入），减少异常中断时的进度丢失
- 线程安全，支持多 GPU worker 并发写入

```bash
# 断点恢复（默认行为，无需额外参数）
bash scripts/stage1_vocal_slice.sh ...

# 禁用断点恢复
python scripts/stage1_vocal_slice.py ... --no_checkpoint

# 重置断点，从头开始
python scripts/stage1_vocal_slice.py ... --reset_checkpoint
```

## 项目结构

```
MSST-WebUI/
├── scripts/
│   ├── stage1_vocal_slice.py    # Stage 1: 人声提取 + 智能切片
│   ├── stage1_vocal_slice.sh    # Stage 1 启动脚本
│   ├── stage2_dereverb.py       # Stage 2: 去混响
│   ├── stage2_dereverb.sh       # Stage 2 启动脚本
│   ├── stage3_singmos.py        # Stage 3: SingMOS 质量评估
│   └── stage3_singmos.sh        # Stage 3 启动脚本
├── utils/
│   ├── generate_clean_metadata.py  # 元数据清洗
│   ├── smart_slicer.py             # 智能切片算法
│   ├── checkpoint.py               # 断点恢复管理器
│   ├── analyze_singmos.py          # SingMOS 分数统计分析
│   ├── sample_by_score.py          # 分层采样工具
│   └── export_filtered_dataset.py  # 高质量样本导出
├── inference/                   # MSST 模型推理（原有）
├── configs/                     # 模型配置文件（已随仓库提供）
│   ├── vocal_models/            #   人声提取模型配置
│   └── single_stem_models/      #   去混响模型配置
└── pretrain/                    # 预训练模型权重（需手动下载）
    ├── vocal_models/            #   人声提取模型
    └── single_stem_models/      #   去混响模型
```

## 模型下载

模型配置文件 (`configs/`) 已随仓库提供，但预训练权重文件体积较大，**需要手动下载**并放置到 `pretrain/` 对应子目录中。

### 所需模型

| 用途 | 模型文件 | 放置路径 | 下载来源 |
|------|----------|----------|----------|
| 人声提取 (Stage 1) | `big_beta6x.ckpt` | `pretrain/vocal_models/` | [HuggingFace (pcunwa)](https://huggingface.co/pcunwa/Mel-Band-Roformer-big/tree/main) |
| 去混响 (Stage 2) | `dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt` | `pretrain/single_stem_models/` | [HuggingFace (MSST-WebUI)](https://huggingface.co/Sucial/MSST-WebUI/tree/main) |

> [!NOTE]
> 本项目选用上述模型是因为它们在各自任务上具有目前最优的分离性能。如需使用其他模型，可参考 [MSST-WebUI GitHub 仓库](https://github.com/SUC-DriverOld/MSST-WebUI) 及其[官方说明文档](https://my.feishu.cn/wiki/JSp3wk7zuinvIXkIqSUcCXY1nKc)。

下载后将 `.ckpt` 文件放置到上表所示的对应目录即可。

## 环境配置

本项目使用 SingCrawl 根目录下的统一 Python 虚拟环境，无需单独配置：

```bash
# 在 SingCrawl 根目录
uv sync
source .venv/bin/activate
```

详见[全局 README](../README_zh.md#环境配置)。

## 致谢

- [MSST-WebUI](https://github.com/SUC-DriverOld/MSST-WebUI) — 音频分离 WebUI 框架
- [Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training) — 音源分离模型训练
- [SingMOS](https://github.com/South-Twilight/SingMOS) — 歌声质量评估模型
- [Ultimate Vocal Remover](https://github.com/Anjok07/ultimatevocalremovergui) — 人声分离工具
