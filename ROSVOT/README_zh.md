# ROSVOT: 鲁棒的歌声转录与 MIDI 提取

[English](README.md) | 简体中文

[![arXiv](https://img.shields.io/badge/arXiv-Paper-<COLOR>.svg)](https://arxiv.org/abs/2405.09940)

这是 [ROSVOT (ACL'24)](https://arxiv.org/abs/2405.09940) 的官方 PyTorch 实现，一个鲁棒的自动歌声转录 (AST) 模型，服务于歌声合成 (SVS)。我们提供了该方法的原始设计与实现，以及模型权重。**我们仍在持续改进此项目，如发现任何问题欢迎提 issue。**

## ROSVOT 的功能

1. **自动歌声转录**：将歌声波形转换为 MIDI 格式的音符事件序列。
2. **噪声/伴奏环境下的转录**：作为鲁棒 AST 模型，ROSVOT 可在噪声环境下工作，甚至可直接转录带伴奏的原始歌曲。
3. **音符-字词对齐**：如果提供了字边界（通常由 [MFA](https://github.com/MontrealCorpusTools/Montreal-Forced-Aligner) 或其他 ASR/强制对齐工具生成），输出的 MIDI 音符将与字时间戳对齐。
4. **多语言支持**：我们提供的 checkpoint 使用中文数据集训练，但经验表明在其他语言上同样表现良好。
5. **批量处理**：支持多进程并行转录和批量推理。
6. **内存友好**：采用内存高效的转录方式。

> 注意：此方法仍有很大改进空间！因此我们将继续优化，并在近期发布 2.0 版本。

## 依赖

ROSVOT 在 **Python 3.9**、**PyTorch 2.1.1**、**CUDA 11.8** 环境下测试。使用 `uv` 管理依赖。

环境配置：

```shell
uv sync
source .venv/bin/activate
export PYTHONPATH=.
```

> [!NOTE]
> 在 SingCrawl 项目中，Python 环境由根目录统一管理，详见[全局 README](../README_zh.md#环境配置)。

## 模型权重

预训练模型权重下载：[Google Drive](https://drive.google.com/file/d/1JNtNT37KiLq9uFQqHk7JFs-3trxd3bRh/view?usp=sharing)。下载 `checkpoints.zip` 后解压到项目根目录。

| 模型 | 说明 | 位置 |
|:---:|:---:|:---:|
| ROSVOT | MIDI 提取模型 | checkpoints/rosvot |
| RWBD | 字边界预测模型 | checkpoints/rwbd |
| RMVPE | 音高提取模型 | checkpoints/rmvpe |

注意：提供的 checkpoint 仅使用 [M4Singer](https://github.com/M4Singer/M4Singer) 训练，便于复现。

## 推理

提供单文件和批量推理两种方式，后者用于 SVS 任务的大规模数据标注。详细说明请运行 `python inference/rosvot.py --help` 或查看[源代码](inference/rosvot.py)。

单文件推理：

```shell
python inference/rosvot.py -o [结果输出目录] -p [音频文件路径]
```

添加 `--save_plot` 可保存可视化结果，添加 `-v` 可输出详细信息。此模式下自动启用字边界预测器。

批量推理需提供 `.json` 清单文件，包含音频路径列表。`.json` 文件应包含 `dict` 的列表，每个 `dict` 至少包含 `item_name` 和 `wav_fn` 两个属性。可选属性 `word_durs` 用于提供字边界信息。示例：

```json
[
  {
    "item_name": "Alto-1#newboy#0000",
    "wav_fn": "~/datasets/m4singer/Alto-1#newboy/0000.wav",
    "word_durs":  [0.1, 0.17, 0.65, 0.19, 0.33, 0.23, 0.14, 0.5, 0.5, 0.34, 0.49, 0.39, 0.39, 0.48, 0.1]
  }
]
```

批量推理命令：

```shell
CUDA_VISIBLE_DEVICES=[GPU编号] python inference/rosvot.py -o [结果输出目录] --metadata [清单文件路径]
```

使用 `--bsz` 和 `--max_tokens` 控制单 GPU 内存使用，`--ds_workers` 加速 CPU 端数据预处理。使用 `--apply_rwbd` 可覆盖字边界条件。

## 训练

### 数据准备

以 [M4Singer](https://github.com/M4Singer/M4Singer) 为例的数据预处理流程。下载并解压 M4Singer 数据集后，运行预处理脚本：

```shell
python scripts/prepare_m4singer.py --dir [M4Singer路径] --output data/processed/m4/metadata.json
```

生成清单文件后可开始二值化数据。先查看 [configs/rosvot.yaml](configs/rosvot.yaml) 中的 `test_prefixes` 配置。运行：

```shell
CUDA_VISIBLE_DEVICES=[GPU编号] python data_gen/run.py --config configs/rosvot.yaml
```

使用 [MUSAN](https://www.openslr.org/17/) 数据集进行噪声注入训练（可通过设置 `noise_prob` 为 0.0 禁用）。修改 [configs/musan.yaml](configs/musan.yaml) 中的 `raw_data_dir`，然后运行：

```shell
python data_gen/run.py --config configs/musan.yaml
```

### 训练

训练 MIDI 提取模型：

```shell
CUDA_VISIBLE_DEVICES=[GPU编号] python tasks/run.py --config configs/rosvot.yaml --exp_name [实验名称] --reset
```

训练字边界预测模型：

```shell
CUDA_VISIBLE_DEVICES=[GPU编号] python tasks/run.py --config configs/rwbd.yaml --exp_name [实验名称] --reset
```

## 附加数据处理工具

提供一组用于处理现有数据集的工具，推荐工作流程：

1. **数据清洗**：移除缺失 BPM 的样本。
2. **音高推理**：基于已有字边界生成音高标注。
3. **音符计算**：生成伪乐谱（音符标记）用于训练。

### 1. 清洗缺失 BPM

`scripts/clean_missing_bpm.py` 脚本扫描数据集，移除 `metadata.json` 中缺少有效 BPM 信息的歌曲目录。

```shell
# 预览（不实际删除）
python scripts/clean_missing_bpm.py --data_dir [数据集路径] --dry_run

# 实际删除
python scripts/clean_missing_bpm.py --data_dir [数据集路径]
```

### 2. 音高推理

`scripts/infer_notes.py` 使用 ROSVOT 模型进行推理，生成音高标注。输入音频文件和 TextGrid 文件（包含字边界），输出在 TextGrid 中添加 `pitch` 层。支持多 GPU 并行。

```shell
# 单 GPU
python scripts/infer_notes.py --data_dir [数据集路径]

# 多 GPU
CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/infer_notes.py --data_dir [数据集路径]
```

### 3. 音符计算

`scripts/compute_notes.py` 从音高时长和 BPM 计算伪乐谱（音符标记），将时长量化为离散音符值，生成 `label.json`。

```shell
python scripts/compute_notes.py --data_dir [数据集路径]
```

## 致谢

本实现使用了以下仓库的部分代码：
[NATSpeech](https://github.com/NATSpeech/NATSpeech),
[DiffSinger](https://github.com/MoonInTheRiver/DiffSinger)。

## 引用

如果本代码对您的研究有帮助，请引用我们的工作：

```bibtex
@misc{li2024robust,
      title={Robust Singing Voice Transcription Serves Synthesis}, 
      author={Ruiqi Li and Yu Zhang and Yongqi Wang and Zhiqing Hong and Rongjie Huang and Zhou Zhao},
      year={2024},
      eprint={2405.09940},
      archivePrefix={arXiv},
      primaryClass={eess.AS}
}
```

## 免责声明

禁止任何组织或个人在未经他人同意的情况下，使用本文提及的任何技术生成他人的语音/歌声，包括但不限于政府领导人、政治人物和名人。如不遵守此条款，可能违反版权法。
