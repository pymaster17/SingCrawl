# SOFA: Singing-Oriented Forced Aligner

[English](README.MD) | 简体中文

![example](example.png)

# 介绍

SOFA（Singing-Oriented Forced Aligner）是一个专为歌声设计的强制对齐器，同时也兼容非歌声的对齐。

在歌声数据上，相比于 MFA（Montreal Forced Aligner），SOFA 具有以下优点：

* 容易安装
* 效果更好
* 推理速度更快

# 项目改进

本项目在原版 SOFA 的基础上进行了以下改进：

1. **G2P 流程简化**：统一使用 `pypinyin` 直接进行 G2P，无需配置字典。
2. **SCP 输入支持**：全面支持 SCP 格式输入，兼容各种数据集文件结构。
3. **混合数据训练**：支持 `full_label`（全标注）、`weak_label`（弱标注）和 `no_label`（无标注）数据的混合训练。
4. **多数据集输入**：每种数据类型均支持同时输入多个 SCP 文件。
5. **大规模数据支持**：并行优化了 `binarize` 和 `infer` 流程，支持百万级音频文件的处理。
6. **配置文件驱动**：推理流程使用 YAML 配置文件，便于批量处理和参数管理。
7. **多 Backbone 架构**：支持 UNet（默认）、Conformer、ConvNeXt 三种 backbone。通过训练配置中的 `backbone_type` 选择。
8. **InverseSquareRoot 学习率调度器**：替代 OneCycleLR，采用线性预热 + 逆平方根衰减，通过 `lr_warmup_steps` 配置。
9. **对齐度量指标**：验证时计算 MeanIoU 和 VlabelerEditRatio（20ms/50ms 容差），用于评估全标注样本的对齐质量。
10. **JSON 输出格式**：支持导出 GTSinger 兼容的 JSON 格式（`ph`、`ph_dur`、`word`、`word_dur`、`ph2word`）。
11. **Checkpoint 管理**：使用 Lightning `ModelCheckpoint` 回调，支持 `--resume_from` 从指定检查点恢复训练。
12. **批量推理流水线**：两步推理流程——先将音频二值化为 HDF5，再批量推理，最大化吞吐量。

## Backbone 架构选择

SOFA 支持三种 backbone 架构，可通过训练配置中的 `backbone_type` 进行选择：

| Backbone | 说明 | 特点 |
|----------|------|------|
| **UNet**（默认） | SOFA 原生架构，使用 `ResidualBasicBlock` | 收敛速度最快，适用于大多数场景 |
| **ConvNeXt** | 在 UNet 基础上将 `ResidualBasicBlock` 替换为更现代的 `ConvNeXt1DBlock` | 极限性能更强，训练后期更稳定，波动更小 |
| **Conformer** | 试验性混合架构，深层使用 ConformerBlock | 目前为试验性架构，性能不如前两者 |

**实验结论**（大规模弱标签 + 小规模全标签训练场景）：
- **UNet** 在训练早期收敛更快，适合作为默认选择。
- **ConvNeXt** 的极限性能更强，且在训练后期表现更加稳定，loss 波动较小。
- **Conformer** 目前仅为试验性架构，暂不建议用于生产环境。

# 使用方法

## 环境配置

1. 使用 `git clone` 下载本仓库的代码
2. 安装 [uv](https://docs.astral.sh/uv/getting-started/installation/)
3. 同步依赖（Python `3.10`，由 uv 自动管理）：
    ```bash
    uv sync
    ```
4. 激活虚拟环境：
    ```bash
    source .venv/bin/activate
    ```

## 推理（批量处理）

推理流程分为两步：**数据预处理（Binarize）** 和 **批量推理（Infer）**。

### 步骤 1：数据预处理

1. 准备 SCP 文件（格式：`<音频路径>|<歌词文本>`）：
   ```text
   # 这是注释
   /path/to/audio1.wav|感受停在我发端的指尖
   /path/to/audio2.wav|你好世界
   ```

2. 修改 `configs/infer_binarize_config.yaml`：
   ```yaml
   scp: /path/to/your.scp
   output: /path/to/output.h5py
   max_length: 45  # 最大音频长度（秒）
   ```

3. 执行预处理：
   ```bash
   python binarize_for_infer.py -c configs/infer_binarize_config.yaml
   ```

### 步骤 2：批量推理

1. 修改 `configs/batch_infer_config.yaml`：
   ```yaml
   ckpt: /path/to/checkpoint.ckpt
   data: /path/to/output.h5py  # 步骤1生成的HDF5文件
   mode: force
   out_formats: textgrid
   ap_detector: LoudnessSpectralcentroidAPDetector
   save_confidence: false
   ```

2. 执行推理：
   ```bash
   python infer.py -c configs/batch_infer_config.yaml
   ```

### 配置参数说明

#### `infer_binarize_config.yaml`（预处理配置）

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `scp` | （必须）SCP 文件路径 | - |
| `output` | （必须）输出 HDF5 文件路径 | - |
| `max_length` | 最大音频长度（秒），超过则跳过 | `45` |
| `num_workers` | 数据加载线程数 | `16` |
| `batch_size` | 批处理大小 | `32` |

#### `batch_infer_config.yaml`（推理配置）

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `ckpt` | （必须）模型权重路径 | - |
| `data` | （必须）HDF5 数据文件路径 | - |
| `mode` | 对齐模式（`force` 或 `match`） | `force` |
| `out_formats` | 输出格式，逗号分隔 | `textgrid` |
| `ap_detector` | AP 检测器类名 | `LoudnessSpectralcentroidAPDetector` |
| `save_confidence` | 保存置信度到 JSONL 文件 | `false` |
| `confidence_out` | 置信度输出路径 | `confidence.jsonl` |
| `batch_size` | 批处理大小 | `32` |
| `num_workers` | 数据加载线程数 | `8` |

### 置信度输出

启用 `save_confidence: true` 时，输出 JSONL 格式（每行一个 JSON 对象）：
```jsonl
{"path": "/path/to/audio1.wav", "confidence": 0.95}
{"path": "/path/to/audio2.wav", "confidence": 0.88}
```

支持百万级文件数量。

## ONNX 推理

```bash
pip install onnxruntime-gpu

python onnx_infer.py \
  --onnx /path/to/model.onnx \
  --scp data.scp \
  --out_formats textgrid
```

## 训练

1. 参照上文进行环境配置

2. 准备 SCP 数据文件：

   **weak_label.scp**（弱标签）：
   ```text
   /path/to/audio1.wav|感受停在我发端的指尖
   ```

   **full_label.scp**（全标签）：
   ```text
   /path/to/audio1.wav|SP g an SP|0.1 0.05 0.1 0.05
   ```

3. 修改 `configs/binarize_config.yaml`：
   ```yaml
   weak_label_scp: /path/to/weak_label.scp
   weak_label_format: text # 支持 "text" (歌词) 或 "ph" (音素)
   full_label_scp: /path/to/full_label.scp
   ```

4. 执行二值化：`python binarize.py`

5. 执行训练：`python train.py -p path_to_pretrained_model`

6. 可视化：`tensorboard --logdir=ckpt/`

## 导出 ONNX 模型

```bash
python export_onnx.py --ckpt_path checkpoint.ckpt --onnx_path model.onnx
```

## 评估

```bash
python evaluate.py <PRED_DIR> <TARGET_DIR> -r -s
```

## G2P 模块

本项目统一使用 `PypinyinG2P`，直接将中文字符转换为声母+韵母，无需配置字典。

详见 [G2P 模块说明](modules/g2p/readme_g2p_zh.md)。
