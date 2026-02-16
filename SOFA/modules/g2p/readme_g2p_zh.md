# G2P 模块使用说明

## 1. 简介

G2P（Grapheme-to-Phoneme）模块用于将文本转换为音素序列。

## 2. 使用方法

使用 `infer.py` 推理时，通过 `--g2p` 参数指定模块（默认为 `Pypinyin`）：

```bash
python infer.py --g2p Pypinyin --scp data.scp -c checkpoint.ckpt
```

## 3. 可用模块

### 3.1 Pypinyin G2P（默认）

将中文字符直接转换为声母+韵母音素序列，**无需字典文件**。

**输入格式**：
```text
感受停在我发端的指尖
```

**输出音素**：
```text
g an sh ou t ing z ai w o f a d uan d e zh i j ian
```

**参数**：无

**使用示例**：
```bash
python infer.py --g2p Pypinyin --scp data.scp -c checkpoint.ckpt
```

---

### 3.2 Dictionary G2P

基于字典文件的转换。读取词语序列，根据字典转换为音素。

**输入格式**（词语用空格分隔）：
```text
gan shou ting zai wo
```

**参数**：

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--dictionary` | string | `dictionary/opencpop-extension.txt` | 字典文件路径 |

**使用示例**：
```bash
python infer.py --g2p Dictionary --dictionary /path/to/dict.txt --scp data.scp -c checkpoint.ckpt
```

---

### 3.3 Phoneme G2P

直接读取音素序列，在每个音素间插入 `SP`。

**输入格式**：
```text
ay ae m ah s t uw d ah n t
```

**参数**：无

---

### 3.4 None G2P

直接读取音素序列，不做任何处理。

**输入格式**：
```text
SP ay SP ae m SP ah SP
```

**参数**：无

---

## 4. 自定义 G2P 模块

继承 `BaseG2P` 类并实现 `_g2p` 方法：

```python
from modules.g2p.base_g2p import BaseG2P

class MyG2P(BaseG2P):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # 初始化代码
    
    def _g2p(self, input_text):
        # 返回: (ph_seq, word_seq, ph_idx_to_word_idx)
        ph_seq = ["SP", "ph1", "ph2", "SP"]
        word_seq = ["word1"]
        ph_idx_to_word_idx = [-1, 0, 0, -1]
        return ph_seq, word_seq, ph_idx_to_word_idx
```

使用：
```bash
python infer.py --g2p My --scp data.scp -c checkpoint.ckpt
```
