# G2P Module Documentation

## 1. Introduction

The G2P (Grapheme-to-Phoneme) module converts text into phoneme sequences.

## 2. Usage

When using `infer.py`, specify the module with `--g2p` (default: `Pypinyin`):

```bash
python infer.py --g2p Pypinyin --scp data.scp -c checkpoint.ckpt
```

## 3. Available Modules

### 3.1 Pypinyin G2P (Default)

Converts Chinese characters directly to initial+final phoneme sequences, **no dictionary required**.

**Input format**:
```text
感受停在我发端的指尖
```

**Output phonemes**:
```text
g an sh ou t ing z ai w o f a d uan d e zh i j ian
```

**Parameters**: None

**Example**:
```bash
python infer.py --g2p Pypinyin --scp data.scp -c checkpoint.ckpt
```

---

### 3.2 Dictionary G2P

Dictionary-based conversion. Reads word sequences and converts using a dictionary file.

**Input format** (words separated by spaces):
```text
gan shou ting zai wo
```

**Parameters**:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--dictionary` | string | `dictionary/opencpop-extension.txt` | Path to dictionary file |

**Example**:
```bash
python infer.py --g2p Dictionary --dictionary /path/to/dict.txt --scp data.scp -c checkpoint.ckpt
```

---

### 3.3 Phoneme G2P

Reads phoneme sequences directly and inserts `SP` between each phoneme.

**Input format**:
```text
ay ae m ah s t uw d ah n t
```

**Parameters**: None

---

### 3.4 None G2P

Reads phoneme sequences directly without any processing.

**Input format**:
```text
SP ay SP ae m SP ah SP
```

**Parameters**: None

---

## 4. Custom G2P Module

Inherit from `BaseG2P` and implement the `_g2p` method:

```python
from modules.g2p.base_g2p import BaseG2P

class MyG2P(BaseG2P):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Initialization code
    
    def _g2p(self, input_text):
        # Return: (ph_seq, word_seq, ph_idx_to_word_idx)
        ph_seq = ["SP", "ph1", "ph2", "SP"]
        word_seq = ["word1"]
        ph_idx_to_word_idx = [-1, 0, 0, -1]
        return ph_seq, word_seq, ph_idx_to_word_idx
```

Usage:
```bash
python infer.py --g2p My --scp data.scp -c checkpoint.ckpt
```
