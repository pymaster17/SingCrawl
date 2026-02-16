"""
PypinyinG2P: A G2P module that converts Chinese characters to phonemes.

This module uses pypinyin to directly convert Chinese characters to 
initial (声母) and final (韵母) phoneme sequences, WITHOUT using an external dictionary.

Usage:
    python infer.py --g2p Pypinyin --scp /path/to/data.scp
    
SCP file format:
    /path/to/audio.wav|感受停在我发端的指尖

Output phonemes are based on pypinyin's standard initial/final splitting.
"""
import warnings

from modules.g2p.base_g2p import BaseG2P

try:
    from pypinyin import pinyin, Style
    PYPINYIN_AVAILABLE = True
except ImportError:
    PYPINYIN_AVAILABLE = False


class PypinyinG2P(BaseG2P):
    """
    G2P module that converts Chinese characters directly to phonemes.
    
    Uses pypinyin to split each character into:
    - Initial (声母): e.g., 'g', 'sh', 'zh', 'b', ...
    - Final (韵母): e.g., 'an', 'ou', 'iang', ...
    
    No external dictionary required.
    """
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        
        if not PYPINYIN_AVAILABLE:
            raise ImportError(
                "pypinyin is required for PypinyinG2P. "
                "Install it with: pip install pypinyin"
            )
    
    def _char_to_phonemes(self, char):
        """
        Convert a single Chinese character to a list of phonemes (initial + final).
        
        Returns:
            list: List of phonemes. For example:
                  '感' -> ['g', 'an']
                  '是' -> ['sh', 'i']
                  '啊' -> ['a']  (no initial, only final)
        """
        if char == '嗯':
            return ['en']
        if char == '呣':
            return ['m']
        if char == '呒':
            return ['u']
        if char == '唔':
            return ['u']

        # Get initial (声母)
        initial_list = pinyin(char, style=Style.INITIALS)
        initial = initial_list[0][0] if initial_list and initial_list[0][0] else ""
        
        # Get final (韵母)
        final_list = pinyin(char, style=Style.FINALS)
        final = final_list[0][0] if final_list and final_list[0][0] else ""
        
        phonemes = []
        if initial:
            phonemes.append(initial)
        if final:
            phonemes.append(final)
        
        return phonemes
    
    def _g2p(self, input_text):
        """
        Convert input text to phoneme sequence.
        
        Supports:
        - Pure Chinese characters: "感受停在我发端的指尖"
        - Mixed Chinese and other characters (non-Chinese will be skipped with warning)
        
        Returns:
            ph_seq: List of phonemes (without SP, as SP is handled during binarization)
            word_seq: List of input characters
            ph_idx_to_word_idx: Mapping from phoneme index to word (character) index
        
        Note:
            For weak_label training, SP insertion here has no effect because:
            1. SP is removed from ph_seq during binarization (ph_seq[ph_seq != 0])
            2. SP is always added to ph_mask via hardcoded ph_mask[0] = 1
            Therefore, we skip SP insertion to simplify the logic.
        """
        input_text = input_text.strip()
        
        word_seq = []
        ph_seq = []
        ph_idx_to_word_idx = []
        word_seq_idx = 0
        
        for char in input_text:
            # Skip whitespace
            if char.isspace():
                continue
            
            # Check if it's a Chinese character
            if '\u4e00' <= char <= '\u9fff':
                phonemes = self._char_to_phonemes(char)
                
                if phonemes:
                    word_seq.append(char)
                    
                    for ph in phonemes:
                        ph_seq.append(ph)
                        ph_idx_to_word_idx.append(word_seq_idx)
                    
                    word_seq_idx += 1
                else:
                    warnings.warn(f"Could not convert character '{char}' to phonemes. Skipping.")
            else:
                # Non-Chinese character (punctuation, etc.)
                # Skip silently for common punctuation, warn for others
                if char not in '，。！？、；：""''（）【】《》…—':
                    warnings.warn(f"Non-Chinese character '{char}' skipped.")
        
        return ph_seq, word_seq, ph_idx_to_word_idx


if __name__ == "__main__":
    # Test the module (run with: PYTHONPATH=/path/to/SOFA python modules/g2p/pypinyin_g2p.py)
    
    # Quick standalone test without importing BaseG2P
    from pypinyin import pinyin, Style
    
    def test_char(char):
        initial = pinyin(char, style=Style.INITIALS, strict=False)[0][0]
        final = pinyin(char, style=Style.FINALS, strict=False)[0][0]
        print(f"'{char}': initial='{initial}', final='{final}'")
    
    print("=== Direct pypinyin test ===")
    test_chars = ["感", "受", "是", "啊", "我", "知"]
    for c in test_chars:
        test_char(c)
    
    print("\n=== Full G2P test ===")
    # This part requires proper module import
    try:
        g2p = PypinyinG2P()
        
        text = "感受停在"
        ph_seq, word_seq, ph_idx_to_word_idx = g2p(text)
        print(f"Input: {text}")
        print(f"Characters: {word_seq}")
        print(f"Phonemes: {ph_seq}")
    except Exception as e:
        print(f"Full test skipped (run as module): {e}")
