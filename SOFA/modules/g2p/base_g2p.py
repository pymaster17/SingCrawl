import pandas as pd
import torch


class DataFrameDataset(torch.utils.data.Dataset):
    def __init__(self, dataframe):
        self.dataset = dataframe

    def __getitem__(self, index):
        return tuple(self.dataset.iloc[index])

    def __len__(self):
        return len(self.dataset)


class BaseG2P:
    def __init__(self, **kwargs):
        pass

    def _g2p(self, input_text):
        # input text, return phoneme sequence, word sequence, and phoneme index to word index mapping
        # ph_seq: list of phonemes, SP is the silence phoneme.
        # word_seq: list of words.
        # ph_idx_to_word_idx: ph_idx_to_word_idx[i] = j means the i-th phoneme belongs to the j-th word.
        # if ph_idx_to_word_idx[i] = -1, the i-th phoneme is a silence phoneme.
        raise NotImplementedError

    def __call__(self, text):
        ph_seq, word_seq, ph_idx_to_word_idx = self._g2p(text)
        
        # Check for consecutive SPs (optional, but good for sanity)
        if len(ph_seq) > 1:
            assert all(
                ph_seq[i] != "SP" or ph_seq[i + 1] != "SP" for i in range(len(ph_seq) - 1)
            ), "Consecutive SPs detected"
            
        return ph_seq, word_seq, ph_idx_to_word_idx

    def get_dataset_from_scp(self, scp_path):
        """
        Load dataset from SCP file.
        SCP format: <audio_path>|<text>
        Lines starting with # are treated as comments.
        
        Args:
            scp_path: Path to the SCP file
            
        Returns:
            DataFrameDataset with columns: wav_path, ph_seq, word_seq, ph_idx_to_word_idx
        """
        import pathlib
        
        dataset = []
        with open(scp_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                # Skip empty lines and comments
                if not line or line.startswith('#'):
                    continue
                
                try:
                    # Parse SCP line: path|text
                    if '|' not in line:
                        raise ValueError(f"Invalid SCP format at line {line_num}: missing '|' delimiter")
                    
                    parts = line.split('|', 1)
                    if len(parts) != 2:
                        raise ValueError(f"Invalid SCP format at line {line_num}: expected 2 fields")
                    
                    audio_path, text = parts[0].strip(), parts[1].strip()
                    wav_path = pathlib.Path(audio_path)
                    
                    if not wav_path.exists():
                        print(f"Warning: Audio file not found: {wav_path}, skipping...")
                        continue
                    
                    # Use g2p to convert text to phoneme sequence
                    ph_seq, word_seq, ph_idx_to_word_idx = self(text)
                    dataset.append((wav_path, ph_seq, word_seq, ph_idx_to_word_idx))
                    
                except Exception as e:
                    print(f"Error processing SCP line {line_num}: {e}")
                    continue
        
        if len(dataset) <= 0:
            raise ValueError(f"No valid data found in SCP file: {scp_path}")
        
        print(f"Loaded {len(dataset)} samples from SCP file.")
        
        dataset = pd.DataFrame(
            dataset, columns=["wav_path", "ph_seq", "word_seq", "ph_idx_to_word_idx"]
        )
        dataset = DataFrameDataset(dataset)
        return dataset
