"""
Binarize data for batch inference.
Prepares audio features and phoneme sequences for efficient batch processing.

Usage:
    # Edit configs/infer_binarize_config.yaml first, then run:
    python binarize_for_infer.py
    
    # Or specify a custom config file:
    python binarize_for_infer.py -c /path/to/config.yaml
"""
import pathlib
import multiprocessing as mp

import click
import h5py
import numpy as np
import torch
import yaml
from tqdm import tqdm

from modules.utils.get_melspec import MelSpecExtractor
import modules.g2p


class InferenceBinarizer:
    """Binarizer for inference data."""
    
    def __init__(
        self,
        melspec_config,
        max_length=60.0,  # Maximum audio length in seconds
    ):
        self.melspec_config = melspec_config
        self.scale_factor = melspec_config["scale_factor"]
        self.sample_rate = melspec_config["sample_rate"]
        self.max_length = max_length
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.get_melspec = MelSpecExtractor(**melspec_config, device=self.device)
        
        # Initialize G2P (统一使用 PypinyinG2P)
        self.g2p = modules.g2p.PypinyinG2P()
        print(f"Initialized G2P: PypinyinG2P")
    
    def process(self, scp_path, output_path, num_workers=8, batch_size=32):
        """Process SCP file and save to HDF5."""
        scp_path = pathlib.Path(scp_path)
        output_path = pathlib.Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Read SCP file
        print(f"Reading SCP file: {scp_path}")
        entries = []
        with open(scp_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#') or '|' not in line:
                    continue
                parts = line.split('|', 1)
                if len(parts) == 2:
                    audio_path, text = parts[0].strip(), parts[1].strip()
                    entries.append((audio_path, text))
        
        print(f"Found {len(entries)} entries")
        
        # Process G2P for all entries
        print("Processing G2P...")
        g2p_results = []
        for audio_path, text in tqdm(entries, desc="G2P"):
            try:
                ph_seq, word_seq, ph_idx_to_word_idx = self.g2p(text)
                g2p_results.append({
                    'audio_path': audio_path,
                    'text': text,
                    'ph_seq': ph_seq,
                    'word_seq': word_seq,
                    'ph_idx_to_word_idx': ph_idx_to_word_idx,
                })
            except Exception as e:
                print(f"G2P error for {audio_path}: {e}")
                continue
        
        print(f"G2P completed for {len(g2p_results)} entries")
        
        # Create DataLoader for audio loading
        from torch.utils.data import Dataset, DataLoader
        
        class AudioDataset(Dataset):
            def __init__(self, g2p_results, sample_rate):
                self.data = g2p_results
                self.sample_rate = sample_rate
                
            def __len__(self):
                return len(self.data)
            
            def __getitem__(self, idx):
                item = self.data[idx]
                try:
                    import soundfile as sf
                    data, sr = sf.read(item['audio_path'], dtype='float32')
                    waveform = torch.from_numpy(data)
                    if waveform.ndim == 2:
                        waveform = waveform.mean(dim=1)  # mono
                    if sr != self.sample_rate:
                        import torchaudio
                        waveform = torchaudio.functional.resample(waveform, sr, self.sample_rate)
                    return {
                        'idx': idx,
                        'waveform': waveform,
                        'audio_path': item['audio_path'],
                        'text': item['text'],
                        'ph_seq': item['ph_seq'],
                        'word_seq': item['word_seq'],
                        'ph_idx_to_word_idx': item['ph_idx_to_word_idx'],
                        'valid': True
                    }
                except Exception as e:
                    return {
                        'idx': idx,
                        'waveform': torch.zeros(1),
                        'audio_path': item['audio_path'],
                        'text': item['text'],
                        'ph_seq': [],
                        'word_seq': [],
                        'ph_idx_to_word_idx': [],
                        'valid': False,
                        'error': str(e)
                    }
        
        def collate_fn(batch):
            return batch
        
        dataset = AudioDataset(g2p_results, self.sample_rate)
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate_fn,
            pin_memory=True,
            prefetch_factor=4 if num_workers > 0 else None,
            persistent_workers=num_workers > 0
        )
        
        # Process and save to HDF5
        print(f"Processing audio and saving to {output_path}...")
        h5py_file = h5py.File(output_path, "w")
        h5py_items = h5py_file.create_group("items")
        
        # Store metadata for reconstruction
        meta_data = {
            'audio_paths': [],
            'texts': [],
            'wav_lengths': [],
        }
        
        idx = 0
        total_time = 0.0
        skipped = 0
        
        pbar = tqdm(dataloader, desc="Binarizing", total=len(dataloader))
        for batch in pbar:
            for item_data in batch:
                if not item_data['valid']:
                    if 'error' in item_data:
                        print(f"Error loading {item_data['audio_path']}: {item_data['error']}")
                    skipped += 1
                    continue
                
                try:
                    waveform = item_data['waveform'].to(self.device)
                    wav_length = len(waveform) / self.sample_rate
                    
                    if wav_length > self.max_length:
                        skipped += 1
                        continue
                    
                    # Compute mel spectrogram on GPU
                    input_feature = self.get_melspec(waveform)
                    input_feature = input_feature.unsqueeze(0)
                    input_feature = (
                        input_feature - input_feature.mean(dim=[1, 2], keepdim=True)
                    ) / input_feature.std(dim=[1, 2], keepdim=True)
                    
                    # Create HDF5 group for this item
                    h5py_item_data = h5py_items.create_group(str(idx))
                    h5py_item_data["input_feature"] = input_feature.cpu().numpy().astype("float32")
                    
                    # Store phoneme sequence as strings (for decoding)
                    ph_seq = item_data['ph_seq']
                    word_seq = item_data['word_seq']
                    ph_idx_to_word_idx = item_data['ph_idx_to_word_idx']
                    
                    # Store as variable-length byte arrays
                    h5py_item_data["ph_seq"] = np.array([p.encode('utf-8') for p in ph_seq], dtype=h5py.special_dtype(vlen=bytes))
                    h5py_item_data["word_seq"] = np.array([w.encode('utf-8') for w in word_seq], dtype=h5py.special_dtype(vlen=bytes))
                    h5py_item_data["ph_idx_to_word_idx"] = np.array(ph_idx_to_word_idx, dtype="int32")
                    
                    # Store metadata
                    meta_data['audio_paths'].append(item_data['audio_path'])
                    meta_data['texts'].append(item_data['text'])
                    meta_data['wav_lengths'].append(wav_length)
                    
                    idx += 1
                    total_time += wav_length
                    
                except Exception as e:
                    print(f"Error processing {item_data['audio_path']}: {e}")
                    skipped += 1
                    continue
            
            pbar.set_postfix({'processed': idx, 'skipped': skipped, 'hours': f'{total_time/3600:.1f}h'})
        
        # Save metadata
        meta_group = h5py_file.create_group("meta_data")
        meta_group["num_items"] = idx
        meta_group["total_time"] = total_time
        
        # Save paths and texts as variable-length strings
        dt = h5py.special_dtype(vlen=str)
        meta_group.create_dataset("audio_paths", data=meta_data['audio_paths'], dtype=dt)
        meta_group.create_dataset("texts", data=meta_data['texts'], dtype=dt)
        meta_group.create_dataset("wav_lengths", data=np.array(meta_data['wav_lengths'], dtype="float32"))
        
        h5py_file.close()
        
        print(f"\nBinarization complete!")
        print(f"  - Processed: {idx} samples")
        print(f"  - Skipped: {skipped} samples")
        print(f"  - Total time: {total_time:.2f}s ({total_time/3600:.2f}h)")
        print(f"  - Output: {output_path}")


@click.command()
@click.option(
    "--config", "-c",
    default="configs/infer_binarize_config.yaml",
    type=str,
    help="Config file path",
)
def main(config):
    """Binarize data for batch inference."""
    # Load config file
    with open(config, 'r') as f:
        cfg = yaml.safe_load(f)
    
    # Get melspec config
    melspec_config = cfg.get('melspec_config', {
        "sample_rate": 44100,
        "hop_length": 512,
        "win_length": 2048,
        "n_mels": 128,
        "scale_factor": 4,
    })
    
    # Read parameters from config
    scp = cfg.get('scp')
    output = cfg.get('output')
    num_workers = cfg.get('num_workers', 16)
    batch_size = cfg.get('batch_size', 32)
    max_length = cfg.get('max_length', 45.0)
    
    # Validate required parameters
    if not scp:
        raise click.UsageError("'scp' is required in config file.")
    if not output:
        raise click.UsageError("'output' is required in config file.")
    
    print(f"Configuration: {config}")
    print(f"  SCP: {scp}")
    print(f"  Output: {output}")
    print(f"  G2P: PypinyinG2P (固定)")
    print(f"  Max Length: {max_length}s")
    print(f"  Num Workers: {num_workers}")
    print(f"  Batch Size: {batch_size}")
    
    binarizer = InferenceBinarizer(
        melspec_config=melspec_config,
        max_length=max_length,
    )
    
    binarizer.process(scp, output, num_workers, batch_size)


if __name__ == "__main__":
    main()

