import pathlib
import multiprocessing as mp

import click
import h5py
import numpy as np
import pandas as pd
import torch
import yaml
from tqdm import tqdm

from modules.utils.get_melspec import MelSpecExtractor
import modules.g2p


class ForcedAlignmentBinarizer:
    """
    Binarizer for forced alignment training data.
    
    Supports two SCP file formats:
    - weak_label_scp: <audio_path>|<content>
      - format=text: content is Chinese text, uses G2P to convert to phonemes
      - format=ph: content is phoneme sequence (space-separated)
    - full_label_scp: <audio_path>|<phonemes>|<ph_dur>
      - phonemes and durations are space-separated
    """
    
    def __init__(
        self,
        data_folder,
        valid_set_size,
        data_augmentation,
        melspec_config,
        max_length,
        ignored_phonemes=None,
        weak_label_scp=None,
        weak_label_format="text",
        full_label_scp=None,
        g2p="Pypinyin",
        dictionary=None,
        num_workers=16,
        batch_size=64,
        **kwargs,
    ):
        self.data_folder = pathlib.Path(data_folder)
        self.valid_set_size = valid_set_size
        self.data_augmentation = data_augmentation
        self.data_augmentation["key_shift_choices"] = np.array(
            self.data_augmentation.get("key_shift_choices", [])
        )
        self.ignored_phonemes = ignored_phonemes if ignored_phonemes is not None else []
        self.melspec_config = melspec_config
        self.scale_factor = melspec_config["scale_factor"]
        self.max_length = max_length
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.sample_rate = self.melspec_config["sample_rate"]
        self.frame_length = self.melspec_config["hop_length"] / self.sample_rate

        self.get_melspec = MelSpecExtractor(**melspec_config, device=self.device)
        
        # SCP file configuration - support both single file and list of files
        self.weak_label_scp = self._normalize_scp_list(weak_label_scp)
        self.weak_label_format = weak_label_format.lower()
        self.full_label_scp = self._normalize_scp_list(full_label_scp)
        
        # Initialize G2P only when weak_label_format is "text"
        if self.weak_label_scp and self.weak_label_format == "text":
            g2p_name = g2p if g2p.endswith("G2P") else g2p + "G2P"
            g2p_class = getattr(modules.g2p, g2p_name)
            self.g2p = g2p_class(dictionary=dictionary, **kwargs)
            print(f"Initialized G2P: {g2p_name}")
        else:
            self.g2p = None
        
        # Parallel processing config
        self.num_workers = num_workers
        self.batch_size = batch_size
    
    def _normalize_scp_list(self, scp_input):
        """Normalize SCP input to a list of paths.
        
        Supports:
        - None -> []
        - Single string path -> [path]
        - List of paths -> [path1, path2, ...]
        """
        if scp_input is None:
            return []
        if isinstance(scp_input, str):
            return [scp_input]
        if isinstance(scp_input, list):
            return [p for p in scp_input if p]  # Filter out None/empty
        return []

    def get_vocab_from_scp_files(self):
        """Generate vocab from SCP files."""
        print("Generating vocab from SCP files...")
        all_phonemes = set()
        
        # Process weak_label SCP files
        if self.weak_label_scp:
            print(f"Reading weak_label from {len(self.weak_label_scp)} file(s) (format: {self.weak_label_format})")
            total_count = 0
            for scp_file in self.weak_label_scp:
                line_count = 0
                print(f"  Scanning: {scp_file}")
                with open(scp_file, 'r', encoding='utf-8') as f:
                    for line in tqdm(f, desc=f"Scanning {pathlib.Path(scp_file).name}"):
                        line = line.strip()
                        if not line or line.startswith('#') or '|' not in line:
                            continue
                        parts = line.split('|', 1)
                        if len(parts) == 2:
                            content = parts[1].strip()
                            if self.weak_label_format == "text":
                                # Use G2P to convert text to phonemes
                                try:
                                    ph_seq, _, _ = self.g2p(content)
                                    all_phonemes.update(ph_seq)
                                except Exception as e:
                                    print(f"G2P error for '{content[:20]}...': {e}")
                            else:  # "ph" format
                                # Directly use phoneme sequence
                                phonemes = content.split()
                                all_phonemes.update(phonemes)
                            line_count += 1
                print(f"    Found {line_count} samples")
                total_count += line_count
            print(f"  Total weak_label samples: {total_count}")
        
        # Process full_label SCP files
        if self.full_label_scp:
            print(f"Reading full_label from {len(self.full_label_scp)} file(s)")
            total_count = 0
            for scp_file in self.full_label_scp:
                line_count = 0
                print(f"  Scanning: {scp_file}")
                with open(scp_file, 'r', encoding='utf-8') as f:
                    for line in tqdm(f, desc=f"Scanning {pathlib.Path(scp_file).name}"):
                        line = line.strip()
                        if not line or line.startswith('#') or '|' not in line:
                            continue
                        parts = line.split('|')
                        if len(parts) >= 2:
                            phonemes = parts[1].strip().split()
                            all_phonemes.update(phonemes)
                            line_count += 1
                print(f"    Found {line_count} samples")
                total_count += line_count
            print(f"  Total full_label samples: {total_count}")
        
        # Build vocab
        for p in self.ignored_phonemes:
            all_phonemes.discard(p)
        
        # Ensure SP is first
        all_phonemes.discard("SP")
        phonemes = ["SP"] + sorted(all_phonemes)
        
        vocab = dict(zip(phonemes, range(len(phonemes))))
        vocab.update(dict(zip(range(len(phonemes)), phonemes)))
        vocab.update({i: 0 for i in self.ignored_phonemes})
        vocab.update({"<vocab_size>": len(phonemes)})
        
        print(f"vocab_size is {len(phonemes)}")
        return vocab

    def get_meta_data_from_scp_files(self, vocab):
        """Load metadata from SCP files."""
        print("Loading metadata from SCP files...")
        all_data = []
        
        # Create vocab lookup dict (only string keys)
        vocab_dict = {k: v for k, v in vocab.items() if isinstance(k, str)}
        
        # Process weak_label SCP files
        if self.weak_label_scp:
            print(f"Loading weak_label from {len(self.weak_label_scp)} file(s) (format: {self.weak_label_format})")
            for scp_file in self.weak_label_scp:
                print(f"  Loading: {scp_file}")
                with open(scp_file, 'r', encoding='utf-8') as f:
                    for line in tqdm(f, desc=f"Loading {pathlib.Path(scp_file).name}"):
                        line = line.strip()
                        if not line or line.startswith('#') or '|' not in line:
                            continue
                        parts = line.split('|', 1)
                        if len(parts) == 2:
                            audio_path, content = parts[0].strip(), parts[1].strip()
                            
                            try:
                                if self.weak_label_format == "text":
                                    # Use G2P to convert text to phonemes
                                    ph_seq, _, _ = self.g2p(content)
                                    ph_seq_ids = [vocab_dict.get(p, 0) for p in ph_seq]
                                else:  # "ph" format
                                    # Directly use phoneme sequence
                                    ph_seq_ids = [vocab_dict.get(p, 0) for p in content.split()]
                                
                                all_data.append({
                                    'wav_path': audio_path,
                                    'ph_seq': ph_seq_ids,
                                    'ph_dur': [],
                                    'label_type': 'weak_label',
                                })
                            except Exception as e:
                                print(f"Error processing {audio_path}: {e}")
                                continue
        
        # Process full_label SCP files
        if self.full_label_scp:
            print(f"Loading full_label from {len(self.full_label_scp)} file(s)")
            for scp_file in self.full_label_scp:
                print(f"  Loading: {scp_file}")
                with open(scp_file, 'r', encoding='utf-8') as f:
                    for line in tqdm(f, desc=f"Loading {pathlib.Path(scp_file).name}"):
                        line = line.strip()
                        if not line or line.startswith('#') or '|' not in line:
                            continue
                        parts = line.split('|')
                        if len(parts) == 3:
                            audio_path = parts[0].strip()
                            phonemes_str = parts[1].strip()
                            dur_str = parts[2].strip()
                            
                            try:
                                ph_seq_ids = [vocab_dict.get(p, 0) for p in phonemes_str.split()]
                                ph_dur = [float(d) for d in dur_str.split()]
                                
                                # Validate length consistency
                                if len(ph_seq_ids) != len(ph_dur):
                                    print(f"Warning: phoneme count ({len(ph_seq_ids)}) != duration count ({len(ph_dur)}) for {audio_path}, skipping")
                                    continue
                                
                                all_data.append({
                                    'wav_path': audio_path,
                                    'ph_seq': ph_seq_ids,
                                    'ph_dur': ph_dur,
                                    'label_type': 'full_label',
                                })
                            except Exception as e:
                                print(f"Error processing {audio_path}: {e}")
                                continue
                        elif len(parts) == 2:
                            print(f"Warning: full_label.scp line missing duration: {parts[0][:50]}...")
        
        if len(all_data) == 0:
            raise ValueError("No valid data found in SCP files")
        
        # Count by label type
        weak_count = sum(1 for d in all_data if d['label_type'] == 'weak_label')
        full_count = sum(1 for d in all_data if d['label_type'] == 'full_label')
        print(f"Loaded {len(all_data)} samples total (weak_label: {weak_count}, full_label: {full_count})")
        
        return pd.DataFrame(all_data)

    def process(self):
        """Main processing pipeline."""
        # Validate input
        if not self.weak_label_scp and not self.full_label_scp:
            raise ValueError("At least one of weak_label_scp or full_label_scp must be provided")
        
        # Create output directory
        binary_folder = self.data_folder
        binary_folder.mkdir(parents=True, exist_ok=True)
        
        # Generate vocab
        vocab = self.get_vocab_from_scp_files()
        with open(binary_folder / "vocab.yaml", "w") as file:
            yaml.dump(vocab, file)
        
        # Load metadata
        meta_data_df = self.get_meta_data_from_scp_files(vocab)
        
        # Split train and valid set (prioritize full_label for validation)
        valid_set_size = int(self.valid_set_size)
        
        # Separate full_label and weak_label data
        full_label_df = meta_data_df[meta_data_df['label_type'] == 'full_label']
        weak_label_df = meta_data_df[meta_data_df['label_type'] == 'weak_label']
        
        # Prioritize full_label for validation set
        if len(full_label_df) >= valid_set_size:
            # Enough full_label data
            meta_data_valid = full_label_df.sample(n=valid_set_size, random_state=42)
            print(f"Validation set: {valid_set_size} samples from full_label")
        elif len(full_label_df) > 0:
            # Use all full_label + some weak_label
            remaining_size = valid_set_size - len(full_label_df)
            remaining_size = min(remaining_size, len(weak_label_df))
            if remaining_size > 0:
                weak_label_valid = weak_label_df.sample(n=remaining_size, random_state=42)
                meta_data_valid = pd.concat([full_label_df, weak_label_valid])
            else:
                meta_data_valid = full_label_df
            print(f"Validation set: {len(full_label_df)} full_label + {remaining_size} weak_label = {len(meta_data_valid)} samples")
        else:
            # No full_label, use weak_label only
            valid_set_size = min(valid_set_size, len(weak_label_df))
            meta_data_valid = weak_label_df.sample(n=valid_set_size, random_state=42)
            print(f"Validation set: {valid_set_size} samples from weak_label (no full_label available)")
        
        meta_data_train = meta_data_df.drop(meta_data_valid.index).reset_index(drop=True)
        meta_data_valid = meta_data_valid.reset_index(drop=True)
        
        print(f"Split: {len(meta_data_train)} train, {len(meta_data_valid)} valid")

        
        # Binarize valid set
        self.binarize(
            "valid",
            meta_data_valid,
            vocab,
            binary_folder,
            False,
        )
        
        # Binarize train set
        self.binarize(
            "train",
            meta_data_train,
            vocab,
            binary_folder,
            self.data_augmentation.get("size", 0) > 0,
        )

    def binarize(
        self,
        prefix: str,
        meta_data: pd.DataFrame,
        vocab: dict,
        binary_data_folder: pathlib.Path,
        enable_data_augmentation: bool,
    ):
        """Binarize audio data to h5py format."""
        print(f"Binarizing {prefix} set ({len(meta_data)} samples)...")

        h5py_file_path = binary_data_folder / (prefix + ".h5py")
        h5py_file = h5py.File(h5py_file_path, "w")
        h5py_meta_data = h5py_file.create_group("meta_data")
        items_meta_data = {"label_types": [], "wav_lengths": []}
        h5py_items = h5py_file.create_group("items")

        label_type_to_id = {"no_label": 0, "weak_label": 1, "full_label": 2}

        # Create a dataset for parallel audio loading
        from torch.utils.data import Dataset, DataLoader
        
        class AudioDataset(Dataset):
            def __init__(self, meta_data_df, sample_rate):
                self.meta_data = meta_data_df.reset_index(drop=True)
                self.sample_rate = sample_rate
                
            def __len__(self):
                return len(self.meta_data)
            
            def __getitem__(self, idx):
                item = self.meta_data.iloc[idx]
                try:
                    import torchaudio
                    waveform, sr = torchaudio.load(item.wav_path)
                    if sr != self.sample_rate:
                        waveform = torchaudio.functional.resample(waveform, sr, self.sample_rate)
                    waveform = waveform.mean(dim=0)  # mono
                    return {
                        'waveform': waveform,
                        'wav_path': item.wav_path,
                        'ph_seq': item.ph_seq if hasattr(item, 'ph_seq') and item.ph_seq is not None else [],
                        'ph_dur': item.ph_dur if hasattr(item, 'ph_dur') and isinstance(item.ph_dur, list) else [],
                        'label_type': item.label_type,
                        'idx': idx,
                        'valid': True
                    }
                except Exception as e:
                    return {
                        'waveform': torch.zeros(1),
                        'wav_path': item.wav_path,
                        'ph_seq': [],
                        'ph_dur': [],
                        'label_type': 'no_label',
                        'idx': idx,
                        'valid': False,
                        'error': str(e)
                    }
        
        def collate_fn(batch):
            return batch
        
        # Create DataLoader with configurable workers
        num_workers = self.num_workers
        batch_size = self.batch_size
        dataset = AudioDataset(meta_data, self.sample_rate)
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

        idx = 0
        total_time = 0.0
        
        pbar = tqdm(dataloader, desc=f"Binarizing {prefix}", total=len(dataloader))
        for batch in pbar:
            for item_data in batch:
                if not item_data['valid']:
                    if 'error' in item_data:
                        print(f"Error loading {item_data['wav_path']}: {item_data['error']}")
                    continue
                
                try:
                    waveform = item_data['waveform'].to(self.device)
                    wav_length = len(waveform) / self.sample_rate
                    
                    if wav_length > self.max_length:
                        continue
                    
                    # Compute mel spectrogram on GPU
                    input_feature = self.get_melspec(waveform)
                    T = input_feature.shape[-1] * self.scale_factor
                    
                    h5py_item_data = h5py_items.create_group(str(idx))
                    items_meta_data["wav_lengths"].append(wav_length)
                    idx += 1
                    total_time += wav_length

                    if enable_data_augmentation and len(self.data_augmentation["key_shift_choices"]) > 0:
                        input_features = [input_feature]
                        key_shifts = np.random.choice(
                            self.data_augmentation["key_shift_choices"],
                            self.data_augmentation["size"],
                            replace=False,
                        )
                        for key_shift in key_shifts:
                            input_features.append(
                                self.get_melspec(waveform, key_shift=key_shift)
                            )
                        input_feature = torch.stack(input_features, dim=0)
                    else:
                        input_feature = input_feature.unsqueeze(0)

                    input_feature = (
                        input_feature - input_feature.mean(dim=[1, 2], keepdim=True)
                    ) / input_feature.std(dim=[1, 2], keepdim=True)

                    h5py_item_data["input_feature"] = (
                        input_feature.cpu().numpy().astype("float32")
                    )

                    # Process label type
                    label_type_id = label_type_to_id.get(item_data['label_type'], 0)
                    ph_seq_list = item_data['ph_seq'] if item_data['ph_seq'] else []
                    ph_dur_list = item_data['ph_dur'] if item_data['ph_dur'] else []
                    
                    if label_type_id == 2:
                        if len(ph_dur_list) != len(ph_seq_list):
                            label_type_id = 1
                        if len(ph_seq_list) == 0:
                            label_type_id = 0
                    h5py_item_data["label_type"] = label_type_id
                    items_meta_data["label_types"].append(label_type_id)

                    if label_type_id == 0:
                        ph_seq = np.array([]).astype("int32")
                        ph_edge = np.zeros([T], dtype="float32")
                        ph_frame = np.zeros(T, dtype="int32")
                        ph_mask = np.ones(vocab["<vocab_size>"], dtype="int32")
                    elif label_type_id == 1:
                        ph_seq = np.array(ph_seq_list).astype("int32")
                        ph_seq = ph_seq[ph_seq != 0]
                        ph_edge = np.zeros([T], dtype="float32")
                        ph_frame = np.zeros(T, dtype="int32")
                        ph_mask = np.zeros(vocab["<vocab_size>"], dtype="int32")
                        if len(ph_seq) > 0:
                            ph_mask[ph_seq] = 1
                        ph_mask[0] = 1
                    elif label_type_id == 2:
                        ph_seq = np.array(ph_seq_list).astype("int32")
                        not_sp_idx = ph_seq != 0
                        ph_seq = ph_seq[not_sp_idx]
                        ph_dur = np.array(ph_dur_list).astype("float32")
                        ph_time = np.array(np.concatenate(([0], ph_dur))).cumsum() / (
                            self.frame_length / self.scale_factor
                        )
                        ph_interval = np.stack((ph_time[:-1], ph_time[1:]))
                        ph_interval = ph_interval[:, not_sp_idx]
                        ph_time = np.unique(ph_interval.flatten())
                        if len(ph_time) > 0 and ph_time[-1] >= T:
                            ph_time = ph_time[:-1]
                        ph_edge = np.zeros([T], dtype="float32")
                        if len(ph_seq) > 0 and len(ph_time) > 0:
                            if ph_time[-1] + 0.5 > T:
                                ph_time = ph_time[:-1]
                            if len(ph_time) > 0 and ph_time[0] - 0.5 < 0:
                                ph_time = ph_time[1:]
                            if len(ph_time) > 0:
                                ph_time_int = np.round(ph_time).astype("int32")
                                ph_time_fractional = ph_time - ph_time_int
                                valid_mask = (ph_time_int >= 0) & (ph_time_int < T)
                                ph_time_int = ph_time_int[valid_mask]
                                ph_time_fractional = ph_time_fractional[valid_mask]
                                if len(ph_time_int) > 0:
                                    ph_edge[ph_time_int] = 0.5 + ph_time_fractional
                                    valid_prev = ph_time_int - 1 >= 0
                                    ph_edge[ph_time_int[valid_prev] - 1] = 0.5 - ph_time_fractional[valid_prev]
                                    ph_edge = ph_edge * 0.8 + 0.1
                        ph_frame = np.zeros(T, dtype="int32")
                        if len(ph_seq) > 0:
                            for ph_id, st, ed in zip(ph_seq, ph_interval[0], ph_interval[1]):
                                st = max(0, int(np.round(st)))
                                ed = min(T, int(np.round(ed)))
                                ph_frame[st:ed] = ph_id
                        ph_mask = np.zeros(vocab["<vocab_size>"], dtype="int32")
                        if len(ph_seq) > 0:
                            ph_mask[ph_seq] = 1
                        ph_mask[0] = 1
                    else:
                        continue

                    h5py_item_data["ph_seq"] = ph_seq.astype("int32")
                    h5py_item_data["ph_edge"] = ph_edge.astype("float32")
                    h5py_item_data["ph_frame"] = ph_frame.astype("int32")
                    h5py_item_data["ph_mask"] = ph_mask.astype("int32")

                except Exception as e:
                    print(f"Error processing {item_data['wav_path']}: {e}")
                    continue
            
            pbar.set_postfix({'processed': idx, 'total_hours': f'{total_time/3600:.1f}h'})

        for k, v in items_meta_data.items():
            h5py_meta_data[k] = np.array(v)
        h5py_file.close()
        
        if len(items_meta_data["label_types"]) > 0:
            full_label_ratio = items_meta_data["label_types"].count(2) / len(
                items_meta_data["label_types"]
            )
            weak_label_ratio = items_meta_data["label_types"].count(1) / len(
                items_meta_data["label_types"]
            )
            no_label_ratio = items_meta_data["label_types"].count(0) / len(
                items_meta_data["label_types"]
            )
            print(
                "Data composition: \n"
                f"    full label data: {100 * full_label_ratio:.2f} %,\n"
                f"    weak label data: {100 * weak_label_ratio:.2f} %,\n"
                f"    no label data: {100 * no_label_ratio:.2f} %."
            )
        print(
            f"Successfully binarized {prefix} set, "
            f"total time {total_time:.2f}s ({total_time/3600:.2f}h), saved to {h5py_file_path}"
        )


@click.command()
@click.option(
    "--config_path",
    "-c",
    type=str,
    default="configs/binarize_config.yaml",
    show_default=True,
    help="binarize config path",
)
def binarize(config_path: str):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # Create output directory
    data_folder = pathlib.Path(config.get("data_folder", "data/"))
    binary_folder = data_folder
    binary_folder.mkdir(parents=True, exist_ok=True)
    
    # Save global config
    global_config = {
        "max_length": config["max_length"],
        "melspec_config": config["melspec_config"],
        "data_augmentation_size": config["data_augmentation"]["size"],
    }
    with open(binary_folder / "global_config.yaml", "w") as file:
        yaml.dump(global_config, file)

    ForcedAlignmentBinarizer(**config).process()


if __name__ == "__main__":
    binarize()
