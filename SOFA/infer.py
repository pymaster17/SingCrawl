"""
Batch inference script for SOFA.

Reads preprocessed HDF5 data and performs forced alignment.

Usage:
    python infer.py -c configs/infer_config.yaml
"""
import pathlib

import click
import h5py
import lightning as pl
import numpy as np
import torch
import yaml
from einops import repeat
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

import modules.AP_detector
from modules.utils.export_tool import Exporter
from modules.utils.post_processing import post_processing
from train import LitForcedAlignmentTask


class InferenceDataset(Dataset):
    """Dataset for loading preprocessed HDF5 data for inference."""
    
    def __init__(self, h5py_path):
        self.h5py_path = h5py_path
        self.h5py_file = None
        self._length = None
        self._audio_paths = None
        self._wav_lengths = None
        
    def _open_h5py_file(self):
        if self.h5py_file is None:
            self.h5py_file = h5py.File(self.h5py_path, "r")
            self._length = int(np.array(self.h5py_file["meta_data"]["num_items"]))
            self._audio_paths = list(self.h5py_file["meta_data"]["audio_paths"])
            self._wav_lengths = np.array(self.h5py_file["meta_data"]["wav_lengths"])
    
    def __len__(self):
        if self._length is None:
            self._open_h5py_file()
        return self._length
    
    def __getitem__(self, idx):
        if self.h5py_file is None:
            self._open_h5py_file()
        
        item = self.h5py_file["items"][str(idx)]
        
        # Load input feature (already normalized mel spectrogram)
        input_feature = np.array(item["input_feature"])  # (1, C, T)
        
        # Load phoneme sequence
        ph_seq = [p.decode('utf-8') if isinstance(p, bytes) else p 
                  for p in np.array(item["ph_seq"])]
        
        # Load word sequence
        word_seq = [w.decode('utf-8') if isinstance(w, bytes) else w 
                    for w in np.array(item["word_seq"])]
        
        # Load phoneme to word index mapping
        ph_idx_to_word_idx = np.array(item["ph_idx_to_word_idx"])
        
        # Get audio path and wav length from metadata
        audio_path = self._audio_paths[idx]
        if isinstance(audio_path, bytes):
            audio_path = audio_path.decode('utf-8')
        wav_length = self._wav_lengths[idx]
        
        return {
            'idx': idx,
            'input_feature': input_feature,
            'ph_seq': ph_seq,
            'word_seq': word_seq,
            'ph_idx_to_word_idx': ph_idx_to_word_idx,
            'audio_path': audio_path,
            'wav_length': wav_length,
        }


def collate_fn(batch):
    """Collate function for inference dataset."""
    return batch


class InferenceRunner:
    """Runner for batch inference."""
    
    def __init__(self, config):
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load model
        print(f"Loading model from {config['ckpt']}...")
        self.model = LitForcedAlignmentTask.load_from_checkpoint(config['ckpt'])
        self.model.set_inference_mode(config.get('mode', 'force'))
        self.model.eval()
        self.model.to(self.device)
        
        # Initialize AP detector
        ap_detector_name = config.get('ap_detector', 'LoudnessSpectralcentroidAPDetector')
        if not ap_detector_name.endswith("APDetector"):
            ap_detector_name += "APDetector"
        AP_detector_class = getattr(modules.AP_detector, ap_detector_name)
        # Pass config to enable parameter tuning (e.g. thresholds, min duration)
        self.ap_detector = AP_detector_class(**config)
        print(f"Using AP detector: {ap_detector_name}")
        
        # Parse output formats
        out_formats = config.get('out_formats', 'textgrid')
        self.out_formats = [i.strip().lower() for i in out_formats.split(",")]
        
        # Confidence output
        self.save_confidence = config.get('save_confidence', False)
        self.confidence_out = config.get('confidence_out', None)
    
    def run(self, h5py_path):
        """Run inference on HDF5 dataset."""
        print(f"Loading data from {h5py_path}...")
        
        dataset = InferenceDataset(h5py_path)
        dataloader = DataLoader(
            dataset,
            batch_size=self.config.get('batch_size', 1),
            shuffle=False,
            num_workers=self.config.get('num_workers', 4),
            collate_fn=collate_fn,
            pin_memory=True,
        )
        
        predictions = []
        
        with torch.no_grad():
            pbar = tqdm(dataloader, desc="Inference", miniters=100)
            for batch in pbar:
                for item in batch:
                    try:
                        result = self._infer_one(item)
                        predictions.append(result)
                    except Exception as e:
                        print(f"Error processing {item['audio_path']}: {e}")
                        continue
        
        print(f"Processed {len(predictions)} samples")
        
        # Apply AP detection
        predictions = self.ap_detector.process(predictions)
        
        # Post-processing
        predictions, log = post_processing(predictions)
        
        # Export results
        exporter = Exporter(predictions, log)
        
        if self.save_confidence:
            self.out_formats.append('confidence')
            if self.confidence_out:
                exporter.set_confidence_output_path(self.confidence_out)
        
        exporter.export(self.out_formats)
        
        print("Output files are saved to the same folder as the input wav files.")
        return predictions
    
    def _infer_one(self, item):
        """Perform inference on a single item."""
        # Get input feature and convert to tensor
        input_feature = torch.from_numpy(item['input_feature']).float().to(self.device)
        
        # Scale factor expansion
        scale_factor = self.model.melspec_config.get('scale_factor', 4)
        input_feature = repeat(
            input_feature, "B C T -> B C (T N)", N=scale_factor
        )
        
        # Get sequences
        ph_seq = item['ph_seq']
        word_seq = item['word_seq']
        ph_idx_to_word_idx = item['ph_idx_to_word_idx']
        wav_length = item['wav_length']
        audio_path = pathlib.Path(item['audio_path'])

        # Insert SPs into ph_seq and ph_idx_to_word_idx
        # Original: [A, B, C]
        # New: [SP, A, SP, B, SP, C, SP]
        if len(ph_seq) > 0:
            new_ph_seq = ["SP"] * (2 * len(ph_seq) + 1)
            new_ph_seq[1::2] = ph_seq
            
            new_ph_idx_to_word_idx = np.full(2 * len(ph_seq) + 1, -1, dtype="int32")
            new_ph_idx_to_word_idx[1::2] = ph_idx_to_word_idx
            
            ph_seq = new_ph_seq
            ph_idx_to_word_idx = new_ph_idx_to_word_idx
        
        # Run inference
        (
            ph_seq_pred,
            ph_intervals,
            word_seq_pred,
            word_intervals,
            confidence,
            _,  # ctc
            _,  # fig
            _,  # ph_seq_full
            _,  # ph_intervals_full
            ph2words,  # phoneme to word mapping
        ) = self.model._infer_once(
            input_feature, wav_length, ph_seq, word_seq, ph_idx_to_word_idx, False, False
        )
        
        return (
            audio_path,
            wav_length,
            confidence,
            ph_seq_pred,
            ph_intervals,
            word_seq_pred,
            word_intervals,
            ph2words,
        )


@click.command()
@click.option(
    "--config", "-c",
    default="configs/infer_config.yaml",
    type=str,
    help="Config file path",
)
def main(config):
    """Batch inference using preprocessed HDF5 data."""
    # Load config file
    print(f"Loading config from {config}...")
    with open(config, 'r') as f:
        cfg = yaml.safe_load(f)
    
    # Validate required parameters
    if not cfg.get('ckpt'):
        raise click.UsageError("'ckpt' is required in config file.")
    if not cfg.get('data'):
        raise click.UsageError("'data' (HDF5 file path) is required in config file.")
    
    print(f"Configuration:")
    print(f"  Checkpoint: {cfg['ckpt']}")
    print(f"  Data (HDF5): {cfg['data']}")
    print(f"  Mode: {cfg.get('mode', 'force')}")
    print(f"  AP Detector: {cfg.get('ap_detector', 'LoudnessSpectralcentroidAPDetector')}")
    print(f"  Output Formats: {cfg.get('out_formats', 'textgrid')}")
    print(f"  Save Confidence: {cfg.get('save_confidence', False)}")
    
    # Run inference
    runner = InferenceRunner(cfg)
    runner.run(cfg['data'])


if __name__ == "__main__":
    main()
