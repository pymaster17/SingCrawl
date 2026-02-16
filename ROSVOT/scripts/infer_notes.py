#!/usr/bin/env python3
"""
ROSVOT Inference Script with TextGrid Support

This script processes audio files (.flac) with corresponding TextGrid files,
using the word-level timestamps from the "words" tier as constraints for the
ROSVOT model. The output note sequence is written back as a new tier in the
TextGrid file.

Supports multi-GPU parallel inference using DDP (Distributed Data Parallel).

Usage:
    # Single GPU
    python scripts/infer_notes.py --data_dir dataset/

    # Multi-GPU (e.g., 4 GPUs)
    CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/infer_notes.py --data_dir dataset/

Example:
    python scripts/infer_notes.py --data_dir sample/ --output_dir output/notes/
    
    # With multi-GPU and custom batch size
    CUDA_VISIBLE_DEVICES=0,1 python scripts/infer_notes.py --data_dir sample/ --bsz 64 --max_tokens 200000
"""

import os
import json
import sys
import argparse
import math
import traceback
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

import torchaudio
import numpy as np
from tqdm import tqdm
import torch
import torch.multiprocessing as mp
from torch.utils.data import Dataset
from torch.distributed import init_process_group
import torch.distributed as dist
from textgrid import TextGrid, IntervalTier

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.commons.hparams import set_hparams
from utils.commons.ckpt_utils import load_ckpt
from utils.commons.tensor_utils import move_to_cuda
from utils.commons.dataset_utils import pad_or_cut_xd, collate_1d_or_2d, build_dataloader
from utils.audio import get_wav_num_frames
from utils.audio.mel import MelNet
from utils.audio.pitch_utils import norm_interp_f0, denorm_f0, f0_to_coarse, boundary2Interval
from modules.pe.rmvpe import RMVPE
from modules.rosvot.rosvot import MidiExtractor
from data_gen.rosvot_binarizer import align_word
from tasks.rosvot.dataset import get_mel_len
from tasks.rosvot.rosvot_utils import bd_to_durs, regulate_real_note_itv, regulate_ill_slur


def parse_args():
    parser = argparse.ArgumentParser(description='ROSVOT Inference with TextGrid Support')
    parser.add_argument(
        '--data_dir',
        type=str,
        required=True,
        help='Root directory containing song folders with .flac and .TextGrid files'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='',
        help='Output directory for results. If empty, modifies TextGrid files in place.'
    )
    parser.add_argument(
        '--ckpt',
        type=str,
        default='checkpoints/rosvot/model.pt',
        help='Path to ROSVOT checkpoint'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='',
        help='Path to config file. If not provided, inferred from checkpoint directory.'
    )
    parser.add_argument(
        '--thr',
        type=float,
        default=0.85,
        help='Threshold to determine note boundaries'
    )
    parser.add_argument(
        '--max_frames',
        type=int,
        default=30000,
        help='Maximum frames for one sample'
    )
    parser.add_argument(
        '--bsz',
        type=int,
        default=32,
        help='Batch size for inference'
    )
    parser.add_argument(
        '--max_tokens',
        type=int,
        default=150000,
        help='Max tokens for batching'
    )
    parser.add_argument(
        '--ds_workers',
        type=int,
        default=4,
        help='Number of dataloader workers for parallel data loading'
    )
    parser.add_argument(
        '--save_workers',
        type=int,
        default=4,
        help='Number of workers for parallel TextGrid saving'
    )
    parser.add_argument(
        '--word_tier',
        type=str,
        default='word',
        help='Name of the words tier in TextGrid'
    )
    parser.add_argument(
        '--pitch_tier',
        type=str,
        default='pitch',
        help='Name of the output pitch tier in TextGrid (MIDI pitch values)'
    )
    parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='Print detailed information'
    )
    parser.add_argument(
        '--edge_padding',
        type=float,
        default=0.5,
        help='Duration (in seconds) of silence to pad at audio start/end to mitigate edge effects. Set to 0 to disable.'
    )
    return parser.parse_args()


def scan_dataset(data_dir: str, word_tier: str, verbose: bool = False) -> List[Dict]:
    """
    Scan dataset directory for all audio-TextGrid pairs.
    
    Expected structure:
        data_dir/
            song_name_1/
                1_lyrics.flac
                1_lyrics.TextGrid
                1_lyrics.json (optional)
                2_lyrics.flac
                2_lyrics.TextGrid
                2_lyrics.json (optional)
                ...
            song_name_2/
                ...
    
    Returns:
        List of item dicts with wav_fn, word_durs, textgrid_path, json_path
    """
    data_path = Path(data_dir)
    items = []
    errors = []
    
    # Find all .flac files recursively
    flac_files = sorted(data_path.rglob('*.flac'))
    
    print(f"| Scanning {data_dir}...")
    print(f"| Found {len(flac_files)} audio files")
    
    # Use thread pool for parallel TextGrid reading
    def load_item(flac_file):
        textgrid_file = flac_file.with_suffix('.TextGrid')
        if not textgrid_file.exists():
            return None, f"TextGrid not found: {textgrid_file}"
        
        try:
            tg = TextGrid.fromFile(str(textgrid_file))
            word_durs = None
            for tier in tg:
                if tier.name == word_tier:
                    word_durs = [interval.maxTime - interval.minTime for interval in tier]
                    break
            
            if word_durs is None:
                return None, f"Tier '{word_tier}' not found in {textgrid_file}"
            
            # Check for corresponding JSON file
            json_file = flac_file.with_suffix('.json')
            json_path = str(json_file) if json_file.exists() else None
            
            return {
                'item_name': str(flac_file),
                'wav_fn': str(flac_file),
                'word_durs': word_durs,
                'textgrid_path': str(textgrid_file),
                'textgrid_maxtime': tg.maxTime,  # Store exact maxTime for precision
                'json_path': json_path,
            }, None
        except Exception as e:
            return None, f"Failed to load {textgrid_file}: {e}"
    
    # Parallel loading with progress bar
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(load_item, f): f for f in flac_files}
        
        for future in tqdm(as_completed(futures), total=len(futures), desc="| Loading metadata"):
            item, error = future.result()
            if item:
                items.append(item)
            elif error and verbose:
                errors.append(error)
    
    if errors and verbose:
        print(f"| Warnings ({len(errors)} items skipped):")
        for e in errors[:10]:  # Show first 10
            print(f"  - {e}")
        if len(errors) > 10:
            print(f"  ... and {len(errors) - 10} more")
    
    # Sort by file size for better batching (longer files first)
    items.sort(key=lambda x: -len(x['word_durs']))
    
    return items


class TextGridInferDataset(Dataset):
    """Dataset for inference with TextGrid word boundaries."""
    
    def __init__(self, items: List[Dict], hparams: Dict, num_workers: int = 4, edge_padding: float = 0.5):
        self.hparams = hparams
        self.hop_size = hparams['hop_size']
        self.sr = hparams['audio_sample_rate']
        self.items = items
        self.num_workers = num_workers
        
        # Edge padding configuration
        self.edge_padding_sec = edge_padding
        self.edge_padding_samples = int(edge_padding * self.sr)
        self.edge_padding_frames = int(edge_padding * self.sr / self.hop_size)
        
        # Pre-compute sizes for batching
        self.sizes = []
        for item in items:
            # Estimate size from word durations (faster than loading audio)
            total_dur = sum(item['word_durs'])
            # Account for edge padding on both sides
            estimated_frames = int(total_dur * self.sr / self.hop_size) + 2 * self.edge_padding_frames
            self.sizes.append(min(estimated_frames, hparams['max_frames']))
    
    def __len__(self):
        return len(self.items)
    
    def __getitem__(self, idx):
        hparams = self.hparams
        item = self.items[idx]
        item_name = item['item_name']
        
        try:
            # Load audio using soundfile (torchaudio 2.10+ requires torchcodec/FFmpeg)
            import soundfile as sf
            wav_data, file_sr = sf.read(item['wav_fn'], dtype='float32')
            wav = torch.from_numpy(wav_data)
            
            # Convert to mono if stereo
            if wav.ndim == 2:
                wav = wav.mean(dim=1)
            
            # Resample if needed
            if file_sr != self.sr:
                wav = torchaudio.functional.resample(wav, file_sr, self.sr)
            
            wav = wav.numpy()
            original_wav_len = wav.shape[-1]
            
            # Apply edge padding: add silence at start and end
            if self.edge_padding_samples > 0:
                padding = np.zeros(self.edge_padding_samples, dtype=wav.dtype)
                wav = np.concatenate([padding, wav, padding])
            
            mel_len = get_mel_len(wav.shape[-1], self.hop_size)
            
            # Process word durations - add padding duration as first and last "word"
            raw_word_durs = item['word_durs'].copy()
            word_durs = []
            for i, wd in enumerate(raw_word_durs):
                if wd < hparams.get('min_word_dur', 20) / 1000:
                    if i == 0 and len(raw_word_durs) > 1:
                        raw_word_durs[i + 1] += wd
                    elif word_durs:
                        word_durs[-1] += wd
                else:
                    word_durs.append(wd)
            
            # Prepend and append padding duration as pseudo-words
            if self.edge_padding_sec > 0:
                word_durs = [self.edge_padding_sec] + word_durs + [self.edge_padding_sec]
            
            # Align words to mel frames
            mel2word, _ = align_word(word_durs, mel_len, self.hop_size, self.sr)
            if mel2word[0] == 0:
                mel2word = [i + 1 for i in mel2word]
            mel2word_len = sum((np.array(mel2word) > 0).astype(int))
            word_durs_tensor = torch.FloatTensor(word_durs[:hparams['max_input_tokens']])
            
            # Compute lengths
            max_frames = hparams['max_frames']
            T = min(mel_len, mel2word_len)
            real_len = T
            T = math.ceil(min(T, max_frames) / hparams['frames_multiple']) * hparams['frames_multiple']
            
            # Build sample
            mel_nonpadding = torch.zeros(T)
            mel_nonpadding[:real_len] = 1.0
            
            mel2word_tensor = pad_or_cut_xd(torch.LongTensor(mel2word), T, 0)
            
            # Create word boundary tensor
            word_bd = torch.zeros_like(mel2word_tensor)
            for i in range(1, real_len):
                if mel2word_tensor[i] != mel2word_tensor[i - 1]:
                    word_bd[i] = 1
            
            return {
                'id': idx,
                'item_name': item_name,
                'textgrid_path': item['textgrid_path'],
                'json_path': item.get('json_path'),  # Can be None if no JSON exists
                'real_len': real_len,
                'len': T,
                'wav': torch.from_numpy(wav),
                'mel_nonpadding': mel_nonpadding,
                'mel2word': mel2word_tensor,
                'word_dur': word_durs_tensor,
                'word_len': word_durs_tensor.shape[0],
                'word_bd': word_bd.long(),
                'padding_frames': self.edge_padding_frames,
                'padding_sec': self.edge_padding_sec,
                'original_duration': item.get('textgrid_maxtime', original_wav_len / self.sr),  # Use TextGrid maxTime for precision
                'error': None,
            }
        except Exception as e:
            # Return error item to be skipped
            return {
                'id': idx,
                'item_name': item_name,
                'error': str(e),
            }
    
    def collater(self, samples):
        # Filter out error samples
        valid_samples = [s for s in samples if s.get('error') is None]
        error_samples = [s for s in samples if s.get('error') is not None]
        
        if len(valid_samples) == 0:
            return {'nsamples': 0, 'errors': error_samples}
        
        return {
            'id': torch.LongTensor([s['id'] for s in valid_samples]),
            'item_name': [s['item_name'] for s in valid_samples],
            'textgrid_path': [s['textgrid_path'] for s in valid_samples],
            'json_path': [s['json_path'] for s in valid_samples],
            'nsamples': len(valid_samples),
            'mel_nonpadding': collate_1d_or_2d([s['mel_nonpadding'] for s in valid_samples], 0.0),
            'real_lens': [s['real_len'] for s in valid_samples],
            'lens': [s['len'] for s in valid_samples],
            'wav': collate_1d_or_2d([s['wav'] for s in valid_samples], 0.0),
            'mel2word': collate_1d_or_2d([s['mel2word'] for s in valid_samples], 0),
            'word_durs': collate_1d_or_2d([s['word_dur'] for s in valid_samples], 0.0),
            'word_bd': collate_1d_or_2d([s['word_bd'] for s in valid_samples], 0.0),
            'word_lens': [s['word_len'] for s in valid_samples],
            'padding_frames': [s['padding_frames'] for s in valid_samples],
            'padding_sec': [s['padding_sec'] for s in valid_samples],
            'original_duration': [s['original_duration'] for s in valid_samples],
            'errors': error_samples,
        }
    
    def ordered_indices(self):
        return list(range(len(self)))
    
    def num_tokens(self, idx):
        return self.sizes[idx]


class AsyncTextGridWriter:
    """Async writer for TextGrid and JSON files using thread pool."""
    
    def __init__(self, num_workers: int = 4):
        self.executor = ThreadPoolExecutor(max_workers=num_workers)
        self.futures = []
        self.lock = threading.Lock()
        self.success_count = 0
        self.error_count = 0
    
    def submit(self, input_path: str, output_path: str, 
               note_intervals: np.ndarray, note_pitches: np.ndarray,
               pitch_tier: str,
               json_input_path: Optional[str] = None,
               json_output_path: Optional[str] = None,
               original_word_durs: Optional[np.ndarray] = None):
        """Submit a write task for TextGrid and optionally JSON.
        
        Args:
            input_path: Path to input TextGrid file
            output_path: Path to output TextGrid file
            note_intervals: Array of [start, end] pairs for each note
            note_pitches: Array of MIDI pitch values
            pitch_tier: Name of the tier to write (default: 'pitch_dur')
            json_input_path: Path to input JSON file (optional)
            json_output_path: Path to output JSON file (optional)
            original_word_durs: Original word durations without padding (for pitch2words calculation)
        """
        future = self.executor.submit(
            self._write_files,
            input_path, output_path, note_intervals, note_pitches, pitch_tier,
            json_input_path, json_output_path, original_word_durs
        )
        self.futures.append(future)
    
    def _compute_pitch2word(self, note_intervals: np.ndarray, word_durs: np.ndarray) -> List[int]:
        """Compute pitch2words mapping based on interval containment.
        
        For each pitch interval, find which word it belongs to.
        A pitch belongs to a word if its center point falls within the word interval.
        
        Args:
            note_intervals: Array of [start, end] pairs for each pitch
            word_durs: Original word durations (without padding)
        
        Returns:
            List of word indices (0-based) for each pitch
        """
        # Build word intervals from word_durs
        word_intervals = []
        current_time = 0.0
        for dur in word_durs:
            word_intervals.append((current_time, current_time + dur))
            current_time += dur
        
        pitch2words = []
        for start, end in note_intervals:
            # Use center point of pitch interval to determine word
            center = (start + end) / 2
            
            # Find which word contains this center point
            word_idx = 0
            for i, (w_start, w_end) in enumerate(word_intervals):
                if w_start <= center < w_end:
                    word_idx = i
                    break
                elif center >= w_end and i == len(word_intervals) - 1:
                    # Past the last word, assign to last word
                    word_idx = i
            
            pitch2words.append(word_idx)
        
        return pitch2words
    
    def _write_files(self, input_path: str, output_path: str,
                     note_intervals: np.ndarray, note_pitches: np.ndarray,
                     pitch_tier: str,
                     json_input_path: Optional[str],
                     json_output_path: Optional[str],
                     original_word_durs: Optional[np.ndarray]) -> bool:
        """Write pitch_dur tier to TextGrid file and update JSON file."""
        success = True
        
        # Write TextGrid
        try:
            tg = TextGrid.fromFile(input_path)
            
            # Create new TextGrid to avoid deletion issues
            new_tg = TextGrid(name=tg.name, minTime=tg.minTime, maxTime=tg.maxTime)
            
            # Copy existing tiers except the notes tier
            for tier in tg:
                if tier.name != pitch_tier:
                    new_tg.append(tier)
            
            # Create new notes tier
            notes = IntervalTier(name=pitch_tier, minTime=tg.minTime, maxTime=tg.maxTime)
            
            num_intervals = len(note_intervals)
            for i, ((start, end), pitch) in enumerate(zip(note_intervals, note_pitches)):
                # Clip to tier boundaries to avoid ValueError
                start = max(start, notes.minTime)
                end = min(end, notes.maxTime)
                
                # For the first interval, ensure start exactly matches minTime
                if i == 0:
                    start = notes.minTime
                
                # For the last interval, force end time to exactly match maxTime
                # This prevents the textgrid library from auto-creating a tiny gap interval
                if i == num_intervals - 1:
                    end = notes.maxTime
                
                if start < end:  # Ensure valid interval
                    notes.add(start, end, str(int(pitch)))
            
            # CRITICAL FIX: If last interval doesn't end at maxTime, recreate the tier
            # This handles edge cases where textgrid library might have issues
            if len(notes) > 0 and notes[-1].maxTime != notes.maxTime:
                # Collect all intervals
                intervals_data = [(itv.minTime, itv.maxTime, itv.mark) for itv in notes]
                # Fix the last one
                intervals_data[-1] = (intervals_data[-1][0], notes.maxTime, intervals_data[-1][2])
                
                # Recreate the tier
                notes = IntervalTier(name=pitch_tier, minTime=tg.minTime, maxTime=tg.maxTime)
                for start, end, mark in intervals_data:
                    notes.add(start, end, mark)
            
            new_tg.append(notes)
            
            # Ensure output directory exists
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            new_tg.write(output_path)
            
        except Exception as e:
            print(f"| Error writing TextGrid to {output_path}: {e}")
            traceback.print_exc()
            success = False
        
        # Write JSON if paths are provided
        if json_input_path and json_output_path and original_word_durs is not None:
            try:
                # Load existing JSON
                with open(json_input_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                # Compute pitch durations from intervals
                pitch_durs = [round(end - start, 5) for start, end in note_intervals]
                
                # Compute pitch2word mapping
                pitch2word = self._compute_pitch2word(note_intervals, original_word_durs)
                
                # Add new fields
                data['pitch'] = [int(p) for p in note_pitches]
                data['pitch_dur'] = pitch_durs
                data['pitch2word'] = pitch2word
                
                # Ensure output directory exists
                Path(json_output_path).parent.mkdir(parents=True, exist_ok=True)
                
                # Write updated JSON
                with open(json_output_path, 'w', encoding='utf-8') as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
                    
            except Exception as e:
                print(f"| Error writing JSON to {json_output_path}: {e}")
                traceback.print_exc()
                success = False
        
        with self.lock:
            if success:
                self.success_count += 1
            else:
                self.error_count += 1
        
        return success
    
    def wait_all(self):
        """Wait for all pending writes to complete."""
        for future in as_completed(self.futures):
            pass  # Results already counted in _write_files
    
    def shutdown(self):
        """Shutdown the executor."""
        self.executor.shutdown(wait=True)
    
    def get_stats(self):
        """Get success/error counts."""
        return self.success_count, self.error_count


class TextGridRosvotInfer:
    """ROSVOT inference with TextGrid input/output and multi-GPU parallel processing."""
    
    def __init__(self, args, num_gpus: int = -1):
        self.args = args
        self.hparams = None
        
        # Determine number of GPUs
        if num_gpus == -1:
            all_gpu_ids = [int(x) for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x != '']
            self.num_gpus = len(all_gpu_ids) if all_gpu_ids else 0
        else:
            self.num_gpus = num_gpus
        
        # Will be set per-worker
        self.model = None
        self.mel_net = None
        self.pe = None
        self.device = None
        self.writer = None
    
    def _load_config(self):
        """Load config (can be called from any process)."""
        args = self.args
        ckpt_path = args.ckpt
        config_path = Path(ckpt_path).with_name('config.yaml') if args.config == '' else Path(args.config)
        config_path = str(config_path.resolve())
        
        self.hparams = set_hparams(
            config=config_path,
            print_hparams=False,  # Only print once in main process
            hparams_str=f"max_frames={args.max_frames},note_bd_threshold={args.thr}"
        )
        return self.hparams
    
    def _build_models(self, device: torch.device, verbose: bool = False):
        """Build models on the specified device."""
        args = self.args
        hparams = self.hparams
        
        # Load main model
        model = MidiExtractor(hparams)
        load_ckpt(model, args.ckpt, verbose=verbose)
        model.eval()
        model.to(device)
        
        # Load mel network
        mel_net = MelNet(hparams)
        mel_net.to(device)
        
        # Load pitch extractor
        pe = None
        if hparams['use_pitch_embed']:
            pe = RMVPE(hparams['pe_ckpt'], device=device)
        
        return model, mel_net, pe
    
    def run(self, items: List[Dict]) -> Tuple[int, int]:
        """
        Run inference on items with multi-GPU support.
        
        Returns:
            (success_count, error_count)
        """
        # Load config in main process first
        self._load_config()
        
        if self.args.verbose:
            print(f"| Config loaded from: {self.args.config or Path(self.args.ckpt).with_name('config.yaml')}")
        
        if self.num_gpus > 1:
            print(f"| Running with {self.num_gpus} GPUs (DDP mode)")
            return self._run_multi_gpu(items)
        else:
            device_str = 'cuda:0' if self.num_gpus == 1 else 'cpu'
            print(f"| Running on {device_str} (single device mode)")
            return self._run_single_gpu(items, device_str)
    
    def _run_single_gpu(self, items: List[Dict], device_str: str = 'cuda:0') -> Tuple[int, int]:
        """Run inference on a single GPU/CPU."""
        self.device = torch.device(device_str)
        self.model, self.mel_net, self.pe = self._build_models(self.device, verbose=self.args.verbose)
        self.writer = AsyncTextGridWriter(num_workers=self.args.save_workers)
        
        print(f"| Models loaded on {self.device}")
        
        success, errors = self._run_inference_loop(items, rank=0, is_main=True)
        
        # Wait for all async writes to complete
        print("| Waiting for file writes to complete...")
        self.writer.wait_all()
        self.writer.shutdown()
        
        write_success, write_errors = self.writer.get_stats()
        return write_success, errors + write_errors
    
    def _run_multi_gpu(self, items: List[Dict]) -> Tuple[int, int]:
        """Run inference on multiple GPUs using multiprocessing."""
        # Use a Queue to collect results from all workers
        result_queue = mp.Queue()
        
        processes = []
        for rank in range(self.num_gpus):
            p = mp.Process(
                target=self._worker_process,
                args=(rank, items, result_queue)
            )
            p.start()
            processes.append(p)
        
        # Collect results from all workers
        total_success = 0
        total_errors = 0
        
        for _ in range(self.num_gpus):
            success, errors = result_queue.get()
            total_success += success
            total_errors += errors
        
        # Wait for all processes to finish
        for p in processes:
            p.join()
        
        return total_success, total_errors
    
    def _worker_process(self, rank: int, items: List[Dict], result_queue: mp.Queue):
        """Worker process for multi-GPU inference."""
        try:
            # Initialize DDP
            init_process_group(
                backend="nccl",
                init_method="tcp://localhost:54321",
                world_size=self.num_gpus,
                rank=rank
            )
            
            # Build models on this GPU
            self.device = torch.device(f"cuda:{rank}")
            self._load_config()  # Reload config in worker process
            self.model, self.mel_net, self.pe = self._build_models(self.device, verbose=(rank == 0))
            self.writer = AsyncTextGridWriter(num_workers=self.args.save_workers)
            
            if rank == 0:
                print(f"| Models loaded on {self.num_gpus} GPUs")
            
            # Run inference
            is_main = (rank == 0)
            success, errors = self._run_inference_loop(items, rank=rank, is_main=is_main)
            
            # Wait for writes and get stats
            self.writer.wait_all()
            self.writer.shutdown()
            
            write_success, write_errors = self.writer.get_stats()
            
            # Send results back
            result_queue.put((write_success, errors + write_errors))
            
            # Clean up DDP
            dist.destroy_process_group()
            
        except Exception as e:
            print(f"| Worker {rank} error: {e}")
            traceback.print_exc()
            result_queue.put((0, 1))
    
    @torch.no_grad()
    def _run_inference_loop(self, items: List[Dict], rank: int = 0, is_main: bool = True) -> Tuple[int, int]:
        """
        Core inference loop. Can be called from single GPU or multi-GPU mode.
        
        Returns:
            (success_count, error_count) - before async writer stats
        """
        args = self.args
        hparams = self.hparams
        
        # Build dataset and dataloader
        dataset = TextGridInferDataset(items, hparams, num_workers=args.ds_workers, edge_padding=args.edge_padding)
        loader = build_dataloader(
            dataset, shuffle=False,
            max_tokens=args.max_tokens,
            max_sentences=args.bsz,
            use_ddp=(self.num_gpus > 1)  # Enable DDP sampler for multi-GPU
        )
        
        if is_main:
            total_batches = len(loader)
            loader = tqdm(loader, desc=f"| Inferring [GPUs={max(1, self.num_gpus)}]", total=total_batches)
        
        error_count = 0
        
        for batch in loader:
            if batch is None or batch.get('nsamples', 0) == 0:
                if batch and 'errors' in batch:
                    error_count += len(batch['errors'])
                    if args.verbose:
                        for err in batch['errors']:
                            print(f"| Dataset Error for {err.get('item_name')}: {err.get('error')}")
                continue
            
            # Count errors in this batch
            if 'errors' in batch:
                error_count += len(batch['errors'])
                if args.verbose:
                    for err in batch['errors']:
                        print(f"| Dataset Error for {err.get('item_name')}: {err.get('error')}")
            
            batch = move_to_cuda(batch, rank)
            bsz = batch['nsamples']
            
            # Get pitch
            if hparams['use_pitch_embed']:
                f0s, uvs = self.pe.get_pitch_batch(
                    batch['wav'],
                    sample_rate=hparams['audio_sample_rate'],
                    hop_size=hparams['hop_size'],
                    lengths=batch['real_lens'],
                    fmax=hparams['f0_max'],
                    fmin=hparams['f0_min']
                )
                f0_batch, uv_batch, pitch_batch = [], [], []
                for i, (f0, uv) in enumerate(zip(f0s, uvs)):
                    T = batch['lens'][i]
                    f0, uv = norm_interp_f0(f0[:T])
                    f0 = pad_or_cut_xd(torch.FloatTensor(f0), T, 0)
                    uv = pad_or_cut_xd(torch.FloatTensor(uv), T, 0)
                    f0_batch.append(f0)
                    uv_batch.append(uv)
                    pitch_batch.append(f0_to_coarse(denorm_f0(f0, uv)))
                
                f0 = collate_1d_or_2d(f0_batch).to(self.device)
                uv = collate_1d_or_2d(uv_batch).long().to(self.device)
                pitch_coarse = collate_1d_or_2d(pitch_batch).to(self.device)
            else:
                f0 = uv = pitch_coarse = None
            
            # Get mel
            mel = self.mel_net(batch['wav'])
            mel = pad_or_cut_xd(mel, max(batch['lens']), 1)
            mel_nonpadding = batch['mel_nonpadding']
            mel = (mel.transpose(1, 2) * mel_nonpadding.unsqueeze(1)).transpose(1, 2)
            mel_nonpadding = mel.abs().sum(-1) > 0
            
            # Get word boundaries
            word_bd = batch['word_bd']
            
            # Run model
            mel_input = mel[:, :, :hparams.get('use_mel_bins', 80)]
            outputs = self.model(
                mel=mel_input,
                word_bd=word_bd,
                pitch=pitch_coarse,
                uv=uv,
                non_padding=mel_nonpadding,
                train=False
            )
            
            # Process outputs
            real_lens = batch['real_lens']
            note_lengths = outputs['note_lengths'].cpu().numpy()
            
            for idx in range(bsz):
                self._process_and_save(
                    batch['item_name'][idx],
                    batch['textgrid_path'][idx],
                    batch['json_path'][idx],  # Can be None
                    outputs['note_bd_pred'][idx].cpu().numpy()[:real_lens[idx]],
                    outputs['note_pred'][idx].cpu().numpy()[:note_lengths[idx]],
                    word_bd[idx].cpu().numpy()[:real_lens[idx]],
                    batch['word_durs'][idx][:batch['word_lens'][idx]].cpu().numpy(),
                    batch['padding_sec'][idx],
                    batch['original_duration'][idx]
                )
        
        return 0, error_count  # Success count comes from writer
    
    def _process_and_save(self, item_name, textgrid_path, json_path, note_bd_pred, note_pred, word_bd, word_durs, padding_sec, original_duration):
        """Process result and submit async write.
        
        Args:
            json_path: Path to JSON file (can be None if no JSON exists)
            padding_sec: Duration of padding added at start/end (in seconds)
            original_duration: Original audio duration before padding (in seconds)
        """
        args = self.args
        hparams = self.hparams
        
        if note_pred.shape == (0,):
            return
        
        # Get note intervals
        note_itv_pred = boundary2Interval(note_bd_pred)
        

        
        # Regulate note intervals with word boundaries
        try:
            note_itv_pred_secs, note2words = regulate_real_note_itv(
                note_itv_pred, note_bd_pred, word_bd, word_durs,
                hparams['hop_size'], hparams['audio_sample_rate']
            )
            note_pred, note_itv_pred_secs, note2words = regulate_ill_slur(
                note_pred, note_itv_pred_secs, note2words
            )
        except Exception as e:
            note_itv_pred_secs = note_itv_pred * hparams['hop_size'] / hparams['audio_sample_rate']
        
        # === Apply edge padding offset and filtering ===
        if padding_sec > 0:
            # Offset all note intervals by subtracting the padding duration
            note_itv_pred_secs = note_itv_pred_secs - padding_sec
            

            
            # Filter out notes that are entirely in the padding regions
            # Also filter out notes that would become too short (< 1ms) after clamping
            min_duration = 0.001  # 1ms minimum interval duration

            # Calculate strict end time based on the last word boundary
            # word_durs contains [pad, word1, ..., wordN, pad]
            # The end of the wordN corresponds to sum(word_durs) - 2 * padding_sec (in unshifted time)
            # This ensures we strictly clip to the end of the last actual word
            strict_end_time = np.sum(word_durs) - 2 * padding_sec
            
            valid_mask = []
            for i, (start, end) in enumerate(note_itv_pred_secs):
                # After clamping, the interval would be:
                # clamped_start = max(start, 0)
                # clamped_end = min(end, strict_end_time)
                clamped_start = max(start, 0)
                clamped_end = min(end, strict_end_time)
                clamped_duration = clamped_end - clamped_start
                
                # Keep only if the clamped interval has meaningful duration
                # This naturally filters out the final padding inference which starts >= strict_end_time
                if clamped_duration >= min_duration:
                    valid_mask.append(True)
                else:
                    valid_mask.append(False)
            
            valid_mask = np.array(valid_mask)
            note_itv_pred_secs = note_itv_pred_secs[valid_mask]
            note_pred = note_pred[valid_mask]
            

            
            # Clamp note intervals to [0, strict_end_time]
            if len(note_itv_pred_secs) > 0:
                note_itv_pred_secs[:, 0] = np.maximum(note_itv_pred_secs[:, 0], 0)
                note_itv_pred_secs[:, 1] = np.minimum(note_itv_pred_secs[:, 1], strict_end_time)
                

        
        if note_pred.shape == (0,) or len(note_itv_pred_secs) == 0:
            return
        
        # Determine output paths
        if args.output_dir:
            output_dir = Path(args.output_dir)
            try:
                relative_path = Path(textgrid_path).relative_to(Path(args.data_dir))
            except ValueError:
                relative_path = Path(textgrid_path).name
            output_path = str(output_dir / relative_path)
            
            # JSON output path (if JSON input exists)
            if json_path:
                try:
                    json_relative_path = Path(json_path).relative_to(Path(args.data_dir))
                except ValueError:
                    json_relative_path = Path(json_path).name
                json_output_path = str(output_dir / json_relative_path)
            else:
                json_output_path = None
        else:
            output_path = textgrid_path
            json_output_path = json_path  # In-place modification
        
        # Calculate original word_durs without padding for pitch2words calculation
        # word_durs contains [pad, word1, ..., wordN, pad] when padding_sec > 0
        if padding_sec > 0:
            # Remove padding durations from the list
            original_word_durs = word_durs[1:-1]  # Skip first and last padding entries
        else:
            original_word_durs = word_durs
        

        
        # Submit async write (TextGrid and optionally JSON)
        self.writer.submit(
            textgrid_path, output_path,
            note_itv_pred_secs, note_pred,
            args.pitch_tier,
            json_input_path=json_path,
            json_output_path=json_output_path,
            original_word_durs=original_word_durs
        )


def main():
    args = parse_args()
    
    # Scan dataset
    items = scan_dataset(args.data_dir, args.word_tier, args.verbose)
    
    if not items:
        print("| No valid items to process")
        return
    
    print(f"| Total: {len(items)} items to process")
    
    # Run inference (setup is now handled internally)
    inferencer = TextGridRosvotInfer(args)
    success, errors = inferencer.run(items)
    
    # Summary
    print(f"\n| Done!")
    print(f"| Success: {success}")
    print(f"| Errors: {errors}")


if __name__ == '__main__':
    # Set multiprocessing start method for CUDA compatibility
    mp.set_start_method('spawn', force=True)
    main()

