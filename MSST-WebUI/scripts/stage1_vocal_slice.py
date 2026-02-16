"""
Stage 1: Vocal Extraction + Smart Slicing

从完整歌曲中提取人声，并使用智能切片算法根据歌词时间戳进行切片。
输出保存到 {song_folder}/stage1/ 目录。

使用示例:
python scripts/stage1_vocal_slice.py \
    --model_path pretrain/vocal_models/big_beta6x.ckpt \
    --config_path configs/vocal_models/big_beta6x.yaml \
    --input_dir cloudmusic-sample-clean \
    --source_dir cloudmusic-sample \
    --output_subdir stage1 \
    --device_ids 0 1 2 3 \
    --pre_crop --mono --output_format flac
"""

import os
import sys
import argparse
import multiprocessing
import time
import logging
import warnings
import traceback
import json
import signal
from typing import List, Dict
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
import threading
import gc

# Add parent directory to path to import modules
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)

from contextlib import redirect_stderr

import librosa
import soundfile as sf
import numpy as np
import torch
from tqdm import tqdm

from inference.msst_infer import MSSeparator
from utils.logger import get_logger
from utils.smart_slicer import refine_boundaries
from utils.checkpoint import CheckpointManager, add_checkpoint_args

# Filter warnings
warnings.filterwarnings("ignore")


class VocalSliceProcessor:
    """Stage 1 处理器：人声提取 + 智能切片"""
    
    def __init__(
        self,
        model_path: str,
        config_path: str,
        model_type: str,
        device: str,
        gpu_id: int,
        output_format: str = "flac",
        use_tta: bool = False,
        audio_params: Dict = None,
        logger = None,
        mono: bool = False,
        slice_threshold: float = -40.0,
        slice_margin: int = 500,
        slice_min_duration: float = 2.0,
        slice_max_duration: float = 20.0,
        debug: bool = False,
    ):
        self.device = device
        self.gpu_id = gpu_id
        self.output_format = output_format
        self.audio_params = audio_params or {
            "wav_bit_depth": "PCM_16",
            "flac_bit_depth": "PCM_16",
            "mp3_bit_rate": "320k"
        }
        self.logger = logger or get_logger(console_level=logging.ERROR)
        self.mono = mono
        self.slice_threshold = slice_threshold
        self.slice_margin = slice_margin
        self.slice_min_duration_ms = slice_min_duration * 1000
        self.slice_max_duration_ms = slice_max_duration * 1000
        self.debug = debug
        
        # Load vocal extraction model
        self.logger.info(f"[GPU {gpu_id}] Loading vocal model: {os.path.basename(model_path)}")
        self.separator = MSSeparator(
            model_type=model_type,
            config_path=config_path,
            model_path=model_path,
            device=device,
            device_ids=[gpu_id],
            output_format=output_format,
            use_tta=use_tta,
            store_dirs="",
            audio_params=self.audio_params,
            logger=self.logger,
            debug=False
        )
        self.sample_rate = getattr(self.separator.config.audio, 'sample_rate', 44100)
        self.logger.info(f"[GPU {gpu_id}] Model loaded, sample_rate={self.sample_rate}")
    
    def extract_vocals(self, audio: np.ndarray) -> np.ndarray:
        """Extract vocals from audio, returns (samples, channels) array"""
        with open(os.devnull, 'w') as fnull:
            with redirect_stderr(fnull):
                results = self.separator.separate(audio)
        
        if 'vocals' not in results:
            raise ValueError(f"'vocals' not in results. Available: {list(results.keys())}")
        
        return results['vocals']  # Shape: (samples, channels)
    
    def slice_and_save_audio(self, audio: np.ndarray, sr: int, lyrics: list, store_dir: str):
        """
        Slice audio based on lyrics and save to store_dir
        
        Returns:
            (saved_count, debug_logs) tuple if debug mode is enabled
            saved_count otherwise
        """
        os.makedirs(store_dir, exist_ok=True)
        
        # Compute slice boundaries
        result = refine_boundaries(
            audio, sr, lyrics,
            threshold_db=self.slice_threshold,
            margin_ms=self.slice_margin,
            min_duration_ms=self.slice_min_duration_ms,
            max_duration_ms=self.slice_max_duration_ms,
            debug=self.debug
        )
        
        if self.debug:
            refined_slices, debug_logs = result
        else:
            refined_slices = result
            debug_logs = []
        
        saved_count = 0
        for slice_info in refined_slices:
            start_sample = slice_info['start_sample']
            end_sample = slice_info['end_sample']
            text = slice_info['text']
            # 使用原始歌词索引，确保与 metadata.lyric[i] 对应
            lyric_idx = slice_info.get('lyric_index', saved_count)
            
            # Bounds check
            if len(audio.shape) > 1:
                total_samples = audio.shape[0]
            else:
                total_samples = len(audio)
            
            if start_sample >= total_samples:
                continue
            end_sample = min(end_sample, total_samples)
            
            # Slice
            if len(audio.shape) > 1:
                slice_audio = audio[start_sample:end_sample, :]
            else:
                slice_audio = audio[start_sample:end_sample]
            
            # Mono output
            if self.mono and len(slice_audio.shape) > 1 and slice_audio.shape[1] > 1:
                slice_audio = slice_audio[:, 0]
            
            # Clean filename - 使用 lyric_idx 而非 enumerate 索引
            safe_text = text.replace('/', '_').replace('\\', '_').replace(':', '_').replace('*', '_').replace('?', '_').replace('"', '_').replace('<', '_').replace('>', '_').replace('|', '_')
            file_name = f"{lyric_idx}_{safe_text}"
            
            if self.output_format.lower() == "flac":
                file = os.path.join(store_dir, file_name + ".flac")
                sf.write(file, slice_audio, sr, subtype=self.audio_params["flac_bit_depth"])
            elif self.output_format.lower() == "mp3":
                file = os.path.join(store_dir, file_name + ".mp3")
                from pydub import AudioSegment
                if slice_audio.dtype != np.int16:
                    audio_int16 = (slice_audio * 32767).astype(np.int16)
                else:
                    audio_int16 = slice_audio
                audio_segment = AudioSegment(
                    audio_int16.tobytes(),
                    frame_rate=sr,
                    sample_width=audio_int16.dtype.itemsize,
                    channels=slice_audio.shape[1] if len(slice_audio.shape) > 1 else 1
                )
                audio_segment.export(file, format="mp3", bitrate=self.audio_params["mp3_bit_rate"])
            else:
                file = os.path.join(store_dir, file_name + ".wav")
                sf.write(file, slice_audio, sr, subtype=self.audio_params["wav_bit_depth"])
            
            saved_count += 1
        
        if self.debug:
            return saved_count, debug_logs
        return saved_count
    
    def del_cache(self):
        """Clean up model cache"""
        self.separator.del_cache()
        gc.collect()
        if "cuda" in self.device:
            torch.cuda.empty_cache()


def load_and_preprocess(task, args, sample_rate):
    """
    预加载单个任务的所有数据（在后台线程中执行）
    
    Returns:
        dict with preprocessed data or None if failed
    """
    audio_path, song_dir = task
    
    try:
        # Read metadata
        metadata_path = os.path.join(song_dir, "metadata.json")
        if not os.path.exists(metadata_path):
            return {'error': f"No metadata.json in {song_dir}"}
        
        with open(metadata_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        lyrics = metadata.get('lyric', [])
        
        if not lyrics:
            return {'error': f"No lyrics in {song_dir}"}
        
        # Get original duration from file metadata (fast)
        file_info = sf.info(audio_path)
        original_duration = file_info.duration
        
        # Load audio
        mix, sr_native = sf.read(audio_path)
        
        if mix.ndim > 1:
            mix = mix.T  # (T, C) -> (C, T)
        else:
            mix = mix[None, :]  # (T,) -> (1, T)
        
        if sr_native != sample_rate:
            mix = librosa.resample(mix, orig_sr=sr_native, target_sr=sample_rate)
        
        # Pre-crop based on lyrics
        crop_offset_ms = 0
        duration = original_duration
        if args.pre_crop and lyrics:
            first_lyric = lyrics[0]
            last_lyric = lyrics[-1]
            crop_start_ms = first_lyric.get('start', 0)
            crop_end_ms = last_lyric.get('start', 0) + last_lyric.get('duration', 0) + args.pre_crop_padding * 1000
            
            crop_start_sample = int(crop_start_ms * sample_rate / 1000)
            crop_end_sample = int(crop_end_ms * sample_rate / 1000)
            
            total_samples = mix.shape[1]
            crop_start_sample = max(0, crop_start_sample)
            crop_end_sample = min(total_samples, crop_end_sample)
            
            if crop_start_sample < crop_end_sample:
                mix = mix[:, crop_start_sample:crop_end_sample]
                crop_offset_ms = crop_start_ms
                duration = (crop_end_sample - crop_start_sample) / sample_rate
        
        # Adjust lyrics for pre-crop offset
        adjusted_lyrics = lyrics
        if crop_offset_ms > 0:
            adjusted_lyrics = []
            for lyric in lyrics:
                adjusted_lyric = lyric.copy()
                adjusted_lyric['start'] = lyric.get('start', 0) - crop_offset_ms
                adjusted_lyrics.append(adjusted_lyric)
        
        return {
            'audio_path': audio_path,
            'song_dir': song_dir,
            'mix': mix,
            'lyrics': adjusted_lyrics,
            'duration': duration,
        }
    
    except Exception as e:
        return {'error': f"Error loading {audio_path}: {str(e)}"}


def worker_process(
    gpu_id: int, 
    task_queue: multiprocessing.Queue, 
    args: argparse.Namespace, 
    result_queue: multiprocessing.Queue
):
    """Worker process for Stage 1 processing on a specific GPU with async I/O."""
    
    try:
        if args.device == "cuda":
            torch.cuda.set_device(gpu_id)
        device = f"cuda:{gpu_id}" if args.device == "cuda" else "cpu"
        
        audio_params = {
            "wav_bit_depth": args.wav_bit_depth,
            "flac_bit_depth": args.flac_bit_depth, 
            "mp3_bit_rate": args.mp3_bit_rate
        }
        
        worker_logger = get_logger(console_level=logging.ERROR, file_log=False)
        
        processor = VocalSliceProcessor(
            model_path=args.model_path,
            config_path=args.config_path,
            model_type=args.model_type,
            device=device,
            gpu_id=gpu_id,
            output_format=args.output_format,
            use_tta=args.use_tta,
            audio_params=audio_params,
            logger=worker_logger,
            mono=args.mono,
            slice_threshold=args.slice_threshold,
            slice_margin=args.slice_margin,
            slice_min_duration=args.slice_min_duration,
            slice_max_duration=args.slice_max_duration,
            debug=args.debug,
        )
        
        sample_rate = processor.sample_rate
        
        # === Async I/O Setup ===
        preload_queue = Queue(maxsize=2)  # Buffer up to 2 preloaded files
        
        def preload_worker():
            """Background thread to preload audio files"""
            load_executor = ThreadPoolExecutor(max_workers=1)
            pending_future = None
            
            while True:
                task = task_queue.get()
                if task is None:
                    # Wait for pending load to complete
                    if pending_future is not None:
                        try:
                            result = pending_future.result()
                            preload_queue.put(result)
                        except Exception:
                            pass
                    preload_queue.put(None)  # Signal end
                    load_executor.shutdown(wait=True)
                    break
                
                # Submit load task
                if pending_future is not None:
                    # Get result from previous load
                    try:
                        result = pending_future.result()
                        preload_queue.put(result)
                    except Exception as e:
                        preload_queue.put({'error': str(e)})
                
                # Start loading next file
                pending_future = load_executor.submit(
                    load_and_preprocess, task, args, sample_rate
                )
            
        # Start preload thread
        preload_thread = threading.Thread(target=preload_worker, daemon=True)
        preload_thread.start()
        
        # Async save executor - fire and forget, don't block GPU
        save_executor = ThreadPoolExecutor(max_workers=4)  # More workers to prevent backup
        pending_saves = []
        slice_count_tracker = {'total': 0}  # Track slice count for final stats
        
        def async_slice_and_save(vocals_copy, sr, lyrics, output_dir, song_dir, debug_mode):
            """Async save function for slicing and saving"""
            try:
                result = processor.slice_and_save_audio(vocals_copy, sr, lyrics, output_dir)
                
                if debug_mode:
                    saved_count, debug_logs = result
                    if debug_logs:
                        log_file = os.path.join(output_dir, "slice_debug.log")
                        with open(log_file, 'w', encoding='utf-8') as f:
                            f.write(f"# Slice boundary adjustments for: {os.path.basename(song_dir)}\n")
                            f.write(f"# Generated at: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                            for log_line in debug_logs:
                                f.write(log_line + "\n")
                    return saved_count
                else:
                    return result
            except Exception as e:
                return 0  # Return 0 slices on error
        
        # === Main Processing Loop ===
        while True:
            # Get preloaded data
            data = preload_queue.get()
            if data is None:
                break
            
            # Check for preload error
            if 'error' in data:
                result_queue.put(("error", data['error']))
                continue
            
            audio_path = data['audio_path']
            song_dir = data['song_dir']
            mix = data['mix']
            lyrics = data['lyrics']
            duration = data['duration']
            
            try:
                t0 = time.time()
                
                # GPU inference
                vocals = processor.extract_vocals(mix)
                t1 = time.time()
                infer_time = t1 - t0
                
                # Prepare for async save
                output_dir = os.path.join(song_dir, args.output_subdir)
                os.makedirs(output_dir, exist_ok=True)
                
                # Copy vocals for async save (main thread will free original)
                vocals_copy = vocals.copy()
                
                # Submit async save (fire-and-forget)
                future = save_executor.submit(
                    async_slice_and_save, 
                    vocals_copy, sample_rate, lyrics, output_dir, song_dir, args.debug
                )
                pending_saves.append(future)
                
                # Estimate slice count based on lyrics
                estimated_slice_count = len([l for l in lyrics if l.get('duration', 0) > 0])
                
                # Report result immediately after GPU inference
                # Only track: audio_path, audio_duration, gpu_infer_time, slice_count
                result_queue.put((
                    "success", audio_path, duration, infer_time, estimated_slice_count
                ))
                
                # Periodically clean up completed futures to prevent memory buildup
                if len(pending_saves) > 50:
                    pending_saves = [f for f in pending_saves if not f.done()]
                
                # Memory cleanup
                del mix, vocals
                
            except Exception as e:
                result_queue.put(("error", f"Error processing {audio_path}: {str(e)}"))
                if args.verbose:
                    print(traceback.format_exc())
        
        # Wait for all pending saves to complete before exiting
        for f in pending_saves:
            try:
                f.result()
            except Exception:
                pass  # Errors already handled, just ensure completion
        
        save_executor.shutdown(wait=True)
        preload_thread.join(timeout=5)
        
    except Exception as e:
        result_queue.put(("fatal", f"Worker {gpu_id} fatal error: {str(e)}"))
        if args.verbose:
            print(traceback.format_exc())
    finally:
        result_queue.put(("done", gpu_id))


def main():
    parser = argparse.ArgumentParser(
        description="Stage 1: Vocal Extraction + Smart Slicing",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    # Model Params
    parser.add_argument("--model_type", type=str, default="mel_band_roformer")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--config_path", type=str, default=None,
                        help="Config path (auto-inferred if not provided)")
    
    # I/O Params
    parser.add_argument("-i", "--input_dir", type=str, required=True,
                        help="Input directory containing song folders with metadata.json")
    parser.add_argument("--source_dir", type=str, default=None,
                        help="Source directory containing original audio files (default: same as input_dir)")
    parser.add_argument("--output_subdir", type=str, default="stage1",
                        help="Output subdirectory within each song folder")
    parser.add_argument("--extensions", nargs="+", 
                        default=[".wav", ".mp3", ".flac", ".m4a", ".ogg"])
    
    # Device Params
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--device_ids", nargs="+", type=int, default=[0])
    
    # Processing Params
    parser.add_argument("--use_tta", action="store_true")
    parser.add_argument("--pre_crop", action="store_true",
                        help="Pre-crop audio based on lyric timestamps")
    parser.add_argument("--pre_crop_padding", type=float, default=2.0,
                        help="Seconds to add after last lyric end (default: 2.0)")
    parser.add_argument("--mono", action="store_true")
    
    # Slicing Params
    parser.add_argument("--slice_threshold", type=float, default=-40.0)
    parser.add_argument("--slice_margin", type=int, default=500)
    parser.add_argument("--slice_min_duration", type=float, default=2.0)
    parser.add_argument("--slice_max_duration", type=float, default=20.0)
    
    # Output Params
    parser.add_argument("--output_format", default="flac", choices=["wav", "flac", "mp3"])
    parser.add_argument("--wav_bit_depth", default="PCM_16", choices=["PCM_16", "PCM_24", "PCM_32", "FLOAT"])
    parser.add_argument("--flac_bit_depth", default="PCM_16", choices=["PCM_16", "PCM_24"])
    parser.add_argument("--mp3_bit_rate", default="320k", choices=["96k", "128k", "192k", "256k", "320k"])
    
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--debug", action="store_true",
                        help="Enable debug mode, write slice boundary logs to stage1/slice_debug.log")
    
    # Add checkpoint arguments
    add_checkpoint_args(parser)
    
    args = parser.parse_args()
    
    # Default source_dir to input_dir
    if args.source_dir is None:
        args.source_dir = args.input_dir
    
    print("=" * 70)
    print("Stage 1: Vocal Extraction + Smart Slicing")
    print("=" * 70)
    print(f"Model: {os.path.basename(args.model_path)}")
    print(f"Input (metadata): {args.input_dir}")
    print(f"Source (audio): {args.source_dir}")
    print(f"Output subdir: {args.output_subdir}")
    print(f"GPUs: {args.device_ids}")
    print(f"Pre-crop: {args.pre_crop}")
    print(f"Checkpoint: {'disabled' if args.no_checkpoint else 'enabled'}")
    print("=" * 70)
    
    # Initialize checkpoint manager
    checkpoint = None
    if not args.no_checkpoint:
        checkpoint = CheckpointManager(
            checkpoint_dir=args.checkpoint_dir,
            stage_name="stage1",
            input_dir=args.input_dir,
        )
        if args.reset_checkpoint:
            checkpoint.reset()
    
    # Scan for song folders with metadata.json
    print("\nScanning for songs...")
    all_tasks = []
    extensions = tuple(args.extensions)
    
    for folder in os.listdir(args.input_dir):
        song_dir = os.path.join(args.input_dir, folder)
        if not os.path.isdir(song_dir):
            continue
        
        metadata_path = os.path.join(song_dir, "metadata.json")
        if not os.path.exists(metadata_path):
            continue
        
        # Find audio file from source_dir (same folder name)
        source_song_dir = os.path.join(args.source_dir, folder)
        if not os.path.isdir(source_song_dir):
            continue
        
        audio_file = None
        for f in os.listdir(source_song_dir):
            if f.lower().endswith(extensions):
                audio_file = os.path.join(source_song_dir, f)
                break
        
        if audio_file is None:
            continue
        
        # Check if already processed (file-based check, complementary to checkpoint)
        output_dir = os.path.join(song_dir, args.output_subdir)
        if not args.overwrite and os.path.exists(output_dir) and os.listdir(output_dir):
            # Also mark in checkpoint if not already
            if checkpoint:
                checkpoint.mark_completed((audio_file, song_dir))
            continue
        
        all_tasks.append((audio_file, song_dir))
    
    # Filter tasks using checkpoint (skip completed)
    if checkpoint:
        tasks = checkpoint.filter_pending_tasks(all_tasks)
        skipped = len(all_tasks) - len(tasks)
        if skipped > 0:
            print(f"[Checkpoint] 跳过 {skipped} 个已完成的任务")
    else:
        tasks = all_tasks
    
    total_tasks = len(tasks)
    if total_tasks == 0:
        print("No songs to process!")
        if checkpoint:
            checkpoint.finalize()
        return
    
    print(f"Found {total_tasks} songs to process\n")
    
    # Create task queue
    num_gpus = len(args.device_ids)
    task_queue = multiprocessing.Queue()
    for task in tasks:
        task_queue.put(task)
    
    for _ in range(num_gpus):
        task_queue.put(None)
    
    # Start workers
    result_queue = multiprocessing.Queue()
    processes = []
    
    for gpu_id in args.device_ids:
        p = multiprocessing.Process(
            target=worker_process,
            args=(gpu_id, task_queue, args, result_queue)
        )
        p.start()
        processes.append(p)
    
    # Monitor progress
    completed = 0
    active_workers = num_gpus
    total_slices = 0
    
    # Statistics tracking
    total_audio_duration = 0.0
    total_gpu_infer_time = 0.0
    batch_start_time = time.time()
    
    pbar = tqdm(total=total_tasks, unit="song", desc="Processing")
    
    # Signal handler for graceful shutdown (scancel sends SIGTERM)
    shutdown_requested = False
    def signal_handler(signum, frame):
        nonlocal shutdown_requested
        shutdown_requested = True
        print(f"\n[信号] 收到终止信号，正在保存断点...")
    
    signal.signal(signal.SIGTERM, signal_handler)
    
    try:
        while active_workers > 0:
            # Check for shutdown request
            if shutdown_requested:
                print("[信号] 正在终止 worker 进程...")
                for p in processes:
                    p.terminate()
                break
            
            if not result_queue.empty():
                message = result_queue.get()
                msg_type = message[0]
                
                if msg_type == "success":
                    _, audio_path, duration, infer_time, slice_count = message
                    
                    total_audio_duration += duration
                    total_gpu_infer_time += infer_time
                    
                    # Mark task as completed in checkpoint
                    if checkpoint:
                        # Find the original task tuple
                        for task in tasks:
                            if task[0] == audio_path:
                                checkpoint.mark_completed(task)
                                break
                    
                    completed += 1
                    total_slices += slice_count
                    pbar.update(1)
                elif msg_type == "error":
                    pbar.write(f"[ERROR] {message[1]}")
                elif msg_type == "fatal":
                    pbar.write(f"[FATAL] {message[1]}")
                elif msg_type == "done":
                    active_workers -= 1
            else:
                time.sleep(0.1)
                
    except KeyboardInterrupt:
        print("\n正在停止...")
        for p in processes:
            p.terminate()
    finally:
        pbar.close()
        for p in processes:
            p.join(timeout=5)  # 最多等待 5 秒
        # 强制保存断点
        if checkpoint:
            checkpoint.save(force=True)
    
    batch_end_time = time.time()
    batch_wall_time = batch_end_time - batch_start_time
    
    print(f"\n{'=' * 70}")
    print(f"Stage 1 统计信息")
    print(f"{'=' * 70}")
    print(f"处理歌曲数: {completed}")
    print(f"生成切片数: {total_slices}")
    print(f"总耗时: {batch_wall_time:.2f}s")
    print(f"音频总时长: {total_audio_duration:.2f}s ({total_audio_duration/3600:.2f}h)")
    
    if total_audio_duration > 0 and total_gpu_infer_time > 0:
        total_rtf = batch_wall_time / total_audio_duration
        avg_card_rtf = total_gpu_infer_time / total_audio_duration
        
        # GPU efficiency: how close to ideal parallel scaling
        ideal_rtf = avg_card_rtf / num_gpus
        gpu_efficiency = (ideal_rtf / total_rtf) * 100 if total_rtf > 0 else 0
        
        print(f"GPU推理总时间: {total_gpu_infer_time:.2f}s")
        print(f"-" * 70)
        print(f"总体 RTF (墙钟时间/音频时长): {total_rtf:.4f}")
        print(f"单卡平均 RTF (GPU时间/音频时长): {avg_card_rtf:.4f}")
        print(f"理论最优 RTF (单卡RTF/{num_gpus}卡): {ideal_rtf:.4f}")
        print(f"GPU 效率: {gpu_efficiency:.1f}%")
        
        if gpu_efficiency < 80:
            print(f"\n[WARNING] GPU效率低于80%，可能存在I/O瓶颈或负载不均")
    print(f"{'=' * 70}")
    
    # Finalize checkpoint
    if checkpoint:
        checkpoint.finalize()


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)
    main()
