
import os
import sys
import argparse
import multiprocessing
import time
import logging
import warnings
import traceback
import signal
from typing import List, Dict
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
import threading

# Add parent directory to path to import modules
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)

from contextlib import redirect_stderr

import librosa
import soundfile as sf
import torch
from tqdm import tqdm

from inference.msst_infer import MSSeparator
from utils.logger import get_logger
from utils.checkpoint import CheckpointManager, add_checkpoint_args

# Filter warnings
warnings.filterwarnings("ignore")


def load_audio(file_path, sample_rate):
    """
    预加载单个音频文件（在后台线程中执行）
    
    Returns:
        dict with 'file_path', 'mix', 'duration' or 'error'
    """
    try:
        if not os.path.isfile(file_path):
            return {'error': f"File not found: {file_path}"}
        
        # Get duration from file metadata (fast)
        file_info = sf.info(file_path)
        duration = file_info.duration
        
        # Load audio
        mix, sr_native = sf.read(file_path)
        
        # Handle shape: (T, C) -> (C, T) for multi-channel
        if mix.ndim > 1:
            mix = mix.T
        else:
            mix = mix[None, :]  # Mono (T,) -> (1, T)
        
        # Resample if necessary
        if sr_native != sample_rate:
            mix = librosa.resample(mix, orig_sr=sr_native, target_sr=sample_rate)
        
        return {
            'file_path': file_path,
            'mix': mix,
            'duration': duration,
        }
    except Exception as e:
        return {'error': f"Error loading {file_path}: {str(e)}"}


def worker_process(
    gpu_id: int, 
    task_queue: multiprocessing.Queue, 
    args: argparse.Namespace, 
    result_queue: multiprocessing.Queue
):
    """
    Worker process with async I/O for audio separation on a specific GPU.
    """
    
    try:
        if args.device == "cuda":
            torch.cuda.set_device(gpu_id)
        device = f"cuda:{gpu_id}" if args.device == "cuda" else "cpu"
        
        audio_params = {
            "wav_bit_depth": args.wav_bit_depth,
            "flac_bit_depth": args.flac_bit_depth, 
            "mp3_bit_rate": args.mp3_bit_rate
        }
        
        from utils.logger import get_logger
        worker_logger = get_logger(console_level=logging.ERROR, file_log=False)
        
        separator = MSSeparator(
            model_type=args.model_type,
            config_path=args.config_path,
            model_path=args.model_path,
            device=device,
            device_ids=[gpu_id],
            output_format=args.output_format,
            use_tta=args.use_tta,
            store_dirs=args.output_dir,
            audio_params=audio_params,
            logger=worker_logger,
            debug=False
        )
        
        sample_rate = getattr(separator.config.audio, 'sample_rate', 44100)
        
        # === Async I/O Setup ===
        # For small audio files (slices), buffer more files
        # Increased buffer size for faster GPUs like A100
        preload_queue = Queue(maxsize=10)
        
        def preload_worker():
            """Background thread to preload audio files"""
            load_executor = ThreadPoolExecutor(max_workers=4)  # Increased for faster GPUs
            pending_futures = []
            
            while True:
                file_path = task_queue.get()
                if file_path is None:
                    # Wait for all pending loads to complete
                    for future in pending_futures:
                        try:
                            result = future.result()
                            preload_queue.put(result)
                        except Exception:
                            pass
                    preload_queue.put(None)
                    load_executor.shutdown(wait=True)
                    break
                
                # Submit new load task
                future = load_executor.submit(load_audio, file_path, sample_rate)
                pending_futures.append(future)
                
                # Collect completed loads
                still_pending = []
                for f in pending_futures:
                    if f.done():
                        try:
                            result = f.result()
                            preload_queue.put(result)
                        except Exception as e:
                            preload_queue.put({'error': str(e)})
                    else:
                        still_pending.append(f)
                pending_futures = still_pending
        
        # Start preload thread
        preload_thread = threading.Thread(target=preload_worker, daemon=True)
        preload_thread.start()
        
        # Async save executor - fire and forget, don't block GPU
        save_executor = ThreadPoolExecutor(max_workers=4)  # More workers to prevent backup
        pending_saves = []
        
        def async_save_results(results_copy, file_path, sr, args_obj, separator_ref):
            """Async function to save separated stems"""
            try:
                filename = os.path.splitext(os.path.basename(file_path))[0]
                
                if args_obj.output_subdir:
                    if args_obj.input_subdir:
                        input_subdir_path = os.path.dirname(file_path)
                        song_dir = os.path.dirname(input_subdir_path)
                    else:
                        song_dir = os.path.dirname(file_path)
                    
                    if args_obj.output_dir != args_obj.input_dir:
                        rel_song = os.path.relpath(song_dir, args_obj.input_dir)
                        save_base_dir = os.path.join(args_obj.output_dir, rel_song, args_obj.output_subdir)
                    else:
                        save_base_dir = os.path.join(song_dir, args_obj.output_subdir)
                else:
                    rel_path = os.path.relpath(os.path.dirname(file_path), args_obj.input_dir)
                    if rel_path == ".":
                        save_base_dir = args_obj.output_dir
                    else:
                        save_base_dir = os.path.join(args_obj.output_dir, rel_path)
                
                os.makedirs(save_base_dir, exist_ok=True)
                
                for instr, audio in results_copy.items():
                    if instr not in args_obj.extract_stems:
                        continue
                    
                    if args_obj.mono and audio.ndim > 1 and audio.shape[1] > 1:
                        audio = audio[:, 0:1]
                    
                    save_name = f"{filename}_{instr}"
                    separator_ref.save_audio(audio, sr, save_name, save_base_dir)
                
                return True
            except Exception as e:
                return False
        
        # === Main Processing Loop ===
        while True:
            data = preload_queue.get()
            if data is None:
                break
            
            if 'error' in data:
                result_queue.put(("error", data['error']))
                continue
            
            file_path = data['file_path']
            mix = data['mix']
            duration = data['duration']
            
            try:
                t0 = time.time()
                
                # GPU inference
                with open(os.devnull, 'w') as fnull:
                    with redirect_stderr(fnull):
                        results = separator.separate(mix)
                t1 = time.time()
                infer_time = t1 - t0
                
                # Copy results for async save
                results_copy = {k: v.copy() for k, v in results.items()}
                
                # Submit async save (fire-and-forget)
                future = save_executor.submit(
                    async_save_results, results_copy, file_path, sample_rate, args, separator
                )
                pending_saves.append(future)
                
                # Report result immediately after GPU inference
                # Only track: file_path, audio_duration, gpu_infer_time
                result_queue.put((
                    "success", file_path, duration, infer_time
                ))
                
                # Periodically clean up completed futures to prevent memory buildup
                if len(pending_saves) > 100:
                    pending_saves = [f for f in pending_saves if not f.done()]
                
                del mix, results
                
            except Exception as e:
                result_queue.put(("error", f"Error processing {file_path}: {str(e)}"))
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
    parser = argparse.ArgumentParser(description="Batch Music Source Separation with Multi-GPU Support")
    
    # Model Params
    parser.add_argument("--model_type", type=str, default="mel_band_roformer", help="Model type (default: mel_band_roformer)")
    parser.add_argument("--model_path", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--config_path", type=str, default=None, help="Path to config file (auto-inferred if not provided)")
    
    # I/O Params
    parser.add_argument("-i", "--input_dir", type=str, required=True, help="Input directory containing audio files or song folders")
    parser.add_argument("-o", "--output_dir", type=str, default=None, help="Output directory (default: same as input_dir)")
    parser.add_argument("--input_subdir", type=str, default=None,
                        help="Read audio from this subdirectory within each song folder (e.g., stage1)")
    parser.add_argument("--output_subdir", type=str, default=None,
                        help="Write output to this subdirectory within each song folder (e.g., stage2)")
    parser.add_argument("--extensions", nargs="+", default=[".wav", ".mp3", ".flac", ".m4a", ".ogg"], help="Audio file extensions to process")
    
    # Device Params
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"], help="Device to use")
    parser.add_argument("--device_ids", nargs="+", type=int, default=[0], help="List of GPU IDs to use (e.g., 0 1 2 3)")
    parser.add_argument("--workers_per_gpu", type=int, default=1, help="Number of worker processes per GPU (default: 1)")
    parser.add_argument("--extract_stems", nargs="+", default=["vocals"], help="Stems to extract (e.g. vocals, noreverb, Vocals Instrumental)")
    
    # Other Params
    parser.add_argument("--use_tta", action="store_true", help="Enable Test-Time-Augmentation")
    parser.add_argument("--output_format", default="flac", choices=["wav", "flac", "mp3"], help="Output format")
    parser.add_argument("--wav_bit_depth", default="FLOAT", choices=["PCM_16", "PCM_24", "PCM_32", "FLOAT"])
    parser.add_argument("--flac_bit_depth", default="PCM_24", choices=["PCM_16", "PCM_24"])
    parser.add_argument("--mp3_bit_rate", default="320k", choices=["96k", "128k", "192k", "256k", "320k"])
    parser.add_argument("--mono", action="store_true", help="Output mono audio (take first channel)")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output files")
    parser.add_argument("--verbose", action="store_true", help="Print verbose error logs")
    
    # Add checkpoint arguments
    add_checkpoint_args(parser)
    
    args = parser.parse_args()
    
    # Default output_dir to input_dir
    if args.output_dir is None:
        args.output_dir = args.input_dir
    
    # Initialize checkpoint manager
    checkpoint = None
    if not args.no_checkpoint:
        checkpoint = CheckpointManager(
            checkpoint_dir=args.checkpoint_dir,
            stage_name="stage2",
            input_dir=args.input_dir,
        )
        if args.reset_checkpoint:
            checkpoint.reset()
    
    # 1. Scan files
    print(f"Scanning files in {args.input_dir}...")
    all_audio_files = []
    video_exts = tuple(args.extensions)
    
    if args.input_subdir:
        # Scan song folders with input_subdir
        for folder in os.listdir(args.input_dir):
            song_dir = os.path.join(args.input_dir, folder)
            if not os.path.isdir(song_dir):
                continue
            input_subdir_path = os.path.join(song_dir, args.input_subdir)
            if not os.path.isdir(input_subdir_path):
                continue
            for f in os.listdir(input_subdir_path):
                if f.lower().endswith(video_exts):
                    all_audio_files.append(os.path.join(input_subdir_path, f))
    else:
        # Original behavior: walk entire input_dir
        for root, dirs, files in os.walk(args.input_dir):
            for file in files:
                if file.lower().endswith(video_exts):
                    all_audio_files.append(os.path.join(root, file))
    
    # Filter using checkpoint (skip completed)
    if checkpoint:
        audio_files = checkpoint.filter_pending_tasks(all_audio_files)
        skipped = len(all_audio_files) - len(audio_files)
        if skipped > 0:
            print(f"[Checkpoint] 跳过 {skipped} 个已完成的任务")
    else:
        audio_files = all_audio_files
    
    total_files = len(audio_files)
    if total_files == 0:
        print("No audio files found!")
        if checkpoint:
            checkpoint.finalize()
        return
        
    print(f"Found {total_files} files.")
    
    # 2. Input Queue (Dynamic Allocation)
    num_gpus = len(args.device_ids)
    total_workers = num_gpus * args.workers_per_gpu
    print(f"Using {num_gpus} GPUs with {args.workers_per_gpu} workers per GPU (Total: {total_workers} workers).")
    print(f"Checkpoint: {'disabled' if args.no_checkpoint else 'enabled'}")
    
    task_queue = multiprocessing.Queue()
    for file in audio_files:
        task_queue.put(file)
    
    # Add termination signals
    for _ in range(total_workers):
        task_queue.put(None)
    
    # 3. Start Processes
    queue = multiprocessing.Queue()
    processes = []
    
    for gpu_id in args.device_ids:
        for _ in range(args.workers_per_gpu):
            p = multiprocessing.Process(
                target=worker_process,
                args=(gpu_id, task_queue, args, queue)
            )
            p.start()
            processes.append(p)
        
    # 4. Monitor Progress
    completed_files = 0
    active_workers = total_workers
    
    # miniters=100: only refresh display every 100 files to reduce log output
    pbar = tqdm(total=total_files, unit="file", miniters=100)
    
    # Statistics tracking
    total_audio_duration = 0.0
    total_gpu_infer_time = 0.0
    batch_start_time = time.time()
    pending_updates = 0  # Track updates not yet displayed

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
            
            if not queue.empty():
                message = queue.get()
                msg_type = message[0]
                
                if msg_type == "success":
                    _, file_path, duration, infer_time = message
                    
                    total_audio_duration += duration
                    total_gpu_infer_time += infer_time
                    
                    # Mark task as completed in checkpoint
                    if checkpoint:
                        checkpoint.mark_completed(file_path)
                    
                    completed_files += 1
                    pending_updates += 1
                    
                    # Update every 100 files
                    if pending_updates >= 100:
                        pbar.update(pending_updates)
                        pending_updates = 0
                else:
                    msg_content = message[1]
                    if msg_type == "error":
                        pbar.write(f"[ERROR] {msg_content}")
                    elif msg_type == "fatal":
                        pbar.write(f"[FATAL] {msg_content}")
                    elif msg_type == "done":
                        active_workers -= 1
            else:
                time.sleep(0.1)
                
    except KeyboardInterrupt:
        print("\n正在停止...")
        for p in processes:
            p.terminate()
    finally:
        # Flush remaining progress updates before closing
        if pending_updates > 0:
            pbar.update(pending_updates)
        pbar.close()
        for p in processes:
            p.join(timeout=5)  # 最多等待 5 秒
        # 强制保存断点
        if checkpoint:
            checkpoint.save(force=True)
            
    print("Processing complete.")
    
    batch_end_time = time.time()
    batch_wall_time = batch_end_time - batch_start_time
    
    print(f"\n{'=' * 70}")
    print(f"统计信息")
    print(f"{'=' * 70}")
    print(f"处理文件数: {completed_files}")
    print(f"总耗时: {batch_wall_time:.2f}s")
    print(f"音频总时长: {total_audio_duration:.2f}s ({total_audio_duration/3600:.2f}h)")
    
    if total_audio_duration > 0 and total_gpu_infer_time > 0:
        total_rtf = batch_wall_time / total_audio_duration
        avg_card_rtf = total_gpu_infer_time / total_audio_duration
        
        # GPU efficiency: how close to ideal parallel scaling
        # Ideal: total_rtf = avg_card_rtf / num_gpus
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
