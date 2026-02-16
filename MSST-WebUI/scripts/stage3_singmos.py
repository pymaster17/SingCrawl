#!/usr/bin/env python3
"""
Stage3 SingMOS Evaluation Script
- SingMOS 音频质量评估 (GPU)
- 简化版：仅计算 SingMOS 分数，不包含和声分离和能量比计算
"""

import argparse
import json
import sys
import time
import signal
from pathlib import Path
from typing import List, Tuple, Dict
import multiprocessing
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
import threading
from collections import defaultdict

import numpy as np
import torch
import librosa
import soundfile as sf

# --- Monkey Patch for s3prl compatibility ---
import torchaudio
import types
import warnings

if not hasattr(torchaudio, "set_audio_backend"):
    warnings.warn("Patching torchaudio.set_audio_backend for s3prl compatibility", UserWarning)
    torchaudio.set_audio_backend = lambda x: None

try:
    from torchaudio import sox_effects
except ImportError:
    warnings.warn("Patching torchaudio.sox_effects for s3prl compatibility", UserWarning)
    fake_sox_effects = types.ModuleType("torchaudio.sox_effects")
    def _fake_apply_effects_tensor(tensor, sample_rate, effects, channels_first=True):
        return tensor, sample_rate
    fake_sox_effects.apply_effects_tensor = _fake_apply_effects_tensor
    sys.modules["torchaudio.sox_effects"] = fake_sox_effects
    torchaudio.sox_effects = fake_sox_effects

from tqdm import tqdm
import re

# Add parent directory to path to import modules
import os
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)
from utils.checkpoint import CheckpointManager, add_checkpoint_args


def natural_sort_key(item: dict) -> tuple:
    """提取文件名开头的数字用于自然排序"""
    filename = item.get("file", "")
    match = re.match(r"^(\d+)", filename)
    if match:
        return (int(match.group(1)), filename)
    return (float('inf'), filename)


# ============================================================
# SingMOS (GPU)
# ============================================================

def load_audio(audio_path: str, target_sr: int = 16000, max_duration: float = None) -> Dict:
    try:
        wave, sr = librosa.load(audio_path, sr=None, mono=True)
        if sr != target_sr:
            wave = librosa.resample(wave, orig_sr=sr, target_sr=target_sr)
        if max_duration:
            max_samples = int(max_duration * target_sr)
            if len(wave) > max_samples:
                wave = wave[:max_samples]
        return {"wave": torch.from_numpy(wave).float(), "error": None}
    except Exception as e:
        return {"wave": None, "error": str(e)}


def get_audio_duration_fast(audio_path: str, target_sr: int = 16000) -> int:
    try:
        return int(sf.info(audio_path).duration * target_sr)
    except:
        return None


def scan_singmos_files(input_dir: str, stage_track_pairs: List[Tuple[str, str]], max_duration_samples: int = None) -> List[Dict]:
    input_path = Path(input_dir).resolve()
    all_files = []
    
    # First, collect all song folders (fast)
    print(f"[扫描] 正在扫描目录: {input_dir}")
    song_folders = [d for d in input_path.iterdir() if d.is_dir()]
    print(f"[扫描] 发现 {len(song_folders)} 个歌曲文件夹，正在读取音频时长...")
    
    # Scan with progress bar
    for song_folder in tqdm(song_folders, desc="扫描歌曲", unit="folder", miniters=1000, mininterval=30):
        for stage, track in stage_track_pairs:
            stage_dir = song_folder / stage
            if not stage_dir.is_dir():
                continue
            
            for f in stage_dir.iterdir():
                if not f.is_file() or f.suffix.lower() not in ['.wav', '.flac', '.mp3']:
                    continue
                if track and f"_{track}" not in f.stem:
                    continue
                
                duration = get_audio_duration_fast(str(f))
                if duration and max_duration_samples:
                    duration = min(duration, max_duration_samples)
                
                all_files.append({
                    "path": f,
                    "filename": f.name,
                    "song_folder": str(song_folder),
                    "stage_key": f"{stage}:{track}",
                    "duration": duration,
                })
    
    return all_files


def create_global_batches(all_files: List[Dict], max_batch_samples: int, max_batch_size: int = 64) -> List[List[Dict]]:
    sorted_files = sorted(all_files, key=lambda x: x["duration"] or 0, reverse=True)
    batches, current_batch, current_samples = [], [], 0
    
    for item in sorted_files:
        duration = item.get("duration") or 0
        if not current_batch:
            current_batch, current_samples = [item], duration
        elif current_samples + duration <= max_batch_samples and len(current_batch) < max_batch_size:
            current_batch.append(item)
            current_samples += duration
        else:
            batches.append(current_batch)
            current_batch, current_samples = [item], duration
    
    if current_batch:
        batches.append(current_batch)
    return batches


def load_predictor(model_name: str, device: torch.device, local_model_path: str = None):
    if local_model_path:
        return torch.hub.load("South-Twilight/SingMOS:v1.1.2", model_name,
                              pretrained=False, model_path=local_model_path, trust_repo=True).to(device)
    return torch.hub.load("South-Twilight/SingMOS:v1.1.2", model_name, trust_repo=True).to(device)


def pad_sequences(waves: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    lengths = torch.tensor([w.shape[0] for w in waves], dtype=torch.long)
    padded = torch.zeros(len(waves), lengths.max().item(), dtype=waves[0].dtype)
    for i, w in enumerate(waves):
        padded[i, :w.shape[0]] = w
    return padded, lengths


class FrameScoreCapture:
    def __init__(self):
        self.frame_scores, self.handle = None, None
    def hook_fn(self, module, input, output):
        self.frame_scores = output.squeeze(-1)
    def register(self, decoder):
        self.handle = decoder.register_forward_hook(self.hook_fn)
    def remove(self):
        if self.handle: self.handle.remove()


def compute_masked_mean(frame_scores: torch.Tensor, lengths: torch.Tensor, hop_size: int = 320) -> torch.Tensor:
    batch_size, max_frames = frame_scores.shape
    valid_frames = torch.ceil(lengths.float() / hop_size).long()
    indices = torch.arange(max_frames, device=frame_scores.device).unsqueeze(0).expand(batch_size, -1)
    mask = indices < valid_frames.unsqueeze(1)
    return (frame_scores * mask.float()).sum(1) / valid_frames.float().clamp(min=1)


def gpu_worker(gpu_id: int, model_name: str, local_model_path: str, max_duration: float,
               batch_queue: multiprocessing.Queue, result_queue: multiprocessing.Queue,
               num_load_workers: int = 12, preload_buffer: int = 8):
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    
    predictor = load_predictor(model_name, device, local_model_path)
    frame_capture = FrameScoreCapture()
    frame_capture.register(predictor.decoder)
    
    preload_queue = Queue(maxsize=preload_buffer)
    stop_event = threading.Event()
    
    def preload_worker():
        load_executor = ThreadPoolExecutor(max_workers=num_load_workers)
        while not stop_event.is_set():
            try:
                batch_data = batch_queue.get(timeout=0.5)
            except:
                continue
            if batch_data is None:
                preload_queue.put(None)
                break
            batch_idx, batch_items = batch_data
            futures = [(item, load_executor.submit(load_audio, str(item["path"]), 16000, max_duration)) for item in batch_items]
            loaded = [{"filename": item["filename"], "song_folder": item["song_folder"],
                       "stage_key": item["stage_key"], "wave": f.result()["wave"], "error": f.result()["error"]} for item, f in futures]
            preload_queue.put((batch_idx, loaded))
        load_executor.shutdown(wait=True)
    
    threading.Thread(target=preload_worker, daemon=True).start()
    
    try:
        while True:
            data = preload_queue.get()
            if data is None:
                break
            batch_idx, loaded_items = data
            valid = [x for x in loaded_items if x["wave"] is not None]
            invalid = [x for x in loaded_items if x["wave"] is None]
            
            results = [{"filename": x["filename"], "song_folder": x["song_folder"],
                        "stage_key": x["stage_key"], "score": None, "error": x["error"]} for x in invalid]
            
            if valid:
                waves = [x["wave"] for x in valid]
                padded, lengths = pad_sequences(waves)
                padded, lengths = padded.to(device), lengths.to(device)
                with torch.no_grad():
                    _ = predictor(padded, lengths)
                    scores = compute_masked_mean(frame_capture.frame_scores, lengths).cpu().numpy()
                for i, item in enumerate(valid):
                    results.append({"filename": item["filename"], "song_folder": item["song_folder"],
                                    "stage_key": item["stage_key"], "score": round(float(scores[i]), 6)})
                del waves, padded, lengths
            
            result_queue.put(("batch", batch_idx, results))
        torch.cuda.empty_cache()
    finally:
        stop_event.set()
        frame_capture.remove()
    result_queue.put(("done", gpu_id, None))


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Stage3: SingMOS 质量评估")
    parser.add_argument("input", type=str)
    parser.add_argument("--stages", type=str, nargs="+", default=["stage2:noreverb"])
    parser.add_argument("--model", "-m", type=str, default="singmos_pro")
    parser.add_argument("--gpu-ids", type=int, nargs="+", default=[0])
    parser.add_argument("--max-batch-seconds", type=float, default=120.0)
    parser.add_argument("--max-batch-size", type=int, default=64)
    parser.add_argument("--max-duration", type=float, default=30)
    parser.add_argument("--local-model", type=str, default=None)
    parser.add_argument("--output-subdir", type=str, default="stage3")
    parser.add_argument("--load-workers", type=int, default=12)
    parser.add_argument("--preload-buffer", type=int, default=8)
    
    # Add checkpoint arguments
    add_checkpoint_args(parser)
    
    args = parser.parse_args()
    start_time = time.time()
    
    # Initialize checkpoint manager
    checkpoint = None
    if not args.no_checkpoint:
        checkpoint = CheckpointManager(
            checkpoint_dir=args.checkpoint_dir,
            stage_name="stage3",
            input_dir=args.input,
        )
        if args.reset_checkpoint:
            checkpoint.reset()
    
    # ========== SingMOS ==========
    singmos_results = defaultdict(lambda: defaultdict(list))
    
    # 自动探测并过滤无效 GPU ID
    if torch.cuda.is_available():
        actual_gpu_count = torch.cuda.device_count()
        valid_gpu_ids = sorted(list(set([gid for gid in args.gpu_ids if gid < actual_gpu_count])))
        if not valid_gpu_ids:
            print(f"[错误] 指定的 GPU IDs {args.gpu_ids} 在当前机器上均不可用 (可用 GPU 数: {actual_gpu_count})")
            sys.exit(1)
        if len(valid_gpu_ids) < len(args.gpu_ids):
            invalid = sorted(list(set(args.gpu_ids) - set(valid_gpu_ids)))
            print(f"[警告] 自动过滤无效 GPU ID: {invalid} (当前机器可用数量: {actual_gpu_count})")
            args.gpu_ids = valid_gpu_ids
    else:
        print("[错误] 系统未检测到可用 GPU，SingMOS 评估无法进行")
        sys.exit(1)

    print(f"\n[SingMOS] 使用 GPU: {args.gpu_ids}")
    
    stage_track_pairs = []
    for s in args.stages:
        if ":" not in s:
            print(f"[错误] 格式错误: {s}")
            sys.exit(1)
        stage, track = s.split(":", 1)
        stage_track_pairs.append((stage, track))
    
    max_duration_samples = int(args.max_duration * 16000) if args.max_duration else None
    all_files = scan_singmos_files(args.input, stage_track_pairs, max_duration_samples)
    
    if not all_files:
        print("[警告] 未找到任何音频文件")
        if checkpoint:
            checkpoint.finalize()
        return
    
    # Filter files by checkpoint (using song_folder as task ID)
    if checkpoint:
        # Get unique song folders
        song_folders_with_files = defaultdict(list)
        for f in all_files:
            song_folders_with_files[f["song_folder"]].append(f)
        
        # Filter pending song folders
        all_song_folders = list(song_folders_with_files.keys())
        pending_song_folders = checkpoint.filter_pending_tasks(all_song_folders)
        pending_set = set(pending_song_folders)
        
        # Filter files to only those in pending song folders
        filtered_files = [f for f in all_files if f["song_folder"] in pending_set]
        skipped_songs = len(all_song_folders) - len(pending_song_folders)
        if skipped_songs > 0:
            print(f"[Checkpoint] 跳过 {skipped_songs} 个已完成的歌曲")
        all_files = filtered_files
    
    if not all_files:
        print("[SingMOS] 所有任务已完成")
        if checkpoint:
            checkpoint.finalize()
        return
    
    print(f"[SingMOS] 找到 {len(all_files)} 个文件")
    print(f"[Checkpoint] {'禁用' if args.no_checkpoint else '启用'}")
    
    max_batch_samples = int(args.max_batch_seconds * 16000)
    batches = create_global_batches(all_files, max_batch_samples, args.max_batch_size)
    print(f"[SingMOS] 分批: {len(batches)} 个 batch")
    
    num_gpus = len(args.gpu_ids)
    batch_queue = multiprocessing.Queue()
    result_queue = multiprocessing.Queue()
    
    for idx, batch in enumerate(batches):
        batch_queue.put((idx, batch))
    for _ in range(num_gpus):
        batch_queue.put(None)
    
    processes = []
    for gpu_id in args.gpu_ids:
        p = multiprocessing.Process(
            target=gpu_worker,
            args=(gpu_id, args.model, args.local_model, args.max_duration,
                  batch_queue, result_queue, args.load_workers, args.preload_buffer)
        )
        p.start()
        processes.append(p)
    
    active_workers = num_gpus
    pbar = tqdm(total=len(batches), desc="SingMOS 评估", unit="batch", position=0)
    
    # Track completed song folders for checkpoint
    completed_song_folders = set()
    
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
            
            try:
                # 使用 timeout 避免在 worker 崩溃时无限阻塞主进程
                msg = result_queue.get(timeout=1.0)  # 缩短 timeout 以便更快响应信号
                if msg[0] == "done":
                    active_workers -= 1
                    continue
                _, _, results = msg
                for r in results:
                    singmos_results[r["song_folder"]][r["stage_key"]].append({
                        "file": r["filename"],
                        "score": r["score"],
                            **(({"error": r["error"]}) if r.get("error") else {})
                    })
                    # Track song folder for checkpoint
                    completed_song_folders.add(r["song_folder"])
                pbar.update(1)
            except:
                # 检查是否有 worker 进程已经异常退出
                alive_workers = sum(1 for p in processes if p.is_alive())
                if alive_workers < active_workers:
                    print(f"\n[警告] 检测到 {active_workers - alive_workers} 个 GPU Worker 异常退出")
                    active_workers = alive_workers
                    if active_workers == 0:
                        break
    except KeyboardInterrupt:
        print("\n正在停止...")
        for p in processes:
            p.terminate()
    finally:
        pbar.close()
        for p in processes:
            p.join(timeout=5)  # 最多等待 5 秒
        # 强制保存断点中已完成的 song folders
        if checkpoint:
            for song_folder in completed_song_folders:
                checkpoint.mark_completed(song_folder)
            checkpoint.save(force=True)
    
    # ========== 保存结果 ==========
    print("\n保存结果...")
    
    def save_song(song_folder: str, data: dict, output_subdir: str):
        output_dir = Path(song_folder) / output_subdir
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "scores.json", "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    # 按文件名排序并保存
    final_results = {}
    for song, stages in singmos_results.items():
        final_results[song] = {}
        for stage_key, results in stages.items():
            sorted_results = sorted(results, key=natural_sort_key)
            final_results[song][stage_key] = sorted_results
    
    with ThreadPoolExecutor(max_workers=16) as executor:
        futures = [executor.submit(save_song, song, data, args.output_subdir) 
                   for song, data in final_results.items()]
        save_pbar = tqdm(total=len(futures), desc="保存结果", unit="song")
        for f in futures:
            f.result()
            save_pbar.update(1)
        save_pbar.close()
    
    elapsed = time.time() - start_time
    print(f"\n完成! 耗时 {elapsed:.2f}s")


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)
    main()
