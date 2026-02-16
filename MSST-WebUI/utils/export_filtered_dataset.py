#!/usr/bin/env python3
"""
数据集清洗导出脚本

将通过 SingMOS 质量筛选的有效音频片段复制到新的数据集路径。

功能:
1. 跳过空的歌曲文件夹（无 stage2 目录或无音频文件）
2. 根据 SingMOS 分数过滤片段（默认 >= 3.5）
3. 复制筛选后的音频文件到新数据集
4. 生成包含歌词和分数信息的 metadata.json

使用方式:
    python scripts/export_filtered_dataset.py \\
        /path/to/processed-dataset \\
        /path/to/filtered-dataset \\
        --min-score 3.5

    python scripts/export_filtered_dataset.py \\
        /path/to/processed-dataset \\
        /path/to/filtered-dataset \\
        --min-score 4.0 --stage-key "stage2:noreverb" --dry-run
"""

import argparse
import json
import shutil
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm


def load_metadata(song_folder: Path) -> Optional[Dict]:
    """加载歌曲的 metadata.json"""
    metadata_path = song_folder / "metadata.json"
    if not metadata_path.exists():
        return None
    
    try:
        with open(metadata_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def load_scores(song_folder: Path, scores_subdir: str = "stage3") -> Optional[Dict]:
    """加载歌曲的 SingMOS 分数"""
    scores_path = song_folder / scores_subdir / "scores.json"
    if not scores_path.exists():
        return None
    
    try:
        with open(scores_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def parse_audio_filename(filename: str) -> Tuple[Optional[int], str]:
    """
    解析音频文件名，提取索引和歌词文本
    
    文件名格式: {index}_{text}.flac
    例如: "0_我爱你.flac" -> (0, "我爱你")
    """
    stem = Path(filename).stem
    match = re.match(r"^(\d+)_(.*)$", stem)
    if match:
        return int(match.group(1)), match.group(2)
    return None, stem


def find_audio_files(stage_dir: Path, track_filter: str = None) -> List[Path]:
    """查找 stage 目录下的音频文件"""
    if not stage_dir.exists() or not stage_dir.is_dir():
        return []
    
    audio_files = []
    for f in stage_dir.iterdir():
        if not f.is_file():
            continue
        if f.suffix.lower() not in ['.wav', '.flac', '.mp3']:
            continue
        if track_filter and f"_{track_filter}" not in f.stem:
            continue
        audio_files.append(f)
    
    return audio_files


def filter_song(
    song_folder: Path,
    stage_key: str,
    min_score: float,
    scores_subdir: str = "stage3"
) -> Optional[Dict]:
    """
    筛选单个歌曲的有效片段
    
    Returns:
        dict with filtered segments info or None if no valid segments
    """
    # 解析 stage_key
    parts = stage_key.split(":")
    stage_name = parts[0] if parts else "stage2"
    track_filter = parts[1] if len(parts) > 1 else None
    
    # 检查音频目录
    stage_dir = song_folder / stage_name
    if not stage_dir.exists() or not stage_dir.is_dir():
        return None
    
    # 加载分数
    scores_data = load_scores(song_folder, scores_subdir)
    if not scores_data:
        return None
    
    # 获取该 stage_key 的分数
    stage_scores = scores_data.get(stage_key, [])
    if not stage_scores:
        return None
    
    # 构建文件名到分数的映射
    score_map = {}
    for item in stage_scores:
        filename = item.get("file", "")
        score = item.get("score")
        if score is not None:
            score_map[filename] = score
    
    # 查找音频文件并过滤
    audio_files = find_audio_files(stage_dir, track_filter)
    if not audio_files:
        return None
    
    # 加载原始 metadata
    original_metadata = load_metadata(song_folder)
    lyrics = original_metadata.get("lyric", []) if original_metadata else []
    
    # 构建歌词索引映射
    lyrics_map = {}
    for i, lyric in enumerate(lyrics):
        lyrics_map[i] = lyric
    
    # 筛选有效片段
    valid_segments = []
    for audio_file in audio_files:
        filename = audio_file.name
        score = score_map.get(filename)
        
        if score is None:
            continue
        
        if score < min_score:
            continue
        
        # 解析文件名获取索引和文本
        idx, text = parse_audio_filename(filename)
        
        # 获取对应的歌词信息
        lyric_info = lyrics_map.get(idx, {}) if idx is not None else {}
        
        valid_segments.append({
            "file": filename,
            "path": str(audio_file),
            "score": score,
            "index": idx,
            "text": text,
            "lyric": lyric_info,
        })
    
    if not valid_segments:
        return None
    
    # 按索引排序
    valid_segments.sort(key=lambda x: x.get("index", float("inf")))
    
    return {
        "song_folder": str(song_folder),
        "song_name": song_folder.name,
        "original_metadata": original_metadata,
        "segments": valid_segments,
        "total_segments": len(valid_segments),
        "avg_score": sum(s["score"] for s in valid_segments) / len(valid_segments),
    }


def copy_song(
    song_info: Dict,
    output_dir: Path,
    dry_run: bool = False
) -> Tuple[int, int]:
    """
    复制歌曲的有效片段到输出目录
    
    Returns:
        (copied_count, total_bytes) tuple
    """
    song_name = song_info["song_name"]
    song_folder = Path(song_info["song_folder"])
    segments = song_info["segments"]
    
    # 创建输出目录
    output_song_dir = output_dir / song_name
    
    if dry_run:
        return len(segments), 0
    
    output_song_dir.mkdir(parents=True, exist_ok=True)
    
    copied_count = 0
    total_bytes = 0
    
    # 复制音频文件（去除 track 后缀，如 _noreverb）
    for segment in segments:
        src_path = Path(segment["path"])
        
        # 生成新文件名：{index}_{text}.{ext}，去除 track 后缀
        idx = segment.get("index")
        # 从原始歌词获取文本（更干净）
        lyric_text = segment.get("lyric", {}).get("content", "")
        if not lyric_text:
            # 回退：使用解析的文本，但需要去除可能的 track 后缀
            text = segment.get("text", "")
            # 去除常见的 track 后缀 (如 _noreverb, _Vocals, _vocals 等)
            for suffix in ["_noreverb", "_Vocals", "_vocals", "_Instrumental", "_instrumental"]:
                if text.endswith(suffix):
                    text = text[:-len(suffix)]
                    break
            lyric_text = text
        
        # 清理文件名中的特殊字符
        safe_text = lyric_text.replace('/', '_').replace('\\', '_').replace(':', '_')
        safe_text = safe_text.replace('*', '_').replace('?', '_').replace('"', '_')
        safe_text = safe_text.replace('<', '_').replace('>', '_').replace('|', '_')
        
        new_filename = f"{idx}_{safe_text}{src_path.suffix}"
        dst_path = output_song_dir / new_filename
        
        try:
            shutil.copy2(src_path, dst_path)
            total_bytes += src_path.stat().st_size
            copied_count += 1
        except Exception as e:
            pass
    
    # 直接复制原始的 metadata.json（不做任何修改）
    # 音频片段索引 i 对应 metadata.lyric[i]
    if copied_count > 0:
        src_metadata = song_folder / "metadata.json"
        dst_metadata = output_song_dir / "metadata.json"
        if src_metadata.exists():
            try:
                shutil.copy2(src_metadata, dst_metadata)
            except Exception:
                pass
    
    return copied_count, total_bytes


def main():
    parser = argparse.ArgumentParser(
        description="数据集清洗导出 - 根据 SingMOS 分数筛选并复制有效音频片段",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument("input", type=str, help="源数据集根目录")
    parser.add_argument("output", type=str, help="目标数据集根目录")
    parser.add_argument("--stage-key", type=str, default="stage2:noreverb",
                        help="要导出的 stage:track (default: stage2:noreverb)")
    parser.add_argument("--scores-subdir", type=str, default="stage3",
                        help="scores.json 所在子目录 (default: stage3)")
    parser.add_argument("--min-score", type=float, default=3.5,
                        help="最低 SingMOS 分数阈值 (default: 3.5)")
    parser.add_argument("--workers", type=int, default=16,
                        help="并行复制的线程数 (default: 16)")
    parser.add_argument("--dry-run", action="store_true",
                        help="只统计不复制")
    
    args = parser.parse_args()
    
    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()
    
    if not input_path.exists():
        print(f"[错误] 输入目录不存在: {input_path}")
        sys.exit(1)
    
    print("=" * 70)
    print("数据集清洗导出")
    print("=" * 70)
    print(f"输入目录: {input_path}")
    print(f"输出目录: {output_path}")
    print(f"Stage Key: {args.stage_key}")
    print(f"最低分数: {args.min_score}")
    print(f"模式: {'干运行 (只统计)' if args.dry_run else '实际复制'}")
    print("=" * 70)
    
    # 扫描歌曲文件夹
    print("\n[1/3] 扫描歌曲文件夹...")
    song_folders = [d for d in input_path.iterdir() if d.is_dir()]
    print(f"发现 {len(song_folders)} 个歌曲文件夹")
    
    # 筛选有效片段
    print(f"\n[2/3] 筛选有效片段 (score >= {args.min_score})...")
    valid_songs = []
    empty_count = 0
    no_score_count = 0
    filtered_out_count = 0
    
    for song_folder in tqdm(song_folders, desc="筛选歌曲", unit="song", miniters=1000, mininterval=10):
        result = filter_song(
            song_folder,
            args.stage_key,
            args.min_score,
            args.scores_subdir
        )
        
        if result is None:
            # 检查是否是空文件夹还是被分数过滤
            stage_name = args.stage_key.split(":")[0]
            stage_dir = song_folder / stage_name
            if not stage_dir.exists() or not list(stage_dir.iterdir() if stage_dir.is_dir() else []):
                empty_count += 1
            elif not load_scores(song_folder, args.scores_subdir):
                no_score_count += 1
            else:
                filtered_out_count += 1
        else:
            valid_songs.append(result)
    
    # 统计
    total_segments = sum(s["total_segments"] for s in valid_songs)
    avg_score = sum(s["avg_score"] * s["total_segments"] for s in valid_songs) / total_segments if total_segments > 0 else 0
    
    print(f"\n筛选统计:")
    print(f"  - 有效歌曲: {len(valid_songs):,}")
    print(f"  - 有效片段: {total_segments:,}")
    print(f"  - 平均分数: {avg_score:.4f}")
    print(f"  - 空文件夹 (无音频): {empty_count:,}")
    print(f"  - 无分数文件: {no_score_count:,}")
    print(f"  - 分数过滤 (全部 < {args.min_score}): {filtered_out_count:,}")
    
    if not valid_songs:
        print("\n[警告] 没有符合条件的歌曲，退出")
        return
    
    # 复制文件
    print(f"\n[3/3] {'统计文件...' if args.dry_run else '复制文件...'}")
    
    if not args.dry_run:
        output_path.mkdir(parents=True, exist_ok=True)
    
    copied_songs = 0
    copied_segments = 0
    total_bytes = 0
    
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(copy_song, song_info, output_path, args.dry_run): song_info
            for song_info in valid_songs
        }
        
        pbar = tqdm(total=len(valid_songs), desc="复制歌曲", unit="song")
        
        for future in as_completed(futures):
            try:
                count, bytes_copied = future.result()
                if count > 0:
                    copied_songs += 1
                    copied_segments += count
                    total_bytes += bytes_copied
            except Exception as e:
                pass
            pbar.update(1)
        
        pbar.close()
    
    # 生成数据集统计文件
    if not args.dry_run:
        stats = {
            "source": str(input_path),
            "stage_key": args.stage_key,
            "min_score": args.min_score,
            "total_songs": copied_songs,
            "total_segments": copied_segments,
            "total_size_bytes": total_bytes,
            "total_size_gb": total_bytes / (1024 ** 3),
            "avg_score": avg_score,
        }
        
        stats_path = output_path / "dataset_stats.json"
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
    
    # 最终报告
    print("\n" + "=" * 70)
    print("导出完成！")
    print("=" * 70)
    print(f"导出歌曲数: {copied_songs:,}")
    print(f"导出片段数: {copied_segments:,}")
    if not args.dry_run:
        print(f"数据大小: {total_bytes / (1024**3):.2f} GB")
        print(f"输出目录: {output_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
