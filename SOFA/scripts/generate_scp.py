#!/usr/bin/env python3
"""
生成 SCP 文件

为过滤后的数据集生成 SCP (Script) 文件，格式为 path|transcription。
transcription 通过音频文件名中的片段 ID 从 metadata.json 的 lyric 数组获取。

使用方式:
    python scripts/generate_scp.py /path/to/filtered-dataset -o train.scp
    python scripts/generate_scp.py /path/to/filtered-dataset -o train.scp --absolute-path
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Optional, List, Tuple
from tqdm import tqdm


def parse_segment_id(filename: str) -> Optional[int]:
    """
    从文件名解析片段 ID
    
    文件名格式: {id}_{text}.flac
    例如: "0_我爱你.flac" -> 0
    """
    stem = Path(filename).stem
    match = re.match(r"^(\d+)_", stem)
    if match:
        return int(match.group(1))
    return None


def load_metadata(song_folder: Path) -> Optional[dict]:
    """加载歌曲的 metadata.json"""
    metadata_path = song_folder / "metadata.json"
    if not metadata_path.exists():
        return None
    
    try:
        with open(metadata_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def get_transcription(metadata: dict, segment_id: int) -> Optional[str]:
    """
    从 metadata 的 lyric 数组获取对应片段的文本
    
    lyric[segment_id].content 包含歌词文本
    """
    lyrics = metadata.get("lyric", [])
    if segment_id < 0 or segment_id >= len(lyrics):
        return None
    
    lyric = lyrics[segment_id]
    # 尝试多种可能的字段名
    content = lyric.get("content") or lyric.get("text") or lyric.get("lyric", "")
    return content.strip() if content else None


def scan_dataset(dataset_dir: Path, use_absolute_path: bool = False) -> List[Tuple[str, str]]:
    """
    扫描数据集，返回 (path, transcription) 列表
    """
    results = []
    
    # 收集所有歌曲文件夹
    song_folders = [d for d in dataset_dir.iterdir() if d.is_dir()]
    
    for song_folder in tqdm(song_folders, desc="扫描歌曲", unit="song", miniters=1000, mininterval=10):
        # 加载 metadata
        metadata = load_metadata(song_folder)
        if not metadata:
            continue
        
        # 查找音频文件
        audio_files = []
        for f in song_folder.iterdir():
            if f.is_file() and f.suffix.lower() in ['.wav', '.flac', '.mp3']:
                audio_files.append(f)
        
        # 处理每个音频文件
        for audio_file in audio_files:
            segment_id = parse_segment_id(audio_file.name)
            if segment_id is None:
                continue
            
            transcription = get_transcription(metadata, segment_id)
            if not transcription:
                continue
            
            # 生成路径
            if use_absolute_path:
                audio_path = str(audio_file.resolve())
            else:
                audio_path = str(audio_file)
            
            results.append((audio_path, transcription))
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="为数据集生成 SCP 文件 (path|transcription 格式)",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument("input", type=str, help="数据集根目录")
    parser.add_argument("-o", "--output", type=str, default="train.scp", 
                        help="输出 SCP 文件路径 (default: train.scp)")
    parser.add_argument("--absolute-path", action="store_true",
                        help="使用绝对路径")
    parser.add_argument("--delimiter", type=str, default="|",
                        help="分隔符 (default: |)")
    parser.add_argument("--sort", action="store_true",
                        help="按路径排序")
    
    args = parser.parse_args()
    
    input_path = Path(args.input).resolve()
    
    if not input_path.exists():
        print(f"[错误] 输入目录不存在: {input_path}")
        sys.exit(1)
    
    print("=" * 70)
    print("生成 SCP 文件")
    print("=" * 70)
    print(f"输入目录: {input_path}")
    print(f"输出文件: {args.output}")
    print(f"路径格式: {'绝对路径' if args.absolute_path else '相对路径'}")
    print(f"分隔符: '{args.delimiter}'")
    print("=" * 70)
    
    # 扫描数据集
    print("\n正在扫描数据集...")
    results = scan_dataset(input_path, args.absolute_path)
    
    if not results:
        print("[警告] 未找到任何有效数据")
        return
    
    # 排序
    if args.sort:
        results.sort(key=lambda x: x[0])
    
    # 写入 SCP 文件
    print(f"\n写入 SCP 文件: {args.output}")
    with open(args.output, "w", encoding="utf-8") as f:
        for audio_path, transcription in results:
            f.write(f"{audio_path}{args.delimiter}{transcription}\n")
    
    # 统计
    print("\n" + "=" * 70)
    print("完成！")
    print("=" * 70)
    print(f"总条目数: {len(results):,}")
    print(f"输出文件: {args.output}")
    
    # 显示样例
    print(f"\n前 5 条样例:")
    for i, (path, text) in enumerate(results[:5]):
        # 截断过长的路径
        short_path = path if len(path) < 60 else "..." + path[-57:]
        print(f"  {short_path}{args.delimiter}{text}")
    print("=" * 70)


if __name__ == "__main__":
    main()
