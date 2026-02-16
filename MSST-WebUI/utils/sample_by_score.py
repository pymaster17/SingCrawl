#!/usr/bin/env python3
"""
SingMOS 分层采样脚本

从每个分数段采样一定数量的音频样本，复制到指定目录供人工检查。

使用方式:
    python scripts/sample_by_score.py /path/to/processed-dataset ./samples
    python scripts/sample_by_score.py /path/to/processed-dataset ./samples --samples-per-tier 10
    python scripts/sample_by_score.py /path/to/processed-dataset ./samples --stage-key "stage2:noreverb"
"""

import argparse
import json
import shutil
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple
from collections import defaultdict
from tqdm import tqdm


# 定义分数段
SCORE_TIERS = [
    ("excellent_4.5-5.0", 4.5, 5.0),
    ("good_4.0-4.5", 4.0, 4.5),
    ("fair_3.5-4.0", 3.5, 4.0),
    ("poor_3.0-3.5", 3.0, 3.5),
    ("bad_1.0-3.0", 1.0, 3.0)
]


def collect_scores_with_paths(input_dir: str, output_subdir: str = "stage3", 
                               stage_key_filter: str = None) -> Dict[str, List[Dict]]:
    """
    收集所有 SingMOS 分数及对应的音频文件路径
    
    Returns:
        dict: {stage_key: [{"file": str, "score": float, "song_folder": str, "audio_path": str}, ...]}
    """
    input_path = Path(input_dir).resolve()
    all_scores = defaultdict(list)
    
    song_folders = [d for d in input_path.iterdir() if d.is_dir()]
    print(f"[采样] 扫描目录: {input_dir}")
    print(f"[采样] 发现 {len(song_folders)} 个歌曲文件夹")
    
    missing_count = 0
    
    for song_folder in tqdm(song_folders, desc="收集分数", unit="song", miniters=1000, mininterval=10):
        scores_file = song_folder / output_subdir / "scores.json"
        
        if not scores_file.exists():
            missing_count += 1
            continue
        
        try:
            with open(scores_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            for stage_key, items in data.items():
                if stage_key_filter and stage_key != stage_key_filter:
                    continue
                
                # 解析 stage_key 得到音频所在目录
                parts = stage_key.split(":")
                stage_name = parts[0] if parts else "stage2"
                track_filter = parts[1] if len(parts) > 1 else None
                
                for item in items:
                    score = item.get("score")
                    filename = item.get("file", "")
                    
                    if score is None:
                        continue
                    
                    # 构建音频文件路径
                    audio_path = song_folder / stage_name / filename
                    
                    if audio_path.exists():
                        all_scores[stage_key].append({
                            "file": filename,
                            "score": score,
                            "song_folder": str(song_folder),
                            "song_name": song_folder.name,
                            "audio_path": str(audio_path),
                        })
        except Exception as e:
            pass
    
    print(f"[采样] 缺失 scores.json: {missing_count} 个歌曲")
    
    return dict(all_scores)


def stratified_sample(items: List[Dict], samples_per_tier: int, seed: int = 42) -> Dict[str, List[Dict]]:
    """
    按分数段分层采样
    
    Returns:
        dict: {tier_name: [sampled_items]}
    """
    random.seed(seed)
    
    # 按分数段分组
    tier_items = defaultdict(list)
    
    for item in items:
        score = item["score"]
        for tier_name, low, high in SCORE_TIERS:
            if low <= score < high or (high == 5.0 and score == 5.0):
                tier_items[tier_name].append(item)
                break
    
    # 从每个分数段采样
    sampled = {}
    for tier_name, tier_list in tier_items.items():
        n = min(samples_per_tier, len(tier_list))
        sampled[tier_name] = random.sample(tier_list, n)
        # 按分数排序（从低到高）
        sampled[tier_name].sort(key=lambda x: x["score"])
    
    return sampled


def copy_samples(sampled: Dict[str, List[Dict]], output_dir: str, 
                 include_metadata: bool = True) -> None:
    """
    复制采样的音频文件到输出目录
    """
    output_path = Path(output_dir).resolve()
    output_path.mkdir(parents=True, exist_ok=True)
    
    total_files = sum(len(items) for items in sampled.values())
    pbar = tqdm(total=total_files, desc="复制文件", unit="file")
    
    all_metadata = []
    
    for tier_name in SCORE_TIERS:
        tier_key = tier_name[0]
        if tier_key not in sampled:
            continue
        
        items = sampled[tier_key]
        
        # 创建分数段子目录
        tier_dir = output_path / tier_key
        tier_dir.mkdir(parents=True, exist_ok=True)
        
        for i, item in enumerate(items):
            src_path = Path(item["audio_path"])
            
            # 生成新文件名: score_songname_filename.ext
            score_str = f"{item['score']:.3f}".replace(".", "_")
            new_filename = f"{score_str}_{item['song_name']}_{item['file']}"
            # 清理文件名中的特殊字符
            new_filename = "".join(c if c.isalnum() or c in "._-" else "_" for c in new_filename)
            
            dst_path = tier_dir / new_filename
            
            try:
                shutil.copy2(src_path, dst_path)
                
                all_metadata.append({
                    "tier": tier_key,
                    "score": item["score"],
                    "song": item["song_name"],
                    "original_file": item["file"],
                    "original_path": item["audio_path"],
                    "sampled_path": str(dst_path),
                })
            except Exception as e:
                print(f"\n[警告] 复制失败: {src_path} -> {dst_path}: {e}")
            
            pbar.update(1)
    
    pbar.close()
    
    # 保存元数据
    if include_metadata:
        metadata_path = output_path / "samples_metadata.json"
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(all_metadata, f, ensure_ascii=False, indent=2)
        print(f"[采样] 元数据已保存至: {metadata_path}")
    
    # 生成 README
    readme_path = output_path / "README.md"
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write("# SingMOS 分层采样结果\n\n")
        f.write("## 分数段说明\n\n")
        f.write("| 分数段 | 含义 | 样本数 |\n")
        f.write("|--------|------|--------|\n")
        for tier_name, low, high in SCORE_TIERS:
            count = len(sampled.get(tier_name, []))
            f.write(f"| {tier_name} | {low:.1f} - {high:.1f} | {count} |\n")
        f.write("\n## 文件命名规则\n\n")
        f.write("文件名格式: `{score}_{song_name}_{original_filename}`\n\n")
        f.write("例如: `4_532_周杰伦_告白气球_001_noreverb.flac` 表示分数 4.532 的样本\n")
    
    print(f"[采样] README 已保存至: {readme_path}")


def main():
    parser = argparse.ArgumentParser(description="SingMOS 分层采样")
    parser.add_argument("input", type=str, help="数据集根目录")
    parser.add_argument("output", type=str, help="采样输出目录")
    parser.add_argument("--output-subdir", type=str, default="stage3", help="scores.json 所在子目录")
    parser.add_argument("--stage-key", type=str, default="stage2:noreverb", help="要采样的 stage:track")
    parser.add_argument("--samples-per-tier", type=int, default=20, help="每个分数段采样数量")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    
    args = parser.parse_args()
    
    # 收集所有分数
    all_scores = collect_scores_with_paths(args.input, args.output_subdir, args.stage_key)
    
    if not all_scores:
        print("[错误] 未找到任何 SingMOS 分数")
        sys.exit(1)
    
    # 合并所有 stage_key 的分数
    combined_items = []
    for stage_key, items in all_scores.items():
        combined_items.extend(items)
    
    print(f"\n[采样] 共收集 {len(combined_items):,} 个样本")
    
    # 分层采样
    print(f"[采样] 每个分数段采样 {args.samples_per_tier} 个样本")
    sampled = stratified_sample(combined_items, args.samples_per_tier, args.seed)
    
    # 打印采样统计
    print("\n采样统计:")
    print("-" * 50)
    total_sampled = 0
    for tier_name, low, high in SCORE_TIERS:
        count = len(sampled.get(tier_name, []))
        total_sampled += count
        print(f"  {tier_name:20s}: {count:4d} 个样本")
    print("-" * 50)
    print(f"  {'总计':20s}: {total_sampled:4d} 个样本")
    
    # 复制文件
    print(f"\n[采样] 复制文件到: {args.output}")
    copy_samples(sampled, args.output)
    
    print(f"\n[完成] 采样完成，共复制 {total_sampled} 个文件")


if __name__ == "__main__":
    main()
