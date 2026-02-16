#!/usr/bin/env python3
"""
SingMOS 评估结果统计分析脚本

统计数据集中所有音频样本的 SingMOS 分数分布，生成统计报告和可视化图表。

使用方式:
    python scripts/analyze_singmos.py /path/to/processed-dataset
    python scripts/analyze_singmos.py /path/to/processed-dataset --plot histogram.png
    python scripts/analyze_singmos.py /path/to/processed-dataset --stage-key "stage2:noreverb"
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple
from collections import defaultdict
import numpy as np
from tqdm import tqdm


def collect_scores(input_dir: str, output_subdir: str = "stage3", 
                   stage_key_filter: str = None) -> Dict[str, List[Dict]]:
    """
    收集所有 SingMOS 分数
    
    Returns:
        dict: {stage_key: [{"file": str, "score": float, "song": str}, ...]}
    """
    input_path = Path(input_dir).resolve()
    all_scores = defaultdict(list)
    
    # 收集所有 song folders
    song_folders = [d for d in input_path.iterdir() if d.is_dir()]
    print(f"[分析] 扫描目录: {input_dir}")
    print(f"[分析] 发现 {len(song_folders)} 个歌曲文件夹")
    
    missing_count = 0
    error_count = 0
    
    for song_folder in tqdm(song_folders, desc="收集分数", unit="song", miniters=1000, mininterval=10):
        scores_file = song_folder / output_subdir / "scores.json"
        
        if not scores_file.exists():
            missing_count += 1
            continue
        
        try:
            with open(scores_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            for stage_key, items in data.items():
                # 过滤 stage_key
                if stage_key_filter and stage_key != stage_key_filter:
                    continue
                
                for item in items:
                    score = item.get("score")
                    if score is not None:  # 跳过评估失败的样本
                        all_scores[stage_key].append({
                            "file": item.get("file", ""),
                            "score": score,
                            "song": song_folder.name,
                        })
        except Exception as e:
            error_count += 1
    
    print(f"[分析] 缺失 scores.json: {missing_count} 个歌曲")
    if error_count > 0:
        print(f"[分析] 读取错误: {error_count} 个文件")
    
    return dict(all_scores)


def compute_statistics(scores: List[float]) -> Dict:
    """计算统计指标"""
    if not scores:
        return {}
    
    arr = np.array(scores)
    
    return {
        "count": len(arr),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "median": float(np.median(arr)),
        "q1": float(np.percentile(arr, 25)),
        "q3": float(np.percentile(arr, 75)),
        "p5": float(np.percentile(arr, 5)),
        "p10": float(np.percentile(arr, 10)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
    }


def compute_distribution(scores: List[float], bins: int = 20) -> Dict:
    """计算分数分布 (直方图)"""
    if not scores:
        return {}
    
    arr = np.array(scores)
    
    # 固定范围 1-5 (SingMOS 的典型范围)
    hist, bin_edges = np.histogram(arr, bins=bins, range=(1.0, 5.0))
    
    distribution = []
    for i in range(len(hist)):
        distribution.append({
            "range": f"{bin_edges[i]:.2f}-{bin_edges[i+1]:.2f}",
            "count": int(hist[i]),
            "percentage": float(hist[i] / len(arr) * 100),
        })
    
    return distribution


def compute_quality_tiers(scores: List[float]) -> Dict:
    """按质量等级分类"""
    if not scores:
        return {}
    
    arr = np.array(scores)
    total = len(arr)
    
    # 定义质量等级
    tiers = {
        "excellent (4.5-5.0)": np.sum((arr >= 4.5) & (arr <= 5.0)),
        "good (4.0-4.5)": np.sum((arr >= 4.0) & (arr < 4.5)),
        "fair (3.5-4.0)": np.sum((arr >= 3.5) & (arr < 4.0)),
        "poor (3.0-3.5)": np.sum((arr >= 3.0) & (arr < 3.5)),
        "bad (2.5-3.0)": np.sum((arr >= 2.5) & (arr < 3.0)),
        "very_bad (<2.5)": np.sum(arr < 2.5),
    }
    
    result = {}
    for tier_name, count in tiers.items():
        result[tier_name] = {
            "count": int(count),
            "percentage": float(count / total * 100),
        }
    
    return result


def plot_histogram(scores: List[float], output_path: str, title: str = "SingMOS Score Distribution"):
    """绘制直方图并保存"""
    try:
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use('Agg')  # 非交互式后端
    except ImportError:
        print("[警告] matplotlib 未安装，跳过绘图")
        return False
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # 绘制直方图
    n, bins, patches = ax.hist(scores, bins=40, range=(1.0, 5.0), 
                                color='steelblue', edgecolor='white', alpha=0.8)
    
    # 添加统计线
    mean_val = np.mean(scores)
    median_val = np.median(scores)
    
    ax.axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_val:.3f}')
    ax.axvline(median_val, color='green', linestyle='--', linewidth=2, label=f'Median: {median_val:.3f}')
    
    # 添加质量等级背景色
    ax.axvspan(4.5, 5.0, alpha=0.1, color='green', label='Excellent')
    ax.axvspan(4.0, 4.5, alpha=0.1, color='lightgreen')
    ax.axvspan(3.5, 4.0, alpha=0.1, color='yellow')
    ax.axvspan(3.0, 3.5, alpha=0.1, color='orange')
    ax.axvspan(1.0, 3.0, alpha=0.1, color='red')
    
    ax.set_xlabel('SingMOS Score', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(loc='upper left')
    ax.set_xlim(1.0, 5.0)
    ax.grid(True, alpha=0.3)
    
    # 添加统计信息文本框
    stats_text = f"N = {len(scores):,}\n"
    stats_text += f"Mean = {mean_val:.3f}\n"
    stats_text += f"Std = {np.std(scores):.3f}\n"
    stats_text += f"Min = {np.min(scores):.3f}\n"
    stats_text += f"Max = {np.max(scores):.3f}"
    
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    ax.text(0.98, 0.98, stats_text, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', horizontalalignment='right', bbox=props)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    
    print(f"[分析] 直方图已保存至: {output_path}")
    return True


def find_extreme_samples(all_scores: Dict[str, List[Dict]], top_n: int = 20) -> Dict:
    """找出分数最高和最低的样本"""
    result = {}
    
    for stage_key, items in all_scores.items():
        # 按分数排序
        sorted_items = sorted(items, key=lambda x: x["score"])
        
        result[stage_key] = {
            "lowest": sorted_items[:top_n],
            "highest": sorted_items[-top_n:][::-1],
        }
    
    return result


def main():
    parser = argparse.ArgumentParser(description="SingMOS 评估结果统计分析")
    parser.add_argument("input", type=str, help="数据集根目录")
    parser.add_argument("--output-subdir", type=str, default="stage3", help="scores.json 所在子目录")
    parser.add_argument("--stage-key", type=str, default=None, help="只分析特定的 stage:track (如 stage2:noreverb)")
    parser.add_argument("--plot", type=str, default=None, help="输出直方图路径 (如 histogram.png)")
    parser.add_argument("--json", type=str, default=None, help="输出 JSON 统计结果路径")
    parser.add_argument("--extreme-samples", type=int, default=0, help="输出最高/最低分数的样本数量")
    
    args = parser.parse_args()
    
    # 收集所有分数
    all_scores = collect_scores(args.input, args.output_subdir, args.stage_key)
    
    if not all_scores:
        print("[错误] 未找到任何 SingMOS 分数")
        sys.exit(1)
    
    # 统计和输出
    print("\n" + "=" * 70)
    print("SingMOS 分数统计报告")
    print("=" * 70)
    
    full_report = {}
    all_combined_scores = []
    
    for stage_key in sorted(all_scores.keys()):
        items = all_scores[stage_key]
        scores = [item["score"] for item in items]
        all_combined_scores.extend(scores)
        
        stats = compute_statistics(scores)
        tiers = compute_quality_tiers(scores)
        
        print(f"\n[{stage_key}]")
        print("-" * 50)
        print(f"  样本数量:     {stats['count']:,}")
        print(f"  平均分:       {stats['mean']:.4f}")
        print(f"  标准差:       {stats['std']:.4f}")
        print(f"  最小值:       {stats['min']:.4f}")
        print(f"  最大值:       {stats['max']:.4f}")
        print(f"  中位数:       {stats['median']:.4f}")
        print(f"  25%分位数:    {stats['q1']:.4f}")
        print(f"  75%分位数:    {stats['q3']:.4f}")
        print(f"  5%分位数:     {stats['p5']:.4f}")
        print(f"  95%分位数:    {stats['p95']:.4f}")
        
        print(f"\n  质量等级分布:")
        for tier_name, tier_data in tiers.items():
            print(f"    {tier_name:20s}: {tier_data['count']:8,} ({tier_data['percentage']:5.1f}%)")
        
        full_report[stage_key] = {
            "statistics": stats,
            "quality_tiers": tiers,
            "distribution": compute_distribution(scores),
        }
    
    # 汇总统计
    if len(all_scores) > 1:
        print(f"\n[总计]")
        print("-" * 50)
        combined_stats = compute_statistics(all_combined_scores)
        print(f"  总样本数量:   {combined_stats['count']:,}")
        print(f"  总体平均分:   {combined_stats['mean']:.4f}")
        print(f"  总体标准差:   {combined_stats['std']:.4f}")
        full_report["_combined"] = {
            "statistics": combined_stats,
            "quality_tiers": compute_quality_tiers(all_combined_scores),
        }
    
    print("\n" + "=" * 70)
    
    # 输出极端样本
    if args.extreme_samples > 0:
        extremes = find_extreme_samples(all_scores, args.extreme_samples)
        print(f"\n极端样本 (最高/最低 {args.extreme_samples} 个):")
        for stage_key, data in extremes.items():
            print(f"\n[{stage_key}] 最低分:")
            for item in data["lowest"]:
                print(f"  {item['score']:.4f}  {item['song']}/{item['file']}")
            print(f"\n[{stage_key}] 最高分:")
            for item in data["highest"]:
                print(f"  {item['score']:.4f}  {item['song']}/{item['file']}")
        full_report["extreme_samples"] = extremes
    
    # 绘图
    if args.plot:
        # 合并所有分数用于绘图
        scores_for_plot = all_combined_scores if len(all_scores) > 1 else list(all_scores.values())[0]
        scores_for_plot = [item["score"] if isinstance(item, dict) else item for item in scores_for_plot]
        if isinstance(scores_for_plot[0], dict):
            scores_for_plot = [item["score"] for item in scores_for_plot]
        plot_histogram(scores_for_plot, args.plot)
    
    # 保存 JSON
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(full_report, f, ensure_ascii=False, indent=2)
        print(f"\n[分析] JSON 报告已保存至: {args.json}")


if __name__ == "__main__":
    main()
