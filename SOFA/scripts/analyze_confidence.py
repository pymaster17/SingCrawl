#!/usr/bin/env python3
"""
Analyze confidence distribution across the entire dataset.

Efficiently processes large datasets (60k+ songs, 1.7M+ segments) by:
- Using multiprocessing for parallel I/O
- Streaming JSON parsing (no full file loading)
- Incremental statistics calculation

Usage:
    python scripts/analyze_confidence.py --data_root /path/to/dataset
    python scripts/analyze_confidence.py --data_root /path/to/dataset --output stats.json --bins 50
"""

import argparse
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np


def find_confidence_files(data_root: Path) -> List[Path]:
    """Find all confidence.jsonl files in the dataset.
    
    Assumes flat structure: data_root/song_name/confidence.jsonl
    """
    confidence_files = []
    for entry in os.scandir(data_root):
        if entry.is_dir():
            conf_file = Path(entry.path) / "confidence.jsonl"
            if conf_file.exists():
                confidence_files.append(conf_file)
    return confidence_files


def parse_confidence_file(filepath: Path) -> List[float]:
    """Parse a single confidence.jsonl file and return list of confidence values."""
    confidences = []
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    if "confidence" in record:
                        confidences.append(float(record["confidence"]))
                except json.JSONDecodeError:
                    continue
    except Exception as e:
        print(f"Error reading {filepath}: {e}", file=sys.stderr)
    return confidences


def process_batch(filepaths: List[Path]) -> Tuple[List[float], int, int]:
    """Process a batch of confidence files. Returns (confidences, success_count, error_count)."""
    all_confidences = []
    success = 0
    errors = 0
    for fp in filepaths:
        try:
            confs = parse_confidence_file(fp)
            all_confidences.extend(confs)
            success += 1
        except Exception:
            errors += 1
    return all_confidences, success, errors


def compute_statistics(confidences: np.ndarray) -> dict:
    """Compute comprehensive statistics for confidence values."""
    if len(confidences) == 0:
        return {"error": "No confidence values found"}
    
    # Basic statistics
    stats = {
        "total_segments": len(confidences),
        "mean": float(np.mean(confidences)),
        "std": float(np.std(confidences)),
        "min": float(np.min(confidences)),
        "max": float(np.max(confidences)),
        "median": float(np.median(confidences)),
    }
    
    # Percentiles
    percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]
    stats["percentiles"] = {
        f"p{p}": float(np.percentile(confidences, p)) for p in percentiles
    }
    
    # Histogram with custom bins: [0-0.5], [0.5-0.55], [0.55-0.6], [0.6-0.65], [0.65-0.7], [0.7-1.0]
    custom_bins = [0, 0.5, 0.55, 0.6, 0.65, 0.7, 1.0]
    hist_counts, hist_edges = np.histogram(confidences, bins=custom_bins)
    stats["histogram"] = {
        "counts": hist_counts.tolist(),
        "edges": hist_edges.tolist(),
    }
    
    # Threshold-based counts (useful for deciding cleanup thresholds)
    thresholds = [0.5, 0.55, 0.6, 0.65, 0.7]
    stats["threshold_counts"] = {}
    for t in thresholds:
        below = int(np.sum(confidences < t))
        stats["threshold_counts"][f"below_{t}"] = {
            "count": below,
            "percentage": round(100.0 * below / len(confidences), 2)
        }
    
    return stats


def print_report(stats: dict, show_histogram: bool = True):
    """Print a human-readable report of the statistics."""
    print("\n" + "=" * 60)
    print("CONFIDENCE DISTRIBUTION ANALYSIS REPORT")
    print("=" * 60)
    
    if "error" in stats:
        print(f"Error: {stats['error']}")
        return
    
    print(f"\n📊 Basic Statistics")
    print(f"   Total Segments: {stats['total_segments']:,}")
    print(f"   Mean:           {stats['mean']:.4f}")
    print(f"   Std Dev:        {stats['std']:.4f}")
    print(f"   Min:            {stats['min']:.4f}")
    print(f"   Max:            {stats['max']:.4f}")
    print(f"   Median:         {stats['median']:.4f}")
    
    print(f"\n📈 Percentiles")
    for key, val in stats["percentiles"].items():
        print(f"   {key:>4}: {val:.4f}")
    
    print(f"\n🎯 Threshold Analysis (segments below threshold)")
    for key, val in stats["threshold_counts"].items():
        t = key.replace("below_", "")
        print(f"   < {t}: {val['count']:>10,} ({val['percentage']:>5.1f}%)")
    
    if show_histogram:
        print(f"\n📊 Histogram (confidence range: 0.0 - 1.0)")
        counts = stats["histogram"]["counts"]
        edges = stats["histogram"]["edges"]
        max_count = max(counts) if counts else 1
        bar_width = 40
        
        for i, count in enumerate(counts):
            bar_len = int(bar_width * count / max_count) if max_count > 0 else 0
            bar = "█" * bar_len + "░" * (bar_width - bar_len)
            print(f"   [{edges[i]:.2f}-{edges[i+1]:.2f}] {bar} {count:>10,}")
    
    print("\n" + "=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Analyze confidence distribution across the dataset.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Basic usage
    python scripts/analyze_confidence.py --data_root /path/to/dataset
    
    # Save statistics to JSON file
    python scripts/analyze_confidence.py --data_root /path/to/dataset --output stats.json
    
    # Custom number of histogram bins
    python scripts/analyze_confidence.py --data_root /path/to/dataset --bins 50
    
    # Use more workers for faster processing
    python scripts/analyze_confidence.py --data_root /path/to/dataset --workers 16
        """
    )
    parser.add_argument(
        "--data_root", "-d",
        type=str,
        required=True,
        help="Root directory of the dataset containing song folders"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Output JSON file for statistics (optional)"
    )
    parser.add_argument(
        "--workers", "-w",
        type=int,
        default=8,
        help="Number of parallel workers (default: 8)"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=100,
        help="Files per batch for multiprocessing (default: 100)"
    )
    parser.add_argument(
        "--no_histogram",
        action="store_true",
        help="Don't show histogram in console output"
    )
    
    args = parser.parse_args()
    
    data_root = Path(args.data_root)
    if not data_root.exists():
        print(f"Error: Data root not found: {data_root}", file=sys.stderr)
        sys.exit(1)
    
    print(f"🔍 Scanning for confidence.jsonl files in: {data_root}")
    confidence_files = find_confidence_files(data_root)
    
    if not confidence_files:
        print("No confidence.jsonl files found!", file=sys.stderr)
        sys.exit(1)
    
    print(f"📁 Found {len(confidence_files):,} confidence files")
    
    # Process files in parallel batches
    all_confidences = []
    total_success = 0
    total_errors = 0
    
    # Split into batches
    batch_size = args.batch_size
    batches = [
        confidence_files[i:i+batch_size] 
        for i in range(0, len(confidence_files), batch_size)
    ]
    
    print(f"⚙️ Processing with {args.workers} workers, {len(batches)} batches...")
    
    from tqdm import tqdm
    
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process_batch, batch): i for i, batch in enumerate(batches)}
        
        with tqdm(total=len(confidence_files), desc="Processing files", unit="files") as pbar:
            for future in as_completed(futures):
                try:
                    confs, success, errors = future.result()
                    all_confidences.extend(confs)
                    total_success += success
                    total_errors += errors
                    pbar.update(success + errors)
                except Exception as e:
                    print(f"Batch processing error: {e}", file=sys.stderr)
    
    print(f"✅ Successfully processed: {total_success:,} files")
    if total_errors > 0:
        print(f"⚠️ Errors: {total_errors:,} files")
    
    # Convert to numpy array for efficient statistics
    confidences = np.array(all_confidences, dtype=np.float64)
    print(f"📊 Total segments: {len(confidences):,}")
    
    # Compute statistics
    stats = compute_statistics(confidences)
    stats["files_processed"] = total_success
    stats["files_with_errors"] = total_errors
    
    # Print report
    print_report(stats, show_histogram=not args.no_histogram)
    
    # Save to file if requested
    if args.output:
        output_path = Path(args.output)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)
        print(f"\n💾 Statistics saved to: {output_path}")


if __name__ == "__main__":
    main()
