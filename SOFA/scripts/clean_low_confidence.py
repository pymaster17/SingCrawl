#!/usr/bin/env python3
"""
Clean dataset by removing segments with confidence below a threshold.

Removes audio files and corresponding annotation files (TextGrid, JSON)
for segments with low alignment confidence scores.

Efficiently processes large datasets (60k+ songs, 1.7M+ segments) by:
- Using multiprocessing for parallel file operations
- Batched processing to reduce memory usage
- Dry-run mode for safe preview before deletion

Usage:
    # Preview what would be deleted (dry-run)
    python scripts/clean_low_confidence.py --data_root /path/to/dataset --threshold 0.35 --dry_run
    
    # Actually delete files
    python scripts/clean_low_confidence.py --data_root /path/to/dataset --threshold 0.35

    # Move to trash folder instead of permanent deletion
    python scripts/clean_low_confidence.py --data_root /path/to/dataset --threshold 0.35 --trash_dir /path/to/trash
"""

import argparse
import json
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Optional, Set

try:
    from tqdm import tqdm
except ImportError:
    # Fallback if tqdm is not installed
    def tqdm(iterable, **kwargs):
        return iterable


@dataclass
class SegmentInfo:
    """Information about a segment to be cleaned."""
    folder: Path
    filename: str
    confidence: float
    

@dataclass
class CleanResult:
    """Result of cleaning a single folder."""
    folder: Path
    deleted_count: int
    kept_count: int
    deleted_files: List[str]
    errors: List[str]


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


def get_related_files(folder: Path, audio_filename: str) -> List[Path]:
    """Get all related files for an audio segment.
    
    Related files include:
    - The audio file itself (various extensions)
    - TextGrid annotation file
    - JSON annotation file
    """
    stem = Path(audio_filename).stem
    related = []
    
    # Common audio extensions
    audio_extensions = [".wav", ".flac", ".mp3", ".ogg", ".m4a"]
    
    for ext in audio_extensions:
        audio_path = folder / f"{stem}{ext}"
        if audio_path.exists():
            related.append(audio_path)
    
    # Annotation files
    textgrid_path = folder / f"{stem}.TextGrid"
    json_path = folder / f"{stem}.json"
    
    if textgrid_path.exists():
        related.append(textgrid_path)
    if json_path.exists():
        related.append(json_path)
    
    return related


def clean_folder(
    confidence_file: Path,
    threshold: float,
    dry_run: bool = True,
    trash_dir: Optional[Path] = None,
) -> CleanResult:
    """Clean a single folder based on confidence threshold.
    
    Args:
        confidence_file: Path to confidence.jsonl file
        threshold: Confidence threshold (segments below this will be deleted)
        dry_run: If True, only report what would be deleted without actually deleting
        trash_dir: If provided, move files here instead of deleting
    
    Returns:
        CleanResult with statistics and deleted file list
    """
    folder = confidence_file.parent
    deleted_count = 0
    kept_count = 0
    deleted_files = []
    errors = []
    
    segments_to_keep = []  # For updating confidence.jsonl
    
    try:
        with open(confidence_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                
                try:
                    record = json.loads(line)
                    filename = record.get("filename", "")
                    confidence = float(record.get("confidence", 0))
                    
                    if confidence < threshold:
                        # Mark for deletion
                        related_files = get_related_files(folder, filename)
                        
                        for file_path in related_files:
                            if dry_run:
                                deleted_files.append(str(file_path))
                            else:
                                try:
                                    if trash_dir:
                                        # Create folder structure in trash
                                        rel_path = file_path.relative_to(folder.parent.parent)
                                        trash_path = trash_dir / rel_path
                                        trash_path.parent.mkdir(parents=True, exist_ok=True)
                                        shutil.move(str(file_path), str(trash_path))
                                    else:
                                        file_path.unlink()
                                    deleted_files.append(str(file_path))
                                except Exception as e:
                                    errors.append(f"Failed to delete {file_path}: {e}")
                        
                        deleted_count += 1
                    else:
                        kept_count += 1
                        segments_to_keep.append(record)
                        
                except (json.JSONDecodeError, KeyError, ValueError) as e:
                    errors.append(f"Invalid record in {confidence_file}: {e}")
                    
    except Exception as e:
        errors.append(f"Failed to read {confidence_file}: {e}")
        return CleanResult(folder, 0, 0, [], errors)
    
    # Update confidence.jsonl to remove deleted segments
    if not dry_run and deleted_count > 0:
        try:
            with open(confidence_file, "w", encoding="utf-8") as f:
                for record in segments_to_keep:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as e:
            errors.append(f"Failed to update {confidence_file}: {e}")
    
    return CleanResult(folder, deleted_count, kept_count, deleted_files, errors)


def clean_batch(
    confidence_files: List[Path],
    threshold: float,
    dry_run: bool,
    trash_dir: Optional[Path],
) -> List[CleanResult]:
    """Process a batch of folders."""
    results = []
    for cf in confidence_files:
        result = clean_folder(cf, threshold, dry_run, trash_dir)
        results.append(result)
    return results


def print_summary(results: List[CleanResult], threshold: float, dry_run: bool):
    """Print a summary of the cleaning operation."""
    total_deleted = sum(r.deleted_count for r in results)
    total_kept = sum(r.kept_count for r in results)
    total_files_deleted = sum(len(r.deleted_files) for r in results)
    total_errors = sum(len(r.errors) for r in results)
    
    action = "Would delete" if dry_run else "Deleted"
    
    print("\n" + "=" * 60)
    print("CLEANING SUMMARY")
    print("=" * 60)
    print(f"\n🎯 Threshold: < {threshold}")
    print(f"📁 Folders processed: {len(results):,}")
    print(f"✅ Segments kept: {total_kept:,}")
    print(f"🗑️ {action}: {total_deleted:,} segments ({total_files_deleted:,} files)")
    
    if total_errors > 0:
        print(f"⚠️ Errors: {total_errors:,}")
    
    if dry_run:
        print("\n⚠️ DRY RUN MODE - No files were actually deleted!")
        print("   Run without --dry_run to perform actual deletion.")
    
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Clean dataset by removing low-confidence segments.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Preview what would be deleted (RECOMMENDED first step)
    python scripts/clean_low_confidence.py --data_root /path/to/dataset --threshold 0.35 --dry_run
    
    # Show details of files to be deleted
    python scripts/clean_low_confidence.py --data_root /path/to/dataset --threshold 0.35 --dry_run --verbose
    
    # Actually delete files (CAUTION: irreversible!)
    python scripts/clean_low_confidence.py --data_root /path/to/dataset --threshold 0.35
    
    # Move to trash instead of permanent deletion (safer)
    python scripts/clean_low_confidence.py --data_root /path/to/dataset --threshold 0.35 --trash_dir /path/to/trash
    
    # Use more workers for faster processing
    python scripts/clean_low_confidence.py --data_root /path/to/dataset --threshold 0.35 --workers 16
        """
    )
    parser.add_argument(
        "--data_root", "-d",
        type=str,
        required=True,
        help="Root directory of the dataset containing song folders"
    )
    parser.add_argument(
        "--threshold", "-t",
        type=float,
        required=True,
        help="Confidence threshold (segments with confidence < threshold will be deleted)"
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Preview what would be deleted without actually deleting"
    )
    parser.add_argument(
        "--trash_dir",
        type=str,
        default=None,
        help="Move files to this directory instead of permanent deletion"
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
        help="Folders per batch for multiprocessing (default: 100)"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show detailed list of files to be deleted (in dry-run mode)"
    )
    parser.add_argument(
        "--max_show",
        type=int,
        default=50,
        help="Maximum number of files to show in verbose mode (default: 50)"
    )
    
    args = parser.parse_args()
    
    data_root = Path(args.data_root)
    if not data_root.exists():
        print(f"Error: Data root not found: {data_root}", file=sys.stderr)
        sys.exit(1)
    
    trash_dir = Path(args.trash_dir) if args.trash_dir else None
    if trash_dir and not args.dry_run:
        trash_dir.mkdir(parents=True, exist_ok=True)
        print(f"📦 Trash directory: {trash_dir}")
    
    
    print(f"🔍 Scanning for confidence.jsonl files in: {data_root}")
    confidence_files = find_confidence_files(data_root)
    
    if not confidence_files:
        print("No confidence.jsonl files found!", file=sys.stderr)
        sys.exit(1)
    
    print(f"📁 Found {len(confidence_files):,} folders to process")
    print(f"🎯 Threshold: {args.threshold} (segments with confidence < {args.threshold} will be {'marked for deletion' if args.dry_run else 'deleted'})")
    
    if args.dry_run:
        print("🔍 DRY RUN MODE - No files will be deleted")
    else:
        # Final confirmation
        if not trash_dir:
            print("\n⚠️ WARNING: This will PERMANENTLY DELETE files!")
        confirm = input(f"Proceed with {'moving to trash' if trash_dir else 'deletion'}? (yes/no): ").strip()
        if confirm.lower() != 'yes':
            print("Aborted.")
            sys.exit(0)
    
    # Split into batches
    batch_size = args.batch_size
    batches = [
        confidence_files[i:i+batch_size] 
        for i in range(0, len(confidence_files), batch_size)
    ]
    
    print(f"⚙️ Processing with {args.workers} workers, {len(batches)} batches...")
    
    all_results = []
    all_deleted_files = []
    
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(clean_batch, batch, args.threshold, args.dry_run, trash_dir): i 
            for i, batch in enumerate(batches)
        }
        
        with tqdm(total=len(confidence_files), desc="Processing folders", unit="folders") as pbar:
            for future in as_completed(futures):
                try:
                    results = future.result()
                    all_results.extend(results)
                    for r in results:
                        all_deleted_files.extend(r.deleted_files)
                        pbar.update(1)
                except Exception as e:
                    print(f"Batch processing error: {e}", file=sys.stderr)
    
    # Print summary
    print_summary(all_results, args.threshold, args.dry_run)
    
    # Show verbose output
    if args.verbose and args.dry_run and all_deleted_files:
        print(f"\n📋 Files that would be deleted (showing first {args.max_show}):")
        for i, f in enumerate(all_deleted_files[:args.max_show]):
            print(f"   {f}")
        if len(all_deleted_files) > args.max_show:
            print(f"   ... and {len(all_deleted_files) - args.max_show:,} more files")
    
    # Show errors
    all_errors = []
    for r in all_results:
        all_errors.extend(r.errors)
    
    if all_errors:
        print(f"\n⚠️ Errors encountered ({len(all_errors)}):")
        for err in all_errors[:20]:
            print(f"   {err}")
        if len(all_errors) > 20:
            print(f"   ... and {len(all_errors) - 20} more errors")


if __name__ == "__main__":
    main()
