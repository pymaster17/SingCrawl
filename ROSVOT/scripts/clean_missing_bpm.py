#!/usr/bin/env python3
"""
Clean Missing BPM Script

This script removes song directories that are missing BPM data in their metadata.json.

Usage:
    # Dry run (list directories to be removed without actually deleting)
    python scripts/clean_missing_bpm.py --data_dir /path/to/filtered-dataset --dry_run
    
    # Actually remove directories
    python scripts/clean_missing_bpm.py --data_dir /path/to/filtered-dataset
    
    # Move to trash directory instead of permanent deletion
    python scripts/clean_missing_bpm.py --data_dir /path/to/filtered-dataset --trash_dir /path/to/trash
"""

import os
import sys
import json
import shutil
import argparse
from pathlib import Path
from typing import List, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(description='Clean song directories missing BPM data')
    parser.add_argument(
        '--data_dir',
        type=str,
        required=True,
        help='Root directory containing song folders'
    )
    parser.add_argument(
        '--dry_run',
        action='store_true',
        help='Only list directories to be removed, do not actually delete'
    )
    parser.add_argument(
        '--trash_dir',
        type=str,
        default='',
        help='Move to trash directory instead of permanent deletion'
    )
    parser.add_argument(
        '--workers',
        type=int,
        default=8,
        help='Number of parallel workers for scanning'
    )
    parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='Print detailed information'
    )
    return parser.parse_args()


def check_bpm(song_dir: Path) -> Tuple[Path, bool, str]:
    """
    Check if a song directory has valid BPM in metadata.json.
    
    Returns:
        (song_dir, has_bpm, reason)
    """
    metadata_path = song_dir / 'metadata.json'
    
    if not metadata_path.exists():
        return song_dir, False, "no metadata.json"
    
    try:
        with open(metadata_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if 'bpm' not in data:
            return song_dir, False, "missing 'bpm' field"
        
        bpm = data['bpm']
        if bpm is None:
            return song_dir, False, "bpm is null"
        
        if not isinstance(bpm, (int, float)):
            return song_dir, False, f"bpm is not a number: {type(bpm)}"
        
        if bpm <= 0:
            return song_dir, False, f"bpm is invalid: {bpm}"
        
        return song_dir, True, "OK"
        
    except json.JSONDecodeError as e:
        return song_dir, False, f"invalid JSON: {e}"
    except Exception as e:
        return song_dir, False, f"error: {e}"


def scan_directories(data_dir: str, workers: int) -> Tuple[List[Path], List[Tuple[Path, str]]]:
    """
    Scan all song directories and identify those missing BPM.
    
    Returns:
        (valid_dirs, missing_bpm_dirs_with_reasons)
    """
    data_path = Path(data_dir)
    
    print(f"| Scanning {data_dir}...")
    
    # Find all directories containing metadata.json or any subdirectory
    song_dirs = []
    for item in data_path.iterdir():
        if item.is_dir():
            song_dirs.append(item)
    
    print(f"| Found {len(song_dirs)} total directories")
    
    valid_dirs = []
    missing_bpm = []
    
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(check_bpm, d): d for d in song_dirs}
        
        for future in tqdm(as_completed(futures), total=len(futures), desc="| Checking"):
            song_dir, has_bpm, reason = future.result()
            if has_bpm:
                valid_dirs.append(song_dir)
            else:
                missing_bpm.append((song_dir, reason))
    
    return valid_dirs, missing_bpm


def remove_directory(song_dir: Path, trash_dir: Path = None) -> Tuple[Path, bool, str]:
    """
    Remove a song directory (or move to trash).
    
    Returns:
        (song_dir, success, message)
    """
    try:
        if trash_dir:
            # Move to trash
            dest = trash_dir / song_dir.name
            if dest.exists():
                # Handle name collision
                counter = 1
                while dest.exists():
                    dest = trash_dir / f"{song_dir.name}_{counter}"
                    counter += 1
            shutil.move(str(song_dir), str(dest))
            return song_dir, True, f"moved to {dest}"
        else:
            # Permanent deletion
            shutil.rmtree(str(song_dir))
            return song_dir, True, "deleted"
    except Exception as e:
        return song_dir, False, str(e)


def main():
    args = parse_args()
    
    print("=" * 60)
    print("Clean Missing BPM")
    print("=" * 60)
    print(f"| Data directory: {args.data_dir}")
    print(f"| Mode: {'DRY RUN (no deletion)' if args.dry_run else 'ACTUAL DELETION'}")
    if args.trash_dir:
        print(f"| Trash directory: {args.trash_dir}")
    print("=" * 60)
    
    # Scan directories
    valid_dirs, missing_bpm = scan_directories(args.data_dir, args.workers)
    
    print(f"\n| Summary:")
    print(f"|   Valid directories (with BPM): {len(valid_dirs)}")
    print(f"|   Missing BPM: {len(missing_bpm)}")
    
    if not missing_bpm:
        print("\n| No directories to clean. Exiting.")
        return
    
    # Show sample of directories to be removed
    print(f"\n| Sample directories to be {'listed' if args.dry_run else 'removed'}:")
    for song_dir, reason in missing_bpm[:10]:
        print(f"|   - {song_dir.name}: {reason}")
    if len(missing_bpm) > 10:
        print(f"|   ... and {len(missing_bpm) - 10} more")
    
    if args.dry_run:
        print(f"\n| DRY RUN: Would remove {len(missing_bpm)} directories")
        
        # Optionally save list to file
        output_file = Path(args.data_dir) / '_missing_bpm_list.txt'
        with open(output_file, 'w', encoding='utf-8') as f:
            for song_dir, reason in missing_bpm:
                f.write(f"{song_dir}\t{reason}\n")
        print(f"| List saved to: {output_file}")
        return
    
    # Confirm before deletion
    print(f"\n| WARNING: About to remove {len(missing_bpm)} directories!")
    confirm = input("| Type 'yes' to confirm: ")
    if confirm.lower() != 'yes':
        print("| Aborted.")
        return
    
    # Prepare trash directory if specified
    trash_path = None
    if args.trash_dir:
        trash_path = Path(args.trash_dir)
        trash_path.mkdir(parents=True, exist_ok=True)
    
    # Remove directories
    print(f"\n| Removing directories...")
    success_count = 0
    error_count = 0
    errors = []
    
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(remove_directory, song_dir, trash_path): song_dir 
            for song_dir, _ in missing_bpm
        }
        
        for future in tqdm(as_completed(futures), total=len(futures), desc="| Removing"):
            song_dir, success, msg = future.result()
            if success:
                success_count += 1
            else:
                error_count += 1
                errors.append((song_dir, msg))
    
    print(f"\n| Done!")
    print(f"|   Successfully removed: {success_count}")
    print(f"|   Errors: {error_count}")
    
    if errors and args.verbose:
        print("| Errors:")
        for song_dir, msg in errors[:10]:
            print(f"|   - {song_dir.name}: {msg}")
        if len(errors) > 10:
            print(f"|   ... and {len(errors) - 10} more")


if __name__ == '__main__':
    main()
