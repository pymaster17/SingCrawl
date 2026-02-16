#!/usr/bin/env python3
"""
Pseudo-Score Calculator Script

This script computes pseudo-scores by quantizing pitch durations into musical note tokens.

Given:
- BPM from metadata.json
- pitch and pitch_dur from segment JSON files

The quantization uses the formula:
- One beat (quarter note) = 60/BPM seconds
- Different note types correspond to different fractions of a beat

Usage:
    python scripts/compute_notes.py --data_dir dataset/
    
Example:
    python scripts/compute_notes.py --data_dir sample/
"""

import os
import sys
import json
import argparse
import math
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from tqdm import tqdm

try:
    from textgrid import TextGrid, IntervalTier
except ImportError:
    print("Please install textgrid: pip install textgrid")
    sys.exit(1)


# Duration unit coefficients (relative to quarter note = 1.0)
DUR_UNITS = {
    "<NOTE_32>": 0.125,      # 1/32 note
    "<NOTE_DOT_32>": 0.1875, # dotted 1/32 note
    "<NOTE_16>": 0.25,       # 1/16 note
    "<NOTE_DOT_16>": 0.375,  # dotted 1/16 note
    "<NOTE_8>": 0.5,         # 1/8 note
    "<NOTE_DOT_8>": 0.75,    # dotted 1/8 note
    "<NOTE_4>": 1.0,         # 1/4 note (quarter note)
    "<NOTE_DOT_4>": 1.5,     # dotted 1/4 note
    "<NOTE_2>": 2.0,         # 1/2 note
    "<NOTE_DOT_2>": 3.0,     # dotted 1/2 note
    "<NOTE_1>": 4.0,         # whole note
    "<NOTE_DOT_1>": 6.0,     # dotted whole note
}


def parse_args():
    parser = argparse.ArgumentParser(description='Compute pseudo-scores from pitch durations')
    parser.add_argument(
        '--data_dir',
        type=str,
        required=True,
        help='Root directory containing song folders with segment files'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='',
        help='Output directory. If empty, modifies files in place.'
    )
    parser.add_argument(
        '--note_tier',
        type=str,
        default='note',
        help='Name of the output note duration tier in TextGrid'
    )
    parser.add_argument(
        '--workers',
        type=int,
        default=4,
        help='Number of parallel workers'
    )
    parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='Print detailed information'
    )
    parser.add_argument(
        '--dataset_type',
        type=str,
        default='cloudmusic',
        choices=['cloudmusic', 'gtsinger', 'm4singer'],
        help='Dataset type: cloudmusic (distributed metadata), gtsinger (central metadata.json), or m4singer'
    )
    return parser.parse_args()


def build_quantization_bins(beat_duration: float) -> Tuple[np.ndarray, List[str]]:
    """
    Build quantization bins for duration-to-note mapping.
    
    The bins are constructed in log-domain with equal-width intervals
    centered on each note duration.
    
    Args:
        beat_duration: Duration of one beat (quarter note) in seconds = 60/BPM
    
    Returns:
        bin_edges: Array of bin boundaries in log-domain
        note_names: List of note token names corresponding to each bin
    """
    # Calculate physical durations for each note type
    note_durations = []
    note_names = []
    for name, coef in sorted(DUR_UNITS.items(), key=lambda x: x[1]):
        physical_dur = beat_duration * coef
        note_durations.append(physical_dur)
        note_names.append(name)
    
    # Convert to log-domain
    log_durations = np.log(note_durations)
    
    # Build bin edges: midpoints between adjacent log durations
    # First and last bins extend to -inf and +inf respectively
    bin_edges = np.zeros(len(log_durations) + 1)
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf
    
    for i in range(len(log_durations) - 1):
        # Midpoint in log-domain
        bin_edges[i + 1] = (log_durations[i] + log_durations[i + 1]) / 2
    
    return bin_edges, note_names


def quantize_duration(dur: float, bin_edges: np.ndarray, note_names: List[str]) -> str:
    """
    Quantize a duration to the nearest note token.
    
    Args:
        dur: Duration in seconds
        bin_edges: Bin boundaries in log-domain
        note_names: Note token names
    
    Returns:
        Note token string
    """
    if dur <= 0:
        # For zero or very small durations, use smallest note
        dur = 0.001  # Prevent log(0)
    
    log_dur = np.log(dur)
    
    # Find which bin this duration falls into
    bin_idx = np.searchsorted(bin_edges, log_dur, side='right') - 1
    bin_idx = max(0, min(bin_idx, len(note_names) - 1))
    
    return note_names[bin_idx]


def normalize_special_token(token: str) -> str:
    """
    Normalize special tokens in word sequences.
    
    Converts:
    - <SP> -> SP (silence/pause)
    - <AP> -> AP (aspiration/breath)
    
    Args:
        token: Original token string
    
    Returns:
        Normalized token string
    """
    if token == '<SP>':
        return 'SP'
    elif token == '<AP>':
        return 'AP'
    return token



def load_metadata(song_dir: Path) -> Optional[Dict]:
    """Load metadata.json from song directory."""
    metadata_path = song_dir / 'metadata.json'
    if not metadata_path.exists():
        return None

    
    with open(metadata_path, 'r', encoding='utf-8') as f:
        return json.load(f)


# ============================================================================
# GTSinger Dataset Support
# ============================================================================

def merge_phoneme_pitches(
    ep_pitches: List[int],
    ph_durs: List[float],
    ph2words: List[int]
) -> Tuple[List[int], List[float], List[int]]:
    """
    Merge adjacent phonemes with the same pitch belonging to the same word.
    
    GTSinger provides phoneme-level pitch annotations, but we need word-level.
    This function merges adjacent phonemes if:
    1. They belong to the same word (same ph2words value)
    2. They have the same pitch
    
    Args:
        ep_pitches: Phoneme-level MIDI pitches
        ph_durs: Phoneme durations in seconds
        ph2words: Phoneme to word index mapping
    
    Returns:
        (merged_pitches, merged_durs, merged_pitch2word)
    """
    if not ep_pitches:
        return [], [], []
    
    merged_pitches = []
    merged_durs = []
    merged_pitch2word = []
    
    # Start with first phoneme
    current_pitch = ep_pitches[0]
    current_dur = ph_durs[0]
    current_word = ph2words[0]
    
    for i in range(1, len(ep_pitches)):
        pitch = ep_pitches[i]
        dur = ph_durs[i]
        word = ph2words[i]
        
        # Check if should merge with previous
        if word == current_word and pitch == current_pitch:
            # Same word and same pitch -> merge (accumulate duration)
            current_dur += dur
        else:
            # Different word or different pitch -> save current and start new
            merged_pitches.append(current_pitch)
            merged_durs.append(current_dur)
            merged_pitch2word.append(current_word)
            
            current_pitch = pitch
            current_dur = dur
            current_word = word
    
    # Don't forget the last one
    merged_pitches.append(current_pitch)
    merged_durs.append(current_dur)
    merged_pitch2word.append(current_word)
    
    return merged_pitches, merged_durs, merged_pitch2word


def _load_single_gtsinger_json(args: Tuple) -> Optional[Dict]:
    """
    Load and parse a single GTSinger distributed JSON file.
    
    Called in parallel by ThreadPoolExecutor.
    
    Args:
        args: Tuple of (json_path, item_name, wav_fn, verbose)
    
    Returns:
        Processed sample dict or None on failure
    """
    json_path, item_name, wav_fn, verbose = args
    
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            word_entries = json.load(f)
    except Exception as e:
        if verbose:
            print(f"|   Failed to read {json_path}: {e}")
        return None
    
    if not isinstance(word_entries, list) or len(word_entries) == 0:
        if verbose:
            print(f"|   Empty or invalid JSON: {json_path}")
        return None
    
    # Extract word-level data directly
    words = []
    pitches = []
    pitch_durs = []
    pitch2word = []
    word_dur = []
    
    for word_idx, entry in enumerate(word_entries):
        word_text = entry.get('word', '')
        words.append(word_text)
        
        # Word duration from word-level timestamps
        start_time = entry.get('start_time', 0.0)
        end_time = entry.get('end_time', 0.0)
        word_dur.append(round(end_time - start_time, 6))
        
        # Pitch and pitch_dur from note-level annotations
        # Each word may have multiple notes (e.g. melisma)
        notes = entry.get('note', [])
        note_starts = entry.get('note_start', [])
        note_ends = entry.get('note_end', [])
        
        for i in range(len(notes)):
            pitches.append(notes[i])
            # pitch_dur = note_end - note_start (real duration, not quantized note_dur)
            if i < len(note_starts) and i < len(note_ends):
                pitch_durs.append(round(note_ends[i] - note_starts[i], 6))
            else:
                pitch_durs.append(0.0)
            pitch2word.append(word_idx)
    
    return {
        'item_name': item_name,
        'pitch': pitches,
        'pitch_dur': pitch_durs,
        'pitch2word': pitch2word,
        'txt': words,
        'word_dur': word_dur,
        'wav_fn': wav_fn,
    }


def load_gtsinger_samples(data_dir: Path, verbose: bool = False, workers: int = 8) -> List[Dict]:
    """
    Load samples from GTSinger distributed per-word JSON files.
    
    Uses central metadata.json as an index to discover wav_fn paths,
    then reads the corresponding distributed JSON files (wav_fn with
    .wav replaced by .json) which contain word-level annotations.
    
    Args:
        data_dir: Directory containing metadata.json
        verbose: Print verbose output
        workers: Number of parallel workers for file I/O
    
    Returns:
        List of sample dicts with word-level pitch data
    """
    metadata_path = data_dir / 'metadata.json'
    
    if not metadata_path.exists():
        print(f"| ERROR: metadata.json not found in {data_dir}")
        return []
    
    print(f"| Loading GTSinger metadata index from {metadata_path}...")
    
    with open(metadata_path, 'r', encoding='utf-8') as f:
        samples = json.load(f)
    
    print(f"| Found {len(samples)} samples in metadata index")
    
    # Build task list: (json_path, item_name, wav_fn, verbose)
    tasks = []
    missing = 0
    
    for sample in samples:
        wav_fn = sample.get('wav_fn', '')
        item_name = sample.get('item_name', 'unknown')
        
        if not wav_fn:
            missing += 1
            continue
        
        # Derive distributed JSON path from wav_fn
        json_path = data_dir / wav_fn.replace('.wav', '.json')
        
        if not json_path.exists():
            if verbose:
                print(f"|   Missing distributed JSON: {json_path}")
            missing += 1
            continue
        
        tasks.append((json_path, item_name, wav_fn, verbose))
    
    if missing > 0:
        print(f"| WARNING: {missing} samples missing wav_fn or distributed JSON file")
    
    print(f"| Reading {len(tasks)} distributed JSON files with {workers} workers...")
    
    # Parallel file I/O
    processed_samples = []
    failed = 0
    
    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(tqdm(
            executor.map(_load_single_gtsinger_json, tasks),
            total=len(tasks),
            desc="| Loading GTSinger"
        ))
    
    for result in results:
        if result is not None:
            processed_samples.append(result)
        else:
            failed += 1
    
    if failed > 0:
        print(f"| WARNING: {failed} files failed to load")
    
    print(f"| Successfully loaded {len(processed_samples)} samples")
    
    return processed_samples


# ============================================================================
# M4Singer Dataset Support
# ============================================================================

def parse_m4singer_item_name(item_name: str) -> Tuple[str, str]:
    """
    Parse M4Singer item_name to get directory and segment ID.
    
    Format: "Alto-1#newboy#0000" -> ("Alto-1#newboy", "0000")
    
    Args:
        item_name: M4Singer item name string
    
    Returns:
        Tuple of (directory_name, segment_id)
    """
    parts = item_name.split('#')
    if len(parts) >= 3:
        # Format: "Singer#Song#SegmentID"
        singer = parts[0]
        song = parts[1]
        segment_id = parts[2]
        directory_name = f"{singer}#{song}"
        return directory_name, segment_id
    else:
        # Fallback: treat entire string as directory name
        return item_name, "0000"


def get_m4singer_wav_path(item_name: str) -> str:
    """
    Get the relative wav file path from item_name.
    
    Args:
        item_name: M4Singer item name
    
    Returns:
        Relative path like "Alto-1#newboy/0000.wav"
    """
    directory_name, segment_id = parse_m4singer_item_name(item_name)
    return f"{directory_name}/{segment_id}.wav"


def read_textgrid_tiers(textgrid_path: Path) -> Tuple[List[Tuple[float, float, str]], List[Tuple[float, float, str]]]:
    """
    Read word and phoneme tiers from M4Singer TextGrid file.
    
    M4Singer TextGrid structure:
    - item[1]: Word tier with Chinese characters and special tokens
    - item[2]: Phoneme tier with phoneme labels
    
    Args:
        textgrid_path: Path to the TextGrid file
    
    Returns:
        Tuple of (word_intervals, phoneme_intervals)
        Each interval is (start_time, end_time, text)
    """
    if not textgrid_path.exists():
        return [], []
    
    try:
        tg = TextGrid.fromFile(str(textgrid_path))
        
        word_intervals = []
        phoneme_intervals = []
        
        # M4Singer has 2 tiers: words (item[0]) and phonemes (item[1])
        if len(tg) >= 2:
            word_tier = tg[0]
            phoneme_tier = tg[1]
            
            for interval in word_tier:
                word_intervals.append((
                    interval.minTime,
                    interval.maxTime,
                    interval.mark
                ))
            
            for interval in phoneme_tier:
                phoneme_intervals.append((
                    interval.minTime,
                    interval.maxTime,
                    interval.mark
                ))
        
        return word_intervals, phoneme_intervals
        
    except Exception as e:
        print(f"|   Warning: Failed to read TextGrid {textgrid_path}: {e}")
        return [], []


def build_ph2words_from_intervals(
    ph_durs: List[float],
    word_intervals: List[Tuple[float, float, str]],
    phoneme_intervals: List[Tuple[float, float, str]],
    tolerance: float = 0.01
) -> List[int]:
    """
    Build ph2words mapping from word and phoneme intervals.
    
    Uses interval containment: a phoneme belongs to the word that contains it.
    The phoneme's midpoint is used to determine containment.
    
    Args:
        ph_durs: List of phoneme durations from meta.json
        word_intervals: List of (start, end, text) tuples from TextGrid word tier
        phoneme_intervals: List of (start, end, text) tuples from TextGrid phoneme tier
        tolerance: Time tolerance for interval matching
    
    Returns:
        List of word indices for each phoneme
    """
    if not word_intervals or not phoneme_intervals:
        # Fallback: assign each phoneme to a separate word
        return list(range(len(ph_durs)))
    
    ph2words = []
    
    # Calculate phoneme timestamps from durations
    # Align with TextGrid phonemes if possible
    ph_starts = []
    ph_ends = []
    
    # Use TextGrid phoneme intervals if they match
    if len(phoneme_intervals) == len(ph_durs):
        for start, end, _ in phoneme_intervals:
            ph_starts.append(start)
            ph_ends.append(end)
    else:
        # Calculate from durations
        current_time = 0.0
        if phoneme_intervals:
            current_time = phoneme_intervals[0][0]  # Start from first phoneme
        
        for dur in ph_durs:
            ph_starts.append(current_time)
            current_time += dur
            ph_ends.append(current_time)
    
    # Assign each phoneme to a word based on containment
    # Use word index as the mapping value
    word_idx = 0
    for ph_start, ph_end in zip(ph_starts, ph_ends):
        # Find which word contains this phoneme's midpoint
        ph_mid = (ph_start + ph_end) / 2
        
        assigned_word = -1
        for wi, (w_start, w_end, w_text) in enumerate(word_intervals):
            # Check if phoneme midpoint is within word interval
            if w_start - tolerance <= ph_mid <= w_end + tolerance:
                assigned_word = wi
                break
        
        if assigned_word == -1:
            # Phoneme not found in any word, use nearest
            min_dist = float('inf')
            for wi, (w_start, w_end, _) in enumerate(word_intervals):
                w_mid = (w_start + w_end) / 2
                dist = abs(ph_mid - w_mid)
                if dist < min_dist:
                    min_dist = dist
                    assigned_word = wi
        
        ph2words.append(assigned_word)
    
    return ph2words


def load_m4singer_samples(data_dir: Path, verbose: bool = False) -> List[Dict]:
    """
    Load samples from M4Singer dataset.
    
    M4Singer format:
    - meta.json: Central metadata file with all samples
    - Each sample has: phs (phonemes), notes (MIDI pitch), ph_dur, notes_dur, is_slur
    - No ph2words in metadata - need to build from TextGrid
    
    Args:
        data_dir: Directory containing meta.json and song directories
        verbose: Print verbose output
    
    Returns:
        List of sample dicts with merged pitch data
    """
    metadata_path = data_dir / 'meta.json'
    
    if not metadata_path.exists():
        print(f"| ERROR: meta.json not found in {data_dir}")
        return []
    
    print(f"| Loading M4Singer metadata from {metadata_path}...")
    
    with open(metadata_path, 'r', encoding='utf-8') as f:
        samples = json.load(f)
    
    print(f"| Loaded {len(samples)} samples from M4Singer metadata")
    
    processed_samples = []
    skipped = 0
    no_textgrid = 0
    
    for sample in tqdm(samples, desc="| Building ph2words"):
        # Check required fields
        if 'notes' not in sample or 'ph_dur' not in sample or 'phs' not in sample:
            skipped += 1
            continue
        
        # M4Singer field names
        ep_pitches = sample['notes']      # notes -> ep_pitches
        ph_durs = sample['ph_dur']        # ph_dur -> ph_durs
        phs = sample['phs']               # phoneme sequence
        
        # Validate lengths
        if not (len(ep_pitches) == len(ph_durs) == len(phs)):
            if verbose:
                print(f"|   Skipping {sample.get('item_name', 'unknown')}: length mismatch")
            skipped += 1
            continue
        
        item_name = sample.get('item_name', 'unknown')
        
        # Build ph2words from TextGrid
        directory_name, segment_id = parse_m4singer_item_name(item_name)
        textgrid_path = data_dir / directory_name / f"{segment_id}.TextGrid"
        
        word_intervals, phoneme_intervals = read_textgrid_tiers(textgrid_path)
        
        if not word_intervals:
            no_textgrid += 1
            # Fallback: each phoneme is its own word
            ph2words = list(range(len(ph_durs)))
            txt = phs.copy()  # Use phonemes as words
            word_dur = ph_durs.copy()  # Use phoneme durations as fallback
        else:
            ph2words = build_ph2words_from_intervals(ph_durs, word_intervals, phoneme_intervals)
            # Extract word sequence and durations from intervals
            txt = [w_text for _, _, w_text in word_intervals]
            word_dur = [round(w_end - w_start, 6) for w_start, w_end, _ in word_intervals]
        
        # Merge phoneme-level pitches to word-level
        merged_pitches, merged_durs, merged_pitch2word = merge_phoneme_pitches(
            ep_pitches, ph_durs, ph2words
        )
        
        processed_samples.append({
            'item_name': item_name,
            'pitch': merged_pitches,
            'pitch_dur': merged_durs,
            'pitch2word': merged_pitch2word,
            'txt': txt,
            'word_dur': word_dur,
            'original_sample': sample,  # Keep reference to original
        })
    
    if skipped > 0:
        print(f"| Skipped {skipped} samples due to missing/invalid fields")
    if no_textgrid > 0:
        print(f"| {no_textgrid} samples missing TextGrid files (using fallback)")
    
    return processed_samples


# ============================================================================
# Unified Sample Processing (Shared by GTSinger and M4Singer)
# ============================================================================

def process_samples(
    samples: List[Dict],
    data_dir: Path,
    output_dir: Optional[Path],
    song_name_extractor: callable,
    wav_fn_getter: callable,
    workers: int,
    verbose: bool
):
    """
    Unified processing function for GTSinger and M4Singer samples.
    
    Computes note tokens by:
    1. Estimating BPM per song from pitch durations
    2. Quantizing pitch durations to musical note tokens
    3. Writing output to label.json
    
    Args:
        samples: List of processed sample dicts with keys:
                 item_name, pitch, pitch_dur, pitch2word, txt, original_sample
        data_dir: Original data directory (for output path)
        output_dir: Output directory (None uses data_dir)
        song_name_extractor: Callable(item_name) -> song_name
        wav_fn_getter: Callable(sample) -> wav_fn path string
        workers: Number of parallel workers
        verbose: Print verbose output
    """
    from estimate_bpm import estimate_song_bpm
    from collections import defaultdict
    
    # ========== Step 1: Estimate BPM per song ==========
    print(f"| Estimating BPM for each song...")
    
    # Group durations by song name
    song_durations = defaultdict(list)
    
    for sample in samples:
        item_name = sample.get('item_name', '')
        durations = sample.get('pitch_dur', [])
        song_name = song_name_extractor(item_name)
        song_durations[song_name].extend(durations)
    
    # Estimate BPM for each song
    song_bpm_map = {}
    for song_name, durations in song_durations.items():
        if len(durations) == 0:
            song_bpm_map[song_name] = 120
            continue
        
        bpm, _ = estimate_song_bpm(durations, verbose=verbose)
        song_bpm_map[song_name] = bpm
    
    print(f"| Estimated BPM for {len(song_bpm_map)} songs")
    
    # ========== Step 2: Quantize durations to note tokens ==========
    output_records = []
    
    for sample in tqdm(samples, desc="| Processing"):
        pitches = sample['pitch']
        pitch_durs = sample['pitch_dur']
        
        # Get BPM for this sample's song
        song_name = song_name_extractor(sample['item_name'])
        bpm = song_bpm_map.get(song_name, 120)
        
        # Build quantization bins for this BPM
        beat_duration = 60.0 / bpm
        bin_edges, note_names = build_quantization_bins(beat_duration)
        
        # Quantize each pitch duration
        notes = []
        for pitch, dur in zip(pitches, pitch_durs):
            note_token = quantize_duration(dur, bin_edges, note_names)
            notes.append(note_token)
        
        # Get wav_fn using dataset-specific getter
        wav_fn = wav_fn_getter(sample)
        
        # Normalize word tokens: <SP> -> SP, <AP> -> AP
        normalized_words = [normalize_special_token(w) for w in sample['txt']]
        
        # Build output record with CloudMusic-compatible fields
        record = {
            'item_name': sample['item_name'],
            'word': normalized_words,
            'pitch': pitches,
            'pitch_dur': pitch_durs,
            'note': notes,
            'pitch2word': sample['pitch2word'],
            'word_dur': sample.get('word_dur', []),
            'bpm': bpm,
            'wav_fn': wav_fn,
        }
        
        output_records.append(record)
    
    # ========== Step 3: Write output to label.json ==========
    if output_dir:
        output_path = output_dir / 'label.json'
        output_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        output_path = data_dir / 'label.json'
    
    print(f"| Writing {len(output_records)} records to {output_path}...")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_records, f, ensure_ascii=False, indent=2)
    
    print(f"| Done! Output: {output_path}")


# ============================================================================
# Dataset-specific song name extractors and wav_fn getters
# ============================================================================

def gtsinger_song_name_extractor(item_name: str) -> str:
    """Extract song name from GTSinger item_name.
    
    Format: "Chinese#ZH-Alto-1#Breathy#SongName#Breathy_Group#0000"
    Song name is the 4th part (index 3).
    """
    parts = item_name.split('#')
    return parts[3] if len(parts) >= 4 else item_name


def gtsinger_wav_fn_getter(sample: Dict) -> str:
    """Get wav_fn from GTSinger sample."""
    return sample.get('wav_fn', '')


def m4singer_song_name_extractor(item_name: str) -> str:
    """Extract song name from M4Singer item_name.
    
    Format: "Alto-1#newboy#0000"
    Song name is the 2nd part (index 1).
    """
    parts = item_name.split('#')
    return parts[1] if len(parts) >= 2 else item_name


def m4singer_wav_fn_getter(sample: Dict) -> str:
    """Get wav_fn from M4Singer item_name."""
    return get_m4singer_wav_path(sample.get('item_name', ''))


def process_gtsinger_samples(
    samples: List[Dict],
    data_dir: Path,
    output_dir: Optional[Path],
    workers: int,
    verbose: bool
):
    """
    Process GTSinger samples and compute note tokens.
    
    Wrapper around unified process_samples with GTSinger-specific extractors.
    """
    process_samples(
        samples=samples,
        data_dir=data_dir,
        output_dir=output_dir,
        song_name_extractor=gtsinger_song_name_extractor,
        wav_fn_getter=gtsinger_wav_fn_getter,
        workers=workers,
        verbose=verbose
    )


def process_m4singer_samples(
    samples: List[Dict],
    data_dir: Path,
    output_dir: Optional[Path],
    workers: int,
    verbose: bool
):
    """
    Process M4Singer samples and compute note tokens.
    
    Wrapper around unified process_samples with M4Singer-specific extractors.
    """
    process_samples(
        samples=samples,
        data_dir=data_dir,
        output_dir=output_dir,
        song_name_extractor=m4singer_song_name_extractor,
        wav_fn_getter=m4singer_wav_fn_getter,
        workers=workers,
        verbose=verbose
    )


def process_segment(
    json_path: Path,
    textgrid_path: Path,
    bpm: float,
    output_dir: Optional[Path],
    note_tier: str,
    verbose: bool = False
) -> Tuple[bool, str]:
    """
    Process a single segment: quantize pitch durations and update files.
    
    Args:
        json_path: Path to segment JSON file
        textgrid_path: Path to segment TextGrid file
        bpm: BPM of the song
        output_dir: Output directory (None for in-place)
        note_tier: Name of the note tier to add
        verbose: Print verbose output
    
    Returns:
        (success, message)
    """
    try:
        # Load JSON data
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Check for required fields
        if 'pitch' not in data or 'pitch_dur' not in data:
            return False, f"Missing pitch or pitch_dur in {json_path}"
        
        pitches = data['pitch']
        pitch_durs = data['pitch_dur']
        
        if len(pitches) != len(pitch_durs):
            return False, f"Mismatched pitch ({len(pitches)}) and pitch_dur ({len(pitch_durs)}) lengths"
        
        # Calculate beat duration from BPM
        beat_duration = 60.0 / bpm
        
        # Build quantization bins
        bin_edges, note_names = build_quantization_bins(beat_duration)
        
        # Quantize each pitch duration
        notes = []
        for i, (pitch, dur) in enumerate(zip(pitches, pitch_durs)):
            note_token = quantize_duration(dur, bin_edges, note_names)
            notes.append(note_token)
        
        # Update JSON
        data['note'] = notes
        
        # Determine output paths
        if output_dir:
            rel_path = json_path.relative_to(json_path.parent.parent.parent)
            out_json_path = output_dir / rel_path
            out_textgrid_path = output_dir / textgrid_path.relative_to(textgrid_path.parent.parent.parent)
            out_json_path.parent.mkdir(parents=True, exist_ok=True)
        else:
            out_json_path = json_path
            out_textgrid_path = textgrid_path
        
        # Write updated JSON
        with open(out_json_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        # Update TextGrid if it exists
        if textgrid_path.exists():
            tg = TextGrid.fromFile(str(textgrid_path))
            
            # Find the pitch tier to get interval boundaries
            pitch_tier = None
            for tier in tg:
                if tier.name == 'pitch':
                    pitch_tier = tier
                    break
            
            if pitch_tier is None:
                return False, f"No 'pitch' tier found in {textgrid_path}"
            
            # Verify interval count matches
            if len(pitch_tier) != len(notes):
                return False, f"Mismatch: {len(pitch_tier)} intervals vs {len(notes)} notes"
            
            # Create new TextGrid to avoid modification issues
            new_tg = TextGrid(name=tg.name, minTime=tg.minTime, maxTime=tg.maxTime)
            
            # Copy existing tiers except note tier
            for tier in tg:
                if tier.name != note_tier:
                    new_tg.append(tier)
            
            # Create note tier with same intervals as pitch tier
            note_tier_obj = IntervalTier(name=note_tier, minTime=tg.minTime, maxTime=tg.maxTime)
            
            for i, interval in enumerate(pitch_tier):
                start = interval.minTime
                end = interval.maxTime
                
                # Ensure boundaries are within tier limits
                if i == 0:
                    start = tg.minTime
                if i == len(notes) - 1:
                    end = tg.maxTime
                
                if start < end:
                    note_tier_obj.add(start, end, notes[i])
            
            new_tg.append(note_tier_obj)
            
            # Write TextGrid
            if output_dir:
                out_textgrid_path.parent.mkdir(parents=True, exist_ok=True)
            new_tg.write(str(out_textgrid_path))
        
        return True, f"Processed {json_path.name}"
        
    except Exception as e:
        import traceback
        if verbose:
            traceback.print_exc()
        return False, f"Error processing {json_path}: {e}"


def scan_and_process(data_dir: str, output_dir: str, note_tier: str, workers: int, verbose: bool):
    """
    Scan dataset and process all segments.
    """
    data_path = Path(data_dir)
    output_path = Path(output_dir) if output_dir else None
    
    print(f"| Scanning {data_dir}...")
    
    # Find all song directories (containing metadata.json)
    song_dirs = []
    for item in data_path.iterdir():
        if item.is_dir() and (item / 'metadata.json').exists():
            song_dirs.append(item)
    
    print(f"| Found {len(song_dirs)} song directories with metadata.json")
    
    if not song_dirs:
        # Check if data_dir itself contains metadata.json
        if (data_path / 'metadata.json').exists():
            song_dirs = [data_path]
        else:
            print("| No song directories found. Looking for JSON files directly...")
            # Fallback: look for json files without requiring metadata
            json_files = list(data_path.rglob('*.json'))
            json_files = [f for f in json_files if f.name != 'metadata.json']
            print(f"| Found {len(json_files)} JSON files")
            if not json_files:
                print("| ERROR: No processable files found")
                return
    
    # Collect all segments to process
    tasks = []
    skipped_no_bpm = []
    
    for song_dir in song_dirs:
        metadata = load_metadata(song_dir)
        if metadata is None or 'bpm' not in metadata:
            skipped_no_bpm.append(song_dir)
            continue
        
        bpm = metadata['bpm']
        
        # Find all segment JSON files (excluding metadata.json)
        for json_file in song_dir.glob('*.json'):
            if json_file.name == 'metadata.json':
                continue
            
            textgrid_file = json_file.with_suffix('.TextGrid')
            
            tasks.append({
                'json_path': json_file,
                'textgrid_path': textgrid_file,
                'bpm': bpm,
                'output_dir': output_path,
                'note_tier': note_tier,
                'verbose': verbose,
            })
    
    if skipped_no_bpm:
        print(f"| WARNING: Skipped {len(skipped_no_bpm)} directories without BPM in metadata")
        if verbose:
            for d in skipped_no_bpm[:5]:
                print(f"|   - {d}")
            if len(skipped_no_bpm) > 5:
                print(f"|   ... and {len(skipped_no_bpm) - 5} more")
    
    print(f"| Processing {len(tasks)} segments...")
    
    # Process with thread pool
    success_count = 0
    error_count = 0
    errors = []
    
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                process_segment,
                t['json_path'],
                t['textgrid_path'],
                t['bpm'],
                t['output_dir'],
                t['note_tier'],
                t['verbose']
            ): t for t in tasks
        }
        
        for future in tqdm(as_completed(futures), total=len(futures), desc="| Processing"):
            success, msg = future.result()
            if success:
                success_count += 1
            else:
                error_count += 1
                errors.append(msg)
    
    print(f"\n| Done! Success: {success_count}, Errors: {error_count}")
    
    if errors and verbose:
        print("| Errors:")
        for e in errors[:10]:
            print(f"|   - {e}")
        if len(errors) > 10:
            print(f"|   ... and {len(errors) - 10} more")


def main():
    args = parse_args()
    
    print("=" * 60)
    print("Pseudo-Score Calculator")
    print("=" * 60)
    print(f"| Data directory: {args.data_dir}")
    print(f"| Output directory: {args.output_dir or '(in-place)'}")
    print(f"| Dataset type: {args.dataset_type}")
    print(f"| Note tier name: {args.note_tier}")
    print(f"| Workers: {args.workers}")
    print("=" * 60)
    
    # Print quantization info
    print("\n| Note duration mapping (relative to quarter note):")
    for name, coef in sorted(DUR_UNITS.items(), key=lambda x: x[1]):
        print(f"|   {name}: {coef:.4f}")
    print()
    
    if args.dataset_type == 'gtsinger':
        # GTSinger dataset: distributed per-word JSON files via metadata.json index
        data_path = Path(args.data_dir)
        output_path = Path(args.output_dir) if args.output_dir else None
        
        samples = load_gtsinger_samples(data_path, args.verbose, workers=args.workers)
        if samples:
            process_gtsinger_samples(
                samples,
                data_path,
                output_path,
                args.workers,
                args.verbose
            )
    elif args.dataset_type == 'm4singer':
        # M4Singer dataset: central meta.json with TextGrid files
        data_path = Path(args.data_dir)
        output_path = Path(args.output_dir) if args.output_dir else None
        
        samples = load_m4singer_samples(data_path, args.verbose)
        if samples:
            process_m4singer_samples(
                samples,
                data_path,
                output_path,
                args.workers,
                args.verbose
            )
    else:
        # CloudMusic dataset: distributed metadata per song directory
        scan_and_process(
            args.data_dir,
            args.output_dir,
            args.note_tier,
            args.workers,
            args.verbose
        )

if __name__ == '__main__':
    main()
