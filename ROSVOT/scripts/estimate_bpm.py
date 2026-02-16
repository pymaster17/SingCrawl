#!/usr/bin/env python3
"""
Automatic BPM Estimation Module

This module estimates the BPM (tempo) of a song from note durations using
an EM-like iterative optimization algorithm.

Algorithm:
1. Peak Detection: Find the mode of the duration distribution (histogram peak)
   to initialize the beat length T.
2. Iterative Refinement:
   - E-step: Assign each duration to the nearest standard note multiplier k.
   - M-step: Update T using least squares: T = sum(d*k) / sum(k^2).
3. Range Normalization: Scale BPM to a typical singing range (60-190).

Usage:
    from estimate_bpm import estimate_song_bpm
    bpm = estimate_song_bpm(durations)
"""

import numpy as np
from typing import List, Tuple, Optional
from collections import defaultdict


# Standard note multipliers relative to quarter note (1.0)
STANDARD_NOTE_MULTIPLIERS = np.array([
    0.125,   # 1/32 note
    0.1875,  # dotted 1/32 note
    0.25,    # 1/16 note
    0.375,   # dotted 1/16 note
    0.5,     # 1/8 note
    0.75,    # dotted 1/8 note
    1.0,     # 1/4 note (quarter note)
    1.5,     # dotted 1/4 note
    2.0,     # 1/2 note
    3.0,     # dotted 1/2 note
    4.0,     # whole note
    6.0,     # dotted whole note
])


def find_histogram_peak(
    durations: np.ndarray,
    bin_width: float = 0.03,
    min_dur: float = 0.05,
    max_dur: float = 3.0
) -> float:
    """
    Find the peak (mode) of the duration distribution using a histogram.
    
    Args:
        durations: Array of note durations in seconds.
        bin_width: Width of histogram bins in seconds.
        min_dur: Minimum duration to consider.
        max_dur: Maximum duration to consider.
    
    Returns:
        The center of the bin with the highest count (mode duration).
    """
    # Filter durations to a reasonable range
    filtered = durations[(durations >= min_dur) & (durations <= max_dur)]
    
    if len(filtered) == 0:
        # Fallback: use median of all positive durations
        positive = durations[durations > 0]
        return float(np.median(positive)) if len(positive) > 0 else 0.5
    
    # Create histogram
    n_bins = max(10, int((max_dur - min_dur) / bin_width))
    counts, bin_edges = np.histogram(filtered, bins=n_bins, range=(min_dur, max_dur))
    
    # Find the bin with maximum count
    peak_idx = np.argmax(counts)
    
    # Return the center of the peak bin
    peak_center = (bin_edges[peak_idx] + bin_edges[peak_idx + 1]) / 2
    
    return float(peak_center)


def assign_note_multipliers(
    durations: np.ndarray,
    beat_duration: float
) -> np.ndarray:
    """
    Assign each duration to the nearest standard note multiplier.
    
    Args:
        durations: Array of note durations in seconds.
        beat_duration: Current estimate of quarter note duration (T).
    
    Returns:
        Array of assigned note multipliers (k values).
    """
    # Normalize durations to beats
    normalized = durations / beat_duration
    
    # Find nearest standard multiplier for each
    # Use broadcasting to compute distances to all multipliers
    distances = np.abs(normalized[:, np.newaxis] - STANDARD_NOTE_MULTIPLIERS[np.newaxis, :])
    best_indices = np.argmin(distances, axis=1)
    
    return STANDARD_NOTE_MULTIPLIERS[best_indices]


def update_beat_duration(
    durations: np.ndarray,
    multipliers: np.ndarray
) -> float:
    """
    Update beat duration using least squares optimization.
    
    Minimizes: sum((d - k*T)^2)
    Solution: T = sum(d*k) / sum(k^2)
    
    Args:
        durations: Array of note durations in seconds.
        multipliers: Array of assigned note multipliers.
    
    Returns:
        Optimal beat duration T.
    """
    numerator = np.sum(durations * multipliers)
    denominator = np.sum(multipliers ** 2)
    
    if denominator == 0:
        return 0.5  # Fallback
    
    return numerator / denominator


def calculate_quantization_error(
    durations: np.ndarray,
    beat_duration: float
) -> float:
    """
    Calculate the total squared quantization error for a given beat duration.
    
    Error = sum((d - k*T)^2)
    
    Args:
        durations: Array of note durations in seconds.
        beat_duration: Beat duration T.
    
    Returns:
        Total squared error.
    """
    multipliers = assign_note_multipliers(durations, beat_duration)
    quantized_durations = multipliers * beat_duration
    squared_errors = (durations - quantized_durations) ** 2
    return np.sum(squared_errors)


def normalize_bpm_range(
    bpm: float,
    min_bpm: float = 60.0,
    max_bpm: float = 190.0
) -> float:
    """
    Normalize BPM to a typical singing range by doubling or halving.
    
    Args:
        bpm: Raw BPM value.
        min_bpm: Minimum acceptable BPM.
        max_bpm: Maximum acceptable BPM.
    
    Returns:
        Adjusted BPM within the acceptable range.
    """
    while bpm < min_bpm and bpm > 0:
        bpm *= 2
    while bpm > max_bpm:
        bpm /= 2
    
    return bpm


def estimate_song_bpm(
    durations: List[float],
    max_iterations: int = 10,
    convergence_threshold: float = 0.001,
    min_bpm: float = 60.0,
    max_bpm: float = 190.0,
    verbose: bool = False
) -> Tuple[float, dict]:
    """
    Estimate the BPM of a song from note durations.
    
    Uses an EM-like algorithm:
    1. Initialize T from histogram peak
    2. Iterate: assign multipliers (E-step), update T (M-step)
    3. Normalize to singing BPM range
    
    Args:
        durations: List of note durations in seconds.
        max_iterations: Maximum number of EM iterations.
        convergence_threshold: Stop when T changes less than this.
        min_bpm: Minimum acceptable BPM.
        max_bpm: Maximum acceptable BPM.
        verbose: Print debug information.
    
    Returns:
        Tuple of (estimated_bpm, info_dict).
        info_dict contains:
        - 'iterations': Number of iterations performed
        - 'initial_T': Initial beat duration estimate
        - 'final_T': Final beat duration
        - 'converged': Whether the algorithm converged
    """
    # Convert to numpy array and filter
    durs = np.array(durations, dtype=np.float64)
    durs = durs[durs > 0]  # Remove zero/negative durations
    
    if len(durs) == 0:
        return 120.0, {'error': 'No valid durations'}
    
    # Step 1: Initialize T from histogram peak (Mode Duration)
    T_mode = find_histogram_peak(durs)
    
    # We test 3 hypotheses for the initial beat duration:
    # 1. Mode is a Quarter Note (1 beat) -> T_init = T_mode
    # 2. Mode is an Eighth Note (0.5 beat) -> T_init = T_mode * 2
    # 3. Mode is a Half Note (2 beats) -> T_init = T_mode / 2
    
    hypotheses = [
        {'name': 'Mode=1/4', 'T_init': T_mode},
        {'name': 'Mode=1/8', 'T_init': T_mode * 2},
        {'name': 'Mode=1/2', 'T_init': T_mode / 2},
    ]
    
    best_result = None
    min_error = float('inf')
    
    if verbose:
        print(f"| BPM Estimation: Mode Duration = {T_mode:.4f}s")
    
    # Test each hypothesis
    for h in hypotheses:
        T = h['T_init']
        initial_T = T
        
        # Iterative refinement
        converged = False
        iterations = 0
        
        for i in range(max_iterations):
            # E-step
            multipliers = assign_note_multipliers(durs, T)
            # M-step
            T_new = update_beat_duration(durs, multipliers)
            
            delta = abs(T_new - T)
            if delta < convergence_threshold:
                converged = True
                T = T_new
                iterations = i + 1
                break
            
            T = T_new
            iterations = i + 1
            
        # Calculate final quantization error
        error = calculate_quantization_error(durs, T)
        
        if verbose:
            bpm_val = 60.0/T if T > 0 else 0
            print(f"|   Hypothesis {h['name']}: T_init={h['T_init']:.4f}s -> T_final={T:.4f}s (BPM={bpm_val:.1f}), Error={error:.4f}")
            
        if error < min_error:
            min_error = error
            best_result = {
                'T': T,
                'initial_T': initial_T,
                'iterations': iterations,
                'converged': converged,
                'hypothesis': h['name']
            }
    
    # Use best result
    T = best_result['T']
    
    # Step 3: Convert to BPM and normalize range
    raw_bpm = 60.0 / T if T > 0 else 120.0
    final_bpm = int(round(normalize_bpm_range(raw_bpm, min_bpm, max_bpm)))
    
    if verbose:
        print(f"| Selected: {best_result['hypothesis']}, T={T:.4f}s, Raw BPM={raw_bpm:.1f}, Final BPM={final_bpm:.1f}")
    
    info = {
        'iterations': best_result['iterations'],
        'initial_T': best_result['initial_T'],
        'final_T': T,
        'raw_bpm': raw_bpm,
        'converged': best_result['converged'],
        'hypothesis': best_result['hypothesis'],
        'error': min_error
    }
    
    return final_bpm, info


def estimate_bpm_for_songs(
    samples: List[dict],
    song_name_key: str = 'item_name',
    duration_key: str = 'pitch_dur',
    verbose: bool = False
) -> dict:
    """
    Estimate BPM for each song in a list of samples.
    
    Groups samples by song name and estimates BPM for each group.
    
    Args:
        samples: List of sample dicts containing durations.
        song_name_key: Key in sample dict for item name (used to extract song name).
        duration_key: Key in sample dict for duration list.
        verbose: Print debug information.
    
    Returns:
        Dictionary mapping song_name -> estimated_bpm.
    """
    # Group samples by song name
    song_durations = defaultdict(list)
    
    for sample in samples:
        item_name = sample.get(song_name_key, '')
        durations = sample.get(duration_key, [])
        
        # Parse song name from item_name
        # Format: "Chinese#ZH-Alto-1#Breathy#不再见#Breathy_Group#0000"
        # Song name is the 4th part
        parts = item_name.split('#')
        if len(parts) >= 4:
            song_name = parts[3]
        else:
            song_name = item_name  # Fallback
        
        # Accumulate durations for this song
        song_durations[song_name].extend(durations)
    
    if verbose:
        print(f"| Found {len(song_durations)} unique songs")
    
    # Estimate BPM for each song
    song_bpm = {}
    
    for song_name, durations in song_durations.items():
        if len(durations) == 0:
            song_bpm[song_name] = 120.0  # Default
            continue
        
        bpm, info = estimate_song_bpm(durations, verbose=verbose)
        song_bpm[song_name] = bpm
        
        if verbose:
            print(f"|   Song '{song_name}': {len(durations)} notes -> BPM = {bpm:.1f}")
    
    return song_bpm


# ============================================================================
# Standalone CLI for testing
# ============================================================================

def main():
    """CLI entry point for testing BPM estimation."""
    import argparse
    import json
    
    parser = argparse.ArgumentParser(description='Estimate BPM from note durations')
    parser.add_argument('--metadata', type=str, required=True,
                        help='Path to metadata.json file')
    parser.add_argument('-v', '--verbose', action='store_true',
                        help='Print verbose output')
    parser.add_argument('--output', type=str, default='',
                        help='Output file for song BPM mapping (JSON)')
    args = parser.parse_args()
    
    # Load metadata
    print(f"| Loading metadata from {args.metadata}...")
    with open(args.metadata, 'r', encoding='utf-8') as f:
        samples = json.load(f)
    
    print(f"| Loaded {len(samples)} samples")
    
    # Process samples to get pitch_dur
    from compute_notes import merge_phoneme_pitches
    
    processed = []
    for sample in samples:
        if 'ep_pitches' not in sample or 'ph_durs' not in sample or 'ph2words' not in sample:
            continue
        
        _, merged_durs, _ = merge_phoneme_pitches(
            sample['ep_pitches'], sample['ph_durs'], sample['ph2words']
        )
        
        processed.append({
            'item_name': sample.get('item_name', 'unknown'),
            'pitch_dur': merged_durs,
        })
    
    print(f"| Processed {len(processed)} samples")
    
    # Estimate BPM
    song_bpm = estimate_bpm_for_songs(processed, verbose=args.verbose)
    
    print(f"\n{'='*60}")
    print("Estimated BPM per song:")
    print('='*60)
    for song, bpm in sorted(song_bpm.items()):
        print(f"| {song}: {bpm:.1f} BPM")
    
    # Save output if specified
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(song_bpm, f, ensure_ascii=False, indent=2)
        print(f"\n| Saved to {args.output}")


if __name__ == '__main__':
    main()
