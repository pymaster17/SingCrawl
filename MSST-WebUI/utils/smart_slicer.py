import numpy as np
import librosa
import soundfile as sf
import os
import parselmouth

def get_rms(y, frame_length=2048, hop_length=512):
    """
    Calculate RMS envelope of the audio.
    Based on librosa.feature.rms logic/audio-slicer implementation.
    """
    # Use librosa's optimized calculation
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)
    return rms[0]

def time_to_frame(time_ms, sr, hop_length):
    return int(time_ms * sr / 1000 / hop_length)

def frame_to_time(frame_idx, sr, hop_length):
    return frame_idx * hop_length * 1000 / sr

def extract_voiced_segments(y_mono, sr, jump_threshold=0.05):
    """
    Pre-compute continuous voiced segments from audio using Parselmouth.
    
    A segment breaks when:
    - F0 becomes unvoiced (0 or NaN)
    - F0 jumps by more than jump_threshold (e.g., 0.05 for 5%)
    
    Args:
        y_mono: Mono audio signal
        sr: Sample rate
        jump_threshold: Maximum allowed relative pitch change between adjacent frames
    
    Returns:
        List of (start_time_sec, end_time_sec) tuples, sorted by start time
    """
    try:
        snd = parselmouth.Sound(y_mono, sr)
        pitch = snd.to_pitch()
        
        # Extract all F0 values and times
        pitch_times = pitch.xs()  # Time points for each frame
        pitch_values = pitch.selected_array['frequency']  # F0 values (0 for unvoiced)
        
        voiced_segments = []
        in_segment = False
        segment_start = 0
        last_valid_f0 = 0
        last_valid_time = 0
        
        for t, f0 in zip(pitch_times, pitch_values):
            is_voiced = f0 > 0 and not np.isnan(f0)
            
            if not in_segment:
                # Looking for segment start
                if is_voiced:
                    in_segment = True
                    segment_start = t
                    last_valid_f0 = f0
                    last_valid_time = t
            else:
                # In a segment, check for break conditions
                should_break = False
                
                if not is_voiced:
                    should_break = True
                elif last_valid_f0 > 0 and abs(f0 - last_valid_f0) / last_valid_f0 > jump_threshold:
                    # Pitch jump detected
                    should_break = True
                
                if should_break:
                    # End current segment
                    voiced_segments.append((segment_start, last_valid_time))
                    in_segment = False
                    # If current frame is voiced (jump case), start new segment
                    if is_voiced:
                        in_segment = True
                        segment_start = t
                        last_valid_f0 = f0
                        last_valid_time = t
                else:
                    # Continue segment
                    last_valid_f0 = f0
                    last_valid_time = t
        
        # Close last segment if still open
        if in_segment:
            voiced_segments.append((segment_start, last_valid_time))
        
        return voiced_segments
        
    except Exception as e:
        print(f"Warning: Failed to calculate pitch (F0): {e}. Fallback to RMS only.")
        return []

def find_segment_for_time(voiced_segments, t_sec):
    """
    Binary search for the voiced segment that contains time t_sec.
    
    Args:
        voiced_segments: Sorted list of (start, end) tuples
        t_sec: Query time in seconds
    
    Returns:
        (start, end) tuple if found, None otherwise
    """
    if not voiced_segments:
        return None
    
    lo, hi = 0, len(voiced_segments) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        seg_start, seg_end = voiced_segments[mid]
        if t_sec < seg_start:
            hi = mid - 1
        elif t_sec > seg_end:
            lo = mid + 1
        else:
            # t_sec is within this segment
            return voiced_segments[mid]
    return None

def refine_boundaries(audio, sr, lyrics, threshold_db=-40, margin_ms=500, hop_length=512, min_len_ms=100, debug=False, min_duration_ms=None, max_duration_ms=None):
    """
    Refine lyric timestamps by trimming trailing silence and extending vowel tails.
    
    Strategy:
    1. RMS-based: Find where audio becomes silent within the timestamp window
    2. F0-based: If the cutoff point falls within a continuous voiced segment, 
       extend to the end of that segment (vowel not finished yet)
    
    Args:
        audio: numpy array (samples,) or (channels, samples)
        sr: sampling rate
        lyrics: list of dict {'start': ms, 'duration': ms, ...}
        threshold_db: dB threshold for silence (default -40)
        margin_ms: (Unused in this simplified version, kept for compatibility)
        hop_length: FFT hop length
        min_len_ms: Minimum slice length in ms
        debug: If True, return (slices, debug_logs) tuple with boundary adjustment logs
        min_duration_ms: If set, slices shorter than this will be excluded (in ms)
        max_duration_ms: If set, slices longer than this will be excluded (in ms)
    
    Returns:
        If debug=False: List of dicts with start_sample, end_sample, text, orig_start_ms
        If debug=True: (slices, debug_logs) tuple where debug_logs is a list of log strings
    """
    
    # Ensure audio is mono for analysis
    if len(audio.shape) > 1:
        y_mono = librosa.to_mono(audio.T if audio.shape[0] > audio.shape[1] else audio)
    else:
        y_mono = audio
        
    # Calculate RMS
    rms = get_rms(y=y_mono, hop_length=hop_length)
    rms_db = librosa.amplitude_to_db(rms, ref=np.max)
    
    threshold_val = threshold_db
    total_frames = len(rms_db)
    
    refined_slices = []
    debug_logs = []  # Collect debug messages
    
    # Release padding (time to keep after sound ends)
    silence_pad_frames = 0
    
    # Pre-compute voiced segments once for the entire audio
    voiced_segments = extract_voiced_segments(y_mono, sr)

    for i, line in enumerate(lyrics):
        orig_start_ms = line.get('start', 0)
        duration_ms = line.get('duration', 0)
        text = line.get('text', '')
        
        if duration_ms <= 0:
            continue
            
        orig_end_ms = orig_start_ms + duration_ms
        
        # We trust the START.
        start_frame = time_to_frame(orig_start_ms, sr, hop_length)
        
        # Start of NEXT line (if exists) serves as the absolute hard limit
        if i < len(lyrics) - 1:
            next_start_ms = lyrics[i+1]['start']
            # Give a tiny safety margin (e.g., 50ms) before next line starts
            absolute_limit_frame = time_to_frame(next_start_ms - 50, sr, hop_length)
        else:
            absolute_limit_frame = total_frames
            
        # Ensure start is valid
        if start_frame >= absolute_limit_frame:
            continue

        # Logic for initial END based on timestamp
        end_frame_limit = time_to_frame(orig_end_ms, sr, hop_length)
        end_frame_limit = min(total_frames, end_frame_limit)
        
        # --- RMS Logic ---
        # Look at RMS strictly within the original segment
        search_end_frame = min(absolute_limit_frame, end_frame_limit)
        
        if search_end_frame <= start_frame:
             refined_slices.append({
                'start_sample': int(start_frame * hop_length),
                'end_sample': int(end_frame_limit * hop_length),
                'text': text,
                'orig_start_ms': orig_start_ms,
                'lyric_index': i,  # 保留原始歌词索引
            })
             continue

        segment_rms = rms_db[start_frame:search_end_frame]
        non_silent_indices = np.where(segment_rms > threshold_val)[0]
        
        # --- RMS Logic for START (trim leading silence) ---
        if len(non_silent_indices) == 0:
            # Entire segment is silent, keep original boundaries
            rms_based_start_frame = start_frame
            rms_based_end_frame = end_frame_limit
        else:
            # Find first non-silent frame for start
            first_sound_local_idx = non_silent_indices[0]
            rms_based_start_frame = start_frame + first_sound_local_idx
            
            # Find last non-silent frame for end
            last_sound_local_idx = non_silent_indices[-1]
            # +1 converts array index to frame boundary
            rms_based_end_frame = start_frame + last_sound_local_idx + 1 + silence_pad_frames
        
        # Apply start trimming (only move forward, never backward)
        proposal_start_frame = max(rms_based_start_frame, start_frame)
        
        # Debug: print if RMS trimmed leading silence
        if debug and proposal_start_frame > start_frame:
            orig_time = frame_to_time(start_frame, sr, hop_length)
            new_time = frame_to_time(proposal_start_frame, sr, hop_length)
            debug_logs.append(f"[RMS Lead Trim] '{text}': {int(orig_time)}ms -> {int(new_time)}ms (+{int(new_time - orig_time)}ms)")
        
        # --- RMS Logic for END (trim trailing silence) ---
        # Initial proposal: respect timestamp
        proposal_end_frame = min(rms_based_end_frame, end_frame_limit)
        
        # Debug: print if RMS shortened the segment
        if debug and proposal_end_frame < end_frame_limit:
            orig_time = frame_to_time(end_frame_limit, sr, hop_length)
            new_time = frame_to_time(proposal_end_frame, sr, hop_length)
            debug_logs.append(f"[RMS Trim] '{text}': {int(orig_time)}ms -> {int(new_time)}ms (-{int(orig_time - new_time)}ms)")
        
        # --- F0 Extension Strategy (O(log n) lookup) ---
        # Trigger if RMS indicates sound fills the entire segment up to timestamp
        if proposal_end_frame == end_frame_limit and voiced_segments:
            proposal_end_time_sec = frame_to_time(proposal_end_frame, sr, hop_length) / 1000.0
            
            # Check if proposal time (or slightly before) falls within a voiced segment
            segment = None
            for offset_ms in [0, 20, 50, 80, 100]:
                check_time = proposal_end_time_sec - offset_ms / 1000.0
                if check_time < 0:
                    continue
                segment = find_segment_for_time(voiced_segments, check_time)
                if segment is not None:
                    break
            
            if segment is not None:
                seg_start, seg_end = segment
                f0_end_frame = time_to_frame(seg_end * 1000, sr, hop_length)
                
                # If voiced segment extends beyond proposal, use segment's end
                if f0_end_frame > proposal_end_frame:
                    # Add 50ms padding after voiced segment ends
                    new_end = f0_end_frame + time_to_frame(50, sr, hop_length)
                    
                    if debug:
                        old_time = frame_to_time(proposal_end_frame, sr, hop_length)
                        new_time = frame_to_time(new_end, sr, hop_length)
                        debug_logs.append(f"[F0 Extend] '{text}': {int(old_time)}ms -> {int(new_time)}ms (+{int(new_time - old_time)}ms)")
                    
                    proposal_end_frame = new_end
        
        # Final clamping to safe limits
        final_end_frame = min(proposal_end_frame, absolute_limit_frame)
        final_start_frame = proposal_start_frame
            
        # Ensure minimum length
        min_len_frames = time_to_frame(min_len_ms, sr, hop_length)
        final_end_frame = max(final_end_frame, final_start_frame + min_len_frames)
        
        # Calculate duration and apply filtering
        start_sample = int(final_start_frame * hop_length)
        end_sample = int(final_end_frame * hop_length)
        duration_ms = (end_sample - start_sample) * 1000 / sr
        
        # Skip if duration is outside the allowed range
        if min_duration_ms is not None and duration_ms < min_duration_ms:
            if debug:
                debug_logs.append(f"[Skip] '{text}': duration {duration_ms:.0f}ms < min {min_duration_ms}ms")
            continue
        if max_duration_ms is not None and duration_ms > max_duration_ms:
            if debug:
                debug_logs.append(f"[Skip] '{text}': duration {duration_ms:.0f}ms > max {max_duration_ms}ms")
            continue
        
        refined_slices.append({
            'start_sample': start_sample,
            'end_sample': end_sample,
            'text': text,
            'orig_start_ms': orig_start_ms,
            'lyric_index': i,  # 保留原始歌词索引
        })
    
    if debug:
        return refined_slices, debug_logs
    return refined_slices
