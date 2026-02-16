#!/usr/bin/env python3
"""
Batch process cloudmusic-sample to generate metadata_clean.json files.
- Removes: plLevel, lrc, yrc fields
- Adds: coarseLyric (sentence-level), fineLyric (word-level) from cleaned yrc
"""

import json
import re
import os
import sys
from pathlib import Path

def parse_yrc_line(line):
    """Parse a single yrc line and return structured data."""
    line = line.strip()
    if not line:
        return None

    # Handle JSON format (metadata like Lyricist/Composer)
    if line.startswith('{'):
        try:
            data = json.loads(line)
            start_time = data.get('t', 0)
            text_parts = [item.get('tx', '') for item in data.get('c', [])]
            return {
                'type': 'meta',
                'time': start_time,
                'duration': 0,
                'text': "".join(text_parts),
                'words': []
            }
        except json.JSONDecodeError:
            return None

    # Handle timing line format: [startTime, duration](wordStartTime, wordDuration, type)word...
    match = re.match(r'\[(\d+),(\d+)\](.*)', line)
    if match:
        line_start_time = int(match.group(1))
        line_duration = int(match.group(2))
        content = match.group(3)
        
        # Find all word-level timings: (startTime, duration, type)text
        word_pattern = r'\((\d+),(\d+),(\d+)\)([^\(\[]*)'
        words = re.findall(word_pattern, content)
        
        parsed_words = []
        full_text = ""
        for w_start, w_dur, w_type, w_text in words:
            parsed_words.append({
                'start': int(w_start),
                'duration': int(w_dur),
                'text': w_text
            })
            full_text += w_text
            
        return {
            'type': 'lyric',
            'time': line_start_time,
            'duration': line_duration,
            'text': full_text,
            'words': parsed_words
        }
    
    return None

def should_skip_line(text, song_title=None, artist_names=None):
    """Check if the line contains metadata/credits content that should be filtered out."""
    if not text:
        return True
    
    text = text.strip()
    
    # Check for exact match with Song Title
    if song_title and text.lower() == song_title.lower():
        return True
    
    # Check if Artist Name is contained in text (partial match)
    # This catches cases like "专辑-费玉清-绝代风华金曲" where artist name appears
    if artist_names:
        text_lower = text.lower()
        for artist in artist_names:
            if artist and artist.lower() in text_lower:
                return True
    
    # Check for Album/Track info pattern
    if re.match(r'^\d+[-.].+\d+[-.]', text):
        return True

    # Strict Colon Rule
    if ':' in text or '：' in text:
        return True

    # Keyword Rule
    keywords_strict = [
        r"作词", r"作曲", r"编曲", r"制作人", r"监制", r"统筹", r"策划", r"出品", r"发行",
        r"词曲", r"版权", r"演唱", r"和声", r"专辑",
        r"录音", r"混音", r"母带", r"后期",
        r"Lyricist", r"Composer", r"Arranger", r"Producer", 
        r"Mixing", r"Mastering", r"Recording"
    ]
    
    pattern = r"(" + "|".join(keywords_strict) + r")"
    if re.search(pattern, text, re.IGNORECASE):
        return True

    return False

def clean_text(text):
    """Remove content within parentheses and punctuation."""
    if not text:
        return text
    
    # Remove Chinese parentheses content: （...）
    text = re.sub(r'（[^）]*）', '', text)
    # Remove English parentheses content: (...)
    text = re.sub(r'\([^\)]*\)', '', text)
    # Remove all punctuation and whitespace
    text = re.sub(r'[\s.,;:!?\,\，\。\；\：\！\？\、\'\'\"\"\"\'\'\[\]\【\】\（\）()\-\—\…\~\～\·]', '', text)
    return text

def is_chinese_only(text):
    """Check if the text contains only Chinese characters after removing punctuation."""
    if not text:
        return False
    
    cleaned = re.sub(r'[\s.,;:!?\,\。\；\：\！\？\、\'\'\"\"\"\'\'\[\]\【\】\（\）()\-\—\…\~\～\·]', '', text)
    
    if not cleaned:
        return False
    
    for char in cleaned:
        if not ('\u4e00' <= char <= '\u9fff'):
            return False
    
    return True

def process_yrc(yrc_content, song_title, artist_names):
    """
    Process yrc content and return lyrics with both sentence and word level info.
    
    Returns: List of {start, duration, text, words: [{start, duration, text}]}
    """
    lyrics = []
    
    if not yrc_content:
        return lyrics
    
    lines = yrc_content.split('\n')
    for line in lines:
        parsed = parse_yrc_line(line)
        if not parsed or parsed['type'] != 'lyric':
            continue
        
        # Skip metadata lines
        if should_skip_line(parsed['text'], song_title, artist_names):
            continue
        
        # Clean text
        cleaned_text = clean_text(parsed['text'])
        if not cleaned_text:
            continue
        
        # Filter non-Chinese
        if not is_chinese_only(cleaned_text):
            continue
        
        # Filter duration < 2s or > 20s
        if parsed['duration'] < 2000 or parsed['duration'] > 20000:
            continue
        
        # Clean word texts - remove punctuation and whitespace
        cleaned_words = []
        for word in parsed['words']:
            word_text = re.sub(r'[\s.,;:!?\,\，\。\；\：\！\？\、\'\'\"\"\"\'\'\[\]\【\】\（\）()\-\—\…\~\～\·]', '', word['text'])
            if not word_text:
                continue
            cleaned_words.append({
                'start': word['start'],
                'duration': word['duration'],
                'text': word_text
            })
        
        if cleaned_words:
            lyrics.append({
                'start': parsed['time'],
                'duration': parsed['duration'],
                'text': cleaned_text,
                'words': cleaned_words
            })
    
    return lyrics

def process_single_file(metadata_path, output_path):
    """Process a single metadata.json file and write to output_path."""
    try:
        with open(metadata_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        print(f"Error reading {metadata_path}: {e}")
        return False
    
    # Extract metadata for filtering
    song_title = data.get('name', '').strip()
    artists = data.get('artists', [])
    artist_names = [a.get('name', '').strip() for a in artists if a.get('name')]
    
    # Process yrc
    yrc_content = data.get('yrc', '')
    lyrics = process_yrc(yrc_content, song_title, artist_names)
    
    # Create clean data
    clean_data = {}
    for key, value in data.items():
        # Skip fields to remove
        if key in ('plLevel', 'lrc', 'yrc'):
            continue
        clean_data[key] = value
    
    # Add new field
    clean_data['lyric'] = lyrics
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Write metadata.json to output path
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(clean_data, f, ensure_ascii=False, indent=2)
        return True
    except Exception as e:
        print(f"Error writing {output_path}: {e}")
        return False

import argparse

def batch_process(input_dir, output_dir=None):
    """Batch process all songs in the input directory."""
    if not os.path.exists(input_dir):
        print(f"Error: Directory not found: {input_dir}")
        return
    
    # Use specified output_dir or create one with -clean suffix
    if output_dir is None:
        output_base_dir = input_dir.rstrip('/') + "-clean"
    else:
        output_base_dir = output_dir

    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_base_dir}")
    
    folders = [f for f in os.listdir(input_dir) if os.path.isdir(os.path.join(input_dir, f))]
    total = len(folders)
    success = 0
    skipped = 0
    failed = 0
    
    print(f"Processing {total} folders in {input_dir}...")
    
    for i, folder in enumerate(folders, 1):
        metadata_path = os.path.join(input_dir, folder, "metadata.json")
        
        if not os.path.exists(metadata_path):
            skipped += 1
            continue
        
        # Output path: output_base_dir/folder/metadata.json
        output_path = os.path.join(output_base_dir, folder, "metadata.json")
        
        if process_single_file(metadata_path, output_path):
            success += 1
        else:
            failed += 1
        
        # Progress update every 100 files
        if i % 100 == 0:
            print(f"Progress: {i}/{total} ({success} success, {skipped} skipped, {failed} failed)")
    
    print(f"\nComplete! {success} success, {skipped} skipped (no metadata.json), {failed} failed")
    print(f"Output written to: {output_base_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch process cloudmusic metadata to generate clean metadata.")
    parser.add_argument("--input_dir", "-i", type=str, default="cloudmusic-sample", help="Input directory containing song folders")
    parser.add_argument("--output_dir", "-o", type=str, help="Output directory (default: input_dir-clean)")
    
    args = parser.parse_args()
    
    batch_process(args.input_dir, args.output_dir)
