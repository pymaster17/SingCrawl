import json
import pathlib
from multiprocessing import Pool, cpu_count

import numpy as np
import textgrid
from tqdm import tqdm


def _write_textgrid_worker(args):
    """Worker function for parallel TextGrid writing."""
    wav_path, ph_seq, ph_intervals, word_seq, word_intervals = args
    
    tg = textgrid.TextGrid()
    word_tier = textgrid.IntervalTier(name="word")
    ph_tier = textgrid.IntervalTier(name="ph")

    for word, (start, end) in zip(word_seq, word_intervals):
        word_tier.add(start, end, word)

    for ph, (start, end) in zip(ph_seq, ph_intervals):
        ph_tier.add(minTime=float(start), maxTime=end, mark=ph)

    tg.append(word_tier)
    tg.append(ph_tier)

    label_path = wav_path.with_suffix(".TextGrid")
    tg.write(label_path)
    return True


def _write_json_worker(args):
    """Worker function for parallel JSON writing."""
    wav_path, ph_seq, ph_intervals, word_seq, word_intervals, ph2words = args
    
    # Calculate durations from intervals
    ph_durs = [round(float(end - start), 5) for start, end in ph_intervals]
    word_durs = [round(float(end - start), 5) for start, end in word_intervals]
    
    result = {
        "item_name": wav_path.stem,
        "word": list(word_seq),
        "ph": list(ph_seq),
        "ph_dur": ph_durs,
        "word_dur": word_durs,
        "ph2word": ph2words,
    }

    json_path = wav_path.with_suffix(".json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    return True


class Exporter:
    def __init__(self, predictions, log, num_workers=None):
        self.predictions = predictions
        self.log = log
        self.confidence_output_path = None
        # Default to cpu_count or 8, whichever is smaller
        self.num_workers = num_workers or min(cpu_count(), 8)

    def set_confidence_output_path(self, path):
        """Set the output path for confidence JSONL file."""
        self.confidence_output_path = pathlib.Path(path)

    def save_textgrids(self):
        print(f"Saving TextGrids using {self.num_workers} workers...")

        # Prepare arguments for parallel processing
        args_list = []
        for (
                wav_path,
                wav_length,
                confidence,
                ph_seq,
                ph_intervals,
                word_seq,
                word_intervals,
                ph2words,
        ) in self.predictions:
            args_list.append((wav_path, ph_seq, ph_intervals, word_seq, word_intervals))
        
        # Use multiprocessing pool for parallel writing
        with Pool(self.num_workers) as pool:
            list(tqdm(
                pool.imap_unordered(_write_textgrid_worker, args_list, chunksize=100),
                total=len(args_list),
                desc="Writing TextGrids",
                miniters=100,
            ))
        
        print(f"Saved {len(args_list)} TextGrid files.")

    def save_json(self):
        """Save alignment results as JSON files.
        
        Output format follows GTSinger metadata style:
        {
            "item_name": "audio_filename",
            "word": ["word1", "word2", ...],
            "ph": ["ph1", "ph2", ...],
            "ph_dur": [0.1, 0.2, ...],
            "word_dur": [0.3, 0.2, ...],
            "ph2word": [0, 0, 1, 2, 2, ...]
        }
        """
        print(f"Saving JSON files using {self.num_workers} workers...")

        # Prepare arguments for parallel processing
        args_list = []
        for (
                wav_path,
                wav_length,
                confidence,
                ph_seq,
                ph_intervals,
                word_seq,
                word_intervals,
                ph2words,
        ) in self.predictions:
            args_list.append((wav_path, ph_seq, ph_intervals, word_seq, word_intervals, ph2words))
        
        # Use multiprocessing pool for parallel writing
        with Pool(self.num_workers) as pool:
            list(tqdm(
                pool.imap_unordered(_write_json_worker, args_list, chunksize=100),
                total=len(args_list),
                desc="Writing JSONs",
                miniters=100,
            ))
        
        print(f"Saved {len(args_list)} JSON files.")

    def save_confidence_fn(self):
        """Save confidence scores to JSONL file distributed in each song folder.
        
        Format: {"path": "/path/to/audio.wav", "confidence": 0.95}
        One JSON file per folder (song).
        """
        print("Saving confidence to distributed JSONL files...")
        
        # Group by folder
        folder_to_records = {} # type: dict[pathlib.Path, list]
        
        for (
                wav_path,
                wav_length,
                confidence,
                ph_seq,
                ph_intervals,
                word_seq,
                word_intervals,
                ph2words,
        ) in self.predictions:
            folder = wav_path.parent
            if folder not in folder_to_records:
                folder_to_records[folder] = []
            
            record = {
                "filename": wav_path.name,
                "confidence": float(confidence)
            }
            folder_to_records[folder].append(record)
            
        # Write to files
        count = 0
        for folder, records in folder_to_records.items():
            output_path = folder / "confidence.jsonl"
            
            with open(output_path, "w", encoding="utf-8") as f:
                for record in records:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
            
        print(f"Confidence saved to {count} folders.")

    def export(self, out_formats):
        if "textgrid" in out_formats or "praat" in out_formats:
            self.save_textgrids()
        
        if "json" in out_formats:
            self.save_json()

        if "confidence" in out_formats:
            self.save_confidence_fn()

        if self.log:
            print("error:")
            for line in self.log:
                print(line)
