MIN_SP_LENGTH = 0.1
SP_MERGE_LENGTH = 0.3


def add_SP_with_mapping(word_seq, word_intervals, ph_seq, ph_intervals, ph2words, wav_length):
    """Add SP (silence) segments to word and phone sequences.
    
    When SP is inserted, it's treated as both a new word and a new phone,
    with a one-to-one mapping in ph2words.
    
    Returns:
        Updated (word_seq, word_intervals, ph_seq, ph_intervals, ph2words, sp_count)
    """
    # Process words first to get new word indices
    word_seq_res = []
    word_intervals_res = []
    old_to_new_word_idx = {}  # Map old word index -> new word index
    sp_word_indices = []  # Track indices where SP words are inserted
    
    if len(word_seq) == 0:
        word_seq_res.append("SP")
        word_intervals_res.append([0, wav_length])
        sp_word_indices.append(0)
    else:
        new_idx = 0
        if word_intervals[0, 0] > 0:
            word_seq_res.append("SP")
            word_intervals_res.append([0, word_intervals[0, 0]])
            sp_word_indices.append(new_idx)
            new_idx += 1
            
        for old_idx, (word, (start, end)) in enumerate(zip(word_seq, word_intervals)):
            if len(word_intervals_res) > 0 and word_intervals_res[-1][1] < start:
                word_seq_res.append("SP")
                word_intervals_res.append([word_intervals_res[-1][1], start])
                sp_word_indices.append(new_idx)
                new_idx += 1
            word_seq_res.append(word)
            word_intervals_res.append([start, end])
            old_to_new_word_idx[old_idx] = new_idx
            new_idx += 1
            
        if word_intervals_res[-1][1] < wav_length:
            word_seq_res.append("SP")
            word_intervals_res.append([word_intervals_res[-1][1], wav_length])
            sp_word_indices.append(new_idx)
    
    # Process phones and update ph2words
    ph_seq_res = []
    ph_intervals_res = []
    ph2words_res = []
    
    if len(ph_seq) == 0:
        ph_seq_res.append("SP")
        ph_intervals_res.append([0, wav_length])
        ph2words_res.append(0)  # Map to first SP word
    else:
        # Track SP word indices by their start time for matching
        sp_word_by_start = {}
        for sp_idx in sp_word_indices:
            sp_start = word_intervals_res[sp_idx][0]
            sp_word_by_start[round(sp_start, 6)] = sp_idx
        
        if ph_intervals[0, 0] > 0:
            ph_seq_res.append("SP")
            ph_intervals_res.append([0, ph_intervals[0, 0]])
            # Find matching SP word (should be at time 0)
            ph2words_res.append(sp_word_by_start.get(0, 0))
            
        for ph_idx, (ph, (start, end)) in enumerate(zip(ph_seq, ph_intervals)):
            if len(ph_intervals_res) > 0 and ph_intervals_res[-1][1] < start:
                # Insert SP phone
                sp_start = ph_intervals_res[-1][1]
                ph_seq_res.append("SP")
                ph_intervals_res.append([sp_start, start])
                # Find matching SP word by start time
                sp_word_idx = sp_word_by_start.get(round(sp_start, 6), 0)
                ph2words_res.append(sp_word_idx)
            
            ph_seq_res.append(ph)
            ph_intervals_res.append([start, end])
            # Map old word index to new word index
            old_word_idx = ph2words[ph_idx] if ph_idx < len(ph2words) else 0
            new_word_idx = old_to_new_word_idx.get(old_word_idx, 0)
            ph2words_res.append(new_word_idx)
            
        if ph_intervals_res[-1][1] < wav_length:
            sp_start = ph_intervals_res[-1][1]
            ph_seq_res.append("SP")
            ph_intervals_res.append([sp_start, wav_length])
            sp_word_idx = sp_word_by_start.get(round(sp_start, 6), len(word_seq_res) - 1)
            ph2words_res.append(sp_word_idx)
    
    sp_count = len(sp_word_indices)
    return word_seq_res, word_intervals_res, ph_seq_res, ph_intervals_res, ph2words_res, sp_count


def fill_small_gaps(word_seq, word_intervals, wav_length):
    if word_intervals[0, 0] > 0:
        if word_intervals[0, 0] < MIN_SP_LENGTH:
            word_intervals[0, 0] = 0

    for idx in range(len(word_seq) - 1):
        if word_intervals[idx, 1] < word_intervals[idx + 1, 0]:
            if word_intervals[idx + 1, 0] - word_intervals[idx, 1] < SP_MERGE_LENGTH:
                if word_seq[idx] == "AP":
                    if word_seq[idx + 1] == "AP":
                        # Case 1: both sides are AP
                        mean = (word_intervals[idx, 1] + word_intervals[idx + 1, 0]) / 2
                        word_intervals[idx, 1] = mean
                        word_intervals[idx + 1, 0] = mean
                    else:
                        # Case 2: only left side is AP
                        word_intervals[idx, 1] = word_intervals[idx + 1, 0]
                elif word_seq[idx + 1] == "AP":
                    # Case 3: only right side is AP
                    word_intervals[idx + 1, 0] = word_intervals[idx, 1]
                else:
                    # Case 4: neither side is AP
                    if (
                            word_intervals[idx + 1, 0] - word_intervals[idx, 1]
                            < MIN_SP_LENGTH
                    ):
                        mean = (word_intervals[idx, 1] + word_intervals[idx + 1, 0]) / 2
                        word_intervals[idx, 1] = mean
                        word_intervals[idx + 1, 0] = mean

    if word_intervals[-1, 1] < wav_length:
        if wav_length - word_intervals[-1, 1] < MIN_SP_LENGTH:
            word_intervals[-1, 1] = wav_length

    return word_seq, word_intervals


def post_processing(predictions):
    print("Post-processing...")

    res = []
    error_log = []
    total_sp_count = 0
    
    for (
            wav_path,
            wav_length,
            confidence,
            ph_seq,
            ph_intervals,
            word_seq,
            word_intervals,
            ph2words,
    ) in predictions:
        try:
            # fill small gaps
            word_seq, word_intervals = fill_small_gaps(
                word_seq, word_intervals, wav_length
            )
            ph_seq, ph_intervals = fill_small_gaps(ph_seq, ph_intervals, wav_length)
            
            # add SP with mapping update
            (
                word_seq, word_intervals,
                ph_seq, ph_intervals,
                ph2words, sp_count
            ) = add_SP_with_mapping(
                word_seq, word_intervals,
                ph_seq, ph_intervals,
                ph2words, wav_length
            )
            
            total_sp_count += sp_count

            res.append(
                [
                    wav_path,
                    wav_length,
                    confidence,
                    ph_seq,
                    ph_intervals,
                    word_seq,
                    word_intervals,
                    ph2words,
                ]
            )
        except Exception as e:
            error_log.append([wav_path, e])
            
    print(f"SP Detection: Added {total_sp_count} SP (Silence Phone) segments across {len(predictions)} files.")
    return res, error_log
