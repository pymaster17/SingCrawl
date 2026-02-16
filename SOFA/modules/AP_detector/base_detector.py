class BaseAPDetector:
    def __init__(self, **kwargs):
        # args: list of str
        pass

    def process(self, predictions):
        # input: list of predictions, each prediction is a tuple of:
        #     wav_path: pathlib.Path
        #     wav_length: float
        #     confidence: float
        #     ph_seq: list of phonemes, SP is the silence phoneme.
        #     ph_intervals: np.ndarray of shape (n_ph, 2), ph_intervals[i] = [start, end]
        #                   means the i-th phoneme starts at start and ends at end.
        #     word_seq: list of words.
        #     word_intervals: np.ndarray of shape (n_word, 2), word_intervals[i] = [start, end]
        #     ph2words: list of word indices, one for each phoneme

        # output: same as the input.
        from tqdm import tqdm
        
        print("Running AP detection...")
        res = []
        ap_count = 0
        error_count = 0
        
        for (
            wav_path,
            wav_length,
            confidence,
            ph_seq,
            ph_intervals,
            word_seq,
            word_intervals,
            ph2words,
        ) in tqdm(predictions, desc="AP Detection", miniters=100):
            try:
                prediction = self._process_one(
                    wav_path,
                    wav_length,
                    confidence,
                    ph_seq,
                    ph_intervals,
                    word_seq,
                    word_intervals,
                    ph2words,
                )
                # Count APs in result
                result_ph_seq = prediction[3]
                ap_in_result = sum(1 for ph in result_ph_seq if ph == "AP")
                ap_count += ap_in_result
                res.append(prediction)
            except Exception as e:
                print(f"AP detection error for {wav_path}: {e}")
                error_count += 1
                # Return original prediction without AP on error
                res.append((
                    wav_path,
                    wav_length,
                    confidence,
                    ph_seq,
                    ph_intervals,
                    word_seq,
                    word_intervals,
                    ph2words,
                ))
        
        print(f"AP detection complete: {ap_count} APs detected, {error_count} errors")
        return res

    def _process_one(
        self,
        wav_path,
        wav_length,
        confidence,
        ph_seq,
        ph_intervals,
        word_seq,
        word_intervals,
        ph2words,
    ):
        # input:
        #     wav_path: pathlib.Path
        #     wav_length: float
        #     confidence: float
        #     ph_seq: list of phonemes, SP is the silence phoneme.
        #     ph_intervals: np.ndarray of shape (n_ph, 2), ph_intervals[i] = [start, end]
        #                   means the i-th phoneme starts at start and ends at end.
        #     word_seq: list of words.
        #     word_intervals: np.ndarray of shape (n_word, 2), word_intervals[i] = [start, end]
        #     ph2words: list of word indices, one for each phoneme

        # output: same as the input.
        raise NotImplementedError
