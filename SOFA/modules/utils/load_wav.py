import soundfile as sf
import torch
import torchaudio


resample_transform_dict = {}


def load_wav(path, device, sample_rate=None):
    data, sr = sf.read(str(path), dtype='float32')
    waveform = torch.from_numpy(data)
    # Handle multi-channel: take first channel
    if waveform.ndim == 2:
        waveform = waveform[:, 0]

    if sample_rate is not None and sr != sample_rate:
        global resample_transform_dict
        if sr not in resample_transform_dict:
            resample_transform_dict[sr] = torchaudio.transforms.Resample(
                sr, sample_rate
            )
        waveform = resample_transform_dict[sr](waveform)

    waveform = waveform.to(device)
    return waveform
