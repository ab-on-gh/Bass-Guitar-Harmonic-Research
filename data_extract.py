"""TODO:  NONE"""

import librosa
import numpy as np
from libf0.swipe import swipe
 

def extract_harmonics(audio_path, verbose=False):

    audio, sample_rate = librosa.load(audio_path, sr = None)

    n_fft = 2400
    hop_length = 240
    threshold = 0.7

    onsets = librosa.onset.onset_detect(y=audio, sr = sample_rate, hop_length=hop_length)
    rms = librosa.feature.rms(y=audio, frame_length = n_fft, hop_length=hop_length)[0]

    tei = [] # transient indices

    for t in onsets:
        window = rms[t:t + 20]

        if len(window) == 0:
            continue
        
        tei.append(t + np.argmax(window))

    # USE STRONGEST ONSET, if hammer-on use SECOND STRONGEST
    idx = 1 if "hammer" in audio_path else 0

    sorted_rms = np.argsort(rms[tei])[::-1]

    rms_max_idx = tei[sorted_rms[idx]]
    rms_max = rms[rms_max_idx]

    t_end_index = np.where(rms[rms_max_idx:] < threshold*rms_max)[0][0] + rms_max_idx

    sample_start = t_end_index * hop_length
    segment = audio[sample_start:sample_start + int(0.5 * sample_rate)]

    f0, times, strength = swipe(segment, Fs=sample_rate, H=240, F_min=35, F_max=150)

    f0 = np.median(f0[f0 > 0]) # validate 

    harmonics = f0 * np.arange(1, 11)

    fft_spectrum_abs = np.abs(np.fft.rfft(segment))
    freq = np.fft.rfftfreq(segment.size, d=1./sample_rate)

    bin_indices = np.abs(freq[:, None] - harmonics).argmin(axis = 0) # finds the bins that the target frequencies fall in 
    rel_amplitudes = fft_spectrum_abs[bin_indices] 
    rel_amplitudes /= rel_amplitudes[0]

    if verbose:
        print(f"Sample rate: {sample_rate}")
            if "hammer" in audio_path:
                print("substring found!")
        print("Fundamental: " + str(f0))
        print("Amplitudes: ",rel_amplitudes)

    return f0, rel_amplitudes