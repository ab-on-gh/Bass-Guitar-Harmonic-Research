"""TODO:  
 - Create new file iterate_save.py; save harmonic data for each sample"""

import librosa
import numpy as np
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy.signal import find_peaks
from scipy.optimize import curve_fit
from libf0.swipe import swipe
 

audio_path = "/Users/ab-macbook/research/samples/e string (f#)/tap #01.aif" # TODO: iterate through samples... 
audio, sample_rate = librosa.load(audio_path, sr = None)

print(f"Sample rate: {sample_rate}")

n_fft = 2400
hop_length = 240
threshold = 0.7

onsets = librosa.onset.onset_detect(y=audio, sr = sample_rate, hop_length=hop_length)
rms = librosa.feature.rms(y=audio, frame_length = n_fft, hop_length=hop_length)[0]

tei = [] # transient energy indices

for t in onsets:
    start = t
    end = t + 20

    peak_energy_indices, __ = find_peaks(rms[start:end])

    if len(peak_energy_indices) == 0:
        continue
    peak_idk = np.argmax(rms[peak_energy_indices + start])
    tei.append(start + peak_energy_indices[peak_idk])

if "hammer" in audio_path:
    tei_max_idx = np.argsort(rms[tei])[::-1]
    rms_max_idx = tei[tei_max_idx[1]]
    rms_max = rms[rms_max_idx]
    print("substring found!")
else: 
    tei_max_idx = np.argmax(rms[tei]) 
    rms_max_idx = tei[tei_max_idx]
    rms_max = rms[rms_max_idx]

t_end_index = np.where(rms[rms_max_idx:] < threshold*rms_max)[0][0] + rms_max_idx
t_end_time = librosa.frames_to_time(t_end_index,sr=sample_rate,hop_length=hop_length)
rms_max_time = librosa.frames_to_time(rms_max_idx,sr=sample_rate,hop_length=hop_length)
onset_times = librosa.frames_to_time(onsets,sr=sample_rate,hop_length=hop_length)

print("Peak RMS:", rms_max)
print("Transient endpoint:", t_end_time)
print("Transient duration:", t_end_time - rms_max_time, " seconds")

sample_start = int(t_end_time * sample_rate)
segment = audio[sample_start:sample_start + int(0.5 * sample_rate)]

f0, times, strength = swipe(segment, Fs=sample_rate, H=240, F_min=35, F_max=150)

f0 = np.median(f0[f0 > 0]) # validate 
print("Fundamental: " + str(f0))

harmonics = []

for i in range(10):
    harmonics.append((i+1)*f0)


fft_spectrum_abs = np.abs(np.fft.rfft(segment))
freq = np.fft.rfftfreq(segment.size, d=1./sample_rate)

rel_amplitudes = []

for i in harmonics:
    bin_idx = np.argmin(np.abs(freq - i)) # finds the bin that the target frequency falls in 
    A = fft_spectrum_abs[bin_idx] 
    rel_amplitudes.append(A)

rel_amplitudes /= rel_amplitudes[0]

print("Amplitudes: ",rel_amplitudes)