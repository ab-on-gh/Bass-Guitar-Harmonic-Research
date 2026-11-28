"""TODO:  
 - Find harmonic amplidudes when RMS energy drops below transient threshold (0.7)
 - Create new file iterate_save.py; save harmonic data for each sample"""

import librosa
import numpy as np
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy.signal import find_peaks
from libf0.swipe import swipe
 

audio_path = "/Users/ab-macbook/research/samples/e string (f#)/hammer#85.aif" # TODO: iterate through samples... 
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

harmonics = []

for i in range(10):
    harmonics.append((i+1)*f0)

print(harmonics)

############# VISUALIZATION #############

plt.figure(figsize=(12, 8))
plt.subplot(2, 1, 1)
# Waveform

librosa.display.waveshow(audio, sr=sample_rate, alpha=0.7)

plt.axvline(x=t_end_time, color='blue', linestyle='--', alpha=0.7)
plt.axvline(x=rms_max_time, color='blue', linestyle='--', alpha=0.7)

for t in onset_times:
    plt.axvline(x=t, color='red', linestyle='--', alpha=0.7)

plt.title('Waveform')
plt.xlabel('Time')
plt.ylabel('Amplitude')

plt.subplot(2, 1, 2)
# RMS

plt.plot(np.arange(len(rms)), rms, color='blue')


plt.axvline(x=rms_max_idx, color='blue', linestyle='--', alpha=0.7)
plt.axvline(x=t_end_index, color='blue', linestyle='--', alpha=0.7)

for t in onsets:
    if t != rms_max_idx:
        plt.axvline(x=t, color='red', linestyle='--', alpha=0.7)

plt.title('RMS')
plt.xlabel('Frame Index')
plt.ylabel('RMS Amplitude')
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()

