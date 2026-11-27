"""TODO:  
 - Find harmonic amplidudes when RMS energy drops below transient threshold
 - Determine transient threshold 
 - Create new file iterate_save.py; save harmonic data determined here for each sample"""

import librosa
import numpy as np
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks

audio_path = "samples/a string (b)/pop #02.aif" # TODO: iterate through samples... d
audio_data, sample_rate = librosa.load(audio_path, sr=None)

n_fft = 2400
hop_length = 240

onsets = librosa.onset.onset_detect(y=audio_data, sr = sample_rate, hop_length=hop_length)

onset_times = librosa.frames_to_time(onsets,sr=sample_rate,hop_length=hop_length)

rms = librosa.feature.rms(y=audio_data, frame_length = n_fft, hop_length=hop_length)[0]

tei = [] # transient energy indices

for t in onsets:
    start = t
    end = t + 20

    peak_energy_indices, __ = find_peaks(rms[start:end])
    peak_idk = np.argmax(rms[peak_energy_indices + start])
    tei.append(start + peak_energy_indices[peak_idk])

if "hammer" in audio_path:
    tei_max_idx = np.argmax(rms[tei]) + 1
    rms_max_idx = tei[tei_max_idx]
    rms_max = rms[rms_max_idx]
    print("substring found!")
else: 
    tei_max_idx = np.argmax(rms[tei]) 
    rms_max_idx = tei[tei_max_idx]
    rms_max = rms[rms_max_idx]

# print(rms_max, rms_max_idx)




# ############# VISUALIZATION #############

# plt.figure(figsize=(12, 8))
# plt.subplot(2, 1, 1)
# # Waveform

# librosa.display.waveshow(audio_data, sr=sample_rate, alpha=0.7)

# for t in onset_times:
#     plt.axvline(x=t, color='red', linestyle='--', alpha=0.7)

# plt.title('Waveform')
# plt.xlabel('Time')
# plt.ylabel('Amplitude')

# plt.subplot(2, 1, 2)
# # RMS

# plt.plot(np.arange(len(rms)), rms, color='blue')


# plt.axvline(x=rms_max_idx, color='blue', linestyle='--', alpha=0.7)
# for t in onsets:
#     if t != rms_max_idx:
#         plt.axvline(x=t, color='red', linestyle='--', alpha=0.7)


# plt.title('RMS Energy')
# plt.xlabel('Frame Index')
# plt.ylabel('RMS Amplitude')
# plt.grid(alpha=0.3)

# plt.tight_layout()
# plt.show()

