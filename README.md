## Bass Harmonic Extraction, Plotting, Analysis (Research Repo)

#### About
Research pipeline for extracting the fundamental frequency & relative amplitudes of the first 10 harmonics of recorded samples on the electric bass guitar. 

Contains code, graphs, documentation of methodology.

### Methodology

#### Sampling process:
- The same bassist and same electric bass were used for every sample
- Bass was the Yamaha TRBX174
- Same pick was used for all picked samples to keep pick thickness consistent.
- For hammer-ons, the open string was plucked before the action of hammering on the next note.
- All right-hand techniques were executed in the same spot (above the first pickup).
- Samples were all taken in quiet & controlled noise environments
- Bridge & neck pickups were equally mixed
- Audio files were recorded using a direct input setup with standard gain settings and saved as `.aiff` / `.aif` files.
- The sample rate for all recordings was 48 kHz.
- Logic Pro was the DAW used to record the samples.
- Samples were taken on the second fret of each string.
- Bass was standard-tuned (E1, A1, D2, G2) 

#### RMS Notes:
- RMS = effective amplitude: Over a window (`frame_length=2400`, `hop_length=240`), RMS is the steady amplitude that gives the same average power as the fluctuating signal—less sensitive to single-sample spikes/clicks than raw peaks.
- Mean square is proportional to power
- Thus, threshold of 0.7 approximates 1/√2 (~0.707), marking where power drops to 49% (roughly half) of its peak.

#### Why Kruskal-Wallis over ANOVA?:
- Relative harmonics are heavily skewed towards smaller values; in other words, the data is not normally distributed.
- Kruskal-Wallis evaluates based on rank variance & is widely used for non-normal data.
- Each harmonic is compared individually.
- Dunn's post-hoc test is used to determine which feature pairs differ significantly on a given harmonic.
