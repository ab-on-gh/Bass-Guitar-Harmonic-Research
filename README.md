## Bass Harmonic Extraction, Plotting, Analysis (Research Repo)

#### Access this paper on Zenodo: https://doi.org/10.5281/zenodo.25308195

#### About
Research pipeline for extracting the fundamental frequency & relative amplitudes of the first 10 harmonics of recorded samples on the electric bass guitar. 

Contains code, graphs, CSVs, documentation of methodology.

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

### Analysis

#### Boxplots
- For a specific group, the boxplots of all relative harmonics h1-h10 are shown. Located in the `boxplots` folder.
- Five number summaries for specific groups are available under `5Number_Summaries`. The mean of the group is also included.

#### Why Kruskal-Wallis over ANOVA?:
- Relative harmonics are heavily skewed towards smaller values; in other words, the data is not normally distributed.
- Kruskal-Wallis evaluates based on rank variance & is widely used for non-normal data.
- Each harmonic is compared individually.
- Dunn's post-hoc test is used to determine which group pairs differ significantly on a given harmonic.
- Pickled dictionaries for results of Kruskal-Wallis test and Dunn's post-hoc are under `kw_dunn`
- The CSVs for Dunn's post-hoc test specifically for string-technique variance are available in the same folder.

#### Neural Classifier:
- How it works: classifier is given the (one-hot-encoded) string, fundamental frequency, harmonics h2-h10 from a sample, and predicts which technique was used for that sample.
- Of the data collected in this research, 75% of samples (2183) were randomly selected to be used for the training process, while the remaining 25% of samples (728) were used to test the neural network.
- Training data was fed into a simple feed-forward neural network with two hidden layers (each 64 neurons). Classifier was trained over 50 epochs, with a batch size of 5, using the adam optimizer for gradient descent.
- Classifier achieved a score of ~62.4% accuracy (loss ~ 1.11) on testing data. Random guessing would achieve a score of ~14.3%.
- The confusion matrix is based on the test dataset.
- `metrics.pkl` is a python dictionary that contains more information about the classifier.
