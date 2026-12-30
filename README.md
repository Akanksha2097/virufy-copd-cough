# Can cough audio distinguish COPD?

**Akanksha Singh · Virufy research challenge · December 2026**

A simple model using how recordings were collected separated the archive labels better than a model using cough acoustics. The first clue was the number of recordings per folder. Exactly three clips appeared in **207 of 211 Healthy folders** and **40 of 78 COPD folders**.

This makes the dataset useful for exploring collection bias and testing methods. A claim that cough audio detects chronic obstructive pulmonary disease (COPD) in new patients would require independent clinical evidence.

[Executed notebook](analysis.ipynb) · [One-page scientific summary](reports/Scientific_Summary.pdf) · [Research significance](reports/Research_Significance.txt)

## Main result

![ROC AUC and conditional bootstrap intervals for the acoustic and collection models in three evaluations](results/auc.png)

| Evaluation | COPD / total tested | Audio ROC AUC | Collection ROC AUC | Audio average precision | Audio sensitivity | Audio specificity |
|---|---:|---:|---:|---:|---:|---:|
| All folders, five folds | 78 / 289 | 0.614 | 0.770 | 0.343 | 39/78 | 136/211 |
| Earlier batch, three clips, five folds | 31 / 225 | 0.596 | 0.513 | 0.232 | 14/31 | 129/194 |
| Train earlier, test later | 33 / 46 | 0.478 | 0.924 | 0.700 | 8/33 | 10/13 |

The primary estimate pools one out-of-fold score per folder. The audio model missed 39 COPD folders and flagged 75 Healthy folders at a fixed 0.5 cutoff. Always predicting Healthy yields 73% accuracy but zero sensitivity. With tied scores the ROC AUC is 0.5 and average precision equals the positive fraction (0.270, 0.138 and 0.717 respectively). The later batch's high positive fraction explains why average precision of 0.700 is unconvincing there.

On the full sample, audio minus collection ROC AUC was **−0.156** (paired 95% bootstrap interval −0.261 to −0.050). The collection model ranked higher in all 20 additional fold assignments. Neither the comparison nor the stress tests establish which cues the audio model used. A stronger representation could behave differently.

## Reproduce the analysis

Use Python 3.12 from the repository root. The pinned core packages were tested in a fresh environment on Linux. A CPU is sufficient.

### Fast path using the supplied features

No audio download is needed. After package installation these steps work offline.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py --out reproduced
python -m unittest discover -s tests -v
```

On Windows, create the environment with `py -3.12 -m venv .venv` and activate it in PowerShell with `.venv\Scripts\Activate.ps1`. For an interactive session, install JupyterLab with `python -m pip install jupyterlab` and open `analysis.ipynb` from this directory. The notebook already includes its tables and figures.

### Full path from the original audio

Allow about 2 GB of working space for the archive and WAVs, in addition to the Python environment. Install a RAR5-capable UnRAR executable on your PATH, or supply its path with `--extractor`. The downloader uses the exact [Zenodo v1 record](https://zenodo.org/records/10209837). A newer release has a different checksum.

```bash
python fetch.py
python extract.py --out data/rebuilt
python run.py --inputs data/rebuilt --out reproduced
```

If you already have the archive, run `python fetch.py --archive "/path/to/COPD-Cough (CC).rar"` in place of the first command. If already extracted, skip the download and use `python extract.py --root "/path/to/COPD-Cough (CC)" --out data/rebuilt`. The folder must contain the COPD and Healthy directories. With the default extraction layout, setting `REBUILD_AUDIO = True` in the notebook verifies the rebuilt features and audit against the supplied tables.

The download check uses the published file size (549,110,942 bytes) and MD5 (`bad6d34cc5e07699d2878aee61d1ca05`). Extraction verifies a second manifest covering all relative WAV paths and file contents. Missing files, unexpected formats, cross-folder source-stem collisions and identical decoded waveforms stop the pipeline. A verified run produces 853 clips and 289 folder rows. Minor numerical differences across platforms are possible.

## Why these checks matter

**Repeated recordings.** The archive has 221 COPD clips in 78 folders and 632 Healthy clips in 211 folders, totaling 105.3 minutes. Some Healthy subfolder names include “COPD”, so the class comes only from the parent class directory. Four 13-digit filename stems appear twice, always within one folder. No exact duplicate waveform was found. Folders, each containing 1–15 clips, are proxies for participants. A verified person-to-folder mapping is unavailable. Repeat visits, near-duplicates and label errors remain possible.

**File integrity.** All clips decoded as stereo, 16-bit PCM at 48 kHz. The declared RIFF and data lengths exceed available bytes by 44 in 822 files. The analysis keeps only complete observed frames without padding. The other 31 files have 78-byte headers and all come from 13 COPD folders. The class-level audit includes duration quartiles, channel equality and full-scale sample flags. No recordings were dropped.

**Audio features.** Average channels, subtract the mean, resample to 16 kHz with a polyphase filter and peak-normalize. Retain 25 ms frames at 10 ms steps within 25 dB of peak frame power. Use a Hann window, a 512-point FFT, 40 triangular mel filters from 50 to 7,600 Hz and a cosine transform of log energies. For coefficients 1–13, take each clip's mean and population standard deviation, then the median of each of the 26 features across clips in the folder. The energy gate can retain speech, background sounds or differences in editing.

**Collection comparator.** Four binary inputs indicate a count other than three, an apparent 2023 batch, a 78-byte header and identical left/right samples. The apparent year treats the filename stem as Unix milliseconds in UTC. It is a batch proxy, with no independent verification of chronology or site. Channel equality is measured from the waveform. None of these indicators, filenames, identifiers or durations enter the audio classifier. These checks were chosen after inspecting the archive, so their performance is exploratory.

**Evaluation.** Both learned models use standardized, class-balanced L2 logistic regression with C = 1. Fit the scaler and model inside each fold. Use five stratified folds with seed 2026 and no model or threshold tuning. Compare each folder once per design. Scores are uncalibrated. The 2,000-draw bootstrap resamples held-out folders within class, preserving pairs of scores. Its percentile intervals condition on the fitted scores and assume independent folders. They exclude model refitting and uncertainty about participant identity. Repeated splits (seeds 1–20) probe fold sensitivity.

**Stress tests.** The restricted sample has three recordings per folder, a 44-byte header and the earlier timestamp batch. Only channel equality varies among the collection features. Both the sample composition and precision change. In the transfer check, all 243 training folders come from the earlier batch. Year and header are constant during fitting. The comparator relies on recording count and channel equality, and all 13 later Healthy folders share those two properties. This internal comparison has too few controls to estimate performance reliably at a new clinic.

## What evidence would change the conclusion?

Verify participant identity and diagnoses, standardize the recording protocol and recruit symptomatic controls with competing causes of cough. Record site, device, smoking history and demographic variables. At an independent clinic, compare routine history against history plus audio at a locked referral threshold, with clinician assessment and post-bronchodilator spirometry as the reference. Evaluate missed cases, unnecessary tests, calibration and subgroup performance. These scores have no clinical use.

## Files and provenance

| Path | Purpose |
|---|---|
| [inputs](inputs/) | Folder features with replacement IDs and aggregate recording audit. No audio, original filenames or exact timestamps. |
| [src/audio.py](src/audio.py) | WAV validation, feature extraction and grouping |
| [src/study.py](src/study.py) | Splits, modeling, metrics, paired intervals and repeat partitions |
| [results](results/) | Predictions, pooled and fold metrics, AUC differences, stability checks, inventory and figures |
| [tests](tests/) | Seven checks covering audio, duplicate detection, fold separation, uncertainty and score reproduction |

**Data credit.** University of Science and Technology of China and Hangzhou slan-health Co, Ltd. [Cough-COPD(CC) Dataset, v1](https://doi.org/10.5281/zenodo.10209837). Zenodo, 2023. The derived features and summaries are shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This analysis transforms the audio into aggregated numerical descriptors and replaces folder names with study IDs.

**Background.** [Sun et al., Applied Intelligence 55, 487 (2025)](https://doi.org/10.1007/s10489-024-06028-2) describe the original smartphone dataset. [GOLD's Spirometry Quick Guide](https://goldcopd.org/spirometry-quick-guide/) provides the clinical reference for follow-up.

**AI assistance.** OpenAI Codex assisted with the study design, wrote and executed the analysis and tests, and drafted the notebook, summary and significance statement. Reported values come from running the code on the supplied public dataset.
