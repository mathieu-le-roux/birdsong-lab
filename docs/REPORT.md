# Birdsong Lab: evaluating open-source bird species detectors on openly licensed recordings

Status: private working report. All numbers come from the scripts in this repository and can be regenerated from `data/manifest.csv`.

## 1. Question

How well do open-source acoustic models identify common European bird species in short, openly licensed field recordings, how well calibrated are their confidence scores, and which pipeline choices (window length, overlap, high-pass filter, geographic prior) matter? A human reviews every output; the models only propose.

## 2. Methods

**Data.** iNaturalist research-grade sound observations, retrieved through the GBIF occurrence API, keeping only records whose media licence is CC0-1.0 or CC-BY-4.0. Nine species with 25 recordings each (225 files, 2 to 90 s): Common Blackbird, European Robin, Great Tit, Common Chaffinch, Song Thrush, Eurasian Blue Tit, Common Chiffchaff, Eurasian Blackcap, Common Wood Pigeon. Europe only, at most 3 recordings per observer, fixed seed (20261208). A tenth species (Eurasian Wren) returned no matching records and was dropped. Audio is downloaded locally and not redistributed; `data/manifest.csv` lists author, licence, source URL, coordinates and date for every file. Files are decoded to 48 kHz mono 16-bit WAV before analysis (the models resample internally).

**Split.** By observer: 129 development files, 96 test files, no observer in both. Thresholds and calibrators are fitted on development files only. All headline numbers are on the test split.

**Models.** BirdNET 3.0 acoustic model (ONNX, 11,725 classes, Apache 2.0 weights) with default 3 s windows; BirdNET 2.4 (TFLite via LiteRT, CC BY-NC-SA 4.0 weights, used here only as a non-commercial comparison, weights not redistributed). Library versions are pinned in `requirements.lock` (birdnet 1.6.0, Python 3.12). Perch 2.0 (Google DeepMind, 5 s windows at 32 kHz, about 15,000 classes) is evaluated on the test split only (section 3.6). The library's multi-process pipeline ran out of memory on the 2 GB machine, so `scripts/02b_perch_direct.py` runs the SavedModel in a single process, one window at a time (peak memory about 1.3 GB, about 1.7 s per window on one CPU).

**Scoring unit.** Each model returns a confidence per 3 s window and class. A file-level score for class c is the maximum over windows (0 if below the 0.01 logging floor). Evaluation is one-vs-rest over (file, class) pairs: a pair is positive when the file's verified species is c. Background species are not annotated, so a "false positive" can be a real species that was audible (see Limitations).

**Metrics and uncertainty.** Average precision (AP) per class and macro-AP; precision, recall and F1 at a single threshold chosen on development data to maximise micro-F1; top-1 accuracy among the 9 classes (closed set) and among all model classes (open set); expected calibration error (ECE, 10 equal-width bins) and Brier score of the file-level score read as a probability; isotonic recalibration fitted on development data. Confidence intervals are 95% percentile intervals from a cluster bootstrap that resamples observers (2000 resamples for the main table, 400 for ablation comparisons), because recordings from one observer are not independent. Paired comparisons use the paired cluster bootstrap on the difference in macro-AP and the exact McNemar test on closed-set top-1 correctness.

**Clip-length control.** A maximum over windows gives long files more chances for a spurious peak, and overlap changes the window count. Every comparison is therefore reported twice: on the full file, and on a fixed-duration excerpt (only windows ending within the first 9 s). Results are also stratified by file duration (<10 s, 10 to 30 s, 30 s and longer).

## 3. Results (test split, n = 96 files, 9 classes)

### 3.1 BirdNET 3.0 baseline (3 s windows, no overlap)

| Metric | Value (95% CI) |
|---|---|
| Macro-AP, full file | 0.855 [0.796, 0.913] |
| Macro-AP, first 9 s only | 0.877 [0.817, 0.935] |
| Precision at dev threshold 0.739 | 0.76 [0.71, 0.82] |
| Recall at dev threshold | 0.83 [0.76, 0.90] |
| F1 at dev threshold | 0.80 [0.75, 0.84] |
| Top-1, closed set | 0.84 [0.77, 0.91] |
| Top-1, open set (all classes) | 0.74 [0.65, 0.83] |

Per-class AP ranges from 0.54 (Eurasian Blue Tit) to 0.98 (Common Chaffinch). All 15 closed-set errors are confusions with another target species; none involves a congener of the true species, and in none was the true species entirely undetected. In the open set, 17.7% of test files receive a non-target species as top answer.

### 3.2 Calibration

Read as a probability, the raw file-level score has test ECE 0.067 and Brier 0.053. The reliability diagram (`results/fig_bn3_base_calib_pr.png`) shows over-confidence in the 0.5 to 0.8 range (for example mean score 0.66, observed frequency 0.23 in the 0.6 to 0.7 bin, n = 26) and good agreement above 0.8. Isotonic recalibration fitted on development data reduces test ECE to 0.015 and Brier to 0.037. Bins hold few pairs (14 to 60 above 0.1), so individual bin values are noisy; the ECE difference should be read as indicative.

### 3.3 Ablations and model comparison (reference = BirdNET 3.0 baseline)

| Run | Macro-AP full [CI] | Macro-AP 9 s excerpt [CI] | Top-1 closed (full / excerpt) | Test ECE | Cohen's kappa vs reference |
|---|---|---|---|---|---|
| BirdNET 3.0 baseline | 0.855 [0.796, 0.913] | 0.877 [0.817, 0.935] | 0.844 / 0.854 | 0.067 | n/a |
| + high-pass 150 Hz | 0.859 [0.803, 0.915] | 0.869 [0.814, 0.932] | 0.844 / 0.854 | 0.064 | 0.98 |
| overlap 1 s | 0.875 [0.820, 0.942] | 0.878 [0.826, 0.935] | 0.906 / 0.896 | 0.075 | 0.94 |
| overlap 2 s | 0.859 [0.802, 0.923] | 0.874 [0.820, 0.933] | 0.875 / 0.885 | 0.093 | 0.94 |
| 5 s windows | 0.873 [0.815, 0.937] | 0.831 [0.759, 0.900] | 0.885 / 0.812 | 0.045 | 0.87 |
| BirdNET 2.4 (comparison) | 0.793 [0.729, 0.855] | 0.772 [0.703, 0.839] | 0.823 / 0.781 | 0.024 | 0.85 |

Kappa is computed on the binary decisions over test (file, class) pairs at each run's own development-selected threshold.

Paired differences against the baseline (cluster bootstrap on macro-AP, 95% CI):

- BirdNET 2.4: full file -0.062 [-0.120, -0.012]; excerpt -0.105 [-0.166, -0.049]. BirdNET 3.0 is better in both views.
- High-pass 150 Hz: +0.004 [-0.016, 0.029] full; -0.007 [-0.019, 0.013] excerpt. No detectable effect.
- Overlap 1 s: +0.019 [-0.010, 0.058] full; +0.001 [-0.021, 0.030] excerpt. AP unchanged on equal-length excerpts. Top-1 closed rises from 0.844 to 0.906, with 6 files newly correct and none newly wrong (exact McNemar p = 0.031); with five comparisons made, this does not survive a Holm correction (adjusted p = 0.16 for the smallest p-value), so it is suggestive only.
- Overlap 2 s: +0.003 [-0.020, 0.028] full; -0.003 [-0.024, 0.025] excerpt. No detectable effect.
- 5 s windows: +0.018 [-0.011, 0.058] full but -0.046 [-0.100, -0.006] on the 9 s excerpt. The apparent full-file gain is not robust to fixing the clip length. BirdNET 3.0 is trained on 3 s inputs, so this is a test of out-of-design behaviour.

By duration (baseline macro-AP): <10 s (n = 30) 0.98, 10 to 30 s (n = 53) 0.85, 30 s and longer (n = 13) 0.91. Short clips look easiest. Strata are small and no stratum-level CIs are claimed.

### 3.4 Geographic and seasonal prior (post-hoc filter with the BirdNET 3.0 geomodel, probability threshold 0.03)

Inside the closed 9-class set, the filter changes nothing: all nine species are plausible at every site and week in this sample (delta macro-AP 0.000). In the open set (all classes), top-1 accuracy rises from 0.724 to 0.747 over all 225 files (0.740 to 0.771 on the test split); the filter turned 5 wrong answers into right ones and none the other way (exact McNemar p = 0.0625). The geomodel kept on average 415 species per site and week. The week convention (48 weeks, 4 per month) is my assumption and was not verified against the library documentation.

### 3.5 Signal level

With a crude dynamic-range proxy (90th minus 20th percentile of frame energy in 1 to 10 kHz, in tertiles over all 225 files), closed-set top-1 accuracy is 0.84 (low), 0.79 (mid) and 0.88 (high), with overlapping 95% Clopper-Pearson intervals (for example mid: 0.68 to 0.87). The proxy is not a calibrated SNR; no relationship between it and accuracy is demonstrated here.

### 3.6 Perch 2.0 vs BirdNET 3.0 (test split only, n = 96)

Perch was run on test files only, to fit the compute budget, so there is no dev-fitted threshold, F1 or recalibration for it. Its scores are sigmoid(logit) and are not calibrated probabilities. The fixed-duration view uses windows ending within the first 10 s for both models.

| Model | Macro-AP full [CI] | Macro-AP first 10 s [CI] | Top-1 closed set [CI] |
|---|---|---|---|
| BirdNET 3.0 | 0.855 [0.802, 0.917] | 0.877 [0.817, 0.936] | 0.844 [0.774, 0.909] |
| Perch 2.0 | 0.878 [0.825, 0.947] | 0.892 [0.841, 0.952] | 0.875 [0.813, 0.936] |

Paired difference (Perch minus BirdNET 3.0) in macro-AP: +0.023 [-0.008, 0.063] on full files, +0.015 [-0.019, 0.068] on the first 10 s. Top-1: Perch alone correct on 7 files, BirdNET 3.0 alone on 4 (exact McNemar p = 0.55). Agreement of the two models' top-1 class: Cohen's kappa 0.87. The models are statistically indistinguishable on this sample. The largest per-class difference is Eurasian Blue Tit (AP 0.77 for Perch, 0.54 for BirdNET 3.0), a single class on small n and not tested on its own. Perch licence: weights not checked.

## 4. Limitations

- **Weak, partial labels.** Each file carries one community-verified species. Other species singing in the same recording are not annotated, so they count as errors. The demo shows a blackbird recording where wood pigeon and chiffchaff detections are plausible real background species. Precision, AP and calibration are therefore pessimistic estimates for detection, and specific to this balanced, weakly labelled sample: with 9 classes at equal frequency, AP and the calibration curves do not transfer to real soundscapes with different prevalence.
- **Max-over-windows.** The file score depends on clip length; see the excerpt and duration views above.
- **Small test set.** 96 files from the test observers; intervals are wide, and most pairwise differences between pipeline variants are within noise. Five tests were run without correction in the tables above.
- **Sample composition.** Common European species, recordings made mainly with phones; results do not apply to rare species, other regions or other taxa.
- **Calibration** was fitted on development files drawn from the same distribution; it does not carry over to other recording conditions.
- **Not evaluated:** Perch 2.0 on the development split (no Perch threshold or calibration), source separation, speaker diarization of overlapping birds. pyannote targets human speech and was not used in this part.
- **Licences.** BirdNET 3.0 weights are Apache 2.0 with an acceptable use policy; BirdNET 2.4 is CC BY-NC-SA 4.0 and is used only as a non-commercial comparison, weights not redistributed. Recordings are CC0-1.0 or CC-BY-4.0 and must be credited (author, licence, source link) in any use. Spectrogram images in the demo are derived works and carry the same credit. The licence of Perch 2.0 weights was not checked, so Perch results are for private comparison.

## 5. Reproduce

```
uv venv -p 3.12 .venv && source .venv/bin/activate && uv pip install birdnet scikit-learn pandas matplotlib pyarrow   # see requirements.lock
python scripts/01_fetch_data.py && python scripts/01b_normalise_audio.py
python scripts/02_predict.py bn3_base birdnet3          # also: bn3_ov1 --overlap 1, bn3_hp150 --fmin 150, bn3_seg5 --seg 5, bn24_base birdnet24
python scripts/03_evaluate.py bn3_base
python scripts/04_compare.py bn3_base bn3_base bn24_base bn3_hp150 bn3_ov1 bn3_ov2 bn3_seg5
python scripts/05_geo_ablation.py && python scripts/06_snr_errors.py && python scripts/07_build_demo.py
```
Window-level model outputs are in `results/raw/`, so steps 03 to 07 run without audio or models. Note that `01_fetch_data.py` queries a live service; re-running later can return a different pool.
