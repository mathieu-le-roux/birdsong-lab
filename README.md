# Birdsong Lab

**Open-source bird species detection, evaluated honestly, with a human in the loop.**

BirdNET 3.0 (Apache 2.0) on openly licensed recordings (CC0 and CC BY): held-out protocol split by observer, calibration, cluster-bootstrap confidence intervals, ablations, and a local review demo where a person accepts or rejects each detection. The model proposes, the reviewer decides.

![Review demo: spectrogram, detections per window, accept and reject buttons](results/demo_screenshot.png)

## Headline results

Test split, 96 files, 9 European species (full methods and limits in [`docs/REPORT.md`](docs/REPORT.md)).

| Metric | BirdNET 3.0 baseline (95% CI) |
|---|---|
| Macro average precision | 0.855 [0.796, 0.913] |
| Top-1 accuracy, closed set (9 species) | 0.84 [0.77, 0.91] |
| Top-1 accuracy, open set (all classes) | 0.74 [0.65, 0.83] |
| Calibration error (ECE), raw score | 0.067 |
| Calibration error after isotonic recalibration | 0.015 |

- BirdNET 3.0 beats BirdNET 2.4 on macro-AP (difference -0.062 for 2.4, 95% CI [-0.120, -0.012]).
- High-pass filter, overlap and 5 s windows show no robust gain. Overlap of 1 s raises closed-set top-1 from 0.844 to 0.906, but that does not survive a multiple-comparison correction, so it is suggestive only.
- Raw scores are over-confident between 0.5 and 0.8. Recalibration fitted on development data fixes most of it.
- Perch 2.0 (test split only) scores macro-AP 0.878 [0.825, 0.947] against 0.855 for BirdNET 3.0. The paired difference is +0.023 [-0.008, 0.063], so the two models are statistically indistinguishable on this sample.
- A geographic and seasonal prior leaves the closed set unchanged and corrects 5 open-set answers (none made worse).

## Triage: how much listening can a detector save?

A second study on top of the lab: a passive sensor records all day, experts can only listen to a fraction, so the detector ranks one-minute slots and a human listens to the top ones. On 5 hours of **synthetic** streams with exact ground truth (real iNaturalist clips mixed into synthetic noise), listening to 20% of the minutes finds 92% of the focal-species minutes [95% CI 0.82, 1.00], against 20% for random sampling. Two voice detectors (Silero VAD and pyannote segmentation-3.0) show how many speech minutes would still reach a listener: 6 of 24 at the operating point with either one. Masking voice has no useful effect on the ranking with either detector. The numbers show the method works on this construction, not field performance. Details and limits (only pyannote segmentation-3.0 was used, not the full diarization pipeline): [`triage/TRIAGE_REPORT.md`](triage/TRIAGE_REPORT.md).

![Recall as a function of listening share](triage/results/fig_triage_curve.png)

## Limits, said plainly

- Labels are weak and partial: one verified species per file, so a real background species counts as an error. Precision and calibration are pessimistic.
- 96 test files. Intervals are wide and most variant differences are within noise.
- Common European species, mostly phone recordings. Nothing here applies to rare species or other regions.
- Perch 2.0 was run on the test split only (no development threshold or calibration). Its weights come with the `birdnet` package and are not redistributed here. Check Google's terms for the Perch weights before reusing them.

## What is in the repo

| Path | Content |
|---|---|
| `docs/REPORT.md` | Methods, results, limitations, reproduction steps |
| `scripts/` | Numbered pipeline, run in order |
| `src/birdsonglab/evalkit.py` | Metrics, bootstrap, calibration |
| `results/` | Metrics, figures, window-level model outputs (`results/raw/`) |
| `triage/` | Listening-triage study: scripts, streams' scores, report |
| `demo/index.html` | Local review demo. Open it in a browser. Not deployed |
| `data/manifest.csv` | Every recording with author, licence, source URL, date, location rounded to 0.1 degree |
| `ATTRIBUTION.md` | Credit table for the CC0 and CC BY recordings |
| `requirements.lock` | Pinned versions (birdnet 1.6.0, Python 3.12) |

Steps 03 to 07 run from the saved model outputs, without audio or models.

## Data and licences

Audio is not included. Recordings are iNaturalist research-grade observations retrieved through GBIF, licensed CC0-1.0 or CC-BY-4.0. Credit the authors listed in the manifest when you use them. Spectrograms in the demo are derived images and carry the same credit. BirdNET 3.0 weights are Apache 2.0 with an acceptable use policy. BirdNET 2.4 (CC BY-NC-SA 4.0 weights) is used only as a non-commercial comparison; no weights are redistributed. For Perch 2.0, check Google's terms for the weights before reuse. Full per-recording credits are in [`ATTRIBUTION.md`](ATTRIBUTION.md). Coordinates in the manifest are rounded to 0.1 degree (about 10 km), which is the resolution the geographic ablation uses, so step 05 reproduces unchanged.

Code: MIT (see `LICENSE`). Data and model weights keep their own licences, listed above.
