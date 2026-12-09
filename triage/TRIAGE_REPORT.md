# Acoustic monitoring triage: how much listening can a detector save?

Status: private working report, scenario built on top of Birdsong Lab. Everything runs from the scripts in `triage/scripts/`.

## 1. Scenario and question

A passive acoustic sensor records continuously. Experts only care about a few focal species (here: Song Thrush, Eurasian Blackcap, Common Chiffchaff) and cannot listen to everything. A model scores each one-minute slot, and a human listens only to the highest-scoring slots. Question: **what share of the focal-species minutes is found, as a function of the share of minutes a human has to listen to?** Secondary questions: does masking human voice change the ranking, and how many minutes containing human speech would reach a listener?

## 2. Data: synthetic streams with exact ground truth (read this first)

No real multi-hour passive recording with minute-level annotation was available under an open licence, so the streams are **synthetic**. Ten streams of 30 minutes (5 hours, 300 one-minute slots) at 48 kHz mono were assembled from real clips and synthetic noise, with a fixed seed (`02_build_streams.py`):

- Background: pink noise with a slowly drifting level around -55 dBFS.
- Per minute, independently: focal-species clip 15%; one or two clips of non-target species 30% (the six other species of Birdsong Lab); human speech 12%; vehicle pass-by 8%; wind 6%; rain 4%.
- Bird clips: the CC0 / CC BY iNaturalist recordings of Birdsong Lab (`data/manifest.csv`), cropped to at most 12 s, level drawn between 3 and 25 dB above the noise floor, random position in the minute. Events can overlap each other.
- Speech: 10 to 40 s excerpts of three LibriVox recordings (public domain; `triage/data/speech_manifest.csv`).
- Vehicle, wind and rain are **synthesised** (harmonic engine sweep with road noise, low-passed noise, high-passed noise). They are crude stand-ins for real noise.
- Split: streams 0 to 4 are development, 5 to 9 are test. Development streams use only development-split bird clips, test streams only test-split clips (no observer in both). Each split has 150 minutes and **24 focal minutes**. Each focal minute holds exactly one focal event, so event recall and minute recall are the same number.

## 3. Methods

**Detection.** BirdNET 3.0 (ONNX, 3 s windows, no overlap; Apache 2.0 weights). Minute score = maximum, over the 20 windows of the minute, of the confidence of any of the three focal species. Optional voice masking: windows where the fraction of speech frames exceeds a threshold (0.1, 0.3 or 0.5) are set to 0.

**Voice detection.** Two detectors were compared. (a) Silero VAD (ONNX, MIT licence, 32 ms frames, probability > 0.5), a voice activity detector, not a diarizer. (b) pyannote/segmentation-3.0 (gated Hugging Face model, MIT licence, accessed with a Hugging Face read token after accepting the pyannote terms on segmentation-3.0 and speaker-diarization-3.1; speaker-activity probabilities at ~17 ms frames, a frame counts as speech when any of the three speaker channels exceeds 0.5). Both are aggregated to a speech fraction per 3 s window; the rest of the pipeline is unchanged. Only the segmentation model is used here, as a voice detector; the full diarization pipeline (who speaks when) is not part of this scenario.

**Policy.** Send the top-k% highest-scoring minutes to a human. The headline figure is the curve recall(k). Ties (many minutes have score 0) are broken at random and averaged over 30 to 50 draws. Baselines: random or uniform sampling (expected recall = k) and an oracle that lists all focal minutes first. Summary metrics: area under the recall curve (AUC; random 0.5, oracle 0.92 here), a normalised triage gain (AUC - 0.5) / (oracle - 0.5), recall at fixed listening shares, and listening share needed for a target recall.

**Operating point.** The score threshold is fitted on the development streams only: the highest threshold giving development recall of at least 0.90. It is applied unchanged to the test streams. The masking variant is also selected on development AUC.

**Uncertainty.** Percentile 95% intervals from a bootstrap over 10-minute blocks (30 blocks, 15 per split; 2000 resamples for the operating point, 1000 for curve summaries), seed fixed. Isotonic recalibration of the minute score is fitted on development.

## 4. Results (test streams, 150 minutes, 24 focal minutes)

| Quantity | Value (95% CI) |
|---|---|
| AUC of recall vs listening share, no mask | 0.901 [0.866, 0.929] (random 0.5, oracle 0.92) |
| Triage gain, no mask | 0.95 |
| Recall at 10% listening | 0.58 [0.50, 0.75] |
| Recall at 20% listening | 0.92 [0.82, 1.00] |
| Listening share needed for 90% / 95% recall | 17% / 21% |
| Operating point (threshold 0.0178 from dev): recall | 0.96 [0.87, 1.00] (23 of 24 focal minutes) |
| Operating point: share of minutes listened | 0.35 [0.29, 0.41], i.e. about 65 of every 100 hours not listened to |

See `triage/results/fig_triage_curve.png`.

Voice masking: selected on development (mask windows with at least 30% speech frames, dev AUC 0.846 against 0.843 without). On test the AUC is 0.896 against 0.901 without masking. All four variants lie within 0.002 of each other; masking has no measurable effect on ranking here, because speech minutes produced no focal false alarms in this synthetic set.

The whole evaluation was rerun with the pyannote detector (`triage/scripts/05_pyannote_vad.py`, `06_eval_pyannote.py`, `triage_metrics_pyannote.json`). Development selects the 50% masking variant (dev AUC 0.8434 against 0.8427 without) and the test operating point is unchanged: same threshold (0.0178), recall 0.96 at 35% listening. Aggressive pyannote masking (10% and 30% thresholds) is slightly harmful on development (AUC 0.826 to 0.827) because its extra flags remove focal windows. The conclusion that voice masking has no useful effect in this scenario holds for both detectors.

Development vs test: development AUC is 0.846 and development recall of 0.92 needs 39% listening, test is easier (0.901). With 24 focal minutes per split and blocks as the unit, this difference is plausibly chance, and the operating point inherits this uncertainty.

Calibration of the minute score (test): ECE 0.051 raw, 0.035 after isotonic recalibration; Brier 0.040 raw, 0.043 recalibrated. With 24 positives these numbers do not show a calibration benefit.

Errors at the operating point:
- Missed focal minutes: 1 of 24, a focal clip overlapped by speech.
- False alarms: 29 non-focal minutes listened to. 24 contain a non-target bird (the other species most often present: Robin 8, Chaffinch 7, Blackbird 7, Blue Tit 7, Great Tit 5, Wood Pigeon 4, counts are minutes), 1 contains vehicle, wind or rain, 4 contain only background noise, none contain speech.

Human voice (privacy): both detectors find all 24 true speech minutes (minute-level recall 1.00; a minute counts as speech when more than 5% of its frames are flagged). Silero is the more precise of the two at minute level: precision 0.92 (26 minutes flagged) against 0.80 for pyannote (30 minutes flagged). At the operating point 6 of the 24 speech minutes would still be sent to a listener, under either detector. If flagged minutes were never forwarded, recall would fall from 0.96 to 0.875 with Silero (listening share 0.30) or to 0.833 with pyannote (listening share 0.27): pyannote's extra flags remove two more focal minutes where a bird sings over speech. The detector choice moves the privacy/recall trade-off, not the headline triage curve.

## 5. Limitations

- **Synthetic mixing.** Clip placement, loudness and noise types are my design. Real recordings have distant calls, constant chorus, rain and wind with different spectra, and rarer focal events. The numbers show the method works on this construction; they are not an estimate of field performance.
- **Possible training overlap.** BirdNET models were trained on public recordings. The iNaturalist clips used here may be among them. I did not check this, so detection quality may be inflated.
- **Small numbers.** 24 focal minutes per split, 150 minutes per split. Intervals are wide and the development-to-test gap shows the operating point is unstable.
- **Not tested:** Perch 2.0 in this scenario; the full pyannote speaker-diarization-3.1 pipeline (only segmentation-3.0 was used, as a voice detector); real noise; non-minute listening units (e.g. listening to the detected window only); rare-species prevalence below 15%; varying the 0.90 recall target.
- **Listening cost is counted in minutes**, not in the time it takes a person to check a flagged window; a real cost model would differ.
- Focal prevalence (about 16% of minutes) is far higher than a real monitoring programme for a rare species; the absolute listening savings would change with prevalence.

## 6. Reproduce

```
python triage/scripts/01_fetch_speech_vad.py     # Silero weights + 3 LibriVox recordings
python triage/scripts/02_build_streams.py        # synthetic streams + triage/data/truth.json
python triage/scripts/03_detect.py 90            # BirdNET 3.0 + VAD per stream (resumable, rerun until COMPLETE)
python triage/scripts/04_triage_eval.py          # metrics json + figure
python triage/scripts/05_pyannote_vad.py         # pyannote speech fractions per stream (needs a Hugging Face READ token
                                                 # with the pyannote terms accepted, in HF_TOKEN or /tmp/hf_token.txt)
python triage/scripts/06_eval_pyannote.py        # same metrics with the pyannote detector
```
Window-level detections and VAD output are in `triage/results/raw/`, so steps 04 and 06 run without audio.
