# Acoustic Augmentation for Audio Deepfake Detection

A machine learning research project for Aurigin evaluating four waveform augmentations—room reverberation, background noise, synthetic device responses and Opus compression—individually and in combination, using a controlled CNN benchmark. The study also investigates synthetic device parameter diversity.

## Research question

Can realistic acoustic augmentation help a model generalize to real-world audio conditions it never saw during training?

## Key findings

- The clean baseline achieved the highest test ROC-AUC (0.8766); no augmentation improved ROC-AUC or EER.
- All augmented models in the six-condition comparison reduced test log loss.
- K=10 achieved 73.65% fixed-threshold accuracy versus 50.00% for the baseline, but lower ROC-AUC.
- These single-seed results do not establish a causal benefit or optimal inventory size.

## Acoustic augmentation pipeline

```mermaid
flowchart TD
    A[Clean speech] --> B[Speaker response]
    B --> C[Room acoustics]
    C --> D[Background noise]
    D --> E[Microphone response]
    E --> F[Opus compression]
    F --> G[Augmented speech]
    G --> H[Log-mel features]
    H --> I[CNN detector]
```

Saved outputs are retained; models, raw audio and large arrays must be regenerated locally. Publication validation checks saved evidence and portability, **not independent experimental reproduction**.

## Experimental design

All six conditions use 4,000 balanced FoR-2sec training clips, 1,000 clean validation clips and all 816 FoR-rerec test clips (408 per class). Seed 42, initialization and epoch orders are shared. Original splits are preserved; real=0, synthetic=1. No primary-test outcome selects the six-condition training settings.

Augmentation is offline, applied to every training recording independently of class. Individual conditions and the full chain reuse matched component draws. The primary test set is not augmented.

| Augmentation | Implementation |
|---|---|
| Room | FFT convolution with 2,325 measured BUT ReverbDB RIRs across nine rooms; uniform room then RIR selection, unit-L2 normalization and native-length truncation. |
| Noise | MUSAN music, speech and noise sampled with equal category probabilities; uniform 5–25 dB SNR at injection. Background speech may introduce label ambiguity. |
| Devices | Synthetic speaker/microphone Butterworth filters and peaking equalizers; [parameter ranges](data/processed/device_parameter_ranges.csv). |
| Codec | FFmpeg/libopus encode/decode, uniform 8–24 kbps target bitrate, VBR, VoIP and 20 ms frames; sample count preserved. |

Exact draws: [augmentation parameters](data/processed/stage10_seed42/augmentation_parameters.json). Implementation details are in [src](src) and the [acoustic augmentation notebook](notebooks/acoustic_augmentations.ipynb).

### Features and model

Mono 16 kHz float32 waveforms retain native duration without arbitrary clipping or per-clip normalization. Features: natural-log mel power, 25 ms Hann window, 10 ms hop, FFT 512, 64 mel bands (0–8 kHz). Normalization statistics are fitted only on clean training features and frozen across conditions.

CNN: three Conv2D/ReLU/max-pool blocks (48/96/192 channels), global average pooling and one logit; **208,321 parameters**. CPU PyTorch, four threads, batch 64, Adam (LR 0.001, no weight decay), BCEWithLogitsLoss, 15 epochs. Final-epoch evaluation without tuning, early stopping or checkpoint selection; native-duration test inference uses batch one.

Metrics: ROC-AUC, interpolated EER, accuracy at probability ≥0.5, log loss and confusion matrices. Training histories use pre-update predictions; validation uses end-of-epoch models. See [results documentation](results/README.md) for runtime boundaries and diagnostics.

## Main findings

Primary FoR-rerec/testing results, derived from [saved metrics](results/augmentation_comparison/metrics.csv):

| Condition | ROC-AUC | EER (%) | Accuracy (%) | Log loss |
|---|---:|---:|---:|---:|
| baseline | 0.876550 | 19.12 | 50.00 | 2.145873 |
| room | 0.716858 | 37.01 | 55.76 | 1.096453 |
| noise | 0.680243 | 36.52 | 52.70 | 1.141144 |
| devices | 0.770419 | 28.43 | 50.74 | 1.513447 |
| opus | 0.784650 | 29.41 | 50.98 | 1.614081 |
| full_chain | 0.735991 | 33.09 | 50.61 | 0.795006 |

The baseline predicts every test observation as real at the fixed threshold. Room achieves the highest accuracy in this comparison. Full-chain final within-epoch training loss is 0.56821. Post-hoc matched validation examines augmentation-domain fit, not model selection.

## Exploratory device diversity

Nested inventories reuse the original 4,000 synthetic parameter pairs (shuffle seed 4301), with balanced per-class assignments (seed sequence [4302, label]). K=4000 reuses the original devices model; four additional models share its training budget.

| Condition | ROC-AUC | EER (%) | Accuracy (%) | Log loss |
|---|---:|---:|---:|---:|
| 1 | 0.819354 | 25.74 | 52.33 | 1.305968 |
| 10 | 0.807376 | 25.25 | 73.65 | 0.552049 |
| 100 | 0.749850 | 30.39 | 50.86 | 1.540836 |
| 1000 | 0.809496 | 26.72 | 50.25 | 1.625275 |
| 4000 | 0.770419 | 28.43 | 50.74 | 1.513447 |

K=1 and K=1000 outperform K=10 in ROC-AUC despite lower accuracy. The [K=10 investigation](results/device_diversity/k10_investigation/interpretation.md) is post-hoc; inventory severity and assignment confound comparisons.

## Repository guide

| Location | Contents |
|---|---|
| [src](src) | Six byte-preserved scientific modules |
| [scripts](scripts) | Eight relocated execution/analysis scripts |
| [notebooks](notebooks) | Four executed research notebooks; audio payloads omitted |
| [data](data/README.md) | Acquisition, licensing, split roles and lightweight preparation metadata |
| [results](results/README.md) | Complete numerical evidence, scientific figures and provenance |
| [presentation](presentation/README.md) | Available main PDF and spectrogram assets; missing source/supplementary artifacts documented |

Read [data exploration](notebooks/data_exploration.ipynb), [acoustic transformations](notebooks/acoustic_augmentations.ipynb), [six-condition analysis](notebooks/results_analysis.ipynb) and [diversity analysis](notebooks/diversity_analysis.ipynb) without rerunning them to inspect historical outputs.

## Environment and ordered reproduction

Original environment: **Python 3.12.4, Windows 11, CPU**. Direct dependencies are pinned, not transitively locked; cross-platform installation and numerical equivalence are unverified. Install [FFmpeg](https://ffmpeg.org/download.html) with libopus on PATH or set `FFMPEG_PATH`. Exact replay requires the recorded build/version (`9.1-full_build-www.gyan.dev`).

Start in this repository with a Python 3.12.4 interpreter:

```sh
python -m venv .venv
# Activate .venv (Windows: .venv\Scripts\Activate.ps1; POSIX: source .venv/bin/activate)
python -m pip install -r requirements.txt
ffmpeg -version
ffmpeg -hide_banner -h encoder=libopus
```

**Preserve saved evidence.** Historical hashes refer to original artifacts, and caches/checkpoints are excluded. Create a fresh sibling reproduction workspace:

```sh
python -c "from pathlib import Path; import shutil; p=Path('../acoustic-augmentation-reproduction'); p.mkdir(exist_ok=False); [shutil.copytree(n,p/n) for n in ('src','scripts','notebooks')]; shutil.copy2('requirements.txt',p/'requirements.txt')"
cd ../acoustic-augmentation-reproduction
```

Keep the installed environment active. Acquire/extract raw resources to the exact paths in [data/README.md](data/README.md). Then run, in order:

```sh
python scripts/run_experiments.py prepare --train-count 4000 --validation-count 1000 --seed 42 --output data/processed/stage10_seed42
python scripts/run_experiments.py run --cache data/processed/stage10_seed42 --results results/augmentation_comparison
python scripts/run_stage14a.py --output results/stage14a_matched_validation
python scripts/run_stage14b.py
python scripts/run_diversity_resumable.py
python scripts/diversity_k10_analysis.py
python scripts/validate_slide10.py
```

Preparation validates the cache; repeating `validate` is unnecessary after success. Full reproduction requires hours and several GB of regenerated arrays/checkpoints. The diversity runner supports resuming its own fresh runs; `--validate-recovery` is only for historical interrupted states. Run the acoustic notebook for signal illustrations and augmentation runtime CSV. The original standalone model runtime benchmark driver is unavailable.

Scripts temporarily recreate legacy root-level runner paths for source provenance checks; conflicting copies cause errors. Interrupted processes may leave Git-ignored copies. New runs record new hashes: never rewrite historical hashes to force resumption. All six original `src` hashes are preserved. Reexecute notebooks only in the reproduction workspace.

## Interpretation limits

- One seed/model per condition and one nested inventory realization provide no uncertainty estimate.
- FoR source-recording independence between development and rerecorded testing could not be verified from filenames, headers or the publication. Source overlap cannot be excluded; neither independence nor leakage was established. A source-to-rerecording manifest or author confirmation is needed.
- The target distribution also differs in voices/TTS. The domain gap cannot be attributed solely to acoustics.
- Matched validation and the K=10 investigation are post-hoc; the diversity extension followed earlier test inspection. No test-selected threshold, significance or causal claim is justified.
- Synthetic filter parameter diversity is not physical device diversity. Nested inventories differ in severity and assignment; RIRs already include hardware effects.
- Audio payloads/raw resources are excluded. FoR redistribution rights and project/presentation ownership clearance remain unresolved; no software license is asserted by this copy.

## Authorship, acknowledgements and references

**Fernando Bayo Santonja**, as credited on the supplied main presentation, December 2026. Prepared as an Aurigin technical assignment. Public affiliation/ownership and branding clearance still require owner confirmation before release. Acknowledge the FoR, BUT Speech@FIT and MUSAN creators, and the NumPy/SciPy/librosa/PyTorch and FFmpeg projects. No personal contact details are inferred from local filesystem names.

- [FoR dataset and acquisition](https://bil.eecs.yorku.ca/datasets/); [original paper](https://bil.eecs.yorku.ca/wp-content/uploads/2020/01/FoR-Dataset_RR_VT_final.pdf).
- [BUT ReverbDB](https://speech.fit.vut.cz/software/but-speech-fit-reverb-database), *BUT ReverbDB: A Database of Real Room Impulse Responses*, DOI [10.1109/JSTSP.2019.2917582](https://doi.org/10.1109/JSTSP.2019.2917582).
- Snyder, Chen and Povey (2015), [MUSAN: A Music, Speech, and Noise Corpus](https://arxiv.org/abs/1510.08484); [OpenSLR 17](https://www.openslr.org/17).
