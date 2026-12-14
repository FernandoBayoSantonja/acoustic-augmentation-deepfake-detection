# Experimental Results

This directory contains the saved experimental evidence for the acoustic augmentation and device diversity studies. For the research question, main findings and reproduction instructions, see the [root README](../README.md).

## Results guide

| Location | Contents |
|---|---|
| [augmentation_comparison/](augmentation_comparison/) | Baseline, room, noise, devices, Opus and full-chain experiments: metrics, predictions, learning histories, configurations and runtimes (seed 42). |
| [augmentation_validation_slide10/](augmentation_validation_slide10/) | Numerical and functional validation of the acoustic transformations. |
| [stage14a_matched_validation/](stage14a_matched_validation/) | Post-hoc evaluation on the same 1,000 validation recordings, augmented separately for each trained model. No matched baseline result is available. |
| [stage14b_analysis/](stage14b_analysis/) | Consolidated metrics, prediction coverage, score distributions, confusion matrices and threshold sensitivity. |
| [figures/stage14b/](figures/stage14b/) | Saved learning curves, ROC curves and other diagnostic figures in PNG and PDF. |
| [device_diversity/](device_diversity/) | Synthetic device inventories, assignments and experimental results for K = 1, 10, 100, 1,000 and 4,000, with baseline references. |
| [device_diversity/k10_investigation/](device_diversity/k10_investigation/) | Post-hoc analysis of device parameters, frequency responses, filtering severity, bandwidth, group delay and test logits. |
| [augmentation_runtime.csv](augmentation_runtime.csv) | Acoustic augmentation runtime benchmarks. |
| [model_runtime.json](model_runtime.json) | Model runtime benchmarks. |
| [stage12_validation.json](stage12_validation.json) | Model implementation validation. |

## Key analysis files

- [All saved metrics](stage14b_analysis/all_saved_metrics.csv)
- [ROC-AUC and EER](stage14b_analysis/saved_eer_auc.csv)
- [Confusion matrix counts](stage14b_analysis/all_confusion_counts.csv)
- [Fixed operating points](stage14b_analysis/fixed_operating_points.csv)
- [Threshold sensitivity](stage14b_analysis/threshold_sensitivity.csv)
- [Device inventory](device_diversity/inventory.json)
- [Device filtering statistics](device_diversity/k10_investigation/filtering_statistics.csv) and [descriptor definitions](device_diversity/k10_investigation/definitions.json)

For methodology, parameter ranges and further analysis, see the [notebooks](../notebooks/) and [processed metadata](../data/processed/).

## Interpretation

- Fixed-threshold classification uses probability 0.5 (logit zero), with fake as the positive class. Threshold sensitivity is descriptive; no test-optimized threshold is selected.
- Learning-loss curves report within-epoch pre-update training metrics, not final-checkpoint inference.
- Matched validation and the K=10 investigation are post-hoc. Device inventories are nested synthetic parameter sets, not measured physical devices. K=4,000 reuses the original devices experiment.
- The single-seed design, unverified source-recording independence and additional distribution differences limit causal conclusions. See the root README for the full limitations.
- Codec correlation lag is content-dependent and must not be interpreted as buffering latency or a universal waveform shift. Device response validation and inventory analysis use different magnitude floors.

## Provenance and reproducibility

Saved numerical results and recording identities are preserved. Historical paths and hashes may refer to the original experiment layout or excluded artifacts. The completed run reports take precedence over historical recovery notes.

Raw audio, checkpoints, feature caches and large response arrays are excluded. Response arrays can be regenerated from retained filter parameters. This publication is not a resumable historical experiment directory; follow the root README to reproduce experiments in a fresh workspace. Saved-prediction metric checks do not constitute independent model inference or full experimental reproduction.
