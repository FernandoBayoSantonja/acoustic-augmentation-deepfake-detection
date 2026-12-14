# Data acquisition and preparation

No raw datasets, audio, archives or feature arrays are distributed.

## Datasets

| Resource | Acquisition/version | License and citation |
|---|---|---|
| FoR | [York official page](https://bil.eecs.yorku.ca/datasets/): download `for-2sec.tar.gz` and `for-rerec.tar.gz`; no release/checksum identifier was established for these local downloads | The official page provides downloads and origins but no explicit overall redistribution license. Rights remain unresolved; do not infer permission from public availability. Cite the [original paper](https://bil.eecs.yorku.ca/wp-content/uploads/2020/01/FoR-Dataset_RR_VT_final.pdf). |
| BUT ReverbDB | [Official page](https://speech.fit.vut.cz/software/but-speech-fit-reverb-database), `BUT_ReverbDB_rel_19_06_RIR-Only.tgz` | CC BY 4.0 per official page; cite [DOI 10.1109/JSTSP.2019.2917582](https://doi.org/10.1109/JSTSP.2019.2917582) and the dataset page. |
| MUSAN | [OpenSLR 17](https://www.openslr.org/17), `musan.tar.gz`; no additional release number established locally | OpenSLR lists CC BY 4.0. Retain upstream per-source LICENSE/README attribution and inspect component terms when redistributing. Cite Snyder, Chen and Povey (2015), [arXiv:1510.08484](https://arxiv.org/abs/1510.08484). |

## Preparation

Download the archives, retain upstream notices and inspect their contents (`tar -tf archive`) before extraction. Create the required directories and extract without renaming recordings or altering supplied splits. Match the following layout:

```text
data/raw/
├── for-2sec/for-2seconds/{training,validation,testing}/{real,fake}/*.wav
├── for-rerec/for-rerecorded/{training,validation,testing}/{real,fake}/*.wav
├── BUT_ReverbDB_rel_19_06_RIR-Only/<room>/<session and microphone folders>/RIR/*.wav
└── musan/{music,noise,speech}/<source>/*.wav
```

For example, extract FoR-2sec using `tar -xzf for-2sec.tar.gz -C data/raw/for-2sec`. Apply the equivalent procedure to FoR-rerec. Extract BUT and MUSAN under `data/raw` if their archives already contain the resource root.

## Experimental splits

| Dataset | Split | Recordings | Per class |
|---|---|---:|---:|
| FoR-2sec | Training | 4,000 | 2,000 |
| FoR-2sec | Validation | 1,000 | 500 |
| FoR-rerec | Testing | 816 | 408 |

Other splits were unused. Training and validation use deterministic class-balanced selection with seed 42; the entire rerecorded testing split is used. The saved manifest defines the exact recording IDs and order.

Room augmentation uses 2,325 eligible RIRs across nine rooms, sampling room then file uniformly. MUSAN sampling selects category and file uniformly, then a valid segment after resampling. The full chain shares component draws with individual augmentations.

## Retained metadata

- [`processed/stage10_seed42/`](processed/stage10_seed42/): recording manifest, normalization, sampled parameters and preparation report.
- [`processed/diversity/full/`](processed/diversity/full/): completion metadata and preparation timings.
- [`../results/device_diversity/`](../results/device_diversity/): device inventories and assignments.

See [`../src/data.py`](../src/data.py) and the [results guide](../results/README.md) for implementation and experimental evidence. Feature arrays and recovery state are excluded.

## Limitations and rights

Original archive hashes were not retained. File-level independence between FoR-2sec and FoR-rerec is unverified; different identifiers and waveforms do not establish independence. Voice and TTS differences accompany acoustic differences. Retained metadata does not grant redistribution rights to upstream material.

## Optional notebook environment

After installing the pinned requirements as described in the [root README](../README.md), install `jupyterlab` and `ipykernel` if notebook reexecution is needed (`python -m pip install jupyterlab ipykernel`). These optional dependencies are not part of the verified original environment; fresh installation remains untested.
