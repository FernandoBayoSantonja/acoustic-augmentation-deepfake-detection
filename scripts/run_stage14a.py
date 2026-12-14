"""Post-hoc matched augmented validation; never trains or opens test audio.

Run with --smoke for two existing validation IDs (one per class), deterministic
replay and prediction checks. Full execution uses all 1,000 saved validation IDs.
Outputs must be new: a failed run is retained for inspection, never overwritten.
"""

import sys
from pathlib import Path
_PUBLICATION_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PUBLICATION_ROOT))
sys.path.insert(0, str(_PUBLICATION_ROOT / "scripts"))
import argparse
import csv
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import torch

from src.augmentations import apply_matched_conditions
from src.data import (COMPONENT_STREAMS, CONDITION_COMPONENTS, _preparation_inventories,
                      _development_waveform, _relative_parameters, _check_injected_snr,
                      augmentation_generators)
from src.features import GlobalStandardization, extract_log_mel, standardize_features
from src.train import (CONDITIONS, PROTOCOL, verified_cache, check_marker, digest,
                       atomic_json, atomic_csv, initialize_model, predict_cached,
                       binary_metrics, predictions_rows, mark)

ROOT = Path(__file__).resolve().parents[1]
AUGMENTED = CONDITIONS[1:]


def validation_generators(row):
    """Separate validation namespace; training uses only [42, stream, row]."""
    return {name: np.random.default_rng(np.random.SeedSequence([42, stream, row, 1401]))
            for name, stream in COMPONENT_STREAMS.items()}


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def run(smoke=False, output=None, ffmpeg=None):
    started = time.perf_counter()
    cache = ROOT/'data/processed/stage10_seed42'
    official = ROOT/'results/augmentation_comparison'
    output = (output or ROOT/('results/stage14a_smoke' if smoke else 'results/stage14a_matched_validation')).resolve()
    if (not output.is_relative_to(ROOT/'results') or output == ROOT/'results'
            or output.is_relative_to(official) or official.is_relative_to(output)):
        raise ValueError('Use a separate supplementary directory under results.')
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Output is not empty: {output}; choose a new --output directory.')
    ffmpeg = ffmpeg or os.environ.get('FFMPEG_PATH') or shutil.which('ffmpeg')
    if ffmpeg is None:
        installed = Path(os.environ.get('LOCALAPPDATA', ''))/'Microsoft/WinGet/Packages/Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe/ffmpeg-9.1-full_build/bin/ffmpeg.exe'
        if installed.is_file():
            ffmpeg = str(installed)
    if ffmpeg is None:
        raise FileNotFoundError('Supply --ffmpeg or set FFMPEG_PATH.')
    version = subprocess.run([str(ffmpeg), '-version'], check=True, capture_output=True,
                             text=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)).stdout.splitlines()[0]
    manifest, norm, _, _, hashes = verified_cache(ROOT, cache)
    experiment = json.loads((official/'experiment.json').read_text())
    if experiment['smoke'] or experiment['protocol'] != PROTOCOL or experiment['cache_sha256'] != hashes:
        raise ValueError('Official experiment and verified cache/protocol do not match.')
    if experiment['normalization'] != norm:
        raise ValueError('Frozen normalization differs from the official experiment.')
    for source, expected in experiment['source_sha256'].items():
        if digest(ROOT/source) != expected:
            raise ValueError(f'Official inference source changed: {source}')
    if version != manifest['ffmpeg'] or any(importlib.metadata.version(k) != v for k, v in manifest['software'].items()):
        raise ValueError('Augmentation/feature software differs from training cache.')
    for condition in CONDITIONS:
        if not check_marker(official/condition, 'complete.json'):
            raise ValueError(f'Missing completed official condition: {condition}')
        history = read_csv(official/condition/'training_history.csv')
        if len(history) != 15 or int(history[-1]['epoch']) != 15:
            raise ValueError('Expected final epoch 15 history.')
    official_hashes = {p.relative_to(official).as_posix(): digest(p)
                       for p in official.rglob('*') if p.is_file()}
    indexed = list(enumerate(manifest['validation']))
    if smoke:
        indexed = [next((i, r) for i, r in indexed if r['label'] == label) for label in ('real', 'fake')]
    records = [r for _, r in indexed]
    for record in records:
        expected_parent = (ROOT/'data/raw/for-2sec/for-2seconds/validation'/record['label']).resolve()
        if record['split'] != 'validation' or (ROOT/record['id']).resolve().parent != expected_parent:
            raise ValueError('Only original validation waveforms may be loaded.')
    stats = GlobalStandardization(norm['mean'], norm['std'])
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output/'manifest.json', dict(post_hoc_diagnostic=True, smoke=smoke,
        records=records, original_manifest_rows=[i for i, _ in indexed],
        seed_sequence='[42, component_stream, original_validation_row, 1401]',
        component_streams=COMPONENT_STREAMS, normalization=norm,
        cache_sha256=hashes, official_sha256=official_hashes, ffmpeg=version,
        source_sha256={'run_stage14a.py': digest(Path(__file__))},
        limitations=['One post-hoc realization per existing validation recording; no model selection.',
                    'Training loss uses within-epoch pre-update predictions, not final-checkpoint training inference.',
                    'Source-recording independence remains unverified; test also differs in voice/TTS.']))
    print('Building original training augmentation inventories.', flush=True)
    inventories = _preparation_inventories(ROOT)
    arrays = {c: np.lib.format.open_memmap(output/f'{c}.npy', mode='w+', dtype=np.float32,
                                         shape=(len(records), 64, 201)) for c in AUGMENTED}
    parameters = []
    generation_start = time.perf_counter()
    for position, (row, record) in enumerate(indexed):
        samples = _development_waveform(ROOT, record)
        before = samples.copy()
        waves, draws, achieved = apply_matched_conditions(samples, 16000, *inventories,
                                                         validation_generators(row), ffmpeg)
        np.testing.assert_array_equal(samples, before)
        _check_injected_snr(draws, achieved)
        relative = _relative_parameters(draws, ROOT)
        parameters.append(dict(row=row, id=record['id'], parameters=relative, achieved_snr_db=achieved,
            conditions={c: {k: relative[k] for k in CONDITION_COMPONENTS[c]} for c in AUGMENTED}))
        for condition in AUGMENTED:
            wave = waves[condition]
            if wave.shape != samples.shape or wave.dtype != np.float32 or not np.isfinite(wave).all():
                raise ValueError('Invalid augmented waveform.')
            features = standardize_features(extract_log_mel(wave), stats)
            if features.shape != (64, 201) or features.dtype != np.float32 or not np.isfinite(features).all():
                raise ValueError('Invalid normalized features.')
            arrays[condition][position] = features
        if smoke:
            repeat, repeat_draws, repeat_snr = apply_matched_conditions(samples, 16000, *inventories,
                                                                      validation_generators(row), ffmpeg)
            assert _relative_parameters(repeat_draws, ROOT) == relative and repeat_snr == achieved
            for c in AUGMENTED:
                np.testing.assert_array_equal(waves[c], repeat[c])
                np.testing.assert_array_equal(arrays[c][position], standardize_features(extract_log_mel(repeat[c]), stats))
            training_rngs, valid_rngs = augmentation_generators(42, row), validation_generators(row)
            for key in COMPONENT_STREAMS:
                assert not np.array_equal(training_rngs[key].integers(0, 2**32, 8), valid_rngs[key].integers(0, 2**32, 8))
        if (position+1) % 100 == 0:
            print(f'Generated {position+1}/{len(records)} validation recordings, five matched conditions.', flush=True)
    for array in arrays.values():
        array.flush()
    atomic_json(output/'augmentation_parameters.json', parameters)
    generation_seconds = time.perf_counter()-generation_start
    metrics, predictions, comparison = [], [], []
    labels = [PROTOCOL['labels'][r['label']] for r in records]
    inference_start = time.perf_counter()
    for condition in AUGMENTED:
        model = initialize_model()
        model.load_state_dict(torch.load(official/condition/'final.pt', map_location='cpu', weights_only=True))
        logits = predict_cached(model, arrays[condition])
        if smoke:
            np.testing.assert_array_equal(logits, predict_cached(model, arrays[condition]))
        metrics.append(dict(condition=condition, split='matched_augmented_validation', **binary_metrics(labels, logits)))
        predictions.extend(predictions_rows(condition, 'matched_augmented_validation', records, logits))
        historical = {r['split']: r for r in read_csv(official/condition/'metrics.csv')}
        last = read_csv(official/condition/'training_history.csv')[-1]
        combined = dict(condition=condition, epoch=15, training_loss=last['train_log_loss'],
                        matched_validation_count=len(records), post_hoc_diagnostic=True, smoke=smoke)
        for prefix, values in [('clean_validation', historical['validation']),
                               ('matched_augmented_validation', metrics[-1]), ('rerecorded_test', historical['test'])]:
            combined.update({f'{prefix}_{k}': values[k] for k in metrics[-1] if k not in ('condition', 'split')})
        comparison.append(combined)
        print(f'Evaluated saved final checkpoint: {condition}', flush=True)
    atomic_csv(output/'metrics.csv', metrics)
    atomic_csv(output/'predictions.csv', predictions)
    atomic_csv(output/'comparison.csv', comparison)
    atomic_json(output/'confusion_matrices.json', dict(label_order=['real', 'fake'],
        rows='true', columns='predicted', threshold=0.5,
        matrices={r['condition']: [[r['tn'], r['fp']], [r['fn'], r['tp']]] for r in metrics}))
    for relative, expected in official_hashes.items():
        if digest(official/relative) != expected:
            raise RuntimeError('Official artifacts changed during diagnostic execution.')
    atomic_json(output/'report.json', dict(status='passed', post_hoc_diagnostic=True, smoke=smoke,
        validation_recordings=len(records), augmented_predictions=len(predictions),
        official_artifacts_unchanged=True, test_audio_access=False, retraining=False,
        deterministic_replay_checked=smoke, generation_seconds=generation_seconds,
        inference_and_export_seconds=time.perf_counter()-inference_start,
        total_seconds=time.perf_counter()-started))
    mark(output, 'complete.json', [p.name for p in output.iterdir() if p.is_file()])
    print(f'Completed supplementary diagnostic: {output}', flush=True)


if __name__ == '__main__':
    from atomic_write_retry import legacy_layout
    with legacy_layout(_PUBLICATION_ROOT):
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--smoke', action='store_true')
        parser.add_argument('--output', type=Path)
        parser.add_argument('--ffmpeg')
        args = parser.parse_args()
        run(args.smoke, args.output, args.ffmpeg)
