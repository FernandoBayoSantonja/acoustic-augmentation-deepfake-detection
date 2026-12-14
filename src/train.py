"""Matched CPU experiments, binary metrics and resumable condition outputs."""

import csv
import hashlib
import io
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from scipy.special import expit

from .model import AudioDeepfakeCNN

CONDITIONS = ("baseline", "room", "noise", "devices", "opus", "full_chain")
PROTOCOL = dict(seed=42, epochs=15, batch_size=64, cpu_threads=4,
                learning_rate=0.001, weight_decay=0, threshold=0.5,
                labels={"real": 0, "fake": 1}, checkpoint="final_epoch")


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_csv(path, rows):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def binary_metrics(labels, logits):
    """Tie-aware empirical ROC; EER linearly interpolates FPR/FNR crossing.

    Positive class is synthetic. Log loss uses logits for numerical stability.
    Threshold 0.5 corresponds to logit >= 0, including exact ties as positive.
    """
    y, z = np.asarray(labels), np.asarray(logits, dtype=np.float64)
    if y.ndim != 1 or y.shape != z.shape or not len(y) or not np.isfinite(z).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected aligned finite logits and binary labels.")
    positives, negatives = int(y.sum()), int((1 - y).sum())
    if not positives or not negatives:
        raise ValueError("ROC-AUC/EER require both classes.")
    order = np.argsort(-z, kind="stable")
    sorted_y, scores = y[order], z[order]
    ends = np.r_[np.flatnonzero(np.diff(scores)), len(y) - 1]
    tp = np.r_[0, np.cumsum(sorted_y)[ends]]
    fp = np.r_[0, (ends + 1) - np.cumsum(sorted_y)[ends]]
    tpr, fpr = tp / positives, fp / negatives
    fnr = 1 - tpr
    crossing = int(np.flatnonzero(fpr >= fnr)[0])
    left = crossing - 1
    fraction = (fnr[left] - fpr[left]) / ((fpr[crossing] - fnr[crossing]) - (fpr[left] - fnr[left]))
    eer = fpr[left] + fraction * (fpr[crossing] - fpr[left])
    predicted = z >= 0
    tn = int(np.sum((y == 0) & ~predicted))
    false_positive = int(np.sum((y == 0) & predicted))
    false_negative = int(np.sum((y == 1) & ~predicted))
    true_positive = int(np.sum((y == 1) & predicted))
    return dict(roc_auc=float(np.trapezoid(tpr, fpr)), eer=float(eer),
                accuracy=float(np.mean(predicted == y)),
                log_loss=float(np.mean(np.logaddexp(0, z) - y * z)),
                tn=tn, fp=false_positive, fn=false_negative, tp=true_positive)


def initialize_model():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    return AudioDeepfakeCNN().cpu()


def epoch_order(count, epoch):
    return np.random.default_rng(np.random.SeedSequence([42, epoch])).permutation(count)


def train_epoch(model, features, labels, optimizer, epoch, batch_size=64):
    model.train()
    order = epoch_order(len(labels), epoch)
    predictions = np.empty(len(labels), dtype=np.float64)
    criterion = torch.nn.BCEWithLogitsLoss()
    for start in range(0, len(order), batch_size):
        indices = order[start:start + batch_size]
        x = torch.from_numpy(np.array(features[indices], dtype=np.float32, copy=True))[:, None]
        y = torch.from_numpy(labels[indices].astype(np.float32))
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite training loss.")
        loss.backward()
        if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()):
            raise RuntimeError("Nonfinite or missing gradient.")
        optimizer.step()
        predictions[indices] = logits.detach().numpy()
    return binary_metrics(labels, predictions), hashlib.sha256(order.astype('<i8').tobytes()).hexdigest()


def predict_cached(model, features, batch_size=64):
    model.eval()
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            x = torch.from_numpy(np.array(features[start:start + batch_size], dtype=np.float32, copy=True))[:, None]
            predictions.extend(model(x).tolist())
    return np.asarray(predictions)


def predict_native(model, root, records, statistics):
    """Load one native-duration waveform at a time; no cropping or batch padding."""
    from .data import load_waveform, resample_waveform
    from .features import extract_log_mel, standardize_features
    model.eval()
    logits = []
    with torch.inference_mode():
        for index, record in enumerate(records):
            samples, rate = load_waveform(Path(root) / record['id'])
            samples = resample_waveform(samples, rate, 16000)
            features = standardize_features(extract_log_mel(samples), statistics)
            logits.append(float(model(torch.from_numpy(features)[None, None]).item()))
            if (index + 1) % 500 == 0:
                print(f"Evaluated {index + 1}/{len(records)} native recordings", flush=True)
    return np.asarray(logits)


def test_inventory(root):
    """Called only by official execution, never by development smoke validation."""
    base = Path(root) / "data/raw/for-rerec"
    directories = [p for p in base.rglob('testing') if p.is_dir()]
    if len(directories) != 1:
        raise ValueError("Expected exactly one official for-rerec/testing directory.")
    records = []
    for label in ('real', 'fake'):
        paths = sorted((directories[0] / label).glob('*.wav'))
        if not paths:
            raise ValueError(f"No primary test recordings for {label}.")
        records.extend(dict(id=p.relative_to(root).as_posix(), label=label) for p in paths)
    return records


def verified_cache(root, cache, smoke=False):
    """Read verified artifacts only; never regenerate or replay augmentation."""
    manifest = json.loads((cache / 'manifest.json').read_text())
    report = json.loads((cache / 'report.json').read_text())
    normalization = json.loads((cache / 'normalization.json').read_text())
    if report['status'] != 'complete_and_verified' or report['validation']['status'] != 'passed':
        raise ValueError('Stage 10 successful exhaustive verification is required.')
    if not smoke and (manifest['counts'] != {'training': 4000, 'validation': 1000} or manifest['seed'] != 42):
        raise ValueError('Official experiments require the approved 4000/1000 seed-42 cache.')
    for source in ('src/data.py', 'src/features.py', 'src/augmentations.py'):
        if digest(root / source) != manifest['source_sha256'][source]:
            raise ValueError(f'Preparation source changed: {source}')
    # The runner is intentionally extended in Stage 13; its old Stage 10 hash
    # is retained in the manifest, not treated as a changed waveform transform.
    if normalization['fit_ids'] != [r['id'] for r in manifest['training']] or not normalization['frozen']:
        raise ValueError('Invalid frozen normalization provenance.')
    arrays, labels = {}, {}
    for split in ('training', 'validation'):
        records = manifest[split]
        labels[split] = np.array([PROTOCOL['labels'][r['label']] for r in records], dtype=np.int64)
        if np.bincount(labels[split], minlength=2).tolist() != [len(records)//2]*2:
            raise ValueError('Unbalanced selected split.')
        if len({r['id'] for r in records}) != len(records) or any(f'/{split}/' not in r['id'] for r in records):
            raise ValueError('Invalid split IDs.')
    paths = {name: cache / f'training/{name}.npy' for name in CONDITIONS}
    paths['validation'] = cache / 'validation/clean.npy'
    for name, path in paths.items():
        values = np.load(path, mmap_mode='r', allow_pickle=False)
        count = len(labels['validation' if name == 'validation' else 'training'])
        if values.dtype != np.float32 or values.shape != (count, 64, 201):
            raise ValueError(f'Invalid cached array: {name}')
        for chunk in range(0, count, 64):
            if not np.isfinite(values[chunk:chunk+64]).all():
                raise ValueError(f'Nonfinite features: {name}')
        arrays[name] = values
    hashes = {str(p.relative_to(cache)): digest(p) for p in [*paths.values(), cache/'manifest.json', cache/'normalization.json', cache/'report.json', cache/'augmentation_parameters.json']}
    return manifest, normalization, arrays, labels, hashes


def predictions_rows(condition, split, records, logits):
    if len(records) != len(logits) or not np.isfinite(logits).all():
        raise ValueError('Invalid predictions.')
    return [dict(condition=condition, split=split, recording_id=r['id'],
                 label=PROTOCOL['labels'][r['label']], logit=float(z),
                 probability=float(expit(z)), prediction=int(z >= 0)) for r, z in zip(records, logits)]


def check_marker(directory, name):
    path = directory / name
    if not path.exists():
        return False
    marker = json.loads(path.read_text())
    if any(not (directory/p).is_file() or digest(directory/p) != value for p, value in marker['sha256'].items()):
        raise ValueError(f'Corrupt completed artifacts: {directory}')
    return True


def mark(directory, name, files):
    atomic_json(directory/name, {'sha256': {p: digest(directory/p) for p in files}})


def aggregate(output):
    metrics, histories, predictions, runtimes = [], [], [], []
    for condition in CONDITIONS:
        directory = output / condition
        if not check_marker(directory, 'complete.json'):
            continue
        for filename, target in [('metrics.csv', metrics), ('training_history.csv', histories),
                                 ('predictions.csv', predictions), ('runtimes.csv', runtimes)]:
            with (directory/filename).open(newline='', encoding='utf-8') as stream:
                target.extend(csv.DictReader(stream))
    for filename, rows in [('metrics.csv', metrics), ('training_history.csv', histories),
                           ('predictions.csv', predictions), ('runtimes.csv', runtimes)]:
        if rows:
            atomic_csv(output/filename, rows)


def run_suite(root, cache, output, *, smoke=False):
    """Run/resume six conditions; smoke uses only the saved development IDs."""
    from .features import GlobalStandardization
    root, cache, output = Path(root).resolve(), Path(cache).resolve(), Path(output).resolve()
    if not output.is_relative_to(root/'results') or output == root/'results':
        raise ValueError('Choose a dedicated results subdirectory.')
    manifest, norm, arrays, labels, hashes = verified_cache(root, cache, smoke)
    epochs = 1 if smoke else 15
    records = manifest['validation'] if smoke else test_inventory(root)
    split = 'development_native_smoke' if smoke else 'test'
    config = dict(protocol={**PROTOCOL, 'epochs': epochs}, smoke=smoke, cache_sha256=hashes,
                  normalization=norm, evaluation_records=records,
                  source_sha256={p: digest(root/p) for p in ('src/train.py', 'src/model.py', 'src/features.py', 'src/data.py', 'run_experiments.py')},
                  torch=torch.__version__, numpy=np.__version__)
    output.mkdir(parents=True, exist_ok=True)
    if (output/'experiment.json').exists():
        if json.loads((output/'experiment.json').read_text()) != config:
            raise ValueError('Experiment configuration/source/cache changed; use a new output directory.')
    elif any(output.iterdir()):
        raise ValueError('Nonempty output without experiment provenance.')
    else:
        atomic_json(output/'experiment.json', config)
    stats = GlobalStandardization(norm['mean'], norm['std'])
    for condition in CONDITIONS:
        directory = output/condition
        directory.mkdir(exist_ok=True)
        if check_marker(directory, 'complete.json'):
            print(f'Skipping completed {condition}', flush=True)
            continue
        model = initialize_model()
        if not check_marker(directory, 'trained.json'):
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0)
            history = []
            start_training = time.perf_counter()
            initialization = hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
            for epoch in range(1, epochs+1):
                start = time.perf_counter()
                train_metrics, order_hash = train_epoch(model, arrays[condition], labels['training'], optimizer, epoch)
                training_seconds = time.perf_counter()-start
                start = time.perf_counter()
                logits = predict_cached(model, arrays['validation'])
                validation_metrics = binary_metrics(labels['validation'], logits)
                validation_seconds = time.perf_counter()-start
                history.append(dict(condition=condition, epoch=epoch,
                    **{f'train_{k}': v for k, v in train_metrics.items()},
                    **{f'validation_{k}': v for k, v in validation_metrics.items()},
                    training_seconds=training_seconds, validation_seconds=validation_seconds,
                    initialization_sha256=initialization, batch_order_sha256=order_hash))
                atomic_csv(directory/'training_history.csv', history)
                print(f'{condition}: epoch {epoch}/{epochs}, train loss {train_metrics["log_loss"]:.4f}, validation loss {validation_metrics["log_loss"]:.4f}', flush=True)
            torch.save(model.state_dict(), directory/'final.pt.tmp')
            os.replace(directory/'final.pt.tmp', directory/'final.pt')
            atomic_json(directory/'training_runtime.json', {'training_and_validation_wall_seconds': time.perf_counter()-start_training})
            mark(directory, 'trained.json', ['final.pt', 'training_history.csv', 'training_runtime.json'])
        model.load_state_dict(torch.load(directory/'final.pt', map_location='cpu', weights_only=True))
        start = time.perf_counter()
        valid_logits = predict_cached(model, arrays['validation'])
        evaluation_logits = predict_native(model, root, records, stats)
        evaluation_seconds = time.perf_counter()-start
        metrics = []
        predictions = []
        for name, selected, z in [('validation', manifest['validation'], valid_logits), (split, records, evaluation_logits)]:
            y = [PROTOCOL['labels'][r['label']] for r in selected]
            metrics.append(dict(condition=condition, split=name, **binary_metrics(y, z)))
            predictions.extend(predictions_rows(condition, name, selected, z))
        atomic_csv(directory/'metrics.csv', metrics)
        atomic_csv(directory/'predictions.csv', predictions)
        atomic_json(directory/'confusion_matrices.json', {r['split']: [[r['tn'], r['fp']], [r['fn'], r['tp']]] for r in metrics})
        runtime = json.loads((directory/'training_runtime.json').read_text())
        atomic_csv(directory/'runtimes.csv', [dict(condition=condition, **runtime, final_evaluation_seconds=evaluation_seconds,
             total_condition_seconds=runtime['training_and_validation_wall_seconds']+evaluation_seconds)])
        mark(directory, 'complete.json', ['final.pt', 'training_history.csv', 'training_runtime.json', 'metrics.csv', 'predictions.csv', 'confusion_matrices.json', 'runtimes.csv'])
        aggregate(output)
        print(f'Completed and saved {condition}', flush=True)
    aggregate(output)
    return output
