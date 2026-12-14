"""Run the unchanged diversity protocol with bounded Windows commit retries.

Default resumes the full experiment. --validate-recovery performs lightweight
fault-injection and read-only restart checks, never training or inference.
"""

import sys
from pathlib import Path
_PUBLICATION_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PUBLICATION_ROOT))
sys.path.insert(0, str(_PUBLICATION_ROOT / "scripts"))
import argparse
import ctypes
import json
import os
from pathlib import Path
import tempfile
import time
from unittest.mock import patch

import numpy as np
import torch

from atomic_write_retry import atomic_write_retries, replace_with_retry, DELAYS
import run_diversity as d


def validate_recovery():
    started = time.perf_counter()
    root = d.ROOT
    results = root/'results/device_diversity'
    data = root/'data/processed/diversity/full'
    # Snapshot every existing experiment file, including uncommitted .tmp files.
    before = {p: d.digest(p) for directory in (results, data) for p in directory.rglob('*') if p.is_file()}
    ctx = d.preflight(False)
    assert d.check_marker(results, 'inventory_complete.json')
    inventory, assignments = d.stage_inventory(ctx, data, results)
    def forbidden(*args, **kwargs):
        raise AssertionError('Validation attempted training, augmentation or inference.')
    with patch.object(d, 'train_epoch', forbidden), patch.object(d, 'apply_device_effects', forbidden), patch.object(d, 'predict_cached', forbidden):
        assert d.prepare_test(ctx, data) == data/'evaluation_features'
        for k in (1, 10, 100):
            assert d.check_marker(data/f'k_{k}', 'complete.json')
            assert d.check_marker(results/f'k_{k}', 'trained.json')
            array = d.prepare_features(ctx, data, results, inventory, assignments, k)
            assert d.train_model(ctx, results, k, array) == results/f'k_{k}'
            assert len(d.read_csv(results/f'k_{k}/training_history.csv')) == 15
            if k in (1, 10):
                d.evaluate_model(ctx, results/f'k_{k}', k, data/'evaluation_features')
    target = results/'k_100/rerecorded_test'
    progress = d.read_json(target/'inference_progress.json')
    committed = len(progress['logits'])
    assert 0 < committed < len(ctx['test']) and np.isfinite(progress['logits']).all()
    expected = np.load(data/'evaluation_features'/f'{committed:04d}.npy', allow_pickle=False)
    class StopBeforeInference(Exception):
        pass
    def stop(model, features, batch_size):
        assert batch_size == 1
        np.testing.assert_array_equal(features[0], expected)
        raise StopBeforeInference()
    # Actual resume dispatcher, stopped at its first missing prediction, before
    # inference or a progress write. Existing clean/matched domains must skip.
    with patch.object(d, 'predict_cached', stop):
        try:
            d.evaluate_model(ctx, results/'k_100', 100, data/'evaluation_features')
        except StopBeforeInference:
            pass
        else:
            raise AssertionError('Expected to stop before the next test prediction.')

    original_replace = os.replace
    fault_checks = []
    with tempfile.TemporaryDirectory(prefix='diversity_atomic_retry_') as temporary:
        folder = Path(temporary)
        source, destination = folder/'source.tmp', folder/'destination'
        def windows_error(code):
            error = PermissionError('Injected Windows file lock')
            error.winerror = code
            return error
        for code in (5, 32, 33):
            source.write_bytes(b'new'); destination.write_bytes(b'old')
            calls, delays = [], []
            def transient(*args, **kwargs):
                calls.append(1)
                if len(calls) <= 3:
                    assert destination.read_bytes() == b'old'
                    raise windows_error(code)
                return original_replace(*args, **kwargs)
            replace_with_retry(source, destination, replace=transient, sleep=delays.append)
            assert len(calls) == 4 and delays == list(DELAYS[:3]) and destination.read_bytes() == b'new'
            fault_checks.append(f'Windows {code}: recovery passed')
        source.write_bytes(b'pending'); destination.write_bytes(b'committed')
        calls, delays = [], []
        def persistent(*args, **kwargs):
            calls.append(1)
            raise windows_error(5)
        try:
            replace_with_retry(source, destination, replace=persistent, sleep=delays.append)
        except PermissionError:
            pass
        else:
            raise AssertionError('Persistent lock should be surfaced.')
        assert len(calls) == 8 and delays == list(DELAYS)
        assert source.read_bytes() == b'pending' and destination.read_bytes() == b'committed'
        calls.clear(); delays.clear()
        def nontransient(*args, **kwargs):
            calls.append(1)
            raise FileNotFoundError('Not a transient lock')
        try:
            replace_with_retry(source, destination, replace=nontransient, sleep=delays.append)
        except FileNotFoundError:
            pass
        assert len(calls) == 1 and not delays

        # Exercise every existing atomic writer through the same adapter.
        writers = [lambda: d.atomic_json(folder/'value.json', {'value': 1}),
                   lambda: d.atomic_csv(folder/'value.csv', [{'value': 1}]),
                   lambda: d.save_npy(folder/'value.npy', np.array([1.])),
                   lambda: d.save_torch(folder/'value.pt', {'value': torch.tensor([1.])})]
        for writer in writers:
            calls = []
            def once(*args, **kwargs):
                calls.append(1)
                if len(calls) == 1:
                    raise windows_error(5)
                return original_replace(*args, **kwargs)
            with patch.object(os, 'replace', once):
                with atomic_write_retries():
                    writer()
            assert len(calls) == 2
        assert json.loads((folder/'value.json').read_text()) == {'value': 1}
        assert d.read_csv(folder/'value.csv') == [{'value': '1'}]
        np.testing.assert_array_equal(np.load(folder/'value.npy'), [1.])
        assert torch.load(folder/'value.pt', weights_only=True)['value'].item() == 1

        # Real Windows denied-delete sharing lock, released at the first backoff.
        real_windows_lock = False
        if os.name == 'nt':
            kernel = ctypes.WinDLL('kernel32', use_last_error=True)
            kernel.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_ulong, ctypes.c_ulong,
                ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p]
            kernel.CreateFileW.restype = ctypes.c_void_p
            kernel.CloseHandle.argtypes = [ctypes.c_void_p]
            handle = kernel.CreateFileW(str(destination), 0x80000000, 1, None, 3, 0, None)
            assert handle not in (None, ctypes.c_void_p(-1).value)
            released = []
            def release(delay):
                assert kernel.CloseHandle(handle)
                released.append(delay)
            try:
                replace_with_retry(source, destination, replace=original_replace, sleep=release)
            finally:
                if not released:
                    kernel.CloseHandle(handle)
            assert released == [DELAYS[0]] and destination.read_bytes() == b'pending'
            real_windows_lock = True
    assert os.replace is original_replace
    after = {p: d.digest(p) for directory in (results, data) for p in directory.rglob('*') if p.is_file()}
    assert before == after
    for relative, expected_hash in ctx['protected'].items():
        assert d.digest(root/relative) == expected_hash
    report = dict(status='passed', committed_k100_test_predictions=committed,
        next_test_row_zero_based=committed, total_test_recordings=len(ctx['test']),
        remaining_k100_test_predictions=len(ctx['test'])-committed,
        completed_models_reused=[1,10,100], valid_feature_caches_reused=[1,10,100],
        original_and_experiment_artifacts_unchanged=True, existing_experiment_files_checked=len(before),
        training_performed=False, inference_performed=False, features_generated=False,
        transient_fault_tests=fault_checks, persistent_lock_attempts=8, maximum_backoff_seconds=sum(DELAYS),
        nontransient_error_immediate=True, atomic_writers_verified=['JSON','CSV','NumPy','PyTorch'],
        real_windows_sharing_lock_verified=real_windows_lock,
        source_sha256={p:d.digest(root/p) for p in ('atomic_write_retry.py','run_diversity_resumable.py')},
        seconds=time.perf_counter()-started,
        temporary_file_policy='Existing interrupted .tmp retained; committed JSON is authoritative. Uncommitted inference is recomputed on restart.')
    output = root/'results/device_diversity/recovery_validation'
    output.mkdir(exist_ok=True)
    with atomic_write_retries():
        d.atomic_json(output/'report.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    from atomic_write_retry import legacy_layout
    with legacy_layout(_PUBLICATION_ROOT):
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--validate-recovery', action='store_true')
        arguments = parser.parse_args()
        if arguments.validate_recovery:
            validate_recovery()
        else:
            with atomic_write_retries():
                d.run_pipeline()
