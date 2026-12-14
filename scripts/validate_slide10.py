"""Complete slide-10 validation without changing experimental artifacts.

Retrieves exhaustive Stage 10 noise and full-chain validity evidence. Computes
100 independent direct-convolution comparisons, 4,000 device response comparisons
and 4,000 original-configuration Opus count/correlation measurements. No models.
"""

import sys
from pathlib import Path
_PUBLICATION_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PUBLICATION_ROOT))
sys.path.insert(0, str(_PUBLICATION_ROOT / "scripts"))
import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import traceback

import numpy as np
from scipy.signal import convolve, correlate, correlation_lags

from src.augmentations import (apply_rir, load_rir, apply_speaker, apply_microphone,
    apply_opus, sample_opus_bitrate, sample_device_parameters, build_rir_inventory,
    sample_rir_path)
from src.data import augmentation_generators, _development_waveform
from src.features import extract_log_mel, standardize_features, GlobalStandardization

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT/'data/processed/stage10_seed42'
FS = 16000
IMPULSE_SAMPLES = 65536
MAGNITUDE_FLOOR = 1e-6


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path, data):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    os.replace(temporary, path)


def save_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def theoretical_device(frequencies, parameters):
    """Independent analog prototypes evaluated through a prewarped bilinear map.

    No SciPy design/SOS coefficients, sosfreqz or pipeline response arrays used.
    For r=tan(pi*f/fs)/tan(pi*fc/fs), Butterworth LP=1/D and HP=-r^2/D,
    D=1-r^2+j*sqrt(2)*r. Peaking EQ uses the independent analog prototype
    (1-r^2+j*r*A/Q)/(1-r^2+j*r/(A*Q)), A=10^(gain/40).
    The band-pass cascade is exactly zero at DC and Nyquist in the ideal model.
    """
    response = np.zeros(frequencies.shape, dtype=np.complex128)
    interior = (frequencies > 0) & (frequencies < FS/2)
    warped = np.tan(np.pi*frequencies[interior]/FS)
    hp = warped/np.tan(np.pi*parameters['highpass_hz']/FS)
    lp = warped/np.tan(np.pi*parameters['lowpass_hz']/FS)
    peak = warped/np.tan(np.pi*parameters['peak_hz']/FS)
    amplitude = 10.**(parameters['peak_gain_db']/40.)
    q = parameters['q']
    response[interior] = ((-hp**2)/(1-hp**2+1j*np.sqrt(2)*hp)
        /(1-lp**2+1j*np.sqrt(2)*lp)
        *(1-peak**2+1j*peak*amplitude/q)/(1-peak**2+1j*peak/(amplitude*q)))
    return response


def response_error(impulse_response, theoretical, frequencies):
    actual = np.abs(np.fft.rfft(impulse_response.astype(np.float64)))
    reference = np.abs(theoretical)
    errors = np.abs(20*np.log10(np.maximum(actual, MAGNITUDE_FLOOR))
                    -20*np.log10(np.maximum(reference, MAGNITUDE_FLOOR)))
    if not np.isfinite(errors).all():
        raise ValueError('Nonfinite frequency-response error.')
    index = int(np.argmax(errors))
    return dict(max_absolute_error_db=float(errors[index]), worst_frequency_hz=float(frequencies[index]),
        measured_gain_db=float(20*np.log10(max(actual[index], MAGNITUDE_FLOOR))),
        theoretical_gain_db=float(20*np.log10(max(reference[index], MAGNITUDE_FLOOR))),
        measured_floored_bins=int(np.sum(actual < MAGNITUDE_FLOOR)),
        theoretical_floored_bins=int(np.sum(reference < MAGNITUDE_FLOOR)),
        last_1024_samples_max=float(np.max(np.abs(impulse_response[-1024:]))))


def run(output, ffmpeg):
    started = time.perf_counter()
    output = output.resolve()
    if output != ROOT/'results/augmentation_validation_slide10':
        raise ValueError('This audit writes exclusively to results/augmentation_validation_slide10.')
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Validation output already exists; preserve it instead of overwriting.')
    # Preflight is read-only and completes before allocating a results directory.
    manifest, parameters = read_json(CACHE/'manifest.json'), read_json(CACHE/'augmentation_parameters.json')
    prior = read_json(CACHE/'report.json')
    official = read_json(ROOT/'results/augmentation_comparison/experiment.json')
    normalization = read_json(CACHE/'normalization.json')
    assert manifest['seed'] == 42 and manifest['counts'] == {'training':4000, 'validation':1000}
    assert prior['status'] == 'complete_and_verified' and prior['validation']['status'] == 'passed'
    assert prior['validation']['training_recordings'] == 4000
    assert prior['validation']['reproducibility'] == 'bit-identical exhaustive replay'
    assert 'full_chain' in prior['validation']['conditions']
    assert normalization == official['normalization'] and normalization['frozen']
    assert len(parameters) == len(manifest['training']) == 4000
    assert len({r['id'] for r in manifest['training']}) == 4000
    assert [sum(r['label'] == c for r in manifest['training']) for c in ('real','fake')] == [2000,2000]
    assert normalization['fit_ids'] == [r['id'] for r in manifest['training']]
    for relative, expected in official['cache_sha256'].items():
        if digest(CACHE/relative) != expected:
            raise ValueError(f'Official cache hash mismatch: {relative}')
    for relative in ('src/augmentations.py','src/data.py','src/features.py'):
        if digest(ROOT/relative) != manifest['source_sha256'][relative]:
            raise ValueError(f'Preparation source changed: {relative}')
    for name, version in manifest['software'].items():
        assert importlib.metadata.version(name) == version, f'Software changed: {name}'
    ffmpeg = ffmpeg or os.environ.get('FFMPEG_PATH') or shutil.which('ffmpeg')
    if ffmpeg is None:
        ffmpeg = str(Path(os.environ.get('LOCALAPPDATA',''))/'Microsoft/WinGet/Packages/Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe/ffmpeg-9.1-full_build/bin/ffmpeg.exe')
    version = subprocess.run([ffmpeg,'-version'], capture_output=True, text=True, check=True,
        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)).stdout.splitlines()[0]
    assert version == manifest['ffmpeg'], 'FFmpeg version changed.'
    rir_inventory = build_rir_inventory(ROOT/'data/raw/BUT_ReverbDB_rel_19_06_RIR-Only')
    for row, (record, saved) in enumerate(zip(manifest['training'], parameters)):
        assert saved['row'] == row and saved['id'] == record['id'] and saved['label'] == record['label']
        assert record['split'] == 'training'
        assert (ROOT/record['id']).resolve().parent == (ROOT/'data/raw/for-2sec/for-2seconds/training'/record['label']).resolve()
        rngs = augmentation_generators(42,row)
        p = saved['parameters']
        for device in ('speaker','microphone'):
            assert sample_device_parameters(device,rngs[device]) == p[device]
        assert sample_opus_bitrate(rngs['opus']) == p['bitrate_bps']
        assert sample_rir_path(rir_inventory,rngs['room']).relative_to(ROOT).as_posix() == p['rir_path']
        for condition, keys in manifest['condition_components'].items():
            assert saved['conditions'][condition] == {key:p[key] for key in keys}
    # Hash existing sources, notebooks, experimental artifacts and processed caches;
    # raw inputs are only read, and their per-recording hashes are retained below.
    protected = [ROOT/'requirements.txt', ROOT/'run_experiments.py', ROOT/'run_stage14a.py']
    for folder in ('src','notebooks','data/processed','results/augmentation_comparison','results/stage14a_matched_validation'):
        protected.extend(p for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    original_hashes = {p.relative_to(ROOT).as_posix():digest(p) for p in protected}
    room_rng = np.random.default_rng(np.random.SeedSequence([42,1410]))
    selected = []
    for label in ('real','fake'):
        candidates = [i for i,r in enumerate(manifest['training']) if r['label'] == label]
        selected.extend(map(int,room_rng.choice(candidates,50,replace=False)))
    selected.sort()
    rooms = [parameters[i]['parameters']['rir_path'].split('/')[3] for i in selected]
    assert len(set(rooms)) == 9, 'The representative selection must cover all nine rooms.'
    output.mkdir(parents=True)
    def log(message):
        line = f'{time.perf_counter()-started:.3f}s | {message}'
        print(line,flush=True)
        with (output/'execution.log').open('a',encoding='utf-8') as stream:
            stream.write(line+'\n')
    methods = dict(
        inspection={'processed_audio_files':0,'processed_storage':'Only NPY feature arrays and JSON metadata; no waveform cache.',
            'noise':'Reuse all 4000 saved achieved noise-only SNR measurements, verified in exhaustive Stage 10 replay.',
            'full_chain':'Retrieve 0 invalid outputs from successful exhaustive 4000-row Stage 10 validation; per-row pass flags are derived from that all-pass report, not newly observed.',
            'room':'Existing independent reference coverage is insufficient; compute 100 new comparisons.',
            'devices':'No existing whole-response dB error over 4000 configurations; compute it.',
            'codecs':'Existing 28 development delay cases insufficient; regenerate 4000 Opus outputs only.'},
        room={'selection':'50 real + 50 fake uniformly without replacement from original training manifest; SeedSequence([42,1410]); all nine saved RIR rooms represented.',
            'selected_rows':selected,'room_counts':{r:rooms.count(r) for r in sorted(set(rooms))},
            'reference':'scipy.signal.convolve(method=direct), float64 clean waveform and original normalized float32 RIR promoted to float64; compare retained first N samples without casting the reference back to float32.',
            'existing_acceptance_atol':2e-6,'existing_acceptance_rtol':2e-5},
        devices={'metric':'Maximum absolute dB magnitude-response difference of actual float32 speaker-then-microphone unit-impulse response versus independent theoretical cascade.',
            'grid':'All 32769 real-FFT bins, 0 through 8000 Hz inclusive, spacing 16000/65536 = 0.244140625 Hz.',
            'impulse_length':IMPULSE_SAMPLES,'impulse_seconds':IMPULSE_SAMPLES/FS,
            'grid_justification':'Dense common full-Nyquist-band grid captures low cutoffs and peaking features; does not claim a continuous-frequency supremum.',
            'magnitude_floor':MAGNITUDE_FLOOR,'floor_db':-120,
            'floor_justification':'Same amplitude floor on both responses prevents log(0) and unstable relative errors at band-stop zeros; -120 dB is below ordinary signal gains while avoiding comparisons dominated by float32 response roundoff. Floored bins are counted, not silently excluded.',
            'reference':'Independent prewarped bilinear-map evaluation of analog Butterworth and peaking prototypes; no pipeline coefficient/design or frequency-response routine.',
            'finite_impulse_check':'Record last 1024 samples; require their maximum <1e-12 (a tail check, not the measured response error).',
            'rounding':'Includes the actual float32 boundary between speaker and microphone; input scaling and finite-precision filtering mean this is a unit-impulse diagnostic, not an exact LTI guarantee for arbitrary inputs.'},
        codecs={'regeneration':'Existing apply_opus, original clean training waveforms and exact saved bitrates; original seed streams verified; FFmpeg/software/source versions checked.',
            'cache_match':'Require bit-identical re-extracted clean log-mels and standardized Opus features against original saved arrays for every row.',
            'delay':'Full unnormalized cross-correlation correlate(decoded_float64, clean_float64, mode=full, method=fft), positive peak as in original notebook; lag selected at argmax, no mean subtraction, limited-lag search, resampling or waveform alignment.',
            'ties':'If exactly equal maximum correlations occur, prefer the lag with smallest absolute value; record number of ties.',
            'undefined':'Zero-energy reference/decoded waveforms or nonpositive correlation peaks are reported as undefined, not assigned zero delay.',
            'limitation':'Correlation lag is a content-dependent apparent displacement, not codec buffering latency or proof of a uniform physical delay.'},
        full_chain={'criteria':'Original waveform shape (32000,), float32 dtype, all samples finite; errors fail exhaustive validation. Peaks above unity are allowed, not invalid.',
            'evidence':'data/processed/stage10_seed42/report.json + unchanged source/hash-verified caches and parameter manifest; no regenerated full-chain audio.'},
        ffmpeg=version,original_seed=42,script_sha256=digest(Path(__file__)),original_sha256=original_hashes)
    save_json(output/'methods.json',methods)
    log('Preflight passed; retrieving existing full-scope noise and full-chain evidence.')
    aggregates = []
    try:
        stage_start = time.perf_counter()
        noise_rows, chain_rows = [], []
        for row,saved in enumerate(parameters):
            target,achieved = saved['parameters']['noise']['snr_db'],saved['achieved_snr_db']['noise']
            if achieved is None or not np.isfinite(achieved):
                raise ValueError(f'Undefined saved noise SNR at row {row}.')
            noise_rows.append(dict(row=row,id=saved['id'],label=saved['label'],target_snr_db=target,
                achieved_snr_db=achieved,absolute_error_db=abs(achieved-target),origin='retrieved_saved_measurement'))
            chain_rows.append(dict(row=row,id=saved['id'],label=saved['label'],invalid_output=False,
                criteria='native shape; float32; finite',origin='retrieved_from_exhaustive_all_pass_report',
                evidence='data/processed/stage10_seed42/report.json'))
        save_csv(output/'noise.csv',noise_rows)
        save_csv(output/'full_chain.csv',chain_rows)
        aggregates.extend([
            dict(metric='maximum_absolute_snr_error_db',value=max(r['absolute_error_db'] for r in noise_rows),cases=4000,origin='retrieved',source='noise.csv'),
            dict(metric='invalid_full_chain_outputs',value=0,cases=4000,origin='retrieved_from_exhaustive_report',source='full_chain.csv')])
        retrieval_seconds = time.perf_counter()-stage_start
        log('Retrieved 4000 noise SNR measurements and full-chain all-pass evidence.')

        stage_start = time.perf_counter()
        room_rows = []
        for row in selected:
            record,saved = manifest['training'][row],parameters[row]
            x = _development_waveform(ROOT,record)
            rir_path = ROOT/saved['parameters']['rir_path']
            h = load_rir(rir_path,FS)
            y = apply_rir(x,h)
            reference = convolve(x.astype(np.float64),h.astype(np.float64),mode='full',method='direct')[:len(x)]
            errors = np.abs(y.astype(np.float64)-reference)
            room_rows.append(dict(row=row,id=record['id'],label=record['label'],rir=saved['parameters']['rir_path'],
                max_absolute_error=float(errors.max()),worst_sample=int(errors.argmax()),
                samples=len(x),reference_dtype='float64',reference_method='direct',
                passed_existing_tolerance=bool(np.allclose(y,reference,atol=2e-6,rtol=2e-5)),
                clean_sha256=digest(ROOT/record['id']),rir_sha256=digest(rir_path)))
            if len(room_rows)%10 == 0:
                log(f'Room direct-convolution comparisons {len(room_rows)}/100.')
        save_csv(output/'room.csv',room_rows)
        if not all(r['passed_existing_tolerance'] for r in room_rows):
            raise ValueError('Room direct-convolution comparison failed existing numerical tolerance.')
        aggregates.append(dict(metric='maximum_absolute_convolution_error',value=max(r['max_absolute_error'] for r in room_rows),cases=100,origin='newly_computed',source='room.csv'))
        room_seconds = time.perf_counter()-stage_start

        stage_start = time.perf_counter()
        impulse = np.zeros(IMPULSE_SAMPLES,dtype=np.float32)
        impulse[0] = 1
        frequencies = np.fft.rfftfreq(IMPULSE_SAMPLES,1/FS)
        save_csv(output/'device_frequency_grid.csv',[dict(bin=i,frequency_hz=float(f)) for i,f in enumerate(frequencies)])
        device_rows = []
        for row,saved in enumerate(parameters):
            p = saved['parameters']
            speaker = apply_speaker(impulse,FS,p['speaker'])
            microphone = apply_microphone(impulse,FS,p['microphone'])
            combined = apply_microphone(speaker,FS,p['microphone'])
            hs = theoretical_device(frequencies,p['speaker'])
            hm = theoretical_device(frequencies,p['microphone'])
            values = dict(row=row,id=saved['id'],label=saved['label'],grid_points=len(frequencies),floor_db=-120)
            for name,wave,theory in [('speaker',speaker,hs),('microphone',microphone,hm),('combined',combined,hs*hm)]:
                metrics = response_error(wave,theory,frequencies)
                if metrics['last_1024_samples_max'] >= 1e-12:
                    raise ValueError(f'Impulse response not decayed at row {row}/{name}.')
                values.update({f'{name}_{k}':v for k,v in metrics.items()})
            device_rows.append(values)
            if (row+1)%100 == 0:
                save_csv(output/'devices.csv',device_rows)
                log(f'Device configurations {row+1}/4000.')
        aggregates.append(dict(metric='maximum_absolute_device_frequency_response_error_db',value=max(r['combined_max_absolute_error_db'] for r in device_rows),cases=4000,origin='newly_computed',source='devices.csv'))
        device_seconds = time.perf_counter()-stage_start

        stage_start = time.perf_counter()
        raw_clean = np.load(CACHE/'clean_training_log_mel.npy',mmap_mode='r',allow_pickle=False)
        cached_opus = np.load(CACHE/'training/opus.npy',mmap_mode='r',allow_pickle=False)
        stats = GlobalStandardization(normalization['mean'],normalization['std'])
        codec_rows = []
        for row,(record,saved) in enumerate(zip(manifest['training'],parameters)):
            x = _development_waveform(ROOT,record)
            original = x.copy()
            np.testing.assert_array_equal(extract_log_mel(x),raw_clean[row])
            y = apply_opus(x,FS,saved['parameters']['bitrate_bps'],ffmpeg)
            np.testing.assert_array_equal(x,original)
            np.testing.assert_array_equal(standardize_features(extract_log_mel(y),stats),cached_opus[row])
            x64,y64 = x.astype(np.float64),y.astype(np.float64)
            if not np.any(x64) or not np.any(y64):
                raise ValueError(f'Cross-correlation delay undefined for zero-energy row {row}.')
            correlation = correlate(y64,x64,mode='full',method='fft')
            lags = correlation_lags(len(y),len(x),mode='full')
            peak = float(correlation.max())
            if not np.isfinite(peak) or peak <= 0:
                raise ValueError(f'Undefined positive cross-correlation peak at row {row}.')
            tied = np.flatnonzero(correlation==peak)
            best = int(tied[np.argmin(np.abs(lags[tied]))])
            lag = int(lags[best])
            codec_rows.append(dict(row=row,id=record['id'],label=record['label'],bitrate_bps=saved['parameters']['bitrate_bps'],
                input_samples=len(x),output_samples=len(y),absolute_sample_count_difference=abs(len(y)-len(x)),
                residual_delay_samples=lag,absolute_residual_delay_samples=abs(lag),correlation_peak=peak,
                normalized_peak_diagnostic=peak/float(np.linalg.norm(x64)*np.linalg.norm(y64)),
                tied_maximum_count=len(tied),clean_cache_exact=True,opus_cache_exact=True,
                clean_file_sha256=digest(ROOT/record['id']),decoded_waveform_sha256=hashlib.sha256(y.tobytes()).hexdigest()))
            if (row+1)%100 == 0:
                save_csv(output/'codecs.csv',codec_rows)
                log(f'Opus recordings {row+1}/4000; original features reproduced exactly.')
        aggregates.extend([
            dict(metric='maximum_absolute_codec_sample_count_difference',value=max(r['absolute_sample_count_difference'] for r in codec_rows),cases=4000,origin='newly_computed',source='codecs.csv'),
            dict(metric='maximum_absolute_codec_residual_delay_samples',value=max(r['absolute_residual_delay_samples'] for r in codec_rows),cases=4000,origin='newly_computed',source='codecs.csv')])
        codec_seconds = time.perf_counter()-stage_start
        log('Checking preservation of all original protected artifacts.')
        for relative,expected in original_hashes.items():
            if digest(ROOT/relative) != expected:
                raise ValueError(f'Protected artifact changed: {relative}')
        save_csv(output/'aggregate_metrics.csv',aggregates)
        summary = dict(status='complete',metrics=aggregates,validation_failures=[],
            total_execution_seconds=time.perf_counter()-started,
            timings_seconds=dict(retrieval=retrieval_seconds,room=room_seconds,devices=device_seconds,codecs=codec_seconds),
            protected_artifacts_unchanged=len(original_hashes),codec_feature_replay_exact_cases=4000,
            limitations=['Room results cover 100 deterministic class-balanced examples, not all training recordings.',
                'Device metric is a finite-grid, -120 dB-floor, finite-unit-impulse measurement including float32 rounding; not an unfloored continuous-frequency bound.',
                'Correlation lag is content-dependent and is not total codec latency or guaranteed uniform temporal displacement.',
                'Full-chain per-recording pass indicators are retrieved from prior exhaustive all-pass evidence; no new full-chain waveforms were generated.'])
        save_json(output/'summary.json',summary)
        log('Completed; original artifacts unchanged.')
    except Exception as error:
        save_json(output/'failure.json',dict(error_type=type(error).__name__,message=str(error),
            traceback=traceback.format_exc(),elapsed_seconds=time.perf_counter()-started))
        log(f'FAILED: {type(error).__name__}: {error}')
        raise


if __name__ == '__main__':
    from atomic_write_retry import legacy_layout
    with legacy_layout(_PUBLICATION_ROOT):
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--ffmpeg')
        args = parser.parse_args()
        run(ROOT/'results/augmentation_validation_slide10',args.ffmpeg)
