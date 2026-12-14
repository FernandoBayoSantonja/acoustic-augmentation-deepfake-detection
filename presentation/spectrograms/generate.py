"""Replay one saved training row and export presentation-sized spectrograms."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
import librosa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from src.data import load_waveform, resample_waveform
from src.augmentations import (load_rir, apply_rir, mix_noise, apply_speaker,
                               apply_microphone, apply_opus)
from src.features import extract_log_mel, GlobalStandardization, standardize_features


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    out = Path(__file__).parent
    cache = Path('data/processed/stage10_seed42')
    records = json.loads((cache/'augmentation_parameters.json').read_text())
    row = records[0]  # Deterministic first saved training row; no visual selection.
    p = row['parameters']
    import shutil
    ffmpeg = os.environ.get('FFMPEG_PATH') or shutil.which('ffmpeg')
    if ffmpeg is None:
        raise FileNotFoundError('Set FFMPEG_PATH or put FFmpeg with libopus on PATH.')
    version = subprocess.check_output([str(ffmpeg), '-version'], text=True,
                                     creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)).splitlines()[0]
    manifest = json.loads((cache/'manifest.json').read_text())
    assert version == manifest['ffmpeg']
    protected = [Path('presentation/main/Presentation.pdf'), *Path('src').glob('*.py'),
                 *cache.glob('*.json')]
    before = {str(f): sha(f) for f in protected}
    x, sr = load_waveform(row['id'])
    assert sr == 16000 and len(x) == 32000
    noise, rate = load_waveform(p['noise']['path'])
    noise = resample_waveform(noise, rate, sr)
    start = p['noise']['start_sample']
    segment = noise[start:start+len(x)]
    signals = {
        'original': x,
        'room': apply_rir(x, load_rir(p['rir_path'], sr)),
        'noise': mix_noise(x, segment, p['noise']['snr_db']),
        'device': apply_microphone(apply_speaker(x, sr, p['speaker']), sr, p['microphone']),
        'codec': apply_opus(x, sr, p['bitrate_bps'], ffmpeg),
    }
    norm = json.loads((cache/'normalization.json').read_text())
    stats = GlobalStandardization(norm['mean'], norm['std'])
    conditions = dict(original='baseline', room='room', noise='noise', device='devices', codec='opus')
    checks = {}
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.labelsize': 11, 'xtick.labelsize': 10,
                         'ytick.labelsize': 10, 'axes.linewidth': .65})
    for name, y in signals.items():
        assert y.shape == x.shape and y.dtype == np.float32 and np.isfinite(y).all()
        features = standardize_features(extract_log_mel(y, sr), stats)
        saved = np.load(cache/'training'/f'{conditions[name]}.npy', mmap_mode='r')[0]
        assert np.array_equal(features, saved), f'Historical cache mismatch: {name}'
        # Same STFT as the pipeline, displayed on a linear-frequency scale.
        stft = librosa.stft(y.astype(np.float64), n_fft=512, hop_length=160,
                            win_length=400, window='hann', center=True, pad_mode='constant')
        amplitude = np.abs(stft) / 200.0  # Sum of periodic 400-sample Hann.
        amplitude[1:-1] *= 2  # One-sided, peak-amplitude spectrum; DC/Nyquist undoubled.
        db = 20*np.log10(np.maximum(amplitude, 1e-12))
        times = np.arange(db.shape[1])*160/sr
        freq = np.fft.rfftfreq(512, 1/sr)/1000
        fig = plt.figure(figsize=(6, 1.5), dpi=300, facecolor='white')
        ax = fig.add_axes([.085, .31, .745, .65])
        mesh = ax.pcolormesh(times, freq, db, shading='nearest', cmap='magma',
                             vmin=-90, vmax=0, rasterized=True)
        ax.set(xlim=(0,2), ylim=(0,8), xlabel='Time (s)', ylabel='Freq. (kHz)',
               xticks=[0,.5,1,1.5,2], yticks=[0,4,8])
        ax.set_xticklabels(['0', '0.5', '1', '1.5', '2'])
        ax.tick_params(length=2, pad=2)
        ax.xaxis.labelpad = 1
        ax.yaxis.labelpad = 2
        cax = fig.add_axes([.855, .31, .018, .65])
        cb = fig.colorbar(mesh, cax=cax, ticks=[-90,-60,-30,0])
        cb.ax.tick_params(length=2, pad=2, labelsize=9)
        cb.set_label('dBFS', fontsize=10, labelpad=3)
        target = out/f'{name}.png'
        fig.savefig(target, dpi=300, facecolor='white')
        plt.close(fig)
        with Image.open(target) as im:
            assert im.size == (1800,450)
            assert all(abs(v-300)<.01 for v in im.info['dpi'])
        checks[name] = dict(samples=len(y), finite=True, historical_feature_cache_exact=True,
                           peak=float(np.max(np.abs(y))), min_db=float(db.min()),
                           max_db=float(db.max()), fraction_below_display_floor=float(np.mean(db < -90)),
                           fraction_above_display_ceiling=float(np.mean(db > 0)),
                           waveform_sha256=hashlib.sha256(y.tobytes()).hexdigest(),
                           png_sha256=sha(target))
    assert before == {str(f): sha(f) for f in protected}
    evidence = dict(
        selection='First saved Stage 10 training row (index 0); no new sampling or selection by appearance.',
        recording=row['id'], label=row['label'], source_seed=manifest['seed'], saved_row=0,
        parameters=p, ffmpeg=version,
        noise_segment_samples=[start,start+len(x)],
        room_processing='Unit-L2 RIR; FFT convolution; retain first N samples; no delay compensation.',
        device_processing='Existing causal speaker HP/LP/peaking EQ then microphone HP/LP/peaking EQ.',
        codec_processing='Existing Opus VoIP VBR, 20 ms frames; reversible headroom gain and metadata trimming.',
        stft=dict(sample_rate=sr, window='periodic Hann', win_length=400, hop_length=160,
                  n_fft=512, center=True, pad_mode='constant', shape=[257,201]),
        display=dict(time_seconds=[0,2], frequency_khz=[0,8], cmap='magma', db_limits=[-90,0],
                     reference='20 log10(one-sided peak amplitude / 1.0); window-sum scaling, no per-image normalization.',
                     dpi=300, pixels=[1800,450], aspect_ratio=4,
                     panel_fit='Slides 6-9 inspected as rendered: each image slot below its heading is approximately 215 by 54 pixels in the 536 by 302 slide preview; 4:1 export.',
                     titles='Omitted: Original/Augmented headings already exist in presentation.'),
        input_sha256={str(f): sha(f) for f in [Path(row['id']),Path(p['rir_path']),Path(p['noise']['path'])]},
        protected_sha256=before, protected_files_unchanged=True,
        achieved_noise_snr_db=float(20*np.log10(np.linalg.norm(x.astype(float))/np.linalg.norm(signals['noise'].astype(float)-x))),
        validation=checks)
    (out/'parameters.json').write_text(json.dumps(evidence, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(dict(output=str(out), validation=checks), indent=2))


if __name__ == '__main__':
    main()
