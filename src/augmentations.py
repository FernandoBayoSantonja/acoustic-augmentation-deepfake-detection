"""Waveform augmentations with explicit random sampling and duration preservation."""

from pathlib import Path
import subprocess
from typing import cast

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

from .data import inspect_audio_metadata, load_waveform, resample_waveform


def sample_opus_bitrate(rng: np.random.Generator) -> int:
    """Round a continuous Uniform(8000, 24000) draw to target bits per second."""
    return int(round(float(rng.uniform(8000.0, 24000.0))))


def apply_opus(
    samples: np.ndarray, sample_rate: int, bitrate_bps: int,
    ffmpeg_path: str | Path = "ffmpeg",
) -> np.ndarray:
    """Ogg Opus round trip: mono 16 kHz, VOIP, VBR, 20 ms frames.

    Requires an external FFmpeg build with libopus. Pass its path if not on PATH.
    Float32 PCM and Ogg bytes stay in memory. FFmpeg consumes Ogg pre-skip/end
    trimming metadata; a length mismatch raises rather than cropping/padding.
    Conditional headroom gain is reversed after decoding, without clipping or
    normalization. Lossy coding can still change peaks and waveform phase.
    Target bitrate is not guaranteed actual VBR bitrate. No label is consulted.
    Extreme short inputs are not guaranteed: this build decoded a one-sample
    input to zero samples. The length guard remains strict, without a minimum
    duration rule or workaround. Lossy silence may contain tiny nonzero residuals.
    """
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim != 1 or samples.size == 0 or not np.isfinite(samples).all():
        raise ValueError("Expected a nonempty, finite, one-dimensional waveform.")
    if isinstance(sample_rate, (bool, np.bool_)) or sample_rate != 16000:
        raise ValueError("Opus augmentation requires mono 16000 Hz input.")
    if isinstance(bitrate_bps, (bool, np.bool_)) or not isinstance(
        bitrate_bps, (int, np.integer)
    ) or not 8000 <= bitrate_bps <= 24000:
        raise ValueError("bitrate_bps must be an integer between 8000 and 24000.")
    peak = float(np.max(np.abs(samples)))
    gain = min(1.0, 0.99 / peak) if peak else 1.0
    pcm = (samples.astype(np.float64) * gain).astype("<f4").tobytes()
    common = [str(ffmpeg_path), "-hide_banner", "-loglevel", "error"]

    def run(arguments: list[str], payload: bytes) -> bytes:
        result = subprocess.run(
            common + arguments, input=payload, capture_output=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.returncode:
            raise RuntimeError(f"FFmpeg failed: {result.stderr.decode(errors='replace').strip()}")
        return result.stdout

    encoded = run([
        "-f", "f32le", "-ar", "16000", "-ac", "1", "-i", "pipe:0",
        "-c:a", "libopus", "-b:a", str(bitrate_bps), "-application", "voip",
        "-vbr", "on", "-frame_duration", "20", "-f", "opus", "pipe:1",
    ], pcm)
    decoded = run([
        "-f", "ogg", "-i", "pipe:0", "-ar", "16000", "-ac", "1",
        "-c:a", "pcm_f32le", "-f", "f32le", "pipe:1",
    ], encoded)
    output = (np.frombuffer(decoded, dtype="<f4").astype(np.float64) / gain).astype(np.float32)
    if output.size != samples.size:
        raise RuntimeError(
            f"Opus metadata alignment failed: {samples.size} input, {output.size} output samples."
        )
    if not np.isfinite(output).all():
        raise ValueError("Opus decoding/gain restoration produced non-finite samples.")
    return output


def build_rir_inventory(root: str | Path) -> dict[str, tuple[Path, ...]]:
    """Index all BUT ReverbDB RIR versions by room, excluding silence WAVs.

    Pass the extracted release directory. Sorting makes seeded selection stable;
    only paths are stored, and no audio is decoded here.
    """
    root = Path(root)
    if not root.is_dir():
        raise ValueError(f"RIR release directory does not exist: {root}")
    inventory = {}
    for room in sorted(root.iterdir()):
        if room.is_dir():
            paths = tuple(sorted(room.glob("*/*/*/RIR/*.wav")))
            if paths:
                inventory[room.name] = paths
    if not inventory:
        raise ValueError(f"No BUT ReverbDB RIR WAVs found in {root}")
    return inventory


def sample_rir_path(
    inventory: dict[str, tuple[Path, ...]], rng: np.random.Generator
) -> Path:
    """Draw a uniform room, then a uniform measurement using a caller-seeded RNG."""
    rooms = sorted(inventory)
    if not rooms or any(not inventory[room] for room in rooms):
        raise ValueError("RIR inventory must contain nonempty rooms.")
    room = rooms[int(rng.integers(len(rooms)))]
    paths = inventory[room]
    return paths[int(rng.integers(len(paths)))]


def normalize_rir(rir: np.ndarray) -> np.ndarray:
    """Return a unit-L2 float32 RIR without trimming or shifting its samples."""
    rir = np.asarray(rir, dtype=np.float64)
    if rir.ndim != 1 or rir.size == 0 or not np.isfinite(rir).all():
        raise ValueError("Expected a nonempty, finite, one-dimensional RIR.")
    energy_norm = np.linalg.norm(rir)
    if not np.isfinite(energy_norm) or energy_norm == 0:
        raise ValueError("RIR must have finite, nonzero L2 energy.")
    return (rir / energy_norm).astype(np.float32)


def load_rir(path: str | Path, sample_rate: int) -> np.ndarray:
    """Load and L2-normalize one mono RIR on demand; reject a rate mismatch."""
    rir, rir_rate = load_waveform(path)
    if rir_rate != sample_rate:
        raise ValueError(f"RIR rate {rir_rate} does not match speech rate {sample_rate}.")
    return normalize_rir(rir)


def apply_rir(samples: np.ndarray, rir: np.ndarray) -> np.ndarray:
    """Full FFT convolution, retaining the first N speech samples as float32.

    Pass an L2-normalized RIR from load_rir/normalize_rir at the speech rate.
    No delay compensation, clipping or output normalization is performed.
    Native speech length is preserved, and the convolution tail is discarded.
    """
    samples = np.asarray(samples, dtype=np.float32)
    rir = np.asarray(rir, dtype=np.float32)
    for name, waveform in (("speech", samples), ("RIR", rir)):
        if waveform.ndim != 1 or waveform.size == 0 or not np.isfinite(waveform).all():
            raise ValueError(f"Expected a nonempty, finite, one-dimensional {name}.")
    output = fftconvolve(samples, rir, mode="full")[: samples.size].astype(
        np.float32, copy=False
    )
    if not np.isfinite(output).all():
        raise ValueError("RIR convolution produced non-finite samples.")
    return output


def build_noise_inventory(
    root: str | Path, sample_rate: int = 16000
) -> tuple[dict[str, tuple[tuple[Path, int], ...]], dict[Path, str]]:
    """Validate MUSAN once; return category -> (path, resampled length) and exclusions.

    Decode sequentially without caching waveforms. Invalid and exactly silent
    recordings are reported separately. Length eligibility is applied when a
    segment is requested, so every sufficiently long valid recording is usable.
    Use the same sample rate for inventory construction and segment loading.
    """
    if isinstance(sample_rate, (bool, np.bool_)) or not isinstance(
        sample_rate, (int, np.integer)
    ) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer.")
    root = Path(root)
    inventory, excluded = {}, {}
    for category in ("noise", "speech", "music"):
        paths = sorted((root / category).rglob("*.wav"))
        if not paths:
            raise ValueError(f"No WAV recordings found in {root / category}.")
        records = []
        for path in paths:
            try:
                metadata = inspect_audio_metadata(path)
                noise, native_rate = load_waveform(path)
                if noise.size != metadata["frames"]:
                    raise ValueError("Decoded length does not match header frame count.")
                noise = resample_waveform(noise, native_rate, sample_rate)
                if not np.any(noise):
                    raise ValueError("Exactly silent recording.")
            except (ValueError, OSError) as exc:
                excluded[path] = str(exc)
                continue
            records.append((path, int(noise.size)))
        inventory[category] = tuple(records)
    return inventory, excluded


def sample_noise_segment(
    inventory: dict[str, tuple[tuple[Path, int], ...]],
    num_samples: int,
    sample_rate: int,
    rng: np.random.Generator,
    max_attempts: int = 100,
) -> tuple[np.ndarray, str, Path, int]:
    """Uniform category, eligible recording, then contiguous start (end inclusive).

    All three categories must have eligible recordings. Redraw exactly silent
    segments within the selected recording, at most max_attempts times; raise
    on exhaustion rather than silently changing category/recording probabilities.
    The resulting start distribution is uniform conditional on nonzero energy.
    No tiling or padding; returned start is in samples at sample_rate.
    """
    for name, value in (("num_samples", num_samples), ("sample_rate", sample_rate),
                        ("max_attempts", max_attempts)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, np.integer)
        ) or value <= 0:
            raise ValueError(f"{name} must be a positive integer.")
    categories = ("noise", "speech", "music")
    eligible = {
        category: [record for record in inventory.get(category, ())
                   if record[1] >= num_samples]
        for category in categories
    }
    if any(not eligible[category] for category in categories):
        raise ValueError("Each MUSAN category must have a sufficiently long recording.")
    category = categories[int(rng.integers(3))]
    records = eligible[category]
    path, expected_length = records[int(rng.integers(len(records)))]
    noise, native_rate = load_waveform(path)
    noise = resample_waveform(noise, native_rate, sample_rate)
    if noise.size != expected_length:
        raise ValueError("Noise length differs from inventory; rebuild at this sample rate.")
    for _ in range(max_attempts):
        start = int(rng.integers(noise.size - num_samples + 1))
        segment = noise[start : start + num_samples]
        if np.any(segment):
            return segment.copy(), category, path, start
    raise ValueError(f"No non-silent segment drawn in {max_attempts} attempts: {path}")


def waveform_rms(samples: np.ndarray) -> float:
    """Whole-waveform RMS in float64; silence means exactly zero, not a threshold."""
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim != 1 or samples.size == 0 or not np.isfinite(samples).all():
        raise ValueError("Expected a nonempty, finite, one-dimensional waveform.")
    rms = float(np.sqrt(np.mean(samples * samples)))
    if not np.isfinite(rms):
        raise ValueError("Waveform RMS is non-finite.")
    return rms


def mix_noise(samples: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Add noise at a whole-input SNR of 5-25 dB, without gain changes or clipping.

    alpha = RMS(samples) / RMS(noise) * 10**(-snr_db / 20).
    Exactly silent speech gives alpha=0 and unchanged zeros; SNR is undefined.
    Exactly silent noise is rejected. Inputs are never modified.
    """
    samples = np.asarray(samples, dtype=np.float32)
    noise = np.asarray(noise, dtype=np.float32)
    speech_rms, noise_rms = waveform_rms(samples), waveform_rms(noise)
    if samples.shape != noise.shape:
        raise ValueError("Speech and noise must have identical lengths.")
    if not np.isfinite(snr_db) or not 5 <= snr_db <= 25:
        raise ValueError("snr_db must be finite and between 5 and 25 dB.")
    if noise_rms == 0:
        raise ValueError("Cannot scale exactly silent noise to a requested SNR.")
    alpha = speech_rms / noise_rms * 10.0 ** (-snr_db / 20.0)
    output = (samples.astype(np.float64) + alpha * noise.astype(np.float64)).astype(np.float32)
    if not np.isfinite(output).all():
        raise ValueError("Noise mixing produced non-finite samples.")
    return output


def add_background_noise(
    samples: np.ndarray,
    sample_rate: int,
    inventory: dict[str, tuple[tuple[Path, int], ...]],
    rng: np.random.Generator,
    max_attempts: int = 100,
) -> tuple[np.ndarray, dict]:
    """Sample MUSAN and Uniform(5, 25) dB; return mixed speech and draw provenance.

    Label-independent. In the future full chain, call after room acoustics and
    before microphone filtering; the requested SNR is defined at this point.
    """
    samples = np.asarray(samples, dtype=np.float32)
    waveform_rms(samples)
    noise, category, path, start = sample_noise_segment(
        inventory, samples.size, sample_rate, rng, max_attempts
    )
    snr_db = float(rng.uniform(5.0, 25.0))
    return mix_noise(samples, noise, snr_db), {
        "category": category, "path": path, "start_sample": start,
        "sample_rate": sample_rate, "snr_db": snr_db,
    }


DEVICE_PARAMETER_RANGES = {
    "speaker": {
        "highpass_hz": (80.0, 300.0),
        "lowpass_hz": (4000.0, 7500.0),
        "peak_hz": (300.0, 3000.0),
        "peak_gain_db": (-6.0, 6.0),
        "q": (0.5, 2.0),
    },
    "microphone": {
        "highpass_hz": (30.0, 150.0),
        "lowpass_hz": (5000.0, 7500.0),
        "peak_hz": (500.0, 4000.0),
        "peak_gain_db": (-4.0, 4.0),
        "q": (0.5, 2.0),
    },
}


def sample_device_parameters(device: str, rng: np.random.Generator) -> dict[str, float]:
    """Draw independent continuous uniforms in the approved device ranges.

    Pass one seeded generator; successive speaker/microphone calls make distinct
    draws. Parameters are explicit so the same filter can be replayed exactly.
    """
    if device not in DEVICE_PARAMETER_RANGES:
        raise ValueError("device must be 'speaker' or 'microphone'.")
    return {name: float(rng.uniform(low, high))
            for name, (low, high) in DEVICE_PARAMETER_RANGES[device].items()}


def build_device_sos(
    sample_rate: int, device: str, parameters: dict[str, float]
) -> np.ndarray:
    """Return float64 SOS rows: order-2 Butterworth HP, LP, then peaking EQ.

    Peaking convention: A=10**(gain/40), omega=2*pi*f0/fs,
    alpha=sin(omega)/(2*Q). Normalize each biquad by a0 (not audio gain).
    Cutoffs denote each Butterworth section's -3.0103 dB point; the cascade's
    response also includes the other sections. Reject unsupported parameters
    or frequencies at/above Nyquist rather than silently changing their ranges.
    """
    if device not in DEVICE_PARAMETER_RANGES:
        raise ValueError("device must be 'speaker' or 'microphone'.")
    if isinstance(sample_rate, (bool, np.bool_)) or not isinstance(
        sample_rate, (int, np.integer)
    ) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer.")
    ranges = DEVICE_PARAMETER_RANGES[device]
    if parameters.keys() != ranges.keys():
        raise ValueError(f"Expected device parameters: {tuple(ranges)}.")
    for name, (low, high) in ranges.items():
        value = parameters[name]
        if not np.isscalar(value) or not np.isfinite(value) or not low <= value <= high:
            raise ValueError(f"{name} must be finite and within [{low}, {high}].")
    hp, lp, center = (parameters[name] for name in ("highpass_hz", "lowpass_hz", "peak_hz"))
    if not 0 < hp < lp < sample_rate / 2 or not 0 < center < sample_rate / 2:
        raise ValueError("Device frequencies must be below Nyquist, with highpass < lowpass.")
    # output="sos" returns arrays, rather than SciPy's alternative tuple forms.
    highpass = cast(np.ndarray, butter(2, hp, btype="highpass", fs=sample_rate, output="sos"))
    lowpass = cast(np.ndarray, butter(2, lp, btype="lowpass", fs=sample_rate, output="sos"))
    amplitude = 10.0 ** (parameters["peak_gain_db"] / 40.0)
    omega = 2.0 * np.pi * center / sample_rate
    alpha = np.sin(omega) / (2.0 * parameters["q"])
    cosine = np.cos(omega)
    peaking = np.array([
        1.0 + alpha * amplitude, -2.0 * cosine, 1.0 - alpha * amplitude,
        1.0 + alpha / amplitude, -2.0 * cosine, 1.0 - alpha / amplitude,
    ], dtype=np.float64)
    peaking /= peaking[3]
    return np.vstack((highpass, lowpass, peaking))


def _apply_device(
    samples: np.ndarray, sample_rate: int, device: str, parameters: dict[str, float]
) -> np.ndarray:
    """Causal filtering from zero state; keep N samples and discard final state."""
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim != 1 or samples.size == 0 or not np.isfinite(samples).all():
        raise ValueError("Expected a nonempty, finite, one-dimensional waveform.")
    sos = build_device_sos(sample_rate, device, parameters)
    # Without zi, sosfilt returns only the waveform, not (waveform, final_state).
    output = cast(np.ndarray, sosfilt(sos, samples)).astype(np.float32)
    if not np.isfinite(output).all():
        raise ValueError("Device filtering produced non-finite samples.")
    return output


def apply_speaker(
    samples: np.ndarray, sample_rate: int, parameters: dict[str, float]
) -> np.ndarray:
    """Apply speaker coloration without clipping, normalization or delay correction."""
    return _apply_device(samples, sample_rate, "speaker", parameters)


def apply_microphone(
    samples: np.ndarray, sample_rate: int, parameters: dict[str, float]
) -> np.ndarray:
    """Apply microphone coloration without clipping, normalization or delay correction."""
    return _apply_device(samples, sample_rate, "microphone", parameters)


def apply_device_effects(
    samples: np.ndarray,
    sample_rate: int,
    speaker_parameters: dict[str, float],
    microphone_parameters: dict[str, float],
) -> np.ndarray:
    """Device-only condition: speaker then microphone, each starting at zero state.

    Each stage returns float32; no room, noise or codec transformation is added.
    Frequency-dependent gain/phase and boundary transients are preserved.
    """
    return apply_microphone(
        apply_speaker(samples, sample_rate, speaker_parameters),
        sample_rate, microphone_parameters,
    )


def apply_full_chain(
    samples: np.ndarray,
    sample_rate: int,
    rir_inventory: dict[str, tuple[Path, ...]],
    noise_inventory: dict[str, tuple[tuple[Path, int], ...]],
    rng: np.random.Generator | None,
    ffmpeg_path: str | Path = "ffmpeg",
    *,
    component_rngs: dict[str, np.random.Generator] | None = None,
) -> tuple[np.ndarray, dict, dict[str, np.ndarray]]:
    """Speaker -> room -> noise -> microphone -> Opus, with native duration.

    Return final waveform, sampled provenance, and the five intermediate outputs
    (the final output also appears under 'Opus'). One caller-seeded RNG supplies
    draws in processing order, or supply separate component_rngs and rng=None
    for matched offline conditions. Inventories are prebuilt at 16 kHz; resources are
    loaded on demand. No labels, application probabilities or extra gain policy.
    Noise SNR refers to the whole speaker/room output before microphone filtering;
    it need not survive microphone coloration or nonlinear lossy coding.
    Existing RIR normalization and reversible codec headroom are unchanged.
    """
    samples = np.asarray(samples, dtype=np.float32)
    waveform_rms(samples)
    if isinstance(sample_rate, (bool, np.bool_)) or sample_rate != 16000:
        raise ValueError("The full chain requires mono 16000 Hz input.")
    components = ("speaker", "room", "noise", "microphone", "opus")
    if component_rngs is None:
        if not isinstance(rng, np.random.Generator):
            raise ValueError("Supply a NumPy generator or component_rngs.")
        component_rngs = {name: rng for name in components}
    elif rng is not None or set(component_rngs) != set(components) or not all(
        isinstance(value, np.random.Generator) for value in component_rngs.values()
    ):
        raise ValueError("Supply exactly five component generators and rng=None.")
    speaker = sample_device_parameters("speaker", component_rngs["speaker"])
    stages = {"Speaker": apply_speaker(samples, sample_rate, speaker)}
    rir_path = sample_rir_path(rir_inventory, component_rngs["room"])
    stages["Room"] = apply_rir(stages["Speaker"], load_rir(rir_path, sample_rate))
    stages["Noise"], noise = add_background_noise(
        stages["Room"], sample_rate, noise_inventory, component_rngs["noise"]
    )
    microphone = sample_device_parameters("microphone", component_rngs["microphone"])
    stages["Microphone"] = apply_microphone(stages["Noise"], sample_rate, microphone)
    bitrate = sample_opus_bitrate(component_rngs["opus"])
    stages["Opus"] = apply_opus(stages["Microphone"], sample_rate, bitrate, ffmpeg_path)
    for stage, output in stages.items():
        if output.shape != samples.shape or output.dtype != np.float32 or not np.isfinite(output).all():
            raise RuntimeError(f"Full-chain waveform contract failed after {stage}.")
    return stages["Opus"], {
        "speaker": speaker, "rir_path": rir_path, "noise": noise,
        "microphone": microphone, "bitrate_bps": bitrate,
    }, stages


def apply_matched_conditions(
    samples: np.ndarray,
    sample_rate: int,
    rir_inventory: dict[str, tuple[Path, ...]],
    noise_inventory: dict[str, tuple[tuple[Path, int], ...]],
    component_rngs: dict[str, np.random.Generator],
    ffmpeg_path: str | Path = "ffmpeg",
) -> tuple[dict[str, np.ndarray], dict, dict[str, float | None]]:
    """Six conditions with identical component draws, never identical noise gains.

    Noise-only scales against clean speech; full-chain scales against speaker/room
    output. Both use the same segment and target SNR. The shared provenance is the
    single source of parameters for all corresponding individual conditions.
    """
    full, parameters, stages = apply_full_chain(
        samples, sample_rate, rir_inventory, noise_inventory, None, ffmpeg_path,
        component_rngs=component_rngs,
    )
    selection = parameters["noise"]
    background, rate = load_waveform(selection["path"])
    background = resample_waveform(background, rate, sample_rate)
    start = selection["start_sample"]
    segment = background[start:start + len(samples)]
    outputs = {
        "baseline": np.asarray(samples, dtype=np.float32),
        "room": apply_rir(samples, load_rir(parameters["rir_path"], sample_rate)),
        "noise": mix_noise(samples, segment, selection["snr_db"]),
        "devices": apply_microphone(stages["Speaker"], sample_rate, parameters["microphone"]),
        "opus": apply_opus(samples, sample_rate, parameters["bitrate_bps"], ffmpeg_path),
        "full_chain": full,
    }
    achieved = {}
    for name, clean, mixed in (
        ("noise", outputs["baseline"], outputs["noise"]),
        ("full_chain", stages["Room"], stages["Noise"]),
    ):
        rms = waveform_rms(clean)
        achieved[name] = (20 * np.log10(rms / waveform_rms(mixed.astype(np.float64) - clean))
                          if rms else None)
    return outputs, parameters, achieved
