"""Native-duration log-mel features and frozen clean-training standardization."""

from collections.abc import Iterable
from dataclasses import dataclass

import librosa
import numpy as np


def extract_log_mel(samples: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """Return float32 (64, 1 + N//160) natural-log mel power features.

    Librosa uses a periodic 400-sample Hann centered within a 512-point FFT
    (56 zero window coefficients per side). Centered STFT adds 256 constant-zero
    waveform boundary samples per side; this is not generic duration padding.
    Frames are centered at t*160 samples. Mel triangles use Slaney frequencies
    (htk=False) and Slaney area normalization over 0-8000 Hz. No dB/reference
    normalization: log(max(mel_power, 1e-10)). Float64 internal arithmetic avoids
    float32 power overflow; only the final feature representation is float32.
    Input must already be finite mono 16 kHz; no resampling, clipping or cropping.
    """
    if isinstance(sample_rate, (bool, np.bool_)) or not isinstance(
        sample_rate, (int, np.integer)
    ) or sample_rate != 16000:
        raise ValueError("Log-mel extraction requires a 16000 Hz sample rate.")
    if np.iscomplexobj(samples):
        raise ValueError("Expected a real-valued waveform.")
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim != 1 or samples.size == 0 or not np.isfinite(samples).all():
        raise ValueError("Expected a nonempty, finite, mono waveform.")
    power = librosa.feature.melspectrogram(
        y=samples, sr=sample_rate, n_fft=512, hop_length=160, win_length=400,
        window="hann", center=True, pad_mode="constant", power=2.0,
        n_mels=64, fmin=0.0, fmax=8000.0, htk=False, norm="slaney",
        dtype=np.float64,
    )
    if not np.isfinite(power).all():
        raise ValueError("Mel power overflowed; input magnitude is too large.")
    return np.log(np.maximum(power, 1e-10)).astype(np.float32)


def _feature_array(features: np.ndarray) -> np.ndarray:
    """Validate one unbatched feature matrix without modifying it."""
    if np.iscomplexobj(features):
        raise ValueError("Expected real-valued features.")
    values = np.asarray(features, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != 64 or values.shape[1] == 0 or not np.isfinite(values).all():
        raise ValueError("Expected finite features with shape (64, positive frame count).")
    return values


@dataclass(frozen=True)
class GlobalStandardization:
    """One immutable global mean/std shared by every condition and data split."""

    mean: float
    std: float

    def __post_init__(self) -> None:
        for value in (self.mean, self.std):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)) or not np.isfinite(value):
                raise ValueError("Standardization statistics must be finite real scalars.")
        if self.std <= 0:
            raise ValueError("Standard deviation must be positive.")


def fit_global_standardization(
    clean_training_features: Iterable[np.ndarray],
) -> GlobalStandardization:
    """Fit global population statistics over all clean-training mel/frame values.

    Supply ONLY features from the approved clean training subset, never augmented,
    validation or test features. The caller owns provenance; matrices alone cannot
    prove split membership. Final fitting is deferred until Stage 10 selection.
    Stream matrices with float64 merged centered moments; each scalar has equal
    weight (longer recordings contribute more frames). No per-band/per-clip fit.
    Empty or zero-variance fitting sets raise instead of inventing a scale.
    """
    count, mean, m2 = 0, 0.0, 0.0
    for features in clean_training_features:
        values = _feature_array(features)
        batch_count = values.size
        batch_mean = float(values.mean())
        batch_m2 = float(np.sum((values - batch_mean) ** 2))
        total = count + batch_count
        delta = batch_mean - mean
        m2 += batch_m2 + delta * delta * (count * batch_count / total)
        mean += delta * (batch_count / total)
        count = total
    if count == 0:
        raise ValueError("Cannot fit statistics on an empty training feature set.")
    return GlobalStandardization(mean, float(np.sqrt(m2 / count)))


def standardize_features(
    features: np.ndarray, statistics: GlobalStandardization,
) -> np.ndarray:
    """Apply (features-mean)/std as float32, with no fitting or state updates."""
    values = _feature_array(features)
    output = ((values - statistics.mean) / statistics.std).astype(np.float32)
    if not np.isfinite(output).all():
        raise ValueError("Standardization produced non-finite float32 features.")
    return output
