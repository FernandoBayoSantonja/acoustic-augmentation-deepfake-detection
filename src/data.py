from math import gcd
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def inspect_audio_metadata(path: str | Path) -> dict[str, Any]:
    """Return header metadata for one audio file without reading samples."""
    audio_path = Path(path)

    try:
        info = sf.info(audio_path)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(
            f"Unable to inspect audio metadata for {audio_path}: {exc}"
        ) from exc

    if info.samplerate <= 0:
        raise ValueError(
            f"Invalid sampling rate reported for {audio_path}: {info.samplerate}"
        )

    return {
        "sampling_rate": int(info.samplerate),
        "channels": int(info.channels),
        "frames": int(info.frames),
        "duration": float(info.frames / info.samplerate),
        "format": str(info.format),
        "subtype": str(info.subtype),
    }


def inspect_waveform_quality(path: str | Path) -> dict[str, Any]:
    """Measure one mono PCM_16 recording without modifying its samples."""
    audio_path = Path(path)

    try:
        with sf.SoundFile(audio_path) as audio:
            if audio.channels != 1 or audio.subtype != "PCM_16":
                raise ValueError("Expected mono PCM_16 audio.")

            samples = audio.read(dtype="float64")
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(
            f"Unable to inspect waveform quality for {audio_path}: {exc}"
        ) from exc

    sample_count = samples.size
    if sample_count == 0:
        raise ValueError(f"Empty recording: {audio_path}")

    if not np.isfinite(samples).all():
        raise ValueError(f"Non-finite samples found in {audio_path}")

    rms = float(np.sqrt(np.mean(np.square(samples))))
    peak = float(np.max(np.abs(samples)))
    zero_count = int(np.count_nonzero(samples == 0.0))

    negative_limit = -1.0
    positive_limit = 32767 / 32768
    limit_count = int(
        np.count_nonzero(
            (samples == negative_limit) | (samples == positive_limit)
        )
    )

    return {
        "sample_count": int(sample_count),
        "rms": rms,
        "peak": peak,
        "exact_zero_fraction": zero_count / sample_count,
        "encoding_limit_count": limit_count,
        "encoding_limit_fraction": limit_count / sample_count,
    }


def load_waveform(path: str | Path) -> tuple[np.ndarray, int]:
    """Load mono audio as float32 samples at its native sample rate."""
    audio_path = Path(path)

    try:
        with sf.SoundFile(audio_path) as audio:
            if audio.channels != 1:
                raise ValueError(
                    f"Expected mono audio; found {audio.channels} channels."
                )

            sample_rate = int(audio.samplerate)
            samples = audio.read(dtype="float32", always_2d=False)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(
            f"Unable to load waveform from {audio_path}: {exc}"
        ) from exc

    if samples.size == 0:
        raise ValueError(f"Empty recording: {audio_path}")

    if not np.isfinite(samples).all():
        raise ValueError(f"Non-finite samples found in {audio_path}")

    return samples, sample_rate


def resample_waveform(
    samples: np.ndarray,
    original_sample_rate: int,
    target_sample_rate: int = 16000,
) -> np.ndarray:
    """Resample a mono waveform without amplitude adjustment."""
    for name, rate in (
        ("original_sample_rate", original_sample_rate),
        ("target_sample_rate", target_sample_rate),
    ):
        if (
            isinstance(rate, (bool, np.bool_))
            or not isinstance(rate, (int, np.integer))
            or rate <= 0
        ):
            raise ValueError(f"{name} must be a positive integer.")

    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim != 1 or samples.size == 0:
        raise ValueError("Expected a nonempty, one-dimensional waveform.")
    if not np.isfinite(samples).all():
        raise ValueError("Input waveform contains non-finite samples.")

    if original_sample_rate == target_sample_rate:
        return samples

    divisor = gcd(int(original_sample_rate), int(target_sample_rate))
    up = int(target_sample_rate) // divisor
    down = int(original_sample_rate) // divisor

    resampled = resample_poly(samples, up, down).astype(
        np.float32, copy=False
    )
    if not np.isfinite(resampled).all():
        raise ValueError("Resampling produced non-finite samples.")

    return resampled


CONDITION_COMPONENTS = {
    "baseline": [], "room": ["rir_path"], "noise": ["noise"],
    "devices": ["speaker", "microphone"], "opus": ["bitrate_bps"],
    "full_chain": ["speaker", "rir_path", "noise", "microphone", "bitrate_bps"],
}
COMPONENT_STREAMS = {"speaker": 10, "room": 11, "noise": 12, "microphone": 13, "opus": 14}


def select_development_subset(
    root: str | Path, split: str, count: int, seed: int = 42,
) -> list[dict]:
    """Balanced selection without replacement from one official development split.

    IDs include split/class/path; basename equality is not source independence.
    Selection streams 0/1 are separate from component streams 10-14.
    """
    root = Path(root).resolve()
    if split not in ("training", "validation"):
        raise ValueError("Only official training and validation splits are supported.")
    if isinstance(count, bool) or not isinstance(count, int) or count < 2 or count % 2:
        raise ValueError("Subset size must be a positive even integer of at least two.")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0 if split == "training" else 1]))
    records = []
    for label in ("real", "fake"):
        directory = root / "data/raw/for-2sec/for-2seconds" / split / label
        candidates = sorted(directory.glob("*.wav"))
        if len(candidates) < count // 2:
            raise ValueError(f"Insufficient {split}/{label} recordings for {count} total.")
        for index in rng.choice(len(candidates), count // 2, replace=False):
            path = candidates[int(index)]
            if path.resolve().parent != directory.resolve():
                raise ValueError(f"Recording resolves outside its official class directory: {path}")
            records.append({"id": path.relative_to(root).as_posix(), "split": split, "label": label})
    return [records[int(index)] for index in rng.permutation(len(records))]


def augmentation_generators(seed: int, recording_index: int) -> dict[str, np.random.Generator]:
    """Independent reproducible component streams indexed by manifest row, not label."""
    return {name: np.random.default_rng(np.random.SeedSequence([seed, stream, recording_index]))
            for name, stream in COMPONENT_STREAMS.items()}


def _write_preparation_json(path: Path, value: Any) -> None:
    import json
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _relative_parameters(parameters: dict, root: Path) -> dict:
    import json
    return json.loads(json.dumps(parameters, default=lambda value: value.relative_to(root).as_posix(), allow_nan=False))


def _development_waveform(root: Path, record: dict) -> np.ndarray:
    samples, rate = load_waveform(root / record["id"])
    if rate != 16000 or samples.shape != (32000,):
        raise ValueError(f"Expected native two-second mono 16 kHz development audio: {record['id']}")
    return samples


def _check_injected_snr(parameters: dict, achieved: dict) -> None:
    for value in achieved.values():
        if value is not None and (not np.isfinite(value) or abs(value - parameters["noise"]["snr_db"]) >= 1e-5):
            raise ValueError("Injected SNR does not match the target at its defined processing stage.")


def _preparation_inventories(root: Path) -> tuple[dict, dict]:
    from .augmentations import build_rir_inventory, build_noise_inventory
    rir = build_rir_inventory(root / "data/raw/BUT_ReverbDB_rel_19_06_RIR-Only")
    noise, excluded = build_noise_inventory(root / "data/raw/musan", 16000)
    if excluded:
        raise ValueError(f"MUSAN inventory changed: {len(excluded)} invalid recordings; inspect before generation.")
    return rir, noise


def validate_prepared_datasets(
    root: str | Path, output: str | Path, ffmpeg_path: str | Path,
    *, inventories: tuple[dict, dict] | None = None,
) -> dict:
    """Exhaustively validate manifests, statistics and every cached feature.

    Re-extract all clean training/validation features and replay every augmentation
    with its seeded streams. This deliberately costs another complete pass; no
    sampling-only audit or test-set access. Raises on any mismatch.
    """
    import json
    import hashlib
    from .augmentations import apply_matched_conditions
    from .features import extract_log_mel, fit_global_standardization, standardize_features, GlobalStandardization

    root, output = Path(root).resolve(), Path(output).resolve()
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if manifest["condition_components"] != CONDITION_COMPONENTS:
        raise ValueError("Condition/component mapping changed.")
    if manifest["component_streams"] != COMPONENT_STREAMS or manifest["augmentation_fraction"] != 1.0:
        raise ValueError("Invalid component streams or augmentation fraction.")
    for source, digest in manifest["source_sha256"].items():
        if hashlib.sha256((root / source).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Source changed since generation: {source}")
    for split in ("training", "validation"):
        expected = select_development_subset(root, split, manifest["counts"][split], manifest["seed"])
        if manifest[split] != expected:
            raise ValueError(f"Selection, class balance or split membership mismatch: {split}")
        if len({record["id"] for record in expected}) != len(expected):
            raise ValueError("Duplicate recording ID.")
    if {r["id"] for r in manifest["training"]} & {r["id"] for r in manifest["validation"]}:
        raise ValueError("Training/validation path overlap.")
    normalization = json.loads((output / "normalization.json").read_text(encoding="utf-8"))
    if normalization["fit_ids"] != [r["id"] for r in manifest["training"]] or normalization["fit_condition"] != "clean_training":
        raise ValueError("Normalization provenance is not exactly the selected clean training subset.")
    if normalization["scalar_count"] != len(manifest["training"]) * 64 * 201 or normalization["variance_ddof"] != 0 or normalization["frozen"] is not True:
        raise ValueError("Incorrect normalization count.")
    stats = GlobalStandardization(normalization["mean"], normalization["std"])

    def array(relative: str, count: int) -> np.ndarray:
        values = np.load(output / relative, mmap_mode="r", allow_pickle=False)
        if values.dtype != np.float32 or values.shape != (count, 64, 201):
            raise ValueError(f"Invalid stored dimensions/dtype: {relative}")
        for row in values:
            if not np.isfinite(row).all():
                raise ValueError(f"Nonfinite cached features: {relative}")
        return values

    raw_train = array("clean_training_log_mel.npy", len(manifest["training"]))
    raw_valid = array("clean_validation_log_mel.npy", len(manifest["validation"]))
    fitted = fit_global_standardization(raw_train)
    if fitted != stats:
        raise ValueError("Stored statistics do not match the clean training cache.")
    training = {name: array(f"training/{name}.npy", len(manifest["training"])) for name in CONDITION_COMPONENTS}
    validation = array("validation/clean.npy", len(manifest["validation"]))
    parameters = json.loads((output / "augmentation_parameters.json").read_text(encoding="utf-8"))
    if len(parameters) != len(manifest["training"]):
        raise ValueError("Parameter manifest length mismatch.")
    rir, noise = inventories if inventories is not None else _preparation_inventories(root)
    maximum_snr_error = 0.0
    for split, raw in (("training", raw_train), ("validation", raw_valid)):
        for index, record in enumerate(manifest[split]):
            samples = _development_waveform(root, record)
            before = samples.copy()
            clean = extract_log_mel(samples)
            np.testing.assert_array_equal(clean, raw[index])
            if split == "validation":
                np.testing.assert_array_equal(standardize_features(clean, stats), validation[index])
                continue
            outputs, draws, achieved = apply_matched_conditions(
                samples, 16000, rir, noise, augmentation_generators(manifest["seed"], index), ffmpeg_path
            )
            saved = parameters[index]
            relative = _relative_parameters(draws, root)
            if saved["id"] != record["id"] or saved["label"] != record["label"] or saved["row"] != index or saved["parameters"] != relative or saved["achieved_snr_db"] != achieved:
                raise ValueError(f"Nonreproducible parameters/SNR for {record['id']}")
            if set(saved["conditions"]) != set(CONDITION_COMPONENTS):
                raise ValueError("Missing or unexpected condition.")
            for condition, keys in CONDITION_COMPONENTS.items():
                if saved["conditions"][condition] != {key: relative[key] for key in keys}:
                    raise ValueError("Individual/full-chain parameters do not match.")
                waveform = outputs[condition]
                if waveform.shape != samples.shape or waveform.dtype != np.float32 or not np.isfinite(waveform).all():
                    raise ValueError("Invalid augmented waveform.")
                features = clean if condition == "baseline" else extract_log_mel(waveform)
                np.testing.assert_array_equal(standardize_features(features, stats), training[condition][index])
            np.testing.assert_array_equal(samples, before)
            _check_injected_snr(draws, achieved)
            maximum_snr_error = max([maximum_snr_error] + [abs(v - draws["noise"]["snr_db"]) for v in achieved.values() if v is not None])
            if (index + 1) % 100 == 0:
                print(f"Validated {index + 1}/{len(manifest[split])} training recordings (all six conditions).", flush=True)
    return {"status": "passed", "training_recordings": len(manifest["training"]),
            "validation_recordings": len(manifest["validation"]), "conditions": list(CONDITION_COMPONENTS),
            "standardized_matrices_checked": 6 * len(manifest["training"]) + len(manifest["validation"]),
            "maximum_injected_snr_error_db": maximum_snr_error, "reproducibility": "bit-identical exhaustive replay"}


def prepare_datasets(
    root: str | Path, output: str | Path, ffmpeg_path: str | Path,
    training_count: int = 4000, validation_count: int = 1000, seed: int = 42,
) -> dict:
    """Generate six matched offline caches, then exhaustively validate and report.

    Output must be a new/empty directory inside data/processed. Clean raw features
    are cached once for fitting/replay; standardized baseline and validation each
    have one shared file. No generated waveform files, test access or training.
    A failed/incomplete run has no successful report and is never silently reused.
    """
    import time
    import hashlib
    import json
    import platform
    import shutil
    import subprocess
    import importlib.metadata
    from datetime import datetime, timezone
    from .augmentations import apply_matched_conditions
    from .features import extract_log_mel, fit_global_standardization, standardize_features

    started = time.perf_counter()
    root, output = Path(root).resolve(), Path(output).resolve()
    processed = (root / "data/processed").resolve()
    if not output.is_relative_to(processed) or output == processed:
        raise ValueError("Choose a dedicated output directory under data/processed.")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Output directory is not empty; choose a new directory. Existing data are never overwritten.")
    records = {split: select_development_subset(root, split, count, seed)
               for split, count in (("training", training_count), ("validation", validation_count))}
    # Six standardized training caches, shared validation, and two raw clean caches.
    estimated_bytes = (7 * training_count + 2 * validation_count) * 64 * 201 * 4 + 9 * 128
    processed.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(processed).free
    print(f"Feature storage estimate: {estimated_bytes:,} bytes ({estimated_bytes/2**30:.3f} GiB), plus JSON metadata; free {free/2**30:.2f} GiB.", flush=True)
    if free < estimated_bytes * 1.1 + 10 * 1024**2:
        raise OSError("Insufficient free space for features plus metadata/safety margin.")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    ffmpeg_version = subprocess.run([str(ffmpeg_path), "-version"], capture_output=True, text=True, check=True, creationflags=flags).stdout.splitlines()[0]
    support = subprocess.run([str(ffmpeg_path), "-hide_banner", "-h", "encoder=libopus"], capture_output=True, text=True, check=True, creationflags=flags)
    if "Encoder libopus" not in support.stdout + support.stderr:
        raise RuntimeError("FFmpeg libopus encoder unavailable.")
    print("Building approved RIR/MUSAN inventories (no test recordings).", flush=True)
    inventories = _preparation_inventories(root)
    output.mkdir(parents=True, exist_ok=True)
    (output / "training").mkdir(exist_ok=True)
    (output / "validation").mkdir(exist_ok=True)
    manifest = {
        "seed": seed, "counts": {"training": training_count, "validation": validation_count},
        **records, "augmentation_fraction": 1.0, "component_streams": COMPONENT_STREAMS,
        "selection_streams": {"training": 0, "validation": 1},
        "condition_components": CONDITION_COMPONENTS,
        "validation_features": "validation/clean.npy (shared by all six conditions)",
        "feature_configuration": {"sample_rate": 16000, "window": "periodic Hann", "win_length": 400,
            "hop_length": 160, "n_fft": 512, "center": True, "pad_mode": "constant", "power": 2,
            "n_mels": 64, "fmin": 0, "fmax": 8000, "htk": False, "norm": "slaney",
            "log": "natural", "floor": 1e-10, "dtype": "float32"},
        "software": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "librosa", "soundfile")},
        "python": platform.python_version(), "platform": platform.platform(), "ffmpeg": ffmpeg_version,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                          for name in ("src/data.py", "src/features.py", "src/augmentations.py", "run_experiments.py")},
    }
    _write_preparation_json(output / "manifest.json", manifest)
    raw = {}
    for split in ("training", "validation"):
        raw[split] = np.lib.format.open_memmap(output / f"clean_{split}_log_mel.npy", mode="w+", dtype=np.float32,
                                              shape=(len(records[split]), 64, 201))
        for index, record in enumerate(records[split]):
            raw[split][index] = extract_log_mel(_development_waveform(root, record))
        raw[split].flush()
        print(f"Cached {len(records[split])} clean {split} log-mel matrices.", flush=True)
    stats = fit_global_standardization(raw["training"])
    _write_preparation_json(output / "normalization.json", {
        "mean": stats.mean, "std": stats.std, "variance_ddof": 0, "fit_condition": "clean_training",
        "fit_ids": [r["id"] for r in records["training"]], "scalar_count": training_count * 64 * 201,
        "frozen": True, "shared_by": list(CONDITION_COMPONENTS) + ["validation", "future_test"],
    })
    caches = {condition: np.lib.format.open_memmap(output / f"training/{condition}.npy", mode="w+", dtype=np.float32,
                                                  shape=(training_count, 64, 201)) for condition in CONDITION_COMPONENTS}
    validation = np.lib.format.open_memmap(output / "validation/clean.npy", mode="w+", dtype=np.float32,
                                           shape=(validation_count, 64, 201))
    for index, features in enumerate(raw["validation"]):
        validation[index] = standardize_features(features, stats)
    validation.flush()
    provenance = []
    for index, record in enumerate(records["training"]):
        samples = _development_waveform(root, record)
        before = samples.copy()
        outputs, draws, achieved = apply_matched_conditions(
            samples, 16000, *inventories, augmentation_generators(seed, index), ffmpeg_path
        )
        np.testing.assert_array_equal(samples, before)
        _check_injected_snr(draws, achieved)
        for condition, waveform in outputs.items():
            if waveform.shape != samples.shape or waveform.dtype != np.float32 or not np.isfinite(waveform).all():
                raise ValueError("Invalid augmented waveform.")
            features = raw["training"][index] if condition == "baseline" else extract_log_mel(waveform)
            caches[condition][index] = standardize_features(features, stats)
        relative = _relative_parameters(draws, root)
        provenance.append({"id": record["id"], "label": record["label"], "row": index,
                           "parameters": relative, "achieved_snr_db": achieved,
                           "conditions": {name: {key: relative[key] for key in keys}
                                          for name, keys in CONDITION_COMPONENTS.items()}})
        if (index + 1) % 100 == 0:
            print(f"Generated {index + 1}/{training_count} training IDs, all six conditions.", flush=True)
    for cache in caches.values():
        cache.flush()
    _write_preparation_json(output / "augmentation_parameters.json", provenance)
    generation_seconds = time.perf_counter() - started
    print("Generation complete; beginning exhaustive cache/parameter/reproducibility validation.", flush=True)
    validation_start = time.perf_counter()
    validation_report = validate_prepared_datasets(root, output, ffmpeg_path, inventories=inventories)
    report = {
        "status": "complete_and_verified", "generation_seconds": generation_seconds,
        "validation_seconds": time.perf_counter() - validation_start,
        "total_seconds": time.perf_counter() - started,
        "estimated_feature_bytes": estimated_bytes,
        "artifact_storage_bytes_excluding_report": sum(p.stat().st_size for p in output.rglob("*") if p.is_file()),
        "validation": validation_report,
        "timing_boundaries": "Generation includes inventories, loading, fitting, all augmentations/features and serialization; validation is a separate exhaustive replay; total includes both. Report writing is excluded.",
    }
    _write_preparation_json(output / "report.json", report)
    print(json.dumps(report, indent=2), flush=True)
    return report

