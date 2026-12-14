"""Prepare verified caches or run the approved six-condition CPU experiment."""

import sys
from pathlib import Path
_PUBLICATION_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PUBLICATION_ROOT))
sys.path.insert(0, str(_PUBLICATION_ROOT / "scripts"))

import argparse
import json
import os
from pathlib import Path
import shutil

from src.data import prepare_datasets, validate_prepared_datasets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "validate", "run", "smoke"))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=Path("data/processed/stage10_seed42"))
    parser.add_argument("--train-count", type=int, default=4000)
    parser.add_argument("--validation-count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ffmpeg", default=os.environ.get("FFMPEG_PATH"))
    parser.add_argument("--cache", type=Path, help="Verified Stage 10 directory; defaults depend on action.")
    parser.add_argument("--results", type=Path, help="Dedicated experiment results directory.")
    args = parser.parse_args()
    if args.action in ("run", "smoke"):
        from src.train import run_suite
        if args.seed != 42:
            parser.error("The approved experiment uses seed 42 only.")
        root = args.root.resolve()
        smoke = args.action == "smoke"
        cache = args.cache or Path("data/processed/stage10_smoke" if smoke else "data/processed/stage10_seed42")
        results = args.results or Path("results/stage12_smoke" if smoke else "results/augmentation_comparison")
        run_suite(root, cache if cache.is_absolute() else root/cache,
                  results if results.is_absolute() else root/results, smoke=smoke)
        return
    ffmpeg = args.ffmpeg or shutil.which("ffmpeg")
    if ffmpeg is None:
        installed = (Path(os.environ.get("LOCALAPPDATA", "")) /
                     "Microsoft/WinGet/Packages/Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe/ffmpeg-9.1-full_build/bin/ffmpeg.exe")
        if installed.is_file():
            ffmpeg = str(installed)
    if ffmpeg is None:
        parser.error("FFmpeg not found. Set FFMPEG_PATH or supply --ffmpeg with its executable path.")
    root = args.root.resolve()
    output = args.output if args.output.is_absolute() else root / args.output
    if args.action == "prepare":
        prepare_datasets(root, output, ffmpeg, args.train_count, args.validation_count, args.seed)
    else:
        print(json.dumps(validate_prepared_datasets(root, output, ffmpeg), indent=2))


if __name__ == "__main__":
    from atomic_write_retry import legacy_layout
    with legacy_layout(_PUBLICATION_ROOT):
        main()
