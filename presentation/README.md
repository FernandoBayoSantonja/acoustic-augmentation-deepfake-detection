# Presentation

[Main presentation (PDF)](main/Presentation.pdf) — 17 slides by Fernando Bayo Santonja, December 2026. Covers the research question, acoustic augmentation pipeline, validation, experimental results and device diversity investigation.

## Spectrograms

The [spectrograms](spectrograms/) directory contains the original and four augmented speech spectrograms, their [recorded parameters](spectrograms/parameters.json) and the [generation script](spectrograms/generate.py).

To regenerate the spectrograms, run from the repository root in a separate reproduction workspace:

```sh
python presentation/spectrograms/generate.py
```

This requires the original data resources, regenerated Stage 10 caches and the recorded FFmpeg build (available through `FFMPEG_PATH` or `PATH`). The script overwrites the generated images. Regeneration has not been independently verified.

Editable LaTeX sources are not included. Detailed experimental evidence is available in [results](../results/README.md).
