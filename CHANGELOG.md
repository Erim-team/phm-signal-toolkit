# Changelog

## v0.2.1 — 2026-12-30

- Aligned the package version and CLI `--version` output with the release tag.

## v0.2.0

- Added NumPy STFT magnitudes and a shared-scale SVG comparison for three synthetic conditions.
- Added `phm-toolkit render-benchmark` with deterministic JSON and Markdown summaries and baseline scores.

## v0.1.0 — 2026-12-06

### Added
- Deterministic synthetic rotating-machinery signal generator supporting `normal`, `imbalance`, `bearing_outer_race`, and `misalignment` regimes.
- Hann-windowed FFT magnitude spectrum, FFT-based Hilbert envelope spectrum, and top-k peak extraction with zero SciPy requirement.
- Interpretable time/frequency health indicators (`rms`, `peak_to_peak`, `crest_factor`, `kurtosis`, `skewness`, `dominant_freq_hz`, `band_energy_ratio`) and transparent baseline z-score/IQR anomaly scorer (`BaselineDetector`).
- Dependency-free dark-theme SVG diagnostic renderer (`render-demo`) with cleanly separated panel titles and bearing harmonic markers.
- `phm-toolkit` CLI with `generate`, `analyze`, `benchmark`, `render-demo`, and `-V/--version`.
- Unit test suite and Python 3.10–3.12 GitHub Actions CI workflow.
