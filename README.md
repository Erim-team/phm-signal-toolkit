# phm-signal-toolkit

Part of [ERIM Team Open Source](https://erim-team.github.io) · [Repository](https://github.com/erim-team/phm-signal-toolkit) · [Discussions](https://github.com/erim-team/phm-signal-toolkit/discussions)

A compact Python toolkit for rotating-machinery signal experiments: deterministic synthetic vibration data, Hann-windowed spectra, FFT-based Hilbert envelope analysis, interpretable health indicators, and transparent baseline anomaly scoring.

Built by [ERIM Team](https://www.erim-team.com) · [contact@erim-team.com](mailto:contact@erim-team.com)

The package is clean-room, self-contained, and uses NumPy as its only runtime dependency.

![Envelope spectrum diagnostic demo](docs/assets/envelope_spectrum_demo.svg)

## Why it exists

Prognostics and health-management examples often hide their assumptions behind large frameworks or opaque detectors. This toolkit keeps the chain inspectable:

- synthetic regimes with known shaft and bearing modulation frequencies;
- deterministic seeds for repeatable tests and demonstrations;
- envelope analysis implemented directly with the FFT analytic signal;
- feature-level z-score and IQR explanations instead of black-box anomaly labels;
- an SVG renderer with no plotting dependency, useful in minimal environments and CI.

## Install

```bash
python -m pip install -e .
```

For development:

```bash
python -m pip install -e '.[dev]'
pytest
```

## CLI quick start

```bash
# Write a deterministic bearing-fault waveform.
phm-toolkit generate --regime bearing_outer_race --output bearing.csv

# Compute time/frequency features and envelope peaks.
phm-toolkit analyze --input bearing.csv

# Compare all four regimes against a known-normal baseline.
phm-toolkit benchmark

# Regenerate the SVG shown above.
phm-toolkit render-demo --output docs/assets/envelope_spectrum_demo.svg
```

## Compare three synthetic conditions in v0.2.0

```bash
phm-toolkit render-benchmark --seed 42 --output-dir docs/assets
```

![Three synthetic vibration spectrograms](docs/assets/stft_comparison_demo.svg)

[Summary table](docs/assets/stft_comparison_demo.md) · [All features](docs/assets/stft_comparison_demo.json)

All three traces use one second at 12 kHz, 1,800 rpm and 24 dB SNR.
Look for the 2.4 kHz resonance in the outer-race example and the strong
60 Hz second harmonic in the misalignment example.

`stft_magnitude` returns frequencies, frame centers and a frequency-by-time
matrix. Each complete 100 ms periodic Hann window advances 10 ms.
Magnitude is the absolute real FFT divided by the window sum, without doubling.
The shared scale uses 20 log10 of magnitude relative to one signal unit.
The SVG pools peaks within each display row and leaves the edges without
complete frames blank. No plotting library is required.

The score is the largest absolute standardized feature deviation across
eight healthy reference runs (seeds starting at 10, skipping the test seed).
Small reference spreads can produce very large scores. These synthetic scores
illustrate feature separation and cannot establish field severity or accuracy.

## Python example

```python
from phm_signal_toolkit import BaselineDetector, feature_dict, generate_signal
from phm_signal_toolkit.spectral import envelope_spectrum, top_k_peaks

normal = generate_signal("normal", seed=7)
fault = generate_signal("bearing_outer_race", seed=7)

freqs, envelope_mag = envelope_spectrum(fault.signal, 12_000)
print(top_k_peaks(freqs, envelope_mag, k=3, min_frequency_hz=10))

baseline = [feature_dict(generate_signal("normal", seed=s).signal, 12_000) for s in range(5)]
detector = BaselineDetector().fit(baseline)
print(detector.score(feature_dict(fault.signal, 12_000))["is_anomaly"])
```

## Signal regimes

| Regime | Transparent model |
| --- | --- |
| `normal` | low shaft harmonic content plus stationary measurement noise |
| `imbalance` | elevated once-per-revolution shaft component |
| `misalignment` | elevated 2× shaft component with smaller 1× and 3× terms |
| `bearing_outer_race` | deterministic pulse train at estimated BPFO exciting a decaying resonance |

The simplified bearing geometry defaults to eight rolling elements, an 8 mm element diameter, and a 40 mm pitch diameter. With the default 1,800 rpm shaft speed, the outer-race frequency is 96 Hz.

## Repository layout

```text
src/phm_signal_toolkit/  package modules and CLI
tests/                   pytest suite
docs/assets/             generated SVG diagnostic asset
.github/workflows/       continuous integration
```

## License

MIT © 2026 ERIM Team / Jerry Li
