# phm-signal-toolkit

A compact Python toolkit for rotating-machinery signal experiments: deterministic synthetic vibration data, Hann-windowed spectra, FFT-based Hilbert envelope analysis, interpretable health indicators, and transparent baseline anomaly scoring.

Built by [ERIM Team](https://github.com/erim-team). The package is clean-room, self-contained, and uses NumPy as its only runtime dependency.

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
phm-toolkit generate --regime bearing_outer_race --output /tmp/bearing.csv

# Compute time/frequency features and envelope peaks.
phm-toolkit analyze --input /tmp/bearing.csv

# Compare all four regimes against a known-normal baseline.
phm-toolkit benchmark

# Regenerate the SVG shown above.
phm-toolkit render-demo --output docs/assets/envelope_spectrum_demo.svg
```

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
