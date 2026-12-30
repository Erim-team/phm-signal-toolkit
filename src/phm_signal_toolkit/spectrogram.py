"""Fixed-scale, vector STFT comparison for three synthetic conditions."""

import json
from pathlib import Path

import numpy as np

from .features import BaselineDetector, feature_dict
from .plotting import _text
from .synthetic import generate_signal

RATE = 12_000
WINDOW = 1200
HOP = 120
CASES = {"normal": "Healthy", "bearing_outer_race": "Bearing Wear",
         "misalignment": "Shaft Misalignment"}
PALETTE = ("#111e37", "#192e54", "#22477a", "#235f94", "#207f9f", "#1eaaa6",
           "#43c9aa", "#94df9c", "#ede285", "#ffb554", "#ff8144", "#ffeadd")


def stft_magnitude(signal, sample_rate_hz, window=WINDOW, hop=HOP):
    """Return bin frequencies, frame centers and magnitude [frequency, time]."""
    x = np.asarray(signal, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all() or not 3 <= window <= x.size:
        raise ValueError("expected a finite vector with at least one complete window")
    if not np.isfinite(sample_rate_hz) or sample_rate_hz <= 0 or not 1 <= hop <= window:
        raise ValueError("invalid sample rate or hop")
    frames = np.lib.stride_tricks.sliding_window_view(x, window)[::hop]
    weights = np.hanning(window + 1)[:-1]
    magnitude = np.abs(np.fft.rfft(frames * weights, axis=1)) / weights.sum()
    times = (np.arange(len(frames)) * hop + window / 2) / sample_rate_hz
    return np.fft.rfftfreq(window, 1 / sample_rate_hz), times, magnitude.T


def _height(hz):
    # Expand the shaft harmonics while retaining the full resonance band.
    return np.rint(300 * np.log1p(hz / 70) / np.log1p(RATE / 140)).astype(int)


def _heatmap(left, frequencies, times, magnitude):
    # Pool only bins that occupy the same display row, preserving narrow peaks.
    y = _height(frequencies)
    peaks = np.zeros((301, len(times)))
    np.maximum.at(peaks, y, magnitude)
    db = 20 * np.log10(np.maximum(peaks, 1e-4))
    levels = np.clip(np.floor((db + 80) / 5), 0, len(PALETTE) - 1).astype(int)
    edges = np.rint(350 * np.r_[times - HOP / (2 * RATE), times[-1] + HOP / (2 * RATE)]).astype(int)
    rows = np.unique(y)
    bounds = np.r_[0, (rows[:-1] + rows[1:] + 1) // 2, 301]
    paths = [[] for _ in PALETTE]
    for row, lo, hi in zip(rows, bounds, bounds[1:]):
        values = levels[row]
        starts = np.r_[0, np.flatnonzero(np.diff(values)) + 1, len(values)]
        for a, b in zip(starts, starts[1:]):
            paths[values[a]].append(f"M{left + edges[a]} {501-hi}h{edges[b]-edges[a]}v{hi-lo}H{left+edges[a]}Z")
    return [f'<path fill="{color}" d="{"".join(commands)}"/>' for color, commands in zip(PALETTE, paths) if commands]


def _svg(panels):
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720" viewBox="0 0 1280 720" role="img">',
        '<title>Short-time Fourier magnitude of three synthetic vibration signals</title>',
        '<rect width="1280" height="720" fill="#081321"/>',
        _text(54, 48, "ROTATING MACHINERY    /    SYNTHETIC BENCHMARK", 15, "#65dbcb", weight=700),
        _text(52, 97, "Vibration signatures over time", 36, "#ffffff", weight=700),
        _text(1220, 93, "1,800 rpm   ·   12 kHz   ·   24 dB SNR", 18, anchor="end"),
        _text(84, 166, "Hz", 16, anchor="end"),
    ]
    for hz in (0, 60, 200, 500, 1000, 2400, 6000):
        parts.append(_text(84, 505 - _height(hz), str(hz), 15, anchor="end"))
    for i, (row, data) in enumerate(panels):
        left = 98 + 390 * i
        mid = left + 175
        parts.append(_text(mid, 167, row["condition"], 23, "#ffffff", "middle", 650))
        parts.append(f'<rect x="{left}" y="200" width="350" height="301" fill="#050c16"/>')
        parts.append('<g shape-rendering="crispEdges">')
        parts.extend(_heatmap(left, *data))
        parts.append("</g>")
        for fraction in (0, 0.25, 0.5, 0.75, 1):
            parts.append(_text(round(left + 350 * fraction), 526, f"{fraction:g}", 14, anchor="middle"))
        parts.append(_text(mid, 555, "Time (s)", 15, "#abc3dc", "middle"))
        summary = f'RMS {row["rms"]:.3f}    ·    Dominant {row["dominant_freq_hz"]:.0f} Hz'
        parts.append(_text(mid, 598, summary, 18, "#83e4d3", "middle", 600))
    parts.append(_text(52, 660, "STFT magnitude (dB re 1)", 16))
    for i, color in enumerate(PALETTE):
        x = 298 + i * 36
        parts.append(f'<rect x="{x}" y="645" width="36" height="16" fill="{color}"/>')
        if i % 2 == 0:
            parts.append(_text(x, 684, str(-80 + 5 * i), 13, anchor="middle"))
    parts.extend([_text(730, 684, "≥ −25", 13, anchor="end"),
                  _text(1220, 657, "100 ms Hann window   /   10 ms hop", 16, anchor="end"),
                  _text(1220, 685, "Complete frames only   ·   log(1 + Hz / 70) axis", 14, "#abc3dc", "end"),
                  "</svg>"])
    return "\n".join(parts) + "\n"


def render_benchmark(directory: Path, seed: int = 42) -> list[dict]:
    """Write an SVG and two summaries of the same held-out waveforms."""
    baseline = [feature_dict(generate_signal(seed=i).signal, RATE)
                for i in range(10, 19) if i != seed][:8]
    detector = BaselineDetector().fit(baseline)
    rows, panels = [], []
    lines = ["# Synthetic STFT benchmark", "", f"Seed {seed} · 12 kHz · 1,800 rpm · 24 dB SNR", "",
             "| Condition | RMS | Crest factor | Dominant Hz | Max absolute z |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for regime, label in CASES.items():
        signal = generate_signal(regime, sample_rate_hz=RATE, seed=seed).signal
        features = feature_dict(signal, RATE)
        row = {"condition": label, **features, "score": detector.score(features)["score"]}
        rows.append(row)
        panels.append((row, stft_magnitude(signal, RATE)))
        lines.append(f'| {label} | {row["rms"]:.5f} | {row["crest_factor"]:.3f} | '
                     f'{row["dominant_freq_hz"]:g} | {row["score"]:.3f} |')
    directory.mkdir(parents=True, exist_ok=True)
    stem = directory / "stft_comparison_demo"
    stem.with_suffix(".svg").write_text(_svg(panels), encoding="utf-8")
    stem.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    payload = {"seed": seed, "sample_rate_hz": RATE, "conditions": rows}
    stem.with_suffix(".json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return rows
