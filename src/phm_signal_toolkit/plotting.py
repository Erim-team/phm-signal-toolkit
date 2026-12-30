"""Small dependency-free SVG renderer for diagnostic charts."""

from __future__ import annotations

from html import escape
from pathlib import Path

import numpy as np

from .spectral import envelope_spectrum
from .synthetic import generate_signal


def _decimate(x: np.ndarray, y: np.ndarray, max_points: int = 1_600) -> tuple[np.ndarray, np.ndarray]:
    if x.size <= max_points:
        return x, y
    indexes = np.linspace(0, x.size - 1, max_points).astype(int)
    return x[indexes], y[indexes]


def _polyline(
    x: np.ndarray,
    y: np.ndarray,
    box: tuple[float, float, float, float],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
) -> str:
    left, top, width, height = box
    x0, x1 = xlim
    y0, y1 = ylim
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    px = left + (x - x0) / (x1 - x0) * width
    py = top + height - (y - y0) / (y1 - y0) * height
    # Store hundredths of a pixel as integers to keep dense SVG paths compact.
    points = " ".join(f"{round(a * 100)},{round(b * 100)}" for a, b in zip(px, py))
    return points


def _line(points: str, color: str, width: float = 1.6, opacity: float = 1.0) -> str:
    return (
        f'<polyline points="{points}" fill="none" stroke="{color}" '
        f'transform="scale(.01)" stroke-width="{width * 100:g}" stroke-linejoin="round" stroke-linecap="round" opacity="{opacity}" />'
    )


def _text(x: float, y: float, content: str, size: int = 13, color: str = "#d7e0ea", anchor: str = "start", weight: int = 400) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" fill="{color}" font-size="{size}" '
        f'font-family="Inter, ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif" '
        f'text-anchor="{anchor}" font-weight="{weight}">{escape(content)}</text>'
    )


def _axis(box: tuple[float, float, float, float], x_label: str, y_label: str) -> list[str]:
    left, top, width, height = box
    bottom = top + height
    right = left + width
    parts = [
        f'<rect x="{left}" y="{top}" width="{width}" height="{height}" fill="#101823" stroke="#314154" rx="8" />',
        f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#607086" stroke-width="1" />',
        _text(left + width / 2, bottom + 34, x_label, anchor="middle", color="#91a1b5"),
        f'<text x="{left - 43}" y="{top + height / 2}" fill="#91a1b5" font-size="13" font-family="Inter, ui-sans-serif, system-ui" text-anchor="middle" transform="rotate(-90 {left - 43} {top + height / 2})">{escape(y_label)}</text>',
    ]
    for frac in (0.25, 0.5, 0.75):
        x = left + width * frac
        y = top + height * frac
        parts.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{bottom}" stroke="#263344" stroke-width="0.8" />')
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" stroke="#263344" stroke-width="0.8" />')
    return parts


def render_diagnostic_svg(
    output_path: str | Path,
    sample_rate_hz: float = 12_000.0,
    duration_s: float = 1.0,
    shaft_rpm: float = 1_800.0,
    seed: int = 42,
) -> Path:
    """Render a polished two-panel normal-vs-bearing-fault diagnostic SVG."""

    normal = generate_signal("normal", sample_rate_hz, duration_s, shaft_rpm, seed=seed)
    faulty = generate_signal("bearing_outer_race", sample_rate_hz, duration_s, shaft_rpm, seed=seed)
    assert faulty.fault_frequency_hz is not None

    width, height = 1100, 700
    top_box = (70.0, 82.0, 990.0, 218.0)
    bottom_box = (70.0, 398.0, 990.0, 222.0)
    view_seconds = min(0.25, duration_s)
    sample_count = int(view_seconds * sample_rate_hz)
    wave_t = normal.time_s[:sample_count]
    wave_normal = normal.signal[:sample_count]
    wave_fault = faulty.signal[:sample_count]
    y_abs = max(float(np.max(np.abs(wave_normal))), float(np.max(np.abs(wave_fault)))) * 1.18

    freq_n, env_n = envelope_spectrum(normal.signal, sample_rate_hz)
    freq_f, env_f = envelope_spectrum(faulty.signal, sample_rate_hz)
    max_freq = min(500.0, sample_rate_hz / 2.0)
    valid = freq_f <= max_freq
    freq_f = freq_f[valid]
    env_f = env_f[valid]
    valid_n = freq_n <= max_freq
    freq_n = freq_n[valid_n]
    env_n = env_n[valid_n]
    env_max = max(float(np.max(env_n)), float(np.max(env_f))) * 1.28

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="PHM envelope diagnostic demo">',
        '<rect width="1100" height="700" fill="#08111c" />',
        '<rect x="18" y="18" width="1064" height="664" rx="18" fill="#0b1520" stroke="#24364a" />',
        _text(48, 48, "Rotating machinery diagnostic demo", size=22, weight=700, color="#f4f8fb"),
        _text(760, 48, "normal", color="#48d6d2"),
        _text(845, 48, "bearing outer race", color="#ffad4f"),
        f'<line x1="735" y1="43" x2="754" y2="43" stroke="#48d6d2" stroke-width="3" />',
        f'<line x1="819" y1="43" x2="838" y2="43" stroke="#ffad4f" stroke-width="3" />',
    ]
    parts += _axis(top_box, "time (s)", "acceleration")
    parts += _axis(bottom_box, "frequency (Hz)", "envelope magnitude")

    xlim = (0.0, float(view_seconds))
    ylim = (-y_abs, y_abs)
    dx, dy = _decimate(wave_t, wave_normal)
    parts.append(_line(_polyline(dx, dy, top_box, xlim, ylim), "#48d6d2", 1.5, 0.95))
    dx, dy = _decimate(wave_t, wave_fault)
    parts.append(_line(_polyline(dx, dy, top_box, xlim, ylim), "#ffad4f", 1.35, 0.9))
    parts.append(_text(72, 72, "Time waveform — first 250 ms", color="#c9d6e4", weight=650))
    parts.append(_text(1058, 72, f"shaft {shaft_rpm:.0f} rpm", anchor="end", color="#91a1b5"))

    flim = (0.0, float(max_freq))
    elim = (0.0, env_max)
    parts.append(_line(_polyline(freq_n, env_n, bottom_box, flim, elim), "#48d6d2", 1.6, 0.95))
    parts.append(_line(_polyline(freq_f, env_f, bottom_box, flim, elim), "#ffad4f", 1.7, 0.95))
    parts.append(_text(72, 388, "Envelope spectrum — modulation at the bearing fault frequency", color="#c9d6e4", weight=650))

    left, top, chart_width, chart_height = bottom_box
    bottom = top + chart_height
    for harmonic in (1, 2, 3):
        marker = faulty.fault_frequency_hz * harmonic
        if marker > max_freq:
            continue
        mx = left + marker / max_freq * chart_width
        parts.append(f'<line x1="{mx:.1f}" y1="{top}" x2="{mx:.1f}" y2="{bottom}" stroke="#ff6f91" stroke-width="1.2" stroke-dasharray="5 5" opacity="0.85" />')
        parts.append(_text(mx + 6, top + 20, f"{harmonic}× BPFO {marker:.1f} Hz", size=11, color="#ff9eb7", weight=600))

    for hz in range(0, int(max_freq) + 1, 100):
        tx = left + hz / max_freq * chart_width
        parts.append(_text(tx, bottom + 18, str(hz), size=11, color="#7f90a5", anchor="middle"))
    parts.append(_text(width / 2, 668, "Deterministic synthetic data · Hann FFT · Hilbert envelope via FFT analytic signal", size=12, color="#718398", anchor="middle"))
    parts.append("</svg>")

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return path
