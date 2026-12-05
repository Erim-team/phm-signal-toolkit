"""FFT, envelope, and peak utilities implemented with NumPy only."""

from __future__ import annotations

import numpy as np


def magnitude_spectrum(signal: np.ndarray, sample_rate_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the single-sided Hann-windowed FFT magnitude spectrum."""

    x = np.asarray(signal, dtype=float)
    if x.ndim != 1 or x.size < 4:
        raise ValueError("signal must be a one-dimensional array with at least four samples")
    window = np.hanning(x.size)
    scale = 2.0 / np.sum(window)
    spectrum = np.abs(np.fft.rfft(x * window)) * scale
    if spectrum.size:
        spectrum[0] *= 0.5
    if x.size % 2 == 0 and spectrum.size:
        spectrum[-1] *= 0.5
    frequencies = np.fft.rfftfreq(x.size, d=1.0 / sample_rate_hz)
    return frequencies, spectrum


def analytic_signal(signal: np.ndarray) -> np.ndarray:
    """Compute the analytic signal using the FFT, with no SciPy dependency."""

    x = np.asarray(signal, dtype=float)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("signal must be a non-empty one-dimensional array")
    spectrum = np.fft.fft(x)
    multiplier = np.zeros(x.size)
    multiplier[0] = 1.0
    if x.size % 2 == 0:
        multiplier[1 : x.size // 2] = 2.0
        multiplier[x.size // 2] = 1.0
    else:
        multiplier[1 : (x.size + 1) // 2] = 2.0
    return np.fft.ifft(spectrum * multiplier)


def envelope(signal: np.ndarray) -> np.ndarray:
    """Return the amplitude envelope of a real signal."""

    return np.abs(analytic_signal(signal))


def envelope_spectrum(signal: np.ndarray, sample_rate_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the spectrum of the DC-removed analytic-signal envelope."""

    env = envelope(signal)
    env = env - float(np.mean(env))
    return magnitude_spectrum(env, sample_rate_hz)


def top_k_peaks(
    frequencies: np.ndarray,
    magnitudes: np.ndarray,
    k: int = 5,
    min_frequency_hz: float = 0.0,
) -> list[tuple[float, float]]:
    """Find up to ``k`` local spectral peaks, ordered by descending magnitude."""

    freqs = np.asarray(frequencies, dtype=float)
    mags = np.asarray(magnitudes, dtype=float)
    if freqs.size != mags.size or freqs.size < 3:
        return []
    candidates: list[tuple[float, float]] = []
    for index in range(1, mags.size - 1):
        if freqs[index] < min_frequency_hz:
            continue
        if mags[index] >= mags[index - 1] and mags[index] > mags[index + 1]:
            candidates.append((float(freqs[index]), float(mags[index])))
    candidates.sort(key=lambda item: item[1], reverse=True)
    return candidates[: max(0, k)]
