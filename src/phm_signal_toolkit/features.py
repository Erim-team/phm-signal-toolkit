"""Transparent health indicators and a small baseline anomaly detector."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping

import numpy as np

from .spectral import magnitude_spectrum, top_k_peaks


def _vector(signal: np.ndarray) -> np.ndarray:
    x = np.asarray(signal, dtype=float)
    if x.ndim != 1 or x.size < 4:
        raise ValueError("signal must be a one-dimensional array with at least four samples")
    return x


def rms(signal: np.ndarray) -> float:
    x = _vector(signal)
    return float(np.sqrt(np.mean(x * x)))


def peak_to_peak(signal: np.ndarray) -> float:
    x = _vector(signal)
    return float(np.max(x) - np.min(x))


def crest_factor(signal: np.ndarray) -> float:
    x = _vector(signal)
    baseline = rms(x)
    return float(np.max(np.abs(x)) / baseline) if baseline else 0.0


def kurtosis(signal: np.ndarray) -> float:
    x = _vector(signal)
    centered = x - float(np.mean(x))
    variance = float(np.mean(centered**2))
    return float(np.mean(centered**4) / (variance * variance)) if variance else 0.0


def skewness(signal: np.ndarray) -> float:
    x = _vector(signal)
    centered = x - float(np.mean(x))
    variance = float(np.mean(centered**2))
    return float(np.mean(centered**3) / (variance**1.5)) if variance else 0.0


def dominant_freq_hz(signal: np.ndarray, sample_rate_hz: float, min_frequency_hz: float = 1.0) -> float:
    frequencies, magnitudes = magnitude_spectrum(_vector(signal), sample_rate_hz)
    peaks = top_k_peaks(frequencies, magnitudes, k=1, min_frequency_hz=min_frequency_hz)
    return peaks[0][0] if peaks else 0.0


def band_energy_ratio(
    signal: np.ndarray,
    sample_rate_hz: float,
    low_hz: float,
    high_hz: float,
) -> float:
    """Return the fraction of spectral energy in a frequency band."""

    frequencies, magnitudes = magnitude_spectrum(_vector(signal), sample_rate_hz)
    total = float(np.sum(magnitudes * magnitudes))
    if total == 0.0:
        return 0.0
    mask = (frequencies >= low_hz) & (frequencies <= high_hz)
    return float(np.sum(magnitudes[mask] * magnitudes[mask]) / total)


def feature_dict(signal: np.ndarray, sample_rate_hz: float) -> dict[str, float]:
    """Compute a compact, interpretable feature set."""

    shaft_band = band_energy_ratio(signal, sample_rate_hz, 5.0, 250.0)
    high_band = band_energy_ratio(signal, sample_rate_hz, 500.0, sample_rate_hz / 2.0)
    return {
        "rms": rms(signal),
        "peak_to_peak": peak_to_peak(signal),
        "crest_factor": crest_factor(signal),
        "kurtosis": kurtosis(signal),
        "skewness": skewness(signal),
        "dominant_freq_hz": dominant_freq_hz(signal, sample_rate_hz),
        "shaft_band_energy_ratio": shaft_band,
        "high_band_energy_ratio": high_band,
    }


@dataclass
class BaselineDetector:
    """Transparent baseline scorer combining z-scores and IQR excursions.

    ``fit`` expects baseline feature dictionaries from known-normal operation.
    ``score`` returns the maximum normalized excursion across features, so the
    decision can always be explained feature by feature.
    """

    threshold: float = 3.0
    centers: dict[str, float] = field(default_factory=dict)
    scales: dict[str, float] = field(default_factory=dict)
    iqr_bounds: dict[str, tuple[float, float]] = field(default_factory=dict)

    def fit(self, baseline_samples: Iterable[Mapping[str, float]]) -> "BaselineDetector":
        rows = [dict(row) for row in baseline_samples]
        if len(rows) < 2:
            raise ValueError("at least two baseline samples are required")
        keys = sorted(set(rows[0]).intersection(*(set(row) for row in rows)))
        if not keys:
            raise ValueError("baseline samples share no feature names")
        self.centers.clear()
        self.scales.clear()
        self.iqr_bounds.clear()
        for key in keys:
            values = np.asarray([float(row[key]) for row in rows], dtype=float)
            mean = float(np.mean(values))
            std = float(np.std(values))
            q1, median, q3 = np.percentile(values, [25.0, 50.0, 75.0])
            iqr = float(q3 - q1)
            self.centers[key] = mean
            self.scales[key] = std if std > 1e-12 else max(abs(mean) * 0.02, 1e-6)
            self.iqr_bounds[key] = (float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr))
        return self

    def explain(self, sample: Mapping[str, float]) -> dict[str, dict[str, float | bool]]:
        if not self.centers:
            raise ValueError("detector has not been fitted")
        details: dict[str, dict[str, float | bool]] = {}
        for key, center in self.centers.items():
            if key not in sample:
                continue
            value = float(sample[key])
            z = abs(value - center) / self.scales[key]
            low, high = self.iqr_bounds[key]
            outside_iqr = bool(value < low or value > high)
            details[key] = {
                "value": value,
                "abs_z": float(z),
                "iqr_low": float(low),
                "iqr_high": float(high),
                "outside_iqr": outside_iqr,
            }
        return details

    def score(self, sample: Mapping[str, float]) -> dict[str, object]:
        details = self.explain(sample)
        if not details:
            raise ValueError("sample contains none of the fitted features")
        max_z = max(float(row["abs_z"]) for row in details.values())
        iqr_votes = sum(1 for row in details.values() if bool(row["outside_iqr"]))
        return {
            "score": float(max_z),
            "threshold": float(self.threshold),
            "is_anomaly": bool(max_z >= self.threshold or iqr_votes >= 2),
            "iqr_votes": iqr_votes,
            "details": details,
        }

    def predict(self, sample: Mapping[str, float]) -> bool:
        return bool(self.score(sample)["is_anomaly"])
