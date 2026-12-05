"""Deterministic synthetic vibration signals for rotating machinery."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

REGIMES = ("normal", "imbalance", "bearing_outer_race", "misalignment")


@dataclass(frozen=True)
class SyntheticSignal:
    """A synthetic waveform and the metadata needed to interpret it."""

    time_s: np.ndarray
    signal: np.ndarray
    regime: str
    shaft_hz: float
    fault_frequency_hz: float | None


def bearing_outer_race_frequency(
    shaft_hz: float,
    rolling_elements: int = 8,
    ball_diameter: float = 0.008,
    pitch_diameter: float = 0.040,
    contact_angle_rad: float = 0.0,
) -> float:
    """Estimate the outer-race fault frequency for a simple rolling bearing."""

    ratio = (ball_diameter / pitch_diameter) * np.cos(contact_angle_rad)
    return float((rolling_elements / 2.0) * shaft_hz * (1.0 - ratio))


def _add_measurement_noise(signal: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    noise = rng.standard_normal(signal.size)
    signal_power = float(np.mean(signal * signal))
    noise_power = float(np.mean(noise * noise))
    if signal_power > 0.0 and noise_power > 0.0:
        target_noise_power = signal_power / (10.0 ** (snr_db / 10.0))
        noise *= np.sqrt(target_noise_power / noise_power)
    return signal + noise


def generate_signal(
    regime: str = "normal",
    sample_rate_hz: float = 12_000.0,
    duration_s: float = 1.0,
    shaft_rpm: float = 1_800.0,
    snr_db: float = 24.0,
    seed: int = 42,
) -> SyntheticSignal:
    """Generate a deterministic vibration waveform for one machine regime.

    The models are intentionally transparent and compact: deterministic shaft
    harmonics plus measurement noise, with bearing faults represented as a
    periodic pulse train exciting a decaying high-frequency resonance.
    """

    if regime not in REGIMES:
        raise ValueError(f"unknown regime {regime!r}; expected one of {', '.join(REGIMES)}")
    if sample_rate_hz <= 0 or duration_s <= 0 or shaft_rpm <= 0:
        raise ValueError("sample_rate_hz, duration_s, and shaft_rpm must be positive")

    count = int(round(sample_rate_hz * duration_s))
    if count < 16:
        raise ValueError("the requested signal is too short")

    t = np.arange(count, dtype=float) / sample_rate_hz
    shaft_hz = shaft_rpm / 60.0
    rng = np.random.default_rng(seed)
    x = 0.04 * np.sin(2.0 * np.pi * shaft_hz * t)
    x += 0.012 * np.sin(2.0 * np.pi * 2.0 * shaft_hz * t + 0.35)
    fault_frequency: float | None = None

    if regime == "imbalance":
        x += 0.42 * np.sin(2.0 * np.pi * shaft_hz * t - 0.2)
    elif regime == "misalignment":
        x += 0.16 * np.sin(2.0 * np.pi * shaft_hz * t + 0.1)
        x += 0.36 * np.sin(2.0 * np.pi * 2.0 * shaft_hz * t - 0.4)
        x += 0.08 * np.sin(2.0 * np.pi * 3.0 * shaft_hz * t + 0.7)
    elif regime == "bearing_outer_race":
        fault_frequency = bearing_outer_race_frequency(shaft_hz)
        resonance_hz = min(2_400.0, sample_rate_hz * 0.35)
        pulse_times = np.arange(0.0, duration_s, 1.0 / fault_frequency)
        jitter = rng.normal(0.0, 0.00015, size=pulse_times.size)
        amplitudes = 1.0 + 0.18 * rng.standard_normal(pulse_times.size)
        decay_length = max(8, int(0.018 * sample_rate_hz))
        local_t = np.arange(decay_length) / sample_rate_hz
        for start, pulse_amplitude in zip(pulse_times + jitter, amplitudes):
            index = int(round(start * sample_rate_hz))
            if index < 0 or index >= count:
                continue
            stop = min(count, index + decay_length)
            segment_t = local_t[: stop - index]
            pulse = pulse_amplitude * np.exp(-650.0 * segment_t)
            pulse *= np.sin(2.0 * np.pi * resonance_hz * segment_t)
            x[index:stop] += 0.65 * pulse

    noisy = _add_measurement_noise(x, snr_db, rng)
    return SyntheticSignal(
        time_s=t,
        signal=noisy.astype(float, copy=False),
        regime=regime,
        shaft_hz=float(shaft_hz),
        fault_frequency_hz=fault_frequency,
    )
