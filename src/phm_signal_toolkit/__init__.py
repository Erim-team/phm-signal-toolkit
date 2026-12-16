"""Clean-room PHM signal generation and diagnostic toolkit."""

from .features import BaselineDetector, feature_dict
from .spectral import envelope, envelope_spectrum, magnitude_spectrum, top_k_peaks
from .spectrogram import render_benchmark, stft_magnitude
from .synthetic import REGIMES, SyntheticSignal, generate_signal

__all__ = [
    "BaselineDetector",
    "REGIMES",
    "SyntheticSignal",
    "envelope",
    "envelope_spectrum",
    "feature_dict",
    "generate_signal",
    "magnitude_spectrum",
    "top_k_peaks",
    "render_benchmark",
    "stft_magnitude",
]

__version__ = "0.2.0"
