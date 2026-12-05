import xml.etree.ElementTree as ET

import numpy as np
import pytest

from phm_signal_toolkit import BaselineDetector, feature_dict, generate_signal
from phm_signal_toolkit.plotting import render_diagnostic_svg
from phm_signal_toolkit.spectral import envelope_spectrum, magnitude_spectrum, top_k_peaks
from phm_signal_toolkit.synthetic import bearing_outer_race_frequency


def test_generation_is_deterministic_and_seed_sensitive():
    first = generate_signal("imbalance", seed=123)
    second = generate_signal("imbalance", seed=123)
    different = generate_signal("imbalance", seed=124)
    np.testing.assert_allclose(first.signal, second.signal)
    assert not np.allclose(first.signal, different.signal)
    assert first.time_s[1] - first.time_s[0] == pytest.approx(1.0 / 12_000.0)


def test_all_regimes_have_expected_lengths():
    for regime in ("normal", "imbalance", "bearing_outer_race", "misalignment"):
        item = generate_signal(regime, sample_rate_hz=2_000, duration_s=0.25, seed=9)
        assert item.signal.shape == (500,)
        assert np.isfinite(item.signal).all()


def test_fft_peak_accuracy_for_pure_tone():
    sample_rate = 1_024.0
    t = np.arange(1_024) / sample_rate
    signal = 2.0 * np.sin(2 * np.pi * 50.0 * t)
    freqs, mags = magnitude_spectrum(signal, sample_rate)
    peak_freq, peak_mag = top_k_peaks(freqs, mags, k=1, min_frequency_hz=1.0)[0]
    assert peak_freq == pytest.approx(50.0, abs=0.6)
    assert peak_mag == pytest.approx(2.0, rel=0.05)


def test_envelope_detects_bearing_outer_race_modulation():
    shaft_rpm = 1_800.0
    item = generate_signal("bearing_outer_race", shaft_rpm=shaft_rpm, seed=5)
    expected = bearing_outer_race_frequency(shaft_rpm / 60.0)
    freqs, mags = envelope_spectrum(item.signal, 12_000.0)
    peaks = top_k_peaks(freqs, mags, k=8, min_frequency_hz=20.0)
    assert any(abs(freq - expected) < 1.5 for freq, _ in peaks)
    assert item.fault_frequency_hz == pytest.approx(expected)


def test_feature_health_indicators_are_finite():
    item = generate_signal("misalignment", seed=11)
    features = feature_dict(item.signal, 12_000.0)
    assert set(features) == {
        "rms",
        "peak_to_peak",
        "crest_factor",
        "kurtosis",
        "skewness",
        "dominant_freq_hz",
        "shaft_band_energy_ratio",
        "high_band_energy_ratio",
    }
    assert all(np.isfinite(value) for value in features.values())
    assert features["rms"] > 0
    assert 0 <= features["shaft_band_energy_ratio"] <= 1


def test_baseline_detector_separates_fault_from_normal():
    baseline = [
        feature_dict(generate_signal("normal", seed=seed).signal, 12_000.0)
        for seed in range(20, 28)
    ]
    detector = BaselineDetector().fit(baseline)
    normal = feature_dict(generate_signal("normal", seed=99).signal, 12_000.0)
    faulty = feature_dict(generate_signal("bearing_outer_race", seed=99).signal, 12_000.0)
    normal_score = detector.score(normal)
    faulty_score = detector.score(faulty)
    assert faulty_score["score"] > normal_score["score"]
    assert faulty_score["is_anomaly"] is True
    assert normal_score["is_anomaly"] is False
    assert faulty_score["details"]


def test_svg_generation_is_valid_and_contains_fault_markers(tmp_path):
    output = tmp_path / "demo.svg"
    render_diagnostic_svg(output, duration_s=0.5)
    text = output.read_text(encoding="utf-8")
    root = ET.fromstring(text)
    assert root.tag.endswith("svg")
    assert "Envelope spectrum" in text
    assert "BPFO 96.0 Hz" in text
    assert output.stat().st_size > 5_000
