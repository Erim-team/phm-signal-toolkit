import json
from itertools import combinations
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from phm_signal_toolkit import stft_magnitude
from phm_signal_toolkit.cli import main


def test_bin_centered_tone():
    x = np.cos(2 * np.pi * 60 * np.arange(12000) / 12000)
    f, t, mag = stft_magnitude(x, 12000)
    assert mag.shape == (601, 91)
    assert f[-1] == 6000
    np.testing.assert_allclose(t[[0, -1]], [0.05, 0.95])
    np.testing.assert_allclose(f[mag.argmax(axis=0)], 60)
    np.testing.assert_allclose(mag.max(axis=0), 0.5)


def test_silent_single_frame():
    _, t, magnitude = stft_magnitude(np.zeros(32), 800, 32, 8)
    assert t.size == 1 and not magnitude.any()


@pytest.mark.parametrize("data,rate,hop", [
    ([1, 2], 10, 1), (np.ones((4, 4)), 10, 1), ([0, np.nan, 0, 0], 10, 1),
    (np.zeros(4), 0, 1), (np.ones(4), 10, 0), (np.ones(4), 10, 5)
])
def test_invalid_inputs(data, rate, hop):
    with pytest.raises(ValueError):
        stft_magnitude(data, rate, 4, hop)


def test_benchmark(tmp_path, capsys):
    args = ["render-benchmark", "--output-dir", str(tmp_path)]
    assert main(args) == 0
    stem = tmp_path / "stft_comparison_demo"
    rows = json.loads(stem.with_suffix(".json").read_text())["conditions"]
    assert rows == json.loads(capsys.readouterr().out)
    assert [row["condition"] for row in rows] == ["Healthy", "Bearing Wear", "Shaft Misalignment"]
    healthy, bearing, shaft = rows
    assert healthy["score"] < min(bearing["score"], shaft["score"])
    assert healthy["rms"] < bearing["rms"] < shaft["rms"]
    assert bearing["high_band_energy_ratio"] > shaft["high_band_energy_ratio"]
    assert shaft["dominant_freq_hz"] == 60
    for row in rows:
        assert row["condition"] in stem.with_suffix(".md").read_text()
    before = {p: p.read_text() for p in tmp_path.iterdir()}
    assert main(args) == 0
    for path, content in before.items():
        assert path.read_text() == content
        assert str(tmp_path) not in content and "NaN" not in content
    svg = ET.parse(stem.with_suffix(".svg")).getroot()
    assert svg.tag == "{http://www.w3.org/2000/svg}svg"
    panels = svg.findall("{*}g")
    assert len(panels) == 3
    assert all(sum(len(p.get("d")) for p in group) > 1000 for group in panels)
    boxes = []
    for label in svg.findall("{*}text"):
        x, y, size = (float(label.get(k)) for k in ("x", "y", "font-size"))
        width = len(label.text) * size * 0.59
        left = x - width * {"start": 0, "middle": 0.5, "end": 1}[label.get("text-anchor")]
        boxes.append((left, y-size, left+width, y+size*0.2))
    for (l, t, r, b), (x, y, z, w) in combinations(boxes, 2):
        assert r <= x or z <= l or b <= y or w <= t
