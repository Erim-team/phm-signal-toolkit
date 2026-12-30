import json
import pytest

from phm_signal_toolkit import __version__
from phm_signal_toolkit.cli import main


def test_cli_version_flag(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_cli_generate_and_analyze_round_trip(tmp_path, capsys):
    csv_path = tmp_path / "signal.csv"
    assert main(["generate", "--regime", "imbalance", "--output", str(csv_path), "--duration-s", "0.1"]) == 0
    assert csv_path.read_text(encoding="utf-8").startswith("time_s,signal\n")

    json_path = tmp_path / "analysis.json"
    assert main(["analyze", "--input", str(csv_path), "--output", str(json_path)]) == 0
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["features"]["rms"] > 0
    assert payload["envelope_peaks"]


def test_cli_benchmark_smoke(capsys):
    assert main(["benchmark", "--duration-s", "0.25", "--baseline-runs", "4"]) == 0
    output = capsys.readouterr().out
    payload = json.loads(output)
    assert set(payload["regimes"]) == {"normal", "imbalance", "bearing_outer_race", "misalignment"}
    assert 0.0 <= payload["classification_accuracy"] <= 1.0


def test_cli_render_demo_smoke(tmp_path):
    output = tmp_path / "demo.svg"
    assert main(["render-demo", "--output", str(output), "--duration-s", "0.25"]) == 0
    assert output.exists()
    assert output.stat().st_size > 1_000
