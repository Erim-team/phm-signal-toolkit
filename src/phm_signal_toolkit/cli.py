"""Command-line interface for phm-signal-toolkit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import __version__
from .features import BaselineDetector, feature_dict
from .plotting import render_diagnostic_svg
from .spectrogram import render_benchmark
from .spectral import envelope_spectrum, top_k_peaks
from .synthetic import REGIMES, generate_signal


def _add_signal_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--sample-rate-hz", type=float, default=12_000.0)
    parser.add_argument("--duration-s", type=float, default=1.0)
    parser.add_argument("--shaft-rpm", type=float, default=1_800.0)
    parser.add_argument("--snr-db", type=float, default=24.0)
    parser.add_argument("--seed", type=int, default=42)


def _write_csv(path: Path, time_s: np.ndarray, signal: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write("time_s,signal\n")
        for t, x in zip(time_s, signal):
            handle.write(f"{t:.9f},{x:.9g}\n")


def _read_csv(path: Path) -> tuple[np.ndarray, np.ndarray, float]:
    data = np.genfromtxt(path, delimiter=",", names=True)
    time_s = np.asarray(data["time_s"], dtype=float)
    signal = np.asarray(data["signal"], dtype=float)
    if time_s.size < 4:
        raise SystemExit("input CSV must contain at least four rows")
    dt = float(np.median(np.diff(time_s)))
    return time_s, signal, 1.0 / dt


def cmd_generate(args: argparse.Namespace) -> int:
    result = generate_signal(
        args.regime,
        sample_rate_hz=args.sample_rate_hz,
        duration_s=args.duration_s,
        shaft_rpm=args.shaft_rpm,
        snr_db=args.snr_db,
        seed=args.seed,
    )
    _write_csv(Path(args.output), result.time_s, result.signal)
    print(json.dumps({"output": args.output, "regime": args.regime, "samples": int(result.signal.size)}, sort_keys=True))
    return 0


def _analyze_signal(signal: np.ndarray, sample_rate_hz: float) -> dict[str, object]:
    features = feature_dict(signal, sample_rate_hz)
    frequencies, magnitudes = envelope_spectrum(signal, sample_rate_hz)
    peaks = top_k_peaks(frequencies, magnitudes, k=5, min_frequency_hz=2.0)
    return {
        "features": features,
        "envelope_peaks": [{"frequency_hz": f, "magnitude": m} for f, m in peaks],
    }


def cmd_analyze(args: argparse.Namespace) -> int:
    if args.input:
        _, signal, sample_rate = _read_csv(Path(args.input))
    else:
        generated = generate_signal(
            args.regime,
            sample_rate_hz=args.sample_rate_hz,
            duration_s=args.duration_s,
            shaft_rpm=args.shaft_rpm,
            snr_db=args.snr_db,
            seed=args.seed,
        )
        signal = generated.signal
        sample_rate = args.sample_rate_hz
    payload = _analyze_signal(signal, sample_rate)
    text = json.dumps(payload, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    baseline = []
    for seed in range(10, 10 + args.baseline_runs):
        item = generate_signal("normal", sample_rate_hz=args.sample_rate_hz, duration_s=args.duration_s, shaft_rpm=args.shaft_rpm, seed=seed)
        baseline.append(feature_dict(item.signal, args.sample_rate_hz))
    detector = BaselineDetector(threshold=args.threshold).fit(baseline)
    rows: dict[str, object] = {}
    correct = 0
    for regime in REGIMES:
        item = generate_signal(regime, sample_rate_hz=args.sample_rate_hz, duration_s=args.duration_s, shaft_rpm=args.shaft_rpm, seed=args.seed)
        features = feature_dict(item.signal, args.sample_rate_hz)
        assessment = detector.score(features)
        expected_anomaly = regime != "normal"
        correct += int(bool(assessment["is_anomaly"]) == expected_anomaly)
        rows[regime] = {
            "features": features,
            "score": assessment["score"],
            "is_anomaly": assessment["is_anomaly"],
            "expected_anomaly": expected_anomaly,
        }
    payload: dict[str, object] = {"regimes": rows, "classification_accuracy": correct / len(REGIMES)}
    text = json.dumps(payload, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


def cmd_render_demo(args: argparse.Namespace) -> int:
    path = render_diagnostic_svg(
        args.output,
        sample_rate_hz=args.sample_rate_hz,
        duration_s=args.duration_s,
        shaft_rpm=args.shaft_rpm,
        seed=args.seed,
    )
    print(json.dumps({"output": str(path)}, sort_keys=True))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    rows = render_benchmark(Path(args.output_dir), args.seed)
    print(json.dumps(rows, indent=2, allow_nan=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="phm-toolkit", description="Synthetic PHM signal generation and transparent diagnostics")
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate", help="write a deterministic synthetic waveform CSV")
    generate.add_argument("--regime", choices=REGIMES, default="normal")
    generate.add_argument("--output", required=True)
    _add_signal_options(generate)
    generate.set_defaults(func=cmd_generate)

    analyze = subparsers.add_parser("analyze", help="compute health indicators and envelope peaks")
    analyze.add_argument("--input", help="CSV written by the generate command")
    analyze.add_argument("--regime", choices=REGIMES, default="bearing_outer_race")
    analyze.add_argument("--output")
    _add_signal_options(analyze)
    analyze.set_defaults(func=cmd_analyze)

    benchmark = subparsers.add_parser("benchmark", help="benchmark baseline anomaly separation across regimes")
    benchmark.add_argument("--baseline-runs", type=int, default=8)
    benchmark.add_argument("--threshold", type=float, default=3.0)
    benchmark.add_argument("--output")
    _add_signal_options(benchmark)
    benchmark.set_defaults(func=cmd_benchmark)

    render = subparsers.add_parser("render-demo", help="write a dependency-free SVG diagnostic demo")
    render.add_argument("--output", default="docs/assets/envelope_spectrum_demo.svg")
    _add_signal_options(render)
    render.set_defaults(func=cmd_render_demo)
    compare = subparsers.add_parser("render-benchmark", help="write three STFT panels and JSON/Markdown metrics")
    compare.add_argument("--output-dir", default="docs/assets")
    compare.add_argument("--seed", type=int, default=42)
    compare.set_defaults(func=cmd_compare)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
