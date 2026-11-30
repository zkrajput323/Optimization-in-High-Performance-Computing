"""Test benchmark methodology and exports on deterministic small fixtures."""

import csv
import json
import subprocess
from pathlib import Path

import pytest

from benchmarks import benchmark
from benchmarks.benchmark import (
    Configuration,
    ResourceLimits,
    expected_comparisons,
    memory_mib,
    run_benchmark,
    time_configuration,
    timing_statistics,
    workload,
)
from benchmarks.graphs import CHART_NAMES, generate_charts
from benchmarks.profiler import run_profiles
from src.baseline import baseline_collision_detection
from src.collision_utils import CollisionResult


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read exported headers and rows."""
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        return list(reader.fieldnames), list(reader)


def test_timing_statistics():
    assert timing_statistics([1.0, 2.0, 3.0]) == {
        "min_time_seconds": 1.0, "max_time_seconds": 3.0,
        "mean_time_seconds": 2.0, "median_time_seconds": 2.0,
        "std_dev_time_seconds": 1.0,
    }
    assert timing_statistics([2.0])["std_dev_time_seconds"] is None


def test_workload_and_memory_units():
    assert expected_comparisons(1000) == 499_500
    assert workload(CollisionResult({(0, 1)}, 6, 2), 4) == {
        "candidate_comparisons": 6, "expected_comparisons": 6,
        "distance_checks": 2, "skipped_comparisons": 4,
        "skipped_comparison_percentage": pytest.approx(100 * 2 / 3),
        "collision_count": 1,
    }
    assert workload(CollisionResult(set(), 0, 0), 0)["skipped_comparison_percentage"] == 0
    assert memory_mib(1_572_864) == 1.5
    with pytest.raises(ValueError, match="candidate count"):
        workload(CollisionResult(set(), 3, 0), 4)


@pytest.mark.parametrize("kwargs", [
    {"num_particles": -1}, {"warmup_runs": -1}, {"measured_runs": 0},
    {"distribution": "unknown"}, {"simulation_width": float("inf")},
    {"simulation_height": 0}, {"cell_size": 1e-320}, {"particle_radius": -1},
])
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        Configuration(**({"num_particles": 10} | kwargs))


@pytest.mark.parametrize("args", [(0, 512), (float("nan"), 512), (5, 0)])
def test_invalid_limits(args):
    with pytest.raises(ValueError):
        ResourceLimits(*args)


def test_repeat_validation_and_dataset_reproducibility():
    config = Configuration(20, "clustered", measured_runs=3)
    dataset = config.dataset()
    snapshot = dataset.copy()
    assert dataset == config.dataset()
    assert dataset != Configuration(20, "clustered", random_seed=43).dataset()
    events = []
    signature = time_configuration(config, dataset, baseline_collision_detection, events.append)
    assert len(events) == 3
    assert all(event["time_seconds"] >= 0 for event in events)
    assert signature["workload"]["candidate_comparisons"] == 190
    assert dataset == snapshot


def test_validation_detects_changed_pairs_with_same_counters():
    config = Configuration(3, measured_runs=1)
    results = iter([
        CollisionResult({(0, 1)}, 3, 3),
        CollisionResult({(0, 2)}, 3, 3),
    ])
    with pytest.raises(ValueError, match="different pairs"):
        time_configuration(config, config.dataset(), lambda _: next(results), lambda _: None)


def test_validation_detects_input_mutation():
    config = Configuration(3)

    def mutating_algorithm(particles):
        particles.reverse()
        return CollisionResult(set(), 3, 0)

    with pytest.raises(ValueError, match="modified the input"):
        time_configuration(config, config.dataset(), mutating_algorithm, lambda _: None)


def test_small_benchmark_csv_and_raw_samples(tmp_path):
    config = Configuration(10, "worst-case", measured_runs=2)
    run_benchmark([config], ResourceLimits(30, 512), tmp_path)
    fields, rows = read_csv(tmp_path / "baseline_results.csv")
    raw_fields, raw = read_csv(tmp_path / "baseline_raw_timings.csv")
    assert fields == benchmark.SUMMARY_COLUMNS
    assert raw_fields == benchmark.RAW_COLUMNS
    row, = rows
    assert row["execution_status"] == row["memory_measurement_status"] == "ok"
    assert row["candidate_comparisons"] == row["distance_checks"] == "45"
    assert row["skipped_comparisons"] == "0"
    assert [sample["repetition"] for sample in raw] == ["1", "2"]
    times = [float(sample["time_seconds"]) for sample in raw]
    for key, expected in timing_statistics(times).items():
        assert float(row[key]) == expected
    assert int(row["peak_memory_bytes"]) >= int(row["current_memory_bytes"]) > 0
    assert float(row["peak_memory_mib"]) == memory_mib(int(row["peak_memory_bytes"]))
    metadata = json.loads((tmp_path / "environment.json").read_text(encoding="utf-8"))
    assert metadata["configurations"][0]["measured_runs"] == 2
    assert "resource_limits" in metadata
    with pytest.raises(FileExistsError):
        run_benchmark([config], ResourceLimits(30, 512), tmp_path)


def test_failed_and_incomplete_results_are_explicit(tmp_path, monkeypatch):
    outcomes = iter([
        {"status": "timeout", "reason": "test deadline", "times": [0.125]},
        {"status": "resource_limit", "reason": "test memory cap", "times": []},
    ])
    monkeypatch.setattr(benchmark, "run_worker", lambda *_: next(outcomes))
    run_benchmark([Configuration(10)], ResourceLimits(), tmp_path)
    _, rows = read_csv(tmp_path / "baseline_results.csv")
    _, raw = read_csv(tmp_path / "baseline_raw_timings.csv")
    row, = rows
    assert row["execution_status"] == "timeout"
    assert row["memory_measurement_status"] == "resource_limit"
    assert row["median_time_seconds"] == row["peak_memory_bytes"] == ""
    assert row["expected_comparisons"] == "45" and row["candidate_comparisons"] == ""
    assert row["notes"] == "Timing: test deadline; Memory: test memory cap"
    assert [sample["time_seconds"] for sample in raw] == ["0.125"]


def test_small_worker_enforces_memory_limit():
    result = benchmark.run_worker("timing", Configuration(10), ResourceLimits(30, 1))
    assert result["status"] == "resource_limit"
    assert result["times"] == []


def test_worker_timeout_keeps_complete_samples(monkeypatch):
    def timed_out(command, **kwargs):
        raise subprocess.TimeoutExpired(
            command, kwargs["timeout"],
            output=b'{"time_seconds": 0.125}\n{"time_seconds": ',
        )

    monkeypatch.setattr(benchmark.subprocess, "run", timed_out)
    result = benchmark.run_worker("timing", Configuration(10), ResourceLimits(5))
    provenance = result.pop("provenance")
    assert result == {
        "status": "timeout", "reason": "Worker exceeded 5 seconds", "times": [0.125],
    }
    assert provenance["status"] == "timeout"
    assert provenance["applied_process_memory_bytes"] is None


def test_small_profile(tmp_path):
    run_profiles([Configuration(10, "uniform", warmup_runs=0, measured_runs=1)],
                 ResourceLimits(30, 512), tmp_path)
    report = (tmp_path / "baseline_profile.txt").read_text(encoding="utf-8")
    for label in (
        "Status: ok", "Total calls:", "Primitive calls:", "Total profiled time:",
        "Top 20 by internal time", "Top 20 by cumulative time",
        "baseline_collision_detection", "tottime", "cumtime",
    ):
        assert label in report


def test_graphs_from_fixture_with_missing_measurements(tmp_path):
    csv_path = tmp_path / "fixture.csv"
    rows = [
        {
            "distribution": "uniform", "num_particles": 1000,
            "median_time_seconds": 0.2, "peak_memory_mib": 1.25,
            "expected_comparisons": 499_500, "candidate_comparisons": 499_500,
            "distance_checks": 100, "skipped_comparisons": 499_400,
        },
        {"distribution": "clustered", "num_particles": 1000, "expected_comparisons": 499_500},
    ]
    benchmark.write_csv(csv_path, benchmark.SUMMARY_COLUMNS, rows)
    charts = tmp_path / "charts"
    generate_charts(csv_path, charts)
    assert {path.name for path in charts.iterdir()} == set(CHART_NAMES)
    for path in charts.iterdir():
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
