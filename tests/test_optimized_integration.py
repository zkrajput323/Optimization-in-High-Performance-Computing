"""Exercise CLI, worker dispatch, provenance, and optimized measurement scopes."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

import main
from benchmarks import benchmark, resources
from src.collision_utils import CollisionResult
from src.optimized import optimized_collision_detection

ROOT = Path(__file__).resolve().parents[1]


def invoke(*args):
    return subprocess.run(
        [sys.executable, *args], cwd=ROOT, capture_output=True, text=True, timeout=60,
    )


def test_explicit_baseline_keeps_default_output():
    default = invoke("main.py", "--num-particles", "10")
    explicit = invoke("main.py", "--num-particles", "10", "--algorithm", "baseline")
    assert explicit.returncode == default.returncode == 0
    assert explicit.stdout == default.stdout
    assert "Expected theoretical comparisons: 45 (verified)" in explicit.stdout


@pytest.mark.parametrize(("distribution", "checked", "avoided", "collisions", "percent"), [
    ("uniform", "48", "4,902", 1, "99.03"),
    ("clustered", "1,297", "3,653", 41, "73.80"),
    ("worst-case", "4,950", "0", 146, "0.00"),
])
@pytest.mark.parametrize("algorithm", ["optimized", "both"])
def test_selected_cli(algorithm, distribution, checked, avoided, collisions, percent):
    run = invoke("main.py", "--algorithm", algorithm, "--num-particles", "100",
                 "--distribution", distribution)
    assert run.returncode == 0, run.stderr
    for line in (
        "Theoretical all-pairs candidates: 4,950",
        f"Expected same-cell candidates: {checked}",
        f"Optimized candidate comparisons: {checked}",
        f"Optimized distance checks: {checked}",
        f"Optimized detected collisions: {collisions}",
        "Optimized cross-cell comparisons visited and skipped: 0",
        f"Avoided candidate comparisons: {avoided}",
        f"Candidate comparison reduction: {percent}%",
    ):
        assert line in run.stdout
    if algorithm == "both":
        assert f"Baseline distance checks: {checked}" in run.stdout
        assert "Exact collision and workload equivalence: yes" in run.stdout


@pytest.mark.parametrize("count", ["0", "1"])
@pytest.mark.parametrize("algorithm", ["optimized", "both"])
def test_zero_pair_cli(count, algorithm):
    run = invoke("main.py", "--algorithm", algorithm, "--num-particles", count)
    assert run.returncode == 0, run.stderr
    assert "Candidate comparison reduction: 0.00%" in run.stdout
    assert "Optimized candidate comparisons: 0" in run.stdout


def test_invalid_cli_algorithm():
    run = invoke("main.py", "--algorithm", "unknown")
    assert run.returncode == 2
    assert "invalid choice" in run.stderr


def test_both_exits_unsuccessfully_on_pair_mismatch(monkeypatch, capsys):
    dataset = benchmark.Configuration(100).dataset()
    calls = []

    def generate(**_):
        calls.append("generate")
        return dataset

    def mismatch(particles):
        assert particles is dataset
        result = optimized_collision_detection(particles)
        result.collision_pairs = {(0, 1)}
        return result

    baseline = main.baseline_collision_detection

    def check_baseline(particles):
        assert particles is dataset
        return baseline(particles)

    monkeypatch.setattr(main, "generate_particles", generate)
    monkeypatch.setattr(main, "optimized_collision_detection", mismatch)
    monkeypatch.setattr(main, "baseline_collision_detection", check_baseline)
    monkeypatch.setattr(sys, "argv", ["main.py", "--algorithm", "both"])
    with pytest.raises(SystemExit, match="verification failed"):
        main.main()
    assert calls == ["generate"]
    assert "Exact collision and workload equivalence: no" in capsys.readouterr().out


def test_optimized_validator_and_resource_allowance():
    function, factory = benchmark.ALGORITHMS["optimized"]
    assert function is optimized_collision_detection
    dataset = benchmark.Configuration(100).dataset()
    validate = factory(dataset)
    validate(function(dataset))
    with pytest.raises(ValueError, match="candidate count"):
        validate(CollisionResult(set(), 49, 48))
    with pytest.raises(ValueError, match="distance-check count"):
        validate(CollisionResult(set(), 48, 47))
    baseline_allowance = resources.PROCESS_ALLOWANCE + resources.DATASET_BYTES_PER_PARTICLE
    resources.check_memory_budget(baseline_allowance, 1)
    with pytest.raises(resources.ResourceLimitError):
        resources.check_memory_budget(baseline_allowance, 1, grouping=True)


def test_actual_grouping_runs_inside_measurement_sections(monkeypatch):
    calls = []
    timing = False

    class RecordingParticles(list):
        def __iter__(self):
            calls.append((timing, benchmark.tracemalloc.is_tracing()))
            return super().__iter__()

    def clock():
        nonlocal timing
        timing = not timing
        return 0 if timing else 20

    config = benchmark.Configuration(100, warmup_runs=0, measured_runs=2)
    dataset = RecordingParticles(config.dataset())
    validate = benchmark.optimized_validator(dataset)
    calls.clear()
    monkeypatch.setattr(benchmark, "perf_counter_ns", clock)
    events = []
    benchmark.time_configuration(config, dataset, optimized_collision_detection, events.append, validate)
    assert calls == [(False, False), (True, False), (False, False),
                     (True, False), (False, False)]
    assert events == [{"time_seconds": 2e-8}, {"time_seconds": 2e-8}]
    calls.clear()
    benchmark.measure_memory(dataset, optimized_collision_detection, validate)
    assert calls == [(False, False), (False, True), (False, False)]


def test_optimized_worker_outputs_and_profile_are_isolated(tmp_path):
    sentinel_names = ("baseline_results.csv", "baseline_raw_timings.csv",
                      "environment.json", "baseline_profile.txt")
    for name in sentinel_names:
        (tmp_path / name).write_text("historical sentinel", encoding="utf-8")
    options = ("--algorithm", "optimized", "--particle-counts", "100",
               "--distributions", "uniform", "--output-dir", str(tmp_path))
    bench = invoke("-m", "benchmarks.benchmark", *options, "--measured-runs", "2")
    assert bench.returncode == 0, bench.stderr
    with (tmp_path / "optimized_results.csv").open(newline="") as stream:
        row, = csv.DictReader(stream)
    assert row["algorithm"] == "optimized"
    assert row["candidate_comparisons"] == row["distance_checks"] == "48"
    assert row["collision_count"] == "1" and row["skipped_comparisons"] == "0"
    assert row["execution_status"] == row["memory_measurement_status"] == "ok"
    assert 0 < int(row["current_memory_bytes"]) <= int(row["peak_memory_bytes"])
    with (tmp_path / "optimized_raw_timings.csv").open(newline="") as stream:
        assert [r["repetition"] for r in csv.DictReader(stream)] == ["1", "2"]
    meta = json.loads((tmp_path / "optimized_environment.json").read_text())
    assert meta["algorithm"] == "optimized" and meta["protocol_version"] == "2"
    assert "src/optimized.py" in meta["source_sha256"]
    assert {w["mode"] for w in meta["workers"]} == {"timing", "memory"}
    assert all(w["algorithm"] == "optimized" and w["applied_process_memory_bytes"] > 0
               for w in meta["workers"])
    assert len({w["pair_digest"] for w in meta["workers"]}) == 1

    profile = invoke("-m", "benchmarks.profiler", *options)
    assert profile.returncode == 0, profile.stderr
    report = (tmp_path / "optimized_profile.txt").read_text()
    assert "Status: ok" in report and "optimized_collision_detection" in report
    assert "particles_overlap" in report and "setdefault" in report
    assert "Top 20 by internal time" in report and "Top 20 by cumulative time" in report
    metadata = json.loads((tmp_path / "optimized_profiler_environment.json").read_text())
    worker, = metadata["workers"]
    assert metadata["algorithm"] == worker["algorithm"] == "optimized"
    assert worker["pair_digest"] == meta["workers"][0]["pair_digest"]
    assert all((tmp_path / name).read_text() == "historical sentinel" for name in sentinel_names)
