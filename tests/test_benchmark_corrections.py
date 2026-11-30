"""Regression tests for post-experiment benchmark corrections."""

import gc
import hashlib
import math
import struct
import subprocess
import sys
import weakref

import pytest

from benchmarks import benchmark, graphs, resources
from src.baseline import baseline_collision_detection
from src.collision_utils import CollisionResult
from src.particle import Particle


@pytest.fixture
def particles():
    """Two touching particles in one cell and a distant third particle."""
    return [
        Particle(10, 0, 0, 0.5, (0, 0)),
        Particle(20, 1, 0, 0.5, (0, 0)),
        Particle(30, 10, 0, 0.5, (1, 0)),
    ]


def test_shared_measurement_accepts_fewer_candidates(particles):
    config = benchmark.Configuration(3, measured_runs=2)
    events = []
    original = particles.copy()

    def stub(dataset):
        assert dataset is particles
        return CollisionResult({(10, 20)}, 1, 1)

    signature = benchmark.time_configuration(config, particles, stub, events.append)
    assert signature["workload"]["candidate_comparisons"] == 1
    assert signature["workload"]["expected_comparisons"] == 3
    assert signature["pair_digest"] == hashlib.sha256(b"10,20\n").hexdigest()
    assert len(events) == 2 and particles == original
    memory = benchmark.measure_memory(particles, stub)
    assert memory["pair_digest"] == signature["pair_digest"]


def test_baseline_validator_checks_candidate_and_occupancy(particles):
    validate = benchmark.baseline_validator(particles)
    result = baseline_collision_detection(particles)
    assert result.collision_pairs == {(10, 20)}
    validate(result)
    with pytest.raises(ValueError, match="candidate count"):
        validate(CollisionResult({(10, 20)}, 1, 1))
    with pytest.raises(ValueError, match="same-cell occupancy"):
        validate(CollisionResult({(10, 20)}, 3, 2))


@pytest.mark.parametrize(
    ("pairs", "candidates", "checks", "message"),
    [
        ({(20, 10)}, 3, 1, "ascending"),
        ({(10, 10)}, 3, 1, "distinct"),
        ({(10, 99)}, 3, 1, "unknown"),
        ({("10", 20)}, 3, 1, "integer"),
        ({(10,)}, 3, 1, "two ascending"),
        (set(), -1, 0, "nonnegative"),
        (set(), 3, -1, "nonnegative"),
        (set(), 3, 4, "inconsistent"),
        ({(10, 20)}, 3, 0, "inconsistent"),
    ],
)
def test_common_validation_rejects_invalid_results(pairs, candidates, checks, message):
    with pytest.raises(ValueError, match=message):
        benchmark.result_signature(
            CollisionResult(pairs, candidates, checks), frozenset({10, 20, 30})
        )


def test_reported_collision_count_matches_pair_collection():
    class IncorrectCount(CollisionResult):
        @property
        def collision_count(self):
            return 0

    with pytest.raises(ValueError, match="number of collision pairs"):
        benchmark.result_signature(
            IncorrectCount({(10, 20)}, 3, 1), frozenset({10, 20, 30})
        )


def test_fingerprint_is_order_independent():
    class ReversedSet(set):
        def __iter__(self):
            return iter(sorted(super().__iter__(), reverse=True))

    pairs = {(10, 20), (20, 30)}
    ids = frozenset({10, 20, 30})
    first = benchmark.result_signature(CollisionResult(pairs, 3, 2), ids)
    second = benchmark.result_signature(CollisionResult(ReversedSet(pairs), 3, 2), ids)
    assert first == second
    assert first["pair_digest"] == hashlib.sha256(b"10,20\n20,30\n").hexdigest()


def test_timing_and_memory_boundaries(particles, monkeypatch):
    events = []
    clock_values = iter((20, 30, 40, 60))

    def clock():
        events.append("clock")
        return next(clock_values)

    def algorithm(data):
        events.append("algorithm")
        assert data is particles
        return CollisionResult({(10, 20)}, 3, 1)

    def validate(result):
        events.append("validate")
        assert not benchmark.tracemalloc.is_tracing()
        assert result.collision_pairs == {(10, 20)}

    monkeypatch.setattr(benchmark, "perf_counter_ns", clock)
    durations = []
    benchmark.time_configuration(
        benchmark.Configuration(3, measured_runs=2), particles,
        algorithm, durations.append, validate,
    )
    assert events == [
        "algorithm", "validate", "clock", "algorithm", "clock", "validate",
        "clock", "algorithm", "clock", "validate",
    ]
    assert durations == [{"time_seconds": 1e-8}, {"time_seconds": 2e-8}]

    def traced_algorithm(data):
        assert benchmark.tracemalloc.is_tracing()
        return algorithm(data)

    benchmark.measure_memory(particles, traced_algorithm, validate)
    assert not benchmark.tracemalloc.is_tracing()


def test_memory_trace_stops_on_error(particles):
    def fails(_):
        assert benchmark.tracemalloc.is_tracing()
        raise RuntimeError("test allocation path")

    with pytest.raises(RuntimeError, match="test allocation"):
        benchmark.measure_memory(particles, fails)
    assert not benchmark.tracemalloc.is_tracing()


def test_releases_previous_results_before_next_call(particles):
    references = []

    def algorithm(_):
        assert all(reference() is None for reference in references)
        result = CollisionResult({(10, 20)}, 3, 1)
        references.append(weakref.ref(result))
        return result

    benchmark.time_configuration(
        benchmark.Configuration(3, measured_runs=2), particles, algorithm, lambda _: None
    )
    assert len(references) == 3 and all(reference() is None for reference in references)


def test_real_subprocess_timeout_and_direct_child_cleanup(monkeypatch):
    children = []
    original_popen = subprocess.Popen

    def capture_child(*args, **kwargs):
        child = original_popen(*args, **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(subprocess, "Popen", capture_child)
    with pytest.raises(subprocess.TimeoutExpired):
        subprocess.run(
            [sys.executable, "-c", "from threading import Event; Event().wait()"],
            capture_output=True, timeout=0.1, check=False,
        )
    child, = children
    assert child.poll() is not None
    assert child.stdout.closed and child.stderr.closed


@pytest.mark.skipif(
    sys.platform != "win32" or struct.calcsize("P") != 8,
    reason="This probe reads the Windows 64-bit job-object structure",
)
def test_windows_job_object_cap():
    probe = """
import ctypes
import struct
from benchmarks.resources import enforce_memory_limit, MIB
limit = enforce_memory_limit(256 * MIB)
buffer = ctypes.create_string_buffer(144)
kernel = ctypes.WinDLL('kernel32', use_last_error=True)
assert kernel.QueryInformationJobObject(None, 9, ctypes.byref(buffer), len(buffer), None)
assert struct.unpack_from('I', buffer, 16)[0] & 0x100
assert struct.unpack_from('Q', buffer, 112)[0] == limit == 256 * MIB
"""
    subprocess.run([sys.executable, "-c", probe], timeout=30, check=True)


@pytest.mark.parametrize(("available", "expected"), [(4096, 2048), (15000, 10240), (1000, 0), (None, 10240)])
def test_launch_memory_admission(monkeypatch, available, expected):
    actual = None if available is None else available * resources.MIB
    monkeypatch.setattr(resources, "system_memory", lambda: (actual, None))
    admission = resources.memory_admission(10240)
    assert admission.available_memory_bytes == actual
    assert admission.target_process_memory_bytes == expected * resources.MIB


def test_unavailable_reserve_record_and_admission_rejection(monkeypatch):
    monkeypatch.setattr(resources, "system_memory", lambda: (None, None))
    outcome = benchmark.run_worker(
        "timing", benchmark.Configuration(10), benchmark.ResourceLimits(30, 1)
    )
    assert outcome["status"] == "resource_limit" and outcome["times"] == []
    provenance = outcome["provenance"]
    assert provenance["available_memory_bytes"] is None
    assert provenance["reserve_calculation_available"] is False
    assert provenance["target_process_memory_bytes"] == resources.MIB
    assert provenance["applied_process_memory_bytes"] is None


def test_source_hashes_and_future_run_metadata(tmp_path):
    first = tmp_path / "a.py"
    first.write_bytes(b"# original")
    (tmp_path / "b.py").write_bytes(b"# other")
    before = benchmark.source_hashes(tmp_path, ["b.py", "a.py"])
    assert list(before) == ["a.py", "b.py"]
    assert before == benchmark.source_hashes(tmp_path, ["a.py", "b.py"])
    first.write_bytes(b"# changed")
    changed = benchmark.source_hashes(tmp_path, ["a.py", "b.py"])
    assert changed["a.py"] != before["a.py"] and changed["b.py"] == before["b.py"]

    config = benchmark.Configuration(10)
    limits = benchmark.ResourceLimits(30, 512)
    metadata = benchmark.environment_record([config], limits)
    assert metadata["protocol_version"] == benchmark.PROTOCOL_VERSION
    assert metadata["dependency_versions"]["pytest"]
    assert metadata["configurations"][0]["num_particles"] == 10
    assert metadata["garbage_collection"] == {
        "enabled": gc.isenabled(),
        "thresholds": list(gc.get_threshold()),
        "explicit_collection_between_repetitions": False,
    }
    assert "src/collision_utils.py" in metadata["source_sha256"]
    assert all(len(digest) == 64 for digest in metadata["source_sha256"].values())

    worker = benchmark.run_worker("timing", config, limits)["provenance"]
    assert worker["status"] == "ok"
    assert worker["applied_process_memory_bytes"] == worker["target_process_memory_bytes"]
    assert worker["configured_process_memory_bytes"] == 512 * resources.MIB
    assert worker["garbage_collection"] == metadata["garbage_collection"]
    assert len(worker["pair_digest"]) == 64


def chart_row(n, distribution="uniform", **overrides):
    return {
        "distribution": distribution, "num_particles": n,
        "expected_comparisons": n * (n - 1) // 2, **overrides,
    }


@pytest.mark.parametrize(("rows", "message"), [
    ([chart_row(1000, candidate_comparisons="bad")], "invalid candidate_comparisons"),
    ([chart_row(1000, median_time_seconds="NaN")], "invalid median_time_seconds"),
    ([chart_row(1000, max_time_seconds="bad")], "invalid max_time_seconds"),
    ([chart_row(1000, "wrong")], "invalid distribution"),
    ([chart_row(1000), chart_row(1000)], "duplicate configuration"),
    ([chart_row(1000, candidate_comparisons=5),
      chart_row(1000, "clustered", candidate_comparisons=6)], "inconsistent candidate counts"),
])
def test_graph_input_errors(tmp_path, rows, message):
    path = tmp_path / "rows.csv"
    benchmark.write_csv(path, benchmark.SUMMARY_COLUMNS, rows)
    with pytest.raises(ValueError, match=message):
        graphs.read_graph_rows(path)


def test_missing_graph_fields(tmp_path):
    path = tmp_path / "rows.csv"
    path.write_text("distribution,num_particles\nuniform,1000\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing CSV columns.*median_time_seconds"):
        graphs.read_graph_rows(path)


def test_plot_values_and_missing_measurements(tmp_path):
    path = tmp_path / "rows.csv"
    benchmark.write_csv(path, benchmark.SUMMARY_COLUMNS, [
        chart_row(100, median_time_seconds=0.02),
        chart_row(500, median_time_seconds=0, execution_status="timeout"),
        chart_row(1000, median_time_seconds=0.2, candidate_comparisons=499500,
                  distance_checks=4944, skipped_comparisons=494556),
        chart_row(1000, "clustered"),
        chart_row(1000, "worst-case", candidate_comparisons=499500,
                  distance_checks=499500, skipped_comparisons=0),
    ])
    rows = graphs.read_graph_rows(path)
    figure, (timing, breakdown) = graphs.plt.subplots(1, 2)
    try:
        graphs.plot_series(timing, rows, "median_time_seconds")
        uniform = timing.lines[0]
        assert list(uniform.get_xdata()) == [100, 500, 1000]
        values = uniform.get_ydata()
        assert values[0] == 0.02 and math.isnan(values[1]) and values[2] == 0.2
        graphs.plot_breakdown(breakdown, rows)
        assert [bar.get_height() for bar in breakdown.patches] == [4944, 494556, 499500, 0]
        assert [bar.get_y() for bar in breakdown.patches] == [0, 4944, 0, 499500]
        assert [label.get_text() for label in breakdown.get_xticklabels()] == [
            "uniform", "clustered", "worst-case",
        ]
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        legend = breakdown.get_legend().get_window_extent(renderer)
        assert legend.y0 > max(
            bar.get_window_extent(renderer).y1 for bar in breakdown.patches
        )
    finally:
        graphs.plt.close(figure)
