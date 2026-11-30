"""Measure baseline timing, workload, and traced memory in isolated workers."""

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tracemalloc
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter_ns
from typing import TypedDict

from benchmarks.resources import (
    DATASET_BYTES_PER_PARTICLE,
    GROUPING_BYTES_PER_PARTICLE,
    MIB,
    PROCESS_ALLOWANCE,
    RESULT_BYTES_PER_PAIR,
    SYSTEM_RESERVE,
    ResourceLimitError,
    check_memory_budget,
    enforce_memory_limit,
    memory_admission,
    system_memory,
)
from src.baseline import baseline_collision_detection
from src.collision_utils import CollisionResult
from src.data_generator import (
    DEFAULT_CELL_SIZE,
    DEFAULT_HEIGHT,
    DEFAULT_RADIUS,
    DEFAULT_SEED,
    DEFAULT_WIDTH,
    DISTRIBUTIONS,
    generate_particles,
)
from src.particle import Particle
from src.optimized import optimized_collision_detection, same_cell_pair_count

COUNTS = (100, 500, 1_000, 5_000, 10_000)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_VERSION = "2"
PROVENANCE_SOURCES = (
    "benchmarks/__init__.py", "benchmarks/benchmark.py", "benchmarks/profiler.py",
    "benchmarks/resources.py", "benchmarks/graphs.py", "src/__init__.py",
    "src/baseline.py", "src/particle.py", "src/collision_utils.py",
    "src/data_generator.py", "src/optimized.py",
)
SUMMARY_COLUMNS = (
    "algorithm distribution num_particles simulation_width simulation_height "
    "cell_size particle_radius random_seed warmup_runs measured_runs "
    "min_time_seconds max_time_seconds mean_time_seconds median_time_seconds "
    "std_dev_time_seconds candidate_comparisons expected_comparisons "
    "distance_checks skipped_comparisons skipped_comparison_percentage "
    "collision_count current_memory_bytes peak_memory_bytes peak_memory_mib "
    "execution_status memory_measurement_status notes"
).split()
RAW_COLUMNS = SUMMARY_COLUMNS[:8] + ["repetition", "time_seconds"]
Algorithm = Callable[[list[Particle]], CollisionResult]
WorkloadValidator = Callable[[CollisionResult], None]
Workload = dict[str, int | float]


class ResultSignature(TypedDict):
    workload: Workload
    pair_digest: str


@dataclass(frozen=True)
class Configuration:
    """Dataset and execution settings for one experimental configuration."""

    num_particles: int
    distribution: str = "uniform"
    simulation_width: float = DEFAULT_WIDTH
    simulation_height: float = DEFAULT_HEIGHT
    cell_size: float = DEFAULT_CELL_SIZE
    particle_radius: float = DEFAULT_RADIUS
    random_seed: int = DEFAULT_SEED
    warmup_runs: int = 1
    measured_runs: int = 5

    def __post_init__(self) -> None:
        if self.num_particles < 0 or self.warmup_runs < 0 or self.measured_runs < 1:
            raise ValueError("counts and warm-ups must be nonnegative; runs must be positive")
        if self.distribution not in DISTRIBUTIONS:
            raise ValueError("unknown distribution")
        dimensions = (
            self.simulation_width, self.simulation_height, self.cell_size,
            self.particle_radius,
        )
        if any(not math.isfinite(value) or value <= 0 for value in dimensions):
            raise ValueError("simulation dimensions, cell size, and radius must be finite and positive")
        if not math.isfinite(max(dimensions[:2]) // self.cell_size):
            raise ValueError("cell size is too small for the simulation dimensions")

    def dataset(self) -> list[Particle]:
        """Generate the baseline input for this configuration."""
        return generate_particles(
            self.num_particles, self.simulation_width, self.simulation_height,
            self.cell_size, self.particle_radius, self.random_seed, self.distribution,
        )


@dataclass(frozen=True)
class ResourceLimits:
    """Wall timeout per worker in seconds and process cap in MiB."""

    timeout_seconds: float = 300.0
    memory_limit_mib: int = 10_240

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
            or self.memory_limit_mib <= 0
        ):
            raise ValueError("timeout and memory limit must be finite and positive")


def expected_comparisons(count: int) -> int:
    """Return the number of unordered pairs among count particles."""
    return count * (count - 1) // 2


def memory_mib(size_bytes: int) -> float:
    """Convert bytes to mebibytes."""
    return size_bytes / MIB


def timing_statistics(times: list[float]) -> dict[str, float | None]:
    """Summarize seconds; one sample has no sample standard deviation."""
    return {
        "min_time_seconds": min(times),
        "max_time_seconds": max(times),
        "mean_time_seconds": statistics.mean(times),
        "median_time_seconds": statistics.median(times),
        "std_dev_time_seconds": statistics.stdev(times) if len(times) > 1 else None,
    }


def validate_baseline_candidates(result: CollisionResult, count: int) -> None:
    """Require brute force to examine every unordered pair."""
    if result.comparisons != expected_comparisons(count):
        raise ValueError("candidate count differs from n(n-1)/2")


def baseline_validator(particles: Sequence[Particle]) -> WorkloadValidator:
    """Build a validator with an independent same-cell occupancy count."""
    count = len(particles)
    expected_checks = same_cell_pair_count(particles)

    def validate(result: CollisionResult) -> None:
        validate_baseline_candidates(result, count)
        if result.distance_checks != expected_checks:
            raise ValueError("distance-check count differs from same-cell occupancy")

    return validate


def optimized_validator(particles: Sequence[Particle]) -> WorkloadValidator:
    """Validate the visited candidate and distance counts against occupancy."""
    expected = same_cell_pair_count(particles)

    def validate(result: CollisionResult) -> None:
        if result.comparisons != expected:
            raise ValueError("optimized candidate count differs from same-cell occupancy")
        if result.distance_checks != expected:
            raise ValueError("optimized distance-check count differs from same-cell occupancy")

    return validate


ALGORITHMS: dict[str, tuple[
    Algorithm, Callable[[Sequence[Particle]], WorkloadValidator]
]] = {
    "baseline": (baseline_collision_detection, baseline_validator),
    "optimized": (optimized_collision_detection, optimized_validator),
}


def common_workload(result: CollisionResult, count: int) -> Workload:
    """Validate common counters and derive workload for any algorithm."""
    counters = result.comparisons, result.distance_checks, result.collision_count
    if any(type(value) is not int or value < 0 for value in counters):
        raise ValueError("collision, distance, and candidate counters must be nonnegative integers")
    if not result.collision_count <= result.distance_checks <= result.comparisons:
        raise ValueError("collision or distance counters are inconsistent")
    if result.collision_count != len(result.collision_pairs):
        raise ValueError("collision count differs from the number of collision pairs")
    skipped = result.comparisons - result.distance_checks
    return {
        "candidate_comparisons": result.comparisons,
        "expected_comparisons": expected_comparisons(count),
        "distance_checks": result.distance_checks,
        "skipped_comparisons": skipped,
        "skipped_comparison_percentage": (
            100 * skipped / result.comparisons if result.comparisons else 0.0
        ),
        "collision_count": result.collision_count,
    }


def workload(result: CollisionResult, count: int) -> Workload:
    """Summarize counters for callers that require brute-force candidates."""
    validate_baseline_candidates(result, count)
    return common_workload(result, count)


def result_signature(
    result: CollisionResult,
    particle_ids: frozenset[int],
    validator: WorkloadValidator | None = None,
) -> ResultSignature:
    """Validate counters and canonical pairs, then fingerprint the sorted set."""
    counts = common_workload(result, len(particle_ids))
    if validator is not None:
        validator(result)
    for pair in result.collision_pairs:
        if (
            not isinstance(pair, tuple) or len(pair) != 2
            or any(type(value) is not int for value in pair)
            or pair[0] >= pair[1]
        ):
            raise ValueError("collision pairs must contain two ascending, distinct integer IDs")
        if pair[0] not in particle_ids or pair[1] not in particle_ids:
            raise ValueError("collision pair contains an unknown particle ID")
    digest = hashlib.sha256()
    for first, second in sorted(result.collision_pairs):
        digest.update(f"{first},{second}\n".encode("ascii"))
    return {"workload": counts, "pair_digest": digest.hexdigest()}


def time_configuration(
    config: Configuration,
    particles: list[Particle],
    algorithm: Algorithm,
    emit: Callable[[dict[str, float]], None],
    validator: WorkloadValidator | None = None,
) -> ResultSignature:
    """Run warm-ups and repetitions on one dataset, validating outside timing."""
    snapshot = tuple(particles)
    particle_ids = frozenset(p.particle_id for p in snapshot)
    reference: ResultSignature | None = None
    for index in range(config.warmup_runs + config.measured_runs):
        measured = index >= config.warmup_runs
        if measured:
            start = perf_counter_ns()
            result = algorithm(particles)
            elapsed = (perf_counter_ns() - start) / 1_000_000_000
        else:
            result = algorithm(particles)
        signature = result_signature(result, particle_ids, validator)
        del result
        if tuple(particles) != snapshot:
            raise ValueError("algorithm modified the input dataset")
        if reference is not None and signature != reference:
            raise ValueError("algorithm returned different pairs or counters")
        reference = signature
        if measured:
            emit({"time_seconds": elapsed})
    assert reference is not None  # Configuration requires a measured run.
    return reference


def measure_memory(
    particles: list[Particle],
    algorithm: Algorithm,
    validator: WorkloadValidator | None = None,
) -> dict:
    """Trace allocations during one algorithm execution after dataset creation."""
    snapshot = tuple(particles)
    particle_ids = frozenset(p.particle_id for p in snapshot)
    tracemalloc.start()
    try:
        result = algorithm(particles)
        current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    signature = result_signature(result, particle_ids, validator)
    if tuple(particles) != snapshot:
        raise ValueError("algorithm modified the input dataset")
    return {
        **signature,
        "current_memory_bytes": current,
        "peak_memory_bytes": peak,
        "peak_memory_mib": memory_mib(peak),
    }


def emit_json(payload: dict) -> None:
    """Send a completed worker event to its parent."""
    print(json.dumps(payload), flush=True)


def worker(mode: str, parameters: str) -> None:
    """Run one isolated experiment with bounded wall time and process memory."""
    request = json.loads(parameters)
    try:
        config = Configuration(**request["config"])
        limit = request["memory_bytes"]
        selected = request["algorithm"]
        algorithm, make_validator = ALGORITHMS[selected]
        grouping = selected == "optimized"
        check_memory_budget(limit, config.num_particles, grouping=grouping)
        applied = enforce_memory_limit(limit)
        emit_json({"worker_setup": {
            "applied_process_memory_bytes": applied,
            "garbage_collection": garbage_collection_settings(),
        }})
        particles = config.dataset()
        check_memory_budget(applied, config.num_particles, particles, grouping=grouping)
        validator = make_validator(particles)
        if mode == "timing":
            result = time_configuration(
                config, particles, algorithm, emit_json, validator
            )
        elif mode == "memory":
            result = measure_memory(particles, algorithm, validator)
        elif mode == "profile":
            from benchmarks.profiler import profile_configuration

            result = profile_configuration(config, particles, algorithm, validator)
        else:
            raise ValueError(f"Unknown worker mode: {mode}")
        emit_json({"status": "ok", **result})
    except (ResourceLimitError, MemoryError) as error:
        emit_json({
            "status": "resource_limit",
            "reason": str(error) or "Worker allocation exceeded available memory",
        })
    except ValueError as error:
        emit_json({"status": "validation_error", "reason": str(error)})


def run_worker(
    mode: str, config: Configuration, limits: ResourceLimits, *, algorithm: str = "baseline"
) -> dict:
    """Run and reap a worker, keeping completed timing samples on timeout."""
    if algorithm not in ALGORITHMS:
        raise ValueError(f"Unknown benchmark algorithm: {algorithm}")
    admission = memory_admission(limits.memory_limit_mib)
    provenance = {
        "mode": mode, "algorithm": algorithm, "configuration": asdict(config),
        "configured_process_memory_bytes": limits.memory_limit_mib * MIB,
        **asdict(admission),
        "reserve_calculation_available": admission.available_memory_bytes is not None,
        "applied_process_memory_bytes": None,
        "garbage_collection": None,
    }
    request = json.dumps({
        "config": asdict(config), "memory_bytes": admission.target_process_memory_bytes,
        "algorithm": algorithm,
    })
    command = [sys.executable, "-m", "benchmarks.benchmark", "_worker", mode, request]
    outcome = {}
    try:
        process = subprocess.run(
            command, cwd=PROJECT_ROOT, capture_output=True,
            timeout=limits.timeout_seconds,
        )
        output = process.stdout.decode("utf-8", errors="replace")
        if process.returncode:
            outcome = {
                "status": "worker_error",
                "reason": f"Worker exited with code {process.returncode}",
            }
    except subprocess.TimeoutExpired as error:
        output = (error.stdout or b"").decode("utf-8", errors="replace")
        outcome = {
            "status": "timeout",
            "reason": f"Worker exceeded {limits.timeout_seconds:g} seconds",
        }
    except OSError:
        output = ""
        outcome = {"status": "worker_error", "reason": "Unable to start worker"}

    times = []
    for line in output.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "time_seconds" in event:
            times.append(event["time_seconds"])
        elif "worker_setup" in event:
            provenance.update(event["worker_setup"])
        elif not outcome:
            outcome = event
    if not outcome:
        outcome = {"status": "worker_error", "reason": "No result received from worker"}
    if mode == "timing" and outcome["status"] == "ok" and len(times) != config.measured_runs:
        outcome = {"status": "worker_error", "reason": "Incomplete timing repetitions"}
    provenance.update(status=outcome["status"], pair_digest=outcome.get("pair_digest"))
    return {"times": times, **outcome, "provenance": provenance}


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    """Atomically checkpoint this run's CSV using round-trip numeric precision."""
    temporary = path.with_suffix(".tmp")
    with temporary.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def processor_model() -> str | None:
    """Read an OS-reported CPU model without including machine identifiers."""
    if sys.platform == "win32":
        import winreg

        try:
            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            return None
    return platform.processor() or None


def git_output(*args: str) -> str | None:
    """Read Git metadata without exporting paths from the working tree."""
    try:
        return subprocess.check_output(
            ["git", *args], cwd=PROJECT_ROOT, text=True, stderr=subprocess.DEVNULL,
            timeout=10,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def source_hashes(root: Path, paths: Iterable[str]) -> dict[str, str]:
    """Hash source bytes in stable project-relative path order."""
    return {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in sorted(paths)
    }


def garbage_collection_settings() -> dict:
    """Describe the current interpreter's cyclic GC policy without changing it."""
    return {
        "enabled": gc.isenabled(),
        "thresholds": list(gc.get_threshold()),
        "explicit_collection_between_repetitions": False,
    }


def dependency_versions() -> dict[str, str | None]:
    """Record declared dependency versions, including unavailable packages."""
    installed: dict[str, str | None] = {}
    for name in ("matplotlib", "pytest"):
        try:
            installed[name] = version(name)
        except PackageNotFoundError:
            installed[name] = None
    return installed


def environment_record(
    configurations: Sequence[Configuration], limits: ResourceLimits, *,
    algorithm: str = "baseline",
) -> dict:
    """Record reproducibility metadata without usernames or personal paths."""
    available, total = system_memory()
    status = git_output("status", "--porcelain")
    dependencies = dependency_versions()
    return {
        "protocol_version": PROTOCOL_VERSION,
        "algorithm": algorithm,
        "source_sha256": source_hashes(PROJECT_ROOT, PROVENANCE_SOURCES),
        "garbage_collection": garbage_collection_settings(),
        "workers": [],
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "operating_system": platform.system(),
        "operating_system_version": platform.version(),
        "processor_model": processor_model(),
        "cpu_architecture": platform.machine(),
        "logical_cpu_count": os.cpu_count(),
        "available_system_memory_bytes": available,
        "total_system_memory_bytes": total,
        "matplotlib_version": dependencies["matplotlib"],
        "dependency_versions": dependencies,
        "benchmark_started_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_output("rev-parse", "HEAD"),
        "git_working_tree_status": None if status is None else ("dirty" if status else "clean"),
        "configurations": [asdict(config) for config in configurations],
        "timing_methodology": "perf_counter_ns around only the full algorithm call; median seconds",
        "memory_methodology": "separate tracemalloc run; dataset created before tracing; bytes and MiB",
        "resource_limits": {
            **asdict(limits),
            "available_memory_reserve_mib": SYSTEM_RESERVE // MIB,
            "process_base_allowance_mib": PROCESS_ALLOWANCE // MIB,
            "dataset_allowance_bytes_per_particle": DATASET_BYTES_PER_PARTICLE,
            "grouping_allowance_bytes_per_particle": (
                GROUPING_BYTES_PER_PARTICLE if algorithm == "optimized" else 0
            ),
            "result_allowance_bytes_per_same_cell_pair": RESULT_BYTES_PER_PAIR,
        },
    }


def write_environment(path: Path, metadata: dict, *, initial: bool = False) -> None:
    """Create a future-run record or checkpoint one owned by this run."""
    target = path if initial else path.with_suffix(".json.tmp")
    with target.open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2)
        stream.write("\n")
    if not initial:
        target.replace(path)


def record_worker(path: Path, metadata: dict, outcome: dict) -> None:
    """Checkpoint the admission decision and any acknowledged worker settings."""
    if "provenance" in outcome:
        metadata["workers"].append(outcome["provenance"])
        write_environment(path, metadata)


def run_benchmark(
    configurations: Sequence[Configuration], limits: ResourceLimits, output: Path,
    *, algorithm: str = "baseline",
) -> None:
    """Run all timing workers, then all memory workers, preserving partial CSVs."""
    if algorithm not in ALGORITHMS:
        raise ValueError(f"Unknown benchmark algorithm: {algorithm}")
    run = run_worker if algorithm == "baseline" else partial(run_worker, algorithm=algorithm)
    output.mkdir(parents=True, exist_ok=True)
    summary_path = output / f"{algorithm}_results.csv"
    raw_path = output / f"{algorithm}_raw_timings.csv"
    environment_name = "environment.json" if algorithm == "baseline" else f"{algorithm}_environment.json"
    environment_path = output / environment_name
    for path in (summary_path, raw_path, environment_path):
        if path.exists():
            raise FileExistsError(f"{path.name} exists; choose a new output directory")
    metadata = environment_record(configurations, limits, algorithm=algorithm)
    write_environment(environment_path, metadata, initial=True)
    rows = [
        {
            "algorithm": algorithm, **asdict(config),
            "expected_comparisons": expected_comparisons(config.num_particles),
            "execution_status": "pending", "memory_measurement_status": "pending",
            "notes": "",
        }
        for config in configurations
    ]
    raw_rows = []
    signatures = []
    write_csv(summary_path, SUMMARY_COLUMNS, rows)
    write_csv(raw_path, RAW_COLUMNS, raw_rows)
    for config, row in zip(configurations, rows):
        outcome = run("timing", config, limits)
        row["execution_status"] = outcome["status"]
        raw_rows.extend(
            {
                **{name: row[name] for name in RAW_COLUMNS[:8]},
                "repetition": index, "time_seconds": elapsed,
            }
            for index, elapsed in enumerate(outcome["times"], 1)
        )
        signatures.append(outcome.get("pair_digest"))
        if outcome["status"] == "ok":
            row.update(outcome["workload"], **timing_statistics(outcome["times"]))
        else:
            row["notes"] = f"Timing: {outcome['reason']}"
        write_csv(raw_path, RAW_COLUMNS, raw_rows)
        write_csv(summary_path, SUMMARY_COLUMNS, rows)
        record_worker(environment_path, metadata, outcome)
        print(f"Timing {config.distribution} {config.num_particles:,}: {outcome['status']}", flush=True)
    for config, row, signature in zip(configurations, rows, signatures):
        outcome = run("memory", config, limits)
        if outcome["status"] == "ok" and signature is not None:
            expected = {key: row[key] for key in outcome["workload"]}
            if signature != outcome["pair_digest"] or expected != outcome["workload"]:
                outcome = {
                    **outcome,
                    "status": "validation_error",
                    "reason": "Memory run differs from timing results",
                }
        row["memory_measurement_status"] = outcome["status"]
        if outcome["status"] == "ok":
            row.update(outcome["workload"])
            for key in ("current_memory_bytes", "peak_memory_bytes", "peak_memory_mib"):
                row[key] = outcome[key]
        else:
            row["notes"] = "; ".join(filter(None, [row["notes"], f"Memory: {outcome['reason']}"]))
        write_csv(summary_path, SUMMARY_COLUMNS, rows)
        if "provenance" in outcome:
            outcome["provenance"]["status"] = outcome["status"]
        record_worker(environment_path, metadata, outcome)
        print(f"Memory {config.distribution} {config.num_particles:,}: {outcome['status']}", flush=True)


def add_arguments(parser: argparse.ArgumentParser, *, profile: bool = False) -> None:
    """Add shared benchmark and profiler settings to a parser."""
    parser.add_argument("--particle-counts", type=int, nargs="+")
    parser.add_argument("--algorithm", choices=ALGORITHMS, default="baseline")
    parser.add_argument("--distributions", choices=DISTRIBUTIONS, nargs="+")
    parser.add_argument("--width", type=float, default=DEFAULT_WIDTH)
    parser.add_argument("--height", type=float, default=DEFAULT_HEIGHT)
    parser.add_argument("--cell-size", type=float, default=DEFAULT_CELL_SIZE)
    parser.add_argument("--radius", type=float, default=DEFAULT_RADIUS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--warmup-runs", type=int, default=0 if profile else 1)
    parser.add_argument("--measured-runs", type=int, default=1 if profile else 5)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--timeout-seconds", type=float, default=ResourceLimits.timeout_seconds)
    parser.add_argument("--memory-limit-mib", type=int, default=ResourceLimits.memory_limit_mib)


def configurations_from_args(
    args: argparse.Namespace, pairs: Iterable[tuple[int, str]]
) -> list[Configuration]:
    """Build configurations from explicit particle-count/distribution pairs."""
    return [
        Configuration(
            count, distribution, args.width, args.height, args.cell_size, args.radius,
            args.seed, args.warmup_runs, args.measured_runs,
        )
        for count, distribution in dict.fromkeys(pairs)
    ]


def main() -> None:
    """Run the requested benchmark matrix or serve a private worker call."""
    if len(sys.argv) == 4 and sys.argv[1] == "_worker":
        worker(sys.argv[2], sys.argv[3])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.add_argument("--smoke", action="store_true", help="Use 20 particles by default")
    args = parser.parse_args()
    counts = args.particle_counts or ((20,) if args.smoke else COUNTS)
    distributions = args.distributions or DISTRIBUTIONS
    try:
        configs = configurations_from_args(
            args, ((count, scenario) for count in counts for scenario in distributions)
        )
        limits = ResourceLimits(args.timeout_seconds, args.memory_limit_mib)
        run_benchmark(configs, limits, args.output_dir, algorithm=args.algorithm)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
