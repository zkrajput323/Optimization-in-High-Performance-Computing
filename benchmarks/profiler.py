"""Profile representative collision detection calls with cProfile and pstats."""

import argparse
import cProfile
import io
import pstats
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

from benchmarks.benchmark import (
    ALGORITHMS,
    Algorithm,
    Configuration,
    ResourceLimits,
    ResultSignature,
    WorkloadValidator,
    add_arguments,
    configurations_from_args,
    environment_record,
    record_worker,
    result_signature,
    run_worker,
    write_environment,
)
from src.particle import Particle

PROFILE_CASES = ((5_000, "uniform"), (5_000, "clustered"), (1_000, "worst-case"))


def profile_configuration(
    config: Configuration,
    particles: list[Particle],
    algorithm: Algorithm,
    validator: WorkloadValidator | None = None,
) -> dict:
    """Profile only algorithm calls and validate results after each call."""
    profiler = cProfile.Profile()
    snapshot = tuple(particles)
    particle_ids = frozenset(p.particle_id for p in snapshot)
    reference: ResultSignature | None = None
    for index in range(config.warmup_runs + config.measured_runs):
        if index < config.warmup_runs:
            result = algorithm(particles)
        else:
            result = profiler.runcall(algorithm, particles)
        signature = result_signature(result, particle_ids, validator)
        del result
        if tuple(particles) != snapshot:
            raise ValueError("algorithm modified the input dataset")
        if reference is not None and signature != reference:
            raise ValueError("algorithm returned different pairs or counters")
        reference = signature

    stream = io.StringIO()
    stats = pstats.Stats(profiler, stream=stream).strip_dirs()
    stream.write(
        f"Total calls: {stats.total_calls:,}\n"
        f"Primitive calls: {stats.prim_calls:,}\n"
        f"Total profiled time: {stats.total_tt:.9f} seconds\n"
    )
    for sort, label in (
        (pstats.SortKey.TIME, "internal"),
        (pstats.SortKey.CUMULATIVE, "cumulative"),
    ):
        stream.write(f"\nTop 20 by {label} time\n")
        stats.sort_stats(sort).print_stats(20)
    assert reference is not None
    return {"report": stream.getvalue(), **reference}


def run_profiles(
    configurations: Sequence[Configuration], limits: ResourceLimits, output: Path,
    *, algorithm: str = "baseline",
) -> None:
    """Write profiles incrementally and retain a status for every case."""
    if algorithm not in ALGORITHMS:
        raise ValueError(f"Unknown profiling algorithm: {algorithm}")
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / f"{algorithm}_profile.txt"
    environment_name = (
        "profiler_environment.json" if algorithm == "baseline"
        else f"{algorithm}_profiler_environment.json"
    )
    environment_path = output / environment_name
    for path in (report_path, environment_path):
        if path.exists():
            raise FileExistsError(f"{path.name} exists; choose a new output directory")
    metadata = environment_record(configurations, limits, algorithm=algorithm)
    metadata["profiling_methodology"] = "cProfile around algorithm calls only"
    with report_path.open("x", encoding="utf-8") as stream:
        write_environment(environment_path, metadata, initial=True)
        stream.write(
            f"{algorithm.capitalize()} CPU profiles, {datetime.now(timezone.utc).isoformat()}\n"
            f"Worker wall timeout: {limits.timeout_seconds:g} s; "
            f"configured process cap: {limits.memory_limit_mib:,} MiB\n"
            "tottime excludes subcalls; cumtime includes them. Times are seconds.\n"
            "Profiled times include instrumentation overhead.\n"
        )
        stream.flush()
        for config in configurations:
            result = run_worker("profile", config, limits, algorithm=algorithm)
            stream.write(
                f"\n=== {config.distribution}, {config.num_particles:,} particles ===\n"
                f"Domain: {config.simulation_width} x {config.simulation_height}; "
                f"cell size: {config.cell_size}; radius: {config.particle_radius}; "
                f"seed: {config.random_seed}; warm-ups: {config.warmup_runs}; "
                f"profiled runs: {config.measured_runs}\n"
                f"Status: {result['status']}\n"
            )
            stream.write(result.get("report", result.get("reason", "")) + "\n")
            stream.flush()
            record_worker(environment_path, metadata, result)
            print(f"Profile {config.distribution} {config.num_particles:,}: {result['status']}")


def main() -> None:
    """Profile the representative cases or an explicitly selected matrix."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser, profile=True)
    args = parser.parse_args()
    if args.particle_counts is None and args.distributions is None:
        pairs = PROFILE_CASES
    elif args.particle_counts is None:
        pairs = [case for case in PROFILE_CASES if case[1] in args.distributions]
    else:
        distributions = args.distributions or [name for _, name in PROFILE_CASES]
        pairs = [(count, name) for count in args.particle_counts for name in distributions]
    try:
        configs = configurations_from_args(args, pairs)
        run_profiles(
            configs, ResourceLimits(args.timeout_seconds, args.memory_limit_mib),
            args.output_dir, algorithm=args.algorithm,
        )
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
