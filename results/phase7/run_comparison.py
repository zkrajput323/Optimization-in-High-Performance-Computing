"""Collect a counterbalanced Phase 7 run using the existing benchmark workers."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from benchmarks.benchmark import (
    Configuration,
    ResourceLimits,
    environment_record,
    git_output,
    run_worker,
    timing_statistics,
)

REVISION = "e0a092670d9c036f488e9d476a2831a02852b9f6"
COUNTS = (100, 1000, 5000)
DISTRIBUTIONS = ("uniform", "clustered", "worst-case")
ALGORITHMS = ("baseline", "optimized")
PROFILE_CONFIG = Configuration(1000, "uniform", warmup_runs=0, measured_runs=1)


def checkpoint(path, data):
    """Replace only this run's checkpoint after one worker completes."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path, fields, rows):
    """Export measured or derived values without overwriting prior runs."""
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def verify_worker(event, config, algorithm, mode, candidates, checks, limits):
    """Check identity, admission and expected workload against the run plan."""
    provenance = event["provenance"]
    if (
        event["status"] != "ok" or provenance["status"] != "ok"
        or provenance["algorithm"] != algorithm or provenance["mode"] != mode
        or provenance["configuration"] != asdict(config)
        or not 0 < provenance["applied_process_memory_bytes"]
        <= limits.memory_limit_mib * 1048576
    ):
        raise ValueError(f"{mode}: {event.get('reason', 'invalid worker status or provenance')}")
    counts = event["workload"]
    expected = {
        "candidate_comparisons": candidates,
        "expected_comparisons": math.comb(config.num_particles, 2),
        "distance_checks": checks,
        "skipped_comparisons": candidates - checks,
    }
    if any(counts[key] != value for key, value in expected.items()):
        raise ValueError(f"{mode}: invalid workload {counts}")
    if not 0 <= counts["collision_count"] <= checks:
        raise ValueError(f"{mode}: invalid collision count")
    digest = event["pair_digest"]
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError(f"{mode}: invalid collision fingerprint")


def compare(config, pair, limits):
    """Validate all four workers and derive the matched comparison row."""
    occupancy = Counter(p.cell_id for p in config.dataset())
    checks = sum(math.comb(size, 2) for size in occupancy.values())
    all_pairs = math.comb(config.num_particles, 2)
    row = {
        **asdict(config), "baseline_candidates": all_pairs,
        "optimized_candidates": checks, "distance_checks_each": checks,
        "candidate_reduction_pct": 100 * (all_pairs - checks) / all_pairs,
    }
    digests = set()
    collisions = set()
    for algorithm, candidates in zip(ALGORITHMS, (all_pairs, checks)):
        timing, memory = (pair[algorithm][mode] for mode in ("timing", "memory"))
        for mode, worker in (("timing", timing), ("memory", memory)):
            verify_worker(worker, config, algorithm, mode, candidates, checks, limits)
            digests.add(worker["pair_digest"])
            collisions.add(worker["workload"]["collision_count"])
        times = timing["times"]
        if len(times) != config.measured_runs or any(not math.isfinite(t) or t <= 0 for t in times):
            raise ValueError(f"{algorithm}: invalid timing samples")
        if not 0 <= memory["current_memory_bytes"] <= memory["peak_memory_bytes"] or memory["peak_memory_bytes"] == 0:
            raise ValueError(f"{algorithm}: invalid memory values")
        row.update({f"{algorithm}_{k}": v for k, v in timing_statistics(times).items()})
        for key in ("current_memory_bytes", "peak_memory_bytes"):
            row[f"{algorithm}_{key}"] = memory[key]
    if len(digests) != 1 or len(collisions) != 1:
        raise ValueError("fingerprint or collision count mismatch")
    baseline_peak, optimized_peak = (row[f"{a}_peak_memory_bytes"] for a in ALGORITHMS)
    return {
        **row, "collision_count_each": collisions.pop(), "pair_digest": digests.pop(),
        "speedup": row["baseline_median_time_seconds"] / row["optimized_median_time_seconds"],
        "peak_overhead_bytes": optimized_peak - baseline_peak,
        "peak_overhead_pct": 100 * (optimized_peak - baseline_peak) / baseline_peak,
    }


def collect(output, limits):
    """Run matched timing and memory workers serially and profile the uniform case."""
    if git_output("rev-parse", "HEAD") != REVISION or git_output(
        "diff", "--name-only", REVISION, "--", "src", "benchmarks", "main.py"
    ) != "":
        raise ValueError("Phase 7 requires the unchanged committed Phase 6 harness")
    state_path = output / "run.json"
    if state_path.exists():
        raise FileExistsError("Phase 7 output already exists")
    output.mkdir(parents=True, exist_ok=True)
    configs = [
        Configuration(n, d, measured_runs=3) for n in COUNTS for d in DISTRIBUTIONS
    ]
    state = {
        "environment": environment_record(configs, limits),
        "comparison_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "order_policy": "Alternate algorithm order by configuration for timing and memory; serial workers",
        "pairs": [],
        "profiles": {},
        "issues": [],
        "status": "running",
    }
    state["environment"]["algorithm"] = "paired baseline and optimized"
    state["environment"]["configurations"] = [asdict(c) for c in configs]
    checkpoint(state_path, state)
    rows, raw = [], []
    for i, config in enumerate(configs):
        order = ALGORITHMS if i % 2 == 0 else ALGORITHMS[::-1]
        pair = dict.fromkeys(ALGORITHMS)
        pair = {algorithm: {} for algorithm in pair}
        state["pairs"].append({"configuration": asdict(config), "order": order, "workers": pair})
        for mode in ("timing", "memory"):
            for algorithm in order:
                worker = run_worker(mode, config, limits, algorithm=algorithm)
                pair[algorithm][mode] = worker
                checkpoint(state_path, state)
                print(config.num_particles, config.distribution, mode, algorithm, worker["status"], flush=True)
                if mode == "timing":
                    raw.extend({
                        "num_particles": config.num_particles, "distribution": config.distribution,
                        "algorithm": algorithm, "repetition": n, "time_seconds": elapsed,
                        "worker_status": worker["status"],
                    } for n, elapsed in enumerate(worker["times"], 1))
        try:
            row = compare(config, pair, limits)
            rows.append(row)
        except ValueError as error:
            state["issues"].append(f"{config.num_particles} {config.distribution}: {error}")
            checkpoint(state_path, state)
    reference = next((row for row in rows if row["num_particles"] == 1000
                      and row["distribution"] == "uniform"), None)
    for algorithm in ALGORITHMS:
        worker = run_worker("profile", PROFILE_CONFIG, limits, algorithm=algorithm)
        profile = worker.pop("report", None)
        state["profiles"][algorithm] = worker
        checkpoint(state_path, state)
        print("profile", algorithm, worker["status"], flush=True)
        if profile:
            with (output / f"{algorithm}_profile.txt").open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(f"{algorithm}, 1,000 uniform particles, seed 42\n"
                             "Instrumented profile. Internal time excludes subcalls; cumulative time includes them.\n"
                             + profile)
        try:
            if reference is None or not profile:
                raise ValueError(worker.get("reason", "Missing matched reference or report"))
            verify_worker(worker, PROFILE_CONFIG, algorithm, "profile",
                          reference[f"{algorithm}_candidates"], reference["distance_checks_each"], limits)
            if (worker["pair_digest"] != reference["pair_digest"]
                    or worker["workload"]["collision_count"] != reference["collision_count_each"]):
                raise ValueError("profile differs from the benchmark")
        except ValueError as error:
            state["issues"].append(f"profile {algorithm}: {error}")
    write_csv(output / "raw_timings.csv",
              ("num_particles", "distribution", "algorithm", "repetition", "time_seconds", "worker_status"), raw)
    if rows:
        write_csv(output / "comparison.csv", list(rows[0]), rows)
    if (
        len(rows) != 9 or {(row["num_particles"], row["distribution"]) for row in rows}
        != {(n, d) for n in COUNTS for d in DISTRIBUTIONS}
        or Counter((r["num_particles"], r["distribution"], r["algorithm"]) for r in raw)
        != Counter({(n, d, a): 3 for n in COUNTS for d in DISTRIBUTIONS for a in ALGORITHMS})
    ):
        state["issues"].append("Incomplete configuration coverage or timing sample counts")
    state["status"] = "incomplete" if state["issues"] else "complete"
    checkpoint(state_path, state)
    print(state["status"], len(rows), "paired configurations;", len(raw), "samples", flush=True)
    return not state["issues"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/phase7"))
    parser.add_argument("--timeout-seconds", type=float, default=300)
    parser.add_argument("--memory-limit-mib", type=int, default=10240)
    args = parser.parse_args()
    if not collect(args.output, ResourceLimits(args.timeout_seconds, args.memory_limit_mib)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
