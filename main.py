"""Run or compare particle collision detection traversals."""

import argparse

from src.baseline import baseline_collision_detection
from src.data_generator import (
    DEFAULT_CELL_SIZE,
    DEFAULT_DISTRIBUTION,
    DEFAULT_HEIGHT,
    DEFAULT_NUM_PARTICLES,
    DEFAULT_RADIUS,
    DEFAULT_SEED,
    DEFAULT_WIDTH,
    DISTRIBUTIONS,
    generate_particles,
)
from src.optimized import optimized_collision_detection, same_cell_pair_count
from src.particle import Particle


def main() -> None:
    """Generate one dataset and run the selected correctness demonstration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-particles", type=int, metavar="N")
    parser.add_argument("--width", type=float)
    parser.add_argument("--height", type=float)
    parser.add_argument("--cell-size", type=float)
    parser.add_argument("--radius", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--distribution", choices=DISTRIBUTIONS)
    parser.add_argument(
        "--algorithm", choices=("baseline", "optimized", "both"), default="baseline"
    )
    parser.set_defaults(
        num_particles=DEFAULT_NUM_PARTICLES,
        width=DEFAULT_WIDTH,
        height=DEFAULT_HEIGHT,
        cell_size=DEFAULT_CELL_SIZE,
        radius=DEFAULT_RADIUS,
        seed=DEFAULT_SEED,
        distribution=DEFAULT_DISTRIBUTION,
    )
    args = parser.parse_args()
    algorithm = args.algorithm
    settings = vars(args).copy()
    del settings["algorithm"]
    try:
        particles = generate_particles(**settings)
    except (TypeError, ValueError) as error:
        parser.error(str(error))

    if algorithm == "baseline":
        report_baseline(particles, args)
    else:
        report_optimized(particles, args.distribution, compare=algorithm == "both")


def report_baseline(particles: list[Particle], args: argparse.Namespace) -> None:
    """Keep the baseline demonstration output and all-pairs check."""
    result = baseline_collision_detection(particles)
    count = len(particles)
    expected = count * (count - 1) // 2
    if result.comparisons != expected:
        raise RuntimeError(
            f"Expected {expected:,} candidate comparisons, "
            f"got {result.comparisons:,}"
        )
    skipped = result.comparisons - result.distance_checks

    print("Algorithm: Brute-force baseline")
    print(f"Number of particles: {count:,}")
    print(f"Simulation dimensions: {args.width} x {args.height}")
    print(f"Cell size: {args.cell_size}")
    print(f"Distribution scenario: {args.distribution}")
    print(f"Random seed: {args.seed}")
    print(f"Total candidate comparisons: {result.comparisons:,}")
    print(f"Expected theoretical comparisons: {expected:,} (verified)")
    print(f"Distance calculations: {result.distance_checks:,}")
    print(f"Skipped cross-cell comparisons: {skipped:,}")
    print(f"Total detected collisions: {result.collision_count:,}")
    print("Theoretical time complexity: O(n^2)")


def report_optimized(
    particles: list[Particle], distribution: str, *, compare: bool
) -> None:
    """Verify the optimized workload and optionally compare exact pair sets."""
    count = len(particles)
    all_pairs = count * (count - 1) // 2
    expected = same_cell_pair_count(particles)
    result = optimized_collision_detection(particles)
    valid = result.comparisons == result.distance_checks == expected

    print(f"Algorithm: {'Both (baseline and optimized)' if compare else 'Cell-based optimized'}")
    print(f"Number of particles: {count:,}")
    print(f"Distribution scenario: {distribution}")
    print(f"Theoretical all-pairs candidates: {all_pairs:,}")
    print(f"Expected same-cell candidates: {expected:,}")
    print(f"Optimized candidate comparisons: {result.comparisons:,}")
    print(f"Optimized distance checks: {result.distance_checks:,}")
    print(f"Optimized detected collisions: {result.collision_count:,}")
    print("Optimized cross-cell comparisons visited and skipped: 0")

    if compare:
        baseline = baseline_collision_detection(particles)
        valid = (
            valid and baseline.comparisons == all_pairs
            and baseline.distance_checks == result.distance_checks
            and baseline.collision_count == result.collision_count
            and baseline.collision_pairs == result.collision_pairs
        )
        print(f"Baseline candidate comparisons: {baseline.comparisons:,}")
        print(f"Baseline distance checks: {baseline.distance_checks:,}")
        print(f"Baseline detected collisions: {baseline.collision_count:,}")
        print(f"Exact collision and workload equivalence: {'yes' if valid else 'no'}")
    avoided = all_pairs - result.comparisons
    reduction = 100 * avoided / all_pairs if all_pairs else 0.0
    print(f"Avoided candidate comparisons: {avoided:,}")
    print(f"Candidate comparison reduction: {reduction:.2f}%")
    if not valid:
        raise SystemExit("Collision or workload verification failed")


if __name__ == "__main__":
    main()
