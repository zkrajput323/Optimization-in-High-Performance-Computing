"""Run the brute-force particle collision detection application."""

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


def main() -> None:
    """Parse simulation settings, run the baseline, and print its counts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-particles", type=int, metavar="N")
    parser.add_argument("--width", type=float)
    parser.add_argument("--height", type=float)
    parser.add_argument("--cell-size", type=float)
    parser.add_argument("--radius", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--distribution", choices=DISTRIBUTIONS)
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
    try:
        particles = generate_particles(**vars(args))
    except (TypeError, ValueError) as error:
        parser.error(str(error))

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


if __name__ == "__main__":
    main()
