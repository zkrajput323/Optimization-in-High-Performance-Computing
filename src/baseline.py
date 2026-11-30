"""Examine all unique particle pairs using a brute-force traversal."""

from src.collision_utils import CollisionResult, particles_overlap
from src.particle import Particle


def baseline_collision_detection(particles: list[Particle]) -> CollisionResult:
    """Check every candidate in O(n²) time and O(1) space beyond the result.

    A candidate comparison counts every unique pair of list positions. A
    distance check counts only candidates whose particles share a cell.

    Each particle must have a unique ID, finite coordinates, a finite positive
    radius, and valid integer cell coordinates consistent with the simulation
    configuration. Violating these preconditions may produce invalid results.
    """
    collision_pairs: set[tuple[int, int]] = set()
    comparisons = 0
    distance_checks = 0
    for index, first in enumerate(particles):
        # Start after the current particle to visit each pair exactly once.
        for second_index in range(index + 1, len(particles)):
            second = particles[second_index]
            comparisons += 1
            if first.cell_id != second.cell_id:
                continue

            distance_checks += 1
            if particles_overlap(first, second):
                first_id, second_id = first.particle_id, second.particle_id
                collision_pairs.add(
                    (min(first_id, second_id), max(first_id, second_id))
                )

    return CollisionResult(collision_pairs, comparisons, distance_checks)
