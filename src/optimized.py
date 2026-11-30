"""Traverse only pairs whose particles belong to the same occupied cell."""

from collections import Counter
from collections.abc import Sequence

from src.collision_utils import CollisionResult, particles_overlap
from src.particle import Particle


def same_cell_pair_count(particles: Sequence[Particle]) -> int:
    """Calculate the expected workload from occupancy for external validation."""
    occupancy = Counter(particle.cell_id for particle in particles)
    return sum(size * (size - 1) // 2 for size in occupancy.values())


def optimized_collision_detection(particles: list[Particle]) -> CollisionResult:
    """Group references by cell and visit each unique same-cell pair once.

    Expects unique IDs and valid cells and geometry, like the baseline.
    Expected time is O(n + sum(m_c^2)) with O(n) extra grouping space,
    excluding collision output. Cross-cell geometry is outside this model.
    """
    occupied_cells: dict[tuple[int, int], list[Particle]] = {}
    collision_pairs: set[tuple[int, int]] = set()
    comparisons = 0
    distance_checks = 0
    for particle in particles:
        occupied_cells.setdefault(particle.cell_id, []).append(particle)

    for cell in occupied_cells.values():
        for index, first in enumerate(cell):
            # Start after the current particle to visit unordered pairs once.
            for second_index in range(index + 1, len(cell)):
                second = cell[second_index]
                comparisons += 1
                distance_checks += 1
                if particles_overlap(first, second):
                    first_id, second_id = first.particle_id, second.particle_id
                    collision_pairs.add(
                        (min(first_id, second_id), max(first_id, second_id))
                    )
    return CollisionResult(collision_pairs, comparisons, distance_checks)
