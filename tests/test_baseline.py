"""Verify the brute-force traversal, collision rules, and counts."""

import pytest

from src.baseline import baseline_collision_detection
from src.collision_utils import CollisionResult
from src.particle import Particle


@pytest.mark.parametrize(
    "count", [0, 1], ids=["empty", "single-particle"]
)
def test_dataset_without_pairs(count: int) -> None:
    """Zero or one particle produces no candidates or collisions."""
    particles = [Particle(0, 0.0, 0.0, 0.5, (0, 0))][:count]
    assert baseline_collision_detection(particles) == CollisionResult(set(), 0, 0)


@pytest.mark.parametrize(
    ("second_x", "second_cell", "checks", "expected_pairs"),
    [
        pytest.param(1.5, (0, 0), 1, {(2, 9)}, id="overlap"),
        pytest.param(2.5, (0, 0), 1, set(), id="separate"),
        pytest.param(2.0, (0, 0), 1, {(2, 9)}, id="touching"),
        pytest.param(3.0, (1, 0), 0, set(), id="different-cells"),
        pytest.param(1.5, (1, 0), 0, set(), id="cross-cell-overlap"),
        pytest.param(1.0, (0, 0), 1, {(2, 9)}, id="identical-coordinates"),
    ],
)
def test_two_particles(
    second_x: float,
    second_cell: tuple[int, int],
    checks: int,
    expected_pairs: set[tuple[int, int]],
) -> None:
    """Count every pair and apply the same-cell and touching rules."""
    particles = [
        Particle(9, 1.0, 0.0, 0.5, (0, 0)),
        Particle(2, second_x, 0.0, 0.5, second_cell),
    ]
    result = baseline_collision_detection(particles)
    assert result == CollisionResult(expected_pairs, 1, checks)
    assert result.collision_count == len(expected_pairs)


def test_multiple_particles() -> None:
    """Record each collision once, preserve input, and distinguish counts."""
    particles = [
        Particle(8, 0.0, 0.0, 0.5, (0, 0)),
        Particle(1, 0.5, 0.5, 0.5, (0, 0)),
        Particle(3, 0.0, 1.0, 0.5, (0, 0)),
        Particle(6, 3.0, 3.0, 0.5, (0, 0)),
        Particle(5, 10.0, 10.0, 0.5, (1, 1)),
    ]
    original = particles.copy()
    result = baseline_collision_detection(particles)
    assert result.comparisons == len(particles) * (len(particles) - 1) // 2
    assert result.distance_checks == 6
    assert result.collision_pairs == {(1, 3), (1, 8), (3, 8)}
    assert result.collision_count == 3
    assert particles == original
