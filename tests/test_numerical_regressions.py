"""Exercise numerical extremes and decimal cell boundaries."""

import math
from dataclasses import FrozenInstanceError

import pytest

from src.baseline import baseline_collision_detection
from src.collision_utils import CollisionResult, particles_overlap
from src.data_generator import cell_coordinates, generate_particles
from src.particle import Particle


@pytest.mark.parametrize("scale", [1e200, 1e-200, 1.0])
@pytest.mark.parametrize("separation,expected", [(1, True), (2, True), (4, False)])
def test_overlap_at_different_scales(
    scale: float, separation: int, expected: bool
) -> None:
    """Check overlap, exact touching, and separation at each scale."""
    first = Particle(0, 0.0, 0.0, scale, (0, 0))
    second = Particle(1, separation * scale, 0.0, scale, (0, 0))
    assert particles_overlap(first, second) is expected


@pytest.mark.parametrize(
    ("center", "radius", "expected"),
    [
        (1e308, 5e307, False),  # Only coordinate subtraction overflows.
        (5e307, 1e308, True),   # Only radius addition overflows.
        (1.5e308, 1e308, False),
        (1e308, 1.5e308, True),
        (1e308, 1e308, True),
    ],
)
def test_overflow_in_intermediates(
    center: float, radius: float, expected: bool
) -> None:
    """Resolve overflowing differences and sums from the original values."""
    first = Particle(0, -center, 0.0, radius, (0, 0))
    second = Particle(1, center, 0.0, radius, (0, 0))
    assert particles_overlap(first, second) is expected


@pytest.mark.parametrize(
    ("boundary", "cell_size", "upper_index"),
    [(1.0, 0.1, 10), (0.3, 0.1, 3), (20.0, 10.0, 2)],
)
def test_half_open_cells(
    boundary: float, cell_size: float, upper_index: int
) -> None:
    """The neighboring floats stay on their respective sides of the edge."""
    below = math.nextafter(boundary, -math.inf)
    above = math.nextafter(boundary, math.inf)
    assert cell_coordinates(below, boundary, cell_size) == (
        upper_index - 1, upper_index
    )
    assert cell_coordinates(boundary, above, cell_size) == (
        upper_index, upper_index
    )


def test_overlap_across_a_decimal_grid_boundary() -> None:
    """Geometrically overlapping particles across cells skip distance checks."""
    x = math.nextafter(1.0, 0.0)
    first = Particle(0, x, 0.0, 0.01, cell_coordinates(x, 0.0, 0.1))
    second = Particle(1, 1.0, 0.0, 0.01, cell_coordinates(1.0, 0.0, 0.1))
    assert (first.cell_id, second.cell_id) == ((9, 0), (10, 0))
    assert particles_overlap(first, second)
    assert baseline_collision_detection([first, second]) == CollisionResult(
        set(), 1, 0
    )


@pytest.mark.parametrize("parameter", ["width", "height", "cell_size", "radius"])
def test_oversized_float_parameters(parameter: str) -> None:
    """Oversized integer inputs produce a descriptive ValueError."""
    with pytest.raises(ValueError, match=rf"{parameter}.*finite float"):
        generate_particles(1, **{parameter: 10**400})


@pytest.mark.parametrize(
    ("width", "height", "expected_cells"),
    [(0.04, 0.08, {(0, 0)}), (0.15, 0.16, {(0, 0), (0, 1), (1, 0), (1, 1)})],
)
def test_clustered_decimal_domains(
    width: float, height: float, expected_cells: set[tuple[int, int]]
) -> None:
    """Check the actual cell IDs and clipping in small or partial domains."""
    particles = generate_particles(
        128, width, height, cell_size=0.1, distribution="clustered"
    )
    assert {p.cell_id for p in particles} == expected_cells
    assert all(0.0 <= p.x < width and 0.0 <= p.y < height for p in particles)


def test_seeded_default_dataset_prefix() -> None:
    """Preserve the default RNG sequence, coordinates, and cell assignments."""
    assert generate_particles(2) == [
        Particle(0, 2.5010755222666936, 27.502931836911927, 0.5, (0, 2)),
        Particle(1, 13.95379285251439, 10.24951761715075, 0.5, (1, 1)),
    ]


def test_particle_is_frozen() -> None:
    """Attribute assignment on a particle raises FrozenInstanceError."""
    particle = Particle(0, 0.0, 0.0, 0.5, (0, 0))
    with pytest.raises(FrozenInstanceError):
        setattr(particle, "radius", 1.0)
