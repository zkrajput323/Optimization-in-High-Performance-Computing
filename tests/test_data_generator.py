"""Verify reproducible datasets, cell membership, and input validation."""

import random

import pytest

from src.data_generator import DISTRIBUTIONS, generate_particles


def test_default_dataset() -> None:
    """The default dataset has 1,000 sequential IDs and the default radius."""
    particles = generate_particles()
    assert len(particles) == 1_000
    assert {particle.particle_id for particle in particles} == set(range(1_000))
    assert all(particle.radius == 0.5 for particle in particles)


@pytest.mark.parametrize("distribution", DISTRIBUTIONS)
def test_coordinates_and_cells(distribution: str) -> None:
    """Each scenario respects partial edge cells in a rectangular domain."""
    particles = generate_particles(128, 14.5, 17.0, 10.0, 0.25, 19, distribution)
    for particle in particles:
        assert 0 <= particle.x < 14.5
        assert 0 <= particle.y < 17.0
        assert particle.cell_id == (int(particle.x // 10), int(particle.y // 10))
        assert particle.radius == 0.25


def test_seed_reproducibility() -> None:
    """Seeded generation gives repeatable results without changing global RNG."""
    original_state = random.getstate()
    first = generate_particles(12, seed=9)
    assert first == generate_particles(12, seed=9)
    assert first != generate_particles(12, seed=10)
    assert random.getstate() == original_state


@pytest.mark.parametrize(
    ("distribution", "cell_count"),
    [("uniform", 100), ("clustered", 4), ("worst-case", 1)],
)
def test_distribution_cell_coverage(distribution: str, cell_count: int) -> None:
    """The seeded scenarios occupy their intended number of cells."""
    cells = {p.cell_id for p in generate_particles(distribution=distribution)}
    assert len(cells) == cell_count
    if distribution == "worst-case":
        assert cells == {(0, 0)}


def test_zero_particles() -> None:
    """A count of zero produces an empty dataset."""
    assert generate_particles(0) == []


@pytest.mark.parametrize(
    ("parameter", "value", "error"),
    [
        ("num_particles", -1, ValueError),
        ("num_particles", 1.5, TypeError),
        ("width", 0, ValueError),
        ("width", "100", TypeError),
        ("height", -4.0, ValueError),
        ("cell_size", float("inf"), ValueError),
        ("cell_size", 1e-320, ValueError),
        ("radius", float("nan"), ValueError),
        ("radius", 0, ValueError),
        ("seed", True, TypeError),
        ("distribution", "unknown", ValueError),
    ],
)
def test_invalid_parameter(
    parameter: str, value: object, error: type[Exception]
) -> None:
    """Invalid settings identify the offending parameter in a clear error."""
    with pytest.raises(error, match=parameter):
        generate_particles(**{parameter: value})
