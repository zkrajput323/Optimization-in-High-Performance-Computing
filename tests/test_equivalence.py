"""Check exact baseline equivalence across inputs and numerical boundaries."""

import math
import random
from collections import Counter

import pytest

from src.baseline import baseline_collision_detection
from src.data_generator import DISTRIBUTIONS, cell_coordinates, generate_particles
from src.optimized import optimized_collision_detection
from src.particle import Particle


def assert_equivalent(particles):
    references = tuple(particles)
    values = [(p.particle_id, p.x, p.y, p.radius, p.cell_id) for p in particles]
    occupancy = Counter(p.cell_id for p in references)
    expected = sum(math.comb(size, 2) for size in occupancy.values())

    def assert_input_preserved():
        assert all(a is b for a, b in zip(particles, references, strict=True))
        assert [(p.particle_id, p.x, p.y, p.radius, p.cell_id) for p in particles] == values

    baseline = baseline_collision_detection(particles)
    assert_input_preserved()
    optimized = optimized_collision_detection(particles)
    assert_input_preserved()
    assert baseline.comparisons == math.comb(len(particles), 2)
    assert baseline.collision_pairs == optimized.collision_pairs
    assert baseline.collision_count == optimized.collision_count
    assert optimized.comparisons == baseline.distance_checks == expected
    assert optimized.distance_checks == baseline.distance_checks
    return optimized.collision_pairs


@pytest.mark.parametrize("distribution", DISTRIBUTIONS)
@pytest.mark.parametrize("count", [0, 1, 2, 10, 100, 500])
@pytest.mark.parametrize("seed", [0, 42, 123])
def test_seeded_datasets(distribution, count, seed):
    assert_equivalent(generate_particles(count, seed=seed, distribution=distribution))


@pytest.mark.parametrize("distribution", DISTRIBUTIONS)
def test_shuffled_rectangular_partial_cells(distribution):
    particles = generate_particles(
        100, width=2.55, height=1.45, cell_size=0.3, radius=0.125,
        seed=123, distribution=distribution,
    )
    expected = assert_equivalent(particles)
    random.Random(42).shuffle(particles)
    assert assert_equivalent(particles) == expected


def test_boundary_and_touching():
    x = math.nextafter(1.0, 0.0)
    points = [(8, x, 0.0), (2, 1.0, 0.0), (5, 1.0, 0.0625)]
    particles = [
        Particle(i, px, py, 0.03125, cell_coordinates(px, py, 0.1))
        for i, px, py in points
    ]
    assert assert_equivalent(particles) == {(2, 5)}


@pytest.mark.parametrize(("first", "second", "radius", "collides"), [
    (0.0, 4e200, 1e200, False),
    (0.0, 4e-200, 1e-200, False),
    (0.0, 2e-200, 1e-200, True),
    (0.0, 2e200, 1e200, True),
    (-1e308, 1e308, 5e307, False),
    (-1.5e308, 1.5e308, 1e308, False),
    (-1e308, 1e308, 1e308, True),
])
def test_extreme_geometry(first, second, radius, collides):
    # Synthetic same-cell IDs isolate geometry independently of grid generation.
    particles = [
        Particle(13, first, 0.0, radius, (0, 0)),
        Particle(2, second, 0.0, radius, (0, 0)),
    ]
    assert assert_equivalent(particles) == ({(2, 13)} if collides else set())
