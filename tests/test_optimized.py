"""Verify optimized traversal against explicit small collision fixtures."""

from itertools import combinations

import pytest

import src.optimized as optimized
from src.collision_utils import CollisionResult
from src.particle import Particle


def particle(identifier, x, cell=(0, 0)):
    return Particle(identifier, x, 0.0, 0.5, cell)


@pytest.mark.parametrize("particles", [[], [particle(7, 0.0)]])
def test_fewer_than_two_particles(particles):
    assert optimized.optimized_collision_detection(particles) == CollisionResult(set(), 0, 0)


@pytest.mark.parametrize(("second", "pairs", "checks"), [
    (particle(2, 0.5), {(2, 9)}, 1),
    (particle(2, 1.0), {(2, 9)}, 1),
    (particle(2, 2.0), set(), 1),
    (particle(2, 0.0, (1, 0)), set(), 0),
])
def test_two_particles(second, pairs, checks):
    result = optimized.optimized_collision_detection([particle(9, 0.0), second])
    assert result == CollisionResult(pairs, checks, checks)


def test_only_same_cell_pairs_reach_shared_helper(monkeypatch):
    particles = [
        particle(90, 0.0), particle(87, 10.0, (1, 0)),
        particle(74, 0.25), particle(32, 12.0, (1, 0)),
        particle(20, 1.5), particle(3, 20.0, (2, 0)),
    ]
    before = tuple(particles)
    original_by_id = {p.particle_id: p for p in particles}
    helper = optimized.particles_overlap
    calls = []

    def spy(first, second):
        assert first is not second and first.cell_id == second.cell_id
        assert original_by_id[first.particle_id] is first
        assert original_by_id[second.particle_id] is second
        calls.append((second.particle_id, first.particle_id))
        return helper(first, second)

    monkeypatch.setattr(optimized, "particles_overlap", spy)
    for _ in range(2):
        calls.clear()
        result = optimized.optimized_collision_detection(particles)
        assert result == CollisionResult({(74, 90)}, 4, 4)
        assert len(calls) == 4
        assert set(calls) == {(74, 90), (20, 90), (20, 74), (32, 87)}
        assert all(a is b for a, b in zip(particles, before, strict=True))


def test_every_particle_in_a_different_cell():
    particles = [particle(i, float(i * 10), (i, 0)) for i in range(8)]
    assert optimized.optimized_collision_detection(particles) == CollisionResult(set(), 0, 0)


def test_all_particles_collide_in_one_cell():
    ids = [77, 41, 19, 5, 0]
    particles = [particle(i, 1.0) for i in ids]
    expected = {(low, high) for low, high in combinations(sorted(ids), 2)}
    assert optimized.optimized_collision_detection(particles) == CollisionResult(expected, 10, 10)
