"""Represent collision results and check geometric overlap."""

import math
from dataclasses import dataclass
from fractions import Fraction

from src.particle import Particle


@dataclass
class CollisionResult:
    """Store canonical ID pairs, all candidate comparisons, and distance checks."""

    collision_pairs: set[tuple[int, int]]
    comparisons: int
    distance_checks: int

    @property
    def collision_count(self) -> int:
        """Return the number of distinct detected collisions."""
        return len(self.collision_pairs)


def particles_overlap(first: Particle, second: Particle) -> bool:
    """Check overlap for finite float coordinates and finite positive radii.

    The caller screens for cell membership. The fast path uses rounded
    floating-point arithmetic, which can affect near-boundary comparisons.
    Overflow and ties are resolved exactly for the stored binary values.
    """
    dx = first.x - second.x
    dy = first.y - second.y
    combined_radius = first.radius + second.radius
    distance = math.hypot(dx, dy)
    if math.isfinite(distance) and math.isfinite(combined_radius):
        if distance != combined_radius:
            return distance < combined_radius

    # Recompute from the original values before any intermediate rounding.
    exact_dx = Fraction(first.x) - Fraction(second.x)
    exact_dy = Fraction(first.y) - Fraction(second.y)
    exact_radius = Fraction(first.radius) + Fraction(second.radius)
    return exact_dx**2 + exact_dy**2 <= exact_radius**2
