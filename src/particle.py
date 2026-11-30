"""Define the particle data shared by collision detection algorithms."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Particle:
    """A circular particle with a fixed ID, position, radius, and cell."""

    particle_id: int
    x: float
    y: float
    radius: float
    cell_id: tuple[int, int]
