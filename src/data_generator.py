"""Generate reproducible particle datasets for three cell distributions."""

import math
import random
from fractions import Fraction

from src.particle import Particle

DISTRIBUTIONS = ("uniform", "clustered", "worst-case")
DEFAULT_NUM_PARTICLES = 1_000
DEFAULT_WIDTH = 100.0
DEFAULT_HEIGHT = 100.0
DEFAULT_CELL_SIZE = 10.0
DEFAULT_RADIUS = 0.5
DEFAULT_SEED = 42
DEFAULT_DISTRIBUTION = "uniform"


def cell_coordinates(x: float, y: float, cell_size: float) -> tuple[int, int]:
    """Map finite nonnegative coordinates using a finite positive cell size.

    Interpret each float's shortest round-trip decimal spelling exactly.
    Cell i covers [i * cell_size, (i + 1) * cell_size) on each axis.
    """
    size = Fraction(str(cell_size))
    return Fraction(str(x)) // size, Fraction(str(y)) // size


def _positive_float(name: str, value: float) -> float:
    """Convert a numeric setting to a finite positive float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be representable as a finite float") from error
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return number


def generate_particles(
    num_particles: int = DEFAULT_NUM_PARTICLES,
    width: float = DEFAULT_WIDTH,
    height: float = DEFAULT_HEIGHT,
    cell_size: float = DEFAULT_CELL_SIZE,
    radius: float = DEFAULT_RADIUS,
    seed: int = DEFAULT_SEED,
    distribution: str = DEFAULT_DISTRIBUTION,
) -> list[Particle]:
    """Generate particles in [0, width) × [0, height) with sequential IDs.

    The clustered scenario samples up to four cells adjoining the origin.
    The worst-case scenario uses only the origin cell. Edge cells are clipped
    to the simulation domain.
    """
    if type(num_particles) is not int:
        raise TypeError("num_particles must be an integer")
    if num_particles < 0:
        raise ValueError("num_particles must be nonnegative")
    if type(seed) is not int:
        raise TypeError("seed must be an integer")
    if distribution not in DISTRIBUTIONS:
        raise ValueError(f"distribution must be one of {', '.join(DISTRIBUTIONS)}")

    width = _positive_float("width", width)
    height = _positive_float("height", height)
    cell_size = _positive_float("cell_size", cell_size)
    radius = _positive_float("radius", radius)
    if not math.isfinite(max(width, height) // cell_size):
        raise ValueError("cell_size is too small for the simulation dimensions")

    rng = random.Random(seed)
    regions = [(0.0, width, 0.0, height)]
    if distribution == "worst-case":
        regions = [(0.0, min(cell_size, width), 0.0, min(cell_size, height))]
    elif distribution == "clustered":
        regions = [
            (
                left,
                min(left + cell_size, width),
                bottom,
                min(bottom + cell_size, height),
            )
            for left in (0.0, cell_size)
            for bottom in (0.0, cell_size)
            if left < width and bottom < height
        ]

    particles = []
    for particle_id in range(num_particles):
        left, right, bottom, top = rng.choice(regions)
        # Clamp rounded samples to the largest float below the upper edge.
        x = min(rng.uniform(left, right), math.nextafter(right, left))
        y = min(rng.uniform(bottom, top), math.nextafter(top, bottom))
        cell_id = cell_coordinates(x, y, cell_size)
        particles.append(Particle(particle_id, x, y, radius, cell_id))
    return particles
