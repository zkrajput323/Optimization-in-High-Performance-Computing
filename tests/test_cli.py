"""Check the baseline CLI through the application entry point."""

import subprocess
import sys
from pathlib import Path

import pytest

from src.baseline import baseline_collision_detection
from src.data_generator import generate_particles

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    """Run main.py with the same interpreter used by pytest."""
    return subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "main.py"), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_valid_arguments() -> None:
    """Print the requested settings and accurate candidate counts."""
    result = run_cli(
        "--num-particles", "4", "--width", "0.15", "--height", "0.16",
        "--cell-size", "0.1", "--radius", "0.01", "--seed", "7",
        "--distribution", "worst-case",
    )
    assert result.returncode == 0, result.stderr
    assert "Simulation dimensions: 0.15 x 0.16" in result.stdout
    assert "Cell size: 0.1" in result.stdout
    assert "Random seed: 7" in result.stdout
    assert "Distribution scenario: worst-case" in result.stdout
    assert "Total candidate comparisons: 6" in result.stdout
    assert "Expected theoretical comparisons: 6 (verified)" in result.stdout
    assert "Distance calculations: 6" in result.stdout
    assert "Skipped cross-cell comparisons: 0" in result.stdout


@pytest.mark.parametrize(
    ("flag", "value", "message"),
    [
        ("--num-particles", "-1", "num_particles must be nonnegative"),
        ("--distribution", "unknown", "invalid choice"),
    ],
)
def test_cli_invalid_arguments(flag: str, value: str, message: str) -> None:
    """Invalid settings exit with argparse's error code and a clear message."""
    result = run_cli(flag, value)
    assert result.returncode == 2
    assert message in result.stderr
    assert "Total candidate comparisons" not in result.stdout


def test_cli_and_generator_defaults_agree() -> None:
    """The zero-argument CLI reports the default generator's actual results."""
    particles = generate_particles()
    expected = baseline_collision_detection(particles)
    result = run_cli()
    assert result.returncode == 0, result.stderr
    assert f"Number of particles: {len(particles):,}" in result.stdout
    assert "Simulation dimensions: 100.0 x 100.0" in result.stdout
    assert "Cell size: 10.0" in result.stdout
    assert "Distribution scenario: uniform" in result.stdout
    assert "Random seed: 42" in result.stdout
    assert f"Total candidate comparisons: {expected.comparisons:,}" in result.stdout
    assert f"Distance calculations: {expected.distance_checks:,}" in result.stdout
    assert f"Total detected collisions: {expected.collision_count:,}" in result.stdout
