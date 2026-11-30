"""Verify that the project package imports correctly."""
from src import project_name


def test_project_name():
    assert project_name() == "HPC Optimization Project"
