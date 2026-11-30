"""Render baseline performance charts from the exported summary CSV."""

import argparse
import csv
import math
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import StrMethodFormatter

from src.data_generator import DISTRIBUTIONS

STYLES = {
    "uniform": ("#0072B2", "o", "-"),
    "clustered": ("#D55E00", "s", "--"),
    "worst-case": ("#009E73", "^", "-."),
}
CHART_NAMES = (
    "baseline_execution_time.png",
    "baseline_memory_usage.png",
    "baseline_candidate_comparisons.png",
    "baseline_comparison_breakdown.png",
    "baseline_scalability.png",
)
GraphRow = dict[str, str]
COUNT_FIELDS = (
    "num_particles", "expected_comparisons", "candidate_comparisons",
    "distance_checks", "skipped_comparisons",
)
MEASUREMENT_FIELDS = ("median_time_seconds", "peak_memory_mib")
OPTIONAL_COUNT_FIELDS = (
    "random_seed", "warmup_runs", "measured_runs", "collision_count",
    "current_memory_bytes", "peak_memory_bytes",
)
OPTIONAL_NUMERIC_FIELDS = (
    "simulation_width", "simulation_height", "cell_size", "particle_radius",
    "min_time_seconds", "max_time_seconds", "mean_time_seconds",
    "std_dev_time_seconds", "skipped_comparison_percentage",
)
STATUS_FIELDS = ("execution_status", "memory_measurement_status")
REQUIRED_FIELDS = {"distribution", *COUNT_FIELDS, *MEASUREMENT_FIELDS, *STATUS_FIELDS}
WORKER_STATUSES = {"ok", "pending", "timeout", "resource_limit", "worker_error", "validation_error"}


def read_graph_rows(csv_path: Path) -> list[GraphRow]:
    """Read validated baseline plot data and leave incomplete values blank."""
    rows: list[GraphRow] = []
    seen: set[tuple[str, int]] = set()
    candidates: dict[int, int] = {}
    with csv_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames or []
        missing = REQUIRED_FIELDS.difference(headers)
        if missing:
            raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")
        if len(headers) != len(set(headers)):
            raise ValueError("Duplicate CSV column names")
        for line, row in enumerate(reader, 2):
            if None in row or None in row.values():
                raise ValueError(f"CSV row {line}: wrong number of fields")
            distribution = row["distribution"]
            if distribution not in DISTRIBUTIONS:
                raise ValueError(f"CSV row {line}: invalid distribution {distribution!r}")
            for field in (
                *COUNT_FIELDS, *MEASUREMENT_FIELDS, *OPTIONAL_COUNT_FIELDS,
                *OPTIONAL_NUMERIC_FIELDS,
            ):
                value = row.get(field, "")
                if not value and field not in COUNT_FIELDS[:2]:
                    continue
                try:
                    integer = field in COUNT_FIELDS or field in OPTIONAL_COUNT_FIELDS
                    number_value = int(value) if integer else float(value)
                    if (field != "random_seed" and number_value < 0) or (
                        not integer and not math.isfinite(number_value)
                    ):
                        raise ValueError
                except ValueError:
                    raise ValueError(f"CSV row {line}: invalid {field}: {value!r}") from None
            count = int(row["num_particles"])
            key = distribution, count
            if key in seen:
                raise ValueError(f"CSV row {line}: duplicate configuration {key}")
            seen.add(key)
            for field in STATUS_FIELDS:
                if row[field] and row[field] not in WORKER_STATUSES:
                    raise ValueError(f"CSV row {line}: invalid {field}: {row[field]!r}")
            timing, memory = (row[field] for field in STATUS_FIELDS)
            for status, field in zip((timing, memory), MEASUREMENT_FIELDS):
                if status and status != "ok":
                    row[field] = ""
            if all(status and status != "ok" for status in (timing, memory)):
                for field in COUNT_FIELDS[2:]:
                    row[field] = ""
            if row["candidate_comparisons"]:
                measured = int(row["candidate_comparisons"])
                if candidates.setdefault(count, measured) != measured:
                    raise ValueError(f"CSV row {line}: inconsistent candidate counts for {count} particles")
            rows.append(row)
    if not rows:
        raise ValueError("The results CSV contains no configurations")
    return sorted(rows, key=lambda row: int(row["num_particles"]))


def number(row: GraphRow, key: str) -> float:
    """Keep unavailable measurements as gaps in a plotted series."""
    return float(row[key]) if row[key] else math.nan


def plot_series(axis: Axes, rows: Sequence[GraphRow], key: str) -> None:
    """Plot one population series per distribution from CSV values."""
    for name in DISTRIBUTIONS:
        series = [row for row in rows if row["distribution"] == name]
        if not series:
            continue
        color, marker, linestyle = STYLES[name]
        axis.plot(
            [int(row["num_particles"]) for row in series],
            [number(row, key) for row in series],
            label=name, color=color, marker=marker, linestyle=linestyle,
        )


def save_chart(
    figure: Figure, axis: Axes, path: Path, title: str, xlabel: str, ylabel: str
) -> None:
    """Apply shared formatting, save a printable PNG, and close the figure."""
    try:
        axis.set(title=title, xlabel=xlabel, ylabel=ylabel)
        axis.grid(alpha=0.23, axis="y")
        axis.set_axisbelow(True)
        handles, labels = axis.get_legend_handles_labels()
        if handles and axis.get_legend() is None:
            axis.legend(handles, labels, frameon=False)
        with path.open("xb") as stream:
            figure.savefig(stream, format="png", dpi=300, facecolor="white")
    finally:
        plt.close(figure)


def generate_charts(csv_path: Path, output: Path) -> None:
    """Create five charts without overwriting an earlier experimental run."""
    rows = read_graph_rows(csv_path)
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in CHART_NAMES):
        raise FileExistsError("Charts already exist; choose a new output directory")
    paths = [output / name for name in CHART_NAMES]
    count_label = "Particles"

    figure, axis = plt.subplots(figsize=(8, 4.8), layout="constrained")
    plot_series(axis, rows, "median_time_seconds")
    save_chart(figure, axis, paths[0], "Baseline execution time", count_label, "Median execution time (s)")

    figure, axis = plt.subplots(figsize=(8, 4.8), layout="constrained")
    plot_series(axis, rows, "peak_memory_mib")
    save_chart(figure, axis, paths[1], "Baseline peak traced memory", count_label, "Peak traced Python memory (MiB)")

    figure, axis = plt.subplots(figsize=(8, 4.8), layout="constrained")
    theoretical = {int(row["num_particles"]): number(row, "expected_comparisons") for row in rows}
    axis.plot(list(theoretical), list(theoretical.values()), "--", color="#303030", label="Theory n(n-1)/2")
    observed = {
        int(row["num_particles"]): number(row, "candidate_comparisons")
        for row in rows if row["candidate_comparisons"]
    }
    counts = sorted(observed)
    axis.scatter(counts, [observed[count] for count in counts], color="#0072B2", label="Observed (same across distributions)")
    axis.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    save_chart(figure, axis, paths[2], "Baseline candidate comparisons", count_label, "Candidate comparisons (pairs)")

    save_breakdown(rows, paths[3])

    figure, axis = plt.subplots(figsize=(8, 4.8), layout="constrained")
    positive_rows = [row for row in rows if int(row["num_particles"]) > 0]
    plot_series(axis, positive_rows, "median_time_seconds")
    measured = [
        row for row in positive_rows if row["median_time_seconds"]
        and number(row, "median_time_seconds") > 0
    ]
    if measured:
        anchor = next(
            (row for row in measured if row["distribution"] == "uniform" and int(row["num_particles"]) == 1000),
            measured[0],
        )
        origin = int(anchor["num_particles"])
        scale = number(anchor, "median_time_seconds")
        counts = sorted({int(row["num_particles"]) for row in positive_rows})
        axis.plot(
            counts, [scale * (count / origin)**2 for count in counts],
            ":", color="#303030",
            label=f"Quadratic reference (anchored at {origin:,}, {anchor['distribution']})",
        )
    else:
        axis.set_xlim(1, 10)
        axis.set_ylim(.01, 1)
    axis.set(xscale="log", yscale="log")
    save_chart(figure, axis, paths[4], "Baseline scalability", "Particles (log scale)", "Median execution time (s, log scale)")


def plot_breakdown(axis: Axes, rows: Sequence[GraphRow]) -> None:
    """Draw measured 1,000-particle workloads with gaps for unavailable rows."""
    at_1000 = {row["distribution"]: row for row in rows if int(row["num_particles"]) == 1000}
    shown = False
    for index, name in enumerate(DISTRIBUTIONS):
        row = at_1000.get(name)
        if row and row["distance_checks"] and row["skipped_comparisons"]:
            distance = number(row, "distance_checks")
            labels = ("Distance checks", "Skipped cross-cell pairs") if not shown else (None, None)
            axis.bar(index, distance, color="#0072B2", label=labels[0])
            axis.bar(index, number(row, "skipped_comparisons"), bottom=distance, color="#E69F00", label=labels[1])
            shown = True
    axis.set_xticks(range(len(DISTRIBUTIONS)), DISTRIBUTIONS)
    if shown:
        axis.set_ylim(0, max(1, axis.dataLim.ymax * 1.20))
        axis.legend(loc="upper center", ncols=2, framealpha=1, facecolor="white")
    else:
        axis.text(.5, .5, "No measured 1,000-particle workloads", ha="center", transform=axis.transAxes)
    axis.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))


def save_breakdown(rows: Sequence[GraphRow], path: Path) -> None:
    """Save only the existing-data comparison breakdown at 300 DPI."""
    figure, axis = plt.subplots(figsize=(8, 4.8), layout="constrained")
    plot_breakdown(axis, rows)
    save_chart(
        figure, axis, path, "Comparison breakdown at 1,000 particles",
        "Distribution", "Candidate comparisons (pairs)",
    )


def main() -> None:
    """Generate figures from a saved results CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-csv", type=Path, default=Path("results/baseline_results.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/performance_charts"))
    parser.add_argument("--breakdown-only", action="store_true")
    args = parser.parse_args()
    try:
        if args.breakdown_only:
            rows = read_graph_rows(args.results_csv)
            args.output_dir.mkdir(parents=True, exist_ok=True)
            save_breakdown(rows, args.output_dir / CHART_NAMES[3])
        else:
            generate_charts(args.results_csv, args.output_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
