"""Render Phase 7 comparison charts from the validated summary CSV."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

DISTRIBUTIONS = ("uniform", "clustered", "worst-case")
ALGORITHMS = ("baseline", "optimized")
STYLES = (("#0072B2", "o", "-"), ("#D55E00", "s", "--"))


def render(output):
    """Write four figures without replacing any prior charts."""
    state = json.loads((output / "run.json").read_text(encoding="utf-8"))
    if state["status"] != "complete":
        raise ValueError("Phase 7 needs complete, validated paired results")
    with (output / "comparison.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    keys = [(row["distribution"], int(row["num_particles"])) for row in rows]
    if len(rows) != 9 or set(keys) != {(d, n) for d in DISTRIBUTIONS for n in (100, 1000, 5000)}:
        raise ValueError("Incomplete or duplicate paired rows")
    figures = (
        ("execution_time", "Median execution time", "Seconds (log scale)", "median_time_seconds", True),
        ("speedup", "Median speedup", "Baseline / optimized (×)", "speedup", False),
        ("candidate_comparisons", "Candidate comparisons", "Pairs (log scale)", "candidates", True),
        ("memory_usage", "Peak traced Python allocations", "KiB (log scale)", "peak_memory_bytes", True),
    )
    if any((output / f"{name}.png").exists() for name, *_ in figures):
        raise FileExistsError("Phase 7 charts already exist")
    for name, title, ylabel, metric, logarithmic in figures:
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.7), sharey=True, layout="constrained")
        try:
            fig.suptitle(title)
            for axis, distribution in zip(axes, DISTRIBUTIONS):
                selected = sorted((r for r in rows if r["distribution"] == distribution),
                                  key=lambda r: int(r["num_particles"]))
                sizes = [int(r["num_particles"]) for r in selected]
                axis.set(title=distribution.title(), xlabel="Particles", xscale="log")
                axis.set_xticks(sizes, [f"{size:,}" for size in sizes])
                axis.grid(axis="y", alpha=.25)
                if logarithmic:
                    axis.set_yscale("log")
                    axis.yaxis.set_major_formatter(ScalarFormatter())
                if name == "speedup":
                    axis.axhline(1, color="#777777", linestyle=":", label="Parity")
                    axis.plot(sizes, [float(r[metric]) for r in selected], "D-", color="#0072B2", label="Speedup")
                else:
                    scale = 1024 if metric == "peak_memory_bytes" else 1
                    for algorithm, (color, marker, line) in zip(ALGORITHMS, STYLES):
                        axis.plot(sizes, [float(r[f"{algorithm}_{metric}"]) / scale for r in selected],
                                  label=algorithm.title(), color=color, marker=marker, linestyle=line)
            axes[0].set_ylabel(ylabel)
            axes[0].legend(frameon=False)
            with (output / f"{name}.png").open("xb") as stream:
                fig.savefig(stream, format="png", dpi=300, facecolor="white")
        finally:
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/phase7"))
    render(parser.parse_args().output)


if __name__ == "__main__":
    main()
