# HPC Optimization Project

Academic Python project titled **Optimizing Particle Collision Detection Using
Cell-Based Spatial Partitioning in Python**.

## Open in IntelliJ IDEA
1. Extract the ZIP file.
2. Open the extracted hpc-optimization-project folder in IntelliJ IDEA.
3. Ensure Python support is installed and enabled.
4. Configure a Python 3.12 (or compatible Python 3.11+) interpreter using a local virtual environment (.venv).

## Windows terminal setup (PowerShell)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe -m pytest -v
```

If Python 3.12 is unavailable, select an installed compatible Python version.

## Run the baseline

```powershell
.\.venv\Scripts\python.exe main.py --num-particles 100
.\.venv\Scripts\python.exe main.py --num-particles 1000
.\.venv\Scripts\python.exe main.py --num-particles 100 --width 80 --height 60 --cell-size 8 --radius 0.5 --seed 42 --distribution clustered
.\.venv\Scripts\python.exe -m pytest -v
```

Defaults are 1,000 particles in a 100.0 by 100.0 domain, with a cell size of
10.0, a particle radius of 0.5, and a random seed of 42. The default
`uniform` distribution samples the entire domain. The `clustered` distribution
samples up to four cells near the origin, and `worst-case` puts all particles
in the origin cell. The seed makes each dataset reproducible for its settings.
The generator and CLI share the default values defined in
`src/data_generator.py`.

## Numerical model

The brute-force baseline examines every unique particle pair, for exactly
`n(n-1)/2` candidate comparisons. Only same-cell pairs incur a distance
calculation. It compares center distance from `math.hypot` with the sum of
the radii. If an intermediate result is non-finite or the rounded values
tie, it recomputes the comparison using exact fractions of the original
binary floating-point values. This avoids false positives from overflow and
underflow in the original squared-distance formula. Exact touching counts as
a collision, and each pair is stored once with its IDs in ascending order.

The geometry helper accepts finite floating-point coordinates and finite
positive radii. The generator takes finite positive width, height, cell size,
and radius, and requires the dimension-to-cell-size quotient to remain
finite. Particle count is a nonnegative integer and the seed is an integer.
Float conversion and coordinate generation still round values. Very close
comparisons with unequal rounded results can be affected by that rounding.

Generated coordinates stay in `[0, width) × [0, height)`. Cell boundaries
use the shortest round-trip decimal spellings of the coordinate and cell
size as exact numbers. Each axis uses half-open intervals
`[i * cell_size, (i + 1) * cell_size)`. With size `0.1`, coordinate `1.0`
belongs to cell 10, and the representable float immediately below `1.0`
belongs to cell 9. Fraction arithmetic adds work during generation and
preserves these boundaries without an epsilon adjustment.
Partial edge cells are clipped to the simulation domain.

## Baseline contract and complexity

Callers must supply unique particle IDs, valid integer cell coordinates,
finite coordinates, and finite positive radii. Each particle's assigned cell
must agree with the simulation configuration. The baseline assumes these
preconditions, and violating them may produce invalid results.

The traversal takes **O(n²)** time and **O(1)** auxiliary space, excluding the
input and the collision result. The result requires **O(k)** space for
`k` detected pairs, with **O(n²)** storage in the worst case.
The same-cell rule is a simplification for this academic prototype. It
excludes geometrically overlapping particles across cell boundaries, so the
collision counts describe this model only.

The numerical and boundary corrections preserve the brute-force traversal.
Cell-based spatial partitioning is the planned HPC optimization.

## Phase 5 baseline performance measurement

Phase 5 measures the Phase 4 brute-force baseline before applying cell-based
spatial partitioning. Run commands from the project root with the configured
virtual environment.

```powershell
# Smoke test with 20 particles per distribution
.\.venv\Scripts\python.exe -m benchmarks.benchmark --smoke --output-dir results/smoke

# Full matrix, with separate timing and traced-memory workers
.\.venv\Scripts\python.exe -m benchmarks.benchmark --output-dir results --timeout-seconds 300 --memory-limit-mib 10240

# One distribution across all particle counts
.\.venv\Scripts\python.exe -m benchmarks.benchmark --distributions clustered --output-dir results/clustered

# One particle count across all distributions
.\.venv\Scripts\python.exe -m benchmarks.benchmark --particle-counts 1000 --output-dir results/n1000

# Three representative CPU profiles
.\.venv\Scripts\python.exe -m benchmarks.profiler --output-dir results --timeout-seconds 300 --memory-limit-mib 10240

# Generate five PNG charts from the exported summary CSV
.\.venv\Scripts\python.exe -m benchmarks.graphs --results-csv results/baseline_results.csv --output-dir results/performance_charts

# Run the full test suite
.\.venv\Scripts\python.exe -m pytest -v
```

The full design uses 100, 500, 1,000, 5,000, and 10,000 particles with uniform,
clustered, and worst-case distributions for 15 configurations. All runs use
a 100.0 by 100.0 domain, cell size 10.0, radius 0.5, and seed 42. Increasing
particle count in this fixed grid increases density. The experiment gives no
basis to assume linear scaling for the future optimized algorithm under
these conditions.

Use `--help` for experiment overrides, including dimensions, cell size,
radius, seed, warm-ups, repetitions, output directory, and resource limits.
Use a new output directory when repeating experiments to preserve existing
files. See [the results guide](results/README.md) for the CSV schema,
validation, units, resource safeguards, and measurement limitations.

The published Phase 5 files are the historical empirical baseline. Future
runs identify the benchmark protocol, harness and algorithm source hashes,
dependency versions, and worker resource and garbage collection settings.
The OS enforces the worker process-memory cap. The available-memory reserve
is a launch-time check and can change as other processes allocate memory.

The harness checks common result invariants and delegates candidate and
distance-check expectations to the selected algorithm's validator. Only
the brute-force baseline is registered. Validation and pair fingerprinting
run outside measurement. Cyclic garbage collection uses the worker's
interpreter settings without explicit collections between repetitions.

The test suite includes small resource, measurement-boundary, provenance,
and graph-validation checks. Phase 7 should use the same protocol and GC
policy for both algorithms and collect fresh paired baseline and optimized
measurements if needed for a fair comparison.
