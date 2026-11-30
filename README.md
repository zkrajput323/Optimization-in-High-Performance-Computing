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
Phase 6 implements cell-based spatial partitioning as the selected HPC
optimization.

## Phase 5 baseline performance measurement

Phase 5 measured the Phase 4 brute-force baseline before Phase 6 added
cell-based spatial partitioning. The commands below demonstrate baseline
benchmarking, profiling, and plotting using small inputs and fresh output
directories. Run them from the project root with the configured virtual
environment.

```powershell
$runRoot = Join-Path $env:TEMP ('hpc-baseline-demo-' + [guid]::NewGuid().ToString('N'))
$baselineDir = Join-Path $runRoot 'baseline'
.\.venv\Scripts\python.exe -m benchmarks.benchmark --algorithm baseline --particle-counts 100 1000 --distributions uniform clustered worst-case --output-dir $baselineDir
.\.venv\Scripts\python.exe -m benchmarks.profiler --algorithm baseline --particle-counts 100 --distributions uniform --output-dir (Join-Path $runRoot 'baseline-profile')

# Generate baseline-only charts from the summary CSV just generated
.\.venv\Scripts\python.exe -m benchmarks.graphs --results-csv (Join-Path $baselineDir 'baseline_results.csv') --output-dir (Join-Path $runRoot 'baseline-charts')

# Run the full test suite
.\.venv\Scripts\python.exe -m pytest -v
```

The historical Phase 5 design used 100, 500, 1,000, 5,000, and 10,000
particles with uniform, clustered, and worst-case distributions for 15
configurations. Those runs used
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

Phase 5 used only the brute-force baseline. Phase 6 registered the optimized
algorithm alongside it. Baseline remains the default, and
`--algorithm optimized` selects the cell-based traversal. The harness checks
common result invariants and delegates workload expectations to the selected
algorithm's validator. Validation and pair fingerprinting run outside
measurement. Cyclic garbage collection follows the worker's interpreter
settings without explicit collections between repetitions.

The test suite includes small resource, measurement-boundary, provenance,
and graph-validation checks. Phase 7 should use the same protocol and GC
policy for both algorithms and collect fresh paired baseline and optimized
measurements if needed for a fair comparison.

## Phase 6 same-cell traversal

The optimized algorithm groups references to the existing particles by
`cell_id` in an occupied-cell dictionary of type
`dict[tuple[int, int], list[Particle]]`. It then visits each unique unordered
pair within each occupied cell. It uses the same geometric helper as the
baseline, including its treatment of touching and extreme numerical values.
This academic model intentionally excludes cross-cell collisions, even
when particles geometrically overlap. A general-purpose physical
simulation would need to consider such interactions.

The baseline visits `n(n−1)/2` candidates. The optimized algorithm visits
`sum(m_c(m_c−1)/2)`, where `m_c` is the occupancy of cell `c`. Every
optimized candidate invokes the geometric check. Cross-cell candidates
visited and skipped are zero. Avoided comparisons are the difference
between the two candidate counts, and the reduction percentage divides
that difference by the baseline count, or reports zero for no pairs.
Candidate reduction alone does not predict execution-time speedup.
Both traversals update local counters and construct the result after
enumeration. This aligns counter bookkeeping. Whole-call timings still
include other differences, including optimized dictionary grouping.

The baseline takes **O(n²)** time and **O(1)** auxiliary space apart from
input and output. With average-case dictionary operations and ordinary
constant-cost particle operations, optimized grouping takes expected
**O(n)** time and **O(n)** extra space. Total expected time is
**O(n + sum(m_c²))**. Both algorithms require **O(k)** space for their
`k` collision pairs. Bounded occupancy can yield near-linear expected
runtime. A fixed number of cells with growing density can still yield
quadratic growth. Uniform input typically spreads occupancy most evenly.
Clustered input concentrates more pairs in a few cells. In the one-cell
worst case all pairs remain eligible, and dictionary overhead can make the
optimized run slower.

```powershell
.\.venv\Scripts\python.exe main.py --algorithm baseline --num-particles 100
.\.venv\Scripts\python.exe main.py --algorithm optimized --num-particles 100 --distribution clustered
.\.venv\Scripts\python.exe main.py --algorithm both --num-particles 100 --distribution worst-case

$smokeRoot = Join-Path $env:TEMP ('hpc-phase6-' + [guid]::NewGuid().ToString('N'))
.\.venv\Scripts\python.exe -m benchmarks.benchmark --algorithm optimized --particle-counts 100 --distributions uniform clustered worst-case --warmup-runs 1 --measured-runs 5 --seed 42 --output-dir (Join-Path $smokeRoot 'optimized')
.\.venv\Scripts\python.exe -m benchmarks.profiler --algorithm optimized --particle-counts 100 --distributions uniform --seed 42 --output-dir (Join-Path $smokeRoot 'optimized-profile')
.\.venv\Scripts\python.exe -m pytest -q
```

Baseline remains the default in all three commands. CLI `both` mode is
for small correctness demonstrations. It shares one input between both
algorithms, compares exact collision-pair sets and workload counters,
and can retain both result sets at once. It exits unsuccessfully on a
mismatch. Dedicated tests check exact pair equality across seeds, sizes,
distributions, shuffled inputs, and numerical edge cases.

Benchmark protocol 2 measures the full optimized call, including
construction of the occupied-cell dictionary on each repetition. The
occupancy validator runs separately, outside timing and memory tracing.
Resource admission adds a conservative 256 bytes per particle for optimized
grouping, alongside the existing input and collision-output estimates.
Optimized files use the `optimized_` prefix, including CSVs, the profile,
and provenance JSON. Benchmark `expected_comparisons` is the all-pairs
reference for both algorithms. `skipped_comparisons` counts only visited
non-distance-checked candidates. Calculate avoided comparisons separately
using baseline candidates minus optimized candidates.

The Phase 6 smoke runs are integration checks. Phase 7 will collect fresh
paired measurements using the same harness, hardware, datasets, garbage
collection policy, and measurement boundaries.

Before official Phase 7 experiments, require a completeness check for the
expected configurations, successful timing and memory statuses, timing
sample counts, matching dataset parameters and collision fingerprints,
and correct workload counters. Check resource failures and incomplete or
interrupted outputs, and require every baseline configuration to have a
matching optimized configuration. A successful process exit code alone
does not establish that the matrix completed.
