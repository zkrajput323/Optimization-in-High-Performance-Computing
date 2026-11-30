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
