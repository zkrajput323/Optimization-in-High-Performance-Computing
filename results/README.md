# Phase 5 baseline performance results

These files establish a performance reference for the Phase 4 brute-force
algorithm before cell-based spatial partitioning. See the root README for
commands and configuration overrides.

The published CSVs, profiling report, and environment metadata are the
historical Phase 5 record. The fields described below for future runs were
added after those experiments. The pre-correction checksum manifest and the
original comparison breakdown chart are in `archive/`. Only the breakdown
chart's presentation was updated, using the historical 1,000-particle rows.

## Experimental design

Five sizes (100, 500, 1,000, 5,000, and 10,000) are crossed with uniform,
clustered, and worst-case distributions. All 15 configurations use width
100.0, height 100.0, cell size 10.0, radius 0.5, and seed 42. The fixed-grid
design increases density with particle count. A local seeded generator gives
repeatable datasets for the same settings and interpreter. Timing and memory
workers independently generate those same datasets.

Each timing worker generates its dataset, executes one untimed warm-up, then
uses `perf_counter_ns()` to time five calls in seconds. Timing includes the
whole algorithm and result construction. Dataset generation, result
validation, exports, and charts are outside the timed section. The worker
releases each result before another call. Outside the timer, it checks the
input and compares counters and SHA-256 fingerprints of sorted collision
pairs across calls. It checks candidates against the exact theoretical value
`n(n-1)/2`. The primary measure is the median. The reported standard
deviation is the sample standard deviation, which requires two samples.

The harness now separates common result validation from algorithm-specific
workload checks. It validates nonnegative counters, their relationships,
and ascending, distinct IDs drawn from the input. The baseline validator
additionally requires `n(n-1)/2` candidates and independently checks distance
counts against the number of same-cell pairs derived from occupancy. Phase 6
should compare exact baseline and optimized pair sets on deterministic
fixtures. Matching digests are strong practical evidence of repeatability.
Hash collisions remain theoretically possible, and a digest does not
independently establish geometric correctness.

Cyclic garbage collection follows interpreter settings. The harness makes
no explicit collections between repetitions. GC can contribute to the timed
call. Validation and fingerprint sorting are outside timing and tracing,
but can influence allocator, cache, and GC state before the next call.
The harness now records the effective worker GC state and thresholds. The
original environment file does not independently establish that state.

A separate worker starts `tracemalloc` after creating the input and stops it
after recording current and peak traced allocation while the result is live.
It validates the result outside tracing. MiB uses 1,048,576 bytes. This
measures Python allocations recorded during the call. It excludes the
preexisting input, interpreter footprint, and untraced process memory.

CPU profiling uses one instrumented call per default case, excluding dataset
generation. The cases are uniform 5,000, clustered 5,000, and worst-case
1,000. The top-20 lists show call counts, `tottime` (own execution time
excluding subcalls), and `cumtime` (time including subcalls), in seconds.
Profiling overhead affects these numbers. Compare uninstrumented wall
timings using the benchmark CSV.

## Files and units

| File | Contents |
|---|---|
| `baseline_results.csv` | Configuration, requested warm-ups and repetitions, timing statistics in seconds, pair counts, current and peak traced bytes, peak MiB, and worker statuses |
| `baseline_raw_timings.csv` | Individual validated samples in seconds, indexed from repetition 1 within each configuration |
| `baseline_profile.txt` | Call counts, measured profiler totals, and the two sorted rankings per case |
| `environment.json` | Software and hardware metadata, Git base commit and clean/dirty state, settings, and resource limits |
| `profiler_environment.json` | Future profiling-run provenance, written beside the new profile report |
| `performance_charts/` | Five 300-DPI PNGs built from the summary CSV |

`candidate_comparisons` is the observed count. `expected_comparisons` is
the theoretical count. `distance_checks` counts same-cell pairs.
`skipped_comparisons` subtracts distance checks from candidates.
`skipped_comparison_percentage` divides skipped pairs by candidates and
multiplies by 100, with zero for a zero-pair run. This percentage describes
potentially avoidable comparisons. It does not quantify a speedup.

Unavailable measurements are blank. A failed or timed-out timing worker can
leave validated samples in the raw CSV without providing summary statistics
for the incomplete run. The summary and raw CSV are checkpointed after each
configuration in the corresponding measurement stage. Benchmark, profile,
and chart commands protect existing output. The scalability chart anchors
the theoretical quadratic curve to the measured uniform 1,000-particle
median when available. The curve illustrates expected growth and is
distinct from the empirical timing series.

Future environment records include a protocol version, full Git commit,
clean/dirty status, project-relative SHA-256 source hashes, Python and
dependency versions, and the experiment configurations. Each worker entry
records the configured and target process caps, the applied cap when the
worker acknowledged it, launch-time available memory, the GC configuration,
and the result digest when available. Unknown fields are null. The original
environment record retains its original fields.

The graph importer checks headers, numeric values, distributions, duplicate
configurations, and conflicting baseline candidate counts. Failed or
unavailable measurements appear as gaps. The `--breakdown-only` option
writes a single chart to a fresh location without replacing existing files.

## Resource limits and interpretation

The parent runs one worker at a time. Four safeguards apply:

- **OS process cap.** The configured default is 10,240 MiB. Windows uses
  a job-object limit on committed process memory. Supported POSIX systems
  use an address-space limit. Allocation failure can appear as
  `MemoryError` or abnormal worker termination.
- **Launch-time admission.** The parent samples available physical memory
  immediately before launching a worker and reduces the target process cap
  to leave a 2,048 MiB reserve when that reading is available. Available
  memory can change after the sample. This is not a continuously enforced
  reserve. If the reading is unavailable, the configured process cap is
  still requested and future provenance records that the reserve calculation
  was unavailable.
- **Conservative estimate.** Workers screen allocations using 128 MiB for
  process overhead, 1,024 bytes per particle, and 192 bytes per possible
  same-cell result pair. This estimate treats all same-cell candidates as
  possible collisions. It is an admission check.
- **Wall timeout.** The default is 300 seconds per direct child and covers
  setup, measurement, and validation. Process creation may delay observing
  the timeout. The current worker spawns no children. Future process-tree
  execution would require additional cleanup safeguards.

Runs that cannot be contained or exceed a limit report their status and
reason. No dataset sizes are reduced. Integration tests exercise real
direct-child timeouts, Windows cap queries where supported, resource
admission, and partial timing recovery without memory stress.

Wall times include ordinary scheduler and CPU effects. A single seed, fixed
configuration order, one host, and five repetitions per case limit
generalization. Tracing and profiling are separate because their overhead
changes execution time. Collision-set capacity and allocator behavior can
produce step changes in traced memory. The same-cell collision model
deliberately excludes geometrical overlaps across cell boundaries. Any
benefit from skipping cross-cell candidates remains a hypothesis until the
optimized algorithm is measured.

Phase 7 should compare both algorithms under the same measurement and GC
protocol, with matched datasets and recorded source provenance. Collect
fresh paired baseline and optimized measurements if needed for fairness.
The added validation runs outside timing but may change the state of later
repetitions, so retain the historical measurements as their own run.
