Build the public C comparator against the candidate wheel's installed native
libraries, so its compiler options, miniexpr, codecs and JIT match Python:

```sh
conda run -n blosc2 cmake -S bench/compute-migration -B /tmp/compute-comparator \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/absolute/candidate-package/blosc2
conda run -n blosc2 cmake --build /tmp/compute-comparator --parallel 8
conda run -n blosc2 python -S bench/compute-migration/reduction.py \
  --package /absolute/candidate-package --operation var --dtype mixed \
  --items 8000000 --workers 12 --storage compressed --jit \
  --direct-c /tmp/compute-comparator/compute-reduction > /tmp/candidate-var.json
```

Run the same Python command against the baseline wheel without `--direct-c`.
`--dependency-path` adds dependency installations when `-S` excludes editable
dependency hooks. Both package and extension imports must resolve inside the
selected package. Leave out `--jit` to measure default public dispatch. The
default C comparator uses the matching interpreter policy in that case.

The driver checks result dtype and values, separates cold preparation from warm
samples, records native execution reports, the extension hash and process peak
RSS, and supplies identical raw input buffers to the C process. Both paths use
the typed `x + y` map and whole-domain reducer. Python returns a fresh scalar
array; the C client supplies its required eight-byte scalar destination. The
native comparator calls the public graph API used by Python's typed lowering.

Cover sizes 100K, 1M, 8M and 100M; int32, mixed int32/uint32 and float64; one
worker and the host allowance; resident and compressed inputs; and all six
listed reducers. `--random` selects less compressible fixed-seed inputs.
`--chunk` and `--block` select a second storage layout. Compressed inputs use
BloscLZ level 5 with SHUFFLE then BYTEDELTA. Input generation, compression and
reference evaluation stay outside measured intervals.

These commands produce observations. Independent A/A calibration, interleaved
process blocks and confidence bounds are still required by the migration plan;
a single invocation cannot establish the 5% acceptance gate. Do not run these
measurements alongside builds or tests. Keep all generated results outside the
repository.

Run the established six guards locally with `bench/qualification/compute_guards.py`
and `--migration`. Pass a JSON file mapping `baseline` and `candidate` to the
Python executables for the two installed wheels, followed by a temporary output
path. On Linux arm64 in Lima, run both executables in the same guest. Run
`--sample --new-kernels` in the candidate environment to measure saturating
means and mapped exponentials separately.

Use `--array-specialized` with the same paired runner for the mixed slice,
persistent row argsort, binary16 diagonal, integer matmul, seeded uniform
draw, compressed group size, and borrowed Menudet map. Compare with
`b55d5736` to isolate the changes after milestones 1–3. The row sort and
group cases also measure the cost of bounded storage execution.

Use `--selected-specialized` to qualify wide mixed slices, selected means,
small persistent row ordering and grouped counts, and the native uniform,
integer and normal draws. Compare with `8c917ba5` for the scoped migration
deliverables, and with `b55d5736` for the earlier ordering and grouping gates.
Run baseline against itself first to check local variability.
The `--ordering-groups` subset permits the historical comparison without
timing the old compatibility reducer's incorrect reverse-slice means.

Use `--selection-only` against `e114ded1` for the historical two-input selection
gate. `selection.py` reports warm public-call latency, native resource counters
and whole-process peak RSS. The RSS includes imports, inputs and allocator
caches. It is not a measurement of executor scratch alone.
Build `selection.c` with the installed C headers/library and run it with the
same worker allowance and block extent reported by `selection.py`, for example
`./selection 12 8192`.
It checks exact selected values and decode counts, and measures the public C
call including destination creation. Use `/usr/bin/time -v` on Linux or
`/usr/bin/time -l` on macOS to capture its process peak RSS. Keep the output in
temporary storage. Run all measurements without simultaneous builds or tests.
The public/C resource scripts both request interpreter execution. The paired
historical guard retains ordinary default dispatch.

`--sample --reader-contracts` measures the selected-reader additions with
strided NumPy destinations. The masked partial-row mean raised a shape error
in `2259380d`, and reverse masked means could return zeros. Validate against
NumPy and report candidate latency for these cases without a speedup over an
incorrect or failing baseline.
`--selected-moments` selects the two positive-stride variance/std destination
cases for paired comparisons against `2259380d`.
`--grouped-numeric` measures uint16/float64 compressed sum/mean with independent
grids and nullable values against the same checkpoint.
`--multidimensional-random` compares six seeded constructors on a 1024×1027
array, with 128×131 chunks and 16×33 blocks, against `2259380d`. Both arms use
eight workers. Unit-uniform random uses clevel zero; the distributions use
Zstd level 1 with shuffle. Exact references include partial edge chunks.

The paired harness now has a `compute-reductions` profile with the 36 combinations
of reducer, dtype and storage. Use `bench/qualification/menudet.py` with the two
exact build manifests and separate installed environments; select `--size` and
`--threads` per run. It preserves interleaved process blocks, isolated compiler
caches and the existing confidence interval reporting. The profile requests JIT
for throughput comparisons; the standalone driver also records default dispatch.
`bench/qualification/calibrate.py --profile compute-reductions --control aa`
supports independent baseline A/A sweeps. Execution diagnostics record the number
of observed requests so a last-stage report cannot conceal Python decomposition.
The profile remains uncalibrated until its runner evidence passes review.
