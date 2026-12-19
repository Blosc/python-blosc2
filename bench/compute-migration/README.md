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
BloscLZ level 5 with SHUFFLE then BYTEDELTA. Both clients set the BYTEDELTA
width from the input dtype and compare the compressed size of each input.
Input generation, compression and reference evaluation stay outside measured
intervals.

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

Use `--reductions` with the paired runner to check vectorized variance and
standard deviation, plus sum, extrema and mean. It runs one worker on
resident inputs and up to 12 on irregular compressed grids. Run the
baseline against itself first to check local variability.

For the historical integer checks, use `--integer-throughput` with
`c3bc165b` and the candidate. It measures 8M-element extrema and a
100M-element mixed sum with one and twelve workers. Run `--integer-moments`
against the guarded Python prototype for the two 8M-element variance and
standard deviation cases. The unmodified historical wheel cannot execute
these moments with twelve workers. Record the prototype diff and its
checksum if reconstructing it. Use the same filter and grid in both arms.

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

Use `--cutover` for strided broadcasting, masked extrema, a permutation and
diagonal, mixed and complex products, a multi-axis contraction, text grouping
and Poisson sampling. Each case checks its reference result before timing.
The paired driver records the upper 95% bound for both the median time
ratio and the paired latency difference. For calls below 1 ms the budget
is 25 µs, otherwise 5%. Qualify each case against its own baseline control.
On Unix the CMake build above also produces `compute-selection` and
`compute-linalg_views` for direct C measurements.

Use `--selection-only` against `e114ded1` for the historical two-input selection
gate. `selection.py` reports cold and warm latency, native resource counters
and whole-process peak RSS. The RSS includes imports, inputs and allocator
caches. It is not a measurement of executor scratch alone.
Build `selection.c` with the installed C headers/library and run it with the
same worker allowance and block extent reported by `selection.py`, for example
`./compute-selection 12 8192`.
It checks selected values and decode counts and includes destination creation
in the timing. Check that `input_cbytes` matches between clients. The C
client reports `peak_rss` in the units of `getrusage` (bytes on macOS,
KiB on Linux). Keep the output in temporary storage and run measurements
without simultaneous builds or tests.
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

The experimental `pcg64-aligned-prefilter.patch` applies to C-Blosc2
`77e7cd394a004ecb594780f776bf9b0be0b94824`. Apply it in a separate native source
copy and rebuild an isolated Python package with that source override:

```sh
patch -d /absolute/experimental-c-blosc2 -p1 < bench/compute-migration/pcg64-aligned-prefilter.patch
conda run -n blosc2 cmake --build /absolute/experimental-build --parallel 8
```

The build must already use `FETCHCONTENT_SOURCE_DIR_BLOSC2` pointing at that
experimental copy. Refresh the rebuilt extension in the isolated package and
verify both `blosc2.__file__` and `blosc2.blosc2_ext.__file__` select that package.
Keep a second package built without the patch, using the same compiler
settings. Supply their Python wrappers as `baseline` and
`candidate` in the paired runner's environment JSON, and select
`--aligned-random`. Run the baseline against itself first.

This prototype reuses PCG64 skip-ahead and the full-write compression prefilter.
Each block row starts at its logical row-major stream offset and writes directly
into the block buffer. Admission requires 2-D `random()` float32/64 arrays,
full chunks, blocks dividing both chunk dimensions, compatible compression
settings and multiple workers. Other requests retain the existing writer.
The two chunk buffers together stay within 64 MiB. This patch is retained to
reproduce the earlier aligned 2-D comparison.

The profile checks exact NumPy child-stream parity before timing, including
odd float32 offsets with `(9, 15)` chunks and `(3, 5)` blocks. Timed constructors
include seed derivation, allocation, generation, compression and storage, plus
the current writer's packing pass.
They use eight workers, fixed seeds and shuffle. The uncompressed cases use
clevel zero; the compressed case uses LZ4 level one. Main arrays have shape
`(2048, 4096)`; the one-chunk case has shape `(1024, 1024)`. Both dtypes use the
same element grids, so float64 chunks and blocks occupy twice as many bytes.

Local paired observations against the current chunk-parallel writer are below.
Speedups are the reciprocal of the median paired candidate/baseline latency
ratio, with 32 randomized process pairs and nine warm batches per observation.

| Profile | macOS float32 | macOS float64 | Linux arm64 float32 | Linux arm64 float64 |
|---|---:|---:|---:|---:|
| Wide blocks | 1.21× | 1.32× | 1.42× | 1.55× |
| Narrow blocks | 1.17× | 1.36× | 1.32× | 1.45× |
| Large chunks | 1.89× | 2.11× | 2.31× | 2.36× |
| One chunk | 2.23× | 2.92× | 4.49× | 4.16× |
| LZ4 level one | 1.19× | 1.22× | 1.14× | 1.14× |

Wide and narrow blocks share `(256, 1024)` chunks, with `(8, 1024)` and
`(64, 128)` blocks, respectively. Large chunks and one-chunk arrays use
`(1024, 1024)` chunks and `(64, 128)` blocks. The LZ4 case uses the wide grid.
Every other row uses clevel zero.

All paired candidate upper latency bounds favor the prototype. Linux's
32-pair A/A calibration passes every case. After 64 macOS calibration pairs,
the narrow-block float64 case remains just outside the 5% noise budget
(upper ratio 1.0535); other macOS calibration cases pass. These are exploratory
results, not completed production qualification. The strongest gains occur
when chunk-level parallelism is limited. Larger current chunks can also reduce
the number of generation workers admitted by the shared scratch budget.

The 89 existing macOS random tests pass, as do 24 additional persistent aligned
draws covering float32/64, one/eight workers, repeated calls and Zstd levels
zero, one and five. Both OS benchmark profiles check exact seeded values on
all layouts. Padding, further dimensions and other distributions were not
added to the experimental prefilter. Raw results and build artifacts remain
outside the repository.

The N-D follow-up is C-Blosc2 revision
`e765d6963dbffac7027ee39c4a6218615bf92237`, now pinned by the regular bundled
build. It includes the native implementation, public C contract documentation
and installed-client tests. PCG64 API version 2 identifies N-D prefilter support;
`random()` already delegates multidimensional requests to C-Blosc2.

The new mapping handles up to sixteen dimensions, blocks that do not divide
chunks, partial edge chunks and wholly padded blocks. Each chunk computes its
valid extents and logical strides once. Block rows use those strides for
skip-ahead; padding is zero-filled without consuming draws. The 1-D fast path
and unsupported-configuration fallbacks remain in place. Padding extends the
same row traversal without adding a buffer. Native tests compare chunk-local
values with independent 1-D streams and inspect raw padding bytes, including
16-D layouts, one/four workers, float32/64 and clevel zero/five. Two representative
Python binding tests additionally check persistent 2-D/3-D/4-D draws, exact
NumPy child streams and repeated generator calls.

Use `--nd-random-prefilter` for comparisons with the ordinary buffered N-D
writer. It uses eight workers, clevel zero and these element grids for both
float32 and float64:

| Profile | Shape | Chunks | Blocks |
|---|---|---|---|
| Aligned 2-D | `(2048, 4096)` | `(256, 1024)` | `(8, 1024)` |
| Padded 2-D | `(2049, 4099)` | `(256, 1024)` | `(31, 257)` |
| Aligned 3-D | `(64, 256, 512)` | `(8, 128, 256)` | `(2, 16, 256)` |
| Padded 3-D | `(65, 257, 513)` | `(8, 128, 256)` | `(3, 17, 129)` |
| Aligned 4-D | `(8, 32, 64, 256)` | `(2, 16, 32, 128)` | `(1, 4, 8, 128)` |
| Padded 4-D | `(9, 33, 65, 257)` | `(2, 16, 32, 128)` | `(1, 5, 7, 65)` |

Padded profiles deliberately combine partial edge chunks with block padding;
the 4-D profile also stresses short row segments and substantial storage
padding. Timings compare identical layouts within each profile. The profiles
are not equal-sized experiments for isolating the cost of padding alone.
Run the same `--aligned-random` profile with the original 2-D prefilter as
baseline and the pinned N-D revision as candidate to measure the cost of generalizing
the previously supported 2-D cases directly.

The generalized prefilter's local paired speedups over the ordinary buffered
writer are below, using the same 32-pair, nine-warm-batch method:

| Profile | macOS float32 | macOS float64 | Linux arm64 float32 | Linux arm64 float64 |
|---|---:|---:|---:|---:|
| Aligned 2-D | 1.19× | 1.29× | 1.46× | 1.61× |
| Padded 2-D | 1.14× | 1.12× | 1.31× | 1.30× |
| Aligned 3-D | 1.25× | 1.36× | 1.36× | 1.51× |
| Padded 3-D | 1.25× | 1.12× | 1.49× | 1.31× |
| Aligned 4-D | 1.17× | 1.27× | 1.11× | 1.18× |
| Padded 4-D | 1.17× | 1.14× | 1.19× | 1.16× |

All candidate upper latency bounds favor the new prefilter over the buffered
writer. Linux A/A calibration passes all twelve cases. Five macOS calibration
cases exceed the 5% noise budget, with a largest upper ratio of 1.0936, so these
remain exploratory observations rather than completed release qualification.

Against the earlier aligned 2-D prefilter, Linux median speedups range from
0.99× to 1.04×, with all upper latency bounds below 1.014. MacOS qualification
against that prototype remains open: a wide-block float64 slowdown in the first
comparison did not reproduce, while the float64 single-chunk case still has
an upper latency ratio of 1.0748 in a focused rerun. Its A/A control is also
noisy. `--prefilter-2d-regressions` reproduces those two focused cases. All paired
process blocks are retained, including the first comparison. The 91 macOS random
tests and standalone native
clients on both OSs pass with the final source; native coverage includes
16-D layouts and verifies raw zero padding.

The ordinary buffered writer already supports N-D arrays; only the earlier
prefilter prototype was restricted to 2-D. Eligible N-D prefilters are now the
default native route in the bundled build. This does not add prefilters for
normal or integer distributions. Windows was not requalified. Integrated
wheel and local Pyodide checks are recorded in the
[migration ledger](../../plans/compute-operation-ledger.md#n-d-pcg64-prefilters-enabled).
Raw observations and test/build logs stay in temporary storage.


### Float32/64 matrix products

`linalg.py` measures public matmul latency, including allocation and compressed
output writes. It supports `gemm`, `gemm-independent`, `gemm-resident`, `gemv`
and `vecmat`, with `--dtype float32|float64`, `--threads`, `--repeat`, and
`--data normal|quantized`. For example:

```sh
conda run -n blosc2 python bench/compute-migration/linalg.py --case gemv --dtype float64 --threads 8
```

GEMM uses 1024-square operands, 256-square output chunks and 64-square blocks.
The independent-grid case uses left chunks `(192, 256)` and right chunks
`(128, 224)`; the aligned case uses 256-square input chunks. GEMV uses a
`(4096, 2048)` matrix and a 2048-vector; vecmat uses the transposed geometry.
Matrix chunks are 512-square with 128-square blocks. Vector chunks/blocks are
512/128 and output chunks/blocks are `(512, 1)/(128, 1)` or their transpose.
The default data is seeded normal draws, codec LZ4 level 1 with shuffle.
Run baseline and candidate in separate packages/processes, randomize arm order,
and retain raw JSON outside the repository. The native execution report is
included when available. Timings do not include initial input compression or
result retrieval; correctness is checked after warmup.

### Strided and batched floating products

`linalg_views.py` covers both precisions and one/eight workers: ordinary and
independent-grid GEMM, transposed/gapped resident GEMM, broadcast batches, both
GEMV directions, reversed resident GEMV, scalar/grouped/stored vector dots,
transposed compressed rank-2 contraction, small calls and persistent output.
Inputs are seeded normal draws; storage uses LZ4 level 1, shuffle and auto
split. Each observation includes public allocation and writes, after three
warmups. Input preparation, correctness checks and result retrieval are outside
warm timings.
`cold_ns` records the first public call, excluding input preparation/imports.

Use matched isolated installations with the same NumPy/provider, compiler and
CPU allocation. The sampler requires NumPy 2 and `threadpoolctl`. The comparator
starts a separate process for each allowance, setting OpenBLAS/MKL/BLIS/OpenMP
and Accelerate limits before importing NumPy. Accelerate additionally uses its
thread-local single-thread mode for one-worker calls. Reference kernels run
with one thread and restore the measured allowance before warm timing.
Commands accept a script argument; a Python executable from
each environment is sufficient. First calibrate baseline against itself, then
compare candidate against baseline:

```sh
python bench/compute-migration/linalg_views.py \
  --compare /baseline/bin/python /baseline/bin/python --output /tmp/linalg-aa.json
python bench/compute-migration/linalg_views.py \
  --compare /baseline/bin/python /candidate/bin/python --output /tmp/linalg-ab.json
```

The comparator balances arm order in 32 randomized process pairs per
allowance. Each arm collects nine warm batches per observation by default
(`--repeat` controls that count). It bootstraps paired median latency ratios and differences. The
predeclared budget is 5% for baseline medians of at least 1 ms, and 25 us for
shorter calls. A candidate result only closes a gate when its A/A control also
passes. Keep noisy controls and failed attempts in the external raw archive;
use a quiet runner or more pairs for unresolved cases. A shared CI timing is
not a performance gate.

For matching standalone C requests, export fixtures outside the repository:

```sh
export OPENBLAS_NUM_THREADS=8 VECLIB_MAXIMUM_THREADS=8
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 BLIS_NUM_THREADS=8
python bench/compute-migration/linalg_views.py \
  --sample --threads 8 --export /tmp/linalg-views
cc -O2 -I/path/to/blosc2/include bench/compute-migration/linalg_views.c \
  -L/path/to/blosc2/lib -lblosc2 -Wl,-rpath,/path/to/blosc2/lib -lm -o /tmp/linalg-direct
/tmp/linalg-direct /tmp/linalg-views/gemv-float64-8 8 9
python bench/compute-migration/linalg_views.py \
  --resource-fixture /tmp/linalg-views/gemv-float64-8
```

The trusted local little-endian fixture format preserves exact owning bytes,
allocation extents, offsets, byte strides, natural shapes, grids and expected
results. Both replayers construct the same input storage and use the same
codec, shuffle, auto-split, grid and thread settings. The C layout context is
prepared once; both allocate a fresh output per request and keep the previous
output alive until its replacement is ready. Numerical checks run outside
warm timings. Add `persistent` as the C client's final argument for a persistent
fixture. On Linux set
`B2ND_BENCH_BLAS` to the exact LP64 provider path used by Python. The C executable
has no Python or numerical callbacks. Set the same provider limits before
launching each replayer (including the baseline public installation); use a
single allowance per replay process. Reports include workers, effective BLAS
threads, isolation, tasks, calls, decodes, gathers and scratch. A NumPy-returning
public call preserves its return type and therefore has no attached report.

Both replayers record cold/warm latency and whole-process peak RSS (`ru_maxrss`:
bytes on macOS, KiB on Linux). Run a single fixture per process and normalize
units before comparing. RSS includes runtime imports, input construction,
codec internals and expected output, so it is distinct from executor-accounted
scratch. Do not compare the full multi-case sampler's process peak with one
C fixture. The installed-header and old-header clients additionally verify
that the additive view API preserves the original public ABI.

Recorded matched results and open performance gates are in the
[operation ledger](../../plans/compute-operation-ledger.md#strided-and-batched-float3264-linalg-batch).

### NumPy GEMM/GEMV reference

`linalg_numpy.py` compares float32/64 with one/eight workers. Select NumPy and
C-Blosc2 builds that use matching BLAS providers. On macOS, the native executor
uses Accelerate; the matched reference uses an isolated official NumPy 2.5.4
macOS 14 arm64 wheel linked to Accelerate. The shared conda NumPy here uses
OpenBLAS and is retained for the separate cross-provider observations. Linux
uses the same conda-forge OpenBLAS library for NumPy and C-Blosc2. The runner
records NumPy build metadata and checks the reported backend family. GEMM is 1024²; GEMV is
4096 × 2048. Resident inputs are contiguous or transposed, with a fresh
C-contiguous resident output. The installed C view executor is compared with
`numpy.matmul(order="C")`. Compatible resident GEMM/GEMV inputs are read
directly by BLAS. The direct GEMV path omits operand panel buffers; transposed/padded matrices and aligned
broadcast batches are supported with contiguous vectors.

For contiguous compressed inputs and output, compare public `blosc2.matmul`
and the installed C client against `blosc2.asarray(numpy.matmul(a[()], b[()]))`.
Every arm uses identical seeded input bytes, grids, LZ4 level 1, shuffle and
auto split. Input preparation is excluded. Decompression, multiplication,
allocation and output compression/publication are included. NumPy's compressed
reference performs these stages sequentially within the same thread allowance.

Build `linalg_views.c` against the matching installed library as above, then:

```sh
python bench/compute-migration/linalg_numpy.py \
  --directory /tmp/numpy-linalg --export
python bench/compute-migration/linalg_numpy.py \
  --directory /tmp/numpy-linalg --compare --control \
  --python /candidate/bin/python --output /tmp/numpy-aa.json
python bench/compute-migration/linalg_numpy.py \
  --directory /tmp/numpy-linalg --compare \
  --python /candidate/bin/python --direct-c /tmp/linalg-direct \
  --output /tmp/numpy-comparison.json
```

On Linux add `--provider /absolute/path/to/libopenblasp-rVERSION.so`, using the
exact LP64 provider reported by NumPy. Commands supplied with `--python` accept
a script argument. Each process starts with its provider limits set before
NumPy import. The default 32 blocks balance arm order, collect nine warm
batches and bootstrap 4,000 paired median ratios. The A/A control uses NumPy
against itself. The 5%/25-us bounds describe competitiveness against NumPy;
they do not replace the historical checkpoint non-regression gates.

For cold latency and peak RSS, invoke `--sample --fixture /tmp/numpy-linalg/CASE`
with `--threads 1|8 --arm numpy|blosc2` in a fresh process for each case and arm.
The public Blosc2 arm covers compressed fixtures. Run the existing C client
against the same fixture. Set provider environment limits before launching
all replayers, as above. Repeat fresh-process measurements in randomized arm
order. The resident NumPy resource process can run directly with NumPy and
threadpoolctl, without importing Blosc2; compressed references require it for
the matching codec/storage path. Multi-case sampler RSS includes preceding
cases and must not be used as per-case memory evidence. Native reports retain
worker, BLAS, scratch and gather counters; raw evidence stays outside the repo.

The [direct resident GEMV follow-up](../../plans/compute-operation-ledger.md#direct-resident-float3264-gemv)
records the optimized implementation, before/after observations and remaining
NumPy gaps. Earlier reference measurements describe the preceding packed path.


For b2nd row bands, run the public-call comparison in each build using the
same NumPy/BLAS provider. The matrix chunks contain 256 full rows and their
blocks contain 32 full rows. Both inputs are stored. Each timed arm creates a
compressed result. Sparse and contiguous frames and both precisions are
included. Repeat with `--threads 8` and `--clevel 1` for parallel and compressed
inputs, matching the process thread limits to the worker count.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python bench/compute-migration/linalg_row_bands.py --threads 1 --clevel 0
```

See the [row-band results](../../plans/compute-operation-ledger.md#row-band-b2nd-gemv-and-gemm).

### Compressed-input follow-up

Use `linalg_compressed.py` with the same BLAS provider and environment limits
in each build. It emits JSON lines with the timings and executor counters.
Repeat with different `--seed` values to vary timing order and alternate the
order of the two builds. Keep raw results in temporary storage.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python bench/compute-migration/linalg_compressed.py compression --threads 1
python bench/compute-migration/linalg_compressed.py batching --threads 1
python bench/compute-migration/linalg_compressed.py layouts --threads 1
python bench/compute-migration/linalg_compressed.py resident --threads 1
```

The resident comparison requires LP64 OpenBLAS linked into NumPy and selected
by Blosc2. It times the tiled native call, one CBLAS call for the whole matrix,
and NumPy with preallocated results. For layouts, the matrix can be
file-backed while the right operand stays in memory. The first call is timed
after reopening the file. Linux requests eviction of file pages beforehand.
Repeat with the environment limits and `--threads` all set to eight for parallel
execution.

The [follow-up results](../../plans/compute-operation-ledger.md#gemm-decode-reuse-and-compressed-gemv-follow-up)
record the cache, batching, layout, and whole-matrix comparisons.
