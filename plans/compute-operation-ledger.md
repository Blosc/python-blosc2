# Compute migration: initial operation ledger

This is an initial family inventory, not completion evidence. The wrapper-wide
source audit, native feature additions, independent wheels, and calibrated
performance gates in [the migration plan](compute-migration.md) remain open.

| Family and public callers | Current execution ownership | Native target and remaining work |
| --- | --- | --- |
| `sum`, `prod`, `min`, `max`, `any`, `all`; NDArray/LazyExpr methods, expression calls, NumPy dispatch | Eligible real resident and compressed reductions submit one C request, including serial products, grouped outputs and explicit NumPy destinations; compatibility partitioning and legacy `reduce_slices` remain | `b2nd_plan_from_graph`, `b2nd_schedule_create`, `b2nd_execute`; complete option/storage parity and performance qualification required before deleting remaining compatibility paths |
| `var`, `std`; NDArray/LazyExpr methods and expression calls | Real resident and compressed expressions use C VAR/STD, including Boolean array/expression masks, axes, floating output dtype and keepdims; other options retain compatibility routes | Existing VAR/STD nodes; degenerate domains, configured policies, and full performance qualification remain open |
| `mean`; methods and expression calls | Real expressions use appended C MEAN nodes and native sum/count finalization, including Boolean array/expression masks; complex and integer dtype overrides retain decomposition | `B2ND_OP_MEAN` / `B2ND_REDUCTION_MEAN`, with capability discovery; qualify remaining options and delete decomposition |
| `argmin`, `argmax` | Typed roots run before legacy prefilters, including axes, explicit NumPy destinations, short and serial compressed inputs | First-index ties, NaNs, scalar axes and grouped outputs have representative binding coverage; partial reads, unsupported dtypes and policy overrides retain compatibility |
| Elementwise arithmetic, comparisons, functions, selections; operators, `evaluate`, `compute`, slicing | Typed graphs/resident kernels where admitted; `chunked_eval`, `fast_eval`, NumPy and NumExpr compatibility remain | Native whole-domain scheduling, source/sink support for every admitted dtype/layout, and selection pushdown |
| `cumulative_sum`, `cumulative_prod`; `cumsum`/`cumprod` in expression strings and NumPy dispatch | Eligible real scans submit one C request, including compressed inputs, explicit axes, flattened NumPy aliases, initial identities, strided and exact in-place resident outputs; complex and configured policies retain compatibility | Appended native scan nodes; qualify remaining dtypes/policies, streaming large higher-dimensional compressed destinations and performance before deleting `reduce_slices` scan loops |
| `sort`, `argsort`, LazyExpr ordering | Index-assisted ordering or NumPy stable argsort in `ndarray.py` | Native sort/index-producing API preserving structured field order and stable ties |
| `empty`, `zeros`, `ones`, `full`, `arange`, `linspace`, like variants | Mixed constructor bindings and Python setup in `ndarray.py` | Audit Cython and bundled helpers; close each constructor separately |
| `matmul`, `tensordot`, `vecdot` and related linalg operations | Python chunk loops and NumPy kernels remain in `linalg.py` | C-owned planning, bounded storage, kernel dispatch and merging |
| FFT family | `fft.py` functions currently raise `NotImplementedError` | Record as unsupported baseline API; no existing successful operation to migrate |
| Menudet/DSL, LazyUDF | Typed and legacy kernel paths, Python partitioning, optional JS backend | C scheduling and compatibility decision for backend contracts |
| CTable computed/nullable columns, containers, group reductions | Feed expression routes and specialized container implementations | Follow nested callers, null masks, query/index pushdown and output ownership; family audit remains open |
| Explicit Python callbacks/UDFs, prefilters/postfilters | User Python code executes in Python | Preserve callback contract; native scheduling does not make arbitrary callbacks native numerical code |
| Retrieval and object conversion | Python wrapper and storage bindings | Classify separately; copying/materializing user-requested Python objects is not numerical delegation |

## Resident integer moments cutover

`compute_native_statistics_if_eligible` captures a mapped expression and one
MEAN/VAR/STD root, prepares and specializes it without reading operands, and submits
one native request. C owns moments accumulation, merging, and finalization.
The mapped integer dtype is preserved. Mean converts mapped integers to floating
point before summation can overflow. Unsupported preparation returns to
compatibility dispatch; execution errors propagate without replay.

Tests in `test_native_first.py` forbid legacy mean/prefilter moments execution,
count requests, assert the C route and admitted tasks, rebind operand contents,
check ddof/keepdims/output identity, and cover representative wrapped, mixed,
broadcast and strided maps. This is representative binding coverage; exhaustive
numerical and scheduler coverage belongs in C-Blosc2/miniexpr.

Native integer sums now combine partial states through modular integer addition.
Both DAG and prepared-kernel plans qualify partitionability. Independent output
groups preserve each group's ordered arithmetic. Clang observes the executor's
floating environment, preventing speculative operations from producing spurious
exceptions. Python translates native statistical flags using NumPy's configured
warning, exception and callback policies.

The current native checkpoint is C-Blosc2
`5d8b53873829673b0c1fa162cbef59e3d93c5a0a`, paired with miniexpr
`7b5e5c36143e792a9ed59aede8e18646685202c3`. Python pins that C revision.
These revisions are a checkpoint, not wrapper-wide completion evidence.

Masked statistics carry selected counts and skip discarded values inside C.
Compressed Boolean masks use the existing bounded reader and decode budgets.
Empty scalar selections preserve the public ValueError; empty output groups
produce NaNs and native floating exception flags. Masked execution remains serial. Eligible Boolean expression masks are evaluated
in a bounded native tile. C reuses gathered operand spans for mask and value
kernels; Python does not materialize the full mask or partition the operation.
Mask-only inputs may broadcast into, but cannot expand, the value domain.
Binding tests cover shared operands, colliding capture names and changed bindings.

Automatic typed schedules now pass a worker limit and resource bounds to C.
`tile_items=0` selects C tile sizing, pairwise admission and worker admission;
explicit tile sizes retain the strict scheduling API. Python no longer selects
the typed executor's tile width, crossover, or worker count. C detects resident
output aliasing and stages results within the output budget. Matching statistics
destinations bind directly to the execution request.

Compressed readers now bind strided NumPy destinations to the same C scheduler,
including negative strides and grouped statistics. Cold and cached binding checks
share the capability gate. Short compressed reductions and arg-extrema reach C
before legacy prefilters; C chooses serial execution where appropriate. Stored
scalar operands use the native scalar reader for reductions and broadcasting.
Compressed destination bindings enforce the existing read-only access contract
before admission or execution.

Ordinary stored maps can bind the original typed plan to C compressed sinks,
including explicit destinations with different chunk grids and mixed resident
inputs. This preserves preparation semantics across retrieval, materialization
and persistence. Remaining codec/filter and configured-backend exclusions still
retain the bounded compatibility evaluator.

The wrapper captures Boolean power loop dtypes and its established int32 division
convention as explicit graph casts. On 32-bit platforms it supplies the public
integer accumulator dtype instead of relying on the C API's portable 64-bit
default. Source and signature preparation failures have distinct translated
statuses; automatic admission can decline either before execution. Weak scalar
checks retain operand rank without reading compressed values.

Compressed statistical destinations are admitted from source/destination metadata
before execution. C stages the reduced result within the configured output budget
and writes the compressed destination after a successful reduction. Larger
one-dimensional outputs now use a bounded ordered native writer when its physical
and encoded chunk buffers fit the output budget. C retains prefix state and owns
a private serial compressor; destination contexts stay unchanged. Higher-dimensional
large outputs and callback sources retain compatibility dispatch before execution.
Streaming those remaining destinations without full-result staging remains open.

Centered moments use the native double-precision state before casting to the
requested floating output dtype. This improves cancellation behavior and can
differ from NumPy's float32 accumulation and the former two-pass implementation;
bitwise float32 variance parity is not promised. The mapped expression keeps its
original dtype before moments conversion. Representative high-offset, explicit
dtype and floating-exception binding tests cover this boundary.

The existing prototype patch, base SHA and digest were archived outside the
repository before edits. Raw timing samples and test logs also remain outside
the repository. Local interleaved timing is observational, not the plan's
independent-wheel, direct-C, calibrated performance qualification.

Ordered prefix sums and products now use appended public scan nodes. C traverses
resident or compressed inputs in bounded tiles, preserves the first value's bits,
and schedules independent axis groups. No-axis native scans flatten C order;
the wrapper retains Array API axis requirements and NumPy alias flattening.
Expression metadata capture does not execute scans. Exact resident in-place
bindings need no result staging; other aliases retain bounded staging. Explicit
scan dtype now survives the compatibility evaluator's output normalization.

Typed compressed bindings hold the existing ordered handle locks across native
admission and execution, including the destination. This prevents concurrent
slice reads from exposing transient decoder postfilters to the executor.
Numerical callbacks and their compatibility contracts remain unchanged.

The miniexpr vector arithmetic bridge now admits value-preserving integer
widening of direct input lanes. Mixed signed/unsigned maps can use bounded vector
casts and arithmetic; computed conversions and wrapped inner expressions retain
their original evaluation widths. Native tests compare JIT and interpreter
results, masks, boundary values and strip tails. The private JIT bridge ABI/cache
identity is incremented with the added conversion entry. Calibrated performance
acceptance and the remaining operation-family migrations are still open.

The bounded writer is exercised with resident/compressed sources, persistent
outputs, padded chunks, budget rejection, alias rejection and late decode errors
after partial writes. Normal and ASan/UBSan installed public clients pass. The
binding test also crosses the real default 64 MiB staging threshold without
entering Python evaluation. Destination postfilters retain their Python callback
contract through observable compatibility dispatch. Cumulative compatibility
routes now publish `compatibility-python-scan` rather than concealing fallback.
