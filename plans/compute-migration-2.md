# Complete the Python-to-C compute migration

**Current status.** Python `next` and C-Blosc2 `compute-migration` passed
[local qualification](compute-operation-ledger.md#qualification). The
[operation ledger](compute-operation-ledger.md#python-next-and-c-compute-migration)
describes the current contracts and exceptions. The default build fetches
the pinned C-Blosc2 revision with execution API version 2. A
[local checkout](../README_DEVELOPERS.md#using-a-local-checkout-of-c-blosc2) is optional.
The checkpoints below describe the original plan.

Resume on `compute-migration` from the qualified stack below. The destination is one C-owned execution request per supported built-in computation across the shipped package. Python captures expressions, validates public arguments, binds objects and translates results and diagnostics. C-Blosc2 chooses the schedule, reads and writes bounded tiles, invokes kernels, merges partials and finalizes results. Miniexpr supplies numerical primitives. Specialized native libraries can also supply kernels behind the C API.

The public C contract determines numerical results and flags. A standalone client must be able to build and execute built-ins without Python, NumPy, or a host numerical callback. Use NumPy as a development reference where appropriate. Preserve established behavior by default and document deliberate differences, including the integer conversion below. An unconverted path stays open in the ledger until it is migrated or its exception is explicitly agreed.

**Order of work.** Reconcile the inventory against the checkpoint. Land the two standalone numerical changes in sections 1–3. Close the remaining array routes in section 4, then address the specialized families and their container callers in section 5. Finish with the source audit, deletions and cleaned-wheel qualification in section 6. Update the existing [operation ledger](compute-operation-ledger.md) throughout. The [original plan](compute-migration.md) supplies the historical comparators and acceptance criteria.

## Starting checkpoint

| Repository | Qualified working-branch revision | Relevant implementation |
|---|---|---|
| python-blosc2 | `54548f522073e3e11846f4c76251f38680e5b165` | `src/blosc2/native_graph.py`, `lazyexpr.py`, `b2nd_exec.pxi`, `b2nd_exec_bridge.h` |
| c-blosc2 | `b6de7144f70085dee091a227307c372d4df14fec` | `include/b2nd_exec.h`, `blosc/b2nd-exec.c`, `blosc/b2nd-exec-api.c` |
| miniexpr | `3a611c152f86370a183de70b60bc8c8390f22224` | `src/miniexpr_reduce.{c,h}`, `src/me_complex.h`, `tests/test_scan_span.c` |

The Python wheel passed 13,544 default tests and both heavy scan tests locally. Desktop and Pyodide CI passed. All six per-operation performance guards passed on Linux and macOS. These runs qualify the starting revision. [Desktop](https://github.com/Blosc/python-blosc2/actions/runs/47771655893) · [WASM](https://github.com/Blosc/python-blosc2/actions/runs/47771655883) · [Performance](https://github.com/Blosc/python-blosc2/actions/runs/47771656029)

**Already shipped.** Integer means sum in the requested integer width and finalize to float64. A two-sided mask can prove that a floating input fits that width. General floating inputs still take the compatibility path, which uses host NumPy conversion and coalesces invalid-conversion diagnostics across chunks. Native complex scans and means already accept same-precision arithmetic, conjugation, division, and typed complex scalar operands. A known gap is that the compatibility path for a mapped complex `exp` can lose an overflow warning.

## 0. Reconcile shipped routes and baselines

Start with the ledger’s family table. Trace each public function, method, expression spelling, NumPy protocol and container caller to its execution path. Search Python, Cython, bundled C helpers and build-time switches. Include serial-only builds, explicit backend selection, lazy materialization and paths entered after native admission declines. Add rows for compute discovered outside the existing table.

For each entry record the supported input and output contracts, current numerical owner, C entry point or missing feature, caller-facing route test, direct C test, applicable performance case and legacy code to retire. Split a row when a difference in layout, dtype or policy changes ownership. Distinguish built-in work, explicit user callbacks, retrieval/object conversion and unsupported baseline APIs.

**Carry forward original milestones 2–4.** Reuse the shipped integer min/max, modular parallel sum, centered variance/std and sum/count mean. Check their public and direct-C evidence before changing dispatch. In particular retain the signed/mixed extrema cases, int32 map wrap before wide accumulation, the broadcast guard, high-offset variance accuracy and short/serial compressed reductions. Reopen only uncovered callers or failures. Use clean `c3bc165b` and the archived guarded prototype for the historical reduction comparisons where applicable. Keep `e114ded1` for the six existing operation guards; the two baselines answer different questions.

## 1. Implement saturating conversion for integer-accumulator means

The following contract applies to each **selected, mapped** float32 or float64 value when the caller explicitly requests a signed or unsigned integer accumulator. It is specific to means. A generic DSL cast, an ordinary integer sum, and a mean with its default floating accumulator have separate contracts.

| Input after mapping | Contribution to integer sum | Conversion diagnostic |
|---|---|---|
| Finite, truncated value in range | Truncate toward zero | None |
| Finite, truncated value below or above range | Lower or upper bound respectively | Invalid |
| Negative or positive infinity | Lower or upper bound respectively | Invalid |
| NaN | Zero | Invalid |
| Masked-out lane | No contribution to sum or count | None from conversion |

Truncate **before** testing the bounds. For example, `-0.75` contributes zero to a uint8 mean without a flag. Accumulate selected contributions modulo the requested width, then interpret the total in the requested integer dtype and divide by the selected count in floating point. For `[300.0, NaN]` with int8 accumulation, the contributions are 127 and 0, the result is 63.5, and the report contains one invalid flag. For `[127.0, 1.0]` with int8 accumulation the total wraps to −128 and the result is −64.0, with no invalid conversion. Keep the existing empty-domain and empty-group behavior.

1. **Miniexpr.** Add a bounded span primitive, preferably beside the existing masked integer sum. It should accept the source and accumulator dtypes, skip unselected lanes, and return the modular contribution, selected count, and conversion flags through the existing state conventions. Use exact power-of-two cutoffs with an exclusive upper bound for the float comparison. Converting `INT64_MAX` to double rounds it to 2⁶³ and makes it unsafe as an inclusive guard. Construct the clamped endpoints in the integer domain. No out-of-range floating-to-integer C cast or signed overflow may occur.
2. **C-Blosc2.** Wire both DAG preparation and prepared-kernel preparation to retain the original mapped floating dtype until the masked conversion. Inspect the paths that currently substitute an accumulator-typed map or install a generic `cast_kernel`. Reuse the mean reducer’s modular merge, count, and finalization. Union the conversion flag across tiles, workers, and groups. Preserve the distinction between map diagnostics, invalid conversion, and empty-group division in the execution report wherever the binding needs separate labels.
3. **Python.** Capability-test the new C behavior and submit the mean with its original map, mask, requested dtype, axes, and destination as one request. Replace the proven-range restriction and injected generic cast for this route. Deliver at most one conversion diagnostic per reduction under `warn`, `call`, or `log`. Preserve the existing staged-output guarantee when the handler raises. Audit alternate entry points, older native dependencies, sliced means, and layouts that decline native scheduling. Any path still using host-specific conversion must be identified before advertising the new rule for the whole Python API.
4. **Acceptance.** Use explicit C expectations for all eight integer widths/signs, fractional endpoints, infinities, NaNs, signed zero, and floating neighbors of the 32- and 64-bit cutoffs. Include all-false and partial masks, modular wrap, and repeated exceptional values across chunks. Through the public C API, compare resident and compressed inputs, one and several workers, grouped axes, and both preparation paths. In Python, replace the exceptional-value oracle based on the old `expr.sum(dtype=...)` with hand-computed results and verify output identity, callback count, and an untouched destination on exception.

## 2. Add complex exponential to mapped scans and means

**First establish the primitive’s contract.** For finite `a + ib`, the target is `exp(a) * (cos(b) + i sin(b))` in complex64 or complex128. This formula defines the mathematical result. A direct intermediate `exp(a)` can overflow even when a final component is representable. Start by exercising miniexpr’s existing `me_cexpf` and `me_cexp` wrappers in a standalone C test. Reuse them where they meet the documented contract, adding explicit special-case or scaling code where tests identify a gap.

Before enabling dispatch, publish a small table of results and flags for a signed-zero imaginary part, finite real part with infinite imaginary part, real part of either infinity, and NaNs in either component. Include large finite inputs near component overflow and negative real inputs near underflow. Specify the zero signs and exceptional classifications that callers may rely on. Select and document a component-wise tolerance for representative finite inputs using independent high-precision reference values; use an absolute bound near zero. Qualify that tolerance on the target platforms. Last-bit agreement with every platform’s NumPy or libm is outside the contract.

1. **Miniexpr.** Extend the existing complex map span with unary `exp`. Share the numerical primitive with other execution backends that advertise the same semantics. Return required exception categories from the primitive, including on WASM where hardware exception flags can be unavailable. A software flag for finite-input component overflow must distinguish it from an infinite input. Document any remaining limitations explicitly.
2. **C-Blosc2.** Extend `prepare_complex_steps` and the existing per-operation diagnostic encoding. Keep map flags distinguishable from subsequent accumulation or division flags. Test `mean(exp(x))` and an ordered scan of `exp(x)` through the public plan/schedule/execute interface, including groups and chunk boundaries. Preserve NumPy logical accumulation order already selected for scans.
3. **Python.** Admit the qualified expression and translate its flags under the caller’s error policy. Check an overflow in the mapped exponential followed by a separate invalid accumulation. Verify warning order, one logical execution request, and deferred publication of explicit outputs. Exercise nested supported maps as well as a direct `exp(x)`. Other complex transcendental functions can follow independently.
4. **Rounding policy.** Document and test what a zero-initialized C schedule selects for existing complex product and division contraction. Python currently probes the installed NumPy division loop. Keep that existing behavior identifiable as a binding choice. Define the new exponential independently of that probe. Any future change to already-shipped multiplication or division rounding deserves its own compatibility entry.

## 3. Publish and qualify the first matched stack

- Document semantics in the public C header and C-facing documentation. Use an additive capability revision compatible with older clients. At the checkpoint, `B2ND_EXEC_MEAN_API` is 4 and `B2ND_EXEC_COMPLEX_REDUCTIONS_API` is 7. Make capabilities reflect the linked miniexpr implementation.
- Build and run an installed-header C client in an environment without Python or NumPy. Have it exercise the exceptional mean example above and a mapped complex exponential, checking returned values and flags. Run native tests on Linux, macOS, Windows, and WASM. Use a sanitizer build for conversion boundaries. Keep numerical matrices in the native repositories and representative public binding tests in python-blosc2.
- Publish in dependency order on the working branches: tested miniexpr revision, C-Blosc2 with its CI pin, then Python with both exact pins. Build an independent Python wheel from that stack. Run the default suite and relevant heavy scans from the installed wheel. For Pyodide, build the wheel with the pinned Pyodide toolchain and run the Python tests under Node locally. Use desktop correctness CI for configurations that lack a local runner.
- Run the existing six performance guards locally against baseline `e114ded1fd7e4e7ce4f83705234682aceb488c16`. Use native macOS and Linux arm64 in Lima, with both builds measured inside the same OS. Inspect the per-operation bounds and measure the new float-to-integer mean and mapped exponential separately. Use CI performance runs as optional smoke checks.
- Update the ledger and release notes with the actual supported dtypes, layouts, diagnostics, remaining compatibility paths, and an exceptional-cast example that can differ from older Python releases. Keep raw logs and benchmark output in temporary storage or CI artifacts.

## 4. Close the remaining array execution paths

### Next scoped deliverables

Complete and commit these deliverables independently, in the order below.
Each requires direct C coverage, representative public delegation tests and
local performance evidence. Keep unqualified contracts open in the operation
ledger.

| Deliverable | Supported scope and acceptance |
|---|---|
| Selected readers | Bound a multi-chunk cache by the reader budget. Admit wide mixed compressed/resident basic slices, including reverse strides, broadcasting and independent grids. Verify decode counts and cached rebinding. |
| Selected means | Finish unmasked basic-slice means for real maps, floating or integer accumulators, grouped axes, keepdims and staged NumPy destinations. Check diagnostics before publication. Retain masked and advanced selections as separate open contracts. |
| Ordering and grouped-count gates | Measure persistent row argsort and unsigned-key grouped counts against the previous public calls. Improve bounded traversal where possible. Record any remaining gate misses and the measured default-dispatch decision. |
| Uniform and integer RNG | Reuse PCG64 for native uniform and integer draws. Preserve fixed-seed, call-order and chunk-grid sequences. Check parameter errors, dtype bounds and compressed writes. |
| Normal RNG | Add a standalone normal sampler with the existing stream compatibility contract and route normal spellings through it. Qualify representative distribution properties and local throughput. Track the remaining distributions individually. |

This sequence refines the earlier family-sized milestones. Full closure of
sections 4 and 5 still requires every supported contract in their inventories.
The five scoped deliverables are implemented. The [follow-up qualification](compute-operation-ledger.md#scoped-follow-up-qualification)
records local validation, measured dispatch decisions and the remaining scope.

The next bounded batch follows this order. Each task retains standalone C
coverage, public delegation tests and local qualification.

| Task | Scope |
|---|---|
| Historical selection gate | Resolve the Linux two-input selection regression against `e114ded1`. Measure public and direct-C latency, decoded volume and process peak memory. |
| Masked selected means | Boolean masks on basic slices, integer saturation, empty-group diagnostics and staged destinations. |
| Selected variance/std outputs | Compatible NumPy aliases and strided destinations, with diagnostics before publication. |
| Grouped sum and mean | uint8/uint16 keys and float64 values, preserving NaN handling, group order and table live-row semantics. |
| Multidimensional RNG | Extend existing native samplers with chunk-local seeded sequence parity, logical ordering and bounded memory. |

These five tasks are implemented. The [second scoped follow-up](compute-operation-ledger.md#second-scoped-follow-up)
records their supported contracts, qualification and deviations. This closes
the bounded batch; the remaining family inventories below stay open.

For each family below, identify the first public call still entering a Python numerical loop. Make it a regression case, implement the missing C capability, then route all equivalent spellings through it. Keep compatibility dispatch observable while work is in progress. Once the family passes the correctness and performance gates, remove its redundant implementation and mark its ledger entries complete.

| Family | Implementation work | Evidence needed to retire the old path |
|---|---|---|
| Reductions and scans | Follow remaining calls into `reduce_slices`, prefilter reducers, moments decomposition and scan loops. Complete support for the outstanding dtype, mask, axis, empty-group, source/sink and compiler-policy combinations. Reuse the native serial executor for order-sensitive work. | One C request for a short serial case and an eligible parallel case. Verify first-index ties, NaNs, signed zero, selected counts, ordered prefixes, explicit outputs, aliasing and errors across chunk boundaries. Test raise policies before publishing staged results. |
| Elementwise evaluation and selection | Trace operators, expression strings, `evaluate`, slicing, `compute`, Boolean compaction and both arms of `where`. Fill gaps in typed maps, broadcasting, mixed resident/compressed sources, field reads and compressed destinations. Preserve index pushdown and logical C-order selection. Move remaining tile-size and worker decisions into C. | Route tests for indexed and unindexed selection, independent grids, changed bindings and repeated plans. Check bounded reads, scratch and destination writes, including small inputs and sparse selections. |
| Sort and argsort | Trace array, expression and filtered-position ordering through index reuse, stable refinement, gather and spill. Cover every supported key type and tie policy. Record resource behavior on platforms without disk-backed spill. | Verify stable positions and ordered records, secondary keys, output storage, memory limits and errors for in-memory and external runs. Keep the qualified single-key spill and text-key timing cases. |
| Constructors | Inventory eager, lazy, like-variants and configured backends. Reuse existing affine, diagonal, constant and UTF-8 writers. Trace any remaining Python chunk generation or temporary-array materialization. | Compare shapes, dtype, endpoints, integer steps, diagonal offsets and storage layout. Exercise empty inputs, persistent destinations and callback-backed codecs; verify sparse zeros and bounded writes. |

Preserve the agreed exception for **multidimensional scans with stateful Python postfilters** on both memory- and file-backed arrays. Keep their existing callback traversal and invocation counts. Explicit user callbacks remain Python code. A storage object with a registered codec or filter still needs its own admission check; the mere presence of a callback elsewhere does not classify an entire operation as exempt.

## 5. Migrate specialized families and their callers

Use the inventory to set the exact public surface before implementing a family. The following order is proposed so expression and reduction primitives are available to downstream callers.

1. **Linear algebra.** Start with `matmul`, then contractions such as `tensordot` and `vecdot`. Inventory the other successful calls in [linalg.py](../src/blosc2/linalg.py). Put contraction planning, tile traversal, packing, accumulation and output ownership behind C-Blosc2. Reuse available native math backends and provide a standalone path for supported platforms. Validate vector, batched, broadcast, strided and compressed cases, conjugation where specified, output dtype and accumulation tolerance. Measure peak temporary memory as well as end-to-end throughput.
2. **Random generation.** Inventory the distributions and stateful operations in [random.py](../src/blosc2/random.py). Before replacing NumPy draws, characterize seeded results across repeated calls, chunk grids and worker counts. Agree which sequences are a public compatibility promise. Document any deliberate sequence change before cutover. Give C ownership of generator state, stream assignment and compressed writes. Test repeatability under the agreed conditions, state advancement, parameter errors and distribution properties.
3. **Menudet, DSL and LazyUDF.** Trace prepared kernels and their callers through interpreter, JIT, explicit compiler overrides and the WASM/JS paths. Reuse the plan API for native built-in calculations and let C schedule partitions. Verify cold preparation, cached specialization, rebinding, serialization and required-backend errors. Keep arbitrary user Python UDFs at the callback boundary. Record any backend-specific compatibility decision explicitly before retiring its route.
4. **Group reductions and tables.** Follow `group_reduce` and `CTable.group_by` through [groupby.py](../src/blosc2/groupby.py) and [groupby_ext.pyx](../src/blosc2/groupby_ext.pyx). Move strategy selection, key grouping, partial aggregation and merging behind the standalone C API. Trace computed and nullable columns, field expressions, filters and other container calls to their underlying executor. Reuse completed array paths. Validate null keys and values, group order, key dtypes, index pushdown and output ownership with direct C and public table cases.
5. **FFT and remaining inventory entries.** Verify which [FFT entry points](../src/blosc2/fft.py) already succeed at the checkpoint. The ledger currently records stubs raising `NotImplementedError`; record those as unsupported baseline API. Implement delegation for any successful operation uncovered by the audit. Classify retrieval, Python iterator consumption such as `fromiter`, and object conversion separately. Trace any built-in numerical work invoked by those paths before closing them.

The [float32/64 view and batch checkpoint](compute-operation-ledger.md#strided-and-batched-float3264-linalg-batch)
predates complex and mixed products, general contractions and the final
timing checks. The [current inventory](compute-operation-ledger.md#ownership-and-verification)
identifies the C entry points and tests for those operations.

## 6. Remove superseded execution and qualify the cleaned wheel

**Source audit.** Work backwards from every remaining Python worker pool, chunk loop, NumPy/NumExpr numerical fallback, Cython numerical helper, optional backend and feature switch. List its callers and cross-check them against the public-entry inventory from section 0. A shared helper can be removed once its last supported caller has moved or the helper has been narrowed to an agreed exception. Remove dead imports, switches, dependencies and build targets after this check. Repeat the search on the cleaned tree, including disabled and opt-in paths.

**Correctness and ownership.** Run standalone installed-C-client tests and native numerical/scheduler tests for every migrated family. Use representative Python tests to prove delegation from the ordinary public API, including methods and dynamic dispatch. Check that cached plans rebind current inputs, aliases and concurrent calls keep valid state, and execution errors propagate without replay after an output write. Build a fresh wheel from the final pins, verify the loaded extension, and run default and applicable heavy tests across Linux, macOS, Windows and supported NumPy versions. Run Pyodide correctness tests locally under Node. Use CI for desktop configurations that lack a local runner.

**Performance.** Base performance decisions on local paired runs on a quiet host, including native macOS and Linux arm64 in Lima. Run each baseline and candidate pair in the same environment with the same CPU allocation. Treat shared CI timings as smoke observations. For each critical workload compare the baseline public call, the cleaned candidate public call and the equivalent direct C request. Include the guarded historical prototype where it was faster or the baseline raised. Match data, chunk/block grids, codecs, output allocation, compiler, backend and thread allowance. Separate cold preparation from warm execution. Cover short-call latency, one worker and normal concurrency, and the original 100K–100M reduction/constructor workloads where applicable. Include less-compressible inputs, persistent output, irregular grids and resource-limited paths. Record C task counts, decode and gather volume, scratch, copies and peak memory so a full-size temporary cannot hide behind a fast kernel.

Use the existing calibrated guards and add representative cases for families they do not measure. Calibrate baseline-vs-baseline variability before using a new gate for release decisions. Apply the agreed 5% warm non-regression budget per established fast path using the upper confidence bound, an absolute budget for short calls, and a quieter runner or additional paired blocks for inconclusive cases. Recheck the historical integer variance, min/max and parallel sum gains. Keep raw samples in temporary storage or CI artifacts. [Qualification harness](../bench/qualification/README.md)

**Completion evidence.** Close the migration when every supported built-in entry has its standalone C API, a direct numerical test, a public delegation test, evidence that superseded wrapper execution was removed and a passing applicable performance gate. List the precise scope and rationale of each agreed exception and unsupported baseline API alongside the completed entries. Publish a concise compatibility and performance summary tied to the exact three revisions, with links to the final cleaned-wheel and native runs. Any successful built-in still using an unapproved Python numerical fallback remains open.

**First implementation step.** Reconcile the mean and scan ledger rows at the pinned checkpoint, then turn the section 1 conversion table into executable miniexpr C tests. Carry that slice through C-Blosc2 and Python before moving to complex exponential. Continue through sections 4–6 for wrapper-wide completion.
