# Compute migration operation ledger

## Python next and C compute-migration

Python `next` pins C-Blosc2 `a2345d21` (execution API version 2).
Both builds pin MiniExpr `de0db955`. The bundled C library supports
parallel stages and compressed result buffer reuse. With older C headers
that lack `B2ND_EXEC_STAGED_WORKERS_API`, staged reads remain serial.
Earlier qualification results below describe their original builds.

### Ownership and verification

The last column names representative checks relative to the Python and C
test directories, respectively. The installed C clients run without Python.

| Public work | C entry points | Python test and standalone C check |
|---|---|---|
| Expressions, reductions, scans, masks, compressed destinations | `b2nd_plan_from_graph`, `b2nd_execute`, `b2nd_eval_extended` | `test_native_first.py`, `test_b2nd_exec_stages.py` / `installed-miniexpr/public-exec.c` |
| Views, field projection, compaction, conversion | `b2nd_bind_views`, `b2nd_select_views`, `b2nd_cast_view` | `test_native_graph_sources.py` / `installed-miniexpr/public-exec.c` |
| Ordering, index lookup and pruning | `b2nd_argsort_views`, `b2nd_index_lookup`, `b2nd_summary_candidates` | `ndarray/test_indexing.py`, `ctable/test_sort_by.py` / `installed-miniexpr/public-exec.c` |
| Ramps, diagonals and generated arrays | `b2nd_integer_affine`, `b2nd_diagonal`, `b2nd_generate_flat` | `ndarray/test_ndarray.py` / `b2nd/test_b2nd_constructors.c`, `installed-miniexpr/public-exec-kernel.c` |
| Products, contractions and norms | `b2nd_matmul_float_views`, `b2nd_contract`, `b2nd_norm` | `ndarray/test_linalg.py` / `b2nd/test_b2nd_matmul_views.c`, `installed-miniexpr/public-exec.c` |
| Sampling, generators and permutations | `b2nd_random_generate`, `b2nd_random_permute`, `b2nd_sample_rows` | `test_random.py` / `installed-miniexpr/public-exec.c` |
| Grouping, live rows, nulls and text | `b2nd_group_reduce`, `b2nd_isin`, `b2nd_compare_utf8` | `ctable/test_groupby.py`, `ctable/test_nullable.py` / `installed-miniexpr/public-exec.c` |
| Prepared and authored kernels | `b2nd_plan_from_kernel`, `b2nd_bind_partitions` | `test_execution_cleanup.py`, `test_menudet_jit_parity.py` / `installed-miniexpr/public-exec-kernel.c` |

Python still owns expression capture, metadata, object conversion, arbitrary
user callbacks and Python storage providers. The FFT entry points still
raise `NotImplementedError` as at the starting revision. Both NumPy 1.26 and
2.x run the native dispatch checks.

### Remaining Python execution

The three remaining Python thread pools fetch data. In `lazyexpr.py`,
`read_chunks_worker` prefetches persisted inputs for user callbacks.
`proxy.py` and `ctable_remote_read.py` fetch remote ranges. Index and UTF-8
readers can reorder physical offsets to combine reads. Python keeps list
and object equality, plotting, iterator consumption, scalar expressions
and dtype probes. Tracing the default tests on NumPy 1.26 and 2.x found
only user functions in the old chunk evaluators `fast_eval` and
`slices_eval`. The stateful multidimensional scan exception below applies
to both memory-backed and file-backed arrays.

### Qualification

The cleaned wheels passed the default, heavy scan, documentation and
installed-client checks on macOS and Linux ARM64. The Pyodide wheel passed
the default, targeted and math suites under Node. Standalone C clients
also passed on macOS x86-64 under Rosetta. Local Windows x64 and ARM64
checks cover compilation. GitHub Actions runs the installed C client on
Windows x64 and tests the Python wheels on Windows x64 and ARM64.

Both ARM64 environments passed all 243 paired warm-time checks and
their same-wheel controls. These include 205 comparisons with the
preceding Python/C pair and 38 with earlier revisions. The historical
prototype was reconstructed from the two changes to reduction admission.
The original archive was unavailable. The [benchmarks](../bench/compute-migration/README.md)
also compare public calls with installed C clients, including explicit
memory limits. Those runs measured the system compiler and interpreter
separately. Current builds let MiniExpr choose the backend automatically.
Use `ME_DSL_JIT=0` for an interpreter control. Use the per-call budget for short operations such
as vector dot products, which can add a few microseconds. The 41 reductions
and constructors that exceeded the budget in a separate single-run comparison
passed repeated measurements in balanced order with same-wheel controls.

### Implementation notes

* The extension uses execution API version 2. The binding and C-Blosc2 share
  one MiniExpr core. The obsolete artifact and array adapters, their build
  modes and the Python prefilter reconstruction path have been removed.
  Their comparison tests now exercise the typed executor against explicit
  results, NumPy or a serialized graph round trip. Borrowed arithmetic maps
  retain the native plan and use the same Menudet version as authored kernels.
  The Python build requires compute enabled. Checks for individual features
  guaranteed by API version 2 were removed. Runtime checks remain for
  optional MiniExpr spans, extended ordering and hardware capabilities.
  The install audit checks each declaration in the execution headers. It
  also checks the kernel and matrix headers in builds that enable compute.
* Python still evaluates scalar-only constants while constructing expressions.
  This preserves short-circuit evaluation, arbitrary-precision integer powers
  and exceptions such as division by zero. Metadata inference can also use
  dummy arrays with one element. Actual array values use the C request,
  including zero-dimensional array operands.
* On wasm32, Python expressions bind NumPy's 32-bit default accumulator
  for narrow integer sums and products. A private `NativeGraph` with
  `AUTO` keeps the standalone C API's 64-bit accumulator. Explicit dtypes
  take precedence in either interface. A borrowed Menudet map reports the
  resolved backend, including system math on WebAssembly.

* With `B2ND_EXEC_STAGED_WORKERS_API`, whole-array expressions such as
  `x - mean(x)` can use workers within a stage. Stages run in dependency
  order. The executor checks all bindings and budgets before reading data,
  preserves fixed reduction trees and keeps ordered reductions and generic
  callbacks serial. Final output is a disjoint resident view, possibly
  strided. A serial single-chunk expression can reuse its decoded input.
  Parallel stages may decode the input again. Counts include rereads.
  A row scan limits workers when it can keep all column chunks cached.
  Task and scratch figures are peaks across stages.
* For elementwise compressed output, C can hand an encoded buffer to an
  in-memory chunk directly. Frames and highly compressed chunks reuse the
  temporary buffer. Compare fresh output with a caller-provided `out=` using
  `python bench/menudet-engines.py --allocation-control --operands blosc2 --codec blizz`.
  The control matches the codec, level, chunk and block sizes for each pair.

* Stored scalar, dictionary and UTF-8 column membership uses `b2nd_isin`.
  It reuses the grouping hash table for candidates and the existing
  bounded column reader. Python binds exactly representable literals.
  C reads projected rows in view order and skips deleted rows. Variable-length Python
  objects keep Python equality. Nulls and data NaNs remain distinct.
* Nullable predicates count the unknown channel over live rows with a
  masked native sum. Column null counts use a validity reduction or the
  difference between live rows and non-null rows from `b2nd_group_reduce`.
  That request can count variable-width UTF-8 values without decoding
  Python strings. A fixed-shape sentinel column reduces each row first.
  The resulting one-byte flags also feed the native count. Native Python
  `None` cells keep their object identity test.

* String expressions now lower embedded statistics, casts and positional
  arguments through the shared graph adapter. A scalar reduction applies
  an outer slice to the broadcast inputs. A partial reduction applies it to
  the result. For example, `x - mean(x)` on a stored float64 array submits
  two stages in one call and retains just the eight-byte mean between stages.
  NumPy receivers keep integer means during integer variance and clamp a
  negative variance divisor to zero. Blosc2 methods keep their signed
  correction. The C executor converts to complex precision in the bounded
  map workspace and converts integer moments in batches using the same
  vector loops as array casts.
  The graph node's `array_statistics` flag selects the array receiver's
  handling of empty groups, integer results and degrees of freedom.
  Both conventions are tested by the standalone client. Empty and invalid
  counts are reported independently of IEEE status. Type inference no
  longer runs a sample integer variance on a dummy array. This removes
  spurious empty-group warnings and duplicate complex conversion warnings.
  Half-precision moments retain the wider intermediate. For 250 repetitions
  of 1 through 8 this gives the exact variance of 5.25 in place of 5.246.
* NumPy 1.26 can choose a dtype based on the **value** of a reduction
  scalar. When that decision is needed, the binding obtains the scalar
  from C and binds the remaining map as a second native request. No array
  arithmetic runs in the binding. A maximum at position 411 can require a
  wider subtraction than a maximum at position 3 on the same int8 array.
  NumPy 2 uses one staged request for these examples.
* Stable ordering and index summaries preserve native extended precision.
  The order key uses two 64-bit words per wide component, ignoring x87
  padding. Spill and resident paths share the same projection. On Linux
  Arm64 the ordering checks include adjacent values beyond double
  precision, signed zeros, subnormals, infinities and NaNs, both byte
  orders, complex keys, reversed views and forced spill.
* Fixed-shape table summaries and row transforms bind the stored column
  directly. Integer selectors, slices, reversed axes and singleton axes
  preserve their logical order. The selected reader projects live rows
  before a metadata-only reshape, so a flattened norm or arg-extremum
  doesn't need a resident copy of the input column. Non-default scalar
  column axes use the same live-row projection on fixed-width storage.
* Platforms with a wider native `long double` also use
  `b2nd_eval_extended` and `b2nd_select_extended` for arithmetic,
  reductions, scans and compaction. These reuse the graph node encoding,
  selected readers, conversion routines and selection writer. MiniExpr
  components stop at double, so these requests run serially against
  the C library in tiles of 128, with one complex value per node and
  lane. Stored maps use the same 64 MiB staging threshold as explicit
  outputs. Complex extrema return actual input values, correcting the
  old infinite initial values with NaN imaginary parts. Complex moments
  use squared magnitudes. Arithmetic means of opposite-endian inputs
  return native-endian values as in NumPy. Public `reciprocal` retains
  its existing meaning of `1.0 / x`.
* Explicit numeric products and product scans of byte strings or Unicode
  bind a text reader. It parses each requested tile with NumPy's conversion
  rules, including Unicode decimal digits, then supplies numeric inputs to
  the native reducer. This language-specific parsing belongs to the binding.
  Arithmetic, prefix state and chunk traversal stay with the native request.
* The old chunk evaluator and its backend switch have been removed for
  built-in expressions. The `ne_evaluate` alias uses the resident execution
  path while retaining caller name lookup and scalar short circuits. The
  Python chunk iterator remains available to arbitrary UDF callbacks.
* `b2nd_compare_utf8` compares the stored offsets and UTF-8 bytes directly
  for scalar, column and one-dimensional string comparisons. Table
  bindings pass validity sidecars and null sentinels. Both regular and
  broadcast inputs share the grouping reader's 65,536 row and 4 MiB
  per-column tile limits, with an exception for a single larger value.
  Embedded NULs participate in comparisons. `b2nd_factorize_utf8` also
  reuses that reader and the grouping hash table to return alphabetical
  ranks or persistent first-occurrence codes. Each call decodes just
  the new vocabulary for Python. The hash table checks full byte equality.
  The compression-only installed consumer tests stub dispatch for the
  comparison, mask-position, row-marking and index quantization calls.
  `b2nd_eval_utf8` prepares typed MiniExpr formulas, expands one bounded
  tile to UTF-32 and writes Boolean/numeric results directly or repacks
  text into a new compressed byte blob and offset array. Cached widths are
  local to the request. The conversion budget defaults to 64 MiB with a
  single-row exception. `b2nd_unpack_utf8` handles explicit-width casts
  and maximum codepoint sizing. NumPy's StringDType packing and decoding
  of Python str objects stay at the Python boundary.
* Table multi-key ordering now binds resident keys to
  `b2nd_argsort_views`. A stable descending pass keeps equal strings tied,
  so secondary keys and row order decide ties. Null indicators precede
  value keys. Last-axis sorting uses the source thread allowance to sort
  independent rows. For small 2-D chunks it reuses a private decoder only
  when the entire row of chunks fits the budget after sort scratch.
  Resident arrays and callback-provided records use the same last-axis
  sorter through `b2nd_argsort_records`, including nested records, byte
  strings and reversed strides. A resident sort needs one row of radix
  scratch (16 bytes and at most one numerical field per element).
  Compressed rows can spill on desktop platforms. On WASM, a row that
  exceeds the compressed sort budget must fit resident memory together
  with its output and scratch. Object comparisons can call user methods
  and remain with the object provider. Sorting rejects a destination that
  would replace the input file, including when a full index is reused.
* Index builders submit resident runs to `b2nd_order_run`. Stored runs
  use `b2nd_merge_index_runs` with two input windows and one output
  window sized to the destination chunk. Equal keys use original row
  positions as the tie-breaker, including NaNs and missing dates.
  Independent workers sort contiguous ranges and merge disjoint output
  intervals. Python manages the sidecar files and external run lifetimes.
* `b2nd_index_lookup` handles bucket, partial, FULL and OPSI queries,
  including FULL append runs, in-memory arrays and remote span readers.
  It reads candidate keys before requesting matching IDs, excludes the
  sorted tail of NaNs and NaTs, and returns row-order positions or a
  bucket mask. The binding holds the C result as the NumPy array owner.
  At most 1,024 chunks contribute to a batch. Decoder caches share 64 MiB
  or one chunk per input for larger grids. Only stored or resident sources
  can run on parallel workers. Remote callbacks stay synchronous. The
  former Cython index module and its Python query pools have been removed.
  `b2nd_index_quantize` rounds bucket keys down and leaves both zero signs
  equal. Older buckets can contain a negative subnormal for negative zero,
  so lookup includes that bin. Bounds retain fractional parts until the
  inclusive and exclusive integer limits have been resolved. A text key
  too long for the indexed field uses the ordinary text comparison.
* `b2nd_mask_positions` collects physical row IDs and provides an early
  exit for sparse gather probes. `b2nd_mark_rows` writes only touched mask
  chunks. Sorted positions need one chunk buffer. Unordered positions
  need one extra copy of the IDs. Stored Boolean array indexing binds the
  mask directly to the C selection reader, including non-aligned blocks.
* `b2nd_summarize` builds multiple levels over one column, including
  segment boundaries that cross physical chunks. A Boolean validity mask
  or typed null sentinel excludes nulls before checking NaNs. Indexed
  table min/max fold only the summaries below the live watermark, then
  read the remaining live values. `b2nd_summary_candidates` selects
  segments without expanding all extrema in Python. Expression and explicit
  validity callbacks are synchronous input providers. Complex columns
  have lexicographic summaries for the automatic table index.
* Column frequencies, unique values and live arg-extrema use
  `b2nd_group_reduce`. A request with no keys tracks the logical position
  of each live row before applying column validity. Counts sort by descending
  group size with stable first-occurrence ties. A single Boolean min or max
  stops on the first decisive value. Numeric sum, mean, standard deviation
  and extrema use the array reducers, including on filtered views. Empty
  filtered extrema raise without a separate count pass. A read or arithmetic
  failure is no longer retried by a Python loop over the same column.
* Fixed-shape column reductions bind the stored matrix directly. A dense
  prefix is a slice. For reordered, filtered and nullable rows,
  `b2nd_project_rows` borrows the ordered physical positions, translating
  up to 256 offsets at a time. In-band null detection reduces a comparison
  over the item axes. Physical predicates follow the sorted view order.
  Row transforms use the same array reducers. `b2nd_norm` accepts vector
  and matrix orders with double accumulation. Singular-value norms use
  incremental QR and the covariance sampler's one-sided Jacobi rotations.
  The triangular workspace depends on the shorter matrix dimension k,
  with k(k+1) doubles for real inputs or 4k(k+1) for complex inputs. The
  wrapper allows 64 MiB. An oversized workspace raises MemoryError before
  reading matrix data. Empty positive maxima follow the NumPy 2.3 change.
* Basic selections now bind slices, dropped dimensions, broadcast inputs and
  record fields directly to C. A shared cache budget covers all compressed
  inputs. User-provided or remote readers supply data at the callback boundary.
  Reversed reductions previously returned identities for some nonempty slices.
  A masked source is called at most once per tile for a direct predicate.
  The mask excludes inactive positions from the read. Plain min and max can
  retain the packed order because they do not return positions. Other
  reductions and maps restore the original positions in the tile buffer.
  Proxy fields can use the fetched cache directly. Read-only and bounded
  caches retain ownership of fetching and eviction. Selected callbacks see
  the projection of each operand, including broadcast dimensions.
* SUMMARY index segments, BUCKET candidates and partial exact row sets bind to
  `b2nd_select_views` in one request. A borrowed, sorted vector of segment
  IDs describes the candidate domain. Readers map at most 256 offsets at
  a time, including a short final segment. Matches retain absolute positions.
  Chunk-local buckets can straddle two logical segments. C includes each
  segment once and rechecks the predicate. Indexed vector reads cache a
  physical block per input, including fixed-width string comparisons.
  Table masks are limited to the exposed column extent. A remote or
  bounded proxy supplies requested values through the source callback.
  Fixed-width text readers accept the same borrowed storage callbacks.
  C compares the fetched data and propagates the original read error.
  Remote read exceptions propagate without replaying the predicate.
  Nullable table queries no longer unpack candidate masks in a Python
  chunk loop.
  Compound field predicates can bind reduced scalars. The Python segment
  pool and the separate full-mask scan have been removed. Query cache keys
  distinguish rebound fields and skip independently mutable sources.
  Selection binds weak comparison scalars at the input precision and
  supports empty domains. Both arms of a conditional use the same scalar
  binding rules as a binary operation. Full maps retain explicit compiler
  and accuracy settings on the typed graph.
  Exact matches and sorted records share one C sparse read per output
  batch. Ordered positions coalesce adjacent selected blocks into a slice,
  with at most a chunk of gather scratch. Unordered positions retain
  duplicates and order, sorting up to 65,536 positions at a time.
  The coordinate cache stores unsigned IDs. Both cold and warm argsorts
  now expose signed int64 positions. Ordered selection plans the filter
  once and can reuse the same positions for sorted records.
* Public `clip` and `logaddexp` build composable expressions. The former
  applies the lower bound first and preserves the input dtype. For 8-bit
  integer inputs the latter now computes at the declared float32 precision.
  The earlier Python callback rounded through NumPy's float16 loop.
* Explicit map destinations can change dtype or broadcast the result.
  The checked native cast finishes before the destination is touched.
  Staged data above the resident limit uses a temporary mapping. Stored
  maps with stateful Python postfilters request the original physical
  regions, including repeated calls when output chunks split an input block.
  Legacy evaluation options are checked at the public boundary.
* Datetime and timedelta comparisons, addition and subtraction bind int64
  counts. Unit promotion and missing values are explicit in the graph.
  Calendar months use Gregorian year lengths. The same C dtype parser
  checks array inputs and compressed sinks. Stored byte offsets are 64-bit
  even on WebAssembly, where resident buffers remain address-space limited.
* Complex sum, product, first-index extrema, truth, variance and standard
  deviation share the typed map and reduction executor. Complex variance now
  measures squared magnitudes about the mean, so `[1+1j, 3+3j]` gives real
  variance 2. The old Python decomposition returned `2j`. With a real
  accumulator the real part sets the mean. Masked arg-extrema count the
  retained positions in logical order.
* Graphs retain float16 rounding between maps and before reductions, and
  round both complex components independently. The planner splits the graph
  at those boundaries. A worker reuses an 8 KiB work area for all rounded
  intermediates. Weak Python scalars bind at each use to the appropriate
  half or complex precision. MiniExpr also preserves complex arithmetic
  for weak scalar captures in standalone kernels. Its float64 extrema
  reader avoids a spurious invalid flag from the seed's low word.
  Floating truth reductions still inspect trailing signaling NaNs after
  the Boolean result is known.
  The binary `complex(real, imag)` constructor writes each component
  separately, preserving signed zeros and infinities without arithmetic.
  The `reciprocal` ufunc retains integer truncation in expressions and
  under NumPy dispatch. Integer string results previously had an incidental
  float64 container. The Python `blosc2.reciprocal(x)` API still returns
  true division, as documented.
  A sum of byte-swapped int32 true division now agrees with native-endian
  int32 division, including the float32 result.
* Sums, products and scans convert between real and complex values in C
  scratch tiles. An explicit integer accumulator for mean preserves modular
  summation and returns a float64 quotient. Integer variance and standard
  deviation use that convention for both the mean and squared deviations.
  Boolean accumulation uses logical OR. Floating-to-integer statistics
  truncate and clamp selected values at the requested width.
* Reductions bind byte-swapped complex views and treat fixed-width string
  truth as a comparison against the empty string. A matching destination
  keeps its direct sink. For another numeric dtype, the result stays private
  until diagnostics have run. Masked degrees of freedom use the selected
  count even when the denominator is zero or negative.
  The former Python chunk reducer, moment decomposition and prefix loops
  have been removed. Slices and whole-array requests use the same typed
  reductions. A nonfinite correction uses a second native graph operation
  so the underlying moment kernel still receives a finite parameter.
  Supplying the private `_require_native=False` no longer selects a separate
  reduction implementation.
* Stateful Python postfilters retain physical chunk traversal on both
  disk-backed and in-memory scans. The callback adapter supplies a strip
  of chunks for the current group, including padded edge blocks when the
  original reader included them. The C executor owns the prefix state.
  The execution report includes the peak strip size. Irregular callback
  selections can require the selected input to be held for reuse. Ordinary
  variance reads each filtered value once. A filter that changes the value
  on the second read will see fewer calls than with two-pass variance.
* The C view binder checks signed strides, field offsets, byte order and
  allocation extents. It widens IEEE binary16 on read. Half results use
  nearest-even rounding after float32 arithmetic. Moment estimates may
  differ in the last bits from half-precision intermediate arithmetic. Prefix
  state rounds after every step, including across chunk and tile boundaries.
* Numeric array conversion uses the same packing code as matrix panels.
  Full aligned chunks can keep block order. The C writer visits only logical
  values in padded chunks. A validated NumPy `astype` receiver can write a
  selected resident result through the same conversions. Floating values
  outside the range of the intermediate integer truncate and saturate, with
  NaN mapped to zero and one invalid flag. Byte and short casts narrow from
  signed int32. NumPy's out-of-range values vary with the platform and layout.
  Text, structured fields and calendar unit conversions keep their dtype
  conversion semantics. Reopening an input path as the conversion destination
  fails before the file can be replaced.
* Compressed maps and Boolean compaction use the same selected views for
  record fields, resident arrays and independent chunk grids. The callback
  sink aligns mixed-width inputs even on odd tiles. Automatic power
  reductions use system math on Apple to avoid Accelerate reporting a
  spurious divide-by-zero for zero raised to a positive integer.
* Blizz and BYTEDELTA participate in native storage execution. The C map
  writer stages a chunk when the output codec needs the complete block.
* Reducing a single-arm query over all selected values uses a C mask.
  Arg-extrema count positions in the compacted sequence. Empty filtered
  means and extrema retain their public errors. Sliced scans use the
  selected domain. String scans with powers use moderate lowering to keep
  speculative reciprocal flags out of observable floating-point status.
* Stable last-axis ordering now uses the same fixed-width projections as
  1-D records. Rows that exceed the workspace budget merge temporary runs
  straight into the destination. The full-index path merges sorted sidecars
  and refines equal keys in C, retaining row order on ties. A shared record
  cache limits repeated decodes for many small groups. Contiguous windows
  on a single ordered index remain direct reads.
* Ramps and diagonals use C block writers, including configured kernels,
  sparse diagonals in opaque storage dtypes and buffered Blizz or DELTA
  output. The flat generator preserves the chunk-relative traversal of
  native complex ramps with `c_order=False`. Real ramps and byte-swapped
  complex inputs retain global indexing. Byte-swapped complex linspace
  now works with the same native-order result as arange. Python still
  consumes user iterators in order and converts scalar fill values.

* Matmul, outer, vecdot and arbitrary-axis tensordot now bind typed views
  into one C panel planner. It handles promotion, conjugation, mixed storage,
  leading broadcast dimensions and immediate compression into the requested
  output. Float32/64 and BF16 projections retain specialized kernels. Each
  registered Python storage callback runs on the requesting thread. The old
  Python contraction loops, Cython block kernel and threadpoolctl dependency
  have been removed.
* Transpose, permutation, diagonal extraction, reshape and broadcast bind
  a raw view to the C storage writer. Axis-aligned spans reuse a decoded
  block across values. A writer stages one destination chunk and bounds
  source caching separately. The insertion-order reshape option keeps the
  old rule of reading a contiguous sequence from each chunk origin.

* `CTable.sample` uses `b2nd_sample_rows` with the root PCG64 stream.
  It samples without replacement and returns the chosen rows in physical
  order. The selection takes one bit per live row and reads the validity
  mask in spans. The dense partial shuffle also stores one swap per chosen
  row. Across the two algorithms, all 330 cases matched NumPy, including
  deleted rows and the 10,000-row boundary.
* Array random sampling uses one SeedSequence reservation per call. This keeps
  an externally supplied root's child count observable. C mixes each child
  seed, runs PCG64, samples, packs and compresses. There is no Python
  worker pool or per-chunk state list. A one-time NumPy probe selects fused
  rounding. Scalar parameters include singleton vectors, as at the checkpoint.
  All public distributions, choice with replacement and global permutations
  have C entry points. Choice binds an in-memory population and optional
  probabilities. Whole-array permutations use one full scratch array.
  Registered storage callbacks use the synchronous chunk writer.
* Established exact PCG64 examples for uniform, integer and normal draws
  retain their sequences. Other distributions guarantee repeatability for a
  fixed build, seed, call sequence, shape and chunk grid, independent of workers.
  A macOS comparison of 276 outputs found exact agreement with the previous
  wheel, including nested seeds, narrow integers, normal, gamma, small
  Dirichlet concentrations, permutations and identity covariance. Correlated
  multivariate draws can differ because the portable Jacobi factorization
  chooses its own singular vectors. The covariance and mean remain the
  contract. Multi-element scalar-distribution parameters already failed
  the old size-one dtype probe. They are still rejected.
* Array and CTable grouping share one C request for all built-in aggregates.
  The executor binds record fields, per-column validity, live rows and UTF8
  offsets directly. It counts argument positions among live rows and keeps
  the first tie. Dense numeric bins can transfer to the hash table partway
  through a scan without rereading input. The dictionary vocabulary, output
  schema and conversion of Python objects stay with the binding. For user
  callables, C collects non-null values in row order and Python invokes the
  function once per nonempty group. This requires space for those values in
  addition to group state. `engine="numpy"` remains a compatibility spelling.
  The Cython groupby extension and Python per-chunk merge have been retired.
  Computed keys and computed aggregation inputs remain unsupported as before.
* Menudet logical partitions accept signed steps, inserted and dropped
  axes and independently chunked destinations. C evaluates intersecting
  groups and commits bounded output chunks. Authored DSL block groups still
  restart at each original chunk edge on irregular grids. Array bindings
  remain live even when operands use different chunk grids. LazyUDF retains
  one prepared kernel keyed by captures, types and execution policy. The
  cache never stores input arrays. Python callbacks remain explicit.
  An authored array used as another expression's input can supply selected
  values directly to C through `b2nd_bind_partitions`. The binding caches
  up to 1 MiB of output per producer in addition to kernel and input scratch.
  Reversed selections and block scalars preserve the original partition grid.
  For computed and generated table columns, one schedule binds stored or
  resident inputs. The leading batch dimension stays outside each row's
  coordinate system. Columns broadcast within a row. A projection maps live
  rows to storage before execution, including after deletion.
  Computed scalar expressions bind each numeric operand to the requested
  physical rows for display, sorting, gather and refresh. Materialization
  targets the stored column directly for numeric maps. Non-numeric conversion
  and expressions that require the complete domain can stage the result.
* Comparisons, prefix, suffix and containment tests on native fixed-width
  UTF-32 and byte strings supply Boolean tiles to maps, masks and row selection.
  Interior zeros are significant. Only trailing zero padding is removed.
  Active indexes still get the first opportunity to select matching positions.
* The C storage executor handles lane-local compressed results, original
  Menudet groups that coincide with storage blocks and input-free generators.
  Other layouts retain the authored groups through the C partition executor.
  Compression workers skip excluded predicate blocks and can leave wholly
  excluded chunks untouched for scoped CTable reads. The block mask includes
  padding in each chunk. When compression expands a chunk, the raw write
  reuses its completed blocks without re-evaluating the kernel. The previous
  Cython Menudet prefilter, private
  partial-reduction bindings and two reduction headers have been removed.
* On NumPy 1.26 array/scalar arithmetic and comparisons bind the scalar
  at execution with the dtype selected by its value and the other operand.
  The same scalar can have a different dtype at each use. The documented
  multiplication-chain optimization for small powers applies on both NumPy
  versions and may change last-bit rounding on 1.26. Complex division by a
  NaN now reports invalid where floating-point flags are available. Nested
  reduction scalars and complex sign retain their version-specific rules.
* Complex views require the alignment of a real component. This also admits
  valid WebAssembly arrays with 8-byte alignment for complex128.
* Expressions that resolve a constructor or inner reduction submit the
  resulting map to C. Basic reads can drop every dimension or insert new
  axes. Small integer ufuncs with binary16 output preserve integer
  subexpressions, evaluate the function in binary32 and round on output.
* The earlier uniform-dtype Cython compiler and its decoder/cache loop are
  also gone. Fixed-width string results use prepared Menudet partitions,
  including on NumPy 1.26. The JS backend remains available for explicitly
  requested WebAssembly DSL kernels. Other source kernels use the portable
  interpreter on WebAssembly. An unsupported JS request raises before writing.
  The loop, predicate, taxi and integer-hash benchmarks compare prepared
  kernels with LazyUDF on the same C executor.
* Mixed real and complex expressions now use the general MiniExpr map when
  the ordered complex spans cannot represent the expression. The same span
  code runs inside direct compressed writes. Individual operation diagnostics
  remain available for the ordered spans. General maps report the union of
  IEEE flags. Checked complex destinations and aliases stage results before
  publication. Reversed prefix scans operate on the selected domain even
  when a complex operand maps to real or Boolean output.

* The typed executor now owns resident and compressed graph scheduling,
  including configured kernels. The wrapper no longer maintains a pool,
  distributes jobs, merges region partials or borrows a private resident
  prefilter. Native worker calls participate in the wrapper's shutdown and
  codec-registration barrier. Postfilters use GIL-aware bounded readers.
* Nullable integer comparisons, nested two-arm selections, NaN and infinity
  fills, and scans over those maps use the same expression plan. A plain
  `out=None` no longer diverts an explicit reduction into a per-block
  Python merge. Empty extrema raise the public error during admission.

## Initial inventory

This is an initial family inventory, not completion evidence. The wrapper-wide
source audit, native feature additions, independent wheels, and calibrated
performance gates in [the migration plan](compute-migration.md) remain open.

| Family and public callers | Current execution ownership | Native target and remaining work |
| --- | --- | --- |
| `sum`, `prod`, `min`, `max`, `any`, `all`; NDArray/LazyExpr methods, expression calls, NumPy dispatch | Eligible real resident and compressed reductions submit one C request, including serial products, grouped outputs and explicit NumPy or compressed destinations; `chunked_eval` still calls `reduce_slices` when native admission declines | `b2nd_plan_from_graph`, `b2nd_schedule_create`, `b2nd_execute`; complete option/storage parity and performance qualification required before deleting remaining compatibility paths |
| `var`, `std`; NDArray/LazyExpr methods and expression calls | Real resident and compressed expressions use C VAR/STD, including Boolean array/expression masks, axes, floating output dtype and keepdims; other options retain compatibility routes | Existing VAR/STD nodes; remaining degenerate domains, unsupported dtypes and compiler policies, and full performance qualification remain open |
| `mean`; methods and expression calls | Real expressions use C MEAN and native sum/count finalization. With mean API v3, masked and unmasked Boolean and integer maps also accept signed or unsigned integer accumulators, and return float64 after modular summation. | Mean API v5 saturates selected float32 and float64 lanes for integer accumulation. Direct complex inputs support masked and grouped means in either complex precision. Same-precision complex addition, subtraction, multiplication and unary signs can map values before a masked or grouped mean. Compatibility routes and additional complex map operators remain open. |
| `argmin`, `argmax` | Typed roots run before legacy prefilters, including axes, explicit destinations, short and serial compressed inputs | First-index ties, NaNs, scalar axes and grouped outputs have representative binding coverage; basic sliced compressed inputs use a bounded reader and report indices relative to the selected domain. Unsupported dtypes and some policy overrides retain compatibility |
| `count_nonzero` | The public numeric NDArray call captures a nonzero comparison and submits one C sum. Numeric NDField inputs use a bounded C field reader. | Public tests cover the NDArray route and field values for scalar and grouped results. Unsupported field types retain compatibility. |
| Elementwise arithmetic, comparisons, functions, selections; operators, `evaluate`, `compute`, slicing | Typed graphs include eligible two-arm selections and bounded multi-input basic slices on independent compressed grids; `chunked_eval`, `fast_eval` and NumPy compatibility remain | Native whole-domain scheduling, source/sink support for every admitted dtype/layout, and broader predicate coverage. Real comparisons across compressed operands and their Boolean combinations can compact directly into compressed output, including multidimensional selections on independent chunk grids in logical C order |
| `cumulative_sum`, `cumulative_prod`; `cumsum`/`cumprod` in expression strings and NumPy dispatch | Eligible real scans and direct complex scans (including widening and narrowing) submit one C request, including compressed inputs, explicit axes, flattened NumPy aliases, initial identities, strided and exact in-place resident outputs | Appended native scan nodes; compressed writer coverage includes independent chunk grids; precision-changing scans use file-backed staging above 64 MiB for admitted explicit destinations. Destination callbacks run through their registered array write path after native arithmetic and diagnostics. Complex exponential is supported on the mapped native path. Additional complex map operators, source callbacks and execution policies still need compatibility coverage before retiring the scan loop |
| `sort`, `argsort`, LazyExpr ordering | Index-assisted ordering, then stable C ordering for fixed-width real and text keys, including filtered positions and temporary-file runs above the scratch budget | The measured single-key spill case is accepted. Adjacent byte and Unicode keys can be gathered in one bounded read, including fields wider than 128 code units. Half, temporal and complex keys use native stable projections, including opposite-endian fields and disk-backed runs. In-memory ordering can keep the GIL for WASM and Python-backed codecs or filters. Performance qualification remains open |
| `empty`, `zeros`, `ones`, `full`, `eye`, `arange`, `linspace`, like variants | Eager interpreter float and integer ramps use C affine construction. Native eye visits intersecting diagonal chunks and preserves special zeros elsewhere | Fixed-width empty, uninit, zeros, ones, full, nans and their public like variants already delegate to C. Variable-length repeated UTF-8 fills build offsets and bytes in C. Prepared lazy ramps, configured eager ramps and numeric diagonals can materialize with the C generator writer. The native generator writer keeps the GIL for Python-backed codecs and filters and on WASM |
| `blosc2.random.default_rng` and `Generator` methods | C produces and compresses eligible uniform PCG64 draws using the existing child seed states. Other methods draw values with NumPy. | Migrate other distributions and stateful operations with the existing stream compatibility contract. |
| `matmul`, `tensordot`, `vecdot` and related linalg operations | C owns eligible compressed integer products and equal-dtype float32/64 matmul views, including leading batch broadcasting, strided resident inputs, promoted vectors and resident/compressed combinations. Floating vecdot and rank-2 one-axis tensordot reuse the view executor. | Complex/mixed dtypes, general contractions, custom storage/callback contracts and wider family closure remain open; see the second floating linalg batch below. |
| FFT family | `fft.py` functions currently raise `NotImplementedError` | Record as unsupported baseline API; no existing successful operation to migrate |
| Menudet/DSL, LazyUDF | The C scheduler sizes eligible borrowed maps. Other typed and legacy paths still use Python partitioning or the optional JS backend. | Complete scheduling and settle the remaining backend contracts. |
| CTable computed/nullable columns and containers | Feed expression routes and specialized container implementations | Follow nested callers, null masks, query/index pushdown and output ownership; family audit remains open |
| `group_reduce`, `CTable.group_by` | C owns eligible bounded unsigned-key counts and table sizes. Other calls retain Python strategy selection and the specializations in `groupby_ext.pyx`. | Complete C planning and aggregation with the existing null, key order and aggregation semantics. |
| Explicit Python callbacks/UDFs, prefilters/postfilters | User Python code executes in Python | Preserve callback contract; native scheduling does not make arbitrary callbacks native numerical code |
| Retrieval and object conversion, including `fromiter` | Python consumes user iterators and binds Python objects to storage | Preserve iterator and object lifetimes; classify materialization separately from numerical work |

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
`b6de7144f70085dee091a227307c372d4df14fec`, paired with miniexpr
`3a611c152f86370a183de70b60bc8c8390f22224`. Python pins both revisions.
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

Ordered prefix sums and products now use appended public scan nodes. C-Blosc2
traverses bounded tiles, schedules independent axis groups, and carries each
group's prefix across tiles. Miniexpr's `me_scan_span` computes the prefixes
within a tile, preserving the first value's bits. No-axis native scans flatten C order;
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
entering Python evaluation. Admitted scans publish callback-backed destinations
through the registered array writer after checking numerical diagnostics.
Cumulative compatibility routes report `compatibility-python-scan`.

## Multidimensional destination follow-up

The C-Blosc2 compressed writer supports multidimensional destinations.
It visits independent reduction groups in destination chunk order.
For scans it visits all chunks along the scan axis while retaining prefix state
for the groups in one transverse chunk. The output budget covers the chunk,
compression buffer and scan prefix states. The native writer still uses one
worker and preserves completed writes on late errors. The storage reader
gathers strided spans within each decoded block instead of looking up the
cached chunk for each item.

Ordinary reducers can bind matching compressed `out` arrays through the same
native admission path. Empty domains with C-supported identities and statistics
with no output groups can also reach the core. Resident Boolean masks bind
directly for native statistics. Reductions and scans can prepare C plans for
the supported compiler and math policies, with the effective policy in the cache
key. Custom compiler options and unsupported dtype/policy combinations retain
compatibility routes.

## Selection, ordering and statistics checkpoint

A fixed-width field reader caches one decoded chunk per source. Numeric maps and
statistics use it for basic slices on independent compressed grids. Two-arm
elementwise selection can enter typed evaluation.

Ordering refines numeric keys stably in miniexpr. The bindings preserve index
precedence, the implicit record tie breakers of argsort, and the named-key
stability of sort. Under the default interpreter policy, floating arange and
linspace use C affine construction. Integer arange uses exact integer captures.
Native eye schedules diagonal chunks and skips zero-only blocks within them.
Explicit compiler policies retain their existing constructor routes.

Finite negative ddof is eligible for native moments over nonempty reduction
domains. Unmasked moments on native platforms also support zero and negative denominators.
Scalar and grouped results preserve the public division and square-root diagnostics.
Empty reductions and masked nonpositive degrees of freedom retain compatibility scheduling. General floating-to-integer means still need native conversion and warning contracts. Local comparisons confirm
that nonfinite float conversion depends on the platform and accumulator width.
The calibrated performance gate remains open for these families.

## Compressed selection and ordering

Basic slices project the requested domain onto each compressed operand, including
singleton broadcast dimensions and negative strides. Execution reports include
per-source chunk decodes. Scan indexing still applies after accumulation.

A one-dimensional comparison against a numeric literal, or a predicate combining such comparisons on the same input with `&`, `|` and `~`, can compact matching
values or logical positions in source order. Index plans and cached coordinates
retain precedence. Supported LazyExpr ordering sorts the selected positions by
the requested fields. The ordering scratch budget covers key buffers and a
decoded chunk. The returned permutation still needs eight bytes per match.
Larger sorts use temporary files, and large record results gather in bounded
batches into compressed storage.

The performance workflow records individual warm ratios and upper confidence
bounds for masked integer mean, structured argsort and a short strided map.
The observation threshold is 5% per case. Approving a runner profile still
requires independent A/A and held-out evidence.

The final external merge writes positions into the returned permutation. The
3.2-million-element int64 spill case was accepted at 428 ms locally, about 7%
above its checkpoint median. The 5% observation budget still applies to other
workloads.

For an integer-accumulator mean, a two-sided range mask over the same float32
or float64 input proves that the selected values are representable. C applies
the mask before the checked cast, sums in the accumulator width, and divides
by the selected count. Arbitrary floating inputs retain the public conversion
and warning behavior for NaNs, infinities and out-of-range values.


On native platforms, direct complex64 and complex128 scans carry both
components across tiles and chunks in logical NumPy accumulation order.
Direct complex scans can request either precision. Miniexpr converts before
accumulation and keeps cast diagnostics separate. Warning-sensitive scans and means stage admitted explicit outputs before publication,
using a temporary file mapping above 64 MiB.
The binding selects product rounding for the accumulator dtype.
The binding detects fused multiplication for the installed NumPy loop.
Rechunking either operand or destination preserves the result. This intentionally
changes complex products that previously combined independently scanned chunks.
Direct complex means maintain separate pairwise sums and a selected count per
group. Native scans and means can run up to 16 same-precision complex additions, subtractions, multiplications or unary signs before accumulation. Miniexpr records each operation’s floating exceptions, including on lanes discarded by a mean mask. Configured JIT and WASM retain compatibility paths. The complex benchmark cases cover 32-item and multi-chunk
inputs for each operation and dtype.

## Python reduction and scan cleanup

The shared-core build sends admitted resident and compressed reductions to
C-Blosc2. The former Python pool for resident reduction slabs has been removed.
The shared pool still serves maps and bounded compressed readers.
An explicit graph request for `all(x)` on a compressed array with a Python
postfilter can still partition reads and combine partial results when parallel
reductions are enabled. The native storage reader declines that callback.

The public scan spellings share one native dispatch. The Array API methods
require an axis for a multidimensional input and can prepend an identity.
The NumPy spellings flatten by default. Checked precision-changing scans stage
explicit destinations in memory or a temporary file mapping. A cast exception
leaves the destination untouched. Additional complex map operators, callback-backed sources
and WASM floating-point diagnostics still require compatibility coverage. Real scans can run natively on WASM when all floating-point diagnostics are disabled.


One- and multidimensional selections can bind several compressed operands or fixed-width
fields on independent chunk grids. The compactor preserves logical row order.
Stable ordering can refine fixed-width byte strings and Unicode strings by
code unit, including wide keys and opposite-endian Unicode. Opposite-endian
integer fields refine by byte significance, respecting signed leading bytes.
Variable-length UTF-8 fill
constructors generate int64 offsets and repeated encoded bytes directly in
compressed storage, including fills that cross a chunk within a code point.

One-dimensional scans and unmasked mean, variance and standard deviation can
bind a single postfiltered source to the serial C scheduler. The reader keeps
one physical chunk across tile boundaries, preserving callback order and
avoiding repeated calls on the same block. Explicit destinations receive the
result after successful execution. Scans over multidimensional sources with
stateful Python postfilters stay on the existing evaluation path for both
in-memory and file-backed arrays. This preserves callback order and invocation
counts without adding a temporary file for decoded input chunks.

Zero-length reduced axes retain the public empty-array exception for unmasked
statistics. Masked empty groups use native finalization when the historical
denominator broadcasts to the requested result shape. The binding delivers
the division warning before writing an explicit destination. Masked layouts
whose historical keepdims broadcasting expands the result retain compatibility.

Typed plan preparation forwards the compiler executable, flags, cache directory,
trace and compiler-output settings to miniexpr. Plan caches distinguish these
task-local choices. Mean, variance, standard deviation and cumulative operations
also accept scoped per-call overrides. Configured host JIT runs are covered by
checking native execution and artifacts in two independent cache directories.

Compressed predicates may broadcast lower-rank and singleton-dimension operands
into the selected array’s logical shape. The compactor keeps the GIL on WASM
and when registered Python codecs or filters can run. Stateful postfiltered
selection inputs still use compatibility evaluation.

Floating inputs with an integer mean accumulator retain the host NumPy conversion
for values outside a proven range. Invalid conversions produce one diagnostic per
reduction across chunks, including when a NumPy error callback is installed.
Typed complex scalar operands, conjugation and division can feed native scans
and means. Division uses the installed NumPy loop's contraction choice and
reports exceptions before publishing an explicit scan destination.
On WASM, direct same-precision real scans can also run under active error policies
when the installed NumPy accumulator reports no floating exceptions for that operation.

Sorting can gather ordered records into a compressed destination in bounded batches
while holding the GIL on WASM or for Python-backed codecs and filters. Arrays with
Python postfilters and destinations with Python prefilters retain compatibility
materialization to preserve callback traversal.

## Saturating integer means

The mean API revision 5 keeps the original float32 or float64 map up to the
masked integer accumulator. It truncates selected lanes, clamps out-of-range
values and infinities, and uses zero for NaN. It reports conversion invalid
once, separately from map and empty-group diagnostics. Integer summation wraps
at the requested width before the float64 division. An int8 mean of
`[300.0, NaN]` returns `63.5` and reports invalid conversion.

The public native-first tests cover resident and compressed inputs, a lazy
range mask, grouped outputs and callback coalescing. The standalone installed
C client checks the exceptional example through graph and prepared-expression
plans with one and several requested workers. Miniexpr span tests cover all
eight accumulator dtypes and run with float-cast-overflow sanitization.

Whole-domain calls admitted by the matched executor use the new contract.
Compatibility routes still include unsupported slices, layouts, output dtypes,
compiler policies and older dependencies. They retain the host conversion
when they fall through to the Python sum/count path. The Python NumPy-function
dispatch shares the public array mean for Blosc2 arrays.

## Complex exponential maps

Complex reduction API revision 8 admits same-precision complex64 and
complex128 exponentials nested in otherwise supported maps. The standalone
graph executor reports exponential exceptions in map slot 8, independently
of ordered accumulation and mean division. The installed-client case covers
resident and compressed inputs with grouped means and ordered scans at
one-item tile boundaries. The Python binding tests cover a nested conjugate,
warning order and staged destinations. A zero-initialized C schedule rounds
products separately in multiplication and division. Python keeps its existing
NumPy contraction probe for division.

The scaled exponential uses software map flags in miniexpr, including on
WASM. Python still excludes complex reductions from this native route on WASM
because the surrounding complex arithmetic needs its own diagnostic coverage.
Generic miniexpr exponential backends and Python compatibility routes retain
their existing implementations.

## Matched-stack qualification

The numerical stack uses miniexpr `22e495d8`, C-Blosc2 `4bc145a0`, and the
Python binding at `9244de06`. C-Blosc2 `e4428bdd` adds a test fixture
initialization fix for GCC on Linux without changing library sources.
The independent macOS arm64 wheel passed 13,547 default tests and both heavy
scans. The installed-header C client passed on macOS, Linux arm64 and
Emscripten. The miniexpr boundary test passed under float-cast-overflow
sanitization on macOS and Linux arm64. The locally built Pyodide 314 wheel
passed the exceptional mean test, 31 scan tests, and both runtime certification
scripts under Node.

The six existing guards are measured against `e114ded1` with 32 paired
blocks per OS. On macOS, the largest upper confidence bound for the
candidate-to-baseline ratio was 0.987 for two-input selection, below 1.05.
Five guards passed on Linux arm64 in Lima. Selection had a median ratio of
1.249 and an upper bound of 1.298 against the historical baseline. The starting
checkpoint also missed that guard (median 1.208, upper bound 1.222). Against
the checkpoint directly, this stack had a median selection ratio of 0.990 and
an upper bound of 1.010. The historical Linux arm64 selection gate remains
open.
The new-kernel samples cover resident and compressed inputs at 32 and
262,144 items. They are separate from the six release guards.

Windows and additional desktop CI configurations remain unverified for
this stack.

## Selected-source execution

Basic slices that combine compressed arrays with strided resident views use
the same bounded C request as all-compressed slices. Compressed inputs retain
their independent chunk grids. Unmasked sliced means with an integer
accumulator use the native reducer on that route, including saturating floating
conversions and deferred publication of a compatible resident output.
Masked slices, advanced indexing and unsupported destinations still use
compatibility execution.

## Milestones 4 and 5

| Route | Native coverage added | Open routes |
| --- | --- | --- |
| Reductions and scans | Basic-slice real means use the selected reader with floating or integer accumulation and compatible Boolean array/expression masks. Compatible bounded NumPy destinations, including aliases and strided views, publish after diagnostics. | Advanced and unsupported slices, empty selections, and remaining reduction or scan dtype, layout and compiler combinations. Stateful multidimensional Python postfilters retain their callback traversal. |
| Elementwise evaluation and selection | Mixed compressed inputs and resident basic views can run in one C request. An inner chunk stripe is cached within the combined 64 MiB decoded-cache budget, including wide and reverse basic slices. | Remaining elementwise and WHERE fallback routes. Stripes larger than the budget can still require repeated decoding. |
| Ordering | Plain real numeric NDArray argsort can write stable last-axis positions in bounded slabs for large outputs. Small results use resident ordering, including persistent destinations. The radix implementation skips invariant bytes before histogramming. Existing indexed, filtered, text and spill routes retain their policies. | Other multidimensional key contracts and broader large-output performance qualification. |
| Constructors | Native C diagonals cover float16, complex64/128 and explicit byte order for eligible default or interpreter policy. | Remaining ramp and diagonal fallback routes for unsupported dtypes, insertion order, and compiler and storage policies. |
| Linear algebra | C owns batched equal-dtype compressed integer matmul, including broadcast batches, frame-backed inputs and independent grids. Compatible 2-D tensordot calls reuse matmul. Equal-width integer vecdot tries the mapped sum and retains its reduction fallback when native admission declines. | The second floating batch adds strided resident inputs, broadcast batches, promoted vectors, vecdot and compatible rank-2 contractions. Complex/mixed dtypes, general contractions and custom storage/callback paths remain open. Outer still uses the general tensordot loop; diagonal uses indexed retrieval, and permutation adapters still traverse layout chunks in Python. These adapters do not close the whole linalg family. |
| Random generation | C owns eligible PCG64 draws for `random`, scalar-parameter `uniform`, 32/64-bit signed and unsigned `integers`, `normal`, and float32/64 `standard_normal`. Uniform `random` uses parallel block prefilters in N-D, including clevel zero, padded blocks and partial edge chunks. Unsupported prefilter configurations and other native samplers generate independent chunks concurrently, packing valid logical samples into blocked storage. Their two worker buffers share a 64 MiB limit. Python supplies NumPy SeedSequence child states and matches the installed NumPy's affine contraction policy. Seed, call order and chunk grid reproduce the previous samples independently of worker count. | Native seed derivation, scalar outputs, smaller integer dtypes, array-valued distribution parameters, unsupported compression settings, other distributions including binomial, permutations and mutating RNG calls. Float32 standard-normal draws with fewer chunks than compression workers retain the faster NumPy route. |
| Menudet/DSL and LazyUDF | Eligible full-domain borrowed maps use C automatic tile sizing and a worker limit. The binding reuses specialization across worker limits and changed operand values. | Other logical partition, backend and artifact routes. Explicit Python UDF callbacks retain their callback contract. |
| Group reductions and tables | Native uint8/uint16 grouped size/count and float64 sum/mean use bounded compressed reads for eligible persistent or large inputs. Sum/mean reads can run concurrently before an ordered fold. Small resident `group_reduce` calls use resident kernels. Eligible single-key CTable size/sum/mean passes its live-row mask and preserves value NaN policy. | Generic keys and aggregation states, nullable key or value sidecars, unsorted sum/mean dispatch, and broader performance qualification. |
| FFT and object paths | The fourteen FFT entry points still raise `NotImplementedError`. Iterator consumption in `fromiter` and object conversion are retrieval and binding operations. | Successful built-in arithmetic reached through object-facing APIs is tracked by its numerical family. |

The first checkpoint landed eligible routes from both milestones and retained
compatibility implementations for open contracts. Its broader mixed-slice
route was slower on macOS because it repeatedly decoded inner chunks, so that
checkpoint limited mixed-slice admission. Its native row argsort and grouped
counts missed their latency gates. The scoped follow-up expands the reader
cache, selects resident ordering for small outputs and removes per-row index
vectors from native grouped counts.

### Initial checkpoint qualification

At that first checkpoint, the independent wheel builds used C-Blosc2 `267a6209` and miniexpr
`22e495d8`. The macOS wheel passed 13,564 default tests and both heavy scans.
The focused rerun after the final Python changes passed 1,225 tests.
The installed C client passed on macOS and Linux arm64. The Lima wheel
passed 28 targeted tests, and local Pyodide passed 44 tests with 11 skips.
The Linux tests caught a portability bug in the compressed reduction output
view. Both staged output paths now initialize the entire active view before
executing the plan.

The local benchmark paired the candidate with the milestone 3 checkpoint
`b55d5736` in 32 warm blocks per OS. Ratios below show candidate time divided
by checkpoint time.

| Workload | macOS median | Linux arm64 median |
| --- | ---: | ---: |
| Mixed compressed and resident slice | 0.495 | 0.564 |
| Persistent last-axis argsort | 1.089 | 1.278 |
| Float16 eye | 0.303 | 0.250 |
| Compressed integer matmul | 0.333 | 0.297 |
| Seeded uniform random | 0.503 | 0.274 |
| Persistent unsigned-key group size | 1.221 | 1.103 |
| Borrowed Menudet map | 0.983 | 0.994 |

Five cases had upper confidence bounds within the 1.05 comparison budget on
both systems. Persistent argsort had upper bounds of 1.097 on macOS and
1.298 on Linux arm64. Group size had upper bounds of 1.229 and 1.130,
respectively. These runs cover public-call latency. Baseline calibration,
direct-C timing and peak-memory measurements for the new cases remain open.

### Scoped follow-up qualification

The five scoped deliverables in section 4 of the revised plan are implemented.
The matched native pins are C-Blosc2 `7c37d84f` and miniexpr `fee26deb`.
Independent macOS and Linux arm64 wheels passed their installed-header C
clients without a Python runtime. Native coverage includes cache decode counts,
contiguous grouped reads, seeded samplers and empty radix-ordering calls.

The macOS default suite passed 13,583 tests with 165 skips, and both heavy scans
passed. After the final sampler-policy and empty-ordering refinements, fresh
wheels passed 822 targeted macOS tests and 820 Linux tests with two skips.
The final local Pyodide wheel passed 473 tests with eight skips and two
deselections under Node. These results qualify the scoped routes, with the
remaining contracts in the table above still open.

Qualification exposed nested shared-pool requests that could deadlock and,
when only the worker count was clamped, leave compressed blocks unprocessed.
C-Blosc2 now serializes nested requests and partitions all blocks using the
actual worker count. Native compression/decompression round-trip regressions
pass on both operating systems. The samplers use independent chunk jobs with
serial compression inside each job, within the requested worker allowance.

Two measured dispatch decisions retain compatibility execution. Small row
argsort outputs use resident ordering, even for persistent destinations.
Float32 standard-normal draws use NumPy when fewer chunks are available than
compression workers. Persistent grouped counts retain native execution with
the new contiguous reader. These decisions preserve the bounded native routes
for larger workloads without declaring their whole families migrated.

The previous compatibility reducer returns incorrect zeros for the wide
reverse-slice mean. That case is now a correctness regression. Latency
comparisons use a narrower reverse slice for which both revisions are correct.
Seed derivation still uses NumPy SeedSequence. Unsupported distribution
parameters, layouts and registered Python compression callbacks retain their
compatibility paths. Windows, direct-C latency, peak-memory measurements and
the broader migration inventory remain unqualified by this follow-up.

Local public-call measurements compare this stack with `8c917ba5` in 32 warm
paired blocks per OS, after baseline-versus-baseline calibration. All ten
calibrations and comparisons pass the 1.05 upper-confidence-bound latency
budget on both systems. Speedups below are baseline time divided by candidate
time. Both arms request eight generation/compression workers. RNG draws use
1,048,583 elements, 1 MiB chunks, 32 KiB blocks and Zstd level 1 with shuffle.
The larger float32 case has 4,194,311 elements.

| Workload | macOS arm64 speedup | Lima Linux arm64 speedup |
| --- | ---: | ---: |
| Small persistent row argsort | 1.15× | 1.31× |
| Persistent unsigned-key group size | 1.27× | 1.69× |
| Wide mixed slice | 2.38× | 3.11× |
| Selected real mean | 0.98× | 1.00× |
| Uniform float64 | 1.17× | 1.91× |
| Integers int32 | 1.28× | 2.19× |
| Integers int64 | 1.69× | 3.74× |
| Normal float64 | 1.18× | 1.84× |
| Standard normal float32, NumPy route | 0.97× | 1.00× |
| Standard normal float32, larger native case | 1.21× | 1.52× |

Values below 1× indicate a slowdown within the accepted latency budget. The
largest upper bound is 1.0384 on macOS and 1.0098 on Linux for these ten cases.
These are comparisons with the previous Python-Blosc2 public calls. They do
not measure speedups over a standalone NumPy constructor.

Both previously missed gates also pass against milestone 3, `b55d5736`, after
separate baseline calibration. Persistent row argsort is near parity at 0.97×
on macOS and 1.00× on Linux, with latency upper bounds of 1.0391 and 1.0116.
Grouped size improves by 1.24× and 1.60×, with upper bounds of 0.8136 and
0.6933. These results close the two scoped historical latency gates. They do
not close the separate historical Linux selection gate or qualify every
ordering/grouping workload.

## Second scoped follow-up

### Historical selection gate

The two-input selection route now reuses a metadata-keyed schedule while
rebinding current operands. Native readers share the decode budget, and report
cache allocation, metadata, chunk decodes and decoded volume. Small chunks use
private serial decode/compression contexts to avoid block-pool overhead.
Padded outputs retain their general slice writer. Registered prefilters and
special compression configurations retain their existing compression context.
The compactor writes complete physical chunks without reading their initial
zeros.

The historical `e114ded1` public-call gate is qualified separately from the
other additions, which compare with `2259380d`. The final measurements below
supersede intermediate tuning results. The guard reads each input once,
decoding two chunks totaling 256 KiB. Tests cover padded and independent grids,
cached rebinding and changed operand order.

The reproducible `selection.py` and standalone `selection.c` benchmarks expose
public-call versus C latency and whole-process peak RSS. Decode cache bytes
exclude reader metadata and codec/executor scratch, which also contribute to
process RSS. Raw timing, profiler and RSS output stays in temporary storage.

### Masked selected means

Direct C reduction sources now accept reader-backed Boolean and expression
masks. The Python binding projects every mask operand through the same basic
slice as the mapped data, preserving broadcasting and independent chunk grids.
Only selected lanes enter integer saturation. Empty masked groups preserve
native diagnostics, and explicit outputs publish only after diagnostics.
Advanced and empty selections, staged masked graphs, NumPy 1 promotion and
unsupported masks retain compatibility execution.

The installed C client covers a reverse selected mask with integer saturation
and a computed mask with source readers. Public tests cover compressed,
strided resident and expression masks, aliased outputs, ignored exceptional
values and empty groups. All 253 targeted native-first tests pass on macOS.
The reproducible masked partial-row benchmark takes about 0.13 ms on macOS.
The previous Python call raises a shape error or produces incorrect zeros for
representative reverse slices, so those cases have no valid baseline speedup.

### Selected variance and standard-deviation destinations

Selected real VAR/STD requests now stage compatible NumPy destinations using
the same bounded reader path as means. This includes strided aliases and
supported array/expression masks. Masked outputs retain NaN handling and
diagnostics, and errors precede publication. Unsupported dtype/storage,
advanced and empty selections, and unadmitted ddof configurations remain open.

The installed C client covers masked reverse-reader variance and standard
deviation. Binding tests cover float32/64 aliases, keepdims, ddof and untouched
destinations on errors, among 253 passing native-first tests. The reproducible
`--selected-moments` comparisons use positive strides for which the previous
call returns correct values. Reverse output slices previously reached an
unsupported ndindex compatibility path and have correctness coverage instead.

### Grouped float64 sum and mean

The standalone C API aggregates float64 values by uint8/uint16 key, skipping
or propagating NaNs as requested and excluding dead rows. All-NaN groups have
sum and mean NaN when NaNs are null sentinels. Persistent or large public
arrays and eligible single-key CTable aggregations delegate to it. Small
resident arrays, explicit unsorted requests, custom sentinels and null
sidecars retain compatibility.

The initial serial reader route missed its throughput comparison. Bounded
parallel reads now fill up to eight 65536-row tiles, followed by a serial fold
in logical row order. Dense aggregation states use at most 17 bytes per key
and tile buffers at most 5 MiB, in addition to the decode budget. Numerical
order is independent of decode completion. CTable low bits can differ from
the previous chunk-partial merge order.

Native tests cover both NaN policies, live rows and parallel independent grids.
Frame fetches are serialized before private-context decoding. Custom codecs,
filters and borrowed frame views retain serial reading within the C request.
All 196 targeted group/table/null-mask tests pass locally, including delegation
without array materialization. The `--grouped-numeric` profile compares the
public sum and mean calls with `2259380d`.

### Multidimensional native random generation

The existing uniform, integer and normal samplers now support multidimensional
chunk/block grids. The unit-uniform PCG64 writer uses the same chunk-parallel
path for multidimensional arrays and keeps its one-dimensional prefilters.
Each chunk generates its valid logical samples before packing them into native
blocks. The encoded buffer doubles as logical scratch before compression, so
the existing combined 64 MiB worker-buffer limit needs no additional buffer.
Block and edge padding does not advance the generator.

All 89 random tests pass locally. New representative bindings compare exact
NumPy child streams on 2-D and 3-D irregular grids across repeated calls,
worker changes, persistent output, clevel zero and LZ4 compression. The
standalone C client compares multidimensional chunks against independently
constructed one-dimensional streams. The `--multidimensional-random` profile
qualifies six 2-D constructor variants against `2259380d`.
Seed derivation and unsupported parameters/storage retain compatibility, as
does the measured low-chunk-count float32 standard-normal case.

### Second scoped qualification

The qualified execution sources are Python `fb158586`, C-Blosc2
`77e7cd394a004ecb594780f776bf9b0be0b94824` and unchanged MiniExpr
`fee26debc86c143dd6671ada9fbdee95ea35eb57`. Independent native wheels at
Python `883b9664` passed 13,605 default tests and both heavy scans on macOS,
and 936 focused tests on Lima Linux arm64. The final Python-only cache-key
correction then passed all 253 native-first tests in each isolated package.
Local Pyodide/Node qualification passed 585 tests, with 22 capability skips
and two deselections. Installed standalone C clients pass on both native OSs.
Windows and additional NumPy versions were not qualified for this batch.

The final local comparisons use 32 randomized paired process blocks per
profile, nine warm batches per observation and bootstrap upper latency
bounds. Every baseline A/A calibration and every candidate gate passes the
5% non-regression budget. All six historical guards were rerun, not only
selection. These are representative scoped workloads, not a claim about all
sizes or storage layouts. Speedups are baseline latency divided by candidate
latency:

| Workload | macOS arm64 | Lima Linux arm64 |
|---|---:|---:|
| Historical two-input selection | 1.20× | 1.39× |
| Selected variance with NumPy output | 13.72× | 16.63× |
| Selected std with NumPy output | 13.24× | 16.23× |
| Grouped float64 sum | 1.11× | 1.51× |
| Grouped float64 mean | 1.12× | 1.51× |
| 2-D random float32 | 1.87× | 2.56× |
| 2-D random float64 | 2.06× | 3.17× |
| 2-D uniform float64 | 1.65× | 2.09× |
| 2-D integers int64 | 3.37× | 5.05× |
| 2-D normal float64 | 1.66× | 2.03× |
| 2-D standard-normal float32 | 2.06× | 2.71× |

Selection compares with `e114ded1`; its upper latency bounds are 0.8686 and
0.7508. All other rows compare with `2259380d`, not with NumPy. The benchmark
profiles and exact layouts are documented in the
[reproduction instructions](../bench/compute-migration/README.md).
Masked partial-row means take approximately 0.126 ms and 0.135 ms, respectively;
the incorrect or failing previous calls are not speedup baselines.

The separate matching interpreter selection clients use twelve workers,
32768-item chunks and blocks of 32768 items on macOS or 8192 on Linux:

| Measurement | macOS arm64 | Lima Linux arm64 |
|---|---:|---:|
| Warm public call | 0.230 ms | 0.236 ms |
| Direct C call, including destination creation | 0.191 ms | 0.146 ms |
| Public process peak RSS | 71.20 MiB | 86.59 MiB |
| C process peak RSS | 9.34 MiB | 19.71 MiB |

Both clients decode two chunks totaling 256 KiB and allocate 256 KiB of decode
cache. Public reports additionally expose reader metadata, gather, staging,
output and worker buffers. Process RSS includes runtime initialization,
imports, input construction, allocator caches and codec scratch; it is not
executor scratch alone. These resource observations are separate from the
paired default-dispatch acceptance test.

The implementation needed small-chunk codec scheduling and selection schedule
caching to close the historical gate, and ordered parallel reads to make native
grouping competitive. Masked reader work also corrected previously failing
or incorrect selected calls. Multidimensional RNG packs valid logical samples
into blocks rather than extending the 1-D prefilter mechanism. Unsupported
contracts retain the documented compatibility paths. The five bounded tasks
are complete; the wider family inventories and cleanup milestones remain open.

## N-D PCG64 prefilters enabled

The bundled build now pins C-Blosc2
`e765d6963dbffac7027ee39c4a6218615bf92237`. Eligible float32/64 `random()`
requests use compression-block prefilters in every supported dimension,
including non-dividing blocks and partial edge chunks. Each chunk's valid
shape determines stream offsets, and padding consumes no draws. Unsupported
prefilter configurations retain the buffered writer. Seed derivation and the
other distributions retain their existing routes.

PCG64 API version 2 exposes the native capability to the bindings. The ordinary
wheel was built from the published GitHub pins without C-Blosc2 or MiniExpr
source overrides; MiniExpr remains at `fee26debc86c143dd6671ada9fbdee95ea35eb57`.
GitHub is used for fetching both dependencies because Codeberg was unavailable.
Installed C-client checks pass, and the local Pyodide/Node wheel passed 587
tests with ten capability skips and two deselections. That run explicitly
checks N-D prefilter capability before exercising the single-thread fallback.
The default-suite run passed 13,606 tests; an installed-package doctest hit a
file left by an earlier runner invocation. The corrected isolated recheck
passed 214 tests, including all random tests, installed-package doctests and
the multiprocessing store case, with two skips. No product fix was needed.
The reproducible [benchmark summary](../bench/compute-migration/README.md)
retains the performance observations and macOS calibration limitations.


## Float32/64 GEMM and GEMV batch

Tasks 1–5 of the scoped linear algebra batch now cover both precisions.
C-Blosc2 `93bac60d1ebd6403ac1df903990cdbd9d9feea2d` adds the installed
`b2nd_matmul.h` API. Eligible equal-dtype 2-D products, promoted matrix-vector,
vector-matrix and vector dot products submit one C-owned request. Resident,
compressed and mixed operands use bounded native panel reads. Independent
chunk/block grids and padded output chunks are supported. C owns job sizing,
accumulation and complete chunk compression/publication. Both vector directions
use GEMV kernels. Execution reports expose effective backend, workers, kernel
calls, decode/gather volume and accounted scratch.

The existing Accelerate/LP64 CBLAS backend code moved into C-Blosc2. Standalone
clients can initialize it without NumPy discovery. A portable C kernel remains
available. Accelerate/MKL thread-local limits are restored on return. OpenBLAS
without a local limiter uses one outer job when its configured pool fits the
allowance; unknown or oversized pools use the portable kernel. The combined
64 MiB executor budget excludes codec internals. No full-size operand temporary
is required. Source contexts are preserved and Python holds the input/output
handle locks. Registered Python codec/filter operands retain compatibility
execution. Native read/execution errors propagate without Python replay.

Accumulation stays in the input precision; changed panel boundaries or BLAS
kernels can change low-order bits. The C API does not promise bitwise NumPy
agreement or NumPy-specific floating exception warning parity. Batched/mixed
dtype products, strided resident inputs, general contractions and the wider
family cleanup remain open. MiniExpr remains at `fee26deb`; this batch needs no
new numerical primitives there.

The standalone installed-header client and ASan/UBSan client pass on macOS
arm64, including a 300000-byte scratch budget that forces streaming vector
reads. Sanitizer qualification exposed unaligned repeated-value source loads
in the existing decoder; those loads now use memcpy. Representative public
bindings cover all resident/compressed combinations, both precisions, vector
shapes, `@` and NumPy dispatch, rebinding, shared frame reads and errors without
replay. Platform-wide and formal performance-gate qualification remain open.

Local performance observations use baseline Python `025d5a05` and native
`2adac0d7`, 12 randomized paired process blocks per case, three warmups and
nine public calls per observation. Both arms use eight workers, LZ4 level 1
with shuffle, and seeded normally distributed inputs. All ten observed median
latencies improve. These are scoped macOS observations, not the calibrated
32-block release gates or measurements against standalone NumPy. Reproduce
with `bench/compute-migration/linalg.py`; raw samples stay outside the repo.


Final local qualification uses native `3bc47867` (the implementation above plus
portable BLAS initialization mutexes) and unchanged MiniExpr `fee26deb`.
The rebuilt Codeberg editable installation passes 13,625 default tests with
165 skips. Installed-header C and ASan/UBSan clients pass. The native pin is
published on Codeberg and GitHub. Python fetches it from GitHub because Codeberg
HTTPS negotiation timed out from this host; local qualification builds used
the exact local source overrides. Windows, Linux, WASM and formal release-gate
qualification were not rerun for this batch.


### Strided and batched float32/64 linalg batch

The second scoped batch implements the execution and audit scope of tasks 1–6 for both precisions.
Performance qualification has open gates below. C-Blosc2 `094a46e61158c850f2a64485b3cfcb366a40795d`
adds the view API while preserving all original `B2ND_MATMUL_FLOAT_API` revision-1 structs and entry
points. Python requires `B2ND_MATMUL_VIEWS_API` revision 1. MiniExpr remains unchanged at
`fee26deb`.

| Task | Implemented scope |
|---|---|
| Linux dispatch/thread ownership | On glibc Linux, a compatible shared OpenBLAS instance is loaded in a private linker namespace and fixed to one BLAS thread per native job. The existing NumPy provider is unchanged. Accelerate/MKL local policies still restore previous settings. Thread-control symbols are cached at initialization. The existing conservative portable fallback remains when thread ownership cannot be established. |
| Resident views | Transposed/Fortran, reverse, gapped and broadcast byte strides are bounded by the actual owning allocation. Dense GEMM and contiguous vector dots use source buffers directly; other views use bounded panels. Long resident scalar dots partition the contraction across the allowed C workers, with an ordered input-precision fold and one BLAS thread per job. Unknown allocation extents decline before writes. Forged out-of-bounds views fail before reads. |
| Batches | C broadcasts leading dimensions and owns all traversal, panel/job sizing, accumulation and complete chunk publication for equal-dtype floating matmul. Both vector directions use metadata-only promotion. Resident/compressed/mixed operands and independent grids are supported. |
| Contractions | Floating vecdot submits one C request for broadcast groups and non-final contraction axes. Rank-2, one-axis tensordot uses view permutations rather than materialized transposes. Two NumPy vecdot operands preserve NumPy's result type, positive axes and the NumPy 1.26 compatibility helper's scalar contract. |
| Qualification | Reproducible paired profiles, standalone installed-header requests, allocation-matched fixture replay, cold/warm timing and whole-process peak RSS are provided in `bench/compute-migration/linalg_views.py` and `.c`. Results and limits are recorded below. |
| Compatibility audit | Surviving numerical helpers have live callers and are retained for the explicit contracts below. Route reports distinguish native execution from compatibility loops/prefilters. The wider linalg family is not marked migrated. |

Persistent vector and scalar products now store the natural public shape; reopening no longer
reveals temporary matrix axes. A destination that aliases an input file (including another
filesystem name for it) is rejected before constructing/truncating output. Native errors propagate
without compatibility replay. Input handles, decoder settings and registered callback contracts are
preserved. The 64 MiB executor allowance bounds panels, output buffers, reader caches and executor
metadata. Codec/backend allocations and runtime imports are represented by whole-process RSS rather
than that scratch counter.

Remaining compatibility calls are explicit:

| Path | Live callers / remaining contract |
|---|---|
| `_matmul_chunked` | Matmul after native admission declines, and prefilter dispatch. Complex/mixed dtypes, unsupported owners/ranks and custom storage retain their supported route. |
| `_matmul_can_use_fast_path`, `_matmul_prefilter`, `_matmul_fast_path_context` | Float compatibility requests with admitted legacy storage/grids; existing test overrides intentionally exercise these callers. Deleting these would break supported admission-decline paths. |
| General tensordot loop | Higher-rank/multi-axis/zero-axis contractions, including outer, complex/mixed-dtype work, explicit compatibility overrides and unsupported storage. |
| Vecdot loop / NumPy compatibility helper | Complex, mixed dtype, unsupported custom storage/owners and explicit `fast_path` overrides. Same-width integer mapped reductions retain their established route. |
| Permutation/diagonal adapters | Permute/matrix-transpose still traverse layout chunks in Python; diagonal uses indexed retrieval. They remain outside this matrix executor cutover. |
| Other linalg names | Cholesky, cross, det/eigen/solve/SVD, norms, powers/rank, inverse/pseudoinverse, QR/slogdet and trace still raise the baseline `NotImplementedError`. No new support is claimed. |

Accumulation remains in the input precision. BLAS/layout/panel changes can change low bits; the API
does not promise NumPy's exact reduction order or floating-warning diagnostics. Real MKL timing is
unqualified on this arm64 host; the existing local-thread-control code is retained. The Linux
OpenBLAS fixture verifies a shared four-thread pool is unchanged while the private provider runs one
thread. A public NumPy process configured with twelve BLAS threads likewise keeps that configuration
for one/eight-worker native calls.

 The final matched editable macOS installation passes 13,681 tests with 165 skips. The independent
Linux wheel passes 12,850 tests with 520 skips. Focused binding checks, installed new/old-header C
clients and native ASan/UBSan checks cover both precisions, views, batched products, repeated long
dots, empty reductions, persistent outputs and error propagation. Sanitizers also checked fixture
ownership and overlapping/unaligned decoder copies. The latter use scalar-temporary memcpy rather
than unaligned typed loads.

Qualification compares baseline Python `791f7487` / C-Blosc2 `3bc47867` with Python `2bca5847` /
C-Blosc2 `094a46e6`, with unchanged MiniExpr `fee26deb`. Both isolated wheels use the same local
compiler and NumPy installation per OS. On macOS, admitted native paths use
Accelerate while NumPy compatibility paths use the conda OpenBLAS 0.3.32 build.
These end-to-end migration speedups include any resulting backend-selection
changes; the provider-matched NumPy reference is recorded below. The host is an Apple M4 Pro (12 cores), macOS 27.2, Apple clang
21, Python 3.14.4 and NumPy 2.5.4. Linux uses the same machine's 12-vCPU Ubuntu 26.10 arm64 Lima
guest, GCC 14.3 and LP64 pthread OpenBLAS 0.3.34. Host and guest measurements run sequentially
without concurrent builds or tests.

Each allowance (one/eight workers) starts in a separate process with provider limits set before
NumPy import. The one-worker Accelerate path also sets its thread-local single-thread policy. This
prevents a baseline NumPy pool from using more threads than the native allowance. Earlier
default-pool observations remain in the external archive but are excluded from matched release
gates. There are 32 randomized balanced paired process blocks, nine warm batches per observation, a
separate baseline A/A control and 4,000 paired-median bootstrap samples. An upper 95% bound must fit
5% for baseline medians at least 1 ms, or 25 microseconds below 1 ms. A noisy A/A control leaves
that gate open even when candidate latency improves. Fresh-output allocation and publication are
timed; imports, input preparation, reference checks and retrieval are excluded.

 Implementation CI for Python `2bca5847` is green across all six desktop jobs (Linux x86/arm64,
macOS, Windows, Python 3.12/3.14 and NumPy 1.26), plus
[WebAssembly](https://github.com/Blosc/python-blosc2/actions/runs/48073291240). The [desktop
matrix](https://github.com/Blosc/python-blosc2/actions/runs/48073291598) uses the pinned published
native revision. Native `094a46e6` passes [CMake
CI](https://github.com/Blosc/c-blosc2/actions/runs/48071688512) and [fuzz
CI](https://github.com/Blosc/c-blosc2/actions/runs/48071688567). The subsequent qualification
write-up changes documentation only.

 Matched eight-worker public-call speedups below are the reciprocal of the median paired
candidate/baseline ratio. They compare with the previous migration checkpoint, not standalone NumPy.
Both precisions use the same element grids; float64 therefore uses twice the bytes. The eight-worker
macOS GEMM estimates pool the original 32 blocks and a prespecified 32-block extension (64 pairs for
A/A and A/B); other cases use 32 pairs.

| Profile | macOS f32 | macOS f64 | Linux f32 | Linux f64 |
|---|---:|---:|---:|---:|
| Stored GEMM, 1024² | 1.22× | 0.96× | 2.17× | 2.22× |
| Resident transposed GEMM, 512² | 3.83× | 1.68× | 0.94× | 0.87× |
| Resident gapped GEMM, 512² | 2.21× | 1.38× | 1.10× | 0.92× |
| Broadcast GEMM, 4 × 128² | 7.91× | 5.62× | 2.67× | 2.00× |
| Broadcast GEMV, 4 × 64 × 128 | 166.42× | 155.87× | 501.18× | 431.50× |
| Stored GEMV, 4096 × 2048 | 1.19× | 1.11× | 3.90× | 5.06× |
| Stored vector-matrix, 2048 × 4096 | 1.20× | 1.08× | 5.48× | 6.29× |
| Resident scalar dot, 1M | 3.09× | 2.77× | 0.64× | 0.76× |
| Stored scalar dot, 1M | 1.37× | 1.56× | 0.92× | 0.83× |
| Resident grouped dot, 128 × 2048 | 1.42× | 2.46× | 1.14× | 1.47× |
| Stored rank-2 contraction, 512² | 2.15× | 1.78× | 1.16× | 0.97× |
| Persistent GEMV | 1.13× | 1.11× | 3.76× | 4.83× |

macOS: **51/60 gates pass both A/A and A/B**. A/A controls outside the budget:
`batched-gemm/float64/1`, `batched-gemm/float32/8`, `gemv-reversed/float32/8`,
`vecdot-stored/float32/8`, `gemm-transposed/float64/8`, `gemm-gapped/float64/8`,
`batched-gemm/float64/8`, `batched-gemv/float64/8`, `gemv-reversed/float64/8`. A/B bounds outside
the budget: none. Eight-worker float64 GEMM remains about 4% slower; its pooled upper ratio is
1.0465, inside the 5% budget.

Linux arm64: **40/60 gates pass both A/A and A/B**. A/A controls outside the budget:
`batched-gemv/float32/8`, `gemv-reversed/float32/8`, `vecdot-stored/float32/8`,
`gemv-reversed/float64/8`. A/B bounds outside the budget: `gemm/float32/1`,
`gemm-independent/float32/1`, `gemm-transposed/float32/1`, `gemm-gapped/float32/1`,
`vecdot-stored/float32/1`, `tensordot/float32/1`, `gemm/float64/1`, `gemm-independent/float64/1`,
`gemm-transposed/float64/1`, `gemm-gapped/float64/1`, `vecdot-stored/float64/1`,
`tensordot/float64/1`, `gemm-transposed/float32/8`, `vecdot-stored/float32/8`,
`gemm-transposed/float64/8`, `gemm-gapped/float64/8`, `vecdot-stored/float64/8`.

The main Linux one-worker regressions are square GEMM: float32: 24.064 → 29.704 ms (upper ratio
1.2366); float64: 48.317 → 54.468 ms (upper ratio 1.1282). These are established-path regressions,
not noisy-control exclusions. Performance qualification remains open; investigate provider/dispatch
and view-reader overhead before closing the non-regression gate.

The short Linux resident scalar dots are proportionally slower but stay within the 25-microsecond
absolute budget. Passing a gate does not imply a speedup.

Allocation-matched fixture replays below use three fresh processes per arm with randomized arm
order. Each cell lists **baseline Python / current Python / standalone C**, except cold latency
which lists current Python / C. These are resource observations, separate from the 32-pair gate.

| Platform / float64 case, 8 workers | Warm ms | Cold ms, Python / C | Peak RSS MiB |
|---|---:|---:|---:|
| macOS / gemm | 7.687 / 8.155 / 5.507 | 6.837 / 5.157 | 401.7 / 444.3 / 152.8 |
| macOS / gemv | 2.771 / 2.323 / 1.456 | 3.639 / 1.903 | 428.0 / 333.2 / 168.9 |
| macOS / vecdot | 0.059 / 0.023 / 0.015 | 0.300 / 0.166 | 90.4 / 90.3 / 22.1 |
| Linux arm64 / gemm | 17.774 / 8.079 / 7.966 | 9.156 / 26.809 | 154.8 / 180.1 / 130.5 |
| Linux arm64 / gemv | 9.834 / 2.026 / 5.798 | 2.763 / 6.663 | 203.2 / 205.9 / 145.0 |
| Linux arm64 / vecdot | 0.023 / 0.031 / 0.131 | 0.505 / 0.306 | 83.4 / 102.5 / 21.6 |

macOS standalone C maximum reported scratch across all 60 fixtures: 58,775,936 bytes (64 MiB limit).
Linux arm64 standalone C maximum reported scratch across all 60 fixtures: 58,775,904 bytes (64 MiB
limit).

All fixture replayers check numerical results before timing. Resident dense GEMM and contiguous
scalar dots report no gathered operand bytes. Peak RSS includes imports, input construction,
expected outputs, provider/codec workspaces and allocator retention; it is not the executor scratch
limit. Raw paired blocks, controls, resource observations, wheel builds and logs remain outside the
repository in `/private/tmp/b2-linalg-next` and the corresponding Lima workspace. Performance gates
listed above remain open; the complete linalg family and real MKL timing remain unqualified.

All 60 fixture reports per OS respect worker/BLAS thread allowances and the 64 MiB executor scratch
limit. Native-route reports are present for admitted NDArray results. The Linux standalone C fixture
is slower than the public candidate for GEMV and scalar dot despite matching reported work. These
are whole-request process observations, not an isolated measurement of binding overhead; that
difference remains to be investigated.

Square GEMM increases whole-process peak RSS on both platforms despite staying within the executor
scratch budget. This is included in the resource table and remains part of the performance
follow-up.


### NumPy reference for floating GEMM/GEMV

The external reference uses unchanged runtime Python `2bca5847` and C-Blosc2
`094a46e6` and the same installed Blosc2 wheels. Linux keeps conda-forge
NumPy 2.5.4 and LP64 pthread OpenBLAS 0.3.34. macOS uses the official NumPy
2.5.4 macOS 14 arm64 wheel, loaded from temporary storage and linked to
Accelerate, matching the native executor. The shared conda environment is
unchanged. No numerical implementation changed for this comparison.

The initial macOS sweep used conda NumPy with OpenBLAS 0.3.32 while native
C-Blosc2 selected Accelerate. Its raw observations are retained outside the
repository and excluded from the matched reference tables below. The runner
now records NumPy build configuration and checks reported NumPy/C backend
families before accepting a paired block.

The reproducible runner is `bench/compute-migration/linalg_numpy.py`, reusing
`linalg_views.c` and its installed-header fixture format. GEMM is 1024² and GEMV
is 4096 × 2048, with float32/64 and one/eight-worker allowances. Resident
contiguous and transposed inputs produce fresh C-contiguous resident outputs.
The C measurement includes the public matrix API's planning, packing and
worker execution. Resident GEMM reports no gathered input bytes; resident
GEMV still uses bounded panel packing.

Compressed cases use contiguous inputs and a compressed output. NumPy's
reference decodes both inputs, calls `numpy.matmul(order="C")`, then compresses
the result with Blosc2. Both the public Blosc2 call and standalone C client use
the same seeded input bytes, chunk/block grids, LZ4 level 1, shuffle and auto
split. This includes decompression, output allocation and compression/publication
in every compressed arm. Imports, fixture preparation and correctness checks
are outside warm timing. The reference checks result shape, dtype and values.

Each OS runs sequentially without concurrent builds or tests. Separate
processes set provider limits before import for each allowance. There are 32
randomized, balanced blocks per comparison and independent NumPy/NumPy A/A
controls, three warmups, nine warm batches and 4,000 paired-median bootstrap
samples. Reference bounds reuse 5% for NumPy medians at least 1 ms and 25 µs
below 1 ms. Historical migration checkpoint gates remain in the previous
section. Resource observations use three fresh processes per case/arm, with
randomized arm order and separate cold/warm timing. Pure resident NumPy
resource processes do not import Blosc2.

The table lists NumPy/candidate paired latency ratios: above 1× is faster.
Each cell gives **one / eight workers**. The candidate is the installed C
executor for resident output and public `blosc2.matmul` for compressed output.


| Operation / storage-layout | macOS f32, 1 / 8 | macOS f64, 1 / 8 | Linux f32, 1 / 8 | Linux f64, 1 / 8 |
|---|---:|---:|---:|---:|
| gemm / resident-contiguous | 0.77× / 0.73× | 0.88× / 0.98× | 0.83× / 0.71× | 0.86× / 0.93× |
| gemm / resident-transposed | 0.78× / 0.81× | 0.99× / 0.92× | 0.82× / 0.77× | 0.86× / 0.94× |
| gemv / resident-contiguous | 0.18× / 0.36× | 0.15× / 0.36× | 0.29× / 0.052× | 0.21× / 0.070× |
| gemv / resident-transposed | 0.011× / 0.075× | 0.039× / 0.18× | 0.14× / 0.079× | 0.19× / 0.21× |
| gemm / compressed-contiguous | 0.68× / 0.97× | 0.86× / 0.71× | 0.76× / 1.08× | 0.83× / 1.11× |
| gemv / compressed-contiguous | 1.58× / 0.95× | 1.42× / 1.56× | 1.18× / 4.14× | 1.13× / 4.46× |

macOS: NumPy A/A passes 21/24 controls. Unresolved controls: `gemm-resident-transposed-float64-1`, `gemm-compressed-contiguous-float64-8`, `gemm-resident-transposed-float32-8`.

Linux arm64: NumPy A/A passes 23/24 controls. Unresolved controls: `gemv-compressed-contiguous-float32-8`.

Fresh-process resource medians (three randomized repetitions). Each cell lists
**NumPy / installed C / public Blosc2**; the public arm applies to compressed
storage only. Resident NumPy resource processes do not import Blosc2.

| Platform / float64 case, 8 workers | Warm ms | Cold ms | Peak RSS MiB |
|---|---:|---:|---:|
| macOS / gemm resident | 3.300 / 3.242 / — | 3.677 / 4.258 / — | 169.0 / 63.0 / — |
| macOS / gemm compressed | 5.884 / 5.565 / 8.487 | 7.399 / 5.300 / 7.231 | 286.2 / 159.7 / 437.0 |
| macOS / gemv resident | 0.325 / 0.888 / — | 1.087 / 1.237 / — | 167.9 / 86.5 / — |
| macOS / gemv compressed | 5.160 / 1.473 / 2.480 | 5.444 / 2.356 / 4.096 | 268.8 / 171.3 / 363.2 |
| Linux arm64 / gemm resident | 5.603 / 6.509 / — | 5.903 / 21.534 / — | 111.9 / 85.7 / — |
| Linux arm64 / gemm compressed | 9.381 / 7.973 / 8.053 | 9.449 / 27.528 / 9.241 | 160.7 / 130.3 / 180.0 |
| Linux arm64 / gemv resident | 0.220 / 3.394 / — | 0.333 / 3.662 / — | 162.0 / 88.0 / — |
| Linux arm64 / gemv compressed | 9.051 / 5.128 / 2.110 | 4.262 / 7.561 / 3.135 | 207.5 / 144.9 / 206.1 |


The matched reference changes the assessment: compressed float64 GEMV is a
clear strength (1.56× on macOS and 4.46× on Linux at eight workers), while
resident GEMV needs a direct BLAS path. The current resident GEMV reports
33,619,968 gathered bytes for float32 and 67,239,936 for float64; NumPy can use
the dense or transposed input directly. The most pronounced case is macOS
one-worker transposed float32 GEMV: 0.205 ms NumPy versus 18.011 ms standalone
C. Those timings include the C executor's packing and worker setup.

Eight-worker resident float64 GEMM is close on macOS (3.230 versus 3.315 ms)
and about 7% slower on Linux (6.057 versus 6.497 ms). Float32 GEMM has a larger
resident gap. Compressed GEMM is slightly faster than NumPy's pipeline on
Linux at eight workers, but macOS float64 is slower (5.795 versus 8.216 ms).
Stored float64 GEMM's native report records 128 decodes and 67,108,864 decoded
bytes for 16,777,216 logical input bytes at eight workers. Cache reuse and
traversal are a second performance target after resident GEMV packing.

All timed paths pass shape, dtype and numerical checks. The final paired blocks
and all 24 resource cases per OS pass provider/backend, worker allowance and
64 MiB executor scratch checks. The paired-ratio/bounds calculation and the
new provider-mismatch rejection have independent synthetic self-checks.
Benchmark source passes Ruff lint and format checks. The numerical runtime,
installed C ABI and dependency pins are unchanged, so the existing runtime CI
qualification still applies; no new runtime test matrix was needed.

Peak RSS is whole-process high-water memory: it includes imports, input
construction, expected results, numerical-check temporaries and allocator
retention. Python checks can allocate more validation workspace than the
scalar C checker. These RSS observations must not be interpreted as isolated
operator allocations or pure binding overhead. The C scratch/gather counters
are separate executor evidence. Repeated replay medians can differ from the
32-block process-group estimates, so resource timing is not a replacement for
the paired speedup table.

Raw controls, paired blocks, resource observations, original cross-provider
samples and the isolated NumPy wheel remain in `/private/tmp/b2-numpy-reference`
and the corresponding Lima workspace. Three macOS and one Linux NumPy A/A
controls remain unresolved. MKL, other sizes, codecs and persistent-output
NumPy comparisons were not measured in this scoped reference.


### Direct resident float32/64 GEMV

C-Blosc2 `c61b31188749aa914a6c5ad3c6488bfddc987366`, pinned by Python
`132e48fe`, admits matrix-vector and vector-matrix products whose operands are
uncompressed resident buffers, with a BLAS-compatible dense/padded matrix and
a contiguous vector. C passes original input pointers, the leading dimension
and transpose flag directly to GEMV. Aligned broadcast batches and negative
batch traversal are supported. Scalar products keep the existing dot path.
Operand panel buffers are omitted, and the contraction uses BLAS-sized spans.
Output ownership, accumulation precision and the worker/BLAS allowance remain
those of the existing view API. Natural vector outputs can be resident or
compressed. No public C structs or ABI revisions changed.

Reversed/gapped vectors, incompatible alignment, compressed operands and
portable C execution keep bounded packing. The batch admission checks every
active batch stride for alignment, so an aligned first batch cannot admit an
unaligned later batch. Input bounds and aliases are checked before admission
and writes. Native tests cover both widths/directions, row/column layouts,
padded leading dimensions, offsets, partial tiles, a 100,000-byte scratch
allowance, natural compressed output, broadcast/negative batches, an unaligned
batch, reversed/gapped vectors and explicit portable execution.

Native installed-header checks pass on macOS and Linux OpenBLAS, and the
macOS ASan/UBSan checks pass for both the original and view APIs. The final
linalg/binding checks pass 424 macOS tests with one skip and 425 Linux tests.
Two macOS disk cases were rechecked successfully from writable temporary
storage after the sandbox rejected their original checkout-relative paths.
Native CMake and fuzz CI are green.

Qualification reuses `bench/compute-migration/linalg_numpy.py` and the exact
prior fixture bytes, grids and codecs. Both sides use Accelerate on macOS
(with the isolated official NumPy 2.5.4 wheel) and OpenBLAS 0.3.34 on Linux.
Fresh A/A controls, 32 randomized balanced paired process blocks, nine warm
batches and 4,000 paired-median bootstrap samples are repeated per OS and
one/eight-worker allowance. Host and guest run sequentially after local builds
and tests finish. Resource observations use three randomized fresh processes
per case/arm. Prior checkpoint non-regression limits remain recorded above;
these new ratios compare with the provider-matched NumPy reference.


The before/after values are medians from separate 32-block runs with identical
fixtures and providers. Parenthesized improvements are their latency ratios,
not paired historical non-regression confidence bounds.

| Platform / GEMV layout | f32 one worker, before → after ms | f64 one worker, before → after ms | f32 eight workers, before → after ms | f64 eight workers, before → after ms |
|---|---:|---:|---:|---:|
| macOS / contiguous | 1.286 → 0.253 (5.1×) | 3.746 → 0.524 (7.1×) | 0.372 → 0.166 (2.2×) | 0.888 → 0.391 (2.3×) |
| macOS / transposed | 18.011 → 0.264 (68.3×) | 15.470 → 0.654 (23.6×) | 2.401 → 0.222 (10.8×) | 2.241 → 0.469 (4.8×) |
| Linux arm64 / contiguous | 1.779 → 0.523 (3.4×) | 4.859 → 1.038 (4.7×) | 1.662 → 0.508 (3.3×) | 3.340 → 0.863 (3.9×) |
| Linux arm64 / transposed | 3.951 → 1.171 (3.4×) | 5.539 → 4.281 (1.3×) | 2.577 → 0.939 (2.7×) | 3.831 → 2.233 (1.7×) |


Against NumPy, the following paired ratios are **NumPy / installed C latency**;
above 1× is faster. Cells give **one / eight workers**. All resident-input
NumPy controls pass; the one unresolved Linux control is compressed float64
GEMV at eight workers, outside this direct-input table.

| Operation / storage-layout | macOS f32, 1 / 8 | macOS f64, 1 / 8 | Linux f32, 1 / 8 | Linux f64, 1 / 8 |
|---|---:|---:|---:|---:|
| gemv / resident-contiguous | 0.93× / 0.67× | 1.04× / 0.81× | 0.97× / 0.15× | 0.98× / 0.25× |
| gemv / resident-transposed | 0.79× / 0.80× | 0.92× / 0.88× | 0.49× / 0.21× | 0.24× / 0.35× |

macOS passes all 24 NumPy A/A controls; Linux passes 23/24. Resident contiguous
one-worker GEMV is close to NumPy in both precisions. Eight-worker Linux GEMV
still has a substantial gap: float64 is 0.863 ms versus NumPy's 0.216 ms.
Transposed Linux float64 remains 4.281 ms versus NumPy's 1.034 ms
at one worker. Removing packing helps, but the remaining output tiling and
worker dispatch warrant profiling; no claim of NumPy parity is made for those
cases. The earlier GEMM/cache and compressed-input qualification remains open.

Fresh-process resident float64 GEMV resource medians (three randomized
repetitions, eight workers) list **NumPy / standalone C**:

| Platform | Warm ms | Cold ms | Peak RSS MiB |
|---|---:|---:|---:|
| macOS | 0.325 / 0.396 | 1.083 / 0.710 | 167.8 / 70.4 |
| Linux arm64 | 0.216 / 1.008 | 0.339 / 1.007 | 162.2 / 69.9 |

Executor-accounted scratch for that C request falls from approximately 16.1 MiB
to 108 KiB, and gathered operand bytes fall from 67,239,936 to zero. Every
resident fixture reports zero gathers; both GEMV directions are also covered
by native and public binding tests. The 64 paired comparison blocks and all
48 resource cases across the two OSes pass backend/provider, numerical,
thread-budget and 64 MiB executor scratch checks. The resource RSS includes
imports, input construction, correctness-check temporaries and allocator
retention; it is not isolated operator allocation or binding overhead.

Implementation CI for Python `132e48fe` is green across all six
[desktop jobs](https://github.com/Blosc/python-blosc2/actions/runs/48281608312)
and [WASM](https://github.com/Blosc/python-blosc2/actions/runs/48281608199).
C-Blosc2 `c61b3118` passes
[CMake](https://github.com/Blosc/c-blosc2/actions/runs/48280651526) and
[fuzz CI](https://github.com/Blosc/c-blosc2/actions/runs/48280653552).
The final report commit changes documentation only.

Raw controls, paired blocks, resource observations, wheels and logs remain
outside the repositories in `/private/tmp/b2-gemv-direct` and the matching
Lima workspace. MKL timing and other sizes, codecs and persistent-output
performance sweeps were not repeated for this optimization.

### Row-band b2nd GEMV and GEMM

C-Blosc2 `4b45eecd` feeds unbatched float32/64 matrix-vector, vector-matrix
and matrix-matrix products to BLAS one row band at a time. Full-width blocks
or single-row blocks preserve row order inside a full-width matrix chunk.
Both in-memory sparse storage and contiguous frames qualify. Each aligned
memcpy chunk lends its payload. The worker decodes other chunks into one
aligned buffer per stored operand, then BLAS reads that buffer directly.
A contiguous frame's payload alignment can vary with its metadata. A small
float64 test exercised both aligned and unaligned frames. Output jobs and
the input chunk grids may have independent boundaries.

The public benchmark compares the previous pin `c61b3118` with the new pin.
Both operands are b2nd arrays. Input matrix chunks span 256 rows, with
32-row full-width blocks. Each call creates an LZ4 level-1 compressed output.
The matched NumPy pipeline materializes both inputs, calls matmul and
compresses the same output. Initial construction and correctness checks are
outside the timers. Both arms use Accelerate on macOS and OpenBLAS 0.3.34
on the Linux arm64 VM. The two platforms ran sequentially.

Warm medians in milliseconds for sparse in-memory `clevel=0` inputs, one
worker. Each build had four fresh processes per setting and seven timed calls
per case per process. Speedups are medians of before/after process-pair ratios.

| Platform | Operation | Precision | Before ms | After ms | Speedup | NumPy pipeline ms |
|---|---|---|---:|---:|---:|---:|
| macOS | GEMV | float32 | 2.043 | 0.332 | 6.25× | 1.635 |
| macOS | GEMV | float64 | 3.393 | 0.649 | 5.17× | 3.322 |
| macOS | GEMM | float32 | 5.968 | 2.942 | 2.04× | 3.242 |
| macOS | GEMM | float64 | 12.851 | 8.395 | 1.54× | 9.408 |
| Linux arm64 | GEMV | float32 | 2.115 | 0.580 | 3.65× | 1.409 |
| Linux arm64 | GEMV | float64 | 3.763 | 1.094 | 3.43× | 2.984 |
| Linux arm64 | GEMM | float32 | 28.195 | 25.824 | 1.09× | 21.574 |
| Linux arm64 | GEMM | float64 | 52.509 | 48.046 | 1.09× | 42.911 |

GEMV used a 4096 × 2048 matrix and GEMM used 1024 × 1024 matrices. All
eligible cases gathered zero operand-panel bytes. Sparse level-0 inputs
had zero chunk decodes. The contiguous frames in the timing sweep used
the aligned decode buffers. For one-worker float64 GEMV on Linux, this
changed the contiguous-frame time from 3.788 to 2.260 ms. With LZ4 level-1
inputs, one-worker sparse float64 GEMV changed from 9.494 to 7.932 ms.
Compressed GEMM can revisit right-hand bands across output tiles. For
one-worker float64 GEMM on Linux with level-1 inputs the new execution
took 61.840 ms versus 44.255 ms for the full-materialization NumPy pipeline.

The mixed eight-worker Linux sweep had variable GEMM timings, including
float32 level-1 slowdowns in both storage formats. A separate GEMM-only
sweep used 16 balanced process pairs and 15 timed calls per case.
Sparse level-0 GEMM measured 1.04× (float32) and 1.23× (float64) in the focused sweep.
Sparse level-1 GEMM measured 1.03× (float32) and 1.05× (float64) in the focused sweep.
The sparse level-0 float32 result is inconclusive. Its paired bootstrap
95% interval was 0.81–1.09× (10,000 resamples), and the build medians were
4.315 ms before and 5.076 ms after. Historical migration gates remain open.
The installed C view client and pinned Python linalg suites passed on both
platforms (macOS 426 passed with one skip, Linux 427 passed). The native
original and view API tests also passed with ASan and UBSan.

### GEMM decode reuse and compressed GEMV follow-up

C-Blosc2 `102f9544`, pinned by Python `e897bdf3`, uses the existing decode
cache to retain a complete stripe of right-hand row bands across serial GEMM
output tiles. The stripe must fit the scratch budget and contain at most
256 chunks. A smaller budget falls back to one band. A parallel prototype
reduced float32 decodes but produced slower timings in several eight-worker
cases. The final implementation uses one band per operand per worker in
parallel. A native regression test exercises both cache sizes and both
precisions.

The benchmark uses seeded random-normal values as a control and a synthetic
fixture that rounds to multiples of 1/32 and repeats neighboring rows in
groups of four. It holds values, dtype, chunk/block grids, and output
compression fixed between input codecs. Reported storage includes encoded
chunks from both inputs. Timings are warm public calls on macOS Accelerate
and Linux arm64 OpenBLAS 0.3.34. The serial comparison alternated build order
over six process pairs per platform and took seven timed calls per case.
The new timings are workload measurements. Historical migration gates remain
open.

#### Input compression and GEMM cache

For the correlated 4096 × 2048 GEMV with one worker, the following cells
give Linux latency. The low-compressibility random float64 control used
60.93 MiB at LZ4 level 1 and took 7.656 ms.

| Precision | Raw MiB / ms | LZ4-1 MiB / ms | BloscLZ-1 MiB / ms |
|---|---:|---:|---:|
| float32 | 32.01 / 0.557 | 3.67 / 2.235 | 16.01 / 1.632 |
| float64 | 64.02 / 1.068 | 4.35 / 5.243 | 9.52 / 4.838 |

Both codecs encoded all 17 correlated-input chunks. The correlated fixture
is synthetic. No application-scale matrix fixture was available in the checkout. On the random float32
control, BloscLZ stored all 17 chunks raw. LZ4 stored only the small vector
raw and encoded all 16 matrix chunks.

Serial 1024² GEMM with LZ4-1 inputs reached one decode per input chunk
in both precisions. This table gives warm medians and accounted candidate
scratch. The repeat count is six pairs per platform.

| Inputs | Precision | Decoded MiB before → after | Scratch MiB | macOS ms before → after | Linux ms before → after |
|---|---|---:|---:|---:|---:|
| Random | float32 | 68 → 8 | 5.80 | 12.180 → 4.318 | 34.605 → 27.194 |
| Random | float64 | 136 → 16 | 11.55 | 22.812 → 10.425 | 61.206 → 49.340 |
| Correlated | float32 | 68 → 8 | 5.80 | 6.333 → 3.395 | 28.418 → 25.662 |
| Correlated | float64 | 136 → 16 | 11.55 | 16.334 → 8.773 | 53.761 → 46.673 |

A focused eight-worker Linux repeat used eight balanced process pairs and
15 timings per case. For correlated LZ4 GEMM, the candidate/baseline paired
median ratios were 0.998 for float32 and 1.002 for float64. Scratch and decode
counts matched. Baseline/baseline controls varied beyond the historical 5%
budget, so this repeat leaves the parallel gate inconclusive.

#### Batching vectors

The left input is the same correlated LZ4-1 matrix. The right-hand values
are random vectors. Each public call compresses its result, including the
single GEMM in the batched case. With one Linux worker, the crossover
occurred by the smallest tested batch of two vectors in both precisions.

| Vectors | float32 separate → batched ms per vector | float64 separate → batched ms per vector |
|---:|---:|---:|
| 2 | 2.150 → 2.000 | 5.100 → 3.549 |
| 4 | 2.160 → 1.013 | 5.066 → 1.866 |
| 8 | 2.124 → 0.532 | 5.065 → 1.558 |
| 16 | 2.147 → 0.615 | 5.048 → 0.969 |

For float64 with 16 vectors, decoding fell from roughly 1 GiB across
separate calls to 64 MiB with batching.

#### Default layout and file reads

In the Linux one-worker float64 test, automatic GEMV blocks were
`(2, 2048)` and the explicit blocks were `(32, 2048)`. Both used
`(256, 2048)` chunks. Both layouts qualified for direct row-band BLAS.
The matrix was reopened before the first timed file-backed call and Linux
requested page eviction via `POSIX_FADV_DONTNEED`. Host caching in the Lima
VM was uncontrolled. The vector and result remained in memory.

| Matrix storage and layout | Input level | Matrix payload MiB | First ms | Warm ms |
|---|---:|---:|---:|---:|
| RAM row bands | 0 | 64.00 | 1.185 | 1.048 |
| RAM row bands | 1 | 4.35 | 5.106 | 5.092 |
| RAM automatic | 1 | 8.92 | 6.446 | 6.411 |
| File row bands | 0 | 64.00 | 8.546 | 8.447 |
| File row bands | 1 | 4.34 | 5.570 | 5.462 |
| File automatic | 1 | 8.92 | 7.238 | 6.961 |

For the correlated 1024² GEMM at one worker, row-band and automatic layouts
were close with LZ4-1 on Linux. Warm public timings were 46.027 and 45.815 ms
in memory, and 45.919 and 46.295 ms with a file-backed left matrix.

#### Whole-matrix resident GEMV

The Linux probe used a preallocated output and compared the native tiled
call with one direct CBLAS GEMV and with NumPy. All three used the same
OpenBLAS 0.3.34 binary. The direct call and NumPy used the OpenBLAS thread
allowance. The native path used single-threaded BLAS inside the outer jobs.
The matrix was 4096 × 2048. Medians were taken across six process repetitions.

| Precision | Layout | Workers | Tiled ms | Whole CBLAS ms | NumPy ms |
|---|---|---:|---:|---:|---:|
| float32 | C | 1 | 0.5221 | 0.4976 | 0.5013 |
| float32 | Fortran | 1 | 1.0323 | 0.5628 | 0.5611 |
| float64 | C | 1 | 1.0348 | 1.0041 | 1.0032 |
| float64 | Fortran | 1 | 3.9659 | 1.0368 | 1.0373 |
| float32 | C | 8 | 0.5980 | 0.0779 | 0.0794 |
| float32 | Fortran | 8 | 0.9720 | 0.2133 | 0.2064 |
| float64 | C | 8 | 1.0599 | 0.2402 | 0.2365 |
| float64 | Fortran | 8 | 2.1359 | 0.7601 | 0.7694 |

The whole-matrix benchmark accounts for both the serial Fortran-layout
gap and the parallel dense gap on this fixture. A runtime implementation
would need thread limits compatible with the host application's BLAS.

The installed native view test passed on macOS and Linux and both native
matmul clients passed under ASan and UBSan on macOS. The isolated final
Python linalg runs passed 426 tests with one skip on macOS and 427 on Linux.
Raw process samples remain outside the checkouts.

## BF16 storage and NF12 GEMV experiment

The experimental codec preserves BF16 bytes. The paired test on Qwen2.5-7B found a storage win and retained ordinary decoding as the public GEMV default. Fused NF12 is available through the C request for controlled experiments. The independent Arm BF16-dot control used a different reduction order. The [Apple silicon follow-up](#apple-silicon-bf16-dot-product-dispatch) below measures that instruction inside GEMV and updates the dispatch decision. [Experiment design](compute-operation-bf16-nf12.md)

The preselected matrix was `model.layers.0.mlp.down_proj.weight`, 3,584 × 18,944, from Qwen/Qwen2.5-7B revision `d149729398750b98c0af14eb82c78cfe92750796`, shard `model-00001-of-00004.safetensors`. The SHA-256 of its little-endian BF16 bytes was `0a78c49969276dc140240a562db64368a2c58e9ee8a2549fe46e0bbcc16ef132`. All storage arms used the same matrix and seed-42 vector. Chunks contained 256 full rows and blocks contained 32. The release builds used the BF16 changes on C base `102f9544` and Python base `6fa399b8`, with `-O3` on both hosts. The benchmark used a 12-core Apple M4 Pro, macOS 27.2 arm64 and a 12-vCPU Ubuntu 26.10 arm64 Lima VM on the same host. macOS reports a 16 MiB performance-cluster L2 and a 128-byte cache line. Neither environment supplied a separate last-level system-cache capacity. The Python runs used Python 3.14.4 and NumPy 2.5.4. [Checkpoint revision](https://huggingface.co/Qwen/Qwen2.5-7B/tree/d149729398750b98c0af14eb82c78cfe92750796)

### Framed size and codec cost

| Fixture | Raw BF16 MiB | Shuffle + LZ4-1 MiB | NF12 MiB | Escaped groups in packed blocks | Raw blocks / total |
|---|---:|---:|---:|---:|---:|
| Qwen down projection | 129.500 | 125.095 | 97.425 | 19,533 / 8,486,912 (0.230%) | 0 / 112 |
| Normal, 4096 × 2048 | 16.000 | 13.961 | 12.013 | 711 / 1,048,576 (0.068%) | 0 / 128 |
| Rounded, repeated rows, 4096 × 2048 | 16.000 | 3.665 | 13.538 | 100,700 / 1,048,576 (9.604%) | 0 / 128 |
| Cache-resident, 128 × 512 | 0.125 | 0.113 | 0.094 | 5 / 8,192 (0.061%) | 0 / 4 |
| Broad exponents, 1024 × 1024 | 2.000 | 2.000 | 2.000 | No packed groups | 32 / 32 |

The Qwen NF12 chunks occupy 102,157,040 bytes, or 12.037 bits/value. The complete file occupies 102,157,351 bytes. Encoding uses a 241-entry integer histogram. The decoder uses block pointers and an eight-word unpack buffer. The following rates count uncompressed BF16 input bytes on encode and output bytes on decode. They are medians of seven warmed passes through `compress2` and `decompress2` at one worker, using preallocated decode destinations and verifying bytes outside timing. The checkpoint was already BF16, so ingestion required no cast.

| OS | Raw encode / decode GiB/s | LZ4 encode / decode GiB/s | NF12 encode / decode GiB/s |
|---|---:|---:|---:|
| macOS | 20.95 / 59.58 | 2.23 / 8.19 | 1.72 / 14.97 |
| Linux VM | 41.02 / 48.01 | 2.64 / 8.63 | 2.82 / 19.55 |

### GEMV on the Qwen projection

Each of 32 balanced process pairs ran seven warm calls after its first call. Times are medians in milliseconds with an FP32 resident destination. Each ratio cell gives the paired median and its one-sided bootstrap 95% upper bound. An upper bound below 1.00 favors fusion.

| OS | Worker allowance | Raw | LZ4 | Buffered NF12 | Fused NF12 | FP32 BLAS | Raw A/A ratio, upper | Fused/raw ratio, upper | Fused/buffered ratio, upper |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| macOS | 1 | 8.07 | 23.26 | 13.54 | 9.54 | 4.89 | 1.000, 1.006 | 1.185, 1.187 | 0.704, 0.705 |
| macOS | 8 | 3.61 | 6.88 | 4.03 | 4.20 | 3.63 | 1.000, 1.001 | 1.162, 1.163 | 1.043, 1.044 |
| Linux VM | 1 | 7.95 | 22.34 | 14.40 | 10.15 | 9.05 | 0.998, 1.007 | 1.276, 1.281 | 0.705, 0.706 |
| Linux VM | 8 | 4.67 | 12.78 | 8.81 | 8.06 | 9.05 | 1.002, 1.006 | 1.730, 1.743 | 0.900, 0.945 |

At one worker, fusion removed 29–30% of the buffered NF12 time on both systems. It took 19% longer than raw on macOS and 28% longer on Linux. Both paired upper bounds exceeded the 1.00 enablement threshold. The raw and fused kernels widen at consumption and use the same eight FP32 accumulator lanes. All 112 NF12 blocks ran fused on Qwen, with zero decoded matrix bytes. The buffered arm materialized 135,790,592 BF16 bytes. The fused and raw arms execute seven output jobs, capped at three simultaneous workers under the 64 MiB request budget. Buffered NF12 and LZ4 admit six. For a one-worker request, fused reserves about 18.6 MiB including the fallback cache and file-fetch allowance. Buffered NF12 reserves about 9.3 MiB. At eight requested workers the corresponding reservations are about 55.6 MiB. Byte counters describe logical chunk fetches. File-backed runs reopened the array without evicting OS or hypervisor caches.

| OS, one worker | First raw / buffered / fused ms | Warm fused GFLOP/s | Peak RSS raw / buffered / fused MiB | Resident Arm BFDOT ms | Widen 32 rows + SGEMV ms |
|---|---:|---:|---:|---:|---:|
| macOS | 9.01 / 14.72 / 10.26 | 14.24 | 135.9 / 113.1 / 103.8 | 2.75 | 4.91 |
| Linux VM | 7.97 / 14.90 / 10.27 | 13.37 | 137.5 / 115.0 / 105.5 | 2.76 | 7.63 |

The public call allocates, rounds once to BF16, and writes an LZ4-1 result. These measurements and the reopened C calls are single-process diagnostics, with seven warmed repetitions. Each cell gives raw BF16 / buffered NF12 / fused NF12 milliseconds. The matched C stored-output call uses the same result policy.

| OS | Worker allowance | Public RAM | Public reopened | C reopened first | C reopened warm | C RAM + stored output warm |
|---|---:|---:|---:|---:|---:|---:|
| macOS | 1 | 8.42 / 13.79 / 9.62 | 15.62 / 22.18 / 18.01 | 16.11 / 19.98 / 15.51 | 15.12 / 19.15 / 14.87 | 8.22 / 13.55 / 9.55 |
| macOS | 8 | 3.19 / 4.55 / 3.72 | 15.45 / 15.24 / 13.63 | 11.61 / 12.84 / 10.27 | 10.35 / 9.59 / 9.28 | 3.08 / 3.09 / 3.55 |
| Linux VM | 1 | 8.13 / 14.53 / 10.21 | 11.81 / 17.53 / 13.02 | 12.97 / 18.34 / 13.52 | 11.79 / 17.29 / 12.86 | 8.06 / 14.44 / 10.16 |
| Linux VM | 8 | 4.50 / 7.68 / 4.00 | 9.06 / 8.82 / 7.94 | 13.25 / 19.04 / 13.63 | 13.37 / 15.73 / 13.23 | 4.40 / 8.14 / 8.47 |

The synthetic single-process sweeps used a resident FP32 destination. Each pair below gives raw / fused warm milliseconds. The broad-exponent case returned all 32 blocks raw.

| Fixture | macOS 1 | macOS 8 | Linux VM 1 | Linux VM 8 |
|---|---:|---:|---:|---:|
| random | 0.927 / 1.200 | 0.147 / 0.182 | 0.913 / 1.289 | 0.720 / 1.194 |
| correlated | 0.911 / 1.315 | 0.151 / 0.206 | 0.913 / 1.447 | 0.749 / 1.216 |
| cache | 0.007 / 0.011 | 0.008 / 0.010 | 0.007 / 0.011 | 0.008 / 0.011 |
| high-escape | 0.099 / 0.107 | 0.055 / 0.055 | 0.122 / 0.126 | 0.062 / 0.119 |

### Reproduction and compatibility

Build Python-Blosc2 against the sibling native branch with `CMAKE_ARGS="-DFETCHCONTENT_SOURCE_DIR_BLOSC2=/absolute/path/to/c-blosc2.codeberg"` in the `blosc2` environment. Python uses NumPy BF16 when present, otherwise the optional `ml_dtypes.bfloat16`. C clients can use the installed `b2nd_matmul.h` without either Python package. Pass `cparams={"codec": blosc2.Codec.BLIZZ}` to `blosc2.asarray`. At levels 1–5, Blizz automatically packs suitable BF16 blocks for direct consumption. For full-width row bands and a contiguous BF16 vector, `weights @ vector` returns a BF16 array.

From `bench/compute-migration`, run the following against the built wheel. Set `prefix` to the installed Blosc2 directory containing `include` and `lib`. On Linux, set `B2ND_BENCH_BLAS` to the installed LP64 OpenBLAS library. The C client checks the selected backend when that variable is supplied. Export the tensor's contiguous BF16 bytes from the pinned safetensors shard for `weights.bf16`.

```sh
for f in cache random correlated high-escape qwen; do
  python bf16_gemv.py prepare "/tmp/bf-fixtures/$f" "$f" --weights weights.bf16
done
cc -std=c11 -O3 -I"$prefix/include" linalg_views.c -L"$prefix/lib" -Wl,-rpath,"$prefix/lib" -lblosc2 -lm -o /tmp/bf-replay
python bf16_gemv_pairs.py /tmp/bf-replay /tmp/bf-fixtures /tmp/bf-results
python bf16_gemv.py codec /tmp/bf-fixtures/qwen
python bf16_gemv.py public /tmp/bf-fixtures/qwen buffered --threads 1
```

The resident controls in `bf16_controls.c` take `band` or `bfdot`, followed by the raw tensor, `x.bin` and `ref.bin`. On macOS, compile with `cc -O3 -mcpu=native bf16_controls.c -framework Accelerate` and set `VECLIB_MAXIMUM_THREADS=1`. On Linux arm64 with BF16 instructions, compile with `cc -O3 -march=armv8.6-a+bf16 bf16_controls.c -lopenblas -lm` and set `OPENBLAS_NUM_THREADS=1`.

The release tests exercise all 65,536 BF16 patterns, the golden payload, a marker collision, malformed data, zero inner dimensions, signed zero/NaNs, an odd row width, mixed packed/raw/special frames, both byte orders, persistence, and output alias and scratch rejection. The focused Python suites passed 427 tests with one skip on macOS and 428 on Linux. The native codec and matrix tests also passed under ASan and UBSan on macOS. The portable unpacker also passed the exhaustive codec test in an x86-64 build. Building the Python changes against the original C base passed 426 focused tests with two skips. Codec ID 246 and its payload are experimental. A reader needs a compatible codec-enabled build.

macOS FP32/64 public GEMV controls had one-sided upper candidate/baseline ratios of FP32/1 1.010, FP64/1 1.010, FP32/8 1.042, FP64/8 1.021. All four met the 5% warm budget.

Linux VM FP32/64 public GEMV controls had one-sided upper candidate/baseline ratios of FP32/1 1.005, FP64/1 1.005, FP32/8 1.015, FP64/8 1.032. All four met the 5% warm budget.

### Apple silicon BF16 dot-product dispatch

On Apple silicon with `hw.optional.arm.FEAT_BF16`, BF16 GEMV now uses a native
`BFDOT` kernel. Python automatically fuses eligible NF12 blocks when the user has
chosen NF12 storage. This decision compares two ways of multiplying the *same*
NF12 matrix. Raw BF16 remains faster on the in-memory Qwen projection and uses
129.50 MiB, compared with 97.43 MiB for NF12.

The following medians cover the native GEMV call on the M4 Pro, with the framed
matrix in RAM, a resident vector, and an FP32 destination. Each of 32 balanced
fresh-process comparisons per worker allowance used seven warm calls per arm.
Both builds used the same compiler, optimization, and four-group NF12 decoder.
The control was built with `-DHAVE_APPLE_BFDOT=OFF`. All storage paths admitted
six workers at an allowance of eight under the 64 MiB request budget. A reader
can borrow the encoded matrix bytes directly from an in-memory frame.

| Worker allowance | Actual workers | Raw widening ms | Raw BFDOT ms | Buffered NF12 widening ms | Buffered NF12 BFDOT ms | Fused NF12 widening ms | Fused NF12 BFDOT ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 7.44 | 4.53 | 10.72 | 7.92 | 9.29 | 5.41 |
| 8 | 6 | 2.33 | 1.38 | 3.59 | 2.71 | 2.77 | 1.65 |

At one worker the fused BFDOT call took 42% less time than fused widening,
32% less than buffered BFDOT, and 19% more than raw BFDOT. The one-sided
bootstrap 95% upper bounds on these three paired time ratios were 0.585, 0.682,
and 1.203. At eight requested workers they were 0.5964, 0.6151, and 1.1935.
The duplicate raw control had upper bounds of 1.007 and 1.003.

The public Python call also allocates and writes its compressed BF16 output.
These are single-process medians over eleven warmed calls. Reopened files used
the ordinary OS page cache.

| Worker allowance | Matrix storage | Raw BF16 ms | Buffered NF12 ms | Automatic NF12 ms |
|---:|---|---:|---:|---:|
| 1 | RAM | 4.60 | 8.04 | 5.51 |
| 1 | Reopened file | 11.36 | 16.23 | 13.46 |
| 8 | RAM | 1.19 | 3.36 | 1.44 |
| 8 | Reopened file | 13.78 | 13.03 | 11.87 |

On Qwen, raw, buffered, and fused BFDOT produced bit-identical FP32 results for
all 3,584 rows at both allowances. The maximum absolute difference from the
FP64 reference was 3.89e-6. All 112 NF12 blocks fed the dot product directly,
avoiding 129.5 MiB of decoded matrix data per call. Four ordinary groups yield
32 BF16 values from 48 bytes. Escapes go through the checked codec unpacker.
The hardware kernel has a different reduction order from widening. Extreme
exponents and nonfinite inputs use the widening kernel to preserve its handling
of exceptional values. [Arm BFDOT instruction semantics](https://www.scs.stanford.edu/~zyedidia/arm64/bfdot_advsimd_vec.html)

The focused Python suites passed 427 tests with one skip on macOS, 428 on the
Linux arm64 VM, and 426 with two skips against the original native library.
Native tests passed with hardware dispatch enabled and forced off, and the NF12,
BF16, and matmul view tests passed under ASan and UBSan. A file-backed 32 MiB
input chunk exercised automatic fallback to buffered GEMV under the 64 MiB
scratch budget. Hardware speedups were measured on one M4 Pro.

To reproduce the paired run, build and link a second replay as above against a
separate C installation configured with `-DHAVE_APPLE_BFDOT=OFF`. Run from
`bench/compute-migration` with the same fixtures.

```sh
python bf16_gemv_pairs.py /tmp/bf-replay /tmp/bf-fixtures /tmp/bfdot-results --widening-replay /tmp/bf-replay-widen
python bf16_gemv.py public /tmp/bf-fixtures/qwen auto --threads 1 --repeat 11
```

### M4 Pro native GEMV profile and bandwidth

The same 3,584 × 18,944 Qwen down projection has 67,895,296 BF16 weights.
A pass consumes 135,790,592 logical BF16 bytes. The NF12 chunks occupy
102,157,040 bytes including chunk headers. The vector and FP32 GEMV destination
were resident, and the frames were already in memory. All GEMV arms produced
the same FP32 digest. The fused arm consumed all 112 matrix blocks directly.

The table gives medians of 12 fresh processes per arm with 21 warmed calls
per process in balanced order. Profiling ran separately. GB/s is decimal.
Stored GB/s counts matrix chunk bytes. Logical GB/s counts BF16 matrix bytes
processed or written. GFLOP/s counts a multiply and an add per weight. The
identical numeric values for logical GB/s and GFLOP/s follow from two bytes
and two FLOPs per BF16 weight. These are application throughputs. Cache reuse,
vector reads, and physical DRAM transfers are outside the byte accounting.

| Native C operation | Workers | Warm ms | Stored GB/s | Logical BF16 GB/s | GFLOP/s |
|---|---:|---:|---:|---:|---:|
| Raw BF16 GEMV | 1 | 4.413 | 30.8 | 30.8 | 30.8 |
| Buffered NF12 GEMV | 1 | 7.736 | 13.2 | 17.6 | 17.6 |
| Fused NF12 GEMV | 1 | 5.240 | 19.5 | 25.9 | 25.9 |
| NF12 decode to BF16 | 1 | 3.299 | 31.0 | 41.2 | — |
| Raw BF16 GEMV | 6 | 1.372 | 99.0 | 99.0 | 99.0 |
| Buffered NF12 GEMV | 6 | 2.678 | 38.2 | 50.7 | 50.7 |
| Fused NF12 GEMV | 6 | 1.623 | 63.0 | 83.7 | 83.7 |
| NF12 decode to BF16 | 6 | 1.130 | 90.4 | 120.2 | — |

The standalone decoder passed the 14 resident NF12 chunk pointers in sequence
to `blosc2_decompress_ctx`, reusing one context configured for one or six
threads. It wrote the full matrix into one preallocated BF16 buffer and checked
every byte against the original tensor before and after the timed series.

Instruments Time Profiler sampled 1,000 calls per recording at 1 ms. The
steady-state window extended from the first observed kernel sample plus 30 ms to
the last minus 30 ms. Percentages below are exclusive running CPU samples across
all benchmark threads. The pool column combines `shared_pool_worker` and
`submit_shared_pool_job`.

| Six-worker recording | Samples | Hottest function | Samples in function | Pool |
|---|---:|---|---:|---:|
| Raw BF16 GEMV | 5,336 | `bf16_dot_apple` | 88.8% | 10.0% |
| Fused NF12 GEMV | 6,167 | `bf16_dot_apple` | 90.6% | 8.3% |
| Standalone NF12 decode | 5,523 | `nf12_decode` | 73.7% | 25.1% |

In the raw kernel the sampled loop loads BF16, checks exponent ranges, and
executes BFDOT into four FP32 accumulators. In the fused kernel, 52.2% of its
own samples landed in the instruction range that loads four NF12 groups, tests
the escape marker, reconstructs the BF16 vectors, and branches on the exponent
window. Another 6.0% landed between entry to the mixed-group path and the raw
kernel path. Instruction-address samples locate hot code. A cycle breakdown
between unpacking, waiting for loads, and arithmetic would require additional
counters.

The machine exposes eight performance cores, four efficiency cores, and the
system BF16 feature. In the fused trace, Instruments observed the kernel on
all eight performance cores over time. The eight-worker request produced seven
512-row jobs. The default 64 MiB scratch budget admitted six workers, and the
executor ran the last job in a separate batch. A second matched run changed
only the C request's `max_scratch_bytes` to 96 MiB. All seven jobs then ran
in one batch, with 64.82 MiB of reported scratch. Raw BF16 fell from 1.372
to 0.739 ms (183.9 GFLOP/s) and fused NF12 from 1.623 to 0.875 ms
(155.2 GFLOP/s, 116.8 GB/s of encoded input). The paired control used the same
12-process, 21-warm-call protocol for both scratch budgets.

For the profiler recordings, use the existing release C replay and the prepared
Qwen fixture from the reproduction instructions above.

```sh
for arm in raw fused; do
  xcrun xctrace record --template 'Time Profiler' --output "$arm.trace" \
    --launch -- /tmp/bf-replay bf16 /tmp/bf-fixtures/qwen "$arm" 8 1000 ram fp32
done
```

### Budget-aware BF16 GEMV row scheduling

For a resident result, native BF16 GEMV partitions rows among the admitted
workers and writes their disjoint ranges directly to the destination. It splits
borrowed matrix chunks at block boundaries when the blocks divide the chunk,
and prefers whole chunks for file reads and buffered decoding. Small jobs and
layouts with too few independent storage units retain the existing grid.
Stored output uses the destination's chunk grid.

The M4 Pro replay used the same Qwen projection, resident BF16 vector, resident
FP32 output and eight-worker allowance as the profile above. Each timing is
the median of 16 fresh processes, with 31 warm calls per process. Before and
after used the same release compiler, dependencies, dot kernel, and replay.
Each randomized ordering was also run in reverse.

| Scratch limit | Jobs / workers before → after | Raw BF16 before → after, ms | Fused NF12 before → after, ms |
|---|---|---:|---:|
| 64 MiB | 7 / 6 → 6 / 6 | 1.389 → 0.858 | 1.642 → 1.016 |
| 96 MiB | 7 / 7 → 8 / 8 | 0.739 → 0.651 | 0.878 → 0.774 |

At the default 64 MiB, the paired median latency decreased by 38% for
both formats. At 96 MiB both decreased by 12%. New fused/raw paired time
ratios were 1.185 and 1.187, respectively. All 112 NF12 blocks ran fused
with zero decoded matrix bytes. The raw and fused results matched bit for
bit. At 96 MiB the two paths delivered 208.6 and 175.4 GFLOP/s with framed
weights of 129.5 and 97.4 MiB. Block-aligned jobs may borrow the same chunk
from memory. The encoded-byte counter charges each such borrow at chunk size.

A separate public Python check explicitly stored the output with NF12 in
256-element chunks. Using a resident vector, raw and fused matrix inputs took
1.162 and 1.361 ms. Using an NF12-stored vector they took 2.042 and 2.233 ms.
These are medians of 32 warm calls in one process at the default scratch limit.
All four produced identical BF16 values and used 14 output jobs and six workers.

To reproduce the native comparison, build the release C replay as above and
pass the scratch limit in MiB as its final argument. Omitting it uses the
library default.

```sh
for budget in 64 96; do
  for arm in raw fused; do
    /tmp/bf-replay bf16 /tmp/bf-fixtures/qwen "$arm" 8 31 ram fp32 "$budget"
  done
done
```

### BF16/NF12 matrix and tensor contractions

The M4 Pro sweep uses the Qwen2.5-7B layer 0 down projection above, 3,584 × 18,944. Its NF12 chunks occupy 97.425 MiB and the raw BF16 weights occupy 129.5 MiB. Each RHS column rotates the same BF16 seed vector by a different offset. The standalone C replay holds the weight frame and RHS in RAM, writes FP32 to a resident destination and requests eight workers with the default 64 MiB scratch budget. Six workers were admitted for the stored weights. The dense control uses an independently widened resident FP32 matrix, resident FP32 RHS, and the native Accelerate backend. Each native entry is the median of three fresh-process medians, with eleven warm calls per process and shuffled case order.

| RHS columns | Raw BF16 auto ms | NF12 auto ms | NF12 ordinary decode ms | Repeated NF12 GEMV ms | Resident FP32 ms | Public all-NF12 ms | NF12 auto scratch MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.861 | 1.042 | 2.154 | 1.034 | 1.484 | 1.386 | 55.55 |
| 2 | 1.605 | 1.858 | 10.587 | 2.079 | 3.280 | 2.538 | 56.44 |
| 4 | 3.235 | 3.722 | 10.420 | 4.141 | 2.904 | 4.517 | 57.33 |
| 8 | 7.009 | 5.694 | 10.396 | 8.288 | 3.190 | 6.581 | 57.19 |
| 16 | 7.130 | 5.761 | 10.605 | 16.572 | 3.196 | 6.656 | 57.33 |
| 32 | 7.982 | 6.277 | 11.223 | 33.139 | 3.838 | 7.214 | 57.62 |
| 64 | 10.079 | 10.691 | 13.044 | 66.240 | 4.961 | 8.901 | 58.18 |

The dense control paid a separate one-time 8.0 ms to decode the NF12 matrix and 31.7 ms to widen into newly allocated FP32 storage, including first touch. Widened weights alone occupy 259 MiB. The ordinary NF12 path decoded 129.5 MiB of matrix chunks per call. The direct path reported zero ordinary matrix-decoder bytes at every width. For widths 2–64 it fetched 102,157,040 encoded matrix bytes. The one-column scheduling grid counted 131,345,136 logical chunk-read bytes because workers shared some chunks. These software counters measure logical reads.

On eligible Apple silicon row bands, one column uses the existing BFDOT GEMV. Tiles of two through four columns share unpacked weights between pairs of FP32 dot accumulators. Wider tiles unpack weights into bounded FP32 panels for repeated use by the selected GEMM backend. An early eight-column paired-dot prototype took about 7.2 ms, versus 5.7 ms with the panel route. Extreme exponents use widening arithmetic. Portable builds use buffered panels by default and can request direct row-band consumption explicitly. With arbitrary strides, batches and tensor axes the bounded reader handles ordinary NF12, raw blocks and other admitted storage. Persisted output compresses once per complete output chunk.

The public column uses thirteen warm `blosc2.matmul` calls with NF12 weights, NF12 RHS, and a newly allocated BF16 output compressed with NF12. Input RHS chunks are 2,048 rows. Output chunks and blocks are 256 and 64 full-width rows. This column includes Python entry, output allocation, final rounding, and output compression. The resident C column uses a different output grid and placement. For a multi-chunk GEMV RHS, sharing the decoded vector reduced the public decode count from 35,840 to 10 on this geometry.

To reproduce, build the existing standalone replay command above and prepare the Qwen fixture with the ID 41 build. Run `./replay gemm qwen auto 8 8 11` for eight columns and eight requested workers. The other arms are `raw`, `panel`, `stream`, `columns`, and `dense`. Run `python bf16_gemv.py gemm qwen --threads 8 --repeat 13` for the public sweep. The C replay checks distinct RHS columns against FP64 reductions on sampled rows. The public sweep checks decoded BF16 results. Release checks covered 54 macOS b2nd/codec tests and 431 Python linalg tests with one skip. Four focused C tests passed under ASan/UBSan on macOS and on Linux arm64 with the portable dispatch.

### Production projection with stored BF16 and NF12 weights

Before the batch-first fast path below, the public projection on the M4 Pro `blosc2.matmul(X, W, transpose_b=True)` used ordinary weight decoding throughout. With resident weights and a 14-chunk output, changing the weight codec moved the paired median latency by at most 1.2% for NF12 output. Computing `(W @ X.T).T` on the same stored operands was faster on both projections, including the cost of returning the batch-first BF16 result.

Both weights come from layer 0 of the same Qwen2.5-7B checkpoint. The MLP down projection has shape (3584, 18944) and occupies 129.500 MiB raw or 97.425 MiB with NF12. The attention query projection, `model.layers.0.self_attn.q_proj.weight`, has shape (3584, 3584) and occupies 24.500 or 18.399 MiB. Both use 256-row chunks and 32-row full-width blocks. The query tensor is in the first shard and its little-endian BF16 bytes have SHA-256 `78d65273babb5185143ef615e459b3c418e0ad375e2a81c3f0fee15912411b52`. [Pinned checkpoint](https://huggingface.co/Qwen/Qwen2.5-7B/tree/d149729398750b98c0af14eb82c78cfe92750796)

**Resident weights.** Each timing is in milliseconds. In paired cells the first value uses raw BF16 weights and the second uses NF12 weights. X always uses NF12. Both layouts return a newly allocated (batch, 3584) BF16 array. The weight-first timing includes creating a raw BF16 intermediate and materializing its transpose with the requested output codec. Scratch is native matmul scratch, including its decode cache. The separate output transpose is outside that counter.

| Projection | Batch | Direct, raw output | Direct, NF12 output | Weight-first, NF12 output | Scratch MiB, direct / weight-first |
| --- | ---: | ---: | ---: | ---: | ---: |
| Down | 1 | 32.23 / 32.56 | 32.64 / 32.67 | 2.49 / 2.70 | 58.8 / 56.2 |
| Down | 8 | 38.03 / 37.98 | 37.78 / 38.09 | 8.54 / 8.04 | 59.1 / 59.1 |
| Down | 32 | 38.54 / 38.93 | 38.87 / 39.22 | 11.44 / 11.13 | 60.7 / 60.7 |
| Down | 64 | 40.65 / 40.56 | 40.93 / 40.77 | 16.41 / 16.03 | 61.4 / 61.4 |
| Query | 1 | 4.75 / 4.75 | 4.78 / 4.78 | 1.31 / 1.34 | 32.2 / 14.3 |
| Query | 8 | 5.18 / 5.13 | 5.13 / 5.14 | 2.12 / 2.07 | 30.8 / 16.8 |
| Query | 32 | 5.25 / 5.29 | 5.26 / 5.33 | 2.54 / 2.47 | 32.9 / 18.9 |
| Query | 64 | 5.54 / 5.60 | 5.62 / 5.56 | 3.27 / 3.20 | 35.8 / 21.8 |

At batch 32, both down-projection layouts used six workers and 60.7 MiB of scratch under the default 64 MiB limit. With all operands stored as NF12, ordinary decoding produced 147.0 MiB in the direct call and 17.5 MiB in the weight-first matmul. The difference equals one decoded weight matrix. Only weight-first reported fused NF12 blocks. These counters measure logical decoder output. The earlier six-worker raw/NF12 timing reversal for the standalone weight-first GEMM remains an open question.

**Default output chunking.** Omitting both `chunks` and `blocks` gave one (batch, 3584) output chunk, one task and one worker for every direct call, with eight workers requested. The resident all-NF12 down projection took 133.38, 143.61, 146.69 and 152.56 ms at batches 1, 8, 32 and 64. The query projection took 25.05, 26.73, 27.49 and 28.49 ms. With explicit (batch, 256) chunks there were 14 tasks, with six workers for down and eight for query. These default-grid timings are medians of three fresh-process medians with five warm calls per case.

**File-backed weights.** The same arrays were opened read-only before timing, with a warm OS file cache. The activations and output were resident. With the explicit grid and NF12 output, the paired median NF12 weight penalty for direct down projection was 2.5–4.4% across the four batches. NF12 reduced direct query latency by 12.6–14.7%. At batch 32, raw/NF12 weights took 48.43/49.54 ms for direct down and 7.66/6.68 ms for direct query. Weight-first took 25.52/26.48 ms and 5.38/4.15 ms respectively. The file-backed down weight-first arm admitted three workers.

**Protocol and correctness.** Each explicit-grid timing is the median of five fresh-process medians with seven warm calls per case. The processes varied case order, and each round shuffled layout, weight codec and output codec. Input rows came from a fixed seed-42 Gaussian activation matrix rounded to BF16, using the same prefix for each batch. X used (batch, 2048) chunks and (batch, 256) blocks. Explicit output blocks were (batch, 64). Timing covered the public Python call through the completed stored output. Setup, reference computation and readback were outside the interval. These are isolated linear projections without bias or checkpoint-load time.

The harness verified every stored weight word and every output against FP64 reductions (`rtol=0.004`, `atol=0.001`). Each layout produced identical BF16 bits across the weight/output codecs. The layouts also matched bit-for-bit at batches 8, 32 and 64. At batch 1 both layouts met the FP64 tolerance and produced different hashes on both projections.

To reproduce, use the BF16 and NF12-enabled build and the two exported little-endian BF16 tensors. Run from `bench/compute-migration` with fresh fixture directories. The command emits one JSON record per case with median latency and the native execution report. [Build and down-projection fixture](#reproduction-and-compatibility)

```sh
python bf16_gemv.py prepare /tmp/bf-fixtures/down qwen --weights down.bf16
python bf16_gemv.py prepare /tmp/bf-fixtures/query qwen-query --weights query.bf16
for fixture in /tmp/bf-fixtures/down /tmp/bf-fixtures/query; do
  for seed in 9213 9214 9215 9216 9217; do
    python bf16_gemv.py projection "$fixture" --order-seed "$seed"
    python bf16_gemv.py projection "$fixture" --order-seed "$seed" --file
  done
  for seed in 9213 9214 9215; do
    python bf16_gemv.py projection "$fixture" --order-seed "$seed" --repeat 5 --default-grid
  done
done
```

### Native batch-first BF16 projection

For an eligible transposed raw BF16 or NF12 weight matrix, the native executor computes by physical weight rows and writes the result in batch-first order. It splits a large output chunk across workers when the destination grid supplies too few tasks. Workers fill disjoint features. One owner encodes and publishes the completed chunk. This preserves the requested output shape, chunks, blocks and codec. The fast path supports a resident destination and stored BF16 or FP32 output.

The M4 Pro runs below used `blosc2.matmul(X, W, transpose_b=True)` with resident weights, NF12 activations and NF12 output. All calls used the default output grid, an eight-worker request and the default 64 MiB scratch budget. Times are medians of three fresh-process medians, with seven warm calls per case. Both weight codecs produced identical output bits for each projection and batch. Every output was checked against FP64.

| Tokens | Down, raw BF16 ms | Down, NF12 ms | Query, raw BF16 ms | Query, NF12 ms |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.27 | 1.46 | 0.34 | 0.37 |
| 8 | 6.30 | 6.76 | 1.09 | 1.02 |
| 32 | 9.54 | 9.86 | 1.56 | 1.60 |
| 64 | 14.53 | 15.15 | 2.41 | 2.41 |

At 32 tokens, the previous all-NF12 default-grid times were 146.69 ms for down and 27.49 ms for query. Both outputs still occupied one chunk. The new path used six workers and 61.09 MiB of scratch for down, and eight workers and 19.22 MiB for query. On the same machine the single-worker NEON codec encoder packed the down weights in 21.89 ms versus 52.47 ms for the previous scalar implementation, with byte-identical compressed blocks.

Run `python bench/linalg-qwen-blizz.py` from the repository root for a short public benchmark with codec, GEMV and GEMM timings. The script downloads the pinned down-projection tensor on first use and verifies its checksum. For the two-shape sweep use the `projection --default-grid` commands in the preceding section. [Quick benchmark](../bench/linalg-qwen-blizz.py)
