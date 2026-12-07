# Private opt-in binding; ordinary NativeGraph dispatch is unchanged.
cdef extern from "b2nd_exec_bridge.h":
    ctypedef struct me_error:
        char message[256]
    ctypedef struct me_fp_status:
        unsigned flags
        c_bool supported
    ctypedef union b2_exec_fp_scope:
        pass
    int b2_exec_fp_begin(b2_exec_fp_scope *, me_fp_status *, me_error *)
    int b2_exec_fp_end(b2_exec_fp_scope *, me_error *)
    int b2_exec_borrow_map_handle(const void *, const char *const *, size_t,
                                 void **, me_error *) nogil
    int b2_exec_map_borrow_available()
    int b2_exec_expression_metadata(const char *, const me_input_spec *, size_t,
                                    me_dtype *, int *, me_error *) nogil
    ctypedef struct b2_exec_node:
        int op, dtype, slot, nargs, weak
        int args[3]
        size_t itemsize, scalar_size
        unsigned char scalar[16]
        int has_axes, keepdims, has_initial, initial_dtype, initial_weak
        size_t naxes, initial_size
        int axes[16]
        unsigned char initial_scalar[16]
        double ddof
        char function[32]
        int has_where, where
        int include_initial
    ctypedef struct b2_exec_meta:
        int dtype, ndim
        size_t itemsize
        int64_t shape[16]
    ctypedef struct b2_exec_info:
        int dtype, reduction, identity, map_dtype, reducer, partitionable, has_jit
        const char *fp_mode
        const char *math_backend
        const char *sleef_accuracy
        size_t itemsize, ninputs, nitems, tile_items, mapped_bytes, reducer_bytes, output_items
        size_t plan_metadata_bytes, schedule_metadata_bytes
        size_t ndim, broadcast_gather_bytes
        int64_t shape[16]
        int has_axes, keepdims, has_initial, pairwise_sum, has_where
        size_t naxes, output_ndim, reduction_groups, reduction_lanes
        int axes[16]
        int64_t output_shape[16]
    ctypedef struct me_buffer:
        const void *data
        size_t capacity
    ctypedef struct me_mut_buffer:
        void *data
        size_t capacity
    ctypedef struct b2_exec_report:
        size_t tiles, map_calls, direct_tiles, mapped_bytes
        me_fp_status fp
        size_t tasks, worker_bytes, gather_bytes, gathered_bytes
        size_t staging_bytes
        size_t interpreter_calls, jit_calls
        unsigned cast_flags, scan_arithmetic_flags
        uint64_t complex_map_ops, complex_map_flags
        int mean_divide_flags
    ctypedef struct b2_exec_storage_report:
        b2_exec_report execution
        size_t decode_bytes, storage_metadata_bytes, decodes, decoded_bytes, cache_hits, read_spans
        size_t evaluated_groups, max_group_items
        size_t output_buffer_bytes
    ctypedef struct b2_exec_reduce_opts:
        int has_axes, keepdims, has_initial, initial_dtype, initial_weak
        int has_where, accumulator
        size_t naxes, initial_size
        int axes[16]
        unsigned char initial_scalar[16]
    ctypedef struct b2_exec_partition_spec:
        size_t ndim
        int64_t domain[16]
        int64_t partitions[16]
        int has_selection
        int64_t sel_start[16]
        int64_t sel_stop[16]
    ctypedef struct b2_exec_view:
        const void *base
        size_t capacity, offset
        int64_t strides[16]
        unsigned byte_order
    ctypedef struct b2_exec_output_view:
        void *base
        size_t capacity, offset
        int64_t strides[16]
    int b2_integer_affine_available()
    int b2_extended_eye_available()
    int b2_integer_affine(b2nd_context_t *, b2nd_array_t **, int64_t, int64_t)
    int b2_generator_available()
    int b2_generate(b2nd_context_t *, b2nd_array_t **, const void *, int, const int64_t *) nogil
    int b2_repeat_available()
    int b2_repeat_bytes(b2nd_context_t *, b2nd_array_t **, const uint8_t *, size_t)
    int b2_eye(b2nd_context_t *, b2nd_array_t **, int64_t)
    int b2_matmul_integer_available()
    int b2_matmul_integer(const b2nd_array_t *, const b2nd_array_t *, b2nd_array_t *) nogil
    int b2_random_pcg64_available()
    int b2_random_pcg64(b2nd_array_t *, const uint64_t *, size_t) nogil
    int b2_group_counts_available()
    int b2_group_sum_mean_available()
    int b2_group_sum_mean(b2nd_array_t *, b2nd_array_t *, b2nd_array_t *, int, int, uint16_t *, double *,
                         size_t, size_t *, size_t) nogil
    int b2_group_counts(b2nd_array_t *, b2nd_array_t *, b2nd_array_t *, uint16_t *, int64_t *,
                        size_t, size_t *, size_t) nogil
    int b2_affine_available()
    int b2_affine(b2nd_context_t *, b2nd_array_t **, double, double)
    ctypedef int b2_sort_dtype
    int b2_sort_rows_available()
    int b2_sort_rows(b2nd_array_t *, b2_sort_dtype, b2nd_array_t *, size_t) nogil
    int b2_sort_extended_available()
    enum:
        B2ND_SORT_FLOAT16
        B2ND_SORT_TIME64
        B2ND_SORT_ISNAN32
        B2ND_SORT_ISNAN64
        B2ND_SORT_FLOAT16_NAN_FIRST
        B2ND_SORT_SWAPPED
    int b2_sort_text_available()
    int b2_select_available()
    int b2_select_nd_available()
    int b2_select_broadcast_available()
    int b2_select_fields_available()
    int b2_select_report_available()
    int b2_select_fields_report(void *, b2nd_array_t **, size_t *, b2_sort_dtype *, size_t, b2nd_array_t *, int, b2nd_array_t *, int64_t *, size_t, size_t, b2_exec_storage_report *) nogil
    int b2_select(void *, b2nd_array_t *, size_t, int, b2nd_array_t *, int, b2nd_array_t *, int64_t *, size_t, size_t) nogil
    int b2_sort_runs_available()
    int b2_sort_subset(b2nd_array_t *, const size_t *, const b2_sort_dtype *, size_t,
                       const int64_t *, size_t, int64_t *, size_t, size_t) nogil
    int b2_sort_available()
    int b2_sort_indices(b2nd_array_t *, const size_t *, const b2_sort_dtype *, size_t,
                        int64_t *, size_t, size_t) nogil
    ctypedef void b2_field_reader
    int b2_take_rows(b2nd_array_t *, const int64_t *, size_t, b2nd_array_t *, size_t) nogil
    int b2_field_counts_available()
    int b2_random_sample_available()
    int b2_random_sample(b2nd_array_t *, const uint64_t *, size_t, int, double, double, uint64_t, uint64_t, int) nogil
    int b2_field_cache_available()
    size_t b2_field_decodes(b2_field_reader *)
    int b2_field_available()
    int b2_field_select(b2_field_reader *, const int64_t *, const int64_t *, const int64_t *)
    int b2_field_open(b2nd_array_t *, size_t, size_t, size_t, b2_field_reader **)
    void b2_field_free(b2_field_reader *)
    int b2_field_read(b2_field_reader *, const size_t *, size_t, void *, size_t) nogil
    ctypedef int (*b2_exec_source_read_fn)(void *, const size_t *, size_t, void *, size_t, me_error *) noexcept nogil
    ctypedef struct b2_exec_source:
        int dtype, ndim
        size_t itemsize
        int64_t shape[16]
        void *context
        b2_exec_source_read_fn read
    ctypedef int (*b2_exec_sink_write_fn)(void *, size_t, size_t, const void *, size_t, me_error *) noexcept nogil
    ctypedef struct b2_exec_sink:
        int dtype, ndim
        size_t itemsize
        int64_t shape[16]
        void *context
        b2_exec_sink_write_fn write
    ctypedef struct b2_exec_callback_report:
        b2_exec_report execution
        size_t read_calls, read_items, max_read_items, read_bytes
        size_t write_calls, write_items, max_write_items, written_bytes
        size_t index_buffer_bytes, output_buffer_bytes
    int b2_exec_available()
    int b2_signed_ddof_available()
    int b2_degenerate_ddof_available()
    int b2_exec_mean_available()
    int b2_compiler_options_available()
    int b2_reduction_sources_available()
    int b2_exec_scan_available()
    int b2_exec_complex_reductions_available()
    int b2_exec_streamed_reductions_available()
    int b2_exec_expression_mask_available()
    int b2_exec_masked_statistics_available()
    int b2_exec_masked_sources_available()
    int b2_exec_automatic_schedule_available()
    int b2_exec_strided_storage_output_available()
    int b2_exec_prepare(const b2_exec_node *, size_t, size_t, uint32_t, int, int, int, int, int, int, const me_jit_options *, void **, me_error *) nogil
    void b2_exec_free(void *)
    void b2_exec_schedule_free(void *)
    int b2_exec_describe(const void *, b2_exec_info *)
    int b2_exec_specialize(const void *, const b2_exec_meta *, size_t, size_t, size_t, int, unsigned,
                          void **, me_error *) nogil
    int b2_exec_schedule_describe(const void *, b2_exec_info *)
    int b2_exec_execute_into(const void *, const b2_exec_view *, size_t, const b2_exec_output_view *,
                             unsigned, size_t, size_t, int, size_t, b2_exec_report *, me_error *) nogil
    int b2_exec_execute_alias(const void *, const b2_exec_view *, size_t, const b2_exec_output_view *,
                              size_t, unsigned, size_t, size_t, int, size_t, b2_exec_report *,
                              me_error *) nogil
    int b2_exec_execute_arrays(const void *, const void *const *, const b2_exec_view *, size_t,
                               const b2_exec_output_view *, unsigned, size_t, size_t, size_t, int, size_t,
                               b2_exec_storage_report *, me_error *) nogil
    int b2_exec_execute_to_array(const void *, const void *const *, const b2_exec_view *, size_t,
                                 void *, unsigned, size_t, size_t, size_t, int, size_t,
                                 b2_exec_storage_report *, me_error *) nogil
    int b2_exec_admit_array_output(const void *, const void *const *, const b2_exec_view *, size_t,
                                    void *, int *, me_error *) nogil
    int b2_exec_execute_sources(const void *, const b2_exec_source *, const b2_exec_view *, size_t,
                                void *, size_t, const b2_exec_sink *, unsigned, size_t, size_t,
                                b2_exec_callback_report *, me_error *) nogil
    int b2_exec_execute_sources_into(const void *, const b2_exec_source *, const b2_exec_view *, size_t,
                                     const b2_exec_output_view *, unsigned, size_t,
                                     b2_exec_callback_report *, me_error *) nogil
    int b2_exec_artifact_has_core(const void *)
    int b2_exec_prepare_artifact_kernel(const void *, int, const b2_exec_reduce_opts *,
                                        void **, me_error *) nogil
    int b2_exec_prepare_core_kernel(const void *, int, const b2_exec_reduce_opts *,
                                    void **, me_error *) nogil
    int b2_exec_specialize_partitions(const void *, const b2_exec_meta *, size_t,
                                      const b2_exec_partition_spec *, size_t,
                                      void **, me_error *) nogil
    int b2_exec_execute_partitions(const void *, const void *const *, const b2_exec_view *,
                                   const b2_exec_source *, size_t, void *, size_t, unsigned,
                                    size_t, size_t, b2_exec_storage_report *, me_error *) nogil
    int b2_exec_admit_partitions(const void *, const void *const *, const b2_exec_view *,
                                const b2_exec_source *, size_t, int *, me_error *) nogil


def _b2nd_exec_available():
    return bool(b2_exec_available())


def _b2nd_exec_mean_available():
    return bool(b2_exec_mean_available())


def _empty_masked_statistics_available():
    return b2_exec_mean_available() >= 4


def _b2nd_exec_integer_mean_available():
    return b2_exec_mean_available() >= 2


def _b2nd_exec_saturating_mean_available():
    return b2_exec_mean_available() >= 5


def _b2nd_exec_degenerate_ddof_available():
    return bool(b2_degenerate_ddof_available())


def _b2nd_exec_signed_ddof_available():
    return bool(b2_signed_ddof_available())


def _b2nd_exec_masked_integer_mean_available():
    return b2_exec_mean_available() >= 3


def _b2nd_exec_complex_reductions_available():
    return bool(b2_exec_complex_reductions_available())


def _b2nd_exec_mapped_complex_available():
    return b2_exec_complex_reductions_available() >= 5


def _b2nd_exec_complex_exp_available():
    return b2_exec_complex_reductions_available() >= 8


def _b2nd_exec_widened_complex_scan_available():
    return b2_exec_complex_reductions_available() >= 3


def _b2nd_exec_narrowed_complex_scan_available():
    return b2_exec_complex_reductions_available() >= 4


def _compiler_options_available():
    return bool(b2_compiler_options_available())


def _reduction_sources_available():
    return bool(b2_reduction_sources_available())


def _b2nd_exec_scan_available():
    return bool(b2_exec_scan_available())


def _b2nd_exec_streamed_reductions_available():
    return bool(b2_exec_streamed_reductions_available())


def _b2nd_exec_streamed_nd_reductions_available():
    return b2_exec_streamed_reductions_available() >= 2


def _b2nd_exec_expression_mask_available():
    return bool(b2_exec_expression_mask_available())


def _b2nd_exec_masked_statistics_available():
    return bool(b2_exec_masked_statistics_available())

def _b2nd_exec_masked_sources_available():
    return bool(b2_exec_masked_sources_available())


def _b2nd_exec_automatic_schedule_available():
    return bool(b2_exec_automatic_schedule_available())


def _b2nd_exec_strided_storage_output_available():
    return bool(b2_exec_strided_storage_output_available())


def _b2nd_map_borrow_available():
    return bool(b2_exec_map_borrow_available())

cdef extern from "b2nd_exec_bridge.h":
    ctypedef struct b2_st_diag:
        size_t stage
        uint32_t node
    ctypedef struct b2_st_info:
        b2_exec_info info
        size_t node, last_consumer, output_bytes
    ctypedef struct b2_st_report:
        b2_exec_callback_report stages[32]
        size_t entered_stages, intermediate_bytes, live_intermediate_bytes
        size_t failed_stage, failed_node
        me_fp_status fp
    int b2_st_prepare(const b2_exec_node *, size_t, size_t, uint32_t, int, int, int, int, int, int,
                      const me_jit_options *, void **, b2_st_diag *, me_error *) nogil
    void b2_st_free(void *)
    void b2_st_schedule_free(void *)
    size_t b2_st_count(const void *)
    int b2_st_describe(const void *, b2_exec_info *)
    int b2_st_assemble(const void *const *, const int *, const size_t *, size_t, size_t,
                       void **, b2_st_diag *, me_error *) nogil
    int b2_st_child_info(const void *, size_t, b2_exec_info *, int *, size_t *, size_t *)
    int b2_st_source(const char *, const char *, const me_signature *, int, int, int, int, int,
                     const me_jit_options *, void **, me_error *) nogil
    int b2_st_specialize(const void *, const b2_exec_meta *, size_t, size_t, size_t, size_t,
                         void **, b2_st_diag *, me_error *) nogil
    int b2_st_stage(const void *, size_t, b2_st_info *)
    int b2_st_execute(const void *, const b2_exec_source *, const b2_exec_view *, size_t,
                      void *, size_t, unsigned, size_t, b2_st_report *, me_error *) nogil
    int b2_st_execute_into(const void *, const b2_exec_source *, const b2_exec_view *, size_t,
                           const b2_exec_output_view *, unsigned, size_t, b2_st_report *,
                           me_error *) nogil


def _typed_exec_error(status, message, flags, supported, line, column):
    if status == -6:
        return MemoryError(message)
    if status == -2 and "JIT is required" not in message:
        from blosc2.menudet_kernel import _TypedGraphUnsupported

        return _TypedGraphUnsupported(message, status="unsupported_requirement", native_status=status)
    # MenudetError is a ValueError: existing narrower handlers keep working,
    # while callers of the graph facade can catch its public exception type.
    from blosc2.menudet_kernel import MenudetError

    statuses = {
        -1: "invalid_graph", -2: "unsupported_requirement",
        -3: "invalid_source", -4: "invalid_signature", -5: "evaluation_error",
    }
    exception = MenudetError(
        message or "Invalid typed execution request",
        status=statuses.get(status, "native_error"),
        native_status=status,
        line=line,
        column=column,
    )
    if status == -5:
        exception.fp_status = {"flags": flags, "supported": bool(supported)}
        exception.stage = 0
    return exception


cdef void raise_exec_error(int status, me_error *error) except *:
    cdef object message = (<bytes>error.message).decode("utf-8", "replace")
    raise _typed_exec_error(status, message, 0, False, 0, 0)


cdef void raise_staged_error(int status, me_error *error, size_t stage, uint32_t node) except *:
    cdef object message = (<bytes>error.message).decode("utf-8", "replace")
    exception = _typed_exec_error(status, message, 0, False, 0, 0)
    if stage != <size_t>-1:
        exception.stage = stage
    if node != <uint32_t>-1:
        exception.node = node
    raise exception


cdef class _TypedFPScope:
    """Same-thread, LIFO scope for restricted frontend literal parsing."""
    cdef b2_exec_fp_scope _scope
    cdef me_fp_status _fp
    cdef bint _active

    def __cinit__(self):
        self._active = False

    def __enter__(self):
        cdef me_error error
        cdef int rc
        if self._active:
            raise ValueError("Floating scope is already active")
        if not b2_exec_available():
            raise NotImplementedError("Typed frontend FP scope is unavailable")
        memset(&error, 0, sizeof(error))
        rc = b2_exec_fp_begin(&self._scope, &self._fp, &error)
        if rc:
            raise_exec_error(rc, &error)
        self._active = True
        return self

    def __exit__(self, exc_type, exc, traceback):
        cdef me_error error
        cdef int rc
        if not self._active:
            raise ValueError("Floating scope is not active")
        self._active = False
        memset(&error, 0, sizeof(error))
        rc = b2_exec_fp_end(&self._scope, &error)
        if rc:
            raise_exec_error(rc, &error)
        return False

    def __dealloc__(self):
        if self._active:
            b2_exec_fp_end(&self._scope, NULL)


cdef object typed_view_binding(np.ndarray array, b2_exec_view *view):
    """Validate the real owning allocation without normalizing strided views."""
    cdef object owner = array
    cdef object base
    cdef np.ndarray root
    cdef uintptr_t start = <uintptr_t>np.PyArray_DATA(array)
    cdef uintptr_t origin
    cdef size_t offset
    cdef int depth
    cdef int i
    memset(view, 0, sizeof(b2_exec_view))
    view.byte_order = 0 if array.dtype.isnative else (1 if array.dtype.byteorder == "<" else 2)
    for i in range(array.ndim):
        view.strides[i] = array.strides[i]
    if array.size == 0:
        return array
    for depth in range(128):
        base = getattr(owner, "base", None)
        if base is None:
            break
        owner = base
    else:
        raise ValueError("Typed buffer owner chain limit exceeded")
    if isinstance(owner, np.ndarray):
        if not owner.flags.owndata:
            raise ValueError("Typed buffer allocation extent is unknown")
        root = owner
    else:
        try:
            root = np.frombuffer(owner, dtype=np.uint8)
        except (TypeError, ValueError, BufferError):
            # Never normalize an operand through a whole-array copy.
            raise ValueError("Typed buffer allocation extent is unknown") from None
    origin = <uintptr_t>np.PyArray_DATA(root)
    if start < origin:
        raise ValueError("Typed buffer precedes its allocation")
    offset = start - origin
    if offset > <size_t>root.nbytes:
        raise ValueError("Typed buffer exceeds its allocation extent")
    view.base = <const void *>origin
    view.capacity = <size_t>root.nbytes
    view.offset = offset
    return root


cdef object typed_output_view_binding(np.ndarray array, b2_exec_output_view *out_view):
    """Validate writable native output view extent without requiring contiguity."""
    cdef b2_exec_view view
    cdef object root
    cdef size_t low, high, mag, count, span
    cdef int64_t stride
    cdef int i
    if not array.dtype.isnative:
        raise ValueError("Typed output must use native byte order")
    if not array.flags.writeable:
        raise ValueError("Typed output must be writable storage")
    root = typed_view_binding(array, &view)
    memset(out_view, 0, sizeof(b2_exec_output_view))
    for i in range(array.ndim):
        out_view.strides[i] = view.strides[i]
    out_view.base = <void *>view.base
    out_view.capacity = view.capacity
    out_view.offset = view.offset
    if array.size == 0:
        return root
    low = view.offset
    high = view.offset
    for i in range(array.ndim):
        stride = view.strides[i]
        if array.shape[i] > 1 and stride != 0:
            mag = (<size_t>(-(<int64_t>(stride + 1))) + 1) if stride < 0 else <size_t>stride
            count = <size_t>(array.shape[i] - 1)
            if count > view.capacity / mag:
                raise ValueError("Typed buffer exceeds its allocation extent")
            span = count * mag
            if stride < 0:
                if span > low:
                    raise ValueError("Typed buffer exceeds its allocation extent")
                low -= span
            else:
                if span > view.capacity - high:
                    raise ValueError("Typed buffer exceeds its allocation extent")
                high += span
    if <size_t>array.dtype.itemsize > view.capacity - high:
        raise ValueError("Typed buffer exceeds its allocation extent")
    return root


def _extended_order_available():
    return bool(b2_sort_extended_available())


# NumPy's structured half comparator can order NaNs before finite keys.
cdef bint _record_half_nan_first = np.argsort(
    np.array([(1,), (np.nan,)], dtype=[("key", "f2")]), kind="stable"
)[0] == 1


def _native_order_rows_available():
    return bool(b2_sort_rows_available())


def _native_order_rows(NDArray array, kwargs):
    cdef size_t budget = 64 * 1024**2
    cdef b2_sort_dtype kind
    cdef int rc
    cdef NDArray out
    if not b2_sort_rows_available():
        return None
    with array._handle_lock:
        dtype = array.dtype
        meta = array.shape
        if (len(meta) < 2 or not dtype.isnative or dtype.kind not in "biuf"
                or dtype.itemsize not in (1, 2, 4, 8) or dtype == np.dtype("float16")
                or array.schunk._has_postfilter or blosc2.ucodecs_registry or blosc2.ufilters_registry
                or <size_t>array.array.sc.chunksize > budget
                or meta[-1] > (budget - array.array.sc.chunksize) // (24 + dtype.itemsize)):
            return None
        kind = <b2_sort_dtype>_me_dtype_from_numpy_dtype(dtype)
        out = blosc2.empty(meta, dtype=np.int64, **kwargs)
        if _nogil_enter(RELEASEGIL and not blosc2.IS_WASM):
            with nogil:
                rc = b2_sort_rows(array.array, kind, out.array, budget)
            _nogil_exit()
        else:
            rc = b2_sort_rows(array.array, kind, out.array, budget)
        _check_rc(rc, "Could not compute last-axis argsort")
        return out


def _native_order_indices(NDArray array, order, include_remaining, subset=None, size_t budget=64 * 1024**2):
    cdef size_t local_offsets[128], nkeys, capacity, width = 0, count, rowbytes
    cdef size_t *offsets = local_offsets
    cdef b2_sort_dtype local_types[128]
    cdef b2_sort_dtype *types = local_types
    cdef size_t byte, unit_width, base_offset, field_bytes
    cdef bint reverse_bytes
    cdef b2_sort_dtype encoded
    cdef np.ndarray extra_types, extra_offsets
    cdef np.ndarray positions, indices
    cdef const int64_t *selected = NULL
    cdef int rc
    with array._handle_lock:
        if not b2_sort_available() or array.array.ndim != 1 or array.schunk._has_postfilter:
            return None
        dtype = array.dtype
        if dtype.names:
            names = list(dtype.names) if order is None else [order] if isinstance(order, str) else order
            if type(names) not in (tuple, list) or not all(type(name) is str and name in dtype.names for name in names):
                return None
            if len(set(names)) != len(names):
                return None
            if include_remaining:
                names = [*names, *(name for name in dtype.names if name not in names)]
            fields = [dtype.fields[name][:2] for name in names]
        elif order is None:
            fields = [(dtype, 0)]
        else:
            return None
        key_count = sum(dt.itemsize // (4 if dt.kind == "U" and dt.isnative else 1)
                        if dt.kind in "SU" or (dt.kind in "iu" and not dt.isnative)
                        else 4 if dt.kind == "c" else 1 for dt, _ in fields)
        if key_count > 128:
            if not b2_sort_text_available():
                return None
            metadata_bytes = key_count * (sizeof(size_t) + sizeof(b2_sort_dtype))
            if metadata_bytes > budget:
                return None
            budget -= metadata_bytes
            extra_offsets = np.empty(key_count, dtype=np.uintp)
            extra_types = np.empty(key_count * sizeof(b2_sort_dtype), dtype=np.uint8)
            offsets = <size_t *>extra_offsets.data
            types = <b2_sort_dtype *>extra_types.data
        nkeys = 0
        for field_dtype, offset in fields:
            if (field_dtype.kind in "mMc" or
                    (field_dtype.kind == "f" and (field_dtype.itemsize == 2 or not field_dtype.isnative))):
                if not b2_sort_extended_available():
                    return None
                swapped = 0 if field_dtype.isnative else B2ND_SORT_SWAPPED
                if field_dtype.kind == "c" and field_dtype.itemsize in (8, 16):
                    unit_width = field_dtype.itemsize // 2
                    component = _me_dtype_from_numpy_dtype(np.dtype("f4" if unit_width == 4 else "f8"))
                    nan_key = B2ND_SORT_ISNAN32 if unit_width == 4 else B2ND_SORT_ISNAN64
                    for projection, part in ((nan_key, 0), (nan_key, unit_width),
                                             (component, 0), (component, unit_width)):
                        types[nkeys] = <b2_sort_dtype>(projection | swapped)
                        offsets[nkeys] = offset + part
                        nkeys += 1
                else:
                    unit_width = field_dtype.itemsize
                    if field_dtype.kind in "mM" and unit_width == 8:
                        projection = B2ND_SORT_TIME64
                    elif field_dtype.kind == "f" and unit_width in (2, 4, 8):
                        projection = (B2ND_SORT_FLOAT16 if unit_width == 2 else
                                      _me_dtype_from_numpy_dtype(field_dtype.newbyteorder("=")))
                        if unit_width == 2 and dtype.names and include_remaining and _record_half_nan_first:
                            projection = B2ND_SORT_FLOAT16_NAN_FIRST
                    else:
                        return None
                    types[nkeys] = <b2_sort_dtype>(projection | swapped)
                    offsets[nkeys] = offset
                    nkeys += 1
                width = max(width, unit_width)
                continue
            if field_dtype.kind in "iu" and not field_dtype.isnative:
                # Integer order is lexicographic in significance order, with a signed leading byte.
                for byte in range(field_dtype.itemsize):
                    types[nkeys] = <b2_sort_dtype>_me_dtype_from_numpy_dtype(
                        np.dtype("i1" if byte == 0 and field_dtype.kind == "i" else "u1"))
                    offsets[nkeys] = offset + (byte if field_dtype.byteorder == ">" else field_dtype.itemsize - 1 - byte)
                    nkeys += 1
                width = max(width, <size_t>1)
                continue
            # Stable lexicographic refinement uses one unsigned key per code unit.
            if field_dtype.kind in "SU":
                unit = np.dtype("u4" if field_dtype.kind == "U" and field_dtype.isnative else "u1")
                field_bytes = field_dtype.itemsize
                unit_width = unit.itemsize
                base_offset = offset
                reverse_bytes = field_dtype.kind == "U" and not field_dtype.isnative and field_dtype.byteorder == "<"
                encoded = <b2_sort_dtype>_me_dtype_from_numpy_dtype(unit)
                byte = 0
                while byte < field_bytes:
                    types[nkeys] = encoded
                    offsets[nkeys] = base_offset + ((byte ^ 3) if reverse_bytes else byte)
                    nkeys += 1
                    byte += unit_width
                width = max(width, unit_width)
                continue
            if (not field_dtype.isnative or field_dtype.kind not in "biuf" or field_dtype.itemsize not in (1, 2, 4, 8)
                    or (field_dtype.kind == "f" and field_dtype.itemsize < 4)):
                return None
            types[nkeys] = <b2_sort_dtype>_me_dtype_from_numpy_dtype(field_dtype)
            offsets[nkeys] = offset
            nkeys += 1
            width = max(width, <size_t>field_dtype.itemsize)
        if not nkeys:
            return None
        count = array.size
        if subset is not None:
            if not b2_sort_runs_available():
                return None
            indices = np.ascontiguousarray(subset, dtype=np.int64)
            if indices.ndim != 1:
                return None
            selected = <const int64_t *>indices.data
            count = indices.size
        rowbytes = (1 + nkeys) * sizeof(uint64_t)
        if count and <size_t>array.array.sc.chunksize > budget:
            return None
        if count and count > (budget - array.array.sc.chunksize) // (16 + width) and (
                not b2_sort_runs_available() or blosc2.IS_WASM or
                array.array.sc.chunksize + 3 * rowbytes + width + 24 > budget):
            return None
        positions = np.empty(count, dtype=np.int64)
        capacity = positions.nbytes
        if _nogil_enter(_can_release_gil(array.array.sc)):
            with nogil:
                rc = b2_sort_subset(array.array, offsets, types, nkeys, selected, count,
                                    <int64_t *>positions.data, capacity, budget)
            _nogil_exit()
        else:
            rc = b2_sort_subset(array.array, offsets, types, nkeys, selected, count,
                                <int64_t *>positions.data, capacity, budget)
        _check_rc(rc, "Native stable argsort failed")
        return positions


def _take_ordered_rows(NDArray array, np.ndarray positions, NDArray dest):
    cdef size_t count = positions.size, batch
    cdef int rc
    if positions.ndim != 1 or positions.dtype != np.int64 or not positions.flags.c_contiguous:
        raise ValueError("Expected contiguous int64 logical positions")
    with HandleLocks([array, dest]):
        if (not b2_sort_runs_available() or array.schunk._has_postfilter
                or dest.schunk._has_prefilter or dest.schunk._has_postfilter):
            return False
        check_access_mode(dest.schunk.urlpath, dest.schunk.mode)
        batch = min(65536, max(1, (4 * 1024**2) // array.dtype.itemsize))
        if _nogil_enter(_can_release_gil(array.array.sc) and _cctx_can_release_gil(dest.array.sc.cctx)
                        and _can_release_gil(dest.array.sc)):
            with nogil:
                rc = b2_take_rows(array.array, <const int64_t *>positions.data, count, dest.array, batch)
            _nogil_exit()
        else:
            rc = b2_take_rows(array.array, <const int64_t *>positions.data, count, dest.array, batch)
        _check_rc(rc, "Could not materialize ordered rows")
        return True


cdef class _TypedFieldSource:
    cdef b2_field_reader *reader
    cdef readonly object dtype, shape

    def __dealloc__(self):
        b2_field_free(self.reader)


cdef int _typed_field_read_cb(void *context, const size_t *indices, size_t count,
                              void *dst, size_t capacity, me_error *error) noexcept nogil:
    if b2_field_read(<b2_field_reader *>context, indices, count, dst, capacity) < 0:
        if error != NULL:
            strcpy(error.message, "Structured field read failed")
        return -5
    return 0


def _select_broadcast_available():
    return bool(b2_select_broadcast_available())


def _select_nd_available():
    return bool(b2_select_nd_available())


def _select_fields_available():
    return bool(b2_select_fields_available())

def _select_report_available():
    return bool(b2_select_report_available())


def _select_available():
    return bool(b2_select_available() and b2_field_available() and b2_exec_available())


def _field_source_available():
    return bool(b2_field_available() and b2_exec_available() and not blosc2.IS_WASM
                and not blosc2.ucodecs_registry and not blosc2.ufilters_registry)


def _field_cache_available():
    return bool(b2_field_cache_available())


def _execute_field_schedule(schedule, NDArray owner, field, name="x"):
    return _execute_selected_schedule(schedule, {name: owner}, {}, field)


def _execute_selected_schedule(schedule, owners, selections, field=None):
    cdef _TypedFieldSource source
    cdef NDArray owner
    cdef int64_t start[B2ND_MAX_DIM], step[B2ND_MAX_DIM], length[B2ND_MAX_DIM]
    cdef int rc, d
    sources = {}
    with HandleLocks(owners.values()):
        remaining = 64 * 1024**2
        required = sum(max(1, binding.schunk.chunksize)
                       for binding in owners.values() if type(binding) is not np.ndarray)
        if required > remaining:
            return None
        for name, binding in owners.items():
            if type(binding) is np.ndarray:
                sources[name] = binding
                continue
            owner = binding
            dtype, offset = (owner.dtype, 0) if field is None else owner.dtype.fields[field][:2]
            if (not b2_field_available() or not _can_release_gil(owner.array.sc)
                    or owner.array.sc.chunksize > remaining or not dtype.isnative):
                return None
            source = _TypedFieldSource()
            source.dtype = dtype
            source.shape = owner.shape
            minimum = max(1, owner.array.sc.chunksize)
            budget = remaining * minimum // required
            if owner.array.sc.chunksize > budget:
                return None
            rc = b2_field_open(owner.array, offset, dtype.itemsize, budget, &source.reader)
            _check_rc(rc, "Could not open structured field reader")
            remaining -= budget
            required -= minimum
            if name in selections:
                geometry, source.shape, original_shape = selections[name]
                if original_shape != owner.shape:
                    return None
                for d, (origin, stride, extent) in enumerate(geometry):
                    start[d], step[d], length[d] = origin, stride, extent
                _check_rc(b2_field_select(source.reader, start, step, length), "Invalid selected source")
            sources[name] = source
        if not _nogil_enter(True):
            return None
        try:
            values, report = schedule.execute_sources(sources)
            if b2_field_counts_available():
                report["source_chunk_decodes"] = {name: b2_field_decodes((<_TypedFieldSource>src).reader)
                                               for name, src in sources.items() if type(src) is _TypedFieldSource}
            return values, report
        finally:
            _nogil_exit()


cdef class _TypedSourceState:
    cdef object reader
    cdef object reader_state
    cdef object dtype
    cdef object error

    def __cinit__(self, reader, dtype, reader_state=None):
        self.reader = reader
        self.reader_state = reader_state
        self.dtype = dtype
        self.error = None


cdef class _TypedSinkState:
    cdef object write_fn
    cdef object dtype
    cdef object error

    def __cinit__(self, write_fn, dtype):
        self.write_fn = write_fn
        self.dtype = dtype
        self.error = None


cdef int _typed_source_read_cb(void *context, const size_t *indices, size_t count,
                               void *dst, size_t dst_capacity, me_error *error) noexcept with gil:
    cdef _TypedSourceState state = <_TypedSourceState>context
    cdef np.npy_intp dimensions[1]
    cdef np.ndarray requested, values
    cdef bytes msg
    cdef size_t msg_len
    if state.error is not None:
        return -5
    try:
        dimensions[0] = count
        requested = np.PyArray_SimpleNewFromData(1, dimensions, np.NPY_UINTP, <void *>indices).copy()
        requested.flags.writeable = False
        values = np.ascontiguousarray(state.reader.read(requested), dtype=state.dtype)
        if values.dtype != state.dtype or values.size != count or <size_t>values.nbytes != dst_capacity:
            raise ValueError("Source adapter returned an invalid tile shape or dtype")
        if dst_capacity:
            memcpy(dst, np.PyArray_DATA(values), dst_capacity)
        if state.reader_state is not None:
            state.reader_state.max_items = max(state.reader_state.max_items, count)
            state.reader_state.read_bytes += dst_capacity
        return 0
    except BaseException as exc:
        state.error = exc
        if state.reader_state is not None:
            state.reader_state.error = exc
        if error != NULL:
            msg = str(exc).encode("utf-8", "replace")
            msg_len = min(len(msg), sizeof(error.message) - 1)
            if msg_len:
                memcpy(error.message, <const char *>msg, msg_len)
            error.message[msg_len] = 0
        return -5


cdef int _typed_sink_write_cb(void *context, size_t offset_items, size_t count,
                              const void *src, size_t src_capacity, me_error *error) noexcept with gil:
    cdef _TypedSinkState state = <_TypedSinkState>context
    cdef np.ndarray values
    cdef bytes msg
    cdef size_t msg_len
    if state.error is not None:
        return -5
    try:
        values = np.empty((count,), dtype=state.dtype)
        if src_capacity:
            memcpy(np.PyArray_DATA(values), src, src_capacity)
        values.flags.writeable = False
        state.write_fn(offset_items, values)
        return 0
    except BaseException as exc:
        state.error = exc
        if error != NULL:
            msg = str(exc).encode("utf-8", "replace")
            msg_len = min(len(msg), sizeof(error.message) - 1)
            if msg_len:
                memcpy(error.message, <const char *>msg, msg_len)
            error.message[msg_len] = 0
        return -5


def _b2nd_expression_metadata(bytes source, inputs):
    """Private data-free dtype discovery; checked/unadmitted maps retain fallback."""
    cdef me_input_spec slots[128]
    cdef me_dtype dtype
    cdef me_error error
    cdef size_t n = len(inputs), i
    cdef int rc, partitionable = 0
    cdef const char *text = source
    if n > 128 or b"\x00" in source:
        raise ValueError("Invalid metadata source/signature")
    names = [name.encode("ascii") for name in inputs]
    for i, input_dtype in enumerate(inputs.values()):
        input_dtype = np.dtype(input_dtype)
        slots[i].name = names[i]
        slots[i].dtype = _me_dtype_from_numpy_dtype(input_dtype)
        slots[i].itemsize = input_dtype.itemsize
    memset(&error, 0, sizeof(error))
    with _TypedFPScope():
        with nogil:
            rc = b2_exec_expression_metadata(text, slots, n, &dtype, &partitionable, &error)
    if rc == -6:
        raise MemoryError("Cannot allocate expression metadata kernel")
    if rc or not partitionable:
        return None
    return _numpy_dtype_from_me_dtype(dtype)


cdef tuple _bind_graph_compiler_options(me_jit_options *options):
    policy = blosc2.jit_config.execution_options()
    cdef bytes compiler = (policy["compiler"] or "").encode()
    cdef bytes flags = (policy["cflags"] or "").encode()
    cdef bytes cache = (policy["cache_dir"] or "").encode()
    options.compiler = <const char *>compiler if compiler else NULL
    options.cflags = <const char *>flags if flags else NULL
    options.cache_dir = <const char *>cache if cache else NULL
    options.trace = int(policy["trace"])
    options.compiler_output = int(policy["compiler_output"])
    options.math_backend = NULL
    return compiler, flags, cache


cdef class _TypedExecPlan:
    cdef void *_plan
    cdef b2_exec_info _info
    cdef bint _staged
    cdef object _borrowed_owners
    cdef bint _borrowed_plan

    def __cinit__(self, nodes=None, size_t ninputs=0, uint32_t root=0, int execution=0,
                  int jit_compiler=0, int math_backend=0, bint staged=False,
                  bint integer_powers=False, int fp_mode=0, int math_accuracy=0):
        cdef b2_exec_node native[1024]
        cdef me_error error
        cdef size_t count
        cdef int rc, i, j
        cdef bytes scalar, initial_scalar
        self._plan = NULL
        self._staged = staged
        if nodes is None:
            return
        count = len(nodes)
        if not b2_exec_available():
            raise NotImplementedError("Build with the C-Blosc2 typed executor")
        if not 0 < count <= 1024:
            raise ValueError("Typed node limit exceeded")
        memset(native, 0, sizeof(native))
        memset(&error, 0, sizeof(error))
        for i, node in enumerate(nodes):
            if (node.keys() - {
                "op",
                "dtype",
                "slot",
                "args",
                "scalar",
                "weak",
                "axes",
                "keepdims",
                "initial_dtype",
                "initial_scalar",
                "initial_weak",
                "ddof",
                "function",
                "where",
                "include_initial",
            } or type(node.get("include_initial", False)) is not bool):
                raise ValueError("Unsupported typed node field")
            native[i].op = node["op"]
            if node.get("where") is not None:
                native[i].has_where = 1
                native[i].where = node["where"]
            native[i].slot = node.get("slot", 0)
            if "dtype" in node:
                dtype = np.dtype(node["dtype"])
                if not dtype.isnative:
                    raise ValueError("Typed descriptors require native scalar bytes")
                native[i].dtype = _me_dtype_from_numpy_dtype(dtype)
                native[i].itemsize = dtype.itemsize
            args = node.get("args", ())
            if len(args) > 3:
                raise ValueError("Typed node arity exceeded")
            native[i].nargs = len(args)
            for j, arg in enumerate(args):
                native[i].args[j] = arg
            scalar = node.get("scalar", b"")
            if len(scalar) > 16:
                raise ValueError("Typed scalar size exceeded")
            native[i].scalar_size = len(scalar)
            memcpy(native[i].scalar, <const char *>scalar, len(scalar))
            native[i].weak = node.get("weak", False)
            if "axes" in node and node["axes"] is not None:
                axes = node["axes"]
                if len(axes) > 16:
                    raise ValueError("Typed reduction axes limit exceeded")
                native[i].has_axes = 1
                native[i].naxes = len(axes)
                for j, axis in enumerate(axes):
                    native[i].axes[j] = axis
            native[i].keepdims = bool(node.get("keepdims", False))
            native[i].include_initial = bool(node.get("include_initial", False))
            if "initial_dtype" in node and node["initial_dtype"] is not None:
                init_dtype = np.dtype(node["initial_dtype"])
                if not init_dtype.isnative:
                    raise ValueError("Typed descriptors require native initial bytes")
                initial_scalar = node["initial_scalar"]
                if len(initial_scalar) > 16 or len(initial_scalar) != init_dtype.itemsize:
                    raise ValueError("Typed initial scalar size mismatch")
                native[i].has_initial = 1
                native[i].initial_dtype = _me_dtype_from_numpy_dtype(init_dtype)
                native[i].initial_size = len(initial_scalar)
                memcpy(native[i].initial_scalar, <const char *>initial_scalar, len(initial_scalar))
                native[i].initial_weak = bool(node.get("initial_weak", False))
            if "ddof" in node and node["ddof"] is not None:
                native[i].ddof = float(node["ddof"])
            function = node.get("function", "").encode("ascii")
            if len(function) >= 32:
                raise ValueError("Typed function identifier limit exceeded")
            if function:
                memcpy(native[i].function, <const char *>function, len(function))
        cdef me_jit_options compiler_options
        compiler_strings = _bind_graph_compiler_options(&compiler_options)
        cdef b2_st_diag diag
        diag.stage = <size_t>-1
        diag.node = <uint32_t>-1
        with nogil:
            if staged:
                rc = b2_st_prepare(native, count, ninputs, root, execution,
                                   jit_compiler, math_backend, <int>integer_powers, fp_mode, math_accuracy,
                                   &compiler_options, &self._plan, &diag, &error)
            else:
                rc = b2_exec_prepare(native, count, ninputs, root, execution,
                                     jit_compiler, math_backend, <int>integer_powers, fp_mode, math_accuracy,
                                     &compiler_options, &self._plan, &error)
        if rc:
            if staged:
                raise_staged_error(rc, &error, diag.stage, diag.node)
            else:
                raise_exec_error(rc, &error)
        rc = b2_st_describe(self._plan, &self._info) if staged else b2_exec_describe(self._plan, &self._info)
        if rc:
            raise ValueError("Cannot describe typed plan")

    @staticmethod
    def assemble(children, bindings, size_t ninputs):
        cdef const void *plans[32]
        cdef int sources[4096]
        cdef size_t offsets[32]
        cdef size_t s, i, count = len(children), used = 0
        cdef int rc
        cdef me_error error
        cdef b2_st_diag diag
        cdef _TypedExecPlan child, result = _TypedExecPlan()
        if not 0 < count <= 32 or len(bindings) != count:
            raise ValueError("Invalid explicit stage count")
        for s, obj in enumerate(children):
            if not isinstance(obj, _TypedExecPlan):
                raise TypeError("Explicit stages require typed plans")
            child = obj
            if child._plan == NULL:
                raise ValueError("Stage component descriptor cannot be re-assembled directly")
            if len(bindings[s]) != child._info.ninputs:
                raise ValueError("Explicit stage binding count mismatch")
            plans[s] = child._plan
            offsets[s] = used
            for value in bindings[s]:
                if used == 4096:
                    raise ValueError("Explicit stage binding limit exceeded")
                sources[used] = value
                used += 1
        memset(&error, 0, sizeof(error))
        diag.stage = <size_t>-1
        diag.node = <uint32_t>-1
        result._staged = True
        result._borrowed_owners = tuple(children)
        with nogil:
            rc = b2_st_assemble(plans, sources, offsets, count, ninputs, &result._plan, &diag, &error)
        if rc:
            raise_staged_error(rc, &error, diag.stage, diag.node)
        if b2_st_describe(result._plan, &result._info):
            raise ValueError("Cannot describe explicit stage plan")
        return result

    @staticmethod
    def from_source(bytes version, bytes source, inputs, captures, output_dtype,
                    casting="unsafe", int execution=0, int compiler=0, int math_backend=0,
                    bint integer_powers=False, int fp_mode=0, int math_accuracy=0):
        cdef me_input_spec slots[128]
        cdef me_capture constants[128]
        cdef me_signature signature
        cdef me_error error
        cdef size_t n = len(inputs), nc = len(captures), i
        cdef np.ndarray value
        cdef int rc
        cdef _TypedExecPlan result = _TypedExecPlan()
        if n + nc > 128 or b"\x00" in source or b"\x00" in version:
            raise ValueError("Invalid typed stage source/signature")
        names = [name.encode("ascii") for name in inputs]
        capture_names = [item[0].encode("ascii") for item in captures]
        owners = [item[1] for item in captures]
        for i, dtype in enumerate(inputs.values()):
            slots[i].name = names[i]
            slots[i].dtype = _me_dtype_from_numpy_dtype(np.dtype(dtype))
            slots[i].itemsize = np.dtype(dtype).itemsize
        for i in range(nc):
            value = owners[i]
            if value.ndim != 0 or not value.flags.c_contiguous or not value.flags.aligned or not value.dtype.isnative:
                raise ValueError("Typed stage capture requires one aligned native scalar")
            constants[i].spec.name = capture_names[i]
            constants[i].spec.dtype = _me_dtype_from_numpy_dtype(value.dtype)
            constants[i].spec.itemsize = value.dtype.itemsize
            constants[i].value = np.PyArray_DATA(value)
            constants[i].category = ME_CAPTURE_WEAK if captures[i][2] else ME_CAPTURE_TYPED
        memset(&signature, 0, sizeof(signature))
        memset(&error, 0, sizeof(error))
        signature.struct_size = sizeof(signature)
        signature.inputs = slots
        signature.ninputs = n
        signature.captures = constants
        signature.ncaptures = nc
        signature.output_dtype = _me_dtype_from_numpy_dtype(np.dtype(output_dtype))
        signature.output_itemsize = np.dtype(output_dtype).itemsize
        signature.cardinality = ME_ELEMENTWISE
        signature.integer_powers = integer_powers
        signature.casting = {"unsafe": ME_CAST_UNSAFE, "safe": ME_CAST_SAFE, "same_kind": ME_CAST_SAME_KIND}[casting]
        cdef const char *v = version
        cdef const char *text = source
        cdef me_jit_options compiler_options
        compiler_strings = _bind_graph_compiler_options(&compiler_options)
        with nogil:
            rc = b2_st_source(v, text, &signature, execution, compiler, math_backend,
                              fp_mode, math_accuracy, &compiler_options, &result._plan, &error)
        if rc:
            raise_exec_error(rc, &error)
        if b2_exec_describe(result._plan, &result._info):
            raise ValueError("Cannot describe trusted typed stage")
        return result

    def __dealloc__(self):
        if self._borrowed_plan:
            return
        if self._staged:
            b2_st_free(self._plan)
        else:
            b2_exec_free(self._plan)

    def components(self):
        cdef int sources[128]
        cdef size_t stage, count, node
        cdef _TypedExecPlan child
        if not self._staged:
            return (self,), (tuple(-1 - i for i in range(self._info.ninputs)),)
        children, bindings = [], []
        for stage in range(b2_st_count(self._plan)):
            child = _TypedExecPlan()
            child._borrowed_plan = True
            child._borrowed_owners = self
            if b2_st_child_info(self._plan, stage, &child._info, sources, &count, &node):
                raise ValueError("Cannot inspect typed stage components")
            children.append(child)
            bindings.append(tuple(sources[i] for i in range(count)))
        return tuple(children), tuple(bindings)

    def borrow_map(self, names):
        """Execution-only map adapter retaining this plan and its exact policy."""
        cdef const char *aliases[128]
        cdef size_t i, count = len(names)
        cdef me_error error
        cdef int rc
        cdef MenudetArtifactHandle result
        if self._staged:
            return None
        if count != self._info.ninputs or count > 128 or len(set(names)) != count:
            raise ValueError("Borrowed map input aliases do not match the plan")
        encoded = [name.encode("utf-8") for name in names]
        for i in range(count):
            if b"\x00" in encoded[i]:
                raise ValueError("Input names cannot contain NUL")
            aliases[i] = encoded[i]
        result = MenudetArtifactHandle()
        memset(&error, 0, sizeof(error))
        with nogil:
            rc = b2_exec_borrow_map_handle(self._plan, aliases, count, &result._handle, &error)
        if rc == -2:
            return None
        if rc:
            raise_exec_error(rc, &error)
        result._is_core = True
        result._owner = self
        return result

    def info(self):
        axes = (
            tuple(self._info.axes[i] for i in range(self._info.naxes))
            if self._info.has_axes
            else None
        )
        return {"inferred_dtype": _numpy_dtype_from_me_dtype(<me_dtype>self._info.dtype),
                "stages": b2_st_count(self._plan) if self._staged else 1,
                "map_dtype": _numpy_dtype_from_me_dtype(<me_dtype>self._info.map_dtype),
                "plan_metadata_bytes": self._info.plan_metadata_bytes,
                "ninputs": self._info.ninputs, "reduction": bool(self._info.reduction),
                "identity": bool(self._info.identity),
                "partitionable": bool(self._info.partitionable),
                "has_jit": bool(self._info.has_jit),
                "fp_mode": (<bytes>self._info.fp_mode).decode() if self._info.fp_mode != NULL else None,
                "math_backend": (<bytes>self._info.math_backend).decode() if self._info.math_backend != NULL else None,
                "sleef_accuracy": (<bytes>self._info.sleef_accuracy).decode() if self._info.sleef_accuracy != NULL else None,
                "axes": axes, "keepdims": bool(self._info.keepdims),
                "initial": bool(self._info.has_initial),
                "where": bool(self._info.has_where),
                "reducer": {0: None, 1: "sum", 2: "prod", 3: "min", 4: "max", 5: "any",
                            6: "all", 7: "argmin", 8: "argmax", 9: "var", 10: "std", 11: "mean",
                            12: "cumulative_sum", 13: "cumulative_prod"}.get(self._info.reducer, "unknown")}

    def specialize(self, inputs, size_t tile_items=1024, size_t max_mapped_bytes=65536,
                   bint pairwise_sum=False, size_t intermediate_budget=67108864):
        cdef b2_exec_meta metadata[128]
        cdef size_t count = len(inputs)
        cdef int i, j, rc
        cdef unsigned contraction = 0
        cdef me_error error
        cdef _TypedExecSchedule result
        cdef b2_st_info stage_info
        cdef b2_st_diag diag
        diag.stage = <size_t>-1
        diag.node = <uint32_t>-1
        if self._staged:
            if pairwise_sum and tile_items:
                raise NotImplementedError("Staged pairwise_sum is not admitted")
            result = _TypedStagedSchedule()
            (<_TypedStagedSchedule>result)._stage_count = b2_st_count(self._plan)
        else:
            result = _TypedExecSchedule()
        if count > 128:
            raise ValueError("Typed input limit exceeded")
        memset(metadata, 0, sizeof(metadata))
        memset(&error, 0, sizeof(error))
        for i, (dtype, shape) in enumerate(inputs):
            dtype = np.dtype(dtype).newbyteorder("=")
            metadata[i].dtype = _me_dtype_from_numpy_dtype(dtype)
            metadata[i].itemsize = dtype.itemsize
            if len(shape) > 16:
                raise ValueError("Typed rank limit exceeded")
            metadata[i].ndim = len(shape)
            for j, extent in enumerate(shape):
                metadata[i].shape[j] = extent
        if (not self._staged and self._info.reducer == 13 and count
                and _numpy_dtype_from_me_dtype(<me_dtype>self._info.map_dtype).kind == "c"):
            import math
            from .typed_exec import numpy_complex_contraction
            shape = inputs[0][1] if count == 1 else np.broadcast_shapes(*(entry[1] for entry in inputs))
            axis = self._info.axes[0] % len(shape) if self._info.has_axes and shape else None
            length = shape[axis] if axis is not None else math.prod(shape)
            if length > 1:
                strided = axis is not None and math.prod(shape[axis + 1:]) > 1
                contraction = numpy_complex_contraction(_numpy_dtype_from_me_dtype(<me_dtype>self._info.dtype), min(64, length), strided)
        if (not self._staged and not self._info.identity and count and
                _numpy_dtype_from_me_dtype(<me_dtype>self._info.map_dtype).kind == "c"):
            from .typed_exec import numpy_complex_contraction
            contraction |= numpy_complex_contraction(_numpy_dtype_from_me_dtype(<me_dtype>self._info.map_dtype), 64, False, map_product=True) << 4
            if b2_exec_complex_reductions_available() >= 7:
                from .typed_exec import numpy_complex_division_fused
                contraction |= int(numpy_complex_division_fused(_numpy_dtype_from_me_dtype(<me_dtype>self._info.map_dtype))) << 8
        with nogil:
            if self._staged:
                rc = b2_st_specialize(self._plan, metadata, count, tile_items, max_mapped_bytes,
                                      intermediate_budget, &result._schedule, &diag, &error)
            else:
                rc = b2_exec_specialize(self._plan, metadata, count, tile_items, max_mapped_bytes,
                                        pairwise_sum, contraction, &result._schedule, &error)
        if rc:
            if self._staged:
                raise_staged_error(rc, &error, diag.stage, diag.node)
            else:
                raise_exec_error(rc, &error)
        result._owner = self
        result._metadata = tuple((np.dtype(dtype).newbyteorder("="), tuple(shape)) for dtype, shape in inputs)
        result._info = self._info
        if self._staged:
            rc = b2_st_stage(result._schedule, (<_TypedStagedSchedule>result)._stage_count - 1, &stage_info)
            result._info = stage_info.info
            result._info.ninputs = self._info.ninputs
        else:
            rc = b2_exec_schedule_describe(result._schedule, &result._info)
        if rc:
            raise ValueError("Cannot describe typed schedule")
        return result


cdef class _TypedExecSchedule:
    cdef void *_schedule
    cdef object _owner
    cdef object _metadata
    cdef b2_exec_info _info

    def __cinit__(self):
        self._schedule = NULL

    def __dealloc__(self):
        b2_exec_schedule_free(self._schedule)

    def select(self, sources, fields, NDArray values, NDArray dest, bint positions, np.ndarray matched=None):
        cdef int rc
        cdef b2_exec_storage_report report
        cdef NDArray source
        cdef b2nd_array_t *arrays[128]
        cdef size_t offsets[128], ninputs = len(sources)
        cdef b2_sort_dtype types[128]
        if not 1 <= ninputs <= 128 or len(fields) != ninputs or ninputs != self._info.ninputs:
            return False
        cdef int64_t *coords = NULL
        cdef size_t capacity = 0, budget = 64 * 1024**2
        if matched is not None:
            if (matched.ndim != 1 or matched.dtype != np.int64 or not matched.flags.c_contiguous
                    or not matched.flags.writeable or matched.nbytes >= budget):
                raise ValueError("Invalid cache coordinate buffer")
            coords = <int64_t *>matched.data
            capacity = matched.size
            budget -= matched.nbytes
        cdef bint release
        with HandleLocks([*sources, values, dest]):
            if values.schunk._has_postfilter or (ninputs != 1 and not b2_select_fields_available()):
                return False
            release = _can_release_gil(values.array.sc) and _can_release_gil(dest.array.sc) and _cctx_can_release_gil(dest.array.sc.cctx)
            for i, (source, field) in enumerate(zip(sources, fields, strict=True)):
                if source.schunk._has_postfilter:
                    return False
                dt, offsets[i] = (source.dtype, 0) if field is None else source.dtype.fields[field][:2]
                types[i] = <b2_sort_dtype>_me_dtype_from_numpy_dtype(dt)
                arrays[i] = source.array
                release = release and _can_release_gil(source.array.sc)
            if _nogil_enter(release):
                with nogil:
                    rc = b2_select_fields_report(self._schedule, arrays, offsets, types, ninputs, values.array,
                                          positions, dest.array, coords, capacity, budget, &report)
                _nogil_exit()
            else:
                rc = b2_select_fields_report(self._schedule, arrays, offsets, types, ninputs, values.array,
                                      positions, dest.array, coords, capacity, budget, &report)
            _check_rc(rc, "Native compressed selection failed")
            return {"tasks": report.execution.tasks, "decode_buffer_bytes": report.decode_bytes,
                    "source_chunk_decodes": report.decodes, "decoded_bytes": report.decoded_bytes,
                    "reader_metadata_bytes": report.storage_metadata_bytes,
                    "gather_bytes": report.execution.gather_bytes,
                    "staging_bytes": report.execution.staging_bytes,
                    "output_buffer_bytes": report.output_buffer_bytes,
                    "worker_bytes": report.execution.worker_bytes}

    def info(self):
        return {"items": self._info.nitems, "tile_items": self._info.tile_items,
                "mapped_bytes": self._info.mapped_bytes, "reducer_bytes": self._info.reducer_bytes,
                "output_items": self._info.output_items,
                "shape": tuple(self._info.shape[i] for i in range(self._info.ndim)),
                "output_shape": tuple(self._info.output_shape[i] for i in range(self._info.output_ndim)),
                "reduction_groups": self._info.reduction_groups,
                "reduction_lanes": self._info.reduction_lanes,
                "pairwise_sum": bool(self._info.pairwise_sum),
                "broadcast_gather_bytes": self._info.broadcast_gather_bytes,
                 "schedule_metadata_bytes": self._info.schedule_metadata_bytes}

    cdef object _bind_array_inputs(self, inputs, const void **arrays, b2_exec_view *views):
        cdef np.ndarray value_array
        cdef size_t i
        cdef bint has_views = False
        if self._schedule == NULL or len(inputs) != self._info.ninputs or len(inputs) > 128:
            raise ValueError("Invalid typed storage bindings")
        memset(arrays, 0, 128 * sizeof(void *))
        memset(views, 0, 128 * sizeof(b2_exec_view))
        values = tuple(inputs)
        owners = []
        for i, value in enumerate(values):
            if isinstance(value, NDArray):
                arrays[i] = <const void *>(<NDArray>value).array
            elif type(value) is np.ndarray:
                dtype, shape = self._metadata[i]
                value_array = value
                if value_array.dtype.newbyteorder("=") != dtype or value.shape != shape:
                    raise ValueError("Typed input dtype/shape mismatch")
                owners.append(typed_view_binding(value_array, &views[i]))
                has_views = True
            else:
                raise TypeError("Typed storage execution requires native Blosc2 or NumPy arrays")
        return values, owners, has_views

    def admit_array_output(self, inputs, NDArray out):
        """Check concrete source and destination metadata without executing kernels."""
        cdef const void *arrays[128]
        cdef b2_exec_view views[128]
        cdef me_error error
        cdef int rc, admitted = 0
        cdef size_t count = len(inputs)
        check_access_mode(out.schunk.urlpath, out.schunk.mode)
        cdef bint has_views
        with HandleLocks((*inputs, out)):
            bindings = self._bind_array_inputs(inputs, arrays, views)
            has_views = bindings[2]
            memset(&error, 0, sizeof(error))
            with nogil:
                rc = b2_exec_admit_array_output(self._schedule, arrays, views if has_views else NULL,
                                                  count, <void *>out.array, &admitted, &error)
        if rc:
            raise_exec_error(rc, &error)
        return bool(admitted)

    def execute_arrays(self, inputs, unsigned raise_mask=0, *, out=None, size_t workers=1,
                       max_worker_scratch=None, size_t max_decode_bytes=67108864,
                       size_t max_gather_bytes=67108864):
        """Native compressed/mixed binding; never materializes a compressed operand."""
        cdef const void *arrays[128]
        cdef b2_exec_view views[128]
        cdef b2_exec_storage_report report
        cdef me_error error
        cdef b2_exec_output_view output_view
        cdef np.ndarray output
        cdef int i, rc
        cdef size_t count = len(inputs)
        cdef size_t budget = 0
        cdef int has_budget = 0, has_views = 0
        if self._schedule == NULL or count != self._info.ninputs or count > 128:
            raise ValueError("Invalid typed storage bindings")
        if max_worker_scratch is None:
            if workers > 1:
                has_budget = 1
                budget = 65536
        else:
            if type(max_worker_scratch) is not int or max_worker_scratch < 0:
                raise ValueError("max_worker_scratch must be a non-negative integer")
            has_budget = 1
            budget = <size_t>max_worker_scratch
        with HandleLocks((*inputs, out)):
            bindings = self._bind_array_inputs(inputs, arrays, views)
            has_views = bindings[2]
            shape = tuple(self._info.output_shape[i] for i in range(self._info.output_ndim))
            dtype = _numpy_dtype_from_me_dtype(<me_dtype>self._info.dtype)
            memset(&report, 0, sizeof(report))
            memset(&error, 0, sizeof(error))
            if isinstance(out, NDArray):
                check_access_mode(out.schunk.urlpath, out.schunk.mode)
                sink_owner = out
                route = "c-blosc2-typed-storage-sink"
                with nogil:
                    rc = b2_exec_execute_to_array(
                        self._schedule, arrays, views if has_views else NULL, count,
                        <void *>(<NDArray>out).array, raise_mask, max_decode_bytes, max_gather_bytes,
                        workers, has_budget, budget, &report, &error)
                result = out
            else:
                route = "c-blosc2-typed-storage"
                if out is None:
                    output = np.empty(shape, dtype=dtype)
                else:
                    if type(out) is not np.ndarray or out.shape != shape or out.dtype != dtype:
                        raise ValueError("Typed storage output dtype/shape mismatch")
                    output = out
                owner = typed_output_view_binding(output, &output_view)
                with nogil:
                    rc = b2_exec_execute_arrays(
                        self._schedule, arrays, views if has_views else NULL, count,
                        &output_view, raise_mask,
                        max_decode_bytes, max_gather_bytes, workers, has_budget, budget, &report, &error)
                result = output
        if rc:
            raise _typed_exec_error(
                rc, (<bytes>error.message).decode("utf-8", "replace"),
                report.execution.fp.flags, report.execution.fp.supported, 0, 0)
        return result, {
            "route": route, "tiles": report.execution.tiles,
            "map_calls": report.execution.map_calls, "direct_tiles": report.execution.direct_tiles,
            "temporary_bytes": report.execution.mapped_bytes,
            "gather_bytes": report.execution.gather_bytes, "gathered_bytes": report.execution.gathered_bytes,
            "decode_bytes": report.decode_bytes, "decodes": report.decodes,
            "decoded_bytes": report.decoded_bytes, "decode_cache_hits": report.cache_hits,
            "read_spans": report.read_spans, "storage_metadata_bytes": report.storage_metadata_bytes,
            "input_materialization_bytes": 0, "output_buffer_bytes": report.output_buffer_bytes,
            "tasks": report.execution.tasks,
            "worker_scratch_bytes": report.execution.worker_bytes,
            "jit_calls": report.execution.jit_calls, "interpreter_calls": report.execution.interpreter_calls,
            "has_jit": bool(report.execution.jit_calls),
            "complex_map_ops": report.execution.complex_map_ops, "complex_map_flags": report.execution.complex_map_flags,
            "mean_divide_flags": report.execution.mean_divide_flags,
            "cast_flags": report.execution.cast_flags,
            "scan_arithmetic_flags": report.execution.scan_arithmetic_flags,
            "fp_flags": report.execution.fp.flags, "fp_supported": bool(report.execution.fp.supported)}

    def execute_sources(self, inputs, unsigned raise_mask=0, *, out=None, sink=None,
                        size_t max_gather_bytes=67108864, size_t max_output_bytes=67108864):
        """Execute over metadata-only source and/or sink callbacks with bounded memory."""
        from .storage_readers import ReaderState, StorageReader

        cdef b2_exec_source sources[128]
        cdef b2_exec_view views[128]
        cdef b2_exec_sink c_sink
        cdef b2_exec_callback_report report
        cdef b2_exec_output_view output_view
        cdef me_error error
        cdef np.ndarray np_value, output
        cdef _TypedSourceState cb_state
        cdef _TypedSinkState sink_state = None
        cdef size_t count = len(inputs)
        cdef size_t output_bytes = 0
        cdef void *out_ptr = NULL
        cdef int i, j, rc, has_views = 0, use_sink = 0
        if self._schedule == NULL or count != self._info.ninputs or count > 128:
            raise ValueError("Invalid typed source bindings")
        if sink is not None and out is not None:
            raise ValueError("Specify either out or sink, not both")
        memset(sources, 0, sizeof(sources))
        memset(views, 0, sizeof(views))
        memset(&c_sink, 0, sizeof(c_sink))
        memset(&report, 0, sizeof(report))
        memset(&error, 0, sizeof(error))
        dom_shape = tuple(self._info.shape[i] for i in range(self._info.ndim))
        out_shape = tuple(self._info.output_shape[i] for i in range(self._info.output_ndim))
        out_dtype = _numpy_dtype_from_me_dtype(<me_dtype>self._info.dtype)
        values = tuple(inputs)
        owners = []
        cb_states = []
        for i, value in enumerate(values):
            exp_dtype, exp_shape = self._metadata[i]
            if type(value) is np.ndarray:
                np_value = value
                if np_value.dtype.newbyteorder("=") != exp_dtype or value.shape != exp_shape:
                    raise ValueError("Typed input dtype/shape mismatch")
                owners.append(typed_view_binding(np_value, &views[i]))
                has_views = 1
                src_dtype = exp_dtype
                src_shape = exp_shape
            elif type(value) is _TypedFieldSource:
                src_dtype, src_shape = value.dtype, value.shape
                if src_dtype != exp_dtype or src_shape != exp_shape:
                    raise ValueError("Field binding changed after specialization")
                sources[i].read = _typed_field_read_cb
                sources[i].context = (<_TypedFieldSource>value).reader
            else:
                rstate = value if isinstance(value, ReaderState) else None
                if isinstance(value, NDArray):
                    reader = StorageReader(value, dom_shape)
                    src_dtype = np.dtype(value.dtype).newbyteorder("=")
                    src_shape = value.shape
                elif rstate is not None and callable(getattr(rstate.reader, "read", None)):
                    reader = rstate.reader
                    src_dtype = np.dtype(rstate.dtype).newbyteorder("=")
                    src_shape = tuple(reader.shape)
                elif hasattr(value, "dtype") and hasattr(value, "shape") and callable(getattr(value, "read", None)):
                    reader = value
                    src_dtype = np.dtype(value.dtype).newbyteorder("=")
                    src_shape = tuple(value.shape)
                else:
                    raise TypeError("Source execution requires NumPy, Blosc2, or source adapter bindings")
                if len(src_shape) > 16:
                    raise ValueError("Typed source rank limit exceeded")
                cb_state = _TypedSourceState(reader, src_dtype, rstate)
                cb_states.append(cb_state)
                sources[i].read = _typed_source_read_cb
                sources[i].context = <void *>cb_state
            sources[i].dtype = _me_dtype_from_numpy_dtype(src_dtype)
            sources[i].itemsize = src_dtype.itemsize
            sources[i].ndim = len(src_shape)
            for j, extent in enumerate(src_shape):
                sources[i].shape[j] = extent
        if sink is not None:
            if hasattr(sink, "dtype") and np.dtype(sink.dtype).newbyteorder("=") != out_dtype:
                raise ValueError("Typed sink dtype mismatch")
            if hasattr(sink, "shape") and tuple(sink.shape) != out_shape:
                raise ValueError("Typed sink shape mismatch")
            write_fn = getattr(sink, "write", None)
            if not callable(write_fn):
                if callable(sink):
                    write_fn = sink
                else:
                    raise TypeError("Typed sink must be callable or expose write(offset, chunk)")
            sink_state = _TypedSinkState(write_fn, out_dtype)
            c_sink.dtype = _me_dtype_from_numpy_dtype(out_dtype)
            c_sink.itemsize = out_dtype.itemsize
            c_sink.ndim = len(out_shape)
            for j, extent in enumerate(out_shape):
                c_sink.shape[j] = extent
            c_sink.write = _typed_sink_write_cb
            c_sink.context = <void *>sink_state
            use_sink = 1
            result = None
        else:
            if out is None:
                output = np.empty(out_shape, dtype=out_dtype)
            else:
                if type(out) is not np.ndarray or out.shape != out_shape or out.dtype != out_dtype:
                    raise ValueError("Typed source output dtype/shape mismatch")
                output = out
            owner = typed_output_view_binding(output, &output_view)
            result = output
        with nogil:
            if use_sink:
                rc = b2_exec_execute_sources(
                    self._schedule, sources, views if has_views else NULL, count,
                    NULL, 0, &c_sink, raise_mask, max_gather_bytes, max_output_bytes,
                    &report, &error)
            else:
                rc = b2_exec_execute_sources_into(
                    self._schedule, sources, views if has_views else NULL, count,
                    &output_view, raise_mask, max_gather_bytes, &report, &error)
        for cb_state in cb_states:
            if cb_state.error is not None:
                raise cb_state.error
        if sink_state is not None and sink_state.error is not None:
            raise sink_state.error
        if rc:
            raise _typed_exec_error(
                rc, (<bytes>error.message).decode("utf-8", "replace"),
                report.execution.fp.flags, report.execution.fp.supported, 0, 0)
        return result, {
            "route": "c-blosc2-typed-sources", "tiles": report.execution.tiles,
            "map_calls": report.execution.map_calls, "direct_tiles": report.execution.direct_tiles,
            "evaluated_tiles": report.execution.map_calls,
            "temporary_bytes": report.execution.mapped_bytes,
            "gather_bytes": report.execution.gather_bytes, "gathered_bytes": report.execution.gathered_bytes,
            "read_calls": report.read_calls, "read_items": report.read_items,
            "maximum_reader_items": report.max_read_items, "reader_bytes": report.read_bytes,
            "write_calls": report.write_calls, "write_items": report.write_items,
            "maximum_write_items": report.max_write_items, "written_bytes": report.written_bytes,
            "index_buffer_bytes": report.index_buffer_bytes, "output_buffer_bytes": report.output_buffer_bytes,
            "input_materialization_bytes": 0, "tasks": report.execution.tasks or 1,
            "jit_calls": report.execution.jit_calls, "interpreter_calls": report.execution.interpreter_calls,
            "has_jit": bool(report.execution.jit_calls),
            "complex_map_ops": report.execution.complex_map_ops, "complex_map_flags": report.execution.complex_map_flags,
            "mean_divide_flags": report.execution.mean_divide_flags,
            "cast_flags": report.execution.cast_flags,
            "scan_arithmetic_flags": report.execution.scan_arithmetic_flags,
            "fp_flags": report.execution.fp.flags, "fp_supported": bool(report.execution.fp.supported)}

    cdef object _run_into(self, object inputs, object out, bint use_alias,
                          size_t staging_budget, unsigned raise_mask, size_t workers,
                          object max_worker_scratch, size_t max_gather_bytes):
        cdef b2_exec_view views[128]
        cdef b2_exec_output_view out_view
        cdef me_error error
        cdef b2_exec_report report
        cdef np.ndarray value, output
        cdef size_t count = len(inputs)
        cdef size_t budget = 0
        cdef int has_budget = 0
        cdef int i, rc
        if self._schedule == NULL:
            raise ValueError("Uninitialized typed schedule")
        if count != self._info.ninputs:
            raise ValueError("Typed input count mismatch")
        if max_worker_scratch is None:
            if workers > 1:
                has_budget = 1
                budget = 65536
        else:
            if type(max_worker_scratch) is not int or max_worker_scratch < 0:
                raise ValueError("max_worker_scratch must be a non-negative integer")
            has_budget = 1
            budget = <size_t>max_worker_scratch
        # Retain every array while the GIL is released; no implicit conversions.
        values = tuple(inputs)
        owners = []
        for i, value_object in enumerate(values):
            dtype, shape = self._metadata[i]
            if type(value_object) is not np.ndarray:
                raise TypeError("Typed execution requires explicit NumPy buffers")
            value = value_object
            if value.dtype.newbyteorder("=") != dtype or value_object.shape != shape:
                raise ValueError("Typed input dtype/shape mismatch")
            owners.append(typed_view_binding(value, &views[i]))
        out_shape = tuple(self._info.output_shape[i] for i in range(self._info.output_ndim))
        out_dtype = _numpy_dtype_from_me_dtype(<me_dtype>self._info.dtype)
        if out is None:
            output = np.empty(out_shape, dtype=out_dtype)
        else:
            if type(out) is not np.ndarray:
                raise TypeError("Typed output must be an explicit NumPy buffer")
            if out.shape != out_shape or out.dtype != out_dtype:
                raise ValueError("Typed output dtype/shape mismatch")
            output = out
        owners.append(typed_output_view_binding(output, &out_view))
        memset(&error, 0, sizeof(error))
        memset(&report, 0, sizeof(report))
        with nogil:
            if use_alias:
                rc = b2_exec_execute_alias(
                    self._schedule, views, count, &out_view, staging_budget, raise_mask,
                    max_gather_bytes, workers, has_budget, budget, &report, &error)
            else:
                rc = b2_exec_execute_into(
                    self._schedule, views, count, &out_view, raise_mask,
                    max_gather_bytes, workers, has_budget, budget, &report, &error)
        if rc:
            raise _typed_exec_error(
                rc, (<bytes>error.message).decode("utf-8", "replace"),
                report.fp.flags, report.fp.supported, 0, 0)
        return output, {"route": "c-blosc2-typed-resident", "tiles": report.tiles,
                        "map_calls": report.map_calls, "direct_tiles": report.direct_tiles,
                         "evaluated_tiles": report.map_calls if report.map_calls else (report.tiles if (report.gathered_bytes and (<_TypedExecPlan>self._owner)._info.reduction) else 0),
                         "interpreter_calls": report.interpreter_calls, "jit_calls": report.jit_calls,
                         "has_jit": bool(report.jit_calls),
                        "zero_copy_tiles": report.tiles if report.gathered_bytes == 0 else 0,
                        "input_materialization_bytes": 0,
                        "temporary_bytes": report.mapped_bytes, "reducer_bytes": self._info.reducer_bytes,
                        "gather_bytes": report.gather_bytes, "gathered_bytes": report.gathered_bytes,
                        "staging_bytes": report.staging_bytes,
                        "tasks": report.tasks or 1, "worker_scratch_bytes": report.worker_bytes,
                        "complex_map_ops": report.complex_map_ops, "complex_map_flags": report.complex_map_flags,
                        "mean_divide_flags": report.mean_divide_flags,
                        "cast_flags": report.cast_flags,
                        "scan_arithmetic_flags": report.scan_arithmetic_flags,
                        "fp_flags": report.fp.flags, "fp_supported": bool(report.fp.supported)}

    def execute(self, inputs, unsigned raise_mask=0, *, out=None, size_t workers=1,
                max_worker_scratch=None, size_t max_gather_bytes=67108864):
        return self._run_into(inputs, out, False, 0, raise_mask, workers,
                              max_worker_scratch, max_gather_bytes)

    def execute_alias(self, inputs, size_t staging_budget, unsigned raise_mask=0, *, out,
                      size_t workers=1, max_worker_scratch=None,
                      size_t max_gather_bytes=67108864):
        if out is None:
            raise TypeError("Typed alias execution requires an explicit NumPy output buffer")
        return self._run_into(inputs, out, True, staging_budget, raise_mask, workers,
                               max_worker_scratch, max_gather_bytes)


cdef class _TypedStagedSchedule(_TypedExecSchedule):
    cdef size_t _stage_count

    def __dealloc__(self):
        b2_st_schedule_free(self._schedule)
        self._schedule = NULL

    def stage_info(self, size_t stage):
        cdef b2_st_info info
        if b2_st_stage(self._schedule, stage, &info):
            raise ValueError("Invalid typed graph stage")
        return {
            "shape": tuple(info.info.output_shape[i] for i in range(info.info.output_ndim)),
            "dtype": _numpy_dtype_from_me_dtype(<me_dtype>info.info.dtype),
            "bytes": info.output_bytes,
            "last_consumer": stage if info.last_consumer == <size_t>-1 else info.last_consumer,
            "node": info.node,
        }

    def info(self):
        cdef b2_st_info info
        metadata_bytes = intermediate = scratch = reducer = 0
        for stage in range(self._stage_count):
            if b2_st_stage(self._schedule, stage, &info):
                raise ValueError("Cannot describe typed graph stage")
            metadata_bytes += info.info.schedule_metadata_bytes
            if stage + 1 < self._stage_count:
                intermediate += info.output_bytes
            scratch = max(scratch, info.info.mapped_bytes + info.info.broadcast_gather_bytes)
            reducer = max(reducer, info.info.reducer_bytes)
        return {**super().info(),
                "dtype": _numpy_dtype_from_me_dtype(<me_dtype>self._info.dtype),
                "stages": self._stage_count, "intermediate_bytes": intermediate,
                "schedule_metadata_bytes": metadata_bytes, "mapped_bytes": scratch, "reducer_bytes": reducer}

    def execute(self, inputs, unsigned raise_mask=0, *, out=None, size_t workers=1,
                max_worker_scratch=None, size_t max_gather_bytes=67108864):
        if max_worker_scratch is not None:
            raise NotImplementedError("Staged execution uses explicit per-stage gather/mapped budgets")
        if any(type(value) is not np.ndarray for value in inputs):
            raise TypeError("Staged resident execution requires explicit NumPy buffers")
        return self.execute_sources(inputs, raise_mask, out=out, workers=workers,
                                     max_gather_bytes=max_gather_bytes)

    def execute_arrays(self, inputs, unsigned raise_mask=0, *, out=None, size_t workers=1, **budgets):
        # Preserve the adapter's unsupported compressed/staged capability, without
        # materializing an operand or falling back after native work has started.
        if any(isinstance(value, NDArray) for value in inputs) or isinstance(out, NDArray):
            raise NotImplementedError("Compressed staged execution is not admitted")
        return self.execute_sources(inputs, raise_mask, out=out, workers=workers, **budgets)

    def execute_alias(self, *args, **kwargs):
        raise NotImplementedError("Aliased staged output is not admitted")

    def execute_sources(self, inputs, unsigned raise_mask=0, *, out=None, sink=None,
                        size_t workers=1, size_t max_gather_bytes=67108864):
        from .storage_readers import ReaderState

        cdef b2_exec_source sources[128]
        cdef b2_exec_view views[128]
        cdef b2_exec_output_view out_view
        cdef b2_st_report report
        cdef me_error error
        cdef np.ndarray value, output
        cdef _TypedSourceState cb_state
        cdef size_t n = len(inputs), i, j
        cdef int rc
        cdef void *out_ptr
        cdef size_t out_bytes
        if workers != 1 or sink is not None:
            raise NotImplementedError("Staged execution requires one worker and resident output")
        if not self._schedule or n != self._info.ninputs or n > 128:
            raise ValueError("Invalid staged execution bindings")
        memset(sources, 0, sizeof(sources))
        memset(views, 0, sizeof(views))
        memset(&error, 0, sizeof(error))
        memset(&report, 0, sizeof(report))
        values = tuple(inputs)
        owners, callbacks = [], []
        for i, obj in enumerate(values):
            dtype, shape = self._metadata[i]
            if isinstance(obj, NDArray):
                raise NotImplementedError("Compressed staged execution is not admitted")
            if type(obj) is np.ndarray:
                if obj.dtype.newbyteorder("=") != dtype or tuple(obj.shape) != shape:
                    raise ValueError("Staged input dtype/shape mismatch")
                value = obj
                owners.append(typed_view_binding(value, &views[i]))
            elif isinstance(obj, ReaderState) and callable(getattr(obj.reader, "read", None)):
                if np.dtype(obj.dtype).newbyteorder("=") != dtype or tuple(obj.reader.shape) != shape:
                    raise ValueError("Staged input dtype/shape mismatch")
                cb_state = _TypedSourceState(obj.reader, dtype, obj)
                callbacks.append(cb_state)
                sources[i].context = <void *>cb_state
                sources[i].read = _typed_source_read_cb
            elif hasattr(obj, "dtype") and hasattr(obj, "shape") and callable(getattr(obj, "read", None)):
                if np.dtype(obj.dtype).newbyteorder("=") != dtype or tuple(obj.shape) != shape:
                    raise ValueError("Staged input dtype/shape mismatch")
                cb_state = _TypedSourceState(obj, dtype, None)
                callbacks.append(cb_state)
                sources[i].context = <void *>cb_state
                sources[i].read = _typed_source_read_cb
            else:
                raise TypeError("Staged inputs require NumPy buffers or source adapters")
            sources[i].dtype = _me_dtype_from_numpy_dtype(dtype)
            sources[i].itemsize = dtype.itemsize
            sources[i].ndim = len(shape)
            for j, extent in enumerate(shape):
                sources[i].shape[j] = extent
        shape = tuple(self._info.output_shape[i] for i in range(self._info.output_ndim))
        dtype = _numpy_dtype_from_me_dtype(<me_dtype>self._info.dtype)
        if out is None:
            output = np.empty(shape, dtype=dtype)
        else:
            if type(out) is not np.ndarray or out.dtype != dtype or out.shape != shape:
                raise ValueError("Staged output dtype/shape mismatch")
            output = out
        owners.append(typed_output_view_binding(output, &out_view))
        with nogil:
            rc = b2_st_execute_into(self._schedule, sources, views, n, &out_view,
                                    raise_mask, max_gather_bytes, &report, &error)
        for cb_state in callbacks:
            if cb_state.error is not None:
                raise cb_state.error
        if rc:
            exception = _typed_exec_error(
                rc, (<bytes>error.message).decode("utf-8", "replace"),
                report.fp.flags, report.fp.supported, 0, 0)
            if report.failed_stage < self._stage_count:
                exception.stage = report.failed_stage
            if report.failed_node != <uint32_t>-1:
                exception.node = report.failed_node
            raise exception
        stage_reports = []
        for i in range(report.entered_stages):
            stage_reports.append({
                "stage": i, "node": self.stage_info(i)["node"],
                "tiles": report.stages[i].execution.tiles,
                "map_calls": report.stages[i].execution.map_calls,
                "direct_tiles": report.stages[i].execution.direct_tiles,
                "jit_calls": report.stages[i].execution.jit_calls,
                "interpreter_calls": report.stages[i].execution.interpreter_calls,
                "read_calls": report.stages[i].read_calls,
                "read_items": report.stages[i].read_items,
                "gathered_bytes": report.stages[i].execution.gathered_bytes,
                "temporary_bytes": report.stages[i].execution.mapped_bytes,
                "fp_flags": report.stages[i].execution.fp.flags,
                "fp_supported": bool(report.stages[i].execution.fp.supported),
            })
        jit_stages = sum(r["jit_calls"] > 0 for r in stage_reports)
        return output, {
            "route": "c-blosc2-typed-staged", "stages": self._stage_count,
            "entered_stages": report.entered_stages, "stage_reports": tuple(stage_reports),
            "intermediate_bytes": report.intermediate_bytes,
            "live_intermediate_bytes": report.live_intermediate_bytes,
            "fp_flags": report.fp.flags, "fp_supported": bool(report.fp.supported),
            "has_jit": bool(jit_stages), "jit_stages": jit_stages,
            "interpreter_stages": report.entered_stages - jit_stages,
            "jit_calls": sum(r["jit_calls"] for r in stage_reports),
            "interpreter_calls": sum(r["interpreter_calls"] for r in stage_reports),
            "map_calls": sum(r["map_calls"] for r in stage_reports),
            "direct_tiles": sum(r["direct_tiles"] for r in stage_reports),
            "evaluated_tiles": sum(r["map_calls"] for r in stage_reports),
            "tiles": sum(r["tiles"] for r in stage_reports),
            "gathered_bytes": sum(r["gathered_bytes"] for r in stage_reports),
            "input_materialization_bytes": 0, "tasks": 1,
        }
