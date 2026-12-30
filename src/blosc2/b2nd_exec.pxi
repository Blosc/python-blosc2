# Typed execution bindings.
cdef extern from "b2nd_exec.h":
    int64_t b2nd_candidate_segments(const uint8_t *, size_t, size_t, size_t, size_t, int64_t *, size_t) nogil
    ctypedef enum b2nd_exec_dtype_t:
        B2ND_DTYPE_BYTES
        B2ND_DTYPE_STRING
    ctypedef enum b2nd_byte_order_t:
        pass
    ctypedef struct b2nd_view_t:
        const void *base
        size_t capacity
        uint64_t offset
        int64_t strides[16]
        b2nd_byte_order_t byte_order
        b2nd_exec_dtype_t dtype
        size_t itemsize, ndim
        int64_t shape[16]
    int b2nd_argsort_views(const b2nd_view_t *, const uint8_t *, size_t, int64_t *,
                           size_t, size_t) nogil
    ctypedef struct b2nd_index_run_t:
        b2nd_view_t keys
        const int64_t *positions
    ctypedef struct b2nd_index_range_t:
        const void *lower
        const void *upper
        c_bool lower_inclusive, upper_inclusive
    int b2nd_order_run(const b2nd_index_run_t *, int64_t, int16_t, void *, int64_t *, size_t) nogil
    int b2nd_merge_index_runs(b2nd_array_t *, b2nd_array_t *, b2nd_array_t *, b2nd_array_t *,
                              b2nd_exec_dtype_t, b2nd_array_t *, b2nd_array_t *) nogil
    ctypedef enum b2nd_exec_status_t:
        B2ND_EXEC_ERR_SOURCE
        B2ND_EXEC_SUCCESS
    ctypedef struct b2nd_exec_error_t:
        pass
    ctypedef struct b2nd_source_t:
        b2nd_exec_dtype_t dtype
        size_t itemsize
        size_t ndim
        int64_t shape[16]
        void *context
        b2nd_exec_status_t (*read)(void *, const size_t *, size_t, void *, size_t, b2nd_exec_error_t *) noexcept nogil
    ctypedef struct b2nd_exec_node_t:
        pass
    int b2nd_eval_extended(const b2nd_exec_node_t *, size_t, const b2nd_source_t *, size_t,
                           b2nd_exec_dtype_t, const void *, void *, size_t, unsigned *) nogil
    int b2nd_select_extended(const b2nd_exec_node_t *, size_t, const b2nd_source_t *, size_t,
                             const b2nd_source_t *, b2nd_array_t *, unsigned *) nogil
    ctypedef enum b2nd_text_op_t:
        B2ND_TEXT_EQ
        B2ND_TEXT_NE
        B2ND_TEXT_LT
        B2ND_TEXT_LE
        B2ND_TEXT_GT
        B2ND_TEXT_GE
        B2ND_TEXT_STARTSWITH
        B2ND_TEXT_ENDSWITH
        B2ND_TEXT_CONTAINS
    int b2nd_bind_text(const b2nd_view_t *, b2nd_array_t **, const b2nd_source_t *,
                       b2nd_text_op_t, size_t, b2nd_source_t *)
    int b2nd_bind_views(const b2nd_view_t *, b2nd_array_t **, size_t, size_t, b2nd_source_t *)
    int b2nd_project_rows(b2nd_source_t *, const int64_t *, size_t)
    ctypedef enum b2nd_norm_kind_t:
        B2ND_NORM_POWER
        B2ND_NORM_FROBENIUS
        B2ND_NORM_NUCLEAR
    int b2nd_norm(const b2nd_source_t *, const int8_t *, size_t, b2nd_norm_kind_t,
                  double, size_t, double *, size_t) nogil
    void b2nd_release_views(b2nd_source_t *, size_t, size_t *)
    int b2nd_pack_float16(const float *, size_t, uint16_t *, size_t, unsigned *) nogil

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
        int binary16_scan
        int array_statistics
    int b2_exec_nodes(const b2_exec_node *, size_t, b2nd_exec_node_t **)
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
        int empty_statistic, invalid_dof
    ctypedef struct b2_exec_storage_report:
        b2_exec_report execution
        size_t decode_bytes, storage_metadata_bytes, decodes, decoded_bytes, cache_hits, read_spans
        size_t evaluated_groups, max_group_items
        size_t output_buffer_bytes, write_calls, written_bytes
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
        int64_t sel_step[16]
        int64_t chunk_shape[16]
        int independent_rows
    ctypedef struct b2_exec_view:
        const void *base
        size_t capacity, offset
        int64_t strides[16]
        unsigned byte_order
    ctypedef struct b2_exec_output_view:
        void *base
        size_t capacity, offset
        int64_t strides[16]
    int b2nd_integer_affine(b2nd_context_t *, b2nd_array_t **, int64_t, int64_t)
    int b2_generate(b2nd_context_t *, b2nd_array_t **, const void *, const int64_t *, int) nogil
    int b2nd_diagonal(b2nd_context_t *, b2nd_array_t **, int64_t, const void *, size_t)
    int b2nd_repeat_bytes(b2nd_context_t *, b2nd_array_t **, const uint8_t *, size_t)
    int b2nd_eye(b2nd_context_t *, b2nd_array_t **, int64_t)
    ctypedef int (*b2nd_span_read_fn)(void *, size_t, size_t, void *, size_t) except -1
    ctypedef int (*b2nd_group_compare_fn)(const void *, const void *, c_bool, uint64_t *, int *) except -1
    ctypedef struct b2nd_span_input:
        b2nd_array_t *array
        const void *data
        size_t count
        size_t offset
        b2nd_span_read_fn read
        void *ctx
    ctypedef struct b2nd_group_column:
        b2nd_span_input values
        b2nd_span_input valid
        b2nd_span_input offsets
        char kind
        size_t width
        c_bool swap
        c_bool skip_nan
        const void *sentinel
        size_t sentinel_size
        const void *labels
        size_t nlabels
        size_t label_width
        b2nd_group_compare_fn compare
    int B2ND_GROUP_SIZE_DESC
    ctypedef enum b2nd_group_op:
        B2ND_GROUP_SIZE
        B2ND_GROUP_COUNT
        B2ND_GROUP_SUM
        B2ND_GROUP_MEAN
        B2ND_GROUP_MIN
        B2ND_GROUP_MAX
        B2ND_GROUP_ARGMIN
        B2ND_GROUP_ARGMAX
        B2ND_GROUP_COLLECT
    ctypedef struct b2nd_group_agg:
        b2nd_group_op op
        size_t column
    ctypedef struct b2nd_group_request:
        b2nd_group_column *columns
        b2nd_group_agg *aggs
        size_t nkeys
        size_t ncolumns
        size_t naggs
        b2nd_span_input live
        int sort
        c_bool dropna
        size_t tile_rows
    ctypedef struct b2nd_group_output:
        void *data
        size_t width
        uint8_t *valid
        size_t *offsets
    ctypedef struct b2nd_group_result:
        b2nd_group_output *columns
        size_t ngroups
        size_t ncolumns
    int b2nd_group_reduce(const b2nd_group_request *, b2nd_group_result *) except? -1 nogil
    void b2nd_group_free(b2nd_group_result *)
    ctypedef struct b2nd_utf8_dict:
        pass
    int b2nd_factorize_utf8(const b2nd_group_column *, size_t, size_t, int64_t *, size_t,
                            b2nd_group_result *, b2nd_utf8_dict **) except? -1 nogil
    void b2nd_utf8_dict_free(b2nd_utf8_dict *)
    int b2nd_affine(b2nd_context_t *, b2nd_array_t **, double, double)
    ctypedef int b2_sort_dtype
    int b2nd_argsort_rows_by(b2nd_array_t *, const size_t *, const b2_sort_dtype *, size_t, b2nd_array_t *, size_t) nogil
    int b2nd_argsort_extended_available()
    enum:
        B2ND_SORT_FLOAT16
        B2ND_SORT_TIME64
        B2ND_SORT_ISNAN32
        B2ND_SORT_ISNAN64
        B2ND_SORT_FLOAT16_NAN_FIRST
        B2ND_SORT_LONGDOUBLE
        B2ND_SORT_ISNAN_LONGDOUBLE
        B2ND_SORT_CLONGDOUBLE
        B2ND_SORT_SWAPPED
    ctypedef struct b2nd_segments_t:
        const int64_t *ids
        size_t count
        size_t length
        size_t items
    int b2_select_views(void *, b2nd_array_t **, const b2nd_view_t *, const b2nd_source_t *, size_t,
                        const b2nd_segments_t *, int, b2nd_array_t *,
                        int64_t *, size_t, size_t, b2_exec_storage_report *) nogil
    int b2nd_argsort_subset(b2nd_array_t *, const size_t *, const b2_sort_dtype *, size_t,
                       const int64_t *, size_t, int64_t *, size_t, size_t) nogil
    int b2nd_argsort_records(const b2nd_view_t *, const size_t *, const b2_sort_dtype *, size_t,
                              int64_t *, size_t, size_t) nogil
    int b2nd_argsort_indexed(b2nd_array_t *, b2nd_array_t **, b2nd_array_t **, size_t, b2_sort_dtype,
                             const size_t *, const b2_sort_dtype *, size_t, const int64_t *, size_t,
                             int64_t *, size_t, size_t *, size_t) nogil
    int b2nd_argsort(b2nd_array_t *, const size_t *, const b2_sort_dtype *, size_t,
                        int64_t *, size_t, size_t) nogil
    int b2nd_take_rows(b2nd_array_t *, const int64_t *, size_t, b2nd_array_t *, size_t) nogil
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
    int b2_degenerate_ddof_available()
    bint b2nd_exec_available()
    unsigned b2nd_exec_mean_api()
    unsigned b2nd_exec_complex_reductions_api()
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
                                 const uint8_t *, size_t, int, b2_exec_storage_report *, me_error *) nogil
    int b2_exec_admit_array_output(const void *, const void *const *, const b2_exec_view *, size_t,
                                    void *, int *, me_error *) nogil
    int b2_exec_execute_sources(const void *, const b2_exec_source *, const b2_exec_view *, size_t,
                                void *, size_t, const b2_exec_sink *, unsigned, size_t, size_t,
                                b2_exec_callback_report *, me_error *) nogil
    int b2_exec_execute_sources_into(const void *, const b2_exec_source *, const b2_exec_view *, size_t,
                                     const b2_exec_output_view *, b2nd_array_t *, unsigned, size_t, size_t,
                                     b2_exec_callback_report *, me_error *) nogil
    int b2_exec_prepare_core_kernel(const void *, int, const b2_exec_reduce_opts *,
                                    void **, me_error *) nogil
    int b2_exec_specialize_partitions(const void *, const b2_exec_meta *, size_t,
                                      const b2_exec_partition_spec *, size_t,
                                      void **, me_error *) nogil
    int b2_exec_execute_partitions(const void *, const void *const *, const b2_exec_view *,
                                   const b2_exec_source *, size_t, void *, size_t, b2nd_array_t *, unsigned,
                                    size_t, size_t, b2_exec_storage_report *, me_error *) nogil
    int b2_exec_admit_partitions(const void *, const void *const *, const b2_exec_view *,
                                const b2_exec_source *, size_t, int *, b2nd_source_t *, me_error *) nogil


def _b2nd_exec_available():
    return bool(b2nd_exec_available())


def _b2nd_exec_saturating_mean_available():
    return b2nd_exec_mean_api() >= 5


def _b2nd_exec_degenerate_ddof_available():
    return bool(b2_degenerate_ddof_available())


def _b2nd_exec_mapped_complex_available():
    return b2nd_exec_complex_reductions_api() >= 5


def _b2nd_exec_widened_complex_scan_available():
    return b2nd_exec_complex_reductions_api() >= 3


def _b2nd_exec_narrowed_complex_scan_available():
    return b2nd_exec_complex_reductions_api() >= 4


cdef extern from "b2nd_exec_bridge.h":
    int B2ND_EXEC_STAGED_WORKERS_API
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
        b2_exec_storage_report total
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
    int b2_st_execute_into(const void *, const void *const *, const b2_exec_source *, const b2_exec_view *,
                           size_t, const b2_exec_output_view *, unsigned, size_t, size_t, size_t,
                           int, size_t, b2_st_report *,
                           me_error *) nogil


_staged_workers = bool(B2ND_EXEC_STAGED_WORKERS_API)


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
    if array.ndim > 16:
        raise ValueError("Too many dimensions for a typed view")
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
    return bool(b2nd_argsort_extended_available())


# NumPy's structured half comparator can order NaNs before finite keys.
cdef bint _record_half_nan_first = np.argsort(
    np.array([(1,), (np.nan,)], dtype=[("key", "f2")]), kind="stable"
)[0] == 1

# NumPy 2.6 compares subarray elements by value. Older versions compare raw bytes.
cdef bint _record_subarray_by_value = np.argsort(
    np.array([([1],), ([-1],)], dtype=[("key", "i1", (1,))]), kind="stable"
)[0] == 1


cdef b2nd_exec_dtype_t _order_type(dtype) except *:
    if dtype.kind in "Mm":
        return <b2nd_exec_dtype_t>B2ND_SORT_TIME64
    if dtype == np.dtype("f2"):
        return <b2nd_exec_dtype_t>B2ND_SORT_FLOAT16
    if dtype.kind == "f" and dtype.itemsize > 8 and dtype.itemsize == sizeof(long double):
        return <b2nd_exec_dtype_t>B2ND_SORT_LONGDOUBLE
    if dtype.kind == "c" and dtype.itemsize > 16 and dtype.itemsize == 2 * sizeof(long double):
        return <b2nd_exec_dtype_t>B2ND_SORT_CLONGDOUBLE
    return <b2nd_exec_dtype_t>_me_dtype_from_numpy_dtype(dtype)


cdef void _bind_index_range(dtype, limits, roots, b2nd_index_range_t *query) except *:
    cdef np.ndarray key
    memset(query, 0, sizeof(b2nd_index_range_t))
    lower_value, lo_inc, upper_value, hi_inc = limits
    for lower, value, inclusive in ((True, lower_value, lo_inc), (False, upper_value, hi_inc)):
        if value is None:
            continue
        if dtype.kind in "biu":
            lo, hi = (0, 1) if dtype.kind == "b" else (np.iinfo(dtype).min, np.iinfo(dtype).max)
            if value < lo:
                value, inclusive = lo, lower
            elif value > hi:
                value, inclusive = hi, not lower
            elif value != int(value):
                value, inclusive = int(np.floor(value)), not lower
        key = np.asarray(value, dtype=dtype)
        if key.ndim != 0:
            raise TypeError("Index bounds must be scalars")
        roots.append(key)
        if lower:
            query.lower, query.lower_inclusive = key.data, inclusive
        else:
            query.upper, query.upper_inclusive = key.data, inclusive


cdef extern from "b2nd_exec.h":
    ctypedef struct b2nd_index_source_t:
        b2nd_span_input keys, ids, chunks, ends, segments
        size_t chunk_len, segment_len, id_width
    ctypedef struct b2nd_index_query_t:
        const b2nd_index_source_t *runs
        size_t nruns
        b2nd_exec_dtype_t dtype
        size_t itemsize
        b2nd_index_range_t range
        c_bool local
        size_t buckets
        unsigned lossy_bits
        int16_t workers
        size_t decode_budget
    ctypedef struct b2nd_index_result_t:
        int64_t *positions
        uint8_t *mask
        size_t count, candidate_chunks, candidate_segments, workers
    int b2nd_index_quantize(void *, size_t, b2nd_exec_dtype_t, unsigned) nogil
    int b2nd_index_lookup(const b2nd_index_query_t *, b2nd_index_result_t *) except? -1 nogil
    void b2nd_index_free(b2nd_index_result_t *)
    int b2nd_mask_positions(const b2nd_span_input *, size_t, b2nd_index_result_t *) except? -1 nogil
    int b2nd_mark_rows(b2nd_array_t *, const int64_t *, size_t) nogil
    ctypedef struct b2nd_summary_level_t:
        size_t segment_len, capacity
        void *records
    ctypedef struct b2nd_summary_request_t:
        b2nd_span_input values, valid, prefix
        const void *sentinel
        b2nd_exec_dtype_t dtype
        size_t itemsize, count, prefix_len
        c_bool sorted
    int b2nd_summarize(const b2nd_summary_request_t *, const b2nd_summary_level_t *, size_t) except? -1 nogil
    int b2nd_summary_candidates(const b2nd_span_input *, b2nd_exec_dtype_t, size_t, const b2nd_index_range_t *,
                                uint8_t *, size_t) except? -1 nogil


cdef class _IndexResult:
    cdef b2nd_index_result_t result

    def __dealloc__(self):
        b2nd_index_free(&self.result)


cdef np.ndarray _index_data(_IndexResult owner, size_t buckets):
    cdef b2nd_index_result_t *result = &owner.result
    cdef np.npy_intp dims[2]
    cdef np.ndarray data
    dims[0] = result.count
    if dims[0] < 0:
        raise OverflowError("Index result exceeds the addressable array size")
    if not result.count:
        data = np.empty((0, buckets), dtype=bool) if buckets else np.empty(0, dtype=np.int64)
    else:
        if buckets:
            dims[0], dims[1] = result.count // buckets, buckets
            data = np.PyArray_SimpleNewFromData(2, dims, np.NPY_BOOL, result.mask)
        else:
            data = np.PyArray_SimpleNewFromData(1, dims, np.NPY_INT64, result.positions)
        np.set_array_base(data, owner)
    return data


def _mask_positions(mask, size_t data_chunks=0):
    cdef _IndexResult owner = _IndexResult()
    cdef b2nd_span_input source
    cdef int rc
    keep = []
    memset(&source, 0, sizeof(source))
    with HandleLocks((mask,)):
        release = _bind_span_input(&source, mask, np.dtype(bool), keep)
        if _nogil_enter(release):
            try:
                with nogil:
                    rc = b2nd_mask_positions(&source, data_chunks, &owner.result)
            finally:
                _nogil_exit()
        else:
            rc = b2nd_mask_positions(&source, data_chunks, &owner.result)
    _check_rc(rc, "Could not collect Boolean positions")
    return None if rc else _index_data(owner, 0)


def _positions_mask(positions, size_t total):
    cdef np.ndarray ids = np.require(positions, dtype=np.int64, requirements=["C", "A"])
    cdef NDArray mask = blosc2.zeros(total, dtype=np.bool_)
    cdef size_t count = ids.size
    cdef int rc
    if ids.ndim != 1:
        raise ValueError("Expected one-dimensional row positions")
    if _nogil_enter(_can_release_gil(mask.array.sc) and _cctx_can_release_gil(mask.array.sc.cctx)):
        with nogil:
            rc = b2nd_mark_rows(mask.array, <const int64_t *>ids.data, count)
        _nogil_exit()
    else:
        rc = b2nd_mark_rows(mask.array, <const int64_t *>ids.data, count)
    _check_rc(rc, "Could not build row mask")
    return mask


cdef bint _bind_index_span(b2nd_span_input *dest, source, dtype, keep) except *:
    if source is not None and not source.dtype.isnative:
        if source.ndim != 1 or source.dtype.newbyteorder("=") != dtype:
            raise TypeError("Invalid byte-swapped index input")
        dest.count = source.shape[0]
        keep.append((source, dtype))
        dest.ctx = <void *>keep[len(keep)-1]
        dest.read = _read_input_span
        return False
    return _bind_span_input(dest, source, dtype, keep)


cdef int _read_summary_values(void *ctx, size_t start, size_t count, void *dst, size_t nbytes) except -1:
    callback = <list>ctx
    values, validity, dtype, _ = callback
    cdef np.ndarray span = np.asarray(values[start:start+count])
    if span.ndim != 1 or span.size != count:
        raise ValueError("Invalid input span for summary")
    callback[3] = validity(span, start, start+count)
    span = np.ascontiguousarray(span, dtype=dtype)
    if span.nbytes != nbytes:
        raise ValueError("Invalid width for summary")
    memcpy(dst, span.data, nbytes)
    return 0


cdef int _read_summary_valid(void *ctx, size_t start, size_t count, void *dst, size_t nbytes) except -1:
    valid = (<list>ctx)[3]
    cdef np.ndarray span
    if valid is None:
        memset(dst, 1, nbytes)
    else:
        span = np.ascontiguousarray(valid, dtype=bool)
        if span.ndim != 1 or span.nbytes != nbytes:
            raise ValueError("Invalid validity mask length")
        memcpy(dst, span.data, nbytes)
    return 0


def _index_summaries(values, lengths, record_dtype, *, valid=None, sentinel=None, prefix=None,
                     size_t prefix_len=0, count=None, bint sorted_keys=False):
    """Bind summary levels and optionally fold a precomputed prefix and a partial tail."""
    cdef b2nd_summary_request_t q
    cdef b2nd_summary_level_t *levels
    cdef np.ndarray records, scalar
    cdef size_t nlevels = len(lengths), i, width
    cdef int rc
    cdef bint release
    if not nlevels:
        return []
    keep = []
    outputs = []
    dtype = values.dtype.newbyteorder("=")
    if record_dtype.hasobject:
        raise TypeError("Summary records must be fixed width")
    native = record_dtype.newbyteorder("=")
    fields = [("start", dtype), ("end", dtype)] if sorted_keys else [
        ("min", dtype), ("max", dtype), ("flags", np.uint8)]
    if native != np.dtype(fields):
        raise TypeError("Invalid summary record layout")
    memset(&q, 0, sizeof(q))
    q.count = values.shape[0] if count is None else count
    q.itemsize, q.dtype, q.sorted = dtype.itemsize, _order_type(dtype), sorted_keys
    q.prefix_len = prefix_len
    with HandleLocks((values, valid, prefix)):
        if callable(valid):
            callback = [values, valid, dtype, None]
            q.values.count = q.valid.count = values.shape[0]
            q.values.ctx = q.valid.ctx = <void *>callback
            q.values.read, q.valid.read = _read_summary_values, _read_summary_valid
            release = False
        else:
            release = _bind_index_span(&q.values, values, dtype, keep)
            release &= _bind_span_input(&q.valid, valid, np.dtype(bool), keep)
        release &= _bind_index_span(&q.prefix, prefix, native, keep)
        if sentinel is not None:
            scalar = np.asarray(sentinel, dtype=dtype)
            if scalar.ndim != 0:
                raise TypeError("An index sentinel must be a scalar")
            q.sentinel = scalar.data
        levels = <b2nd_summary_level_t *>calloc(nlevels, sizeof(b2nd_summary_level_t))
        if levels == NULL:
            raise MemoryError()
        try:
            for i in range(nlevels):
                width = lengths[i]
                if not width:
                    raise ValueError("A summary segment must be nonempty")
                records = np.empty(1 + (q.count-1)//width if q.count else 0, dtype=native)
                outputs.append(records)
                levels[i].segment_len = width
                levels[i].records, levels[i].capacity = records.data, records.nbytes
            if _nogil_enter(release):
                try:
                    with nogil:
                        rc = b2nd_summarize(&q, levels, nlevels)
                finally:
                    _nogil_exit()
            else:
                rc = b2nd_summarize(&q, levels, nlevels)
            _check_rc(rc, "Could not compute index summaries")
            return outputs if record_dtype.isnative else [a.astype(record_dtype) for a in outputs]
        finally:
            free(levels)


def _summary_candidates(summaries, dtype, limits):
    cdef b2nd_span_input source
    cdef b2nd_index_range_t query
    cdef b2nd_exec_dtype_t kind
    cdef size_t width
    cdef np.ndarray mask
    cdef int rc
    keep = []
    dtype = dtype.newbyteorder("=")
    native = np.dtype([("min", dtype), ("max", dtype), ("flags", np.uint8)])
    kind, width = _order_type(dtype), dtype.itemsize
    memset(&source, 0, sizeof(source))
    with HandleLocks((summaries,)):
        release = _bind_index_span(&source, summaries, native, keep)
        _bind_index_range(dtype, limits, keep, &query)
        mask = np.empty(source.count, dtype=bool)
        if _nogil_enter(release):
            try:
                with nogil:
                    rc = b2nd_summary_candidates(&source, kind, width, &query, <uint8_t *>mask.data, source.count)
            finally:
                _nogil_exit()
        else:
            rc = b2nd_summary_candidates(&source, kind, width, &query, <uint8_t *>mask.data, source.count)
    _check_rc(rc, "Could not read index summaries")
    return mask


def _index_quantize(values, unsigned bits):
    cdef np.ndarray keys = np.array(values, dtype=values.dtype.newbyteorder("="), order="C", copy=True)
    cdef b2nd_exec_dtype_t kind = _order_type(keys.dtype)
    cdef size_t count = keys.size
    cdef int rc
    with nogil:
        rc = b2nd_index_quantize(keys.data, count, kind, bits)
    _check_rc(rc, "Could not quantize bucket keys")
    return keys.astype(values.dtype, copy=False)


def _index_lookup(runs, plan, *, bint local=False, size_t buckets=0, unsigned lossy_bits=0, int workers=1):
    """Bind sorted sidecars. The C result stays alive through the returned array."""
    cdef b2nd_index_query_t q
    cdef b2nd_index_source_t *bound
    cdef b2nd_index_source_t *r
    cdef _IndexResult owner = _IndexResult()
    cdef b2nd_index_result_t *result = &owner.result
    cdef bint release = True
    cdef size_t i
    cdef int rc
    if not runs:
        raise ValueError("An index needs at least one run")
    keep = []
    dtype = runs[0][0].dtype.newbyteorder("=")
    boundary = np.dtype([("start", dtype), ("end", dtype)])
    memset(&q, 0, sizeof(q))
    q.nruns, q.dtype, q.itemsize = len(runs), _order_type(dtype), dtype.itemsize
    q.local, q.buckets, q.lossy_bits = local, buckets, lossy_bits
    q.workers = min(32767, max(1, workers))
    _bind_index_range(dtype, (plan.lower, plan.lower_inclusive, plan.upper, plan.upper_inclusive), keep, &q.range)
    bound = <b2nd_index_source_t *>calloc(q.nruns, sizeof(b2nd_index_source_t))
    if bound == NULL:
        raise MemoryError()
    try:
        with HandleLocks([a for run in runs for a in run[:5]]):
            q.runs = bound
            budget = 64 << 20
            for i in range(q.nruns):
                values, ids, chunks, ends, segments, chunk_len, segment_len = runs[i]
                r = &bound[i]
                if ids.dtype.kind not in "iu":
                    raise TypeError("Expected integer row or bucket identifiers")
                r.id_width, r.chunk_len, r.segment_len = ids.dtype.itemsize, chunk_len, segment_len
                release &= _bind_index_span(&r.keys, values, dtype, keep)
                release &= _bind_index_span(&r.ids, ids, ids.dtype.newbyteorder("="), keep)
                release &= _bind_index_span(&r.chunks, chunks, boundary if ends is None else dtype, keep)
                release &= _bind_index_span(&r.ends, ends, dtype, keep)
                release &= _bind_index_span(&r.segments, segments, boundary, keep)
                budget = max(budget, sum(a.schunk.chunksize for a in (values, ids, chunks, ends, segments)
                                         if isinstance(a, NDArray)))
            q.decode_budget = budget
            if _nogil_enter(release):
                try:
                    with nogil:
                        rc = b2nd_index_lookup(&q, result)
                finally:
                    _nogil_exit()
            else:
                q.workers = 1
                rc = b2nd_index_lookup(&q, result)
        _check_rc(rc, "Could not query sorted index")
        data = _index_data(owner, buckets)
        return data, result.candidate_chunks, result.candidate_segments, result.workers
    finally:
        free(bound)


cdef object _bind_index_run(keys, ids, roots, b2nd_index_run_t *run):
    cdef b2nd_array_t *unused
    cdef np.ndarray positions
    if keys.ndim != 1:
        raise ValueError("values and positions must be 1-D arrays")
    values = np.ascontiguousarray(keys, dtype=keys.dtype.newbyteorder("="))
    _bind_source_view(values, None, True, roots, &unused, &run.keys)
    run.keys.dtype = _order_type(values.dtype)
    run.positions = NULL
    if ids is not None:
        if ids.ndim != 1 or len(ids) != len(values):
            raise ValueError("values and positions must have matching lengths")
        positions = np.require(ids, dtype=np.int64, requirements=["C", "A"])
        roots.append(positions)
        run.positions = <const int64_t *>positions.data
    return values.dtype


def _index_order(values, ids=None, *, int64_t first=0, int workers=1):
    """Sort by key then row number, retaining the original key dtype."""
    cdef b2nd_index_run_t run
    cdef np.ndarray keys, positions
    cdef int rc
    cdef size_t count = len(values)
    roots = []
    dtype = _bind_index_run(values, ids, roots, &run)
    keys = np.empty(count, dtype=dtype)
    positions = np.empty(count, dtype=np.int64)
    workers = min(32767, max(1, workers))
    with nogil:
        rc = b2nd_order_run(&run, first, <int16_t>workers, keys.data, <int64_t *>positions.data, count)
    _check_rc(rc, "Could not sort index run")
    return keys.astype(values.dtype, copy=False), positions, rc


def _index_merge(NDArray left, NDArray left_ids, NDArray right, NDArray right_ids,
                 NDArray out, NDArray positions):
    """Merge two sorted runs into temporary sidecars."""
    cdef b2nd_exec_dtype_t kind
    cdef int rc
    if left.dtype != right.dtype or left.dtype != out.dtype:
        raise TypeError("Sorted index runs must have the same dtype")
    if any(v.dtype != np.dtype("i8") for v in (left_ids, right_ids, positions)):
        raise TypeError("Row positions must be native int64")
    if len(left) != len(left_ids) or len(right) != len(right_ids):
        raise ValueError("values and positions must have matching lengths")
    kind = _order_type(left.dtype.newbyteorder("="))
    if not left.dtype.isnative:
        kind = <b2nd_exec_dtype_t>(<int>kind | B2ND_SORT_SWAPPED)
    handles = (left, left_ids, right, right_ids, out, positions)
    for dest in (out, positions):
        check_access_mode(dest.schunk.urlpath, dest.schunk.mode)
    with HandleLocks(handles):
        release = not any(reads_need_python(a) or a.schunk._has_postfilter for a in handles)
        if _nogil_enter(release and _cctx_can_release_gil(out.array.sc.cctx)
                        and _cctx_can_release_gil(positions.array.sc.cctx)):
            try:
                with nogil:
                    rc = b2nd_merge_index_runs(left.array, left_ids.array, right.array, right_ids.array,
                                               kind, out.array, positions.array)
            finally:
                _nogil_exit()
        else:
            rc = b2nd_merge_index_runs(left.array, left_ids.array, right.array, right_ids.array,
                                       kind, out.array, positions.array)
    _check_rc(rc, "Could not merge sorted index runs")


def _native_order_keys(keys, descending=None):
    """Bind resident sort keys in decreasing priority. Keep each column alive through the call."""
    cdef size_t nkeys = len(keys), i, count
    cdef b2nd_view_t *views
    cdef b2nd_array_t *unused
    cdef np.ndarray positions, directions
    cdef int rc
    if not nkeys:
        raise ValueError("At least one order key is required")
    directions = np.zeros(nkeys, dtype="u1") if descending is None else np.ascontiguousarray(descending, dtype="u1")
    if directions.ndim != 1 or directions.size != nkeys:
        raise ValueError("Each order key needs a direction")
    roots = []
    views = <b2nd_view_t *>calloc(nkeys, sizeof(b2nd_view_t))
    if views == NULL:
        raise MemoryError
    try:
        for i in range(nkeys):
            key = np.asarray(keys[i])
            if key.ndim != 1:
                raise ValueError("Order keys must be vectors")
            if key.dtype.kind in "OT":
                key = np.asarray(key.tolist(), dtype="U")
            key = np.ascontiguousarray(key, dtype=key.dtype.newbyteorder("="))
            _bind_source_view(key, None, True, roots, &unused, &views[i])
            views[i].dtype = _order_type(key.dtype)
        count = views[0].shape[0]
        positions = np.empty(count, dtype=np.int64)
        with nogil:
            rc = b2nd_argsort_views(views, <uint8_t *>directions.data, nkeys, <int64_t *>positions.data,
                                    count * 8, count * 16)
        _check_rc(rc, "Could not sort resident keys")
        return positions
    finally:
        free(views)


def _order_fields(dtype, offset):
    if dtype.names:
        return [key for name in dtype.names
                for key in _order_fields(dtype.fields[name][0], offset + dtype.fields[name][1])]
    if _record_subarray_by_value and dtype.subdtype and dtype.itemsize:
        base = dtype.base
        return [key for byte in range(0, dtype.itemsize, base.itemsize)
                for key in _order_fields(base, offset + byte)]
    return [(np.dtype(f"S{dtype.itemsize}") if dtype.kind == "V" else dtype, offset)]


def _native_order_indices(array, order, include_remaining, subset=None, size_t budget=64 * 1024**2,
                          *, storage=None, streams=None):
    cdef NDArray out, values, ids, stored
    cdef b2nd_view_t resident
    cdef b2nd_array_t *unused
    cdef bint in_memory = type(array) is np.ndarray
    cdef b2nd_array_t **readers
    cdef b2_sort_dtype primary
    cdef np.ndarray handles
    cdef size_t nruns, written = 0
    cdef bint release
    cdef size_t local_offsets[128]
    cdef size_t nkeys, capacity, width = 0, count, rowbytes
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
    owners = [value for run in streams for value in run] if streams else []
    if in_memory:
        if streams is not None or subset is not None or storage is not None or array.dtype.hasobject:
            return None
    else:
        stored = array
    with HandleLocks([] if in_memory else [stored, *owners]):
        if array.ndim < 1:
            return None
        if not in_memory and ((streams is None and stored.schunk._has_postfilter)
                              or (storage is None and array.ndim != 1)):
            return None
        if storage is not None and (subset is not None or "dtype" in storage):
            return None
        dtype = array.dtype
        if streams is not None and not order:
            fields = []
        elif dtype.names:
            names = list(dtype.names) if order is None else [order] if isinstance(order, str) else order
            if type(names) not in (tuple, list) or not all(type(name) is str and name in dtype.names for name in names):
                return None
            if len(set(names)) != len(names):
                return None
            if include_remaining:
                names = [*names, *(name for name in dtype.names if name not in names)]
            fields = [key for name in names for key in _order_fields(*dtype.fields[name][:2])]
        elif order is None:
            fields = _order_fields(dtype, 0)
        else:
            return None
        key_count = sum(dt.itemsize // (4 if dt.kind == "U" and dt.isnative else 1)
                        if dt.kind in "SU" or (dt.kind in "iu" and not dt.isnative)
                        else 4 if dt.kind == "c" else 1 for dt, _ in fields)
        if key_count > 128:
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
                    (field_dtype.kind == "f" and (field_dtype.itemsize not in (4, 8) or not field_dtype.isnative))):
                if not b2nd_argsort_extended_available():
                    return None
                swapped = 0 if field_dtype.isnative else B2ND_SORT_SWAPPED
                if field_dtype.kind == "c" and field_dtype.itemsize in (8, 16, 2 * sizeof(long double)):
                    unit_width = field_dtype.itemsize // 2
                    component = _order_type(np.dtype(f"f{unit_width}"))
                    nan_key = (B2ND_SORT_ISNAN32 if unit_width == 4 else
                               B2ND_SORT_ISNAN64 if unit_width == 8 else B2ND_SORT_ISNAN_LONGDOUBLE)
                    for projection, part in ((nan_key, 0), (nan_key, unit_width),
                                             (component, 0), (component, unit_width)):
                        types[nkeys] = <b2_sort_dtype>(projection | swapped)
                        offsets[nkeys] = offset + part
                        nkeys += 1
                else:
                    unit_width = field_dtype.itemsize
                    if field_dtype.kind in "mM" and unit_width == 8:
                        projection = B2ND_SORT_TIME64
                    elif field_dtype.kind == "f" and unit_width in (2, 4, 8, sizeof(long double)):
                        projection = _order_type(field_dtype.newbyteorder("="))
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
        if not nkeys and streams is None:
            return None
        count = array.size
        if in_memory:
            roots = []
            _bind_source_view(array, None, True, roots, &unused, &resident)
            positions = np.empty(array.shape, dtype=np.int64)
            capacity = positions.nbytes
            with nogil:
                rc = b2nd_argsort_records(&resident, offsets, types, nkeys, <int64_t *>positions.data,
                                          capacity, budget)
            _check_rc(rc, "Could not sort resident records")
            return positions
        if subset is not None:
            indices = np.ascontiguousarray(subset, dtype=np.int64)
            if indices.ndim != 1:
                return None
            selected = <const int64_t *>indices.data
            count = indices.size
        if streams is not None:
            nruns = len(streams)
            if not nruns or len(owners) != 2 * nruns or storage is not None:
                raise ValueError("Invalid index stream bindings")
            primary_dtype = streams[0][0].dtype
            if primary_dtype.kind == "U":
                primary = <b2_sort_dtype>B2ND_DTYPE_STRING
            elif primary_dtype.kind == "S":
                primary = <b2_sort_dtype>B2ND_DTYPE_BYTES
            elif primary_dtype.kind in "Mm":
                primary = B2ND_SORT_TIME64
            elif primary_dtype.kind == "f" and primary_dtype.itemsize == 2:
                primary = B2ND_SORT_FLOAT16
            else:
                primary = <b2_sort_dtype>_order_type(primary_dtype.newbyteorder("="))
            if not primary_dtype.isnative:
                primary |= B2ND_SORT_SWAPPED
            handles = np.empty((2, nruns), dtype=np.uintp)
            readers = <b2nd_array_t **>handles.data
            release = _can_release_gil(stored.array.sc) and not array.schunk._has_postfilter
            for i, (values, ids) in enumerate(streams):
                if values.dtype != primary_dtype or ids.dtype != np.dtype("int64"):
                    raise ValueError("Invalid index stream dtypes")
                readers[i], readers[i + nruns] = values.array, ids.array
                release = release and _can_release_gil(values.array.sc) and _can_release_gil(ids.array.sc)
            positions = np.empty(count, dtype=np.int64)
            capacity = positions.nbytes
            if _nogil_enter(release):
                with nogil:
                    rc = b2nd_argsort_indexed(stored.array, readers, readers + nruns, nruns, primary, offsets,
                        types, nkeys, selected, count, <int64_t *>positions.data, capacity, &written, budget)
                _nogil_exit()
            else:
                rc = b2nd_argsort_indexed(stored.array, readers, readers + nruns, nruns, primary, offsets,
                    types, nkeys, selected, count, <int64_t *>positions.data, capacity, &written, budget)
            _check_rc(rc, "Could not merge sorted index runs")
            return positions[:written]
        rowbytes = (1 + nkeys) * sizeof(uint64_t)
        if count and <size_t>stored.array.sc.chunksize > budget:
            return None
        if storage is not None:
            cols = array.shape[array.ndim - 1]
            needed = 24 + dtype.itemsize + (0 if nkeys == 1 and width == dtype.itemsize else width)
            if count and cols > (budget - stored.array.sc.chunksize) // needed and (
                    blosc2.IS_WASM or stored.array.sc.chunksize + 3 * rowbytes + width + 24 > budget):
                return None
            out = blosc2.empty(array.shape, dtype=np.int64, **storage)
            release = (_can_release_gil(stored.array.sc) and _can_release_gil(out.array.sc)
                       and _cctx_can_release_gil(out.array.sc.cctx))
            if _nogil_enter(release):
                with nogil:
                    rc = b2nd_argsort_rows_by(stored.array, offsets, types, nkeys, out.array, budget)
                _nogil_exit()
            else:
                rc = b2nd_argsort_rows_by(stored.array, offsets, types, nkeys, out.array, budget)
            _check_rc(rc, "Could not compute last-axis argsort")
            return out
        if count and count > (budget - stored.array.sc.chunksize) // (16 + width) and (
                blosc2.IS_WASM or
                stored.array.sc.chunksize + 3 * rowbytes + width + 24 > budget):
            return None
        positions = np.empty(count, dtype=np.int64)
        capacity = positions.nbytes
        if _nogil_enter(_can_release_gil(stored.array.sc)):
            with nogil:
                rc = b2nd_argsort_subset(stored.array, offsets, types, nkeys, selected, count,
                                    <int64_t *>positions.data, capacity, budget)
            _nogil_exit()
        else:
            rc = b2nd_argsort_subset(stored.array, offsets, types, nkeys, selected, count,
                                <int64_t *>positions.data, capacity, budget)
        _check_rc(rc, "Native stable argsort failed")
        return positions


def _take_ordered_rows(NDArray array, np.ndarray positions, NDArray dest):
    cdef size_t count = positions.size, batch
    cdef int rc
    if positions.ndim != 1 or positions.dtype != np.int64 or not positions.flags.c_contiguous:
        raise ValueError("Expected contiguous int64 logical positions")
    with HandleLocks([array, dest]):
        if (array.schunk._has_postfilter
                or dest.schunk._has_prefilter or dest.schunk._has_postfilter):
            return False
        check_access_mode(dest.schunk.urlpath, dest.schunk.mode)
        batch = min(65536, max(1, (4 * 1024**2) // array.dtype.itemsize))
        if _nogil_enter(_can_release_gil(array.array.sc) and _cctx_can_release_gil(dest.array.sc.cctx)
                        and _can_release_gil(dest.array.sc)):
            with nogil:
                rc = b2nd_take_rows(array.array, <const int64_t *>positions.data, count, dest.array, batch)
            _nogil_exit()
        else:
            rc = b2nd_take_rows(array.array, <const int64_t *>positions.data, count, dest.array, batch)
        _check_rc(rc, "Could not materialize ordered rows")
        return True


cdef class _TypedFieldSource:
    cdef b2nd_source_t *reader
    cdef object owners
    cdef readonly object dtype, shape



cdef int _typed_field_read_cb(void *context, const size_t *indices, size_t count,
                              void *dst, size_t capacity, me_error *error) noexcept nogil:
    cdef b2nd_source_t *reader = <b2nd_source_t *>context
    if reader.read(reader.context, indices, count, dst, capacity, NULL) < 0:
        if error != NULL:
            strcpy(error.message, "Bound view read failed")
        return -5
    return 0


cdef void _bind_field_source(_TypedFieldSource value, dtype, shape, b2_exec_source *dst) except *:
    if value.dtype != dtype or value.shape != shape:
        raise ValueError("Field binding changed after specialization")
    if value.reader == NULL:
        raise ValueError("Expired typed source")
    dst.read = _typed_field_read_cb
    dst.context = value.reader


def _candidate_segments(mask, size_t chunk, size_t length, size_t items):
    cdef np.ndarray bits = np.ascontiguousarray(mask, dtype=np.bool_)
    cdef int64_t count = b2nd_candidate_segments(<const uint8_t *>bits.data, bits.size, chunk,
                                                length, items, NULL, 0)
    if count < 0:
        raise ValueError("Invalid candidate mask geometry")
    cdef np.ndarray ids = np.empty(count, dtype=np.int64)
    if count and b2nd_candidate_segments(<const uint8_t *>bits.data, bits.size, chunk,
                                         length, items, <int64_t *>ids.data, count) != count:
        raise RuntimeError("Candidate mask changed during selection")
    return ids


def _pack_float16(np.ndarray values):
    cdef np.ndarray result
    cdef size_t count = values.size
    cdef unsigned flags = 0
    cdef int rc
    if values.dtype != np.dtype("f4") or not values.flags.c_contiguous or not values.flags.aligned:
        raise ValueError("Expected a contiguous float32 result")
    result = np.empty((<object>values).shape, dtype=np.float16)
    with nogil:
        rc = b2nd_pack_float16(<const float *>values.data, count, <uint16_t *>result.data, 2 * count, &flags)
    _check_rc(rc, "Could not pack float16 result")
    return result, flags


cdef tuple _bind_source_view(binding, selection, bint raw, roots, b2nd_array_t **array, b2nd_view_t *view):
    cdef NDArray owner
    cdef b2_exec_view resident
    cdef int k, d
    memset(view, 0, sizeof(b2nd_view_t))
    array[0] = NULL
    if type(binding) is np.ndarray:
        dtype, shape = binding.dtype, binding.shape
        roots.append(typed_view_binding(binding, &resident))
        view.base = resident.base
        view.capacity = resident.capacity
        view.offset = resident.offset
        memcpy(view.strides, resident.strides, sizeof(resident.strides))
    else:
        owner = binding.ndarr if type(binding) is blosc2.NDField else binding
        dtype, offset = (owner.dtype, 0) if binding is owner else owner.dtype.fields[binding.field][:2]
        shape = owner.shape
        if selection is not None:
            projected, shape, kept = selection
            if (len(projected) != owner.ndim or len(kept) != owner.ndim
                    or sum(bool(flag) for flag in kept) != len(shape)):
                raise ValueError("Invalid source projection")
        if len(shape) > 16:
            raise ValueError("Too many dimensions for a typed view")
        array[0] = owner.array
        stride = owner.dtype.itemsize
        k = len(shape)
        for d in reversed(range(owner.ndim)):
            if selection is None:
                view.strides[d] = stride
            elif 0 not in shape:
                start, step, length = projected[d]
                offset += stride * start
                if kept[d]:
                    k -= 1
                    view.strides[k] = stride * step if length > 1 else 0
            stride *= owner.shape[d]
        view.offset = offset
    logical = _bind_view_dtype(dtype, raw, view)
    view.ndim = len(shape)
    for d, length in enumerate(shape):
        view.shape[d] = length
    return logical, shape


cdef object _bind_view_dtype(dtype, bint raw, b2nd_view_t *view):
    if dtype.kind in "Mm":
        logical = np.dtype("i8")
    else:
        logical = np.dtype("f4") if dtype.type is np.float16 else dtype.newbyteorder("=")
    if dtype.hasobject:
        raise TypeError("Object values are not fixed-width records")
    if raw:
        view.dtype = B2ND_DTYPE_BYTES
    else:
        view.byte_order = <b2nd_byte_order_t>(0 if dtype.isnative else (1 if dtype.byteorder == "<" else 2))
        view.dtype = _order_type(logical)
    view.itemsize = dtype.itemsize
    return logical


_text_ops = {"eq": B2ND_TEXT_EQ, "ne": B2ND_TEXT_NE, "lt": B2ND_TEXT_LT,
             "gt": B2ND_TEXT_GT, "le": B2ND_TEXT_LE, "ge": B2ND_TEXT_GE,
             "startswith": B2ND_TEXT_STARTSWITH, "endswith": B2ND_TEXT_ENDSWITH,
             "contains": B2ND_TEXT_CONTAINS}


cdef void bind_external_source(value, states, b2nd_source_t *reader) except *:
    cdef int j
    shape = value.reader.shape
    if len(shape) > 16:
        raise ValueError("Source rank limit exceeded")
    state = _TypedSourceState(value.reader, value.dtype, value)
    states.append(state)
    if value.dtype.kind in "SU":
        reader.dtype = B2ND_DTYPE_STRING if value.dtype.kind == "U" else B2ND_DTYPE_BYTES
    else:
        reader.dtype = _order_type(value.dtype.newbyteorder("="))
    reader.itemsize = value.dtype.itemsize
    reader.ndim = len(shape)
    for j in range(len(shape)):
        reader.shape[j] = shape[j]
    reader.read = _selection_read
    reader.context = <void *>state


cdef int bind_text_source(predicate, selection, roots, states, size_t budget, b2nd_source_t *reader) except *:
    from .storage_readers import ReaderState
    cdef b2nd_view_t views[2]
    cdef b2nd_array_t *arrays[2]
    cdef b2nd_source_t external[2]
    cdef int i
    memset(views, 0, sizeof(views))
    memset(arrays, 0, sizeof(arrays))
    memset(external, 0, sizeof(external))
    operands, projections = predicate.bind(selection)
    for i in range(2):
        value = operands[i]
        if type(value) is ReaderState:
            bind_external_source(value, states, &external[i])
            continue
        dtype, _ = _bind_source_view(value, projections.get(i), True, roots, &arrays[i], &views[i])
        if dtype.kind == "U":
            views[i].dtype = B2ND_DTYPE_STRING
    return b2nd_bind_text(views, arrays, external, _text_ops[predicate.op], budget, reader)


cdef object _source_norm(b2nd_source_t *src, tuple axes, order):
    cdef int8_t dims[2]
    cdef b2nd_norm_kind_t kind = B2ND_NORM_POWER
    cdef size_t n = len(axes)
    cdef int j, rc
    cdef double p = 2.
    cdef np.ndarray result
    if n > 2:
        raise ValueError("Incorrect number of dimensions to norm")
    if order is None or order in ("f", "fro"):
        kind = B2ND_NORM_FROBENIUS
    elif order == "nuc":
        kind = B2ND_NORM_NUCLEAR
    else:
        p = order
    for j in range(n):
        dims[j] = axes[j]
    shape = tuple(src.shape[j] for j in range(src.ndim) if j not in axes) if n else ()
    result = np.empty(shape, dtype=np.float64)
    with nogil:
        rc = b2nd_norm(src, dims, n, kind, p, 64 << 20, <double *>result.data, result.size)
    if rc == -5:
        raise np.linalg.LinAlgError("SVD did not converge")
    if rc in (-2, -6):
        raise MemoryError("Insufficient workspace for matrix norm")
    if rc == -1:
        raise ValueError("Invalid norm order or empty reduction")
    _check_rc(rc, "Could not compute the column norm")
    return result


cdef tuple _execute_extended(extended, sources, states, output):
    cdef b2_exec_node native[1024]
    cdef b2nd_exec_node_t *nodes = NULL
    cdef b2nd_source_t src[128]
    cdef b2nd_exec_dtype_t target = B2ND_DTYPE_BYTES
    cdef b2nd_array_t *compact = NULL
    cdef b2nd_source_t *projection = NULL
    cdef b2nd_source_t raw
    cdef void *dst = NULL
    cdef unsigned flags = 0
    cdef np.ndarray seed
    cdef const void *initial = NULL
    cdef int i, rc, count, ninputs
    cdef size_t size = 0
    records, names, first, key = extended
    count, ninputs = len(records), len(names)
    if ninputs > 128:
        raise ValueError("Too many extended inputs")
    if type(output) is blosc2.NDArray:
        compact = (<NDArray>output).array
        if key is not None:
            source = sources[key]
            if type(source) is _TypedFieldSource:
                projection = (<_TypedFieldSource>source).reader
            else:
                bind_external_source(source, states, &raw)
                projection = &raw
    else:
        if type(output) is not np.ndarray or not output.flags.c_contiguous or not output.flags.writeable:
            raise ValueError("Invalid extended execution output")
        target = _order_type(output.dtype.newbyteorder("="))
        if not output.dtype.isnative:
            target = <b2nd_exec_dtype_t>(<int>target | <int>B2ND_SORT_SWAPPED)
        dst = (<np.ndarray>output).data
        size = np.PyArray_NBYTES(<np.ndarray>output)
    if first is not None:
        seed = np.asarray(first, dtype=output.dtype)
        if seed.ndim:
            raise ValueError("initial must be a scalar")
        initial = seed.data
    _bind_exec_nodes(records, native)
    for i, name in enumerate(names):
        source = sources[name]
        if type(source) is _TypedFieldSource:
            src[i] = (<_TypedFieldSource>source).reader[0]
        else:
            bind_external_source(source, states, &src[i])
        src[i].dtype = _order_type(source.dtype.newbyteorder("="))
        if not source.dtype.isnative:
            src[i].dtype = <b2nd_exec_dtype_t>(<int>src[i].dtype | <int>B2ND_SORT_SWAPPED)
    _check_rc(b2_exec_nodes(native, count, &nodes), "Invalid extended graph")
    try:
        with nogil:
            if compact != NULL:
                rc = b2nd_select_extended(nodes, count, src, ninputs, projection, compact, &flags)
            else:
                rc = b2nd_eval_extended(nodes, count, src, ninputs, target, initial, dst, size, &flags)
    finally:
        free(nodes)
    if rc == -2:
        raise TypeError("Unsupported extended precision operation")
    if rc == -5:
        raise ValueError("Empty extended precision reduction group")
    _check_rc(rc, "Could not evaluate extended precision expression")
    return output, {"fp_flags": flags, "cast_flags": 0, "input_materialization_bytes": 0, "tasks": 1}


def _execute_selected_schedule(schedule, owners, selections, out=None, row_ids=None, norm=None,
                               extended=None, source_shape=None, menudet=None, source_options=None):
    from blosc2.native_graph import TextPredicate
    from blosc2.menudet_lazy import MenudetLazyArray
    cdef _TypedFieldSource source
    cdef b2nd_view_t views[128]
    cdef b2nd_source_t readers[128]
    cdef b2nd_array_t *stored[128]
    cdef size_t decodes[128]
    cdef int rc, k, i = 0
    cdef _TypedSourceState state
    cdef np.ndarray ids
    states = []
    raw = extended is not None or menudet is not None
    single = norm is not None or source_shape is not None
    if single and len(owners) != 1:
        raise ValueError("Expected a single column source")
    if row_ids is not None:
        ids = np.ascontiguousarray(row_ids, dtype=np.int64)
        if ids.ndim != 1:
            raise ValueError("A row selection requires a vector")
    if len(owners) > 128:
        return None
    memset(stored, 0, sizeof(stored))
    memset(views, 0, sizeof(views))
    sources, bound, roots = {}, [], []
    arrays = {name: value.ndarr if type(value) is blosc2.NDField else value
              for name, value in owners.items() if type(value) in (blosc2.NDField, blosc2.NDArray)}
    text = {key: value for key, value in owners.items() if type(value) is TextPredicate}
    text_arrays = [v for pred in text.values() for v in pred.stored]
    generated = {key: value for key, value in owners.items() if type(value) is MenudetLazyArray}
    nested = [v for gen in generated.values() for v in gen.inputs.values() if type(v) is blosc2.NDArray]
    with HandleLocks((*arrays.values(), *text_arrays, *nested, out)):
        if any(v is out or v.schunk._has_postfilter or _reads_need_python((<NDArray>v).array.sc)
               for v in (*text_arrays, *nested)):
            return None
        for name, binding in owners.items():
            if name not in arrays and not (type(binding) is np.ndarray and
                                           (single or raw or row_ids is not None or binding.dtype.type is np.float16
                                            or not binding.dtype.isnative)):
                sources[name] = binding
                continue
            if name in arrays and (arrays[name].schunk._has_postfilter
                                   or _reads_need_python((<NDArray>arrays[name]).array.sc)):
                return None
            source = _TypedFieldSource()
            source.dtype, source.shape = _bind_source_view(binding, selections.get(name), raw, roots,
                                                            &stored[i], &views[i])
            if raw:
                source.dtype = binding.dtype
            sources[name] = source
            bound.append(name)
            i += 1
        if not _nogil_enter(True):
            return None
        try:
            compact = sum(v.schunk.chunksize for v in (*arrays.values(), *text_arrays)) > 64 * 1024**2
            budget = 64 * 1024**2 - sum(v.cache_bytes(compact) for v in text.values())
            if budget < 0:
                return None
            if i:
                rc = b2nd_bind_views(views, stored, i, budget, readers)
                if rc == -2:
                    return None
                _check_rc(rc, "Invalid selected source view")
            try:
                if single or row_ids is not None or menudet is not None:
                    if i < len(owners):
                        from .storage_readers import ReaderState
                        for name, binding in owners.items():
                            if name in bound:
                                continue
                            if type(binding) is not ReaderState:
                                return None
                            bind_external_source(binding, states, &readers[i])
                            i += 1
                            source = _TypedFieldSource()
                            source.dtype = binding.dtype
                            source.shape = binding.reader.shape
                            sources[name] = source
                            bound.append(name)
                    for k, name in enumerate(bound):
                        source = sources[name]
                        if row_ids is not None:
                            _check_rc(b2nd_project_rows(&readers[k], <const int64_t *>ids.data, ids.size),
                                      "Invalid row selection")
                            source.shape = (ids.size, *source.shape[1:])
                        if menudet is not None:
                            if not source.shape or source.shape[0] != menudet[1]:
                                raise ValueError("Menudet row operands disagree on batch length")
                            # Align trailing dimensions within each row, keeping the batch axis fixed.
                            pad = len(menudet[2]) + 1 - len(source.shape)
                            source.shape = (source.shape[0], *((1,) * pad), *source.shape[1:])
                    if source_shape is not None and source.shape != source_shape:
                        from math import prod
                        if (len(source_shape) > 16 or any(v < 0 for v in source_shape)
                                or prod(source_shape) != prod(source.shape)):
                            raise ValueError("Invalid selected source shape")
                        # The reader receives flat C-order positions, even for strided inputs.
                        source.shape = source_shape
                        readers[0].ndim = len(source_shape)
                        for k, size in enumerate(source_shape):
                            readers[0].shape[k] = size
                    if norm is not None:
                        return _source_norm(readers, norm[0], norm[1])
                for name, predicate in text.items():
                    rc = bind_text_source(predicate, selections.get(name), roots, states,
                                          predicate.cache_bytes(compact), &readers[i])
                    if rc == -2:
                        return None
                    _check_rc(rc, "Invalid fixed-width text predicate")
                    i += 1
                    source = _TypedFieldSource()
                    source.dtype = predicate.dtype
                    source.shape = tuple(readers[i-1].shape[k] for k in range(readers[i-1].ndim))
                    sources[name] = source
                    bound.append(name)
                for name, gen in generated.items():
                    source = _TypedFieldSource()
                    source.reader = &readers[i]
                    if not gen._bind_partition_source(selections.get(name), source):
                        return None
                    i += 1
                    if name in selections:
                        source.shape = selections[name][1]
                    sources[name] = source
                    bound.append(name)
                for k, name in enumerate(bound):
                    (<_TypedFieldSource>sources[name]).reader = &readers[k]
                if menudet is not None:
                    handle, count, shape = menudet
                    values, report = handle.evaluate_partitions(
                        sources, (count, *shape), (1, *shape), _independent_rows=True)
                elif extended is not None:
                    values, report = _execute_extended(extended, sources, states, out)
                else:
                    values, report = schedule.execute_sources(sources, out=out, **(source_options or {}))
            finally:
                b2nd_release_views(readers, i, decodes)
                for name in bound:
                    (<_TypedFieldSource>sources[name]).reader = NULL
                for state in states:
                    if state.error is not None:
                        raise state.error
            report["source_chunk_decodes"] = {name: decodes[k] for k, name in enumerate(bound)
                                              if name in arrays or name in text}
            if report.get("stages", 1) > 1:
                # The staged executor sees these bound readers as callbacks.
                report["decodes"] = sum(report["source_chunk_decodes"].values())
            if generated:
                report["source_block_decodes"] = {name: decodes[k] for k, name in enumerate(bound)
                                                  if name in generated}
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


cdef b2nd_exec_status_t _selection_read(void *context, const size_t *indices, size_t count,
                                       void *dst, size_t capacity, b2nd_exec_error_t *error) noexcept nogil:
    if _typed_source_read_cb(context, indices, count, dst, capacity, NULL):
        return B2ND_EXEC_ERR_SOURCE
    return B2ND_EXEC_SUCCESS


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


cdef void _bind_exec_nodes(nodes, b2_exec_node *native) except *:
    cdef int i, j, count = len(nodes)
    cdef bytes scalar, initial_scalar
    if not 0 < count <= 1024:
        raise ValueError("Typed node limit exceeded")
    memset(native, 0, count * sizeof(b2_exec_node))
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
            "binary16_scan",
            "array_statistics",
        } or type(node.get("include_initial", False)) is not bool
          or type(node.get("binary16_scan", False)) is not bool
          or type(node.get("array_statistics", False)) is not bool):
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
        native[i].binary16_scan = node.get("binary16_scan", False)
        native[i].array_statistics = node.get("array_statistics", False)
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
        cdef int rc
        self._plan = NULL
        self._staged = staged
        if nodes is None:
            return
        count = len(nodes)
        memset(&error, 0, sizeof(error))
        _bind_exec_nodes(nodes, native)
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
        if (not self._staged and self._info.reducer in (2, 13) and count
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
            if b2nd_exec_complex_reductions_api() >= 7:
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

    def select(self, sources, selections, values, NDArray dest, bint positions, np.ndarray matched=None,
               segments=None):
        from blosc2.native_graph import TextPredicate
        from .storage_readers import ReaderState
        cdef b2nd_source_t readers[128]
        cdef size_t needed
        cdef int rc, i, j
        cdef _TypedSourceState state
        states = []
        cdef b2_exec_storage_report report
        cdef NDArray source
        cdef b2nd_array_t *arrays[129]
        cdef b2nd_view_t views[129]
        cdef size_t ninputs = len(sources)
        if not 1 <= ninputs <= 128 or ninputs != self._info.ninputs:
            return False
        cdef int64_t *coords = NULL
        cdef size_t capacity = 0, budget = 64 * 1024**2
        cdef b2nd_segments_t selected
        cdef const b2nd_segments_t *subset = NULL
        cdef np.ndarray ids
        if segments is not None:
            ids, selected.length, selected.items = segments
            if ids is None or ids.ndim != 1 or ids.dtype != np.int64 or not ids.flags.c_contiguous or not ids.flags.aligned:
                raise ValueError("Invalid candidate segment IDs")
            selected.ids = <const int64_t *>ids.data
            selected.count = ids.size
            subset = &selected
        if matched is not None:
            if (matched.ndim != 1 or matched.dtype != np.int64 or not matched.flags.c_contiguous
                    or not matched.flags.writeable or matched.nbytes >= budget):
                raise ValueError("Invalid cache coordinate buffer")
            coords = <int64_t *>matched.data
            capacity = matched.size
            budget -= matched.nbytes
        cdef bint release
        roots = []
        bindings = list(sources.items())
        if not positions:
            bindings.append((None, values))
        owners = [x.ndarr if type(x) is blosc2.NDField else x for _, x in bindings]
        text_arrays = [v for x in owners if type(x) is TextPredicate for v in x.stored]
        memset(readers, 0, sizeof(readers))
        memset(arrays, 0, sizeof(arrays))
        with HandleLocks([*owners, *text_arrays, dest]):
            if any(v is dest or v.schunk._has_postfilter or _reads_need_python((<NDArray>v).array.sc)
                   for v in text_arrays):
                return False
            release = _can_release_gil(dest.array.sc) and _cctx_can_release_gil(dest.array.sc.cctx)
            try:
                for i, (name, value) in enumerate(bindings):
                    if name is not None and type(value) is ReaderState:
                        bind_external_source(value, states, &readers[i])
                        continue
                    if name is not None and type(value) is TextPredicate:
                        needed = value.cache_bytes(segments is not None)
                        if needed > budget:
                            return False
                        budget -= needed
                        rc = bind_text_source(value, selections.get(name), roots, states, needed, &readers[i])
                        _check_rc(rc, "Invalid fixed-width text predicate")
                        continue
                    if type(value) is not np.ndarray:
                        source = owners[i]
                        if source.schunk._has_postfilter:
                            return False
                        release = release and _can_release_gil(source.array.sc)
                    _bind_source_view(value, selections.get(name), name is None, roots, &arrays[i], &views[i])
                if _nogil_enter(release):
                    with nogil:
                        rc = b2_select_views(self._schedule, arrays, views, readers, ninputs, subset, positions,
                                             dest.array, coords, capacity, budget, &report)
                    _nogil_exit()
                else:
                    rc = b2_select_views(self._schedule, arrays, views, readers, ninputs, subset, positions,
                                         dest.array, coords, capacity, budget, &report)
            finally:
                b2nd_release_views(readers, ninputs, NULL)
            for state in states:
                if state.error is not None:
                    raise state.error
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
                       size_t max_gather_bytes=67108864, candidate_blocks=None, bint prune_chunks=False):
        """Native compressed/mixed binding; never materializes a compressed operand."""
        cdef const uint8_t *bitmap = NULL
        cdef size_t nblocks = 0
        cdef np.ndarray candidates
        if candidate_blocks is not None:
            if not isinstance(out, NDArray) or out.ndim != 1:
                raise ValueError("Block masks require a one-dimensional compressed destination")
            candidates = np.ascontiguousarray(candidate_blocks, dtype=np.uint8)
            if candidates.ndim != 1:
                raise ValueError("Expected a one-dimensional block mask")
            bitmap = <const uint8_t *>candidates.data
            nblocks = candidates.size
        elif prune_chunks:
            raise ValueError("Pruning requires a block mask")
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
                if _nogil_enter(True):
                    with nogil:
                        rc = b2_exec_execute_to_array(
                            self._schedule, arrays, views if has_views else NULL, count,
                            <void *>(<NDArray>out).array, raise_mask, max_decode_bytes, max_gather_bytes,
                            workers, has_budget, budget, bitmap, nblocks, prune_chunks, &report, &error)
                    _nogil_exit()
                else:
                    rc = b2_exec_execute_to_array(
                        self._schedule, arrays, views if has_views else NULL, count,
                        <void *>(<NDArray>out).array, raise_mask, max_decode_bytes, max_gather_bytes,
                        workers, has_budget, budget, bitmap, nblocks, prune_chunks, &report, &error)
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
                if _nogil_enter(True):
                    with nogil:
                        rc = b2_exec_execute_arrays(
                            self._schedule, arrays, views if has_views else NULL, count,
                            &output_view, raise_mask,
                            max_decode_bytes, max_gather_bytes, workers, has_budget, budget, &report, &error)
                    _nogil_exit()
                else:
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
            "empty_statistic": bool(report.execution.empty_statistic), "invalid_dof": bool(report.execution.invalid_dof),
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
        cdef b2nd_array_t *out_array = NULL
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
                _bind_field_source(value, exp_dtype, exp_shape, &sources[i])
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
        elif isinstance(out, NDArray):
            count_output = out.dtype.kind in "Mm" and out.dtype.isnative and out_dtype == np.dtype("i8")
            if out.shape != out_shape or (out.dtype != out_dtype and not count_output):
                raise ValueError("Typed array output dtype/shape mismatch")
            check_access_mode(out.schunk.urlpath, out.schunk.mode)
            if any(value is out for value in values):
                raise ValueError("Typed source overlaps its compressed destination")
            result = out
        else:
            if out is None:
                output = np.empty(out_shape, dtype=out_dtype)
            else:
                if type(out) is not np.ndarray or out.shape != out_shape or out.dtype != out_dtype:
                    raise ValueError("Typed source output dtype/shape mismatch")
                output = out
            owner = typed_output_view_binding(output, &output_view)
            result = output
        with HandleLocks((*values, out)):
            if isinstance(out, NDArray):
                out_array = (<NDArray>out).array
            with nogil:
                if use_sink:
                    rc = b2_exec_execute_sources(
                        self._schedule, sources, views if has_views else NULL, count,
                        NULL, 0, &c_sink, raise_mask, max_gather_bytes, max_output_bytes,
                        &report, &error)
                else:
                    rc = b2_exec_execute_sources_into(
                        self._schedule, sources, views if has_views else NULL, count,
                        &output_view, out_array, raise_mask, max_gather_bytes, max_output_bytes, &report, &error)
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
            "route": "c-blosc2-typed-source-sink" if out_array else "c-blosc2-typed-sources",
            "tiles": report.execution.tiles,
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
            "empty_statistic": bool(report.execution.empty_statistic), "invalid_dof": bool(report.execution.invalid_dof),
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
        if _nogil_enter(True):
            with nogil:
                if use_alias:
                    rc = b2_exec_execute_alias(
                        self._schedule, views, count, &out_view, staging_budget, raise_mask,
                        max_gather_bytes, workers, has_budget, budget, &report, &error)
                else:
                    rc = b2_exec_execute_into(
                        self._schedule, views, count, &out_view, raise_mask,
                        max_gather_bytes, workers, has_budget, budget, &report, &error)
            _nogil_exit()
        else:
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
                        "empty_statistic": bool(report.empty_statistic), "invalid_dof": bool(report.invalid_dof),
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
        if any(type(value) is not np.ndarray for value in inputs):
            raise TypeError("Staged resident execution requires explicit NumPy buffers")
        return self.execute_sources(inputs, raise_mask, out=out, workers=workers,
                                     max_worker_scratch=max_worker_scratch, max_gather_bytes=max_gather_bytes)

    def admit_array_output(self, inputs, NDArray out):
        # A staged schedule is a different native handle with a resident final sink.
        return False

    def execute_arrays(self, inputs, unsigned raise_mask=0, *, out=None, size_t workers=1, **budgets):
        if isinstance(out, NDArray):
            raise NotImplementedError("Staged execution requires resident output")
        return self.execute_sources(inputs, raise_mask, out=out, workers=workers, **budgets)

    def execute_alias(self, *args, **kwargs):
        raise NotImplementedError("Aliased staged output is not admitted")

    def execute_sources(self, inputs, unsigned raise_mask=0, *, out=None, sink=None,
                        size_t workers=1, size_t max_gather_bytes=67108864,
                        size_t max_decode_bytes=67108864, max_worker_scratch=None):
        from .storage_readers import ReaderState

        cdef const void *arrays[128]
        cdef b2_exec_source sources[128]
        cdef b2_exec_view views[128]
        cdef b2_exec_output_view out_view
        cdef b2_st_report report
        cdef me_error error
        cdef np.ndarray value, output
        cdef _TypedSourceState cb_state
        cdef size_t n = len(inputs), i, j
        cdef int rc
        cdef size_t budget = 0
        cdef int has_budget = max_worker_scratch is not None
        if has_budget:
            if type(max_worker_scratch) is not int or max_worker_scratch < 0:
                raise ValueError("max_worker_scratch must be a non-negative integer")
            budget = max_worker_scratch
        if sink is not None or isinstance(out, NDArray):
            raise NotImplementedError("Staged execution requires resident output")
        if not self._schedule or n != self._info.ninputs or n > 128:
            raise ValueError("Invalid staged execution bindings")
        memset(arrays, 0, sizeof(arrays))
        memset(sources, 0, sizeof(sources))
        memset(views, 0, sizeof(views))
        memset(&error, 0, sizeof(error))
        memset(&report, 0, sizeof(report))
        values = tuple(inputs)
        owners, callbacks = [], []
        stored = []
        for i, obj in enumerate(values):
            dtype, shape = self._metadata[i]
            if isinstance(obj, NDArray):
                stored.append(i)
            elif type(obj) is np.ndarray:
                if obj.dtype.newbyteorder("=") != dtype or tuple(obj.shape) != shape:
                    raise ValueError("Staged input dtype/shape mismatch")
                value = obj
                owners.append(typed_view_binding(value, &views[i]))
            elif type(obj) is _TypedFieldSource:
                _bind_field_source(obj, dtype, shape, &sources[i])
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
        with HandleLocks(values[i] for i in stored):
            for i in stored:
                obj = values[i]
                if obj.schunk._has_postfilter or _reads_need_python((<NDArray>obj).array.sc):
                    raise NotImplementedError("Stored stages require a native reader")
                arrays[i] = <const void *>(<NDArray>obj).array
            if _nogil_enter(not callbacks):
                with nogil:
                    rc = b2_st_execute_into(self._schedule, arrays, sources, views, n, &out_view,
                                            raise_mask, max_decode_bytes, max_gather_bytes, workers,
                                            has_budget, budget, &report, &error)
                _nogil_exit()
            else:
                rc = b2_st_execute_into(self._schedule, arrays, sources, views, n, &out_view,
                                        raise_mask, max_decode_bytes, max_gather_bytes, workers,
                                        has_budget, budget, &report, &error)
        for cb_state in callbacks:
            if cb_state.error is not None:
                raise cb_state.error
        if rc:
            exception = _typed_exec_error(
                rc, (<bytes>error.message).decode("utf-8", "replace"),
                report.total.execution.fp.flags, report.total.execution.fp.supported, 0, 0)
            if report.failed_stage < self._stage_count:
                exception.stage = report.failed_stage
            if report.failed_node != <uint32_t>-1:
                exception.node = report.failed_node
            raise exception
        stage_reports = []
        for i in range(report.entered_stages):
            stage_reports.append({
                "stage": i, "node": self.stage_info(i)["node"],
                "complex_map_ops": report.stages[i].execution.complex_map_ops,
                "complex_map_flags": report.stages[i].execution.complex_map_flags,
                "tiles": report.stages[i].execution.tiles,
                "map_calls": report.stages[i].execution.map_calls,
                "direct_tiles": report.stages[i].execution.direct_tiles,
                "jit_calls": report.stages[i].execution.jit_calls,
                "interpreter_calls": report.stages[i].execution.interpreter_calls,
                "read_calls": report.stages[i].read_calls,
                "read_items": report.stages[i].read_items,
                "max_read_items": report.stages[i].max_read_items,
                "gathered_bytes": report.stages[i].execution.gathered_bytes,
                "temporary_bytes": report.stages[i].execution.mapped_bytes,
                "fp_flags": report.stages[i].execution.fp.flags,
                "fp_supported": bool(report.stages[i].execution.fp.supported),
            })
        jit_stages = sum(r["jit_calls"] > 0 for r in stage_reports)
        return output, {
            "route": "c-blosc2-typed-staged", "stages": self._stage_count,
            "entered_stages": report.entered_stages, "stage_reports": tuple(stage_reports),
            "empty_statistic": bool(report.total.execution.empty_statistic),
            "invalid_dof": bool(report.total.execution.invalid_dof),
            "mean_divide_flags": report.total.execution.mean_divide_flags,
            "cast_flags": report.total.execution.cast_flags,
            "scan_arithmetic_flags": report.total.execution.scan_arithmetic_flags,
            "intermediate_bytes": report.intermediate_bytes,
            "live_intermediate_bytes": report.live_intermediate_bytes,
            "fp_flags": report.total.execution.fp.flags, "fp_supported": bool(report.total.execution.fp.supported),
            "has_jit": bool(jit_stages), "jit_stages": jit_stages,
            "interpreter_stages": report.entered_stages - jit_stages,
            "jit_calls": sum(r["jit_calls"] for r in stage_reports),
            "interpreter_calls": sum(r["interpreter_calls"] for r in stage_reports),
            "map_calls": sum(r["map_calls"] for r in stage_reports),
            "direct_tiles": sum(r["direct_tiles"] for r in stage_reports),
            "evaluated_tiles": sum(r["map_calls"] for r in stage_reports),
            "tiles": sum(r["tiles"] for r in stage_reports),
            "gathered_bytes": sum(r["gathered_bytes"] for r in stage_reports),
            "input_materialization_bytes": 0, "tasks": report.total.execution.tasks or 1,
            "worker_bytes": report.total.execution.worker_bytes,
            "maximum_reader_items": max((r["max_read_items"] for r in stage_reports), default=0),
            "decode_bytes": report.total.decode_bytes, "decodes": report.total.decodes,
            "decoded_bytes": report.total.decoded_bytes, "read_spans": report.total.read_spans,
        }
