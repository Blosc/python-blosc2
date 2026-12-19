"""Prefix operations bind one domain to C; numerical matrices belong in C-Blosc2."""

import numpy as np
import pytest

import blosc2
from conftest import admitted_tasks

pytestmark = pytest.mark.skipif(
    (np.lib.NumpyVersion(np.__version__) < "2.0.0"),
    reason="requires automatic native scans with NumPy 2 promotion",
)


def test_scan_rejects_reopened_output_before_writing(tmp_path):
    path = tmp_path / "input.b2nd"
    values = np.arange(60, dtype=np.int64).reshape(10, 6)
    source = blosc2.asarray(values, urlpath=str(path), chunks=(3, 4), blocks=(2, 2))
    out = blosc2.open(str(path), mode="a")
    with pytest.raises(ValueError, match="separate handle"):
        source.cumulative_sum(axis=0, out=out)
    with pytest.raises(ValueError, match="separate handle"):
        blosc2.lazyexpr("cumsum(x, axis=0)", {"x": source}).compute(out=out)
    np.testing.assert_array_equal(blosc2.open(str(path), mode="r")[:], values)


@pytest.mark.parametrize("stored", [False, True])
@pytest.mark.parametrize("operation", ["cumulative_sum", "cumulative_prod"])
def test_scan_one_request_and_strided_destination(monkeypatch, stored, operation):
    import blosc2.native_graph as native

    values = (np.arange(14, dtype=np.int16).reshape(2, 7) % 3)[:, ::-1]
    source = blosc2.asarray(values, chunks=(1, 4), blocks=(1, 3)) if stored else values
    expr = blosc2.lazyexpr("x + 1", {"x": source})
    storage = np.full((2, 16), -999, dtype=np.cumsum(values + 1).dtype)
    output = storage[:, ::-2]
    calls = []
    execute = native.compute_native_graph

    def checked(*args, **kwargs):
        calls.append(kwargs["out"])
        return execute(*args, **kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail("Scan entered a Python numerical evaluator")

    monkeypatch.setattr(native, "compute_native_graph", checked)
    monkeypatch.setattr(blosc2.LazyExpr, "_compute_expr", forbidden)
    result = getattr(expr, operation)(axis=1, include_initial=True, out=output)
    reference = np.cumsum if operation == "cumulative_sum" else np.cumprod
    prefix = reference(values + 1, axis=1)
    initial = np.full((2, 1), 0 if operation == "cumulative_sum" else 1, dtype=prefix.dtype)
    assert result is output
    assert calls == [output]
    np.testing.assert_array_equal(result, np.concatenate((initial, prefix), axis=1))
    np.testing.assert_array_equal(storage[:, ::2], -999)
    assert expr._native_execution_report["input_materialization_bytes"] == 0
    assert expr._native_execution_report["tasks"] == 1


@pytest.mark.skipif(blosc2.IS_WASM, reason="parallel scan groups require host threads")
def test_scan_independent_groups_use_c_workers():
    values = np.arange(2 * 131_072, dtype=np.int32).reshape(2, -1) % 5
    expr = blosc2.lazyexpr("x + x", {"x": values})
    previous = blosc2.set_nthreads(2)
    try:
        result = expr.cumulative_sum(axis=1)
    finally:
        blosc2.set_nthreads(previous)
    np.testing.assert_array_equal(result, np.cumsum(values + values, axis=1))
    assert expr._native_execution_report["tasks"] == admitted_tasks(2)


def test_scan_explicit_dtype_and_rebinding():
    values = np.arange(6, dtype=np.int16).reshape(2, 3)
    expr = blosc2.lazyexpr("x + x", {"x": blosc2.asarray(values)})
    result = expr.cumulative_sum(axis=1, dtype="float32")
    assert result.dtype == np.dtype("float32")
    np.testing.assert_array_equal(result, np.cumsum(values + values, axis=1, dtype="float32"))
    expr.operands["o0"][:] = values + 3
    changed = expr.cumulative_sum(axis=1, dtype="float32")
    np.testing.assert_array_equal(changed, np.cumsum(2 * (values + 3), axis=1, dtype="float32"))


@pytest.mark.parametrize("stored", [False, True])
@pytest.mark.parametrize("include_initial", [False, True])
def test_scan_empty_domain(stored, include_initial, monkeypatch):
    values = np.empty(0, dtype=np.int32)
    source = blosc2.asarray(values) if stored else values
    expr = blosc2.lazyexpr("x", {"x": source})

    def forbidden(*args, **kwargs):
        pytest.fail("Empty scan entered a Python numerical evaluator")

    monkeypatch.setattr(blosc2.LazyExpr, "_compute_expr", forbidden)
    result = expr.cumulative_sum(include_initial=include_initial)
    expected_dtype = np.cumsum(values).dtype
    np.testing.assert_array_equal(result, np.zeros(int(include_initial), dtype=expected_dtype))
    assert result.dtype == expected_dtype
    assert expr._native_execution_report["input_materialization_bytes"] == 0


def test_scan_failure_is_not_replayed(monkeypatch):
    values = np.arange(17, dtype=np.int32)
    expr = blosc2.lazyexpr("x + 1", {"x": blosc2.asarray(values)})
    output = np.empty(17, dtype=np.cumsum(values + 1).dtype)
    calls = []

    def failure(schedule, inputs, **kwargs):
        calls.append(True)
        kwargs["out"][:] = -77
        raise RuntimeError("Injected native scan failure")

    monkeypatch.setattr("blosc2.typed_graph.TypedGraphSchedule.execute_arrays", failure)
    with pytest.raises(RuntimeError, match="Injected native scan"):
        expr.cumulative_sum(out=output)
    assert calls == [True]
    np.testing.assert_array_equal(output, -77)


@pytest.mark.skipif(blosc2.IS_WASM, reason="requires native floating exception reporting")
def test_scan_floating_error_policy():
    expr = blosc2.lazyexpr("x", {"x": np.array([1e308, 1e308])})
    with np.errstate(over="raise"), pytest.raises(FloatingPointError, match="overflow"):
        expr.cumulative_sum()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("product", [False, True])
def test_direct_scan_matches_numpy_floating_diagnostics(dtype, product):
    import warnings

    limit = np.finfo(dtype)
    values = np.array(
        [
            [limit.max, 2 if product else limit.max],
            [limit.tiny, limit.tiny],
            [np.inf, 0 if product else -np.inf],
        ],
        dtype=dtype,
    )
    expr = blosc2.lazyexpr("x", {"x": blosc2.asarray(values, chunks=(2, 1), blocks=(1, 1))})
    reference = np.cumprod if product else np.cumsum
    evaluate = expr.cumulative_prod if product else expr.cumulative_sum
    with np.errstate(all="warn"), warnings.catch_warnings(record=True) as expected_warnings:
        warnings.simplefilter("always")
        expected = reference(values, axis=1)
    with np.errstate(all="warn"), warnings.catch_warnings(record=True) as actual_warnings:
        warnings.simplefilter("always")
        actual = evaluate(axis=1)
    np.testing.assert_array_equal(actual, expected)
    assert [str(w.message).split(" encountered")[0] for w in actual_warnings] == [
        str(w.message).split(" encountered")[0] for w in expected_warnings
    ]
    if not expected_warnings or not blosc2.IS_WASM:
        assert expr._native_execution_report["route"] == "c-blosc2-typed-storage"


def test_scan_inplace_uses_bounded_tiles():
    values = np.arange(30, dtype=np.int64).reshape(3, 10)[:, ::-1]
    expected = np.cumsum(values + values, axis=1)
    expr = blosc2.lazyexpr("x + x", {"x": values})
    assert expr.cumulative_sum(axis=1, out=values) is values
    np.testing.assert_array_equal(values, expected)
    assert expr._native_execution_report["staging_bytes"] == 0


@pytest.mark.parametrize("name", ["cumsum", "cumprod"])
def test_numpy_scan_dispatch_flattens_without_materializing(monkeypatch, name):
    import blosc2.native_graph as native

    values = np.arange(6, dtype=np.int16).reshape(2, 3) % 2 + 1
    source = blosc2.asarray(values, chunks=(1, 2), blocks=(1, 1))
    calls = []
    execute = native.compute_native_graph

    def checked(*args, **kwargs):
        calls.append(True)
        return execute(*args, **kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail("NumPy scan materialized its compressed input")

    monkeypatch.setattr(native, "compute_native_graph", checked)
    monkeypatch.setattr(blosc2.NDArray, "__getitem__", forbidden)
    result = getattr(np, name)(source)
    np.testing.assert_array_equal(result, getattr(np, name)(values))
    assert calls == [True]


@pytest.mark.parametrize(
    "text", ["cumsum(x)", "x.cumsum()", "np.cumprod(x, axis=1)", "cumulative_sum(x, axis=1)"]
)
def test_scan_expression_aliases_submit_one_request(monkeypatch, text):
    import blosc2.native_graph as native

    values = np.arange(6, dtype=np.int16).reshape(2, 3) % 2 + 1
    source = blosc2.asarray(values, chunks=(1, 2), blocks=(1, 1))
    calls = []
    execute = native.compute_native_graph

    def checked(*args, **kwargs):
        calls.append(True)
        return execute(*args, **kwargs)

    monkeypatch.setattr(native, "compute_native_graph", checked)

    def forbidden(*args, **kwargs):
        pytest.fail("Scan expression entered a Python numerical evaluator")

    monkeypatch.setattr(blosc2.LazyExpr, "_compute_expr", forbidden)
    expr = blosc2.lazyexpr(text, {"x": source})
    assert calls == []
    result = expr[:]
    reference = (
        np.cumprod(values, axis=1)
        if "cumprod" in text
        else np.cumsum(values, axis=1 if "axis" in text else None)
    )
    np.testing.assert_array_equal(result, reference)
    assert calls == [True]


def test_scan_expression_indexes_result_after_one_native_request(monkeypatch):
    values = np.arange(12, dtype=np.int16).reshape(3, 4)
    expr = blosc2.lazyexpr("cumsum(x)", {"x": blosc2.asarray(values)})

    def forbidden(*args, **kwargs):
        pytest.fail("Scan result indexing entered a Python numerical evaluator")

    monkeypatch.setattr(blosc2.LazyExpr, "_compute_expr", forbidden)
    np.testing.assert_array_equal(expr[2:9:2], np.cumsum(values)[2:9:2])
    assert expr[3] == np.cumsum(values)[3]
    with pytest.raises(IndexError):
        expr[:, :]


@pytest.mark.parametrize("stored", [False, True])
def test_scan_streams_compressed_destination_within_budget(monkeypatch, stored):
    from blosc2.typed_graph import TypedGraphSchedule

    values = np.arange(8193, dtype=np.int16) % 3
    source = blosc2.asarray(values, chunks=(511,), blocks=(73,)) if stored else values
    expr = blosc2.lazyexpr("x + 1", {"x": source})
    prefix = np.cumsum(values + 1)
    output = blosc2.empty((8194,), dtype=prefix.dtype, chunks=(257,), blocks=(17,))
    calls = []
    execute = TypedGraphSchedule.execute_arrays

    def bounded(schedule, inputs, **kwargs):
        calls.append(True)
        kwargs["max_gather_bytes"] = 32768
        return execute(schedule, inputs, **kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail("Compressed scan output entered a Python numerical evaluator")

    monkeypatch.setattr(TypedGraphSchedule, "execute_arrays", bounded)
    monkeypatch.setattr(blosc2.LazyExpr, "_compute_expr", forbidden)
    assert expr.cumulative_sum(include_initial=True, out=output) is output
    np.testing.assert_array_equal(output[:], np.concatenate((np.zeros(1, dtype=prefix.dtype), prefix)))
    assert calls == [True]
    assert expr._native_execution_report["tasks"] == 1
    assert expr._native_execution_report["output_buffer_bytes"] <= 32768 < output.nbytes


@pytest.mark.parametrize("callback", ["prefilter", "postfilter"])
def test_scan_destination_retains_callback_contract(callback):
    values = np.arange(17, dtype=np.int64)
    output = blosc2.empty_like(blosc2.asarray(values), cparams={"nthreads": 1}, dparams={"nthreads": 1})

    @getattr(output.schunk, callback)(np.int64, np.int64)
    def add_one(inputs, result, offset):
        result[:] = inputs + 1

    try:
        expr = blosc2.lazyexpr("x", {"x": values})
        assert expr.cumulative_sum(out=output) is output
        np.testing.assert_array_equal(output[:], np.cumsum(values) + 1)
        assert expr._native_execution_report["route"] == "c-blosc2-typed-resident"
        assert expr._native_execution_report["output_copy_bytes"] == output.nbytes
    finally:
        getattr(output.schunk, "remove_" + callback)("add_one")


@pytest.mark.heavy
@pytest.mark.skipif(
    (blosc2.IS_WASM),
    reason="large compressed-output budget qualification requires a native host",
)
def test_scan_destination_exceeds_default_staging_budget(monkeypatch):
    dtype = np.cumsum(np.zeros(0, dtype=np.int16)).dtype
    count = 64 * 1024**2 // dtype.itemsize + 1
    source = blosc2.zeros((count,), dtype=np.int16, chunks=(65536,), blocks=(8192,))
    output = blosc2.empty((count,), dtype=dtype, chunks=(65536,), blocks=(8192,))
    expr = blosc2.lazyexpr("x", {"x": source})

    def forbidden(*args, **kwargs):
        pytest.fail("Large compressed scan entered a Python numerical evaluator")

    monkeypatch.setattr(blosc2.LazyExpr, "_compute_expr", forbidden)
    assert expr.cumulative_sum(out=output) is output
    assert output[0] == output[count // 2] == output[-1] == 0
    report = expr._native_execution_report
    assert report["tasks"] == 1
    assert report["output_buffer_bytes"] <= 64 * 1024**2 < output.nbytes


@pytest.mark.heavy
@pytest.mark.skipif(
    (blosc2.IS_WASM),
    reason="requires the multidimensional compressed writer on a native host",
)
def test_multidimensional_scan_streams_above_default_staging_budget(monkeypatch, tmp_path):
    shape = (4097, 2048)
    layout = {"chunks": (257, 512), "blocks": (65, 128)}
    source = blosc2.ones(shape, dtype=np.int16, **layout)
    output = blosc2.empty((shape[0] + 1, shape[1]), dtype=np.int64, urlpath=tmp_path / "scan.b2nd", **layout)
    expr = blosc2.lazyexpr("x", {"x": source})

    def forbidden(*args, **kwargs):
        pytest.fail("Large compressed scan entered a Python numerical evaluator")

    monkeypatch.setattr(blosc2.LazyExpr, "_compute_expr", forbidden)
    assert expr.cumulative_sum(axis=0, dtype=np.int64, include_initial=True, out=output) is output
    assert output[0, 0] == 0
    assert output[257, 1000] == 257
    assert output[-1, -1] == shape[0]
    report = expr._native_execution_report
    assert report["route"] == "c-blosc2-typed-storage-sink"
    assert report["output_buffer_bytes"] <= 64 * 1024**2 < output.nbytes


@pytest.mark.parametrize(("method", "alias"), [("cumulative_sum", "cumsum"), ("cumulative_prod", "cumprod")])
def test_narrowed_complex_scan(method, alias):
    native = getattr(blosc2.blosc2_ext, "_b2nd_exec_narrowed_complex_scan_available", lambda: False)()
    values = np.array([[1j, 2], [3j, -1]], dtype=np.complex128)
    expr = blosc2.lazyexpr("x", {"x": blosc2.asarray(values)})
    with pytest.raises(ValueError, match=f"axis must be specified for {method}"):
        getattr(expr, method)(dtype="complex64")
    prefix = getattr(np, alias)(values, axis=1, dtype="complex64")
    identity = np.full((2, 1), 0 if alias == "cumsum" else 1, dtype="complex64")
    result = getattr(expr, method)(axis=1, include_initial=True, dtype="complex64")
    np.testing.assert_array_equal(result, np.concatenate((identity, prefix), axis=1))
    assert expr._native_execution_report["route"] == (
        "c-blosc2-typed-storage" if native else "compatibility-python-scan"
    )
    out = np.empty(values.size, dtype="complex64")
    assert getattr(expr, alias)(dtype=out.dtype, out=out) is out
    np.testing.assert_array_equal(out, getattr(np, alias)(values, dtype=out.dtype))
    assert expr._native_execution_report["route"] == (
        "c-blosc2-typed-storage" if native else "compatibility-numpy-scan"
    )


@pytest.mark.skipif(
    blosc2.IS_WASM
    or not getattr(blosc2.blosc2_ext, "_b2nd_exec_widened_complex_scan_available", lambda: False)(),
    reason="Requires native complex scan widening and floating exception reporting",
)
@pytest.mark.parametrize(("method", "alias"), [("cumulative_sum", "cumsum"), ("cumulative_prod", "cumprod")])
def test_widened_complex_scan(method, alias):
    values = np.array([[16777216, 1, -16777216], [1e30j, 1e30, 1j]], dtype="complex64")
    source = blosc2.asarray(values, chunks=(1, 2), blocks=(1, 1))
    expr = blosc2.lazyexpr("x", {"x": source})
    expected = getattr(np, alias)(values, axis=1, dtype="complex128")
    out = blosc2.empty((2, 4), dtype="complex128", chunks=(2, 1), blocks=(1, 1))
    with np.errstate(invalid="ignore"):
        assert getattr(expr, method)(axis=1, include_initial=True, dtype=out.dtype, out=out) is out
    identity = np.full((2, 1), int(alias == "cumprod"), dtype=out.dtype)
    np.testing.assert_array_equal(out[:], np.concatenate((identity, expected), axis=1))
    assert expr._native_execution_report["route"] == "c-blosc2-typed-storage-sink"
    resident = blosc2.lazyexpr("x", {"x": values[:, ::-1]})
    actual = getattr(resident, alias)(dtype="complex128")
    np.testing.assert_array_equal(actual, getattr(np, alias)(values[:, ::-1], dtype="complex128"))
    assert actual.dtype == np.dtype("complex128")
    assert resident._native_execution_report["route"] == "c-blosc2-typed-resident"

    # A signaling NaN raises during the cast, before the first output write.
    signaling = np.array([0x7F800001, 0, 0, 0], dtype=np.uint32).view(np.complex64)
    resident = blosc2.lazyexpr("x", {"x": signaling})
    with pytest.warns(RuntimeWarning) as warnings_seen:
        getattr(resident, alias)(dtype="complex128")
    assert [str(w.message) for w in warnings_seen] == ["invalid value encountered in cast"]
    out = np.full(2, 42, dtype="complex128")
    with np.errstate(invalid="raise"), pytest.raises(FloatingPointError, match="encountered in cast"):
        getattr(resident, alias)(dtype=out.dtype, out=out)
    np.testing.assert_array_equal(out, [42, 42])


def test_scan_ignoring_floating_exceptions_uses_native_arithmetic():
    values = np.array([1e308, 1e308, -np.inf])
    expr = blosc2.lazyexpr("x", {"x": blosc2.asarray(values, chunks=(2,), blocks=(1,))})
    with np.errstate(all="ignore"):
        np.testing.assert_array_equal(expr.cumulative_sum(), np.cumsum(values))
    assert expr._native_execution_report["route"] == "c-blosc2-typed-storage"


def test_postfiltered_source_runs_once_per_block_and_preserves_output():
    values = np.arange(16507, dtype=np.int64)
    source = blosc2.asarray(values, chunks=(4189,), blocks=(1111,), dparams={"nthreads": 1})
    offsets = []
    fail = False

    @source.schunk.postfilter(values.dtype)
    def shift(inp, out, offset):
        offsets.append(offset)
        if fail and offset >= 4189:
            raise RuntimeError("postfilter stopped")
        out[:] = inp + 1

    try:
        expected = source[:]
        expected_calls = offsets.copy()
        expr = blosc2.lazyexpr("x+x", {"x": source})
        for operation, reference in ((expr.cumulative_sum, np.cumsum), (expr.mean, np.mean)):
            offsets.clear()
            np.testing.assert_array_equal(operation(), reference(expected + expected))
            assert offsets == expected_calls
            assert expr._native_execution_report["route"] == "c-blosc2-typed-sources"
        fail = True
        out = np.full(values.shape, -1, dtype=np.int64)
        with pytest.raises(RuntimeError, match="postfilter stopped"):
            expr.cumulative_sum(out=out)
        np.testing.assert_array_equal(out, -1)
    finally:
        source.schunk.remove_postfilter("shift")


@pytest.mark.parametrize("persistent", [False, True])
@pytest.mark.parametrize("axis", [0, 1])
def test_stateful_multidimensional_scan_preserves_order(tmp_path, persistent, axis):
    values = np.arange(35, dtype=np.int64).reshape(5, 7)
    source = blosc2.asarray(
        values,
        chunks=(3, 4),
        blocks=(2, 3),
        dparams={"nthreads": 1},
        urlpath=str(tmp_path / "source.b2nd") if persistent else None,
    )
    expr = blosc2.lazyexpr("x+x", {"x": source})
    offsets = []
    fail = False

    @source.schunk.postfilter(values.dtype)
    def count_calls(inp, out, offset):
        offsets.append(offset)
        if fail and len(offsets) == 3:
            raise RuntimeError("stopped by user")
        out[:] = inp + len(offsets)

    try:
        expected = np.empty_like(values)
        for i, j in [(0, 0), (3, 0), (0, 4), (3, 4)] if axis == 0 else [(0, 0), (0, 4), (3, 0), (3, 4)]:
            part = np.s_[i : i + 3, j : j + 4]
            expected[part] = source[part]
        reference = offsets.copy()
        offsets.clear()
        np.testing.assert_array_equal(expr.cumulative_sum(axis=axis), np.cumsum(2 * expected, axis=axis))
        assert offsets == reference
        report = expr._native_execution_report
        assert report["route"] == "c-blosc2-typed-sources"
        assert 0 < report["input_materialization_bytes"] < values.nbytes
        offsets.clear()
        fail = True
        output = np.full_like(values, -1)
        with pytest.raises(RuntimeError, match="stopped by user"):
            expr.cumulative_sum(axis=axis, out=output)
        assert offsets == reference[:3]
        np.testing.assert_array_equal(output, -1)
    finally:
        source.schunk.remove_postfilter("count_calls")


def test_nested_half_and_negative_scalar_scans_use_typed_sources():
    v = np.arange(12, dtype=np.int8).reshape(3, 4)
    expr = blosc2.cos(blosc2.asarray(v)) ** 2
    expected = np.cos(v.astype(np.float32)) ** 2
    np.testing.assert_allclose(expr.sum(axis=1), expected.sum(axis=1), rtol=1e-3)
    np.testing.assert_allclose(expr.cumulative_sum(axis=1), expected.cumsum(axis=1), rtol=2e-3)
    assert expr._native_execution_report["route"] == "c-blosc2-typed-sources"
    expr = blosc2.asarray(v.astype(np.float32)) * -1.125
    np.testing.assert_array_equal(expr.cumulative_sum(axis=1), (v * -1.125).cumsum(axis=1))
    assert expr._native_execution_report["route"].startswith("c-blosc2-")
