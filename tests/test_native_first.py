"""Automatic native selection is conservative and never replays execution."""

import numpy as np
import pytest

import blosc2
from blosc2.native_graph import prepare_native_first, resident_map_kernel
from conftest import admitted_tasks, orthogonal_cases, typed_graph_route

pytestmark = pytest.mark.skipif(blosc2.IS_WASM, reason="Native graph JIT is unavailable on WASM")


@pytest.mark.parametrize("kind", ["U", "S"])
def test_text_predicates_supply_native_tiles(native_graph_runtime, kind):
    a = np.array(["c\0d", "c", "", "a", "cat", "cup", "c"], dtype=kind + "10")
    key = "c" if kind == "U" else b"c"
    text = blosc2.asarray(a, chunks=(3,), blocks=(2,))
    values = np.arange(len(a), dtype="i4")
    stored = blosc2.asarray(values, chunks=(4,), blocks=(2,))
    predicate = blosc2.startswith(text, key) & (text > key)
    expected = np.char.startswith(a, key) & (a > key)
    np.testing.assert_array_equal(predicate[::-2], expected[::-2])
    assert predicate._native_execution_report["route"] == "c-blosc2-typed-sources"
    selected = (predicate & (stored >= 0)).where(stored)
    np.testing.assert_array_equal(selected.compute()[:], values[expected])
    assert selected._native_execution_report["route"] == "compressed-selection"
    assert selected._native_execution_report["source_chunk_decodes"] == 8
    assert predicate.where(stored).sum() == values[expected].sum()
    np.testing.assert_array_equal((text == key).compute()[:], a == key)


def test_slice_larger_chunk_than_reader_cache(native_graph_runtime):
    shape = (9 * 1024**2,)  # One 72 MiB chunk exceeds the 64 MiB cache.
    block = 16384
    x = blosc2.zeros(shape, chunks=shape, blocks=(block,), dtype="float64")
    expr = blosc2.sin(x)
    np.testing.assert_array_equal(expr[block + 1 : block - 4 : -1], np.zeros(5))
    assert tuple(expr._native_execution_report["source_chunk_decodes"].values()) == (2,)


def test_map_rounding_and_signed_scalar(native_graph_runtime):
    values = np.linspace(-4.5, 6.5, 3075).reshape(3, -1)
    z = (values + 2.5j).astype("c8")
    x = blosc2.asarray(z, chunks=(2, 333), blocks=(1, 120))
    expr = blosc2.lazyexpr("round(x) * -a", {"x": x, "a": 1.2})
    expected = np.round(z) * -1.2
    result = expr[:, ::-2]
    assert result.dtype == expected.dtype
    np.testing.assert_array_equal(result, expected[:, ::-2])
    assert expr._native_execution_report["route"] == "c-blosc2-typed-sources"
    half = values.astype("f2")
    y = blosc2.asarray(half, chunks=(1, 209), blocks=(1, 111))
    expr = (y + 0.1) - y
    np.testing.assert_array_equal(expr.compute()[:], (half + 0.1) - half)
    np.testing.assert_array_equal(expr.sum(axis=1), ((half + 0.1) - half).sum(axis=1))
    assert expr._native_execution_report["route"] == "c-blosc2-typed-sources"


def test_half_view_scan_and_reversed_reduction(native_graph_runtime):
    values = np.array([[2048, 1, 1, -2048], [1, 2, 4, 8]], dtype=">f2")
    source = blosc2.asarray(values, chunks=(2, 3), blocks=(1, 2))
    expr = blosc2.lazyexpr("x", {"x": source})
    out = np.empty((2, 4), dtype=np.float16)[:, ::-1]
    assert expr.cumulative_sum(axis=1, out=out) is out
    np.testing.assert_array_equal(out, values.cumsum(axis=1))
    assert expr._native_execution_report["route"] == "c-blosc2-typed-sources"
    key = (slice(None, None, -1), slice(3, None, -2))
    np.testing.assert_array_equal(expr.sum(axis=1, item=key), values[key].sum(axis=1))
    assert tuple(expr._native_execution_report["source_chunk_decodes"].values()) == (2,)


@pytest.fixture
def native_first_runtime(native_graph_runtime):
    expr = blosc2.lazyexpr("x + 1", {"x": np.arange(4.0)})
    plan = prepare_native_first(expr, ())
    if plan is None or not plan[0].has_jit:
        pytest.skip("Automatic native execution requires an available graph JIT")
    # These tests qualify the JIT route explicitly; automatic expression policy
    # is covered separately and now selects interpretation.
    with blosc2.jit_options(jit=True):
        yield


@pytest.mark.parametrize("dtype", ["int8", "uint64", "float32", "float64", "bool"])
@pytest.mark.parametrize("safe", [False, True])
def test_native_first_arithmetic(dtype, safe, native_first_runtime, monkeypatch):
    x = np.arange(6).reshape(2, 3).astype(dtype)
    y = np.ones((1, 3), dtype=dtype)
    expression = "x == y" if dtype == "bool" else "x + (y - 1)"
    expr = blosc2.lazyexpr(expression, {"x": x, "y": y}, evaluation="safe" if safe else "full")

    def forbidden(*args, **kwargs):
        pytest.fail("Eligible expression used legacy execution")

    monkeypatch.setattr(blosc2.LazyExpr, "_compute_expr", forbidden)
    expected = x == y if dtype == "bool" else x + (y - 1)
    np.testing.assert_array_equal(expr[:], expected)
    assert expr._native_execution_report["backend"] == "menudet-jit"
    np.testing.assert_array_equal(expr.compute()[:], expected)
    x[:] = 0
    expected = x == y if dtype == "bool" else x + (y - 1)
    np.testing.assert_array_equal(expr[:], expected)


def test_native_first_borrows_validated_menudet_map(native_first_runtime, monkeypatch):
    monkeypatch.setenv("ME_DSL_JIT_COMPILER", "tcc")
    x = np.arange(300_000, dtype=np.float64)
    y = x + 1
    expr = blosc2.lazyexpr("x + (y - 1)", {"x": x, "y": y})
    prepared = prepare_native_first(expr, (slice(None),), jit=True, options={"_getitem": True})
    assert prepared is not None

    def forbidden(*args, **kwargs):
        pytest.fail("Prepared graph map was exported and reimported")

    monkeypatch.setattr(blosc2.MenudetKernel, "from_json", forbidden)
    kernel = resident_map_kernel(prepared[0])
    assert kernel.has_jit
    assert kernel.to_json() == prepared[0].map_json()
    np.testing.assert_array_equal(kernel.evaluate_block(prepared[1]), x + (y - 1))

    np.testing.assert_array_equal(expr[:], x + (y - 1))
    assert expr._native_execution_report["route"] == "parallel-resident"
    assert expr._native_execution_report["backend"] == "menudet-jit"


@pytest.mark.parametrize("expression", ["x[1:3]", "sum(sum(x))", "x and y", "unknown(x)"])
def test_native_first_excluded_syntax(expression):
    from blosc2.native_graph import _native_first_syntax

    assert not _native_first_syntax(expression)


@pytest.mark.parametrize("kind", ["compressed", "float16", "complex", "empty", "non_native"])
def test_native_first_excluded_inputs(kind):
    x = np.arange(4.0)
    if kind == "compressed":
        x = blosc2.asarray(x)
    elif kind == "float16":
        x = x.astype("float16")
    elif kind == "complex":
        x = x.astype("complex128")
    elif kind == "empty":
        x = x[:0]
    else:
        x = x.astype(x.dtype.newbyteorder("S"))
    expr = blosc2.lazyexpr("x + 1", {"x": x})
    assert prepare_native_first(expr, ()) is None


@pytest.mark.parametrize("item", [slice(0, 0), slice(1, 3), 0, [0, 2], (Ellipsis,)])
def test_native_first_partial_selection_stays_legacy(item):
    expr = blosc2.lazyexpr("x + 1", {"x": np.arange(4.0)})
    assert prepare_native_first(expr, item) is None


@pytest.mark.parametrize("options", [{"out": None}, {"_reduce_args": {"op_str": "sum"}}, {"chunks": (2,)}])
def test_native_first_excluded_options(options):
    expr = blosc2.lazyexpr("x + 1", {"x": np.arange(4.0)})
    assert prepare_native_first(expr, (), options=options) is None


def test_native_first_false_accepts_automatic_execution(native_graph_runtime):
    expr = blosc2.lazyexpr("x + 1", {"x": np.arange(4.0)})
    np.testing.assert_array_equal(expr.compute(_require_native=False)[:], np.arange(4.0) + 1)
    assert expr._native_execution_report["route"].startswith("c-blosc2-")


def test_native_first_unavailable_runtime_falls_back(monkeypatch):
    import blosc2.native_graph as native

    def unavailable(*args, **kwargs):
        raise NotImplementedError("Old dependency")

    monkeypatch.setattr(native, "lower_native_graph", unavailable)
    expr = blosc2.lazyexpr("x + 1", {"x": np.arange(4.0)})
    np.testing.assert_array_equal(expr[:], np.arange(4.0) + 1)
    with pytest.raises(NotImplementedError, match="Old dependency"):
        expr.compute(_require_native=True)


def test_native_first_execution_failure_is_not_replayed(native_first_runtime, monkeypatch):
    import blosc2.native_graph as native

    def failure(*args, **kwargs):
        raise FloatingPointError("Invocation failed")

    def forbidden(*args, **kwargs):
        pytest.fail("Native execution failure was replayed")

    expr = blosc2.lazyexpr("x + 1", {"x": np.arange(4.0)})
    monkeypatch.setattr(native, "execute_resident", failure)
    monkeypatch.setattr(blosc2.LazyExpr, "_compute_expr", forbidden)
    with pytest.raises(FloatingPointError, match="Invocation failed"):
        expr[:]


@pytest.mark.parametrize("status", ["invalid_signature", "unsupported"])
def test_native_first_unsupported_preparation_falls_back(status, monkeypatch):
    import blosc2.native_graph as native

    def unsupported(*args, **kwargs):
        raise blosc2.MenudetError("Not supported", status=status)

    monkeypatch.setattr(native, "lower_native_graph", unsupported)
    expr = blosc2.lazyexpr("x + 1", {"x": np.arange(4.0)})
    np.testing.assert_array_equal(expr[:], np.arange(4.0) + 1)


def test_native_first_unexpected_preparation_error_propagates(monkeypatch, native_graph_runtime):
    import blosc2.native_graph as native

    def failure(*args, **kwargs):
        raise blosc2.MenudetError("Out of memory", status="out_of_memory")

    monkeypatch.setattr(native, "lower_native_graph", failure)
    expr = blosc2.lazyexpr("x + 1", {"x": np.arange(4.0)})
    with pytest.raises(blosc2.MenudetError, match="Out of memory"):
        expr.compute()


def test_native_first_preserves_backend_policy(monkeypatch):
    expr = blosc2.lazyexpr("x + 1", {"x": np.arange(4.0)})
    assert prepare_native_first(expr, (), jit_backend="tcc") is None
    assert prepare_native_first(expr, (), fp_accuracy=blosc2.FPAccuracy.HIGH) is None
    called = []
    from blosc2 import native_graph

    original = native_graph._compile_reduction_plan

    def configured(adapter, root, jit, backend, fp_accuracy, math_backend):
        called.append(backend)
        # Inspect the request independently of local compiler availability.
        return original(adapter, root, False, None, fp_accuracy, math_backend)

    monkeypatch.setattr(native_graph, "_compile_reduction_plan", configured)
    monkeypatch.setenv("BLOSC_ME_JIT", "tcc")
    np.testing.assert_array_equal(expr[:], np.arange(4.0) + 1)
    assert called == ["tcc"]


@pytest.mark.parametrize("value", [np.float16(1.25), 2 + 1j])
def test_native_scalar_binding(value):
    a = np.arange(15, dtype="f4")
    expr = blosc2.lazyexpr("a + x", {"a": blosc2.asarray(a), "x": value})
    np.testing.assert_array_equal(expr[::-2], (a + value)[::-2])
    assert expr._native_execution_report["route"] == "c-blosc2-typed-sources"


def test_native_first_empty_slice_and_excess_indices():
    expr = blosc2.lazyexpr("x + 1", {"x": np.arange(4.0).reshape(1, 4)})
    assert expr[:0].shape == (0, 4)
    with pytest.raises(IndexError):
        expr[:, :, :]


def test_native_first_report_cleared_on_failed_request(native_first_runtime):
    expr = blosc2.lazyexpr("x + 1", {"x": np.arange(4.0)})
    expr.compute()
    assert hasattr(expr, "_native_execution_report")
    with pytest.raises(ValueError):
        expr.compute(_require_native=True, jit_backend="cc")
    assert not hasattr(expr, "_native_execution_report")


@pytest.mark.parametrize(
    ("dtype", "expression"),
    orthogonal_cases(
        ["int16", "int32", "int64", "uint8", "uint16", "uint32"], ["x + 1", "-x", "x * 2", "x < 3", "x & 3"]
    ),
)
def test_native_first_numeric_coverage(dtype, expression, native_first_runtime):
    x = np.arange(6).astype(dtype)
    expr = blosc2.lazyexpr(expression, {"x": x})
    expected = eval(expression, {"x": x})  # fixed test expressions only
    np.testing.assert_array_equal(expr[:], expected)
    assert expr._native_execution_report["backend"] == "menudet-jit"


@pytest.mark.parametrize("layout", ["strided", "fortran", "scalar"])
def test_native_first_layout(layout, native_first_runtime):
    x = np.arange(12.0).reshape(3, 4)
    if layout == "strided":
        x = x[::-1, ::2]
    elif layout == "fortran":
        x = np.asfortranarray(x)
    else:
        x = np.array(3.0)
    expr = blosc2.lazyexpr("x * 2 + 1", {"x": x})
    # A zero-dimensional expression has no axis to slice.
    result = expr.compute()
    np.testing.assert_array_equal(result[()], x * 2 + 1)
    assert hasattr(expr, "_native_execution_report")


def test_native_first_jit_request(native_first_runtime):
    x = np.arange(8.0)
    expr = blosc2.lazyexpr("x + 1", {"x": x})
    np.testing.assert_array_equal(expr.compute(jit=True)[:], x + 1)
    assert expr._native_execution_report["backend"] == "menudet-jit"


def test_native_first_unavailable_jit_uses_interpreter(native_graph_runtime, monkeypatch):
    import blosc2.native_graph as native

    original = native.lower_native_graph

    def interpreted(expr, **kwargs):
        return original(expr, jit=False)

    monkeypatch.setattr(native, "lower_native_graph", interpreted)
    expr = blosc2.lazyexpr("x + 1", {"x": np.arange(4.0)})
    np.testing.assert_array_equal(expr[:], np.arange(4.0) + 1)
    assert expr._native_execution_report["backend"] == "menudet-interpreter"


def test_native_first_jit_false_uses_interpreter(native_graph_runtime, monkeypatch):
    import blosc2.native_graph as native

    original = native.lower_native_graph
    calls = []

    def interpreted(*args, **kwargs):
        calls.append(kwargs.get("jit"))
        return original(*args, **kwargs)

    monkeypatch.setattr(native, "lower_native_graph", interpreted)
    expr = blosc2.lazyexpr("x + 1", {"x": np.arange(4.0)})
    np.testing.assert_array_equal(expr.compute(jit=False)[:], np.arange(4.0) + 1)
    assert calls
    assert not any(calls)
    assert expr._native_execution_report["backend"] == "menudet-interpreter"


@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("scoped", [False, True])
@pytest.mark.parametrize(
    "policy",
    [{"jit": False}, {"jit_backend": "tcc"}, {"fp_accuracy": blosc2.FPAccuracy.HIGH}],
)
def test_native_first_inherited_policy(monkeypatch, compressed, scoped, policy):
    import blosc2.native_graph as native

    monkeypatch.delenv("BLOSC_ME_JIT", raising=False)
    values = np.arange(32.0)
    operand = blosc2.asarray(values) if compressed else values
    expr = blosc2.lazyexpr("x + 1", {"x": operand})

    original = native.lower_native_graph
    calls = []

    def record(*args, **kwargs):
        calls.append(kwargs.get("jit"))
        return original(*args, **kwargs)

    monkeypatch.setattr(native, "lower_native_graph", record)
    configurations = []
    compile_plan = native.compile_plan

    def capture(graph, jit, configuration, **kwargs):
        configurations.append(blosc2.jit_config.execution_options())
        return compile_plan(graph, jit, configuration, **kwargs)

    capture.cache_info = compile_plan.cache_info
    monkeypatch.setattr(native, "compile_plan", capture)
    previous = blosc2.jit_config.configured_execution_options()
    try:
        if scoped:
            with blosc2.jit_options(**policy):
                result = expr.compute()
        else:
            blosc2.set_jit_options(**policy)
            result = expr.compute()
        np.testing.assert_array_equal(result[:], values + 1)
        report = getattr(expr, "_native_execution_report", None)
        if policy == {"jit": False}:
            if report is not None:
                assert report["backend"] == "menudet-interpreter"
        elif policy == {"jit_backend": "tcc"}:
            assert not any(calls)
            assert report["route"] in {"menudet-prefilter", "c-blosc2-typed-storage-sink"}
            if report["route"] == "c-blosc2-typed-storage-sink":
                assert configurations[-1]["jit_backend"] == "tcc"
        else:
            assert report["route"] == "c-blosc2-typed-storage-sink"
            assert configurations[-1]["fp_accuracy"] == policy["fp_accuracy"]
    finally:
        blosc2.set_jit_options(**previous)


@pytest.mark.parametrize("compressed", [False, True])
def test_compute_uses_current_compression_defaults(monkeypatch, native_graph_runtime, compressed):
    values = np.linspace(0, 1, 4096)
    source = blosc2.asarray(values, chunks=(1024,), blocks=(256,)) if compressed else values
    expr = blosc2.lazyexpr("sin(x) + cos(x)", {"x": source})
    layout = {"chunks": (1024,), "blocks": (256,)}

    monkeypatch.setitem(blosc2.cparams_dflts, "codec", blosc2.Codec.ZSTD)
    assert expr.compute(**layout).cparams.codec == blosc2.Codec.ZSTD

    monkeypatch.setitem(blosc2.cparams_dflts, "codec", blosc2.Codec.LZ4)
    monkeypatch.setitem(blosc2.cparams_dflts, "clevel", 2)
    result = expr.compute(**layout)
    assert result.cparams.codec == blosc2.Codec.LZ4
    assert result.cparams.clevel == 2
    np.testing.assert_allclose(result[:], np.sin(values) + np.cos(values))
    params = expr.compute(cparams={"clevel": 1}, **layout).cparams
    assert (params.codec, params.clevel) == (blosc2.Codec.LZ4, 1)
    assert expr.compute(cparams={"codec": blosc2.Codec.ZSTD}, **layout).cparams.codec == blosc2.Codec.ZSTD
    assert expr.compute(cparams=blosc2.CParams(codec=blosc2.Codec.ZSTD), **layout).cparams.codec == (
        blosc2.Codec.ZSTD
    )


@pytest.mark.parametrize(
    ("op", "axis", "keepdims"),
    orthogonal_cases(["sum", "prod", "min", "max", "any", "all"], [None, 0, -1, (), (0, 1)], [False, True]),
)
def test_native_first_reductions(op, axis, keepdims, native_first_runtime, monkeypatch):
    x = np.arange(1, 7.0).reshape(2, 3)
    expr = blosc2.lazyexpr("x + 1", {"x": x})

    def forbidden(*args, **kwargs):
        pytest.fail("Eligible reduction used legacy execution")

    monkeypatch.setattr(blosc2.LazyExpr, "_compute_expr", forbidden)
    result = getattr(expr, op)(axis=axis, keepdims=keepdims)
    expected = getattr(np, op)(x + 1, axis=axis, keepdims=keepdims)
    np.testing.assert_allclose(result, expected)
    assert result.shape == expected.shape
    assert result.dtype == expected.dtype
    assert expr._native_execution_report["jit_stages"] == 1


@pytest.mark.parametrize("expression", ["sum(x + 1)", "(x + 1).sum(axis=-1, keepdims=True)"])
def test_native_first_root_reductions(expression, native_first_runtime, monkeypatch):
    x = np.arange(6.0).reshape(2, 3)
    expr = blosc2.lazyexpr(expression, {"x": x}, evaluation="safe")
    expected = expr.compute(_require_native=True)

    def forbidden(*args, **kwargs):
        pytest.fail("Root reduction used legacy execution")

    monkeypatch.setattr(blosc2.LazyExpr, "_compute_expr", forbidden)
    np.testing.assert_array_equal(expr.compute(), expected)
    assert expr._native_execution_report["jit_stages"] == 1


@pytest.mark.parametrize("dtype", ["float32", "float64", "int32", "uint32"])
def test_native_first_reduction_dtype_initial(dtype, native_first_runtime):
    x = np.arange(6).astype(dtype)
    expr = blosc2.lazyexpr("x + x", {"x": x})
    result = expr.sum(dtype="float64", initial=3)
    np.testing.assert_array_equal(result, np.sum(x + x, dtype="float64", initial=3))
    assert result.dtype == np.dtype("float64")
    assert hasattr(expr, "_native_execution_report")


@pytest.mark.parametrize("keepdims", [False, True])
def test_native_first_parallel_sum_and_strict_execution(keepdims, native_first_runtime):
    previous = blosc2.set_nthreads(2)
    try:
        x = np.linspace(0, 1, 4 * 128 * 1024).reshape(4, -1)
        expr = blosc2.lazyexpr("x + 1", {"x": x})
        result = expr.sum(keepdims=keepdims)
        np.testing.assert_allclose(result, np.sum(x + 1, keepdims=keepdims), rtol=1e-12)
        assert expr._native_execution_report["route"] == "c-blosc2-typed-resident"
        assert expr._native_execution_report["threads"] == admitted_tasks(2)
        serial = expr.sum(keepdims=keepdims, _require_native=True, jit=True)
        np.testing.assert_allclose(result, serial, rtol=1e-12)
        assert expr._native_execution_report["route"] == "c-blosc2-typed-resident"
    finally:
        blosc2.set_nthreads(previous)


@pytest.mark.parametrize("right_dtype", ["int32", "uint32"])
@pytest.mark.parametrize("op", ["sum", "min", "max"])
def test_native_first_parallel_integer_reduction(native_first_runtime, right_dtype, op, monkeypatch):

    previous = blosc2.set_nthreads(2)
    try:
        x = np.arange(2_000_003, dtype=np.int32) + np.int32(2**30)
        y = x if right_dtype == "int32" else x.astype("uint32") + np.uint32(2**31)
        expr = blosc2.lazyexpr("x + y", {"x": x, "y": y})
        actual = getattr(expr, op)()
        expected = getattr(x + y, op)()
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)
        assert expr._native_execution_report["route"] == "c-blosc2-typed-resident"
        assert expr._native_execution_report["threads"] == admitted_tasks(2)
    finally:
        blosc2.set_nthreads(previous)


def test_native_first_integer_variance_with_parallel_mean(native_first_runtime):
    previous = blosc2.set_nthreads(4)
    try:
        x = np.arange(2_000_003, dtype=np.int32)
        expr = blosc2.lazyexpr("x + y", {"x": x, "y": x + 1})
        np.testing.assert_allclose(expr.var(), (x + (x + 1)).var(), rtol=1e-12)
    finally:
        blosc2.set_nthreads(previous)


@pytest.mark.parametrize("operation", ["var", "std"])
def test_native_integer_moments_delegate_once(operation, native_first_runtime, monkeypatch):
    import blosc2.native_graph as native

    x = np.arange(2_000_003, dtype=np.int32)
    expr = blosc2.lazyexpr("x + x", {"x": x})
    original = native.compute_native_graph
    requests = []

    def execute(*args, **kwargs):
        requests.append(kwargs["prepared"])
        return original(*args, **kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail("Integer moments entered the legacy evaluator")

    monkeypatch.setattr(native, "compute_native_graph", execute)
    monkeypatch.setattr(blosc2.LazyExpr, "mean", forbidden)
    previous = blosc2.set_nthreads(4)
    try:
        for offset in (0, 3):
            x += offset
            actual = getattr(expr, operation)(ddof=1, keepdims=True)
            expected = getattr(x + x, operation)(ddof=1, keepdims=True)
            np.testing.assert_allclose(actual, expected, rtol=1e-12)
            assert actual.dtype == expected.dtype
            assert actual.shape == expected.shape
            assert expr._native_execution_report["route"] == "c-blosc2-typed-resident"
            assert expr._native_execution_report["tasks"] == admitted_tasks(4)
        assert len(requests) == 2
    finally:
        blosc2.set_nthreads(previous)


def test_native_integer_moments_execution_error_is_not_replayed(native_first_runtime, monkeypatch):
    import blosc2.native_graph as native

    expr = blosc2.lazyexpr("x + 1", {"x": np.arange(100, dtype=np.int32)})

    def fail(*args, **kwargs):
        raise RuntimeError("native execution failed")

    def forbidden(*args, **kwargs):
        pytest.fail("Native failure replayed through mean")

    monkeypatch.setattr(native, "compute_native_graph", fail)
    monkeypatch.setattr(blosc2.LazyExpr, "mean", forbidden)
    with pytest.raises(RuntimeError, match="native execution failed"):
        expr.var()


@pytest.mark.parametrize("case", ["wrapped_map", "mixed", "broadcast"])
def test_native_integer_moments_preserve_map(case, native_first_runtime):
    x = np.arange(60, dtype=np.int32).reshape(6, 10)[:, ::2]
    y = x
    if case == "wrapped_map":
        x = x + np.int32(2**30)
        y = x
    elif case == "mixed":
        y = x.astype(np.uint32)
    else:
        y = x[:1]
    expr = blosc2.lazyexpr("x + y", {"x": x, "y": y})
    output = np.empty((1, 1))
    assert expr.var(keepdims=True, out=output) is output
    np.testing.assert_allclose(output, (x + y).var(keepdims=True), rtol=1e-12)
    assert expr._native_execution_report["route"] == "c-blosc2-typed-resident"


@pytest.mark.parametrize("dtype", ["int64", "float32", "float64"])
def test_native_mean_is_one_request(dtype, native_first_runtime, monkeypatch):
    import blosc2.native_graph as native

    x = np.arange(600_003, dtype=dtype)
    if dtype == "int64":
        x += np.int64(2**62)
    expr = blosc2.lazyexpr("x + 0", {"x": x})
    execute = native.compute_native_graph
    requests = []

    def once(*args, **kwargs):
        requests.append(kwargs["prepared"])
        return execute(*args, **kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail("Native mean used Python sum/count decomposition")

    monkeypatch.setattr(native, "compute_native_graph", once)
    monkeypatch.setattr(blosc2.LazyExpr, "sum", forbidden)
    destination = np.empty((1,), dtype="float32" if dtype == "float32" else "float64")
    assert expr.mean(keepdims=True, out=destination) is destination
    expected = x.mean(keepdims=True)
    np.testing.assert_allclose(destination, expected, rtol=1e-6)
    assert destination.dtype == expected.dtype
    assert len(requests) == 1
    assert expr._native_execution_report["route"] == "c-blosc2-typed-resident"


@pytest.mark.parametrize("operation", ["mean", "var", "std"])
@pytest.mark.parametrize("stored", [False, True])
def test_native_statistics_axes_dtype(operation, stored, native_first_runtime, monkeypatch, tmp_path):

    x = np.arange(45, dtype=np.int32).reshape(5, 9)
    source = (
        blosc2.asarray(x, chunks=(3, 5), blocks=(2, 3), urlpath=str(tmp_path / "input.b2nd"))
        if stored
        else x
    )
    expr = blosc2.lazyexpr("x + x", {"x": source})

    def forbidden(*args, **kwargs):
        pytest.fail("Statistical reduction entered Python decomposition or partitioning")

    monkeypatch.setattr(blosc2.LazyExpr, "sum", forbidden)
    result = getattr(expr, operation)(axis=(0,), dtype="float64", keepdims=True)
    expected = getattr(x + x, operation)(axis=(0,), dtype="float64", keepdims=True)
    np.testing.assert_allclose(result, expected, rtol=1e-12)
    assert result.dtype == expected.dtype
    assert result.shape == expected.shape
    assert expr._native_execution_report["route"] == typed_graph_route(storage=stored)


def test_native_mean_translates_fp_policy(native_first_runtime):
    expr = blosc2.lazyexpr("x + 0", {"x": np.array([np.inf, -np.inf])})
    with np.errstate(invalid="warn"), pytest.warns(RuntimeWarning, match="invalid value"):
        assert np.isnan(expr.mean())
    with np.errstate(invalid="raise"), pytest.raises(FloatingPointError, match="invalid value"):
        expr.mean()
    seen = []
    with np.errstate(invalid="call", call=lambda message, flags: seen.append((message, flags))):
        assert np.isnan(expr.mean())
    assert seen == [("invalid value", 8)]


def test_native_grouped_mean_has_no_spurious_fp_flags(native_first_runtime):
    x = np.linspace(0, 10, 10_000).reshape(100, 100)
    expr = blosc2.lazyexpr("x + 0", {"x": x})
    np.testing.assert_allclose(expr.mean(axis=0), x.mean(axis=0), rtol=1e-14)
    assert expr._native_execution_report["fp_flags"] == 0


@pytest.mark.skipif(blosc2.IS_WASM, reason="floating scans require native exception reporting")
def test_native_reductions_and_scans_honor_call_math_policy(native_first_runtime, monkeypatch):
    from blosc2 import native_graph

    monkeypatch.delenv("ME_SIMD_MATH_BACKEND", raising=False)
    values = np.linspace(0, 1, 24)
    expr = blosc2.lazyexpr("sin(x)", {"x": values})
    plans = []
    execute = native_graph.compute_native_graph

    def checked(*args, **kwargs):
        plans.append(kwargs["prepared"][0])
        return execute(*args, **kwargs)

    monkeypatch.setattr(native_graph, "compute_native_graph", checked)
    mapped = np.sin(values)
    automatic_backend = native_graph.preferred_expression_math(blosc2.FPAccuracy.MEDIUM)
    for operation, expected in (
        ("sum", mapped.sum()),
        ("mean", mapped.mean()),
        ("var", mapped.var()),
        ("std", mapped.std()),
        ("cumulative_sum", mapped.cumsum()),
    ):
        call = getattr(expr, operation)
        np.testing.assert_allclose(call(), expected)
        default = plans[-1]
        np.testing.assert_allclose(call(fp_accuracy=blosc2.FPAccuracy.MEDIUM), expected, rtol=1e-6)
        assert plans[-1].info()["math_backend"] == (automatic_backend or default.info()["math_backend"])
        np.testing.assert_allclose(call(math_backend="system", fp_accuracy=blosc2.FPAccuracy.HIGH), expected)
        assert plans[-1].info()["math_backend"] == "system"
        assert plans[-1] is not default
        np.testing.assert_allclose(call(), expected)
        assert plans[-1] is default
    assert len(plans) == 20


@pytest.mark.parametrize("operation", ["mean", "var", "std"])
@pytest.mark.parametrize("stored", [False, True])
def test_native_masked_statistics(operation, stored, native_first_runtime, monkeypatch):
    x = np.arange(24, dtype=np.int64).reshape(4, 6)
    mask = x % 3 == 0
    source = blosc2.asarray(x, chunks=(3, 4), blocks=(2, 2)) if stored else x
    expr = blosc2.lazyexpr("x + x", {"x": source})

    def forbidden(*args, **kwargs):
        pytest.fail("Masked statistics decomposed into Python reductions")

    monkeypatch.setattr(blosc2.LazyExpr, "sum", forbidden)
    options = {"axis": 1, "keepdims": True, "where": mask}
    if operation != "mean":
        options["ddof"] = 1
    expected = getattr(x + x, operation)(**options)
    destination = np.empty_like(expected)
    assert getattr(expr, operation)(out=destination, **options) is destination
    np.testing.assert_allclose(destination, expected, rtol=1e-14)
    assert expr._native_execution_report["route"] == typed_graph_route(storage=stored)


def test_count_nonzero_submits_one_native_reduction(native_first_runtime, monkeypatch):
    from blosc2 import native_graph

    calls = []
    execute = native_graph.compute_native_graph

    def checked(*args, **kwargs):
        result = execute(*args, **kwargs)
        calls.append(
            (kwargs["prepared"][0].reduction_info()["op"], args[0]._native_execution_report["route"])
        )
        return result

    monkeypatch.setattr(native_graph, "compute_native_graph", checked)
    values = np.arange(35).reshape(5, 7) % 3 - 1
    arr = blosc2.asarray(values, chunks=(3, 4), blocks=(2, 2))
    np.testing.assert_equal(blosc2.count_nonzero(arr, axis=1), np.count_nonzero(values, axis=1))
    assert calls == [("sum", "c-blosc2-typed-storage")]


@pytest.mark.parametrize("stored", [False, True])
def test_integer_mean_wraps_before_division(stored, native_first_runtime, monkeypatch):
    values = np.array([[126, 1], [-4, -2]], dtype=np.int16)
    expr = blosc2.lazyexpr("x + 1", {"x": blosc2.asarray(values) if stored else values})
    out = np.empty((2, 1), dtype=np.float64)

    def forbidden(*args, **kwargs):
        pytest.fail("Integer mean decomposed into a separate sum")

    monkeypatch.setattr(blosc2.LazyExpr, "sum", forbidden)
    assert expr.mean(axis=1, dtype="i1", keepdims=True, out=out) is out
    np.testing.assert_equal(out, [[-63.5], [-2.0]])
    assert expr._native_execution_report["route"] == typed_graph_route(storage=stored)


@pytest.mark.parametrize("operation", ["mean", "var", "std"])
def test_native_masked_statistics_empty_groups(operation, native_first_runtime):
    x = np.arange(6, dtype=np.int32).reshape(2, 3)
    expr = blosc2.lazyexpr("x + x", {"x": x})
    mask = np.array([[False, False, False], [True, False, False]])
    with np.errstate(invalid="ignore"):
        result = getattr(expr, operation)(axis=1, where=mask)
    assert np.isnan(result[0])
    assert result[1] == (6 if operation == "mean" else 0)
    with pytest.raises(ValueError, match="mean of an empty array"):
        getattr(expr, operation)(where=np.zeros_like(mask))


@pytest.mark.parametrize("operation", ["mean", "var", "std"])
def test_native_statistics_bind_output(operation, native_first_runtime, monkeypatch):
    from blosc2.typed_graph import TypedGraphSchedule

    x = np.arange(30, dtype=np.int64).reshape(5, 6)
    expr = blosc2.lazyexpr("x + x", {"x": x})
    output = np.empty(6, dtype=np.float64)
    execute = TypedGraphSchedule.execute
    seen = []

    def checked(schedule, inputs, *args, **kwargs):
        assert kwargs["out"] is output
        seen.append(schedule.info()["tile_items"])
        return execute(schedule, inputs, *args, **kwargs)

    monkeypatch.setattr(TypedGraphSchedule, "execute", checked)
    assert getattr(expr, operation)(axis=0, out=output) is output
    np.testing.assert_allclose(output, getattr(x + x, operation)(axis=0), rtol=1e-14)
    assert len(seen) == 1
    assert expr._native_execution_report["output_copy_bytes"] == 0


def test_native_mean_alias_output(native_first_runtime):
    x = np.arange(12.0)
    expected = (x + x).mean()
    expr = blosc2.lazyexpr("x + x", {"x": x})
    output = x[:1].reshape(())
    assert expr.mean(out=output) is output
    assert output == expected
    assert expr._native_execution_report["staging_bytes"] == 8


@pytest.mark.parametrize("operation", ["var", "std"])
def test_native_floating_statistics(operation, native_first_runtime, monkeypatch):

    x = 1e9 + np.arange(60, dtype=np.float64).reshape(4, 3, 5) / 8
    expr = blosc2.lazyexpr("x + x", {"x": x})

    def forbidden(*args, **kwargs):
        pytest.fail("Floating statistics entered Python moments orchestration")

    monkeypatch.setattr(blosc2.LazyExpr, "mean", forbidden)
    result = getattr(expr, operation)(axis=(0, 2), dtype="float32", ddof=1, keepdims=True)
    expected = getattr(x + x, operation)(axis=(0, 2), ddof=1, keepdims=True).astype("float32")
    np.testing.assert_allclose(result, expected, rtol=1e-6)
    assert result.dtype == np.dtype("float32")
    assert expr._native_execution_report["route"] == "c-blosc2-typed-resident"
    invalid = blosc2.lazyexpr("x + x", {"x": np.array([np.inf, 1.0])})
    with np.errstate(invalid="raise"), pytest.raises(FloatingPointError, match="invalid value"):
        getattr(invalid, operation)()


@pytest.mark.parametrize("operation", ["mean", "var", "std"])
def test_native_statistics_compressed_output(operation, native_first_runtime, tmp_path, monkeypatch):
    from blosc2.typed_graph import TypedGraphSchedule

    x = np.arange(60, dtype=np.int64).reshape(10, 6)
    source = blosc2.asarray(x, chunks=(4, 4), blocks=(2, 2))
    output = blosc2.empty(
        (6,), dtype="float64", chunks=(4,), blocks=(2,), urlpath=str(tmp_path / "result.b2nd")
    )
    expr = blosc2.lazyexpr("x + x", {"x": source})
    execute = TypedGraphSchedule.execute_arrays
    calls = []

    def checked(schedule, inputs, *args, **kwargs):
        assert kwargs["out"] is output
        calls.append(True)
        return execute(schedule, inputs, *args, **kwargs)

    monkeypatch.setattr(TypedGraphSchedule, "execute_arrays", checked)
    assert getattr(expr, operation)(axis=0, out=output) is output
    np.testing.assert_allclose(output[:], getattr(x + x, operation)(axis=0), rtol=1e-14)
    assert len(calls) == 1
    assert expr._native_execution_report["output_buffer_bytes"] == output.nbytes


@pytest.mark.parametrize("operation", ["mean", "var", "std"])
def test_native_statistics_have_one_execution_path(operation, native_first_runtime, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("A statistic replayed the Python chunk evaluator")

    monkeypatch.setattr(blosc2.LazyExpr, "_compute_expr", forbidden)
    x = np.arange(24, dtype=np.int32)
    expr = blosc2.lazyexpr("x + x", {"x": x})
    np.testing.assert_allclose(getattr(expr, operation)(_require_native=False), getattr(x + x, operation)())
    assert expr._native_execution_report["route"] == "c-blosc2-typed-resident"


@pytest.mark.parametrize("case", ["broadcast", "strided", "initial", "axis", "single_thread"])
def test_native_first_sum_layout_and_thread_options(case, native_first_runtime):
    previous = blosc2.set_nthreads(1 if case == "single_thread" else 2)
    try:
        x = np.ones((4, 128 * 1024))
        if case == "strided":
            x = x[:, ::-1]
        y = np.ones((1, x.shape[1])) if case == "broadcast" else np.ones_like(x)
        expr = blosc2.lazyexpr("x + y", {"x": x, "y": y})
        options = {"initial": 3} if case == "initial" else {"axis": 0} if case == "axis" else {}
        result = expr.sum(**options)
        np.testing.assert_array_equal(result, np.sum(x + y, **options))
        assert expr._native_execution_report["route"] == "c-blosc2-typed-resident"
    finally:
        blosc2.set_nthreads(previous)


def test_native_first_parallel_sum_failure_is_not_replayed(native_first_runtime, monkeypatch):
    def fail_exec(*args, **kwargs):
        raise FloatingPointError("Reduction worker failed")

    def forbidden(*args, **kwargs):
        pytest.fail("Reduction failure was replayed")

    previous = blosc2.set_nthreads(2)
    try:
        monkeypatch.setattr("blosc2.typed_graph.TypedGraphSchedule.execute", fail_exec)
        monkeypatch.setattr(blosc2.LazyExpr, "_compute_expr", forbidden)
        expr = blosc2.lazyexpr("x + 1", {"x": np.ones(4 * 128 * 1024)})
        with pytest.raises(FloatingPointError, match="Reduction worker failed"):
            expr.sum()
    finally:
        blosc2.set_nthreads(previous)


def test_native_first_parallel_sum_combination_status(native_first_runtime):
    previous = blosc2.set_nthreads(2)
    try:
        x = np.zeros(4 * 128 * 1024)
        x[0] = x[x.size // 2] = np.finfo("float64").max * 0.75
        expr = blosc2.lazyexpr("x + 0", {"x": x})
        assert np.isposinf(expr.sum())
        assert expr._native_execution_report["fp_flags"] & 4
        assert expr._native_execution_report["route"] == "c-blosc2-typed-resident"
    finally:
        blosc2.set_nthreads(previous)


def test_native_first_small_compressed_reduction_uses_serial_c(native_first_runtime, monkeypatch):
    x = blosc2.asarray(np.arange(100.0))
    expr = blosc2.lazyexpr("x + 1", {"x": x})

    def forbidden(*args, **kwargs):
        pytest.fail("Small compressed reduction entered the legacy evaluator")

    monkeypatch.setattr(blosc2.LazyExpr, "_compute_expr", forbidden)
    assert expr.sum() == 5050
    assert expr._native_execution_report["route"] == "c-blosc2-typed-storage"
    assert expr._native_execution_report["tasks"] == 1


@pytest.mark.parametrize("operation", ["sum", "prod", "min", "max", "any", "all"])
def test_native_small_grouped_reduction_output(operation, native_first_runtime, monkeypatch):
    x = np.arange(6, dtype=np.int32).reshape(2, 3)
    source = blosc2.asarray(x, chunks=(1, 2), blocks=(1, 1))
    expr = blosc2.lazyexpr("x - 1", {"x": source})
    options = {"axis": (0,), "keepdims": True}
    if operation not in ("any", "all"):
        options["initial"] = 2
    expected = getattr(x - 1, operation)(**options)
    destination = np.empty_like(expected)

    def forbidden(*args, **kwargs):
        pytest.fail("Serial reduction entered a Python evaluator")

    monkeypatch.setattr(blosc2.LazyExpr, "_compute_expr", forbidden)
    assert getattr(expr, operation)(out=destination, **options) is destination
    np.testing.assert_array_equal(destination, expected)
    assert expr._native_execution_report["route"] == "c-blosc2-typed-storage"
    assert expr._native_execution_report["tasks"] == 1


@pytest.mark.parametrize("stored", [False, True])
def test_native_empty_reduction_domains(stored, native_first_runtime, monkeypatch):
    values = np.empty((0, 3), dtype=np.int16)
    source = blosc2.asarray(values) if stored else values
    expr = blosc2.lazyexpr("x", {"x": source})

    def forbidden(*args, **kwargs):
        pytest.fail("Empty reduction entered the compatibility evaluator")

    monkeypatch.setattr(blosc2.LazyExpr, "_compute_expr", forbidden)
    for operation, axis in (("prod", 0), ("mean", 1)):
        actual = getattr(expr, operation)(axis=axis)
        expected = getattr(values, operation)(axis=axis)
        np.testing.assert_array_equal(actual, expected)
        assert actual.dtype == expected.dtype
        assert expr._native_execution_report["route"] == typed_graph_route(storage=stored)


@pytest.mark.parametrize("stored", [False, True])
@pytest.mark.parametrize("operation", ["min", "max", "argmin", "argmax"])
@pytest.mark.parametrize("columns", [0, 3])
def test_empty_extrema_preserve_public_errors(operation, stored, columns, native_first_runtime):
    values = np.empty((0, columns), dtype=np.int16)
    expr = blosc2.lazyexpr("x", {"x": blosc2.asarray(values) if stored else values})
    with pytest.raises(ValueError) as expected:
        getattr(values, operation)(axis=0)
    with pytest.raises(ValueError) as actual:
        getattr(expr, operation)(axis=0)
    assert type(actual.value) is ValueError
    assert str(actual.value) == str(expected.value)
    if columns:
        np.testing.assert_array_equal(getattr(expr, operation)(axis=1), getattr(values, operation)(axis=1))


@pytest.mark.parametrize("stored", [False, True])
def test_native_sum_writes_compressed_destination(stored, native_first_runtime, monkeypatch):
    values = np.arange(60, dtype=np.int16).reshape(3, 5, 4)
    source = blosc2.asarray(values, chunks=(2, 3, 3), blocks=(1, 2, 2)) if stored else values
    expr = blosc2.lazyexpr("x + 1", {"x": source})
    expected = (values + 1).sum(axis=1)
    destination = blosc2.empty(expected.shape, dtype=expected.dtype, chunks=(2, 3), blocks=(1, 2))

    def forbidden(*args, **kwargs):
        pytest.fail("Compressed reduction destination entered the Python evaluator")

    monkeypatch.setattr(blosc2.LazyExpr, "_compute_expr", forbidden)
    assert expr.sum(axis=1, out=destination) is destination
    np.testing.assert_array_equal(destination[:], expected)
    assert expr._native_execution_report["route"] == "c-blosc2-typed-storage-sink"


@pytest.mark.parametrize("operation", ["argmin", "argmax"])
def test_native_grouped_argextrema(operation, native_first_runtime, monkeypatch):
    x = np.array([[7, 2, 7], [1, 2, 1]], dtype=np.int64)
    source = blosc2.asarray(x, chunks=(1, 2), blocks=(1, 1))
    expr = blosc2.lazyexpr("x + x", {"x": source})
    expected = getattr(x + x, operation)(axis=1, keepdims=True)
    destination = np.empty_like(expected)

    def forbidden(*args, **kwargs):
        pytest.fail("Arg-extrema entered Python partial reduction or replay")

    monkeypatch.setattr(blosc2.LazyExpr, "_compute_expr", forbidden)
    assert getattr(expr, operation)(axis=1, keepdims=True, out=destination) is destination
    np.testing.assert_array_equal(destination, expected)
    assert expr._native_execution_report["route"] == "c-blosc2-typed-storage"
    with pytest.raises(TypeError):
        getattr(expr, operation)(axis=(0, 1))


@pytest.mark.parametrize("stored", [False, True])
def test_native_scalar_reduction_axes(stored, native_first_runtime):
    value = np.array(3.0)
    expr = blosc2.lazyexpr("x + x", {"x": blosc2.asarray(value) if stored else value})
    for axis in (0, -1):
        assert expr.sum(axis=axis, keepdims=True) == 6
        assert expr.argmax(axis=axis, keepdims=True) == 0
    with pytest.raises(np.exceptions.AxisError):
        expr.sum(axis=(0,))
    with pytest.raises(TypeError):
        expr.argmax(axis=(0,))


@pytest.mark.parametrize("operation", ["mean", "var", "std"])
def test_native_statistics_strided_output(operation, native_first_runtime, monkeypatch):
    from blosc2.typed_graph import TypedGraphSchedule

    x = np.arange(45, dtype=np.float64).reshape(5, 9)
    expr = blosc2.lazyexpr("x + x", {"x": blosc2.asarray(x, chunks=(3, 5), blocks=(2, 3))})
    storage = np.full(18, -999.0)
    output = storage[::-2]
    execute = TypedGraphSchedule.execute_arrays
    calls = []

    def checked(schedule, inputs, *args, **kwargs):
        assert kwargs["out"] is output
        calls.append(True)
        return execute(schedule, inputs, *args, **kwargs)

    monkeypatch.setattr(TypedGraphSchedule, "execute_arrays", checked)
    assert getattr(expr, operation)(axis=0, out=output) is output
    np.testing.assert_allclose(output, getattr(x + x, operation)(axis=0), rtol=1e-14)
    np.testing.assert_array_equal(storage[::2], -999)
    assert len(calls) == 1
    assert expr._native_execution_report["output_copy_bytes"] == 0


@pytest.mark.parametrize("explicit_output", [False, True])
def test_native_stored_map_one_request(explicit_output, native_first_runtime, monkeypatch):
    from blosc2.typed_graph import TypedGraphSchedule

    values = np.arange(513, dtype=np.float64) / 256
    source = blosc2.asarray(values, chunks=(100,), blocks=(17,))
    expr = blosc2.lazyexpr("x * x + 1", {"x": source})
    output = blosc2.empty(values.shape, dtype=values.dtype, chunks=(150,), blocks=(31,))
    calls = []
    execute = TypedGraphSchedule.execute_arrays

    def checked(schedule, inputs, *args, **kwargs):
        calls.append(kwargs["out"])
        return execute(schedule, inputs, *args, **kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail("Stored map entered a Python chunk evaluator")

    monkeypatch.setattr(TypedGraphSchedule, "execute_arrays", checked)
    monkeypatch.setattr(blosc2.LazyExpr, "_compute_expr", forbidden)
    result = expr.compute(**({"out": output} if explicit_output else {}))
    assert len(calls) == 1
    assert calls[0] is result
    if explicit_output:
        assert result is output
    np.testing.assert_array_equal(result[:], values * values + 1)
    assert expr._native_execution_report["route"] == "c-blosc2-typed-storage-sink"
    assert expr._native_execution_report["input_materialization_bytes"] == 0
    assert expr._native_execution_report["output_copy_bytes"] == 0


@pytest.mark.parametrize("operation", ["sum", "prod"])
def test_native_reduction_platform_accumulator(operation, native_first_runtime, monkeypatch):
    import blosc2.native_graph as native

    class Numpy32:
        intp = np.int32

        def __getattr__(self, name):
            return getattr(np, name)

    values = np.arange(20, dtype=np.int16) % 2
    expr = blosc2.lazyexpr("x + 1", {"x": blosc2.asarray(values)})
    monkeypatch.setattr(native, "np", Numpy32())
    result = getattr(expr, operation)()
    assert result.dtype == np.dtype("int32")
    assert result == getattr(values + 1, operation)(dtype="int32")
    assert expr._native_execution_report["route"] == "c-blosc2-typed-storage"


@pytest.mark.parametrize("operation", ["mean", "var", "std"])
@pytest.mark.parametrize("stored", [False, True])
def test_native_expression_mask_statistics(operation, stored, native_first_runtime, monkeypatch):
    from blosc2.typed_graph import TypedGraphSchedule

    values = np.arange(24, dtype=np.int32).reshape(4, 6)
    source = blosc2.asarray(values, chunks=(3, 4), blocks=(2, 2)) if stored else values
    limits = np.arange(6, dtype=np.int32)
    expr = blosc2.lazyexpr("x + limits", {"x": source, "limits": 1})
    mask = blosc2.lazyexpr("(x % 3 != 0) & (x >= limits)", {"x": source, "limits": limits})
    expr_bindings = {name: id(value) for name, value in expr.operands.items()}
    mask_bindings = {name: id(value) for name, value in mask.operands.items()}
    mask_values = (values % 3 != 0) & (values >= limits)
    options = {"axis": 1, "keepdims": True, **({"ddof": 1} if operation != "mean" else {})}
    expected = getattr(values + 1, operation)(where=mask_values, **options)
    output = np.empty_like(expected)
    calls = []

    def forbidden(*args, **kwargs):
        pytest.fail("Expression mask entered the Python evaluator")

    def counted(execute):
        def checked(*args, **kwargs):
            calls.append(1)
            return execute(*args, **kwargs)

        return checked

    monkeypatch.setattr(blosc2.LazyExpr, "_compute_expr", forbidden)
    monkeypatch.setattr(blosc2.LazyExpr, "sum", forbidden)
    for name in ("execute", "execute_arrays"):
        monkeypatch.setattr(TypedGraphSchedule, name, counted(getattr(TypedGraphSchedule, name)))
    assert getattr(expr, operation)(where=mask, out=output, **options) is output
    np.testing.assert_allclose(output, expected, rtol=1e-14)
    assert len(calls) == 1
    assert expr._native_execution_report["route"] == typed_graph_route(storage=stored)
    assert {name: id(value) for name, value in expr.operands.items()} == expr_bindings
    assert {name: id(value) for name, value in mask.operands.items()} == mask_bindings
    limits[:] = 2
    assert getattr(expr, operation)(where=mask, out=output, **options) is output
    np.testing.assert_allclose(
        output,
        getattr(values + 1, operation)(where=(values % 3 != 0) & (values >= limits), **options),
        rtol=1e-14,
    )
    assert len(calls) == 2


def test_masked_integer_mean_preserves_out_on_error(native_first_runtime):
    x = blosc2.asarray(np.array([[126, 2, 1], [1, 3, 5]], dtype=np.int16))
    expr = blosc2.lazyexpr("x", {"x": x})
    mask = np.array([[True, True, False], [False, False, False]])
    out = np.full(2, 7.0)
    with np.errstate(invalid="raise"), pytest.raises(FloatingPointError, match="divide"):
        expr.mean(axis=1, dtype="i1", where=mask, out=out)
    np.testing.assert_array_equal(out, [7, 7])
    mask[1, 1] = True
    assert expr.mean(axis=1, dtype="i1", where=mask, out=out) is out
    np.testing.assert_array_equal(out, [-64, 3])


@pytest.mark.parametrize("op", ["var", "std"])
def test_negative_ddof_on_reversed_storage_slice(op, native_first_runtime):
    x = np.arange(60, dtype=np.float64).reshape(6, 10)
    expr = blosc2.lazyexpr("x + 1", {"x": blosc2.asarray(x, chunks=(3, 4), blocks=(2, 3))})
    selection = (slice(None, None, -2), slice(1, None, 3))
    result = getattr(expr, op)(item=selection, axis=1, ddof=-0.5)
    np.testing.assert_allclose(result, getattr(np, op)((x + 1)[selection], axis=1, ddof=-0.5))
    assert expr._native_execution_report["fp_flags"] == 0


def test_wide_text_order_with_partial_record_ties():
    dtype = np.dtype([("name", "U135"), ("seq", "u1")])
    values = np.empty(257, dtype=dtype)
    values["name"] = np.resize(["x" * 130 + "ÿ", "x" * 130 + "Ā", "a", "a"], values.size)
    values["seq"] = np.arange(values.size) % 17
    source = blosc2.asarray(values, chunks=(61,), blocks=(13,))
    result = blosc2.argsort(source, order="name")
    np.testing.assert_array_equal(result[:], np.argsort(values, order="name", kind="stable"))


@pytest.mark.parametrize(
    ("op", "callback"), [("mean", "prefilter"), ("var", "postfilter"), ("std", "prefilter")]
)
def test_statistics_callback_destination(op, callback, native_first_runtime):
    values = np.arange(24, dtype=np.float64).reshape(4, 6)
    output = blosc2.zeros((4,), dtype="f8", cparams={"nthreads": 1}, dparams={"nthreads": 1})
    expr = blosc2.lazyexpr("x", {"x": values})

    @getattr(output.schunk, callback)(np.float64, np.float64)
    def add_one(inputs, result, offset):
        result[:] = inputs + 1

    try:
        assert getattr(expr, op)(axis=1, out=output) is output
        np.testing.assert_allclose(output[:], getattr(np, op)(values, axis=1) + 1)
        assert expr._native_execution_report["route"] == "c-blosc2-typed-resident"
    finally:
        getattr(output.schunk, "remove_" + callback)("add_one")


def test_opposite_endian_integer_record_order():
    dtype = np.dtype([("x", np.dtype("i8").newbyteorder("S")), ("y", np.dtype("u4").newbyteorder("S"))])
    values = np.array([(256, 1), (-1, 0), (-256, 3), (0, 0), (-1, 2**32 - 1), (-1, 256)], dtype=dtype)
    source = blosc2.asarray(values, chunks=(3,), blocks=(2,))
    expected = np.argsort(values, order="x", kind="stable")
    np.testing.assert_array_equal(blosc2.argsort(source, order="x")[:], expected)
    if not blosc2.IS_WASM:
        np.testing.assert_array_equal(blosc2.blosc2_ext._native_order_indices(source, "x", True), expected)


def test_parse_numeric_text_before_native_product():
    data = np.array([["1.5", "2.1", "-3"], ["٤", "４", "+1"]])
    source = blosc2.asarray(data, chunks=(2, 2), blocks=(1, 2))
    np.testing.assert_array_equal(source.prod(axis=1, dtype="f2"), np.prod(data, axis=1, dtype="f2"))
    np.testing.assert_array_equal(source.cumprod(axis=0, dtype="f8"), np.cumprod(data, axis=0, dtype="f8"))
    with pytest.raises(ValueError):
        blosc2.asarray(np.array([b"3", b"invalid"])).prod(dtype="f8")


@pytest.mark.skipif(np.dtype(np.longdouble).itemsize <= 8, reason="longdouble aliases float64")
@pytest.mark.parametrize("dtype", [np.longdouble, np.clongdouble])
def test_extended_precision_map_reduce_and_select(dtype):
    eps = np.finfo(np.longdouble).eps
    data = np.array([[1 + eps, 1, 2], [1, 1 + eps, 1]], dtype=dtype)
    if data.dtype.kind == "c":
        data.imag = [[0, 0, 3], [0, 0, 2]]
    x = blosc2.asarray(data, chunks=(2, 2), blocks=(1, 2))
    expr = x - 1
    np.testing.assert_array_equal(expr.sum(axis=0), [eps, eps, (data[0, 2] - 1) + (data[1, 2] - 1)])
    np.testing.assert_array_equal(expr[::-1, ::2], (data - 1)[::-1, ::2])
    np.testing.assert_array_equal(x.cumsum(axis=1), data.cumsum(axis=1))
    np.testing.assert_array_equal(x[x != 1][:], data[data != 1])
    np.testing.assert_array_equal(blosc2.astype(x, "c16")[:], data.astype("c16"))
    assert expr._native_execution_report["tasks"] == 1


@pytest.mark.skipif(np.dtype(np.longdouble).itemsize <= 8, reason="longdouble aliases float64")
@pytest.mark.parametrize("dtype", [np.longdouble, np.clongdouble])
def test_extended_precision_order(dtype):
    finfo = np.finfo(np.longdouble)
    high = np.longdouble(1) + finfo.eps
    values = np.array([high, 1, high, 1, np.nan, -0.0, 0.0, -finfo.smallest_subnormal] * 50, dtype=dtype)
    if values.dtype.kind == "c":
        values.imag = values.real[::-1]
    for data in (values, values.astype(values.dtype.newbyteorder("S"))):
        stored = blosc2.asarray(data, chunks=(19,), blocks=(7,))
        expected = np.argsort(data, kind="stable")
        np.testing.assert_array_equal(blosc2.argsort(stored)[:], expected)
        if not blosc2.IS_WASM:
            spilled = blosc2.blosc2_ext._native_order_indices(stored, None, True, budget=3072)
            np.testing.assert_array_equal(spilled, expected)


def test_native_resident_record_order(monkeypatch):
    values = np.zeros((2, 9), dtype=[("k", [("r", ">i4"), ("i", "i4")]), ("t", "i4", (2,))])
    values["k"]["r"] = [3, 5, 5, -1, 0, 3, 5, 2, 2]
    values["t"][1, :, 0] = [1, 256, 1, 2, 0, 0, 1, 1, 0]
    view = values[::-1, ::-1]
    stored = blosc2.asarray(view)
    expected = np.argsort(view, order="k", kind="stable")
    monkeypatch.setattr(np, "argsort", lambda *a, **k: pytest.fail("unbound record sort"))
    for array in (view, stored):
        np.testing.assert_array_equal(blosc2.argsort(array, order="k")[:], expected)


@pytest.mark.parametrize("op", ["argsort", "sort"])
def test_ordering_refuses_reopened_input(tmp_path, op):
    values = np.array([(1,), (0,), (0,)], dtype=[("k", "i4")])
    path = tmp_path / "source.b2nd"
    array = blosc2.asarray(values, urlpath=path, mode="w")
    array.create_index(field="k", kind=blosc2.IndexKind.FULL)
    with pytest.raises(ValueError, match="same persisted array"):
        getattr(blosc2, op)(array, order="k", urlpath=path, mode="w")
    np.testing.assert_array_equal(blosc2.open(path)[:], values)


@pytest.mark.parametrize("dtype", ["f2", "M8[D]", "m8[s]", "c16"])
def test_extended_record_order(dtype):
    key = np.dtype(dtype).newbyteorder("S")
    values = np.empty(258, dtype=[("key", key), ("tie", "u1")])
    if key.kind == "c":
        samples = [complex(r, i) for r in (1, -3, np.nan) for i in (0, 4, np.nan)]
    elif key.kind == "f":
        samples = [-np.inf, np.nan, 0.0, -0.0, -3.0, np.inf]
    else:
        samples = [np.iinfo("i8").min, -1, 0, np.iinfo("i8").max, 7]
    values["key"] = np.resize(np.array(samples, dtype=key), values.size)
    values["tie"] = np.arange(values.size) % 17
    source = blosc2.asarray(values, chunks=(19,), blocks=(7,))
    expected = np.argsort(values, order="key", kind="stable")
    np.testing.assert_array_equal(blosc2.argsort(source, order="key")[:], expected)
    if not blosc2.IS_WASM and getattr(blosc2.blosc2_ext, "_extended_order_available", lambda: False)():
        subset = np.arange(values.size - 1, -1, -2, dtype="i8")
        for budget in (2048, 65536):
            actual = blosc2.blosc2_ext._native_order_indices(source, "key", True, subset, budget)
            np.testing.assert_array_equal(
                actual, subset[np.argsort(values[subset], order="key", kind="stable")]
            )


@pytest.mark.parametrize(("xc", "yc"), [((2, 7), (3, 7)), ((2, 4), (3, 3))])
def test_multidimensional_compressed_selection(xc, yc):
    if blosc2.IS_WASM:
        pytest.skip("Requires the multidimensional selection reader")
    values = np.arange(35).reshape(5, 7)
    x = blosc2.asarray(values, chunks=xc, blocks=(1, 3))
    y = blosc2.asarray(values % 3, chunks=yc, blocks=(2, 3))
    expr = x[(x > 5) & (y < 2)]
    expected = values[(values > 5) & (values % 3 < 2)]
    np.testing.assert_array_equal(expr.compute(_use_index=False)[:], expected)
    np.testing.assert_array_equal(expr[:], expected)
    assert expr._native_execution_report["route"] == "compressed-selection"
    assert expr._native_execution_report["selected_items"] == expected.size


@pytest.mark.parametrize(
    "item", [(slice(None, None, -2), slice(8, 1, -2)), (4, slice(None, None, -1)), slice(5, 5)]
)
def test_sliced_field_selection_with_resident_threshold(item):
    if blosc2.IS_WASM:
        pytest.skip("Requires the multidimensional selection reader")
    data = np.zeros((31, 11), dtype=[("x", ">i4"), ("y", "f8")])
    data["x"] = np.arange(data.size).reshape(data.shape) % 17
    data["y"] = np.arange(data.size).reshape(data.shape) + 0.5
    source = blosc2.asarray(data, chunks=(7, 5), blocks=(3, 2))
    threshold = np.arange(11)
    query = (source.fields["x"] > threshold).where(source.fields["y"])
    expected = data["y"][item][(data["x"] > threshold)[item]]
    np.testing.assert_array_equal(query.compute(item=item, chunks=(13,), blocks=(4,))[:], expected)
    assert query._native_execution_report["route"] == "compressed-selection"


@pytest.mark.parametrize("kind", ["f2", "i4", "c8"])
@pytest.mark.parametrize("rows", [0, 6])
def test_scalar_threshold_selection(kind, rows, native_graph_runtime):
    a = np.arange(rows * 10).reshape(rows, 10).astype(kind)
    if kind == "c8":
        a += 1j
    data = blosc2.asarray(a)
    mask = blosc2.lazyexpr("a > z", {"a": data, "z": 2.5})
    expr = mask.where(data)
    np.testing.assert_array_equal(expr.compute()[:], a[a > 2.5])
    assert expr._native_execution_report["route"] == "compressed-selection"
    np.testing.assert_array_equal(expr[::-2], a[::-2][a[::-2] > 2.5])
    if rows:
        both = mask.where(data, 2.5)
        expected = np.where(a > 2.5, a, 2.5)
        np.testing.assert_array_equal(both[::-2], expected[::-2])
        assert both._native_execution_report["route"].startswith("c-blosc2-")


def test_cached_predicate_rebinds_scalar_precision(native_graph_runtime):
    # 1.0001 rounds to 1 in float16. Its extra scalar binding belongs to that call only.
    for dtype in (np.float32, np.float16, np.float32):
        x = np.arange(3, dtype=dtype)
        a = blosc2.asarray(x)
        query = blosc2.lazyexpr("x < 1.0001", {"x": a}).where(a)
        result = query.compute(_use_index=False)
        np.testing.assert_array_equal(result[:], x[x < 1.0001])
        assert query._native_execution_report["route"] == "compressed-selection"


def test_record_selection_with_reduced_field():
    rows = np.zeros(105, dtype=[("x", "i2"), ("y", "f4")])
    rows["x"] = np.arange(len(rows))
    rows["y"] = rows["x"] % 5 - 2
    array = blosc2.asarray(rows, chunks=(19,), blocks=(5,))
    query = array["(y * x.sum()) > 0"]
    np.testing.assert_array_equal(query[:], rows[rows["y"] > 0])
    assert query._native_execution_report["route"] == "compressed-selection"


@pytest.mark.parametrize(
    "op", ["sum", "prod", "min", "max", "argmin", "argmax", "mean", "var", "std", "any", "all"]
)
def test_filtered_reduction_keeps_only_selected_positions(op):
    if blosc2.IS_WASM:
        pytest.skip("Requires the compressed field reader")
    data = np.zeros(103, dtype=[("x", "i4"), ("y", "f8")])
    data["x"] = np.arange(data.size) % 4
    data["y"] = np.arange(data.size) % 9 / 8
    source = blosc2.asarray(data, chunks=(19,), blocks=(5,))
    fields = source.fields
    expr = (fields["x"] > 1).where(fields["y"])
    values = data["y"][data["x"] > 1]
    np.testing.assert_allclose(getattr(expr, op)(), getattr(values, op)())
    assert expr._native_execution_report["route"] == "c-blosc2-typed-sources"
    empty = (fields["x"] > 8).where(fields["y"])
    if op in {"any", "all", "sum", "prod"}:
        assert getattr(empty, op)() == getattr(values[:0], op)()
    else:
        with pytest.raises(ValueError):
            getattr(empty, op)()


def test_compressed_selection_and_subset_ordering(tmp_path):
    keys = np.arange(211) % 19
    records = np.rec.fromarrays([keys, keys % 3], names=["i", "j"])
    array = blosc2.asarray(records, chunks=(17,), blocks=(5,))
    expr = array[array.fields["i"] > 7]
    positions = np.flatnonzero(keys > 7)
    ordered = positions[np.argsort(records.j[positions], kind="stable")]
    np.testing.assert_array_equal(expr.argsort("j").compute()[:], ordered)
    np.testing.assert_array_equal(expr.sort("j").compute()[:], records[ordered])
    path = tmp_path / "selected.b2nd"
    expr.compute(urlpath=path, chunks=(13,), blocks=(4,))
    assert expr._native_execution_report["selected_items"] == len(positions)
    np.testing.assert_array_equal(blosc2.open(path)[:], records[positions])
    assert array[array.fields["i"] > 30].compute().shape == (0,)
    numeric = blosc2.asarray(keys, chunks=(17,), blocks=(5,))
    query = numeric[numeric > 7]
    np.testing.assert_array_equal(query.compute()[:], keys[positions])
    np.testing.assert_array_equal(query.compute()[:], keys[positions])
    assert query._native_execution_report["route"] == "cached-selection"
    bit_query = blosc2.lazyexpr("((x & 3) == 1) ^ (7 < x)", {"x": numeric}).where(numeric)
    np.testing.assert_array_equal(
        bit_query.compute(_use_index=False)[:], keys[((keys & 3) == 1) ^ (keys > 7)]
    )
    assert bit_query._native_execution_report["route"] == "compressed-selection"
    other = blosc2.asarray(keys[::-1], chunks=(11,), blocks=(3,))
    cross_grid = blosc2.lazyexpr("x < y", {"x": numeric, "y": other}).where(numeric)
    np.testing.assert_array_equal(cross_grid.compute(_use_index=False)[:], keys[keys < keys[::-1]])
    assert cross_grid._native_execution_report["route"] == "compressed-selection"
    numeric[:] = 0
    assert query.compute().shape == (0,)
    actual = blosc2.blosc2_ext._native_order_indices(array, ["j", "i"], False, budget=1500)
    np.testing.assert_array_equal(actual, np.lexsort((keys, records.j)))
    text = np.resize(np.array(["a", "a\0b", "𐐷", "Ā", "a"], dtype="U4"), 211)
    records = np.rec.fromarrays([text, keys], names=["s", "i"])
    array = blosc2.asarray(records, chunks=(17,), blocks=(5,))
    actual = blosc2.blosc2_ext._native_order_indices(array, "s", True, budget=1500)
    np.testing.assert_array_equal(actual, np.argsort(records, order="s", kind="stable"))


@pytest.mark.parametrize("mixed", [False, True])
def test_compressed_slice_skips_chunks_on_both_grids(mixed, monkeypatch):
    monkeypatch.setitem(blosc2.ucodecs_registry, 255, ("unrelated", None, None))
    monkeypatch.setitem(blosc2.ufilters_registry, 255, (None, None))
    x = np.arange(360).reshape(18, 20)
    y = np.arange(20)
    a = blosc2.asarray(x, chunks=(5, 7), blocks=(3, 4))
    b = y[::-1] if mixed else blosc2.asarray(y, chunks=(9,), blocks=(4,))
    if mixed:
        y = b
    expr = a + b
    key = (1, slice(5, None, -2))
    np.testing.assert_array_equal(expr[key], (x + y)[key])
    assert list(expr._native_execution_report["source_chunk_decodes"].values()) == ([1] if mixed else [1, 1])
    np.testing.assert_equal(expr.mean(item=key), (x + y)[key].mean())


def test_compound_compressed_selection(native_graph_runtime):
    keys = np.arange(73) % 13
    records = np.rec.fromarrays([keys, np.arange(keys.size)], names=["key", "row"])
    array = blosc2.asarray(records, chunks=(19,), blocks=(7,))
    key = array.fields["key"]
    query = array[~((key < 3) | (key >= 8))]
    expected = records[(keys >= 3) & (keys < 8)]
    np.testing.assert_array_equal(query.compute()[:], expected)
    assert query._native_execution_report["route"] == "compressed-selection"

    numeric = blosc2.asarray(keys, chunks=(19,), blocks=(7,))
    empty = numeric[(numeric > 8) & (numeric < 3)]
    assert empty.compute().shape == (0,)
    assert empty._native_execution_report["route"] == "compressed-selection"
    numeric.create_index(kind=blosc2.IndexKind.FULL)
    indexed = numeric[(numeric >= 3) & (numeric < 8)]
    assert indexed.explain()["will_use_index"]
    np.testing.assert_array_equal(indexed.compute()[:], expected.key)
    assert indexed._native_execution_report["route"] == "indexed-selection"


@pytest.mark.parametrize("op", ["argmin", "argmax"])
def test_selected_argextrema_ties(op):
    values = np.tile([5, 1, 5, 1], (8, 8))
    array = blosc2.asarray(values, chunks=(4, 8), blocks=(2, 4))
    expr = blosc2.lazyexpr("a", {"a": array})
    for key in [(5, slice(1, 8, 2)), (5, slice(7, 0, -2)), (slice(3, 0, -1), slice(7, 3, -1))]:
        for axis in (None, -1):
            got = getattr(expr, op)(item=key, axis=axis, keepdims=True)
            np.testing.assert_array_equal(got, getattr(values[key], op)(axis=axis, keepdims=True))
            assert list(expr._native_execution_report["source_chunk_decodes"].values()) == [1]


@pytest.mark.parametrize("op", ["sum", "prod", "min", "max", "any", "all"])
def test_selected_reduction_reversed_grids(op, monkeypatch):
    values = np.arange(13 * 7, dtype=np.int16).reshape(13, 7) % 17
    array = blosc2.asarray(values, chunks=(5, 4), blocks=(2, 2))
    bias = np.arange(7, dtype=np.int16)[::-1]
    key = (slice(12, 1, -2), slice(6, None, -2))
    kwargs = {"axis": -1, "keepdims": True}
    if op in {"sum", "prod"}:
        kwargs["dtype"] = np.int32
    expected = getattr((values + bias)[key], op)(**kwargs)
    dest = np.empty((len(expected), 2), dtype=expected.dtype)[:, 1:]
    expr = array + bias
    monkeypatch.setattr(blosc2.LazyExpr, "_compute_expr", lambda *a, **k: pytest.fail("legacy reduction"))
    assert getattr(expr, op)(item=key, out=dest, **kwargs) is dest
    np.testing.assert_array_equal(dest, expected)
    assert list(expr._native_execution_report["source_chunk_decodes"].values()) == [6]


def test_string_reduction_binds_current_values_and_slices(monkeypatch):
    import importlib

    x = np.arange(60, dtype=np.float64).reshape(10, 6)
    y = np.arange(1, 7, dtype=np.float64)
    source = blosc2.asarray(x, chunks=(3, 5), blocks=(2, 2))
    expr = blosc2.lazyexpr("(x + y).mean(axis=1)", {"x": x, "y": y})
    nested = blosc2.lazyexpr("sqrt(x.sum(axis=0))", {"x": source})
    scalar = blosc2.lazyexpr("mean(x + y)", {"x": source, "y": y})
    sliced = blosc2.lazyexpr("sum(x[:, 1:] + y[1:], axis=0)", {"x": source, "y": y})
    module = importlib.import_module("blosc2.lazyexpr")
    monkeypatch.setattr(module, "evaluate_expression", lambda *a, **k: pytest.fail("eager evaluation"))
    monkeypatch.setattr(blosc2.NDArray, "__getitem__", lambda *a: pytest.fail("full source read"))
    for offset in (0, 7):
        y += offset
        np.testing.assert_array_equal(expr[:], (x + y).mean(axis=1))
        np.testing.assert_array_equal(scalar[8:1:-2, :3], (x + y)[8:1:-2, :3].mean())
    np.testing.assert_allclose(nested[:2], np.sqrt(x.sum(axis=0))[:2])
    np.testing.assert_array_equal(sliced[:], (x[:, 1:] + y[1:]).sum(axis=0))
    for graph in (expr, scalar, nested, sliced):
        assert graph._native_execution_report["input_materialization_bytes"] == 0


def test_nested_reduction_preserves_numpy_receiver():
    x = np.arange(12.0).reshape(4, 3)
    expr = blosc2.lazyexpr("(x + x).sum(axis=0, dtype='f2')", {"x": x})
    assert expr[:].dtype == np.float16
    np.testing.assert_array_equal(expr[:], (x + x).sum(axis=0, dtype=np.float16))
    expr = blosc2.lazyexpr("(x + x).var(axis=1, ddof=4)", {"x": x})
    with np.errstate(divide="ignore"), pytest.warns(RuntimeWarning, match="Degrees of freedom"):
        assert np.isposinf(expr[:]).all()
    x[0, 0] = 3.75
    expr = blosc2.lazyexpr("(x + x).var(axis=1, dtype='i4')", {"x": x}, evaluation="safe")
    np.testing.assert_array_equal(expr[:], (x + x).var(axis=1, dtype="i4"))
    assert expr._native_execution_report["input_materialization_bytes"] == 0
    expr = blosc2.lazyexpr("(x + x).astype('complex128').sum(axis=0)", {"x": x}, evaluation="safe")
    np.testing.assert_array_equal(expr[:], (x + x).astype("c16").sum(axis=0))
    assert expr._native_execution_report["input_materialization_bytes"] == 0


def test_nested_empty_reductions_follow_the_receiver():
    x = np.empty((3, 0), dtype="f8")
    for op, message in (("mean", "Mean of empty slice"), ("var", "Degrees of freedom")):
        text = f"x.{op}(axis=1)"
        expr = blosc2.lazyexpr(text, {"x": x})
        with pytest.warns(RuntimeWarning, match=message), np.errstate(invalid="ignore"):
            assert np.isnan(expr[:]).all()
        assert expr._native_execution_report["empty_statistic"]
        with pytest.raises(ValueError, match="mean of an empty array"):
            blosc2.lazyexpr(text, {"x": blosc2.asarray(x)})[:]
    y = np.arange(5.0)
    mixed = blosc2.lazyexpr("y - mean(x)", {"x": x, "y": y})
    out = np.full(y.shape, 3.0)
    with pytest.warns(RuntimeWarning, match="Mean of empty"), np.errstate(invalid="raise"):
        with pytest.raises(FloatingPointError, match="divide"):
            mixed.compute(out=out)
    np.testing.assert_array_equal(out, 3.0)
    with pytest.warns(RuntimeWarning, match="Mean of empty"), np.errstate(invalid="ignore"):
        assert np.isnan(mixed[:]).all()
    assert mixed._native_execution_report["stages"] == 2


def test_nested_masked_variance_counts_each_group():
    x = np.array([[1.0, 3.0, 4.0, 0.0], [1.0, 1.0, 0.0, 0.0]])
    expr = blosc2.lazyexpr("x.var(axis=1, where=x>0, ddof=1, dtype='i4')", {"x": x})
    np.testing.assert_array_equal(expr[:], x.var(axis=1, where=x > 0, ddof=1, dtype="i4"))
    assert not expr._native_execution_report["invalid_dof"]
    expr = blosc2.lazyexpr("x.var(axis=1, where=x>0, ddof=3)", {"x": x})
    with np.errstate(divide="ignore", invalid="ignore"), pytest.warns(RuntimeWarning, match="Degrees"):
        np.testing.assert_array_equal(expr[:], [np.inf, np.nan])
    assert expr._native_execution_report["invalid_dof"]


def test_nested_dynamic_result_precision():
    x = np.arange(1, 21, dtype="i4")
    stored = blosc2.asarray(x)
    ratio = blosc2.lazyexpr("x / max(x)", {"x": stored})
    assert ratio.dtype == np.dtype("float32")
    np.testing.assert_array_equal(ratio[:], (x / x.max()).astype(np.float32))
    for dtype in ("i1", "f2"):
        x = np.ones(420, dtype=dtype)
        expr = blosc2.lazyexpr("x - argmax(x)", {"x": x})
        for largest in (3, 411):
            x[largest] = 2
            expected = x - x.argmax()
            result = expr[:]
            assert result.dtype == expected.dtype
            np.testing.assert_array_equal(result, expected)
            assert expr._native_execution_report["route"].startswith("c-blosc2-")
            x[largest] = 1


def test_masked_reduction_pushes_selection_to_both_inputs(monkeypatch):
    values = np.arange(60, dtype=np.int16).reshape(10, 6)
    a = blosc2.asarray(values, chunks=(3, 5), blocks=(2, 2))
    mask = blosc2.asarray(values, chunks=(4, 3), blocks=(3, 2)) % 3 == 2
    expr = blosc2.lazyexpr("a", {"a": a})
    key = (slice(9, 0, -2), slice(5, 0, -2))
    monkeypatch.setattr(blosc2.LazyExpr, "_compute_expr", lambda *a, **k: pytest.fail("legacy reduction"))
    for op in ("sum", "prod", "min", "max"):
        kwargs = (
            {"initial": getattr(np.iinfo(values.dtype), "max" if op == "min" else "min")}
            if op in {"min", "max"}
            else {}
        )
        for item in ((), key):
            expected = getattr(values[item], op)(axis=1, where=values[item] % 3 == 2, **kwargs)
            actual = getattr(expr, op)(item=item, axis=1, where=mask)
            np.testing.assert_array_equal(actual, expected)
            assert len(expr._native_execution_report["source_chunk_decodes"]) == 2


@pytest.mark.parametrize("limit", [None, 96])
def test_proxy_field_map_broadcast_and_selection(native_graph_runtime, limit):
    a = np.arange(35, dtype=np.int32).reshape(5, 7)
    records = np.empty(a.shape, dtype=[("x", a.dtype)])
    records["x"] = a
    proxy = blosc2.Proxy(blosc2.asarray(records, chunks=(2, 4), blocks=(1, 3)), _max_cache_bytes=limit)
    expr = proxy.fields["x"] + a[:1]
    key = (slice(None, None, -2), slice(1, None, 2))
    result = expr.compute(key, chunks=(2, 2), blocks=(1, 2))
    np.testing.assert_array_equal(result[:], (a + a[:1])[key])
    assert expr._native_execution_report["route"] == "c-blosc2-typed-source-sink"
    np.testing.assert_array_equal(expr.sum(item=key, axis=1), (a + a[:1])[key].sum(axis=1))
    assert expr._native_execution_report["route"] == "c-blosc2-typed-sources"
    if limit is not None:
        assert proxy._cache_coordinator.cache_bytes <= limit


def test_proxy_selection_rebinds_and_propagates_read_errors(monkeypatch):
    from blosc2.storage_readers import StorageReader

    data = np.arange(53, dtype=np.int32)
    target = blosc2.asarray(data, chunks=(11,), blocks=(3,))
    proxy = blosc2.Proxy(blosc2.asarray(data[::-1].copy(), chunks=(9,), blocks=(4,)), _max_cache_bytes=96)
    expr = blosc2.lazyexpr("x > 12", {"x": proxy}).where(target)
    np.testing.assert_array_equal(expr.compute()[:], data[data[::-1] > 12])
    assert expr._native_execution_report["route"] == "compressed-selection"

    def fail(*args):
        raise OSError("failed source")

    monkeypatch.setattr(StorageReader, "read", fail)
    with pytest.raises(OSError, match="failed source"):
        expr.compute()


@pytest.mark.parametrize(("dtype", "key"), [("S8", b"b"), ("U8", "b")])
def test_proxy_text_reader_for_map_and_selection(monkeypatch, dtype, key):
    from blosc2.storage_readers import StorageReader

    data = np.asarray(["", "a", "A", "b", "b3", "b1"] * 15, dtype=dtype)
    target = blosc2.asarray(np.arange(data.size), chunks=(11,), blocks=(3,))
    proxy = blosc2.Proxy(blosc2.asarray(data, chunks=(9,), blocks=(3,)), _max_cache_bytes=384)
    expr = blosc2.lazyexpr(f"x > {key!r}", {"x": proxy})
    np.testing.assert_array_equal(expr.compute(item=slice(60, 4, -3))[:], data[60:4:-3] > key)
    assert expr._native_execution_report["route"] == "c-blosc2-typed-source-sink"
    selected = expr.where(target)
    np.testing.assert_array_equal(selected.compute()[:], target[:][data > key])
    assert selected._native_execution_report["route"] == "compressed-selection"

    def fail(*args):
        raise OSError("failed text source")

    monkeypatch.setattr(StorageReader, "read", fail)
    for query in (expr, selected):
        with pytest.raises(OSError, match="failed text source"):
            query.compute()


@pytest.mark.parametrize("evaluation", ["safe", "full"])
def test_logical_array_map_keeps_scalar_control_flow(evaluation, native_graph_runtime):
    from blosc2.expression_graph import expression_evaluation

    data = np.arange(21, dtype="u1")
    values = blosc2.asarray(data, chunks=(8,), blocks=(3,))
    with expression_evaluation(evaluation):
        for expression, expected in (
            ("2 and a", data),
            ("True or (a + 256)", np.ones_like(data, dtype=bool)),
            ("(1 + 1) or a", np.full(data.shape, 2)),
            ("(a > 3) and not (a >= 11)", (data > 3) & (data < 11)),
        ):
            expr = blosc2.lazyexpr(expression, {"a": values})
            assert expr.shape == data.shape
            np.testing.assert_array_equal(expr[:], expected)
            assert expr._native_execution_report["route"].startswith("c-blosc2-")


def test_complex_scalar_and_versioned_sign_use_typed_maps(native_graph_runtime):
    a = np.array([0, 1, -2, 0.125], dtype=np.float32)
    data = blosc2.asarray(a, chunks=(3,), blocks=(2,))
    expr = blosc2.lazyexpr("x + y", {"x": data, "y": 1 + 2j})
    result = expr[:]
    np.testing.assert_array_equal(result, a + (1 + 2j))
    assert result.dtype == (a + (1 + 2j)).dtype
    assert expr._native_execution_report["route"].startswith("c-blosc2-")

    z = np.asarray([1 + 2j, -1 + 0j, -3j, 0], dtype=np.complex64)
    expr = blosc2.sign(blosc2.asarray(z))
    np.testing.assert_allclose(expr[:], np.sign(z), rtol=2e-6)
    assert expr._native_execution_report["route"].startswith("c-blosc2-")


def test_empty_selected_reduction_identities():
    a = blosc2.asarray(np.arange(20).reshape(4, 5))
    expr = blosc2.lazyexpr("a", {"a": a})
    for op, identity in (("sum", 0), ("prod", 1), ("any", False), ("all", True)):
        result = getattr(expr, op)(item=(slice(None), slice(3, 3)), axis=1)
        np.testing.assert_array_equal(result, np.full(4, identity))
        assert list(expr._native_execution_report["source_chunk_decodes"].values()) == [0]


def test_complex_reductions_on_stored_and_resident_sources(monkeypatch):
    values = np.arange(42, dtype=np.float32).reshape(6, 7) / 32
    values = values + 1j * values[:, ::-1]
    stored = blosc2.asarray(values, chunks=(3, 5), blocks=(2, 2))
    key = (slice(None, None, -2), slice(6, 0, -1))
    monkeypatch.setattr(blosc2.LazyExpr, "_compute_expr", lambda *a, **k: pytest.fail("legacy reduction"))
    for data in (values, stored):
        expr = blosc2.lazyexpr("conj(x)", {"x": data})
        np.testing.assert_allclose(expr.sum(axis=1), values.conj().sum(axis=1))
        for op in ("sum", "prod", "mean"):
            result = getattr(expr, op)(item=key, dtype=np.complex128, axis=1)
            np.testing.assert_allclose(result, getattr(values.conj()[key], op)(dtype=np.complex128, axis=1))
            assert result.dtype == np.complex128
            assert expr._native_execution_report["route"] == "c-blosc2-typed-sources"


def test_complex_map_and_real_moments_with_explicit_dtype_alias_name():
    x = np.array([[1 + 1j, 3 + 3j], [3j, 1j]], dtype=np.complex64)
    bias = np.array([3j, 2j], dtype=np.complex64)
    expr = blosc2.lazyexpr("x + b1", {"x": blosc2.asarray(x), "b1": bias})
    np.testing.assert_array_equal(expr[:], x + bias)
    result = expr.var(axis=1)
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, (x + bias).var(axis=1))
    assert expr._native_execution_report["route"] == "c-blosc2-typed-sources"


def test_wide_mixed_slice_reuses_inner_chunk_stripe():
    values = np.arange(128 * 257, dtype=np.int16).reshape(128, 257)
    source = blosc2.asarray(values, chunks=(31, 57), blocks=(7, 13))
    resident = values[:, ::-1].copy()[:, ::-1]
    expr = source + resident
    key = (slice(3, None, 2), slice(250, None, -3))
    for _ in range(2):
        np.testing.assert_array_equal(expr[key], (values + resident)[key])
        report = expr._native_execution_report
        assert max(report["source_chunk_decodes"].values()) <= source.schunk.nchunks
        resident += 1
    np.testing.assert_allclose(expr.mean(item=key, axis=1), (values + resident)[key].mean(axis=1))


@pytest.mark.parametrize("blocks", [8192, 1023])
def test_compressed_selection_reports_bounded_reads(blocks):
    values = np.arange(32771, dtype=np.int32)
    source = blosc2.asarray(values, chunks=(8192,), blocks=(blocks,))
    other = blosc2.asarray(values % 3, chunks=(4097,), blocks=(1000,))
    expr = source[(source > 200) & (other < 2)]
    result = expr.compute(_use_index=False)
    np.testing.assert_array_equal(result[:], values[(values > 200) & (values % 3 < 2)])
    report = expr._native_execution_report
    assert report["source_chunk_decodes"] == source.schunk.nchunks + other.schunk.nchunks
    assert report["decode_buffer_bytes"] == source.schunk.chunksize + other.schunk.chunksize
    assert 0 < report["decoded_bytes"] < 1024**2
    assert report["reader_metadata_bytes"] > 0


def test_selected_mean_stages_strided_and_aliased_outputs(monkeypatch):
    import importlib

    values = np.arange(120, dtype=np.float64).reshape(10, 12)
    source = blosc2.asarray(values, chunks=(3, 5), blocks=(2, 3))
    expr = source + values
    key = (slice(1, 9, 2), slice(None, None, -2))
    expected = (values + values)[key].mean(axis=1, keepdims=True)
    out = values[:4, :1]

    def forbidden(*args, **kwargs):
        pytest.fail("Selected mean entered Python reduction")

    monkeypatch.setattr(importlib.import_module("blosc2.lazyexpr"), "chunked_eval", forbidden)
    assert expr.mean(item=key, axis=1, keepdims=True, out=out) is out
    np.testing.assert_array_equal(out, expected)
    assert "source_chunk_decodes" in expr._native_execution_report


def test_compressed_selection_reuses_schedule_with_current_values(monkeypatch):
    from blosc2 import native_graph

    values = np.arange(73, dtype=np.int32)
    source = blosc2.asarray(values, chunks=(19,), blocks=(7,))
    other = blosc2.asarray(values % 3, chunks=(17,), blocks=(8,))
    expr = source[(source > 20) & (other < 2)]
    expr.compute(_use_index=False)

    def forbidden(*args, **kwargs):
        pytest.fail("Selection rebuilt its cached numerical plan")

    with monkeypatch.context() as patcher:
        patcher.setattr(native_graph, "_compile_reduction_plan", forbidden)
        other[:] = 2 - values % 3
        result = expr.compute(_use_index=False)
        np.testing.assert_array_equal(result[:], values[(values > 20) & (2 - values % 3 < 2)])
    expr.operands = dict(reversed(list(expr.operands.items())))
    result = expr.compute(_use_index=False)
    np.testing.assert_array_equal(result[:], values[(values > 20) & (2 - values % 3 < 2)])


def test_selected_mean_diagnostics_precede_output():
    values = np.ones((8, 12))
    source = blosc2.asarray(values, chunks=(3, 5), blocks=(2, 3))
    values[3, 5] = 0
    expr = source / values
    out = np.full(4, 17.0)
    with np.errstate(divide="raise"), pytest.raises(FloatingPointError):
        expr.mean(item=(slice(1, None, 2), slice(None)), axis=1, out=out)
    np.testing.assert_array_equal(out, 17)


@pytest.mark.parametrize("mask_kind", ["resident", "compressed", "expression"])
def test_masked_selected_mean_binds_mask_geometry(mask_kind, monkeypatch, native_graph_runtime):
    import importlib

    values = np.arange(77, dtype=np.float64).reshape(7, 11)
    source = blosc2.asarray(values, chunks=(3, 4), blocks=(2, 3))
    mask_values = (values > 30) & (values < 70)
    if mask_kind == "resident":
        backing = np.zeros((7, 22), dtype=bool)
        backing[:, ::2] = mask_values
        mask = backing[:, ::2]
    elif mask_kind == "compressed":
        mask = blosc2.asarray(mask_values, chunks=(2, 3), blocks=(1, 2))
    else:
        mask = (source > 30) & (source < 70)
    key = (slice(6, 0, -2), slice(10, None, -2))
    expected = (values + values)[key].mean(axis=1, keepdims=True, where=mask_values[key])
    expr = source + values
    out = values[:3, :1]

    def forbidden(*args, **kwargs):
        pytest.fail("Masked selected mean entered Python reduction")

    monkeypatch.setattr(importlib.import_module("blosc2.lazyexpr"), "chunked_eval", forbidden)
    assert expr.mean(item=key, axis=1, keepdims=True, where=mask, out=out) is out
    np.testing.assert_array_equal(out, expected)
    assert "source_chunk_decodes" in expr._native_execution_report


def test_masked_extrema_gather_once_per_tile(native_graph_runtime):
    values = np.arange(129 * 67, dtype=np.float64).reshape(129, 67)
    mask = values % 2 == 1
    values[~mask] = np.nan
    array = blosc2.asarray(values, chunks=(31, 29), blocks=(7, 9))
    expr = blosc2.lazyexpr("x", {"x": array})
    key = (slice(None, None, -1), slice(1, None))
    actual = expr.min(item=key, where=mask, initial=np.inf)
    assert actual == values[key][mask[key]].min()
    report = expr._native_execution_report
    assert report["read_calls"] == report["tiles"]
    assert report["read_items"] == mask[key].sum()
    np.testing.assert_array_equal(mask, ~np.isnan(values))


def test_masked_selected_integer_mean_saturates_only_selected_lanes(native_graph_runtime):
    values = np.array([[300.0, np.nan, 1.0, 1e30, -1e30], [np.inf, -np.inf, 127.0, 1.0, np.nan]])
    mask = np.array([[True, False, True, False, False], [False, False, True, True, False]])
    source = blosc2.asarray(values, chunks=(1, 3), blocks=(1, 2))
    expr = blosc2.lazyexpr("x", {"x": source})
    key = (slice(None), slice(None, None, -1))
    out = np.full(2, 17.0)
    with np.errstate(invalid="raise"), pytest.raises(FloatingPointError):
        expr.mean(item=key, axis=1, dtype="int8", where=mask, out=out)
    np.testing.assert_array_equal(out, 17)
    with np.errstate(invalid="ignore"):
        np.testing.assert_array_equal(expr.mean(item=key, axis=1, dtype="int8", where=mask), [-64.0, -64.0])
    mask[0, 0] = False
    with np.errstate(invalid="raise"):
        np.testing.assert_array_equal(expr.mean(item=key, axis=1, dtype="int8", where=mask), [1.0, -64.0])


def test_masked_selected_empty_group_diagnostics_precede_output(native_graph_runtime):
    values = np.arange(8, dtype=np.float64).reshape(2, 4)
    source = blosc2.asarray(values, chunks=(1, 3), blocks=(1, 2))
    mask = blosc2.asarray(np.array([[False] * 4, [True] * 4]), chunks=(2, 2))
    expr = blosc2.lazyexpr("x", {"x": source})
    key = (slice(None), slice(None, None, -1))
    out = np.full(2, 17.0)
    with np.errstate(invalid="raise"), pytest.raises(FloatingPointError):
        expr.mean(item=key, axis=1, where=mask, out=out)
    np.testing.assert_array_equal(out, 17)
    with np.errstate(invalid="ignore"):
        assert expr.mean(item=key, axis=1, where=mask, out=out) is out
    np.testing.assert_array_equal(out, [np.nan, 5.5])


@pytest.mark.parametrize(("operation", "dtype"), [("var", "float32"), ("std", "float64")])
def test_selected_moments_stage_masked_alias_outputs(operation, dtype, monkeypatch, native_graph_runtime):
    import importlib

    values = np.arange(120, dtype=dtype).reshape(10, 12)
    source = blosc2.asarray(values, chunks=(3, 5), blocks=(2, 3))
    expr = source + values
    mask_values = values % 3 != 0
    mask = blosc2.asarray(mask_values, chunks=(4, 3), blocks=(2, 2))
    key = (slice(1, 9, 2), slice(None, None, -2))
    expected = getattr(np, operation)(
        (values + values)[key], axis=1, keepdims=True, ddof=1, where=mask_values[key]
    )
    out = values[:4, :1]

    def forbidden(*args, **kwargs):
        pytest.fail("Selected moments entered Python reduction")

    monkeypatch.setattr(importlib.import_module("blosc2.lazyexpr"), "chunked_eval", forbidden)
    assert getattr(expr, operation)(item=key, axis=1, keepdims=True, ddof=1, where=mask, out=out) is out
    np.testing.assert_allclose(out, expected, rtol=2e-6)
    assert "source_chunk_decodes" in expr._native_execution_report


@pytest.mark.parametrize("operation", ["var", "std"])
def test_selected_moments_diagnostics_precede_output(operation):
    values = np.ones((8, 12))
    source = blosc2.asarray(values, chunks=(3, 5), blocks=(2, 3))
    values[3, 5] = 0
    expr = source / values
    out = np.full(4, 17.0)
    with np.errstate(divide="raise", invalid="raise"), pytest.raises(FloatingPointError):
        getattr(expr, operation)(item=(slice(1, None, 2), slice(None)), axis=1, out=out)
    np.testing.assert_array_equal(out, 17)


@pytest.mark.parametrize("stored", [False, True])
def test_range_masked_float_integer_mean(stored, native_graph_runtime):
    x = np.array([3.75, 120.5, 101.5, -12.75, np.nan, np.inf, -np.inf, 1e30])
    source = blosc2.asarray(x, chunks=(3,), blocks=(2,)) if stored else x
    expr = blosc2.lazyexpr("x", {"x": source})
    mask = blosc2.lazyexpr("(v >= -100) & (v <= 125)", {"v": source})
    expected = x[:4].astype("int8").sum(dtype="int8") / 4
    with np.errstate(invalid="raise"):
        np.testing.assert_equal(expr.mean(dtype="int8", where=mask), expected)
    assert expr._native_execution_report["route"] == typed_graph_route(storage=stored)


@pytest.mark.parametrize("stored", [False, True])
def test_saturating_float_integer_mean(stored, native_graph_runtime):
    values = np.array([[300.0, np.nan, np.inf], [127.0, 1.0, -np.inf]])
    source = blosc2.asarray(values, chunks=(1, 2), blocks=(1, 1)) if stored else values
    expr = blosc2.lazyexpr("x", {"x": source})
    mask = np.array([[True, True, False], [True, True, False]])
    out = np.full(2, 42.0)
    with np.errstate(invalid="raise"), pytest.raises(FloatingPointError, match="cast"):
        expr.mean(axis=1, dtype="int8", where=mask, out=out)
    np.testing.assert_array_equal(out, [42, 42])
    calls = []
    with np.errstate(invalid="call", call=lambda *args: calls.append(args)):
        assert expr.mean(axis=1, dtype="int8", where=mask, out=out) is out
    np.testing.assert_array_equal(out, [63.5, -64])
    assert calls == [("invalid value", 8)]
    assert expr._native_execution_report["route"] == typed_graph_route(storage=stored)


@pytest.mark.parametrize("chunk", [2, 12])
def test_integer_mean_calls_invalid_handler_once(chunk, native_graph_runtime):
    values = np.full(12, np.inf)
    expr = blosc2.lazyexpr("x", {"x": blosc2.asarray(values, chunks=(chunk,), blocks=(1,))})
    calls = []
    with np.errstate(invalid="call", call=lambda *args: calls.append(args)):
        np.testing.assert_equal(expr.mean(dtype="int32"), -1.0)
    assert calls == [("invalid value", 8)]


def test_saturating_mean_public_spellings(native_graph_runtime):
    source = blosc2.asarray(np.array([300, np.nan], dtype=np.float32), chunks=(1,), blocks=(1,))
    for mean in (
        source.mean,
        lambda **kwargs: blosc2.mean(source, **kwargs),
        lambda **kw: np.mean(source, **kw),
    ):
        with np.errstate(invalid="warn"), pytest.warns(RuntimeWarning, match="cast") as seen:
            np.testing.assert_equal(mean(dtype="int8"), 63.5)
        assert len(seen) == 1

    expr = blosc2.lazyexpr("x - 300", {"x": source})
    with np.errstate(invalid="warn"), pytest.warns(RuntimeWarning, match="cast") as seen:
        np.testing.assert_equal(expr.mean(dtype="uint64"), 0.0)
    assert len(seen) == 1
    assert expr._native_execution_report["map_calls"] > 0


def test_saturating_mean_over_reversed_compressed_slice(native_graph_runtime):
    values = np.array([[300.0, np.inf, np.nan, np.inf], [127.0, np.nan, 1.0, np.nan]])
    source = blosc2.asarray(values, chunks=(1, 2), blocks=(1, 1))
    expr = blosc2.lazyexpr("x", {"x": source})
    item = (slice(None, None, -1), slice(2, None, -2))
    out = np.full(2, 42.0)
    with np.errstate(invalid="raise"), pytest.raises(FloatingPointError, match="cast"):
        expr.mean(axis=1, dtype="int8", item=item, out=out)
    np.testing.assert_array_equal(out, 42.0)
    with pytest.warns(RuntimeWarning, match="cast") as seen:
        assert expr.mean(axis=1, dtype="int8", item=item, out=out) is out
    np.testing.assert_array_equal(out, [-64, 63.5])
    assert len(seen) == 1
    assert expr._native_execution_report["route"] == "c-blosc2-typed-sources"


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_complex_scan_order_across_chunks(dtype, native_graph_runtime):
    rng = np.random.default_rng(42)
    values = (rng.normal(0.98, 0.07, (7, 53)) + 1j * rng.normal(0, 0.12, (7, 53))).astype(dtype)
    values[0, :2] = [complex(0, -0.0), -1]
    source = blosc2.asarray(values, chunks=(3, 13), blocks=(2, 4))
    expr = blosc2.lazyexpr("x", {"x": source})
    output = blosc2.empty(values.shape, dtype=dtype, chunks=(2, 8), blocks=(1, 3))
    for op, reference in ((expr.cumulative_sum, np.cumsum), (expr.cumulative_prod, np.cumprod)):
        for axis in (0, 1):
            assert op(axis=axis, out=output) is output
            assert output[:].tobytes() == reference(values, axis=axis).tobytes()
            assert expr._native_execution_report["route"] == "c-blosc2-typed-storage-sink"


def test_complex_scalar_binding_for_mean_and_scan(native_graph_runtime):
    x = np.array([1 + 1j, -3 + 2j], np.complex64)
    source = blosc2.asarray(x, chunks=(1,), blocks=(1,))
    factor = np.complex64(1 - 2j)
    expr = blosc2.lazyexpr("conj(x)*s", {"x": source, "s": factor})
    np.testing.assert_equal(expr.mean(), np.mean(np.conj(x) * factor))
    assert expr._native_execution_report["route"] == "c-blosc2-typed-storage"
    np.testing.assert_array_equal(expr.cumulative_sum(), np.cumsum(np.conj(x) * factor))
    assert expr._native_execution_report["route"] == "c-blosc2-typed-storage"


def test_complex_division_reports_map_diagnostics_before_publishing(native_graph_runtime):
    import warnings

    x = np.array([complex(1e308, 1e308), 1 + 1j, 0j, 3j])
    y = np.array([complex(1e308, 1e308), 0j, 0j, 1e-310j])
    expr = blosc2.lazyexpr("x/y", {"x": blosc2.asarray(x, chunks=(2,), blocks=(1,)), "y": y})
    with warnings.catch_warnings(record=True) as baseline, np.errstate(all="warn"):
        warnings.simplefilter("always")
        expected = np.cumsum(x / y)
    with warnings.catch_warnings(record=True) as actual, np.errstate(all="warn"):
        warnings.simplefilter("always")
        np.testing.assert_array_equal(expr.cumulative_sum(), expected)
    assert [str(w.message) for w in actual] == [str(w.message) for w in baseline]
    assert expr._native_execution_report["route"] == "c-blosc2-typed-storage"
    out = np.full(x.shape, 3j, dtype=x.dtype)
    with np.errstate(all="raise"), pytest.raises(FloatingPointError, match="divide"):
        expr.cumulative_sum(out=out)
    np.testing.assert_array_equal(out, np.full_like(out, 3j))


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
def test_complex_maps_with_scalars_and_checked_destinations(native_graph_runtime, dtype):
    values = (np.arange(35).reshape(7, 5) + 1j).astype(dtype)
    x = blosc2.asarray(values, chunks=(3, 5), blocks=(2, 2))
    expr = blosc2.lazyexpr("x * 1.25 + 2j", {"x": x})
    expected = values * 1.25 + 2j
    result = expr.compute(chunks=(4, 3), blocks=(2, 2))
    assert result.dtype == values.dtype
    np.testing.assert_array_equal(result[:], expected)
    assert expr._native_execution_report["route"] == "c-blosc2-typed-storage-sink"
    np.testing.assert_array_equal(expr.sum(axis=1), expected.sum(axis=1))
    projected = blosc2.lazyexpr("real(x)", {"x": x})
    scan = projected.cumulative_sum(axis=0, item=slice(None, None, -2))
    np.testing.assert_array_equal(scan, values.real[::-2].cumsum(axis=0))
    assert projected._native_execution_report["route"].startswith("c-blosc2-typed")

    x[-1, -1] = 1000 + 0j
    overflow = blosc2.lazyexpr("exp(x) - x", {"x": x})
    with np.errstate(over="warn"), pytest.warns(RuntimeWarning, match="overflow encountered in exp"):
        overflow.compute(chunks=(4, 3), blocks=(2, 2))
    with np.errstate(over="raise"), pytest.raises(FloatingPointError, match="overflow encountered in exp"):
        overflow.compute(out=result)
    np.testing.assert_array_equal(result[:], expected)


def test_named_scalar_precision_in_native_maps(native_graph_runtime):
    real = blosc2.asarray(np.arange(4, dtype=np.float32))
    assert (real + float("nan"))[:].dtype == np.float32
    assert (real + np.float64(np.nan))[:].dtype == (
        np.arange(4, dtype=np.float32) + np.float64(np.nan)
    ).dtype
    values = np.array([1 + 2j, -1 + 3j], dtype=np.complex64)
    x = blosc2.asarray(values, chunks=(1,), blocks=(1,))
    for fill in (float("inf"), np.float64(1.25)):
        expr = blosc2.lazyexpr("where(real(x) > 0, x, fill)", {"x": x, "fill": fill})
        expected = np.where(values.real > 0, values, fill)
        np.testing.assert_array_equal(expr[:], expected, strict=True)
        assert expr._native_execution_report["route"].startswith("c-blosc2-")
    expr = blosc2.lazyexpr("x == a", {"x": x, "a": float("nan")})
    assert expr.sum() == 0
    assert expr._native_execution_report["route"].startswith("c-blosc2-")

    branches = blosc2.lazyexpr("where(real(x) > 0, a, -a)", {"x": x, "a": np.float64(1.25)})
    np.testing.assert_array_equal(branches[:], [1.25, -1.25], strict=True)

    expr = blosc2.lazyexpr("x == a", {"x": x, "a": 1e100})
    out = np.full(values.shape, 7, dtype=np.int64)
    if np.lib.NumpyVersion(np.__version__) >= "2.0.0":
        with np.errstate(over="raise"), pytest.raises(FloatingPointError):
            expr.cumulative_sum(axis=0, out=out)
        np.testing.assert_array_equal(out, 7)
    with np.errstate(over="ignore"):
        np.testing.assert_array_equal(expr.cumulative_sum(axis=0), [0, 0])


def test_complex_exp_maps_mean_and_scan(native_graph_runtime, monkeypatch):
    from blosc2 import native_graph

    values = np.array([[0.5j, 1 + 1j, 0.5 - 1j], [0.25, 0.25j, 0.75 + 0.25j]])
    source = blosc2.asarray(values, chunks=(1, 2), blocks=(1, 1))
    expr = blosc2.lazyexpr("exp(conj(x))", {"x": source})
    mapped = np.exp(np.conj(values))
    execute = native_graph.compute_native_graph
    requests = []

    def record(*args, **kwargs):
        requests.append(kwargs["prepared"])
        return execute(*args, **kwargs)

    monkeypatch.setattr(native_graph, "compute_native_graph", record)
    np.testing.assert_allclose(expr.mean(axis=1), mapped.mean(axis=1), rtol=4e-15, atol=1e-15)
    assert len(requests) == 1
    assert expr._native_execution_report["route"] == "c-blosc2-typed-storage"
    np.testing.assert_allclose(expr.cumulative_sum(axis=1), mapped.cumsum(axis=1), rtol=4e-15, atol=1e-15)
    assert len(requests) == 2
    assert expr._native_execution_report["complex_map_ops"] == 0x86


def test_complex_exp_reports_overflow_before_invalid_accumulation(native_graph_runtime):
    values = np.array([1000 + 0j, 1000 + np.pi * 1j])
    expr = blosc2.lazyexpr("exp(x)", {"x": blosc2.asarray(values, chunks=(1,), blocks=(1,))})
    out = np.full_like(values, 3j)
    with np.errstate(over="warn", invalid="warn"), pytest.warns(RuntimeWarning) as seen:
        assert expr.cumulative_sum(out=out) is out
    assert [str(w.message) for w in seen] == [
        "overflow encountered in exp",
        "invalid value encountered in accumulate",
    ]
    assert expr._native_execution_report["route"] == "c-blosc2-typed-storage"
    out.fill(3j)
    with np.errstate(over="raise"), pytest.raises(FloatingPointError, match="exp"):
        expr.cumulative_sum(out=out)
    np.testing.assert_array_equal(out, 3j)
    mean_out = np.array(3j)
    with np.errstate(over="raise"), pytest.raises(FloatingPointError, match="exp"):
        expr.mean(out=mean_out)
    np.testing.assert_array_equal(mean_out, 3j)


def test_complex_mean_masked_groups(native_graph_runtime):
    values = np.array([[1 + 2j, np.nan], [3 - 1j, 6j]], np.complex64)
    source = blosc2.asarray(values, chunks=(1, 2), blocks=(1, 1))
    mask = np.array([[True, False], [True, True]])
    expr = blosc2.lazyexpr("x", {"x": source})
    out = np.empty((2, 1), dtype=values.dtype)
    assert expr.mean(axis=1, keepdims=True, where=blosc2.asarray(mask), out=out) is out
    np.testing.assert_array_equal(out, values.mean(axis=1, keepdims=True, where=mask))
    assert expr._native_execution_report["route"] == "c-blosc2-typed-storage"
    mask[:] = False
    with pytest.raises(ValueError, match="mean of an empty array"):
        expr.mean(where=mask, keepdims=True)
    with np.errstate(invalid="raise"), pytest.raises(FloatingPointError, match="divide"):
        expr.mean(axis=1, keepdims=True, where=mask, out=out)
    np.testing.assert_array_equal(out[:, 0], [1 + 2j, 1.5 + 2.5j])


def test_degenerate_group_moments_preserve_diagnostics(native_graph_runtime):
    if not getattr(blosc2.blosc2_ext, "_b2nd_exec_degenerate_ddof_available", lambda: False)():
        pytest.skip("Requires signed moment denominators")
    expr = blosc2.lazyexpr("x", {"x": blosc2.asarray([[1.0, 1.0], [1.0, 2.0]])})
    with pytest.warns(RuntimeWarning) as warnings_seen:
        result = expr.var(axis=1, ddof=2)
    assert [str(w.message) for w in warnings_seen] == [
        "divide by zero encountered in divide",
        "invalid value encountered in divide",
    ]
    np.testing.assert_array_equal(result, [np.nan, np.inf])
    assert expr._native_execution_report["route"] == "c-blosc2-typed-storage"
    out = np.full(2, 9.0)
    with np.errstate(invalid="raise"), pytest.raises(FloatingPointError, match="sqrt"):
        expr.std(axis=1, ddof=3, out=out)
    np.testing.assert_array_equal(out, 9.0)
    result = expr.var(axis=1, ddof=3)
    np.testing.assert_array_equal(result, [-0.0, -0.5])
    assert np.signbit(result[0])


def test_complex_mean_checked_precision(native_graph_runtime, monkeypatch):
    from blosc2 import native_graph

    monkeypatch.setattr(native_graph, "_CHECKED_OUTPUT_STAGING_BYTES", 1)
    if not getattr(blosc2.blosc2_ext, "_b2nd_exec_narrowed_complex_scan_available", lambda: False)():
        pytest.skip("Requires precision-changing complex means")
    x = blosc2.asarray(np.array([1e100, 1j], dtype="complex128"))
    e = blosc2.lazyexpr("x", {"x": x})
    with pytest.warns(RuntimeWarning) as seen:
        e.mean(dtype="complex64")
    assert [str(w.message) for w in seen] == [
        "overflow encountered in reduce",
        "invalid value encountered in divide",
    ]
    dest = np.zeros((), dtype=np.complex64)
    assert e.mean(dtype="complex64", where=np.array([False, True]), out=dest) is dest
    assert dest == 1j
    assert e._native_execution_report["route"] == "c-blosc2-typed-storage"


def test_checked_scan_spilled_output(native_graph_runtime, monkeypatch):
    from blosc2 import native_graph

    if not getattr(blosc2.blosc2_ext, "_b2nd_exec_narrowed_complex_scan_available", lambda: False)():
        pytest.skip("Requires precision-changing complex scans")
    monkeypatch.setattr(native_graph, "_CHECKED_OUTPUT_STAGING_BYTES", 1)
    values = np.array([3j, 2, 1e100], dtype=np.complex128)
    source = blosc2.asarray(values)
    expr = blosc2.lazyexpr("x", {"x": source})
    for dest in (np.zeros(3, dtype=np.complex64), blosc2.zeros(3, dtype=np.complex64)):
        with np.errstate(over="raise"), pytest.raises(FloatingPointError, match="cast"):
            expr.cumulative_sum(dtype=np.complex64, out=dest)
        np.testing.assert_array_equal(dest[:], 0)
        with pytest.warns(RuntimeWarning, match="cast"):
            assert expr.cumulative_sum(dtype=np.complex64, out=dest) is dest
        np.testing.assert_array_equal(dest[:], [3j, 2 + 3j, np.inf + 3j])


def test_complex_product_overflow_uses_numpy_order(native_graph_runtime):
    values = np.array([complex(1e38, 2e38), 10 + 3j], dtype=np.complex64)
    with np.errstate(over="ignore", invalid="ignore"):
        expected = np.cumprod(values)
        for chunk in (1, 2):
            source = blosc2.asarray(values, chunks=(chunk,), blocks=(1,))
            result = source.cumulative_prod()
            np.testing.assert_array_equal(result.real, expected.real)
            np.testing.assert_array_equal(result.imag, expected.imag)


def test_mapped_complex_overflow_before_mask_and_output(native_graph_runtime):
    if not blosc2.blosc2_ext._b2nd_exec_mapped_complex_available():
        pytest.skip("Requires native mapped complex arithmetic")
    values = np.array([1e30j, 2j, 3j], dtype=np.complex64)
    expr = blosc2.lazyexpr("x*x", {"x": blosc2.asarray(values, chunks=(2,), blocks=(1,))})
    mask = np.array([False, True, True])
    with pytest.warns(RuntimeWarning, match="overflow encountered in multiply"):
        assert expr.mean(where=mask) == -6.5
    output = np.full(values.shape, 7j, dtype=np.complex64)
    with np.errstate(over="raise"), pytest.raises(FloatingPointError, match="multiply"):
        expr.cumulative_sum(out=output)
    np.testing.assert_array_equal(output, 7j)


@pytest.mark.parametrize("operation", ["mean", "var", "std"])
def test_empty_masked_axis_runs_natively(operation, native_graph_runtime):
    x = blosc2.asarray(np.empty((0, 3)))
    expr = blosc2.lazyexpr("x", {"x": x})
    mask = np.empty(x.shape, dtype=bool)
    out = np.full((1, 3), 9.0)
    with np.errstate(invalid="raise"), pytest.raises(FloatingPointError, match="divide"):
        getattr(expr, operation)(axis=0, where=mask, keepdims=True, out=out)
    np.testing.assert_array_equal(out, 9.0)
    with pytest.warns(RuntimeWarning, match="invalid value encountered in divide"):
        assert getattr(expr, operation)(axis=0, where=mask, keepdims=True, out=out) is out
    np.testing.assert_array_equal(np.isnan(out), True)
    assert expr._native_execution_report["route"] == "c-blosc2-typed-storage"


def test_nullable_and_nested_where_use_one_native_request(native_graph_runtime, monkeypatch):
    values = np.array([3, np.iinfo("int64").min, 5, 1, 7], dtype=np.int64)
    x = blosc2.asarray(values, chunks=(3,), blocks=(2,))
    expr = (x == np.iinfo("int64").min).where(np.nan, (x > 3).where(2.5, x + 1.0))
    expected = np.array([4.0, np.nan, 2.5, 2.0, 2.5])

    def forbidden(*args, **kwargs):
        pytest.fail("A selection replayed the Python chunk evaluator")

    monkeypatch.setattr(blosc2.LazyExpr, "_compute_expr", forbidden)
    np.testing.assert_array_equal(expr[::-1], expected[::-1])
    np.testing.assert_array_equal(expr.compute()[:], expected)
    assert np.isnan(expr.sum())
    assert expr._native_execution_report["route"] == "c-blosc2-typed-storage"
    np.testing.assert_array_equal(expr.cumsum(), expected.cumsum())
    x[1] = 4
    np.testing.assert_array_equal(expr[:], [4, 2.5, 2.5, 2, 2.5])


@pytest.mark.parametrize("dtype", ["U4", "S4"])
def test_text_truth_reduction(dtype, native_graph_runtime):
    a = blosc2.asarray(np.array([["", "x"], ["a", "b"], ["", ""]], dtype=dtype))
    expr = blosc2.lazyexpr("a", {"a": a})
    np.testing.assert_array_equal(expr.any(axis=1), [True, True, False])
    np.testing.assert_array_equal(expr.all(axis=1), [False, True, False])
    assert expr._native_execution_report["route"] == "c-blosc2-typed-sources"


@pytest.mark.parametrize("stored", [False, True])
def test_swapped_complex_reduction_casts_after_execution(stored, native_graph_runtime):
    values = np.array([[1 + 2j, 2j], [3j, 7j]], dtype=np.dtype("c16").newbyteorder("S"))
    a = blosc2.asarray(values) if stored else values
    expr = blosc2.lazyexpr("a", {"a": a}, eval_kwargs={"casting": "unsafe"})
    out = blosc2.empty(2, dtype="c8") if stored else np.empty(2, dtype="c8")
    assert expr.sum(axis=1, out=out) is out
    np.testing.assert_array_equal(out[:], values.sum(axis=1))
    assert expr._native_execution_report["route"] == "c-blosc2-typed-sources"


def test_masked_moments_degenerate_output(native_graph_runtime):
    values = np.array([[2, 2], [1, 2]], dtype=np.float32)
    expr = blosc2.lazyexpr("a", {"a": blosc2.asarray(values)})
    out = np.full(2, 42.0)
    with np.errstate(invalid="raise"), pytest.raises(FloatingPointError, match="sqrt"):
        expr.std(axis=1, ddof=3, where=values > 0, out=out)
    np.testing.assert_array_equal(out, 42)
    assert expr.var(axis=1, ddof=3, where=values > 0, out=out) is out
    np.testing.assert_equal(out, [-0.0, -0.5])
    assert expr._native_execution_report["route"].startswith("c-blosc2-")


@pytest.mark.parametrize("operation", ["std", "var"])
def test_nonfinite_correction_is_an_explicit_native_stage(operation, native_graph_runtime):
    a = blosc2.asarray(np.arange(20, dtype="f4").reshape(4, 5), chunks=(3, 4), blocks=(2, 2))
    expr = blosc2.lazyexpr("a", {"a": a})
    for ddof, expected in ((np.nan, np.nan), (np.inf, -0.0), (-np.inf, 0.0)):
        result = getattr(expr, operation)(axis=1, ddof=ddof, item=np.s_[::-1, 1::2])
        np.testing.assert_equal(result, np.full(4, expected, dtype="f4"))
        assert result.dtype == np.dtype("f4")
        report = expr._native_execution_report
        assert report["route"] == "c-blosc2-typed-staged"
        assert report["source_chunk_decodes"]


def test_filtered_count_does_not_replace_expression_bindings():
    a = blosc2.asarray(np.arange(12, dtype="i4"))
    expr = (a > 5).where(a)
    original = expr._where_args
    assert expr.get_num_elements(None, (), jit=False) == 6
    assert expr._where_args is original
    assert expr.sum() == 51
