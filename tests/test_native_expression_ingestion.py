"""Automatic lowering uses native text only for a proven shared grammar subset."""

import numpy as np
import pytest

import blosc2
import blosc2.native_graph as native
from blosc2.graph_plan import NativeGraph

pytestmark = pytest.mark.usefixtures("automatic_native_runtime")


@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize(
    "source", ["min(x + 1)", "(x + 1).max()", "any(x > 2)", "all(x == x)", "sum(x + 1)"]
)
def test_reduction_construction_without_execution(native_graph_runtime, monkeypatch, compressed, source):
    import importlib

    lazy = importlib.import_module("blosc2.lazyexpr")
    if not hasattr(blosc2.blosc2_ext, "_b2nd_expression_metadata"):
        pytest.skip("Requires typed metadata discovery")
    values = np.arange(12, dtype=np.float32).reshape(3, 4)
    array = blosc2.asarray(values) if compressed else values

    def forbidden(*args, **kwargs):
        pytest.fail("Metadata discovery executed synthetic data or prepared an execution plan")

    with monkeypatch.context() as patch:
        patch.setattr(lazy, "_numpy_eval_expr", forbidden)
        patch.setattr(native, "lower_native_graph", forbidden)
        patch.setattr(blosc2.LazyExpr, "compute", forbidden)
        expr = blosc2.lazyexpr(source, {"x": array})
    expected = {
        "min(x + 1)": np.min(values + 1),
        "(x + 1).max()": np.max(values + 1),
        "any(x > 2)": np.any(values > 2),
        "all(x == x)": np.all(values == values),
        "sum(x + 1)": np.sum(values + 1),
    }[source]
    assert expr.shape == ()
    assert expr.dtype == expected.dtype
    assert expr.operands_tosave["x"] is array
    np.testing.assert_equal(expr.compute(jit=False, _getitem=True), expected)


@pytest.mark.parametrize(
    "source",
    ["min(x + 300)", "min(x + 1, axis=0)", "sum(x, axis=0)", "min(x + c)", "min(x[0])"],
)
def test_reduction_metadata_retains_fallback(native_graph_runtime, source):
    import importlib

    lazy = importlib.import_module("blosc2.lazyexpr")
    operands = {"x": np.arange(6, dtype=np.uint8)}
    if "c" in source:
        operands["c"] = 1
    assert lazy._simple_reduction_metadata(source, operands) is None


@pytest.mark.parametrize(
    ("dtype", "expected"),
    [("float32", "float32"), ("int16", "int64"), ("uint32", "uint64"), ("bool", "int64")],
)
def test_sum_metadata_accumulator_promotion(native_graph_runtime, monkeypatch, dtype, expected):
    import importlib

    lazy = importlib.import_module("blosc2.lazyexpr")
    if not hasattr(blosc2.blosc2_ext, "_b2nd_expression_metadata"):
        pytest.skip("Requires typed metadata discovery")
    values = blosc2.asarray(np.arange(7).astype(dtype))

    def forbidden(*args, **kwargs):
        pytest.fail("Sum metadata executed a dummy reduction")

    monkeypatch.setattr(lazy, "_numpy_eval_expr", forbidden)
    expr = blosc2.lazyexpr("sum(x)", {"x": values})
    assert expr.dtype == np.dtype(expected)
    assert expr.shape == ()


def test_reduction_metadata_broadcast_alias_and_cache(native_graph_runtime):
    import importlib
    import weakref

    lazy = importlib.import_module("blosc2.lazyexpr")
    if not hasattr(blosc2.blosc2_ext, "_b2nd_expression_metadata"):
        pytest.skip("Requires typed metadata discovery")
    x = np.arange(6, dtype=np.float64).reshape(2, 3)
    y = np.ones((1, 3))
    expr = blosc2.lazyexpr("min(x + alias + y)", {"x": x, "alias": x, "y": y})
    assert len(expr.operands) == 2
    assert expr.compute(jit=False, _getitem=True) == 1
    reference = weakref.ref(x)
    del expr, x
    assert reference() is None
    with pytest.raises(ValueError):
        blosc2.lazyexpr("min(x + y)", {"x": np.ones((2, 3)), "y": np.ones((4,))})


@pytest.mark.parametrize("source", ["min(x + 0x10)", "min(x + 1_000)", "min((x +\n 1))"])
def test_reduction_metadata_source_spans(native_graph_runtime, source):
    import importlib

    lazy = importlib.import_module("blosc2.lazyexpr")
    if not hasattr(blosc2.blosc2_ext, "_b2nd_expression_metadata"):
        pytest.skip("Requires typed metadata discovery")
    values = np.arange(6, dtype=np.float64)
    assert lazy._simple_reduction_metadata(source, {"x": values}) is not None
    expr = blosc2.lazyexpr(source, {"x": values})
    expected = 16 if "0x10" in source else 1000 if "1_000" in source else 1
    assert expr.compute(jit=False, _getitem=True) == expected


@pytest.mark.parametrize("dtype", ["int8", "uint64", "float32", "float64", "bool"])
@pytest.mark.parametrize("backend", ["tcc", "cc"])
def test_native_expression_ingestion_bypasses_adapter(native_graph_runtime, monkeypatch, dtype, backend):
    monkeypatch.setenv("ME_DSL_JIT_COMPILER", backend)
    values = np.arange(12).reshape(3, 4).astype(dtype)
    y = np.ones((1, 4), dtype=dtype)
    source = "x == y" if dtype == "bool" else "x + (y - 1)"
    expr = blosc2.lazyexpr(source, {"x": values, "y": y})

    def forbidden(*args, **kwargs):
        pytest.fail("Eligible native text expression constructed Python graph nodes")

    if getattr(blosc2.blosc2_ext, "_b2nd_exec_available", lambda: False)():
        # The typed frontend intentionally reuses GraphAdapter for lowering,
        # but must never instantiate the legacy native JSON/text adapter.
        class ForbidLegacy:
            def __new__(cls, *args, **kwargs):
                forbidden()

            @classmethod
            def from_expression(cls, *args, **kwargs):
                forbidden()

        monkeypatch.setattr(blosc2.graph_plan, "NativeGraphHandle", ForbidLegacy)
    else:
        monkeypatch.setattr(native.GraphAdapter, "visit", forbidden)
    plan, arrays, reduction = native.lower_native_graph(expr, jit=True)
    assert plan._frontend == "native-expression"
    assert not reduction
    expected = values == y if dtype == "bool" else values + (y - 1)
    np.testing.assert_array_equal(plan.evaluate(arrays), expected)


@pytest.mark.parametrize(
    "source",
    [
        "x + 0x10",
        "x + 1_000",
        "x + (-0.0)",
        "x * -2 + 1",
        "x & 3 == 1",
        "sum(x + 1)",
        "sum(x + 1, axis=0, keepdims=True)",
        "max(x, initial=-1)",
    ],
)
def test_text_and_json_frontend_parity(native_graph_runtime, monkeypatch, source):
    values = np.arange(12, dtype=np.int32).reshape(3, 4)
    expr = blosc2.LazyExpr._new_expr(source, {"x": values}, guess=False)
    text, inputs, reduction = native.lower_native_graph(expr)
    assert text._frontend == "native-expression"
    monkeypatch.setattr(native, "_native_text_expression", lambda expression: None)
    declarative, old_inputs, old_reduction = native.lower_native_graph(expr)
    assert declarative._frontend == "declarative-json"
    assert reduction == old_reduction
    expected, old_report = declarative.evaluate(old_inputs, return_report=True)
    result, report = text.evaluate(inputs, return_report=True)
    assert result.dtype == expected.dtype
    np.testing.assert_array_equal(result, expected)
    assert report["fp_flags"] == old_report["fp_flags"]


@pytest.mark.parametrize("capture", [1, np.int32(1), np.float32(1)])
def test_scalar_captures_keep_declarative_frontend(native_graph_runtime, capture):
    expr = blosc2.lazyexpr("x + c", {"x": np.arange(6, dtype=np.float32), "c": capture})
    plan, arrays, reduction = native.lower_native_graph(expr)
    assert plan._frontend == "declarative-json"
    assert not reduction
    np.testing.assert_array_equal(plan.evaluate(arrays), np.arange(6, dtype=np.float32) + capture)


@pytest.mark.parametrize("source", ["x.sum()", "sum(x, dtype='int64')", "np.sum(x)", "sum(x) + x"])
def test_unqualified_syntax_keeps_declarative_frontend(native_graph_runtime, source):
    expr = blosc2.LazyExpr._new_expr(source, {"x": np.arange(6, dtype=np.int32)}, guess=False)
    plan, _, _ = native.lower_native_graph(expr)
    assert plan._frontend == "declarative-json"


def test_method_options_keep_declarative_frontend(native_graph_runtime):
    expr = blosc2.lazyexpr("x + 1", {"x": np.arange(6, dtype=np.float32)})
    plan, arrays, reduction = native.lower_native_graph(
        expr, reduction_options={"reduction": "sum", "axis": 0}
    )
    assert plan._frontend == "declarative-json"
    assert reduction
    assert plan.evaluate(arrays) == 21


def test_automatic_execution_reports_native_frontend(native_graph_runtime):
    values = np.arange(100_000, dtype=np.float64)
    expr = blosc2.lazyexpr("x + 1", {"x": values})
    prepared = native.prepare_native_first(expr, ())
    if prepared is None:
        pytest.skip("Automatic native execution requires graph JIT")
    np.testing.assert_array_equal(expr[:], values + 1)
    assert expr._native_execution_report["frontend"] == "native-expression"


def test_native_text_ignores_unused_capture(native_graph_runtime):
    values = np.arange(6, dtype=np.float32)
    expr = blosc2.LazyExpr._new_expr("x + 1", {"x": values, "unused": np.int32(3)}, guess=False)
    plan, arrays, _ = native.lower_native_graph(expr)
    assert plan._frontend == "native-expression"
    assert tuple(arrays) == ("x",)
    np.testing.assert_array_equal(plan.evaluate(arrays), values + 1)


@pytest.mark.parametrize("name", ["true", "false", "null"])
def test_native_lexer_reserved_names_keep_adapter(native_graph_runtime, name):
    values = np.arange(6, dtype=np.float32)
    expr = blosc2.LazyExpr._new_expr(f"{name} + 1", {name: values}, guess=False)
    plan, _, _ = native.lower_native_graph(expr)
    assert plan._frontend == "declarative-json"


def test_native_text_rejects_unicode_binding_syntax():
    assert native._native_text_expression("α + 1") is None


def test_native_text_cache_uses_dtype_and_jit_configuration(native_graph_runtime, monkeypatch):
    expr = blosc2.lazyexpr("x + 1", {"x": np.arange(6, dtype=np.float32)})
    first, _, _ = native.lower_native_graph(expr)
    name = next(iter(expr.operands))
    expr.operands[name][:] = 0
    second, arrays, _ = native.lower_native_graph(expr)
    assert second is first
    np.testing.assert_array_equal(second.evaluate(arrays), 1)
    expr.operands[name] = np.arange(6, dtype=np.float64)
    different, _, _ = native.lower_native_graph(expr)
    assert different is not first
    monkeypatch.setenv("ME_DSL_JIT_COMPILER", "cc")
    cc, _, _ = native.lower_native_graph(expr, jit=True)
    monkeypatch.setenv("ME_DSL_JIT_COMPILER", "tcc")
    tcc, _, _ = native.lower_native_graph(expr, jit=True)
    assert tcc is not cc


def test_native_text_preparation_errors_are_not_replayed(native_graph_runtime, monkeypatch):
    native.compile_plan.cache_clear()
    expr = blosc2.lazyexpr("x + 1", {"x": np.arange(6, dtype=np.float32)})

    def failure(*args, **kwargs):
        raise RuntimeError("native text preparation failed")

    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected JSON replay after native text preparation failed")

    monkeypatch.setattr(NativeGraph, "from_expression", failure)
    monkeypatch.setattr(native.GraphAdapter, "visit", forbidden)
    with pytest.raises(RuntimeError, match="native text preparation failed"):
        native.lower_native_graph(expr)
