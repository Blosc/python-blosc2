"""Direct compressed reductions preserve native reducer semantics."""

import numpy as np
import pytest

import blosc2
from blosc2.graph_plan import NativeGraph


@pytest.mark.skipif(blosc2.IS_WASM, reason="Requires native storage")
@pytest.mark.parametrize(
    ("op", "mapped", "case"),
    [
        ("min", False, "nan"),
        ("min", True, "zeros"),
        ("min", False, "finite"),
        ("max", True, "nan"),
        ("max", False, "zeros"),
        ("max", True, "finite"),
        ("any", False, "zeros"),
        ("any", True, "nan"),
        ("all", True, "zeros"),
        ("all", False, "finite"),
    ],
)
def test_storage_reduction(op, mapped, case):
    values = np.arange(1, 400004, dtype=np.float64)
    if case == "nan":
        if op == "any":  # Only the NaN can make this true.
            values[:] = 0.0
        values[128:131] = [np.nan, -0.0, 0.0]
    elif case == "zeros":
        values[:] = 0.0
        values[::2] = -0.0
    # Min and truth reducers require enough items per chunk for all workers.
    array = blosc2.asarray(values, chunks=(262144,), blocks=(1024,))
    expression = f"{op}(a + a)" if mapped else f"{op}(a)"
    plan = NativeGraph.from_expression(expression, {"a": "float64"}, jit=False)
    previous = blosc2.nthreads
    try:
        blosc2.set_nthreads(4)
        expr = blosc2.lazyexpr(expression, {"a": array})
        actual = expr.compute(jit=False, _getitem=True)
        report = expr._native_execution_report
        expected = plan.evaluate({"a": values})
        assert actual.tobytes() == expected.tobytes()
        assert report["route"] == "c-blosc2-typed-storage"
        assert report["input_materialization_bytes"] == 0
        assert report["reduction_buffer_bytes"] <= 1024 * 1024
    finally:
        blosc2.set_nthreads(previous)


@pytest.mark.skipif(blosc2.IS_WASM, reason="Requires native storage")
def test_partial_storage_cap_retains_streaming_route():
    values = np.arange(262145, dtype="float64")
    # Small blocks exceed the partial-buffer cap without a large input.
    array = blosc2.asarray(values, chunks=(8192,), blocks=(1,))
    expr = blosc2.lazyexpr("max(a)", {"a": array})
    previous = blosc2.nthreads
    try:
        blosc2.set_nthreads(2)
        result = expr.compute(jit=False, _getitem=True)
        report = expr._native_execution_report
        assert result == 262144
        assert report["route"] == "c-blosc2-typed-storage"
        assert report["input_materialization_bytes"] == 0
    finally:
        blosc2.set_nthreads(previous)


@pytest.mark.skipif(blosc2.IS_WASM, reason="Requires native parallel scheduling")
def test_small_chunks_use_parallel_regions():
    values = np.arange(400003, dtype=np.float64)
    array = blosc2.asarray(values, chunks=(16384,), blocks=(1024,))
    expr = blosc2.lazyexpr("min(a)", {"a": array})
    previous = blosc2.nthreads
    try:
        blosc2.set_nthreads(4)
        result = expr.compute(jit=False, _getitem=True)
        report = expr._native_execution_report
        assert result == 0
        assert report["route"] == "c-blosc2-typed-storage"
        assert report["input_materialization_bytes"] == 0
    finally:
        blosc2.set_nthreads(previous)
