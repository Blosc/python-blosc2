"""Resident prefilter binding, ownership and scheduling contracts, not native matrices."""

import gc
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import blosc2
from blosc2.native_graph import prepare_resident
from conftest import admitted_tasks

pytestmark = pytest.mark.usefixtures("native_graph_runtime")


def prepared(inputs, expression="x*x - 1"):
    with blosc2.jit_options(jit=False, jit_backend="cc", math_backend="system"):
        result = prepare_resident(expression, inputs, jit=False, optimization="aggressive")
    assert result is not None
    return result[2]


@pytest.mark.parametrize(
    ("dtype", "expression"), [("float64", "x*x - 1"), ("float32", "x < 2"), ("int64", "x + 1")]
)
def test_direct_resident_prefilter_tail_grid_and_rebinding(dtype, expression):
    x = (np.arange(471) % 3).astype(dtype).reshape(3, 157)
    schedule = prepared({"x": x}, expression)
    first, report = schedule.execute({"x": x}, workers=2)
    np.testing.assert_array_equal(first, eval(expression, {"x": x}))
    assert report["route"] == "c-blosc2-typed-resident"
    assert report["input_materialization_bytes"] == report["staging_bytes"] == 0
    destination = np.empty_like(first)
    x[:] = 2
    second, report = schedule.execute({"x": x}, workers=2, out=destination)
    assert second is destination
    np.testing.assert_array_equal(second, eval(expression, {"x": x}))


def test_output_canaries_and_mapping_order():
    x = np.arange(517, dtype="float64")
    y = -x.copy()
    schedule = prepared({"x": x, "y": y}, "x < y")
    backing = np.ones(x.size + 2, dtype="bool")
    output = backing[1:-1]
    result, _ = schedule.execute({"y": y, "x": x}, workers=2, out=output)
    assert result is output
    np.testing.assert_array_equal(output, x < y)
    assert backing[0]
    assert backing[-1]


@pytest.mark.parametrize("case", ["shape", "dtype", "strides", "readonly-output", "alias", "names"])
def test_bindings_do_not_poison_context(case):
    x = np.arange(257, dtype="float64")
    schedule = prepared({"x": x})
    inputs = {"x": x}
    output = np.empty_like(x)
    if case == "shape":
        inputs = {"x": x[:-1]}
    elif case == "dtype":
        inputs = {"x": x.astype("float32")}
    elif case == "strides":
        inputs = {"x": x[::-1]}
    elif case == "readonly-output":
        output.flags.writeable = False
    elif case == "alias":
        output = x
    else:
        inputs = {"wrong": x}
    if case in ("alias", "strides"):
        expected = inputs["x"] ** 2 - 1
        result, _ = schedule.execute(inputs, out=output, workers=2)
        assert result is output
        np.testing.assert_array_equal(result, expected)
    else:
        with pytest.raises(ValueError):
            schedule.execute(inputs, out=output, workers=2)
    result, _ = schedule.execute({"x": x}, workers=2)
    np.testing.assert_array_equal(result, x * x - 1)


@pytest.mark.parametrize("size", [257, 300003])
def test_cached_context_does_not_retain_numeric_buffers(size):
    x = np.arange(size, dtype="float64")
    schedule = prepared({"x": x})
    output, _ = schedule.execute({"x": x}, workers=2)
    refs = weakref.ref(x), weakref.ref(output)
    del x, output
    gc.collect()
    assert all(ref() is None for ref in refs)


def test_fp_status_is_merged_and_reset():
    x = np.full(300003, np.finfo("float64").max)
    schedule = prepared({"x": x})
    result, status = schedule.execute({"x": x}, workers=2)
    assert np.isposinf(result).all()
    if status["fp_supported"]:
        assert status["fp_flags"] & 4
    x[:] = 2
    result, status = schedule.execute({"x": x}, workers=2)
    np.testing.assert_array_equal(result, 3)
    assert status["fp_flags"] == 0


def test_configured_resident_uses_native_tasks():
    x = np.arange(300003, dtype="float64")
    schedule = prepared({"x": x})
    result, report = schedule.execute({"x": x}, workers=2)
    np.testing.assert_array_equal(result, x * x - 1)
    assert report["route"] == "c-blosc2-typed-resident"
    assert report["tasks"] == admitted_tasks(2)
    assert report["interpreter_stages"] == 1


@pytest.mark.skipif(blosc2.IS_WASM, reason="Pyodide has no Python worker threads")
def test_contexts_are_per_calling_thread():
    shape = (300003,)
    schedule = prepared({"x": np.zeros(shape)})
    barrier = threading.Barrier(3)

    def run(value):
        x = np.full(shape, float(value))
        barrier.wait(timeout=10)
        first, cold = schedule.execute({"x": x}, workers=2)
        second, warm = schedule.execute({"x": x}, workers=2)
        np.testing.assert_array_equal(first, x * x - 1)
        np.testing.assert_array_equal(second, first)
        assert cold["route"] == warm["route"] == "c-blosc2-typed-resident"
        assert cold["worker_scratch_bytes"] == warm["worker_scratch_bytes"] <= 64 * 1024**2
        return cold["tasks"], warm["tasks"]

    with ThreadPoolExecutor(max_workers=3) as pool:
        expected_pair = (admitted_tasks(2), admitted_tasks(2))
        assert list(pool.map(run, [2, 3, 4])) == [expected_pair] * 3


def test_configured_evaluate_explicit_output_fast_path(monkeypatch):
    import importlib

    lazy = importlib.import_module("blosc2.lazyexpr")
    x = np.linspace(-2.0, 2.0, 300_003, dtype="float64")
    out = np.empty_like(x)
    monkeypatch.setattr(lazy, "LazyExpr", lambda *a, **k: pytest.fail("Entered LazyExpr fallback"))
    with blosc2.jit_options(jit=True, cflags="-O2"):
        result = blosc2.evaluate("x*x - 1", local_dict={"x": x}, out=out)
    assert result is out
    np.testing.assert_allclose(out, x * x - 1)


def test_graph_rejection_remains_authoritative():
    x = np.zeros(300003)
    with blosc2.jit_options(jit=False, jit_backend="cc", math_backend="system"):
        assert prepare_resident("x + sum(x)", {"x": x}, jit=False) is None
