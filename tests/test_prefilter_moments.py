"""Moment bindings/dispatch contracts; exhaustive numerical tests live in miniexpr."""

import numpy as np
import pytest

import blosc2


@pytest.fixture(autouse=True)
def moments_runtime(native_graph_runtime, monkeypatch):
    if blosc2.IS_WASM:
        pytest.skip("Requires native moments primitives")

    previous = blosc2.nthreads
    blosc2.set_nthreads(2)
    yield
    blosc2.set_nthreads(previous)


@pytest.mark.parametrize(
    ("op", "dtype", "mapped"),
    [
        ("var", "float32", False),
        ("var", "float64", True),
        ("std", "float32", True),
        ("std", "float64", False),
    ],
)
def test_moments_dispatch(op, dtype, mapped, monkeypatch):
    from blosc2.storage_readers import StorageReader

    values = (np.arange(10003) % 97).astype(dtype) + 10000
    array = blosc2.asarray(values, chunks=(1000,), blocks=(100,))
    expr = blosc2.lazyexpr("a + a" if mapped else "a", {"a": array})
    expected = getattr(np, op)(values * 2 if mapped else values, ddof=1)

    def forbidden(*args, **kwargs):
        pytest.fail("Eligible moments must not materialize or replay the expression")

    monkeypatch.setattr(blosc2.NDArray, "__getitem__", forbidden)
    monkeypatch.setattr(StorageReader, "read", forbidden)
    monkeypatch.setattr(blosc2.LazyExpr, "_compute_expr", forbidden)
    for threads in (1, 2, 4):
        blosc2.set_nthreads(threads)
        result = getattr(expr, op)(ddof=1)
        assert result.shape == ()
        assert result.dtype == np.dtype(dtype)
        np.testing.assert_allclose(result, expected, rtol=2e-6)
        report = expr._native_execution_report
        assert report["route"] == "c-blosc2-typed-storage"
        assert report["input_materialization_bytes"] == 0
        if report["route"] == "c-blosc2-typed-storage":
            assert bool(report["direct_tiles"]) == (not mapped)
            assert report["worker_scratch_bytes"] <= 64 * 1024**2
        else:
            assert report["identity_map_skipped"] == (not mapped)
            assert report["reduction_buffer_bytes"] == 10 * 32


def test_moments_keepdims_out_and_axis():
    values = np.arange(2051, dtype=np.float64)
    array = blosc2.asarray(values, chunks=(1024,), blocks=(256,))
    for op in ("var", "std"):
        for axis in (None, 0, -1):
            out = np.empty(1)
            assert getattr(array, op)(axis=axis, keepdims=True, ddof=0.5, out=out) is out
            np.testing.assert_allclose(out, getattr(np, op)(values, ddof=0.5))


def test_moments_fallback_and_no_replay(monkeypatch):
    values = np.arange(1000, dtype=np.float64)
    array = blosc2.asarray(values, chunks=(100,), blocks=(10,))
    expr = blosc2.lazyexpr("a", {"a": array})
    np.testing.assert_allclose(expr.var(item=slice(0, 30)), np.var(values[:30]))

    def fail_native(*args, **kwargs):
        raise RuntimeError("moments execution probe")

    monkeypatch.setattr("blosc2.typed_graph.TypedGraphSchedule.execute_arrays", fail_native)
    with pytest.raises(RuntimeError, match="moments execution probe"):
        expr.var()


def test_mean_uses_accelerated_sum(monkeypatch, native_graph_runtime):
    from blosc2.storage_readers import StorageReader

    values = np.arange(131075, dtype=np.float32)
    array = blosc2.asarray(values, chunks=(8192,), blocks=(256,))
    expr = blosc2.lazyexpr("a", {"a": array})

    def forbidden(*args, **kwargs):
        pytest.fail("Eligible mean must use the direct pairwise sum")

    monkeypatch.setattr(StorageReader, "read", forbidden)
    result = expr.mean(keepdims=True)
    assert result.shape == (1,)
    assert result.dtype == np.dtype("float32")
    np.testing.assert_allclose(result, values.mean())
    assert expr._native_execution_report["route"] == "c-blosc2-typed-storage"
    assert expr._native_execution_report["summation"] == "fixed-pairwise"


@pytest.mark.parametrize("gate", ["dtype", "axis", "accuracy", "scratch"])
def test_moments_storage_metadata(gate):
    values = np.arange(33001 if gate == "scratch" else 1003, dtype=np.float64)
    array = blosc2.asarray(values, chunks=(33001 if gate == "scratch" else 100,), blocks=(1,))
    expr = blosc2.lazyexpr("a", {"a": array})
    options = {"axis": (0,) if gate == "axis" else None, "dtype": np.float32 if gate == "dtype" else None}
    value = expr.var(**options, fp_accuracy=blosc2.FPAccuracy.DEFAULT if gate == "accuracy" else None)
    np.testing.assert_allclose(value, values.var(**options), rtol=2e-6)
    assert expr._native_execution_report["route"] == "c-blosc2-typed-storage"


def test_moments_streams_across_many_chunks():
    values = (np.arange(33001) % 113).astype(np.float64)
    array = blosc2.asarray(values, chunks=(100,), blocks=(1,))
    for op in ("var", "std"):
        expr = blosc2.lazyexpr("a", {"a": array})
        result = getattr(expr, op)(ddof=1)
        expected = getattr(np, op)(values, ddof=1)
        np.testing.assert_allclose(result, expected, rtol=1e-12)
        report = expr._native_execution_report
        assert report["route"] == "c-blosc2-typed-storage"
        if report["route"] == "c-blosc2-typed-storage":
            assert report["worker_scratch_bytes"] <= 64 * 1024**2
        else:
            assert report["reduction_buffer_bytes"] == 100 * 32
