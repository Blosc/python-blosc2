"""Binding, dispatch, and scheduling contracts; native tests own dtype matrices."""

import numpy as np
import pytest

import blosc2


@pytest.fixture(autouse=True)
def argextrema_runtime(native_graph_runtime, monkeypatch):
    if blosc2.IS_WASM:
        pytest.skip("Requires native shared extrema primitives")

    previous = blosc2.nthreads
    blosc2.set_nthreads(2)
    yield
    blosc2.set_nthreads(previous)


@pytest.mark.parametrize("op", ["argmin", "argmax"])
@pytest.mark.parametrize("mapped", [False, True])
def test_argextrema_dispatch(op, mapped, monkeypatch):
    from blosc2.storage_readers import StorageReader

    values = np.zeros(10003, dtype=np.float32)
    values[1000] = values[9000] = -10 if op == "argmin" else 10
    array = blosc2.asarray(values, chunks=(1000,), blocks=(100,))
    expr = blosc2.lazyexpr("a + a" if mapped else "a", {"a": array})

    def forbidden(*args, **kwargs):
        pytest.fail("Eligible arg-extrema must not materialize or replay the expression")

    monkeypatch.setattr(blosc2.NDArray, "__getitem__", forbidden)
    monkeypatch.setattr(StorageReader, "read", forbidden)
    monkeypatch.setattr(blosc2.LazyExpr, "_compute_expr", forbidden)
    previous = blosc2.nthreads
    try:
        for threads in (2, 4):
            blosc2.set_nthreads(threads)
            result = getattr(expr, op)()
            assert result.shape == ()
            assert result.dtype == np.dtype(blosc2.DEFAULT_INDEX)
            assert result == 1000
            report = expr._native_execution_report
            assert report["route"] == "c-blosc2-typed-storage"
            if report["route"] == "c-blosc2-typed-storage":
                assert bool(report["direct_tiles"]) == (not mapped)
            else:
                assert report["identity_map_skipped"] == (not mapped)
            assert report["input_materialization_bytes"] == 0
            assert report["reduction_buffer_bytes"] <= 1024 * 1024
    finally:
        blosc2.set_nthreads(previous)


def test_argextrema_nan_tail_and_keepdims():
    values = np.arange(2051, dtype=np.float64)
    values[1024] = values[-1] = np.nan
    array = blosc2.asarray(values, chunks=(1024,), blocks=(256,))
    for op in ("argmin", "argmax"):
        for axis in (None, 0, -1):
            result = getattr(array, op)(axis=axis, keepdims=True)
            assert result.shape == (1,)
            assert result[0] == 1024
    expr = blosc2.lazyexpr("a", {"a": array})
    assert expr.argmax() == 1024
    assert expr._native_execution_report["route"] == "c-blosc2-typed-storage"


def test_argextrema_integer_binding():
    # Above 2**53: a float conversion would lose the correct comparison.
    values = np.array([2**63 + 2, 2**63 + 3, 2**63 + 3], dtype=np.uint64)
    array = blosc2.asarray(values, chunks=(2,), blocks=(1,))
    assert array.argmax() == 1
    assert array.argmin() == 0


def test_argextrema_fallback_and_no_replay(monkeypatch):
    values = np.arange(1000, dtype=np.float64)
    array = blosc2.asarray(values, chunks=(100,), blocks=(10,))
    expr = blosc2.lazyexpr("a", {"a": array})
    assert expr.argmax(item=slice(0, 30)) == 29
    assert list(expr._native_execution_report["source_chunk_decodes"].values()) == [1]

    def fail_native(*args, **kwargs):
        raise RuntimeError("arg-extrema execution probe")

    monkeypatch.setattr("blosc2.typed_graph.TypedGraphSchedule.execute_arrays", fail_native)
    with pytest.raises(RuntimeError, match="arg-extrema execution probe"):
        array.argmax()


def test_argextrema_serial_and_scratch_fallback():
    previous = blosc2.nthreads
    try:
        blosc2.set_nthreads(1)
        array = blosc2.arange(1000, dtype=np.float64, chunks=(100,), blocks=(10,))
        expr = blosc2.lazyexpr("a", {"a": array})
        assert expr.argmax() == 999
        assert expr._native_execution_report["route"] == "c-blosc2-typed-storage"
        assert expr._native_execution_report["tasks"] == 1
        blosc2.set_nthreads(4)
        # Each partial requires both a value and an index.
        array = blosc2.arange(100000, dtype=np.float64, chunks=(1000,), blocks=(1,))
        expr = blosc2.lazyexpr("a", {"a": array})
        assert expr.argmax() == 99999
        assert expr._native_execution_report["route"] == "c-blosc2-typed-storage"
        assert expr._native_execution_report["worker_scratch_bytes"] <= 64 * 1024**2
    finally:
        blosc2.set_nthreads(previous)
