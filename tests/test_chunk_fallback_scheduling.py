"""Native plans bind current inputs without retaining chunk arrays."""

import gc
import importlib
import weakref

import numpy as np
import pytest

import blosc2

lazy = importlib.import_module("blosc2.lazyexpr")


@pytest.mark.parametrize("caller_output", [False, True])
def test_nonflat_output_avoids_general_assignment(monkeypatch, caller_output):
    values = np.arange(9 * 13, dtype=np.float32).reshape(9, 13)
    a = blosc2.asarray(values, chunks=(4, 5), blocks=(2, 3))
    out = blosc2.zeros_like(a) if caller_output else None
    expr = a * 2 + 1
    original_getitem = blosc2.NDArray.__getitem__

    def forbidden(*args, **kwargs):
        pytest.fail("Native output used general assignment")

    def getitem(self, key):
        if self is a:
            pytest.fail("Scheduled input read repeated public indexing")
        return original_getitem(self, key)

    monkeypatch.setattr(blosc2.NDArray, "__setitem__", forbidden)
    monkeypatch.setattr(blosc2.NDArray, "__getitem__", getitem)
    result = expr.compute(out=out) if caller_output else expr.compute()
    assert out is None or result is out
    np.testing.assert_array_equal(result[:], values * 2 + 1)


@pytest.mark.parametrize("operation", ["compute", "sum"])
def test_persisted_edge_chunks_are_read_once(tmp_path, monkeypatch, operation):
    values = np.arange(7 * 9, dtype=np.float32).reshape(7, 9)
    a = blosc2.asarray(values, chunks=(3, 4), blocks=(2, 3), urlpath=str(tmp_path / "a.b2nd"))
    expr = a + 1
    reads = []
    original = blosc2.NDArray.__getitem__

    def record(self, key):
        if self is a:
            reads.append(key)
        return original(self, key)

    monkeypatch.setattr(blosc2.NDArray, "__getitem__", record)
    expected = values + 1
    if operation == "compute":
        np.testing.assert_array_equal(expr.compute()[:], expected)
    else:
        np.testing.assert_allclose(expr.sum(), expected.sum())
    assert not reads
    # The sink decodes a block at a time. Two full chunks and one
    # partial chunk on each axis give 2 + 2 + 1 nonempty blocks per axis.
    report = expr._native_execution_report
    if operation == "compute":
        assert report["decodes"] == report["tiles"] == 5 * 5
        assert report["decoded_bytes"] == 25 * a.schunk.blocksize
    else:
        assert report["decodes"] == a.schunk.nchunks
    assert lazy._chunk_read_state.get() is None


def test_persisted_zero_edges_keep_reduction_extent(tmp_path):
    a = blosc2.zeros(
        (7, 9), dtype=np.float32, chunks=(3, 4), blocks=(2, 3), urlpath=str(tmp_path / "zeros.b2nd")
    )
    assert (a + 1).sum() == 63


def test_native_chunk_schedules_rebind_and_release(native_graph_runtime):
    values = np.arange(9 * 13, dtype=np.float32).reshape(9, 13)
    with blosc2.jit_options(jit=True):
        for offset in (0, 100):
            a = blosc2.asarray(values + offset, chunks=(4, 5), blocks=(2, 3))
            ref = weakref.ref(a)
            expr = a * 2 + 1
            np.testing.assert_array_equal(expr.compute()[:], (values + offset) * 2 + 1)
            assert expr._native_execution_report["decodes"] == 5 * 5
            del expr, a
            gc.collect()
            assert ref() is None


@pytest.mark.parametrize("expression", ["x * 2 + 1", "sin(x)"])
def test_small_chunk_native_execution(monkeypatch, expression):
    values = np.arange(17, dtype=np.float32) * 0.01
    expected = values * 2 + 1 if expression.startswith("x") else np.sin(values)

    def forbidden(*args, **kwargs):
        pytest.fail("A small numerical map used the Python evaluator")

    expr = blosc2.lazyexpr(expression, {"x": blosc2.asarray(values, chunks=(4,), blocks=(2,))})
    monkeypatch.setattr(lazy, "evaluate_chunk", forbidden)
    np.testing.assert_allclose(expr[:], expected, rtol=2e-7)
    assert expr._native_execution_report["route"].startswith("c-blosc2-")
