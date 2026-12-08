import numpy as np
import pytest

import blosc2
import blosc2.linalg as linalg


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "shapes", [((37, 1031), (1031, 41)), ((37, 1031), (1031,)), ((1031,), (1031, 41)), ((1031,), (1031,))]
)
def test_native_matmul_public_routes(dtype, shapes, monkeypatch):
    rng = np.random.default_rng(42)
    a, b = [rng.integers(-7, 8, size=shape).astype(dtype) for shape in shapes]
    expected = a @ b
    left = blosc2.asarray(a, chunks=tuple(min(n, 19) for n in a.shape))
    right = blosc2.asarray(b, chunks=tuple(min(n, 23) for n in b.shape))

    def forbidden(*args, **kwargs):
        raise AssertionError("Python matmul execution entered")

    monkeypatch.setattr(linalg, "_matmul_chunked", forbidden)
    monkeypatch.setattr(linalg, "_matmul_prefilter", forbidden)
    for x, y in [(left, right), (a, right), (left, b), (a, b)]:
        result = blosc2.matmul(x, y, cparams={"nthreads": 4})
        np.testing.assert_array_equal(result[()], expected)
        report = result._native_execution_report
        assert report["route"] == ("native-gemm" if a.ndim == b.ndim == 2 else "native-gemv")
        assert 1 <= report["workers"] <= 4
        assert report["scratch_bytes"] <= 64 * 1024**2
    np.testing.assert_array_equal((left @ right)[()], expected)
    np.testing.assert_array_equal(np.matmul(left, right)[()], expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_native_matmul_rebinds_and_preserves_input_context(dtype):
    a = blosc2.full(
        (35, 29),
        2,
        dtype=dtype,
        chunks=(17, 13),
        blocks=(7, 5),
        cparams={"nthreads": 4},
        dparams={"nthreads": 4},
    )
    b = blosc2.full((29, 41), 3, dtype=dtype, chunks=(11, 19), blocks=(5, 7))
    original = a.cparams, a.dparams
    first = blosc2.matmul(a, b, chunks=(13, 17), blocks=(5, 7))
    a[:] = 5
    second = blosc2.matmul(a, b, chunks=(13, 17), blocks=(5, 7))
    np.testing.assert_array_equal(first[:], np.full((35, 41), 174, dtype=dtype))
    np.testing.assert_array_equal(second[:], np.full((35, 41), 435, dtype=dtype))
    assert (a.cparams, a.dparams) == original


def test_native_matmul_error_does_not_replay(monkeypatch):
    a = blosc2.ones((3, 3), dtype=np.float64)

    def failed(*args):
        raise RuntimeError("native execution failed after writing")

    def forbidden(*args, **kwargs):
        raise AssertionError("replayed Python computation")

    monkeypatch.setattr(blosc2.blosc2_ext, "_matmul_float", failed)
    monkeypatch.setattr(linalg, "_matmul_prefilter", forbidden)
    monkeypatch.setattr(linalg, "_matmul_chunked", forbidden)
    with pytest.raises(RuntimeError, match="native execution failed"):
        blosc2.matmul(a, a)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_native_matmul_nonfinite(dtype):
    a = np.array([[np.inf, 1], [np.nan, 2], [3, 4]], dtype=dtype)
    b = np.ones((2, 1), dtype=dtype)
    result = blosc2.matmul(blosc2.asarray(a), blosc2.asarray(b))
    np.testing.assert_array_equal(result[:], np.array([[np.inf], [np.nan], [7]], dtype=dtype))


def test_native_matmul_declines_unsupported_sources():
    out = blosc2.zeros((3, 3), dtype=np.float64)
    a = np.ones((3, 6), dtype=np.float64)[:, ::2]
    assert blosc2.blosc2_ext._matmul_float(a, a, out) is None
    a = blosc2.ones((3, 3), dtype=np.float32)
    assert blosc2.blosc2_ext._matmul_float(a, a, out) is None


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_native_matmul_empty_inner(dtype):
    a, b = np.empty((3, 0), dtype=dtype), np.empty((0, 7), dtype=dtype)
    result = blosc2.matmul(a, b)
    assert result._native_execution_report["kernel_calls"] == 0
    np.testing.assert_array_equal(result[:], np.zeros((3, 7), dtype=dtype))


def test_native_matmul_shared_frame_reads():
    a = np.arange(53 * 53, dtype=np.float64).reshape(53, 53)
    stored = blosc2.asarray(a, chunks=(19, 17), blocks=(7, 5), contiguous=True)
    result = blosc2.matmul(stored, stored, chunks=(13, 11), cparams={"nthreads": 4})
    assert result._native_execution_report["route"] == "native-gemm"
    np.testing.assert_array_equal(result[:], a @ a)


def test_native_matmul_declines_custom_proxy_without_ndim():
    class Source:
        shape = (3, 3)
        dtype = np.dtype("float64")

        def __getitem__(self, item):
            return np.ones(self.shape)[item]

    result = blosc2.matmul(Source(), blosc2.ones((3, 3), dtype=np.float64))
    np.testing.assert_array_equal(result[:], np.full((3, 3), 3.0))
