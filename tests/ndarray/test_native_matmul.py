import numpy as np
import pytest

import blosc2
import blosc2.linalg as linalg
from blosc2.utils import npvecdot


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

    def failed(*args, **kwargs):
        raise RuntimeError("native execution failed after writing")

    monkeypatch.setattr(blosc2.blosc2_ext, "_contract_views", failed)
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
    assert blosc2.blosc2_ext._contract_views(a, a, out)["route"] == "native-gemm"
    np.testing.assert_array_equal(out[:], np.full((3, 3), 3.0))
    a = blosc2.ones((3, 3), dtype=np.float32)
    assert blosc2.blosc2_ext._contract_views(a, a, out) is None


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


def test_native_matmul_custom_proxy_without_ndim():
    class Source:
        shape = (3, 3)
        dtype = np.dtype("float64")

        def __getitem__(self, item):
            return np.ones(self.shape)[item]

    result = blosc2.matmul(Source(), blosc2.ones((3, 3), dtype=np.float64))
    np.testing.assert_array_equal(result[:], np.full((3, 3), 3.0))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("layout", ["transpose", "fortran", "reverse", "stride", "broadcast"])
def test_native_matmul_resident_views(dtype, layout, monkeypatch):
    rng = np.random.default_rng(42)
    a = rng.integers(-4, 5, (19, 23)).astype(dtype)
    b = rng.integers(-4, 5, (23, 17)).astype(dtype)
    if layout == "transpose":
        a, b = a.T.copy().T, b.T.copy().T
    elif layout == "fortran":
        a, b = np.asfortranarray(a), np.asfortranarray(b)
    elif layout == "reverse":
        a, b = a[::-1, ::-1], b[::-1, ::-1]
    elif layout == "stride":
        a = rng.integers(-4, 5, (38, 46)).astype(dtype)[::2, ::2]
    else:
        a = np.broadcast_to(a[:1], (19, 23))
    expected = a @ b
    result = blosc2.matmul(a, b)
    assert result._native_execution_report["route"] == "native-gemm"
    np.testing.assert_array_equal(result[:], expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("kind", ["matrix", "left-vector", "right-vector", "dot", "empty"])
def test_native_matmul_batch_broadcast(dtype, kind, monkeypatch, tmp_path):
    rng = np.random.default_rng(5)
    shapes = {
        "matrix": ((2, 1, 7, 9), (1, 3, 9, 5)),
        "left-vector": ((9,), (3, 9, 5)),
        "right-vector": ((3, 7, 9), (9,)),
        "dot": ((9,), (9,)),
        "empty": ((2, 0, 7, 9), (1, 9, 5)),
    }
    a, b = [rng.integers(-4, 5, shape).astype(dtype) for shape in shapes[kind]]
    expected = a @ b
    arrays = [
        blosc2.asarray(a, chunks=tuple(max(1, min(n, 3)) for n in a.shape)),
        blosc2.asarray(b, chunks=tuple(max(1, min(n, 4)) for n in b.shape)),
    ]
    for left, right in ((a, b), tuple(arrays), (a, arrays[1]), (arrays[0], b)):
        result = blosc2.matmul(
            left, right, cparams={"nthreads": 4}, urlpath=tmp_path / "product.b2nd", mode="w"
        )
        assert result._native_execution_report["route"] in ("native-gemm", "native-gemv")
        np.testing.assert_array_equal(result[()], expected)
        reopened = blosc2.open(tmp_path / "product.b2nd")
        np.testing.assert_array_equal(reopened[()], expected)
        del reopened, result


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("axis", [-1, -2])
def test_native_vecdot_views_and_broadcast(dtype, axis, monkeypatch):
    rng = np.random.default_rng(12)
    shape = (2, 3, 19) if axis == -1 else (2, 19, 3)
    a = rng.integers(-4, 5, shape).astype(dtype)
    b = rng.integers(-4, 5, shape[1:]).astype(dtype)
    expected = npvecdot(a, b, axis=axis)
    original = blosc2.blosc2_ext._contract_views
    calls = []

    def recorded(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append(result)
        return result

    monkeypatch.setattr(blosc2.blosc2_ext, "_contract_views", recorded)
    for left, right in (
        (a, b),
        (a[::-1], b),
        (blosc2.asarray(a), blosc2.asarray(b)),
        (blosc2.asarray(a), b),
        (a, blosc2.asarray(b)),
    ):
        result = blosc2.vecdot(left, right, axis=axis)
        oracle = npvecdot(left if isinstance(left, np.ndarray) else left[:], b, axis=axis)
        np.testing.assert_array_equal(result if isinstance(result, np.ndarray) else result[()], oracle)
        assert calls[-1]["route"] == "native-vecdot"
    assert len(calls) == 5
    assert isinstance(blosc2.vecdot(a, b, axis=axis), np.ndarray)
    assert type(blosc2.vecdot(a.ravel(), a.ravel())) is type(npvecdot(a.ravel(), a.ravel()))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("axes", [1, ((0,), (0,)), ((1,), (1,)), ((-2,), (-1,))])
def test_native_tensordot_matrix_spellings(dtype, axes, monkeypatch):
    rng = np.random.default_rng(24)
    a = rng.integers(-4, 5, (11, 13)).astype(dtype)
    if axes == 1:
        bshape = (13, 17)
    elif axes == ((0,), (0,)):
        bshape = (11, 17)
    elif axes == ((1,), (1,)):
        bshape = (17, 13)
    else:
        bshape = (17, 11)
    b = rng.integers(-4, 5, bshape).astype(dtype)
    expected = np.tensordot(a, b, axes=axes)
    monkeypatch.setattr(linalg.np, "dot", lambda *a, **k: pytest.fail("Python contraction"))
    for left, right in ((a, b), (blosc2.asarray(a), blosc2.asarray(b))):
        result = blosc2.tensordot(left, right, axes=axes)
        assert result._native_execution_report["route"] in ("native-gemm", "native-gemv")
        np.testing.assert_array_equal(result[:], expected)


def test_native_matmul_validates_owning_allocation():
    data = np.ones(4, dtype="f8")
    invalid = np.lib.stride_tricks.as_strided(data, shape=(5, 5), strides=(40, 8))
    with pytest.raises(RuntimeError, match="floating matrix product"):
        blosc2.matmul(invalid, np.ones((5, 1)))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("axis", [0, 1, -1, -2])
def test_numpy_vecdot_axis_contract(dtype, axis):
    a = np.arange(60, dtype=dtype).reshape(3, 4, 5)
    b = a[0] if axis == -1 else a
    expected = npvecdot(a, b, axis=axis)
    actual = blosc2.vecdot(a, b, axis=axis)
    assert type(actual) is type(expected)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("axis", [2, -3, 0.5])
def test_numpy_vecdot_invalid_axis(axis):
    a = np.ones((3, 4))
    with pytest.raises((TypeError, ValueError)) as expected:
        npvecdot(a, a, axis=axis)
    with pytest.raises(type(expected.value)):
        blosc2.vecdot(a, a, axis=axis)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_native_dot_avoids_resident_operand_copies(dtype):
    a = np.arange(100003, dtype=dtype) % 13
    out = np.empty((), dtype=dtype)
    report = blosc2.blosc2_ext._contract_views(a, a, out, vector_axis=-1)
    assert report["gathered_bytes"] == report["decodes"] == 0
    assert report["kernel_calls"] == 1
    assert report["scratch_bytes"] < 1024
    np.testing.assert_allclose(out, npvecdot(a, a), rtol=2e-6)


def test_native_unknown_owner_uses_gather():
    a = np.from_dlpack(np.ones((3, 4), dtype="float64"))
    b = np.ones((4, 5), dtype="float64")
    out = blosc2.zeros((3, 5), dtype="float64")
    report = blosc2.blosc2_ext._contract_views(a, b, out)
    assert report["gathered_bytes"] > 0
    np.testing.assert_array_equal(out[:], a @ b)
    np.testing.assert_array_equal(blosc2.matmul(a, b)[:], a @ b)


def test_native_views_decline_rank_above_binding_capacity():
    a = np.ones((1,) * 15 + (2, 2))
    assert blosc2.blosc2_ext._contract_views(a, a, np.empty_like(a)) is None


@pytest.mark.parametrize("operation", ["matmul", "tensordot", "vecdot"])
@pytest.mark.parametrize("symlink", [False, True])
def test_linalg_rejects_persistent_source_as_destination(operation, symlink, tmp_path):
    values = np.arange(16, dtype="float64").reshape(4, 4)
    path = tmp_path / "source.b2nd"
    source = blosc2.asarray(values, urlpath=path, mode="w")
    output = tmp_path / "alias.b2nd" if symlink else path
    if symlink:
        output.symlink_to(path)
    with pytest.raises(ValueError, match="destination aliases an input file"):
        getattr(blosc2, operation)(source, source, urlpath=output, mode="w")
    np.testing.assert_array_equal(blosc2.open(path)[:], values)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_native_matmul_keeps_resident_vectors_in_place(dtype, monkeypatch):
    a = np.arange(600, dtype=dtype).reshape(20, 30) % 7
    b = np.arange(30, dtype=dtype)[::-1]
    monkeypatch.setattr(blosc2, "expand_dims", lambda *a, **k: pytest.fail("vector materialization"))
    result = blosc2.matmul(a, b)
    assert result._native_execution_report["decodes"] == 0
    np.testing.assert_array_equal(result[:], a @ b)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("vector_left", [False, True])
def test_native_resident_gemv_reads_inputs_directly(dtype, vector_left, monkeypatch):
    rng = np.random.default_rng(42)
    matrix = rng.integers(-4, 5, (513, 517)).astype(dtype)
    vector = rng.integers(-4, 5, 517).astype(dtype)
    a, b = (vector, matrix.T) if vector_left else (np.asfortranarray(matrix), vector)
    result = blosc2.matmul(a, b, chunks=(256,), blocks=(64,), cparams={"nthreads": 4})
    np.testing.assert_array_equal(result[:], a @ b)
    report = result._native_execution_report
    assert report["route"] == "native-gemv"
    assert report["decodes"] == 0
    assert report["workers"] <= 4
    if report["backend"] != "naive":
        assert report["gathered_bytes"] == 0
        assert report["kernel_calls"] == report["tasks"]
        assert report["scratch_bytes"] < 100_000


@pytest.mark.parametrize("contiguous", [False, True])
def test_row_band_gemv_and_gemm(contiguous, tmp_path):
    a = (np.arange(31 * 37).reshape(31, 37) % 17).astype(np.float32)
    raw = {"chunks": (6, 37), "blocks": (3, 37), "contiguous": contiguous}
    matrix = blosc2.asarray(a, cparams={"clevel": 0}, **raw)
    # One compressed band among memcpy bands; the encoding is per chunk.
    encoded = blosc2.asarray(a, cparams={"clevel": 9}, **raw)
    matrix.schunk.update_chunk(1, encoded.schunk.get_chunk(1))
    v = np.arange(31, dtype=a.dtype)
    vector = blosc2.asarray(v, chunks=(7,), blocks=(3,), cparams={"clevel": 0})
    b = (np.arange(37 * 11).reshape(37, 11) % 5).astype(a.dtype)
    right = blosc2.asarray(
        b, chunks=(7, 11), blocks=(3, 11), contiguous=contiguous, urlpath=str(tmp_path / "rhs.b2nd")
    )
    for left, rhs, expected in ((vector, matrix, v @ a), (matrix, right, a @ b)):
        result = blosc2.matmul(left, rhs, cparams={"nthreads": 4})
        np.testing.assert_array_equal(result[:], expected)
        report = result._native_execution_report
        if report["backend"] != "naive":
            assert report["gathered_bytes"] == 0
            assert report["decodes"] > 0


@pytest.mark.parametrize(
    ("dtype", "other"), [("f2", "i1"), ("f4", ">f8"), ("c8", "f4"), (">c16", "c8"), ("i2", "u1"), ("?", "?")]
)
def test_mixed_contractions(dtype, other):
    rng = np.random.default_rng(312)

    def sample(shape, kind):
        vals = rng.integers(-2, 3, shape)
        if "c" in kind:
            vals = vals + 1j * rng.integers(-3, 4, shape)
        return vals.astype(kind)

    a, b = sample((2, 3, 7), dtype), sample((7, 3, 5), other)
    x = blosc2.asarray(a, chunks=(1, 3, 4), blocks=(1, 2, 3))
    y = blosc2.asarray(b, chunks=(3, 2, 5))
    axes = ([1, -1], [1, 0])
    result = blosc2.tensordot(x, y, axes=axes, chunks=(1, 4))
    assert result._native_execution_report["route"] == "native-tensordot"
    np.testing.assert_array_equal(result[:], np.tensordot(a, b, axes=axes))
    v = b[:, :, 0].T[::-1]
    result = blosc2.vecdot(x, v)
    assert result._native_execution_report["route"] == "native-vecdot"
    np.testing.assert_array_equal(result[:], npvecdot(a, v))


def test_matmul_read_error_not_retried():
    class Source:
        shape = (5, 6)
        dtype = np.dtype("float64")
        reads = 0

        def __getitem__(self, item):
            self.reads += 1
            raise OSError("reader stopped")

    source = Source()
    with pytest.raises(OSError, match="reader stopped"):
        blosc2.matmul(source, np.ones((6, 4)))
    assert source.reads == 1
