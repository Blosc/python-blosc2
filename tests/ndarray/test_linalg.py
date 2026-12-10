#######################################################################
# Copyright (c) 2019-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#######################################################################

import inspect
import warnings
from itertools import permutations

import numpy as np
import pytest

import blosc2
import blosc2.linalg as blosc2_linalg
import blosc2.utils as utils_mod
from blosc2 import blosc2_ext
from blosc2.lazyexpr import linalg_funcs
from blosc2.utils import _toggle_miniexpr, npvecdot

# Conditionally import torch for proxy tests
try:
    import torch

    PROXY_TEST_XP = [torch, np]
except ImportError:
    torch = None
    PROXY_TEST_XP = [np]


@pytest.mark.parametrize(
    ("ashape", "achunks", "ablocks"),
    [
        ((12, 10), (7, 5), (3, 3)),
        ((10,), (9,), (7,)),
        ((0,), (0,), (0,)),
        ((4, 10, 10), (2, 3, 4), (1, 2, 2)),
    ],
)
@pytest.mark.parametrize(
    ("bshape", "bchunks", "bblocks"),
    [
        ((10,), (4,), (2,)),
        ((10, 5), (3, 4), (1, 3)),
        ((10, 12), (2, 4), (1, 2)),
        ((3, 10, 3), (2, 2, 4), (1, 1, 2)),
        ((0,), (0,), (0,)),
        ((6, 3, 10, 10), (5, 2, 3, 4), (2, 1, 2, 2)),
    ],
)
@pytest.mark.parametrize(
    "dtype",
    [np.float32, np.float64],
)
def test_matmul(ashape, achunks, ablocks, bshape, bchunks, bblocks, dtype):
    a = blosc2.linspace(0, 1, dtype=dtype, shape=ashape, chunks=achunks, blocks=ablocks)
    b = blosc2.linspace(0, 1, dtype=dtype, shape=bshape, chunks=bchunks, blocks=bblocks)
    a_np = a[:]
    b_np = b[:]
    try:
        np_res = np.matmul(a_np, b_np)
        np_error = None
    except ValueError as e:
        np_res = None
        np_error = e

    if np_error is not None:
        with pytest.raises(type(np_error)):
            blosc2.matmul(a, b)
    else:
        b2_res = blosc2.matmul(a, b)
        np.testing.assert_allclose(b2_res[()], np_res, rtol=1e-6)


def test_toggle_miniexpr_updates_linalg_runtime_flag():
    old_flag = utils_mod.try_miniexpr
    try:
        _toggle_miniexpr(False)
        assert utils_mod.try_miniexpr is False
        assert blosc2_linalg.try_miniexpr is False

        _toggle_miniexpr(True)
        assert utils_mod.try_miniexpr is True
        assert blosc2_linalg.try_miniexpr is True
    finally:
        _toggle_miniexpr(old_flag)


def _set_pref_matmul_call_recorder(monkeypatch):
    calls = []
    original = blosc2.NDArray._set_pref_matmul

    def wrapped_set_pref_matmul(self, inputs, fp_accuracy):
        calls.append((self.shape, inputs["x1"].shape, inputs["x2"].shape, self.dtype))
        return original(self, inputs, fp_accuracy)

    monkeypatch.setattr(blosc2.NDArray, "_set_pref_matmul", wrapped_set_pref_matmul)
    return calls


def test_matmul_backend_selection_modes():
    original_mode = blosc2_ext.get_matmul_block_backend()
    try:
        assert blosc2_ext.get_selected_matmul_block_backend() in {"naive", "accelerate", "cblas"}

        blosc2_ext.set_matmul_block_backend("naive")
        assert blosc2_ext.get_matmul_block_backend() == "naive"
        assert blosc2_ext.get_selected_matmul_block_backend() == "naive"

        blosc2_ext.set_matmul_block_backend("auto")
        assert blosc2_ext.get_matmul_block_backend() == "auto"
        assert blosc2_ext.get_selected_matmul_block_backend() in {"naive", "accelerate", "cblas"}

        blosc2_ext.set_matmul_block_backend("cblas")
        assert blosc2_ext.get_matmul_block_backend() == "cblas"
        assert blosc2_ext.get_selected_matmul_block_backend() in {"naive", "cblas"}
    finally:
        blosc2_ext.set_matmul_block_backend(original_mode)


def test_get_matmul_library_for_cblas(monkeypatch):
    monkeypatch.setattr(blosc2.blosc2_ext, "get_selected_matmul_block_backend", lambda: "cblas")
    monkeypatch.setattr(
        blosc2.blosc2_ext,
        "get_loaded_matmul_cblas_library",
        lambda: "/tmp/libopenblas.so.0",
        raising=False,
    )
    assert blosc2.get_matmul_library() == "/tmp/libopenblas.so.0"


def test_get_matmul_library_for_accelerate(monkeypatch):
    monkeypatch.setattr(blosc2.blosc2_ext, "get_selected_matmul_block_backend", lambda: "accelerate")
    assert blosc2.get_matmul_library() == "Accelerate.framework"


def test_get_matmul_library_for_naive(monkeypatch):
    monkeypatch.setattr(blosc2.blosc2_ext, "get_selected_matmul_block_backend", lambda: "naive")
    assert blosc2.get_matmul_library() is None


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_matmul_uses_fast_path_for_supported_2d(monkeypatch, dtype):
    old_flag = utils_mod.try_miniexpr
    calls = _set_pref_matmul_call_recorder(monkeypatch)
    try:
        _toggle_miniexpr(True)
        a = blosc2.ones(shape=(400, 400), dtype=dtype, chunks=(200, 200), blocks=(100, 100))
        b = blosc2.full(shape=(400, 400), fill_value=2, dtype=dtype, chunks=(200, 200), blocks=(100, 100))

        with warnings.catch_warnings():
            # NumPy + Accelerate can emit spurious matmul RuntimeWarnings on macOS arm64.
            warnings.simplefilter("ignore", RuntimeWarning)
            c = blosc2.matmul(a, b, chunks=(200, 200), blocks=(100, 100))
            expected = np.matmul(a[:], b[:])

        assert calls == []
        assert c._native_execution_report["route"] == "native-gemm"
        np.testing.assert_allclose(c[:], expected, rtol=1e-6, atol=1e-6)
    finally:
        _toggle_miniexpr(old_flag)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_matmul_fast_path_many_inner_blocks(monkeypatch, dtype):
    old_flag = utils_mod.try_miniexpr
    calls = _set_pref_matmul_call_recorder(monkeypatch)
    try:
        _toggle_miniexpr(True)
        a = blosc2.ones(shape=(256, 384), dtype=dtype, chunks=(128, 192), blocks=(64, 64))
        b = blosc2.full(shape=(384, 256), fill_value=2, dtype=dtype, chunks=(192, 128), blocks=(64, 64))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            c = blosc2.matmul(a, b, chunks=(128, 128), blocks=(64, 64))
            expected = np.matmul(a[:], b[:])

        assert calls == []
        assert c._native_execution_report["route"] == "native-gemm"
        np.testing.assert_allclose(c[:], expected, rtol=1e-6, atol=1e-6)
    finally:
        _toggle_miniexpr(old_flag)


def test_matmul_integer_bypasses_float_prefilter(monkeypatch):
    old_flag = utils_mod.try_miniexpr
    calls = _set_pref_matmul_call_recorder(monkeypatch)
    try:
        _toggle_miniexpr(True)
        a = blosc2.ones(shape=(200, 200), dtype=np.int64, chunks=(100, 100), blocks=(50, 50))
        b = blosc2.full(shape=(200, 200), fill_value=2, dtype=np.int64, chunks=(100, 100), blocks=(50, 50))

        c = blosc2.matmul(a, b, chunks=(100, 100), blocks=(50, 50))

        assert calls == []
        np.testing.assert_allclose(c[:], np.matmul(a[:], b[:]), rtol=1e-6, atol=1e-6)
    finally:
        _toggle_miniexpr(old_flag)


@pytest.mark.parametrize("dtype", ["int8", "uint64"])
def test_native_integer_batched_matmul(dtype, tmp_path, monkeypatch):
    if not getattr(blosc2_ext, "_matmul_integer_available", lambda: False)():
        pytest.skip("Requires the C integer contraction")
    rng = np.random.default_rng(42)
    left = rng.integers(30, 120, (2, 1, 5, 135), dtype=dtype)
    right = rng.integers(30, 120, (1, 3, 135, 7), dtype=dtype)
    a = blosc2.asarray(left, chunks=(1, 1, 3, 33), urlpath=tmp_path / "left.b2nd")
    b = blosc2.asarray(right, chunks=(1, 2, 29, 4))

    def forbidden(*args, **kwargs):
        pytest.fail("Integer matrix product used the Python chunk loop")

    monkeypatch.setattr(blosc2_linalg, "_matmul_chunked", forbidden)
    path = tmp_path / "product.b2nd"
    result = a @ b
    np.testing.assert_array_equal(result[:], left @ right)
    blosc2.matmul(a, b, chunks=(2, 1, 4, 5), urlpath=path)
    np.testing.assert_array_equal(blosc2.open(path)[:], left @ right)
    with pytest.raises(ValueError, match="aliases"):
        blosc2.matmul(a, b, urlpath=a.urlpath, mode="w")
    np.testing.assert_array_equal(a[:], left)


def test_integer_contractions_reuse_native_routes(monkeypatch, automatic_native_runtime):
    if not getattr(blosc2_ext, "_matmul_integer_available", lambda: False)():
        pytest.skip("Requires the C integer contraction")
    left = np.arange(60, dtype=np.int8).reshape(5, 12)
    right = np.arange(84, dtype=np.int8).reshape(12, 7)
    a, b = blosc2.asarray(left), blosc2.asarray(right)
    calls = []
    native_matmul = blosc2_ext._matmul_integer

    def matmul(*args):
        calls.append(1)
        return native_matmul(*args)

    monkeypatch.setattr(blosc2_ext, "_matmul_integer", matmul)
    np.testing.assert_array_equal(blosc2.tensordot(a, b, axes=1)[:], left @ right)
    assert calls == [1]
    original_sum = blosc2.LazyExpr.sum
    routes = []

    def sum_expr(expr, *args, **kwargs):
        result = original_sum(expr, *args, **kwargs)
        routes.append(expr._native_execution_report["route"])
        return result

    monkeypatch.setattr(blosc2.LazyExpr, "sum", sum_expr)
    np.testing.assert_array_equal(blosc2.vecdot(a, a)[:], np.sum(left * left, axis=1, dtype="int8"))
    assert routes == ["c-blosc2-typed-storage-sink"]


def test_matmul_falls_back_for_nd_inputs(monkeypatch):
    old_flag = utils_mod.try_miniexpr
    calls = _set_pref_matmul_call_recorder(monkeypatch)
    try:
        _toggle_miniexpr(True)
        a = blosc2.ones(shape=(2, 40, 40), dtype=np.float64, chunks=(1, 20, 20), blocks=(1, 10, 10))
        b = blosc2.full(
            shape=(2, 40, 40), fill_value=2, dtype=np.float64, chunks=(1, 20, 20), blocks=(1, 10, 10)
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            c = blosc2.matmul(a, b, chunks=(1, 20, 20), blocks=(1, 10, 10))
            expected = np.matmul(a[:], b[:])

        assert calls == []
        np.testing.assert_allclose(c[:], expected, rtol=1e-6, atol=1e-6)
    finally:
        _toggle_miniexpr(old_flag)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_matmul_falls_back_for_misaligned_blocks(monkeypatch, dtype):
    old_flag = utils_mod.try_miniexpr
    calls = _set_pref_matmul_call_recorder(monkeypatch)
    try:
        _toggle_miniexpr(True)
        a = blosc2.ones(shape=(400, 400), dtype=dtype, chunks=(200, 200), blocks=(120, 100))
        b = blosc2.full(shape=(400, 400), fill_value=2, dtype=dtype, chunks=(200, 200), blocks=(100, 100))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            c = blosc2.matmul(a, b, chunks=(200, 200), blocks=(120, 100))
            expected = np.matmul(a[:], b[:])

        assert calls == []
        np.testing.assert_allclose(c[:], expected, rtol=1e-6, atol=1e-6)
    finally:
        _toggle_miniexpr(old_flag)


def test_matmul_falls_back_for_dtype_mismatch(monkeypatch):
    old_flag = utils_mod.try_miniexpr
    calls = _set_pref_matmul_call_recorder(monkeypatch)
    try:
        _toggle_miniexpr(True)
        a = blosc2.ones(shape=(200, 200), dtype=np.float32, chunks=(100, 100), blocks=(50, 50))
        b = blosc2.full(shape=(200, 200), fill_value=2, dtype=np.float64, chunks=(100, 100), blocks=(50, 50))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            c = blosc2.matmul(a, b, chunks=(100, 100), blocks=(50, 50))
            expected = np.matmul(a[:], b[:])

        assert calls == []
        np.testing.assert_allclose(c[:], expected, rtol=1e-6, atol=1e-6)
    finally:
        _toggle_miniexpr(old_flag)


def test_matmul_limits_blas_threads_for_cblas(monkeypatch):
    monkeypatch.setattr(blosc2.blosc2_ext, "_matmul_float", lambda *args, **kwargs: None)
    old_flag = utils_mod.try_miniexpr
    calls = []

    class FakeThreadpoolLimits:
        def __init__(self, *, limits, user_api):
            calls.append(("init", limits, user_api))

        def __enter__(self):
            calls.append("enter")
            return self

        def __exit__(self, exc_type, exc, tb):
            calls.append(("exit", exc_type))
            return False

    monkeypatch.setattr(blosc2_linalg, "threadpool_limits", FakeThreadpoolLimits)
    monkeypatch.setattr(blosc2_linalg.sys, "platform", "linux")
    monkeypatch.setattr(blosc2.blosc2_ext, "get_selected_matmul_block_backend", lambda: "cblas")
    try:
        _toggle_miniexpr(True)
        a = blosc2.ones(shape=(200, 200), dtype=np.float64, chunks=(100, 100), blocks=(50, 50))
        b = blosc2.full(shape=(200, 200), fill_value=2, dtype=np.float64, chunks=(100, 100), blocks=(50, 50))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            c = blosc2.matmul(a, b, chunks=(100, 100), blocks=(50, 50))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            expected = np.matmul(a[:], b[:])
        np.testing.assert_allclose(c[:], expected, rtol=1e-6, atol=1e-6)
        assert calls == [("init", 1, "blas"), "enter", ("exit", None)]
    finally:
        _toggle_miniexpr(old_flag)


def test_matmul_keeps_blas_threads_over_limit(monkeypatch):
    monkeypatch.setattr(blosc2.blosc2_ext, "_matmul_float", lambda *args, **kwargs: None)
    old_flag = utils_mod.try_miniexpr

    def unexpected_threadpool_limits(*args, **kwargs):
        raise AssertionError("threadpool_limits should not be used above the CBLAS block threshold")

    monkeypatch.setattr(blosc2_linalg, "threadpool_limits", unexpected_threadpool_limits)
    monkeypatch.setattr(blosc2.blosc2_ext, "get_selected_matmul_block_backend", lambda: "cblas")
    try:
        _toggle_miniexpr(True)
        a = blosc2.ones(shape=(400, 400), dtype=np.float64, chunks=(400, 400), blocks=(200, 200))
        b = blosc2.full(
            shape=(400, 400), fill_value=2, dtype=np.float64, chunks=(400, 400), blocks=(200, 200)
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            c = blosc2.matmul(a, b, chunks=(400, 400), blocks=(200, 200))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            expected = np.matmul(a[:], b[:])
        np.testing.assert_allclose(c[:], expected, rtol=1e-6, atol=1e-6)
    finally:
        _toggle_miniexpr(old_flag)


def test_matmul_keeps_blas_threads_on_darwin(monkeypatch):
    monkeypatch.setattr(blosc2.blosc2_ext, "_matmul_float", lambda *args, **kwargs: None)
    old_flag = utils_mod.try_miniexpr

    def unexpected_threadpool_limits(*args, **kwargs):
        raise AssertionError("threadpool_limits should not be used on darwin")

    monkeypatch.setattr(blosc2_linalg, "threadpool_limits", unexpected_threadpool_limits)
    monkeypatch.setattr(blosc2_linalg.sys, "platform", "darwin")
    monkeypatch.setattr(blosc2.blosc2_ext, "get_selected_matmul_block_backend", lambda: "cblas")
    try:
        _toggle_miniexpr(True)
        a = blosc2.ones(shape=(200, 200), dtype=np.float64, chunks=(100, 100), blocks=(50, 50))
        b = blosc2.full(shape=(200, 200), fill_value=2, dtype=np.float64, chunks=(100, 100), blocks=(50, 50))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            c = blosc2.matmul(a, b, chunks=(100, 100), blocks=(50, 50))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            expected = np.matmul(a[:], b[:])
        np.testing.assert_allclose(c[:], expected, rtol=1e-6, atol=1e-6)
    finally:
        _toggle_miniexpr(old_flag)


def test_matmul_keeps_blas_threads_non_cblas(monkeypatch):
    monkeypatch.setattr(blosc2.blosc2_ext, "_matmul_float", lambda *args, **kwargs: None)
    old_flag = utils_mod.try_miniexpr

    def unexpected_threadpool_limits(*args, **kwargs):
        raise AssertionError("threadpool_limits should not be used for non-cblas backends")

    monkeypatch.setattr(blosc2_linalg, "threadpool_limits", unexpected_threadpool_limits)
    monkeypatch.setattr(blosc2.blosc2_ext, "get_selected_matmul_block_backend", lambda: "naive")
    try:
        _toggle_miniexpr(True)
        a = blosc2.ones(shape=(200, 200), dtype=np.float64, chunks=(100, 100), blocks=(50, 50))
        b = blosc2.full(shape=(200, 200), fill_value=2, dtype=np.float64, chunks=(100, 100), blocks=(50, 50))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            c = blosc2.matmul(a, b, chunks=(100, 100), blocks=(50, 50))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            expected = np.matmul(a[:], b[:])
        np.testing.assert_allclose(c[:], expected, rtol=1e-6, atol=1e-6)
    finally:
        _toggle_miniexpr(old_flag)


def test_matmul_keeps_blas_threads_no_tpctl(monkeypatch):
    monkeypatch.setattr(blosc2.blosc2_ext, "_matmul_float", lambda *args, **kwargs: None)
    """Without threadpoolctl installed, the BLAS thread limit is left alone."""
    old_flag = utils_mod.try_miniexpr
    monkeypatch.setattr(blosc2_linalg, "threadpool_limits", None)
    monkeypatch.setattr(blosc2.blosc2_ext, "get_selected_matmul_block_backend", lambda: "cblas")
    try:
        _toggle_miniexpr(True)
        a = blosc2.ones(shape=(200, 200), dtype=np.float64, chunks=(100, 100), blocks=(50, 50))
        b = blosc2.full(shape=(200, 200), fill_value=2, dtype=np.float64, chunks=(100, 100), blocks=(50, 50))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            c = blosc2.matmul(a, b, chunks=(100, 100), blocks=(50, 50))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            expected = np.matmul(a[:], b[:])
        np.testing.assert_allclose(c[:], expected, rtol=1e-6, atol=1e-6)
    finally:
        _toggle_miniexpr(old_flag)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_matmul_complex_falls_back_to_chunked(monkeypatch, dtype):
    old_flag = utils_mod.try_miniexpr
    calls = _set_pref_matmul_call_recorder(monkeypatch)
    try:
        _toggle_miniexpr(True)
        a = blosc2.asarray(np.ones((100, 100), dtype=dtype))
        b = blosc2.asarray(np.full((100, 100), 2 + 0j, dtype=dtype))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            c = blosc2.matmul(a, b, chunks=(50, 50), blocks=(25, 25))
            expected = np.matmul(a[:], b[:])

        assert calls == []
        np.testing.assert_allclose(c[:], expected, rtol=1e-6, atol=1e-6)
    finally:
        _toggle_miniexpr(old_flag)


def test_matmul_fast_path_failure_falls_back(monkeypatch):
    monkeypatch.setattr(blosc2.blosc2_ext, "_matmul_float", lambda *args, **kwargs: None)
    old_flag = utils_mod.try_miniexpr

    def failing_set_pref_matmul(self, inputs, fp_accuracy):
        raise RuntimeError("boom")

    monkeypatch.setattr(blosc2.NDArray, "_set_pref_matmul", failing_set_pref_matmul)
    try:
        _toggle_miniexpr(True)
        a = blosc2.ones(shape=(200, 200), dtype=np.float64, chunks=(100, 100), blocks=(50, 50))
        b = blosc2.full(shape=(200, 200), fill_value=2, dtype=np.float64, chunks=(100, 100), blocks=(50, 50))

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)
            with pytest.warns(RuntimeWarning, match="falling back to chunked path"):
                c = blosc2.matmul(a, b, chunks=(100, 100), blocks=(50, 50))
            expected = np.matmul(a[:], b[:])

        np.testing.assert_allclose(c[:], expected, rtol=1e-6, atol=1e-6)
    finally:
        _toggle_miniexpr(old_flag)


# The matmul prefilter runs on C-Blosc2's threads when nthreads > 1 (none on WASM)
PREFILTER_NTHREADS = [1, pytest.param(4, marks=pytest.mark.skipif(blosc2.IS_WASM, reason="no threads"))]


def _int_valued_operands(dtype, nthreads, shape=(200, 200)):
    # One chunk with 16 blocks per operand; integer values keep every product sum exact
    rng = np.random.default_rng(0)
    a = rng.integers(-2, 3, shape).astype(dtype)
    b = rng.integers(-2, 3, shape).astype(dtype)
    cparams = blosc2.CParams(nthreads=nthreads)
    x1 = blosc2.asarray(a, chunks=shape, blocks=(50, 50), cparams=cparams)
    x2 = blosc2.asarray(b, chunks=shape, blocks=(50, 50), cparams=cparams)
    return a, b, x1, x2, cparams


# float16 and longdouble are kind "f" too, but the prefilter has float32/float64 kernels only
@pytest.mark.parametrize(
    "dtype",
    [
        np.float16,
        pytest.param(
            np.longdouble,
            marks=pytest.mark.skipif(np.dtype(np.longdouble).itemsize <= 8, reason="longdouble is float64"),
        ),
    ],
)
def test_matmul_fast_path_skips_float_dtypes_without_kernel(monkeypatch, dtype):
    old_flag = utils_mod.try_miniexpr
    calls = _set_pref_matmul_call_recorder(monkeypatch)
    try:
        _toggle_miniexpr(True)
        a, b, x1, x2, _ = _int_valued_operands(dtype, nthreads=1)
        c = blosc2.matmul(x1, x2, chunks=(200, 200), blocks=(50, 50))

        assert calls == []
        assert c.dtype == dtype
        np.testing.assert_array_equal(c[:], np.matmul(a, b))
    finally:
        _toggle_miniexpr(old_flag)


@pytest.mark.parametrize(
    ("dtype1", "dtype2", "out_dtype"),
    [
        (np.complex128, np.complex128, np.complex128),
        (np.bool_, np.bool_, np.bool_),
        (np.int16, np.int16, np.int16),
        (np.float16, np.float16, np.float16),
        ([("x", "<f8")], [("x", "<f8")], [("x", "<f8")]),
        (np.float32, np.float32, np.float64),
        (np.float32, np.float64, np.float64),
        # non-native byte order on any host
        (np.dtype(np.float64).newbyteorder(),) * 3,
    ],
)
def test_set_pref_matmul_rejects_dtypes_without_kernel(dtype1, dtype2, out_dtype):
    # The prefilter runs without the GIL and cannot raise, so the dtypes are checked when it is set
    x1 = blosc2.zeros((100, 100), dtype=dtype1, chunks=(100, 100), blocks=(50, 50))
    x2 = blosc2.zeros((100, 100), dtype=dtype2, chunks=(100, 100), blocks=(50, 50))
    out = blosc2.zeros((100, 100), dtype=out_dtype, chunks=(100, 100), blocks=(50, 50))
    with pytest.raises(TypeError, match="fast matmul path"):
        out._set_pref_matmul({"x1": x1, "x2": x2}, fp_accuracy=blosc2.FPAccuracy.DEFAULT)
    assert not out.schunk._has_prefilter


@pytest.mark.parametrize("nthreads", PREFILTER_NTHREADS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
def test_matmul_prefilter_supported_dtypes(dtype, nthreads):
    # blosc2.matmul() only sends floats to the prefilter; the int kernels are driven directly
    a, b, x1, x2, cparams = _int_valued_operands(dtype, nthreads)
    out = blosc2.zeros((200, 200), dtype=dtype, chunks=(200, 200), blocks=(50, 50), cparams=cparams)
    out._set_pref_matmul({"x1": x1, "x2": x2}, fp_accuracy=blosc2.FPAccuracy.DEFAULT)
    try:
        data = np.empty(out.schunk.chunksize, dtype=np.uint8)
        for nchunk in range(out.schunk.nchunks):
            out.schunk.update_data(nchunk, data, copy=False)
    finally:
        out.schunk.remove_prefilter("miniexpr")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)
        np.testing.assert_array_equal(out[:], np.matmul(a, b))


def _small_int_operands(mkn, dtype):
    # Small integers, so that float32 and float64 products are exact.  Not constant: with
    # ones()/full() all chunks hold the same values, which hides reading the wrong chunk.
    m, k, n = mkn
    rng = np.random.default_rng(0)
    a = rng.integers(-3, 4, size=(m, k)).astype(dtype)
    b = rng.integers(-3, 4, size=(k, n)).astype(dtype)
    return a, b


@pytest.mark.parametrize(
    ("mkn", "achunks", "bchunks"),
    [
        ((200, 100, 100), (100, 100), (100, 100)),  # 2 chunks along the output rows
        ((100, 100, 200), (100, 100), (100, 100)),  # 2 chunks along the output columns
        ((100, 200, 100), (100, 100), (100, 100)),  # 2 chunks along K
        ((300, 250, 200), (100, 100), (100, 100)),  # all three, partial last chunks
        ((200, 300, 150), (100, 150), (150, 50)),  # non-square chunks
    ],
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nthreads", PREFILTER_NTHREADS)
def test_matmul_fast_path_multichunk(monkeypatch, mkn, achunks, bchunks, dtype, nthreads):
    old_flag = utils_mod.try_miniexpr
    calls = _set_pref_matmul_call_recorder(monkeypatch)
    try:
        _toggle_miniexpr(True)
        a, b = _small_int_operands(mkn, dtype)
        cparams = blosc2.CParams(nthreads=nthreads)
        x1 = blosc2.asarray(a, chunks=achunks, blocks=(50, 50), cparams=cparams)
        x2 = blosc2.asarray(b, chunks=bchunks, blocks=(50, 50), cparams=cparams)

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)
            c = blosc2.matmul(x1, x2, chunks=(achunks[0], bchunks[1]), blocks=(50, 50), cparams=cparams)
            expected = a @ b

        assert calls == []
        assert c._native_execution_report["route"] == "native-gemm"
        np.testing.assert_array_equal(c[:], expected)
    finally:
        _toggle_miniexpr(old_flag)


def _nan_padded(data, chunks, cparams):
    # Shrinking leaves the cut values in the chunks' padding
    big = np.full((data.shape[0] + 60, data.shape[1] + 60), np.nan, dtype=data.dtype)
    big[: data.shape[0], : data.shape[1]] = data
    arr = blosc2.asarray(big, chunks=chunks, blocks=(50, 50), cparams=cparams)
    arr.resize(data.shape)
    return arr


@pytest.mark.parametrize(
    ("mkn", "chunks"),
    [
        ((130, 170, 90), (100, 100)),  # 2 chunks along K, the last one ends inside a block
        ((170, 170, 170), (200, 200)),  # 1 chunk along K, ends inside a block
        ((100, 100, 100), (200, 200)),  # the last 2 blocks along K are only padding
        ((120, 120, 120), (200, 200)),  # both
    ],
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nthreads", PREFILTER_NTHREADS)
def test_matmul_fast_path_ignores_padding(monkeypatch, mkn, chunks, dtype, nthreads):
    # The prefilter multiplies whole blocks, so along K it also reads the chunks' padding,
    # which need not hold zeros (full() fills it as well)
    old_flag = utils_mod.try_miniexpr
    calls = _set_pref_matmul_call_recorder(monkeypatch)
    try:
        _toggle_miniexpr(True)
        a, b = _small_int_operands(mkn, dtype)
        cparams = blosc2.CParams(nthreads=nthreads)
        x1 = _nan_padded(a, chunks, cparams)
        x2 = _nan_padded(b, chunks, cparams)

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)
            c = blosc2.matmul(x1, x2, chunks=chunks, blocks=(50, 50), cparams=cparams)
            expected = a @ b

        assert calls == []
        assert c._native_execution_report["route"] == "native-gemm"
        np.testing.assert_array_equal(c[:], expected)
    finally:
        _toggle_miniexpr(old_flag)


@pytest.mark.parametrize(
    ("achunks", "bchunks", "outchunks"),
    [
        ((100, 100), (100, 100), (50, 100)),  # output chunk rows differ from A's
        ((100, 100), (100, 100), (100, 50)),  # output chunk columns differ from B's
        ((100, 100), (50, 100), (100, 100)),  # A and B chunk K differently
    ],
)
def test_matmul_fast_path_needs_shared_chunk_grid(monkeypatch, achunks, bchunks, outchunks):
    # The prefilter maps output chunks onto A's and B's chunks one to one; other layouts
    # gave wrong results, errors or crashes there, so they must take the chunked path
    old_flag = utils_mod.try_miniexpr
    calls = _set_pref_matmul_call_recorder(monkeypatch)
    try:
        _toggle_miniexpr(True)
        a, b = _small_int_operands((200, 200, 200), np.float64)
        x1 = blosc2.asarray(a, chunks=achunks, blocks=(50, 50))
        x2 = blosc2.asarray(b, chunks=bchunks, blocks=(50, 50))

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)
            c = blosc2.matmul(x1, x2, chunks=outchunks, blocks=(50, 50))
            expected = a @ b

        assert calls == []
        np.testing.assert_array_equal(c[:], expected)
    finally:
        _toggle_miniexpr(old_flag)


@pytest.mark.parametrize(
    ("ashape", "achunks", "ablocks"),
    [
        ((12, 10), (7, 5), (3, 3)),
        ((10,), (9,), (7,)),
    ],
)
@pytest.mark.parametrize(
    ("bshape", "bchunks", "bblocks"),
    [
        ((10,), (4,), (2,)),
        ((10, 5), (3, 4), (1, 3)),
        ((10, 12), (2, 4), (1, 2)),
    ],
)
@pytest.mark.parametrize(
    "dtype",
    [np.complex64, np.complex128],
)
def test_matmul_complex(ashape, achunks, ablocks, bshape, bchunks, bblocks, dtype):
    real_part = blosc2.linspace(0, 1, shape=ashape, chunks=achunks, blocks=ablocks, dtype=dtype)
    imag_part = blosc2.linspace(0, 1, shape=ashape, chunks=achunks, blocks=ablocks, dtype=dtype)
    complex_matrix_a = real_part + 1j * imag_part
    a = blosc2.asarray(complex_matrix_a)

    real_part = blosc2.linspace(1, 2, shape=bshape, chunks=bchunks, blocks=bblocks, dtype=dtype)
    imag_part = blosc2.linspace(1, 2, shape=bshape, chunks=bchunks, blocks=bblocks, dtype=dtype)
    complex_matrix_b = real_part + 1j * imag_part
    b = blosc2.asarray(complex_matrix_b)

    c = blosc2.matmul(a, b)

    na = a[:]
    nb = b[:]
    nc = np.matmul(na, nb)

    np.testing.assert_allclose(c, nc, rtol=1e-6)


@pytest.mark.parametrize(
    ("ashape", "achunks", "ablocks"),
    [
        ((12, 11), (7, 5), (3, 1)),
        ((0, 0), (0, 0), (0, 0)),
        ((10,), (4,), (2,)),
    ],
)
@pytest.mark.parametrize(
    ("bshape", "bchunks", "bblocks"),
    [
        ((1, 5), (1, 4), (1, 3)),
        ((4, 6), (2, 4), (1, 3)),
        ((5,), (4,), (2,)),
    ],
)
def test_shapes(ashape, achunks, ablocks, bshape, bchunks, bblocks):
    a = blosc2.linspace(0, 10, shape=ashape, chunks=achunks, blocks=ablocks)
    b = blosc2.linspace(0, 10, shape=bshape, chunks=bchunks, blocks=bblocks)

    with pytest.raises(ValueError):
        blosc2.matmul(a, b)

    with pytest.raises(ValueError):
        blosc2.matmul(b, a)


@pytest.mark.parametrize(
    "scalar",
    [
        5,  # int
        5.3,  # float
        1 + 2j,  # complex
        np.int8(5),  # NumPy int8
        np.int16(5),  # NumPy int16
        np.int32(5),  # NumPy int32
        np.int64(5),  # NumPy int64
        np.float32(5.3),  # NumPy float32
        np.float64(5.3),  # NumPy float64
        np.complex64(1 + 2j),  # NumPy complex64
        np.complex128(1 + 2j),  # NumPy complex128
    ],
)
def test_matmul_scalars(scalar):
    vector = blosc2.asarray(np.array([1, 2, 3]))

    with pytest.raises(ValueError):
        blosc2.matmul(scalar, vector)

    with pytest.raises(ValueError):
        blosc2.matmul(vector, scalar)

    with pytest.raises(ValueError):
        blosc2.matmul(scalar, scalar)


@pytest.mark.parametrize(
    "ashape",
    [
        (12, 10, 10),
        (3, 3, 3),
    ],
)
@pytest.mark.parametrize(
    "bshape",
    [
        (10, 10, 10, 11),
        (3, 2),
    ],
)
def test_dims(ashape, bshape):
    a = blosc2.linspace(0, 10, shape=ashape)
    b = blosc2.linspace(0, 1, shape=bshape)
    a_np = a[:]
    b_np = b[:]

    try:
        np_res = np.matmul(a_np, b_np)
        np_error = None
    except ValueError as e:
        np_res = None
        np_error = e

    if np_error is not None:
        with pytest.raises(type(np_error)):
            blosc2.matmul(a, b)
    else:
        b2_res = blosc2.matmul(a, b)
        np.testing.assert_allclose(b2_res[:], np_res)


@pytest.mark.parametrize(
    ("ashape", "achunks", "ablocks", "adtype"),
    [
        ((7, 10), (7, 5), (3, 5), np.float32),
        ((10,), (9,), (7,), np.complex64),
    ],
)
@pytest.mark.parametrize(
    ("bshape", "bchunks", "bblocks", "bdtype"),
    [
        ((10,), (4,), (2,), np.float64),
        ((10, 6), (9, 4), (2, 3), np.complex128),
        ((10, 12), (2, 4), (1, 2), np.complex128),
    ],
)
def test_special_cases(ashape, achunks, ablocks, adtype, bshape, bchunks, bblocks, bdtype):
    a = blosc2.linspace(0, 10, dtype=adtype, shape=ashape, chunks=achunks, blocks=ablocks)
    b = blosc2.linspace(0, 10, dtype=bdtype, shape=bshape, chunks=bchunks, blocks=bblocks)
    c = blosc2.matmul(a, b)

    na = a[:]
    nb = b[:]
    nc = np.matmul(na, nb)

    np.testing.assert_allclose(c, nc, rtol=1e-6)


def test_matmul_disk():
    a = blosc2.linspace(0, 1, shape=(3, 4), urlpath="a_test.b2nd", mode="w")
    b = blosc2.linspace(0, 1, shape=(4, 2), urlpath="b_test.b2nd", mode="w")
    c = blosc2.matmul(a, b, urlpath="c_test.b2nd", mode="w")

    na = a[:]
    nb = b[:]
    nc = np.matmul(na, nb)

    np.testing.assert_allclose(c, nc, rtol=1e-6)

    blosc2.remove_urlpath("a_test.b2nd")
    blosc2.remove_urlpath("b_test.b2nd")
    blosc2.remove_urlpath("c_test.b2nd")


@pytest.mark.heavy
@pytest.mark.parametrize(
    ("shape1", "chunk1", "block1", "shape2", "chunk2", "block2", "chunkres", "axes"),
    [
        # 1Dx1D->scalar (uneven chunks)
        ((50,), (17,), (5,), (50,), (13,), (5,), (), 1),
        # 2Dx2D->matrix multiplication
        (
            (30, 40),
            (17, 21),
            (8, 10),  # chunks not multiples of shape
            (40, 20),
            (19, 20),
            (9, 10),
            (10, 5),
            ([1], [0]),
        ),
        # 2Dx2D->axes arg integer
        ((10, 13), (7, 2), (3, 1), (12, 10), (4, 5), (3, 3), (3, 5), 1),
        # 3Dx3D->contraction along last/first
        (
            (10, 20, 30),
            (9, 11, 17),
            (5, 5, 5),  # uneven chunks
            (30, 15, 5),
            (16, 15, 5),
            (8, 15, 5),
            (7, 6, 3, 1),
            ([2], [0]),
        ),
        # 4Dx3D->contraction along two axes
        (
            (6, 7, 8, 9),
            (5, 6, 7, 8),
            (3, 3, 3, 3),
            (8, 9, 5),
            (7, 9, 5),
            (3, 5, 5),
            (4, 5, 2),
            ([2, 3], [0, 1]),
        ),
        # 2Dx1D->matrix-vector multiplication
        (
            (12, 7),
            (11, 7),
            (5, 7),  # chunks not multiples
            (7,),
            (5,),
            (5,),
            (5,),
            ([1], [0]),
        ),
        # 3Dx2D->like batched matmul
        (
            (5, 6, 7),
            (4, 5, 6),
            (2, 3, 3),  # uneven chunks
            (7, 4),
            (6, 4),
            (3, 4),
            (2, 5, 3),
            ([2], [0]),
        ),
        # 1Dx3D->tensor contraction
        ((20,), (9,), (4,), (20, 4, 5), (19, 3, 5), (10, 2, 5), (3, 3), ([0], [0])),
        # 4Dx4D->reduce over 3 axes
        (
            (5, 6, 7, 8),
            (4, 5, 6, 7),
            (2, 3, 3, 4),
            (7, 8, 6, 10),
            (6, 7, 5, 9),
            (3, 4, 3, 5),
            (3, 7),
            ([1, 2, 3], [2, 0, 1]),
        ),
        # 5Dx5D->no reduce
        (
            (1, 2, 1, 5, 3),
            (1, 1, 1, 2, 2),
            (1, 1, 1, 1, 1),
            (2, 3, 2, 1, 5),
            (1, 2, 1, 1, 3),
            (1, 2, 1, 1, 1),
            (1, 2, 1, 2, 2, 2, 1, 2, 1, 3),  # output dims = 10
            ([], []),
        ),
    ],
)
@pytest.mark.parametrize(
    "dtype",
    [
        np.int32,
        np.int64,
        np.float32,
        np.float64,
    ],
)
def test_tensordot(shape1, chunk1, block1, shape2, chunk2, block2, chunkres, axes, dtype):
    # Create operands with requested dtype
    a_b2 = blosc2.arange(0, np.prod(shape1), shape=shape1, chunks=chunk1, blocks=block1, dtype=dtype)
    a_np = a_b2[()]  # decompress
    b_b2 = blosc2.arange(0, np.prod(shape2), shape=shape2, chunks=chunk2, blocks=block2, dtype=dtype)
    b_np = b_b2[()]  # decompress

    # NumPy reference and Blosc2 comparison
    np_raised = None
    try:
        res_np = np.tensordot(a_np, b_np, axes=axes)
    except Exception as e:
        np_raised = type(e)

    if np_raised is not None:
        # Expect Blosc2 to raise the same type
        with pytest.raises(np_raised):
            blosc2.tensordot(a_b2, b_b2, axes=axes, chunks=chunkres)
    else:
        # Both should succeed
        res_np = np.tensordot(a_np, b_np, axes=axes)
        res_b2 = blosc2.tensordot(a_b2, b_b2, axes=axes, chunks=chunkres, fast_path=False)  # test slow path
        res_b2_np = res_b2[...]

        # Assertions
        assert res_b2_np.shape == res_np.shape
        if np.issubdtype(dtype, np.floating):
            np.testing.assert_allclose(res_b2_np, res_np, rtol=1e-5, atol=1e-6)
        else:
            np.testing.assert_array_equal(res_b2_np, res_np)

        res_b2 = blosc2.tensordot(a_b2, b_b2, axes=axes, chunks=chunkres, fast_path=True)  # test fast path
        # Assertions
        assert res_b2_np.shape == res_np.shape
        if np.issubdtype(dtype, np.floating):
            np.testing.assert_allclose(res_b2_np, res_np, rtol=1e-5, atol=1e-6)
        else:
            np.testing.assert_array_equal(res_b2_np, res_np)


@pytest.mark.parametrize(
    ("shape1", "chunk1", "block1", "shape2", "chunk2", "block2", "chunkres"),
    [
        # 1Dx1D->valid
        ((50,), (17,), (5,), (21,), (13,), (5,), (10, 5)),
        # 2Dx1D->error
        ((50, 22), (17, 21), (5, 3), (50,), (13,), (5,), (12, 13, 10)),
    ],
)
@pytest.mark.parametrize(
    "dtype",
    [
        np.int32,
        np.int64,
        np.float32,
        np.float64,
    ],
)
def test_outer(shape1, chunk1, block1, shape2, chunk2, block2, chunkres, dtype):
    # test outer
    # Create operands with requested dtype
    a_b2 = blosc2.arange(0, np.prod(shape1), shape=shape1, chunks=chunk1, blocks=block1, dtype=dtype)
    a_np = a_b2[()]  # decompress
    b_b2 = blosc2.arange(0, np.prod(shape2), shape=shape2, chunks=chunk2, blocks=block2, dtype=dtype)
    b_np = b_b2[()]  # decompress
    # NumPy reference and Blosc2 comparison
    res_np = np.outer(a_np, b_np)
    if len(shape1) > 1 or len(shape2) > 1:
        with pytest.raises(ValueError):
            res_b2 = blosc2.outer(a_b2, b_b2, chunks=chunkres, fast_path=False)  # test slow path
    else:
        res_b2 = blosc2.outer(a_b2, b_b2, chunks=chunkres, fast_path=False)  # test slow path
        res_b2_np = res_b2[...]

        # Assertions
        assert res_b2_np.shape == res_np.shape
        if np.issubdtype(dtype, np.floating):
            np.testing.assert_allclose(res_b2_np, res_np, rtol=1e-5, atol=1e-6)
        else:
            np.testing.assert_array_equal(res_b2_np, res_np)

        res_b2 = blosc2.outer(a_b2, b_b2, chunks=chunkres, fast_path=True)  # test fast path
        # Assertions
        assert res_b2_np.shape == res_np.shape
        if np.issubdtype(dtype, np.floating):
            np.testing.assert_allclose(res_b2_np, res_np, rtol=1e-5, atol=1e-6)
        else:
            np.testing.assert_array_equal(res_b2_np, res_np)


@pytest.mark.parametrize(
    ("shape1", "chunk1", "block1", "shape2", "chunk2", "block2", "chunkres", "axis"),
    [
        # 1Dx1D->scalar
        ((50,), (17,), (5,), (50,), (13,), (5,), (), -1),
        # 2Dx2D
        (
            (30, 40),
            (17, 21),
            (8, 10),
            (30, 40),
            (19, 20),
            (9, 10),
            (10,),
            -1,
        ),
        # 3Dx3D
        (
            (10, 1, 5),
            (9, 1, 1),
            (5, 1, 1),
            (10, 1, 1),
            (4, 1, 1),
            (3, 1, 1),
            (3, 3),
            -2,
        ),
        # 4Dx3D
        (
            (6, 7, 8, 9),
            (5, 6, 7, 8),
            (3, 3, 3, 3),
            (1, 7, 8, 1),
            (1, 7, 3, 1),
            (1, 3, 2, 1),
            (4, 5, 2),
            -2,
        ),
        # 2Dx1D->broadcastable to (12, 7)
        (
            (12, 7),
            (11, 7),
            (5, 7),
            (7,),
            (5,),
            (2,),
            (5,),
            -1,
        ),
        # 3Dx2D->broadcastable to (1, 6, 7)
        (
            (5, 6, 7),
            (4, 5, 6),
            (2, 3, 3),
            (6, 7),
            (6, 4),
            (3, 4),
            (3, 2),
            -2,
        ),
        # 1Dx3D -> broadcastable to (1, 1, 20)
        ((20,), (9,), (4,), (20, 4, 20), (19, 3, 5), (10, 2, 5), (10, 2), -1),
        # 4Dx4D
        (
            (5, 8, 1, 8),
            (4, 5, 1, 7),
            (2, 3, 1, 4),
            (1, 8, 6, 8),
            (1, 7, 5, 5),
            (1, 4, 3, 5),
            (2, 2, 2),
            -3,
        ),
        # 5Dx5D
        (
            (3, 4, 5, 6, 7),
            (2, 3, 4, 5, 6),
            (1, 2, 2, 3, 3),
            (3, 1, 1, 6, 7),
            (2, 1, 1, 3, 5),
            (2, 1, 1, 2, 4),
            (2, 2, 2, 5),
            -2,
        ),
    ],
)
@pytest.mark.parametrize(
    "dtype",
    [
        np.int32,
        np.int64,
        np.float32,
        np.float64,
        np.complex128,
    ],
)
def test_vecdot(shape1, chunk1, block1, shape2, chunk2, block2, chunkres, axis, dtype):
    # Create operands with requested dtype
    a_b2 = blosc2.arange(0, np.prod(shape1), shape=shape1, chunks=chunk1, blocks=block1, dtype=dtype)
    if dtype == np.complex128:
        a_b2 += 1j
        a_b2 = a_b2.compute()
    a_np = a_b2[()]  # decompress
    b_b2 = blosc2.arange(0, np.prod(shape2), shape=shape2, chunks=chunk2, blocks=block2, dtype=dtype)
    b_np = b_b2[()]  # decompress

    # NumPy reference and Blosc2 comparison
    np_raised = None
    try:
        res_np = npvecdot(a_np, b_np, axis=axis)
    except Exception as e:
        np_raised = type(e)

    if np_raised is not None:
        # Expect Blosc2 to raise the same type
        with pytest.raises(np_raised):
            blosc2.vecdot(a_b2, b_b2, axis=axis, chunks=chunkres)
    else:
        # Both should succeed
        res_np = npvecdot(a_np, b_np, axis=axis)
        res_b2 = blosc2.vecdot(a_b2, b_b2, axis=axis, chunks=chunkres, fast_path=False)  # test slow path
        res_b2_np = res_b2[...]

        # Assertions
        assert res_b2_np.shape == res_np.shape
        if np.issubdtype(dtype, np.floating):
            np.testing.assert_allclose(res_b2_np, res_np, rtol=1e-5, atol=1e-6)
        else:
            np.testing.assert_array_equal(res_b2_np, res_np)

        res_b2 = blosc2.vecdot(a_b2, b_b2, axis=axis, chunks=chunkres, fast_path=True)  # test fast path
        # Assertions
        assert res_b2_np.shape == res_np.shape
        if np.issubdtype(dtype, np.floating):
            np.testing.assert_allclose(res_b2_np, res_np, rtol=1e-5, atol=1e-6)
        else:
            np.testing.assert_array_equal(res_b2_np, res_np)


@pytest.fixture(
    params=[
        np.float64,
        pytest.param(np.int32, marks=pytest.mark.heavy),
        pytest.param(np.int64, marks=pytest.mark.heavy),
        pytest.param(np.float32, marks=pytest.mark.heavy),
    ]
)
def dtype_fixture(request):
    return request.param


@pytest.fixture(
    params=[
        ((10,), (5,), None),
        ((31,), (14,), (9,)),
        ((9,), (4,), (3,)),
    ]
)
def shape_chunks_blocks_1d(request):
    return request.param


@pytest.fixture(
    params=[
        ((4, 4), (3, 3), (2, 2)),
        ((12, 11), (7, 5), (6, 2)),
        ((6, 5), (5, 4), (4, 3)),
        pytest.param(((51, 603), (22, 99), (13, 29)), marks=pytest.mark.heavy),
    ]
)
def shape_chunks_blocks_2d(request):
    return request.param


@pytest.fixture(
    params=[
        ((4, 5, 2), (3, 4, 2), (3, 2, 1)),
        ((12, 10, 10), (11, 9, 7), (9, 7, 3)),
        pytest.param(((37, 63, 55), (12, 30, 41), (10, 5, 11)), marks=pytest.mark.heavy),
    ]
)
def shape_chunks_blocks_3d(request):
    return request.param


@pytest.fixture(
    params=[
        ((3, 3, 5, 7), (2, 3, 2, 4), (1, 2, 1, 4)),
        ((4, 6, 5, 2), (3, 3, 4, 2), (3, 2, 2, 1)),
        pytest.param(((10, 10, 10, 11), (7, 8, 9, 11), (6, 7, 8, 5)), marks=pytest.mark.heavy),
    ]
)
def shape_chunks_blocks_4d(request):
    return request.param


@pytest.mark.parametrize(
    "scalar",
    [
        1,  # int
        5.1,  # float
        1 + 2j,  # complex
        np.int8(2),  # NumPy int8
        np.int16(3),  # NumPy int16
        np.int32(4),  # NumPy int32
        np.int64(5),  # NumPy int64
        np.float32(5.2),  # NumPy float32
        np.float64(5.3),  # NumPy float64
        np.complex64(0 + 3j),  # NumPy complex64
        np.complex128(2 - 4j),  # NumPy complex128
    ],
)
def test_transpose_scalars(scalar):
    scalar_t = blosc2.permute_dims(scalar)
    np_scalar_t = np.transpose(scalar)
    np.testing.assert_allclose(scalar_t, np_scalar_t)


def test_1d_permute_dims(shape_chunks_blocks_1d, dtype_fixture):
    shape, chunks, blocks = shape_chunks_blocks_1d
    a = blosc2.linspace(0, 1, shape=shape, chunks=chunks, blocks=blocks, dtype=dtype_fixture)
    at = blosc2.permute_dims(a)

    na = a[:]
    nat = np.transpose(na)

    np.testing.assert_allclose(at, nat)


@pytest.mark.parametrize(
    "axes",
    list(permutations([0, 1])),
)
def test_2d_permute_dims(shape_chunks_blocks_2d, dtype_fixture, axes):
    shape, chunks, blocks = shape_chunks_blocks_2d
    a = blosc2.linspace(0, 1, shape=shape, chunks=chunks, blocks=blocks, dtype=dtype_fixture)
    at = blosc2.permute_dims(a, axes=axes)

    na = a[:]
    nat = np.transpose(na, axes=axes)

    np.testing.assert_allclose(at, nat)


@pytest.mark.parametrize(
    "axes",
    list(permutations([0, 1, 2])),
)
def test_3d_permute_dims(shape_chunks_blocks_3d, dtype_fixture, axes):
    shape, chunks, blocks = shape_chunks_blocks_3d
    a = blosc2.linspace(0, 1, shape=shape, chunks=chunks, blocks=blocks, dtype=dtype_fixture)
    at = blosc2.permute_dims(a, axes=axes)

    na = a[:]
    nat = np.transpose(na, axes=axes)

    np.testing.assert_allclose(at, nat)


@pytest.mark.parametrize(
    "axes",
    list(permutations([0, 1, 2, 3])),
)
def test_4d_permute_dims(shape_chunks_blocks_4d, dtype_fixture, axes):
    shape, chunks, blocks = shape_chunks_blocks_4d
    a = blosc2.linspace(0, 1, shape=shape, chunks=chunks, blocks=blocks, dtype=dtype_fixture)
    at = blosc2.permute_dims(a, axes=axes)

    na = a[:]
    nat = np.transpose(na, axes=axes)

    np.testing.assert_allclose(at, nat)


@pytest.mark.heavy
@pytest.mark.parametrize(
    "axes",
    list(permutations([0, 1, 2])),
)
@pytest.mark.parametrize(
    "dtype",
    [np.complex64, np.complex128],
)
def test_permutedims_complex(shape_chunks_blocks_3d, dtype, axes):
    shape, chunks, blocks = shape_chunks_blocks_3d
    real_part = blosc2.linspace(0, 1, shape=shape, chunks=chunks, blocks=blocks, dtype=dtype)
    imag_part = blosc2.linspace(1, 0, shape=shape, chunks=chunks, blocks=blocks, dtype=dtype)
    complex_matrix = real_part + 3j * imag_part

    a = blosc2.asarray(complex_matrix)
    at = blosc2.permute_dims(a, axes=axes)

    na = a[:]
    nat = np.transpose(na, axes=axes)

    np.testing.assert_allclose(at, nat)


@pytest.mark.parametrize(
    "axes",
    [
        (0, 0, 1),  # repeated axis
        (0, -1, -1),  # repeated negative
        (0, 1),  # missing one axis
        (0, 1, 2, 3),  # one more axis
        (0, 1, 3),  # out-of-range index
        (0, -4, 1),
    ],
)
def test_invalid_axes_raises(shape_chunks_blocks_3d, axes):
    shape, chunks, blocks = shape_chunks_blocks_3d
    a = blosc2.linspace(0, 1, shape=shape, chunks=chunks, blocks=blocks)

    with pytest.raises(ValueError, match="not a valid permutation"):
        blosc2.permute_dims(a, axes=axes)


@pytest.mark.parametrize(
    "shape",
    [(2, 3), (4, 5, 6), (2, 4, 8, 5), (7, 3, 9, 9, 5)],
)
def test_matrix_transpose(shape):
    arr = blosc2.linspace(0, 1, shape=shape)
    result = blosc2.matrix_transpose(arr)

    expected = np.swapaxes(arr[:], -2, -1)

    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize(
    "shape",
    [(2, 3), (4, 5, 6), (2, 4, 8, 5), (7, 3, 9, 9, 5)],
)
def test_mT(shape):
    arr = blosc2.linspace(0, 1, shape=shape)
    result = arr.mT
    try:
        expected = arr[:].mT
        np.testing.assert_allclose(result, expected)
    except AttributeError:
        pytest.skip("np.ndarray object in Numpy version {np.__version__} does not have .mT attribute.")


@pytest.mark.parametrize(
    "shape",
    [
        (10,),
        (4, 5, 6),
        (2, 3, 4, 5),
    ],
)
def test_T_raises(shape):
    arr = blosc2.linspace(0, 1, shape=shape)
    with pytest.raises(ValueError, match="only works for 2-dimensional"):
        _ = arr.T


def test_transpose_disk():
    a = blosc2.linspace(0, 1, shape=(3, 4), urlpath="a_test.b2nd", mode="w")
    c = blosc2.permute_dims(a, urlpath="c_test.b2nd", mode="w")

    na = a[:]
    nc = np.transpose(na)

    np.testing.assert_allclose(c, nc, rtol=1e-6)
    blosc2.remove_urlpath("a_test.b2nd")
    blosc2.remove_urlpath("c_test.b2nd")


def test_transpose(shape_chunks_blocks_2d, dtype_fixture):
    shape, chunks, blocks = shape_chunks_blocks_2d
    a = blosc2.linspace(0, 1, shape=shape, chunks=chunks, blocks=blocks, dtype=dtype_fixture)
    with pytest.warns(DeprecationWarning, match="^transpose is deprecated"):
        at = blosc2.transpose(a)

    na = a[:]
    nat = np.transpose(na)

    np.testing.assert_allclose(at, nat)


@pytest.mark.parametrize(
    ("shape", "chunkshape", "offset"),
    [
        ((10, 10), (5, 5), 0),
        ((20, 15), (6, 7), 2),
        ((30, 25), (10, 8), -3),
        ((2, 4, 30, 25), (1, 3, 10, 8), -3),
    ],
)
def test_diagonal(shape, chunkshape, offset):
    # Create a Blosc2 NDArray with given shape and chunkshape
    a = blosc2.linspace(0, np.prod(shape), shape=shape, chunks=chunkshape)
    # Create random input data
    np_arr = a[()]

    # Compute diagonal with NumPy
    expected = np_arr.diagonal(offset=offset, axis1=-2, axis2=-1)

    # Compute diagonal with Blosc2
    result = blosc2.diagonal(a, offset=offset)

    # Convert back to NumPy for comparison
    result_np = result[:]

    # Assert equality
    np.testing.assert_array_equal(result_np, expected)


@pytest.mark.parametrize(
    "xp",
    PROXY_TEST_XP,
)
@pytest.mark.parametrize(
    "dtype",
    ["int32", "int64", "float32", "float64", "complex128"],
)
def test_linalgproxy(xp, dtype):
    dtype_ = getattr(xp, dtype) if hasattr(xp, dtype) else np.dtype(dtype)
    for name in linalg_funcs:
        if name == "transpose":
            continue  # deprecated
        func = getattr(blosc2, name)
        N = 10
        shape_a = (N,)
        chunks = (N // 3,)
        if name != "outer":
            shape_a *= 3
            chunks *= 3
        blosc_matrix = blosc2.full(shape=shape_a, fill_value=3, dtype=np.dtype(dtype), chunks=chunks)
        foreign_matrix = xp.ones(shape_a, dtype=dtype_)
        if dtype == "complex128":
            foreign_matrix += 0.5j
            blosc_matrix = blosc2.full(
                shape=shape_a, fill_value=3 + 2j, dtype=np.dtype(dtype), chunks=chunks
            )

        # Check this works
        argspec = inspect.getfullargspec(func)
        num_args = len(argspec.args)
        # handle numpy 1.26
        if name == "permute_dims":
            npfunc = blosc2.linalg.nptranspose
        elif name == "concat" and not hasattr(np, "concat"):
            npfunc = np.concatenate
        elif name == "matrix_transpose":
            npfunc = blosc2.linalg.nptranspose
        elif name == "vecdot":
            npfunc = blosc2.linalg.npvecdot
        else:
            npfunc = getattr(np, name)
        if num_args > 2 or name in ("outer", "matmul"):
            try:
                lexpr = func(blosc_matrix, foreign_matrix)
            except NotImplementedError:
                continue
            foreign_matrix = np.asarray(foreign_matrix)
            res = npfunc(blosc_matrix[()], foreign_matrix)
        else:
            try:
                lexpr = func(foreign_matrix)
            except NotImplementedError:
                continue
            except TypeError:
                continue
            foreign_matrix = np.asarray(foreign_matrix)
            res = npfunc(foreign_matrix, 0) if name == "expand_dims" else npfunc(foreign_matrix)
        np.testing.assert_array_equal(res, lexpr[()])


def test_matmul_broadcast_batch_chunks():
    # Regression: the chunked matmul path indexed broadcast (size-1) operand
    # batch dims with result-chunk coords, producing empty slices when the
    # broadcast dim spans several result chunks.
    a = np.arange(4, dtype=np.float64).reshape(1, 2, 2)
    b = np.arange(12, dtype=np.float64).reshape(3, 2, 2)
    res = blosc2.matmul(
        blosc2.asarray(a, chunks=(1, 2, 2)), blosc2.asarray(b, chunks=(1, 2, 2)), chunks=(1, 2, 2)
    )
    np.testing.assert_allclose(res[:], np.matmul(a, b))
    res = blosc2.matmul(
        blosc2.asarray(b, chunks=(1, 2, 2)), blosc2.asarray(a, chunks=(1, 2, 2)), chunks=(1, 2, 2)
    )
    np.testing.assert_allclose(res[:], np.matmul(b, a))


@pytest.mark.parametrize("storage", ["contiguous", "disk"])
def test_matmul_frame_backed_operands(storage, tmp_path):
    # The fast matmul prefilter reads in-memory chunk tables; frames must take the general path
    x = np.arange(64 * 64, dtype=np.float32).reshape(64, 64) / 100
    y = x.T.copy()
    if storage == "contiguous":
        a, b = blosc2.asarray(x, contiguous=True), blosc2.asarray(y, contiguous=True)
    else:
        a = blosc2.asarray(x, urlpath=str(tmp_path / "x.b2nd"), mode="w")
        b = blosc2.asarray(y, urlpath=str(tmp_path / "y.b2nd"), mode="w")
    np.testing.assert_allclose(blosc2.matmul(a, b)[:], x @ y, rtol=1e-5)


@pytest.mark.parametrize("storage", ["contiguous", "disk"])
def test_set_pref_matmul_rejects_frame_backed_operands(storage, tmp_path):
    # The prefilter itself refuses frames too, rather than leaving that to matmul's Python checks
    x = np.ones((64, 64), dtype=np.float32)
    if storage == "contiguous":
        a = blosc2.asarray(x, contiguous=True)
    else:
        a = blosc2.asarray(x, urlpath=str(tmp_path / "x.b2nd"), mode="w")
    b = blosc2.asarray(x)
    out = blosc2.zeros((64, 64), dtype=np.float32)
    for inputs in ({"x1": a, "x2": b}, {"x1": b, "x2": a}):
        with pytest.raises(ValueError, match="frame-backed"):
            out._set_pref_matmul(inputs, fp_accuracy=blosc2.FPAccuracy.DEFAULT)


def test_bf16_nf12_gemv(tmp_path):
    if blosc2.Codec.NF12 not in blosc2.compressor_list(plugins=True):
        pytest.skip("requires the native NF12 codec")
    dtype = np.bfloat16 if hasattr(np, "bfloat16") else pytest.importorskip("ml_dtypes").bfloat16
    rng = np.random.default_rng(42)
    a = rng.standard_normal((513, 128)).astype(dtype)
    x = rng.standard_normal(128).astype(dtype)
    path = tmp_path / "weights.b2nd"
    aa = blosc2.asarray(
        a, chunks=(128, 128), blocks=(8, 128), urlpath=path, cparams=blosc2.CParams(codec=blosc2.Codec.NF12)
    )
    del aa
    aa = blosc2.open(path, mode="r")
    assert aa.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(aa[127:131, 3:18].view("u2"), a[127:131, 3:18].view("u2"))
    stored = aa @ x
    default_report = stored._native_execution_report
    assert default_report["route"] == "native-bf16-gemv"
    assert bool(default_report["fused_blocks"]) == default_report["bfdot_available"]
    reference = np.empty(a.shape[0], dtype="f4")
    fused = np.empty_like(reference)
    for result, use_fusion in ((reference, False), (fused, True)):
        report = blosc2.blosc2_ext._matmul_float(
            aa, x, result, output_shape=(len(a), 1), bf16_fused=use_fusion
        )
        assert (report["fused_blocks"] > 0) == use_fusion
        assert report["encoded_bytes"] >= aa.schunk.cbytes
    raw = blosc2.asarray(a, chunks=aa.chunks, blocks=aa.blocks, cparams={"clevel": 0})
    for vector in (x, blosc2.asarray(x, chunks=(37,), blocks=(37,))):
        outputs = []
        for matrix, fuse in ((raw, False), (aa, False), (aa, True)):
            output = np.empty_like(reference)
            assert blosc2_ext._matmul_float(
                matrix, vector, output, output_shape=(len(a), 1), bf16_fused=fuse
            )
            outputs.append(output.view("u4"))
        np.testing.assert_array_equal(outputs[0], outputs[1])
        np.testing.assert_array_equal(outputs[0], outputs[2])
    np.testing.assert_array_equal(reference.view("u4"), fused.view("u4"))
    np.testing.assert_array_equal(stored[:].view("u2"), fused.astype(dtype).view("u2"))
    np.testing.assert_allclose(fused, a.astype("f8") @ x.astype("f8"), rtol=2e-5, atol=1e-5)
    result_path = tmp_path / "output.b2nd"
    out = blosc2.matmul(aa, x, urlpath=result_path, cparams={"codec": blosc2.Codec.NF12})
    assert out._native_execution_report["route"] == "native-bf16-gemv"
    del out
    np.testing.assert_array_equal(blosc2.open(result_path)[:].view("u2"), stored[:].view("u2"))

    swapped = a.byteswap().view(a.dtype.newbyteorder())
    swapped_array = blosc2.asarray(swapped, cparams={"codec": blosc2.Codec.NF12})
    assert swapped_array.dtype == swapped.dtype
    assert swapped_array[:].tobytes() == swapped.tobytes()
    with pytest.raises(ValueError, match="requires a bfloat16"):
        blosc2.asarray(a.view("u2"), cparams={"codec": blosc2.Codec.NF12})

    # Alternate dense, verbatim and zero chunks in one ordinary frame.
    wide = rng.integers(0, 65536, size=(128, 128), dtype="u2")
    wide = ((wide & 0x807F) | (((wide >> 7) % 120 + 60) << 7)).view(dtype)
    mixed = np.concatenate((a[:128], wide, np.zeros_like(wide)))
    bands = blosc2.asarray(mixed, chunks=(128, 128), blocks=(8, 128), cparams={"codec": blosc2.Codec.NF12})
    y = np.empty(len(mixed), dtype="f4")
    report = blosc2_ext._matmul_float(bands, x, y, output_shape=(len(y), 1), bf16_fused=True)
    assert report["fused_blocks"]
    assert report["raw_blocks"]
    assert report["special_blocks"]
    np.testing.assert_array_equal(bands[:].view("u2"), mixed.view("u2"))
    np.testing.assert_allclose(y, mixed.astype("f8") @ x.astype("f8"), rtol=2e-5, atol=1e-5)

    # A long cancelling dot uses an error scale independent of its near-zero result.
    half = rng.standard_normal(4096).astype(dtype)
    cancel = np.concatenate((half, -half)).reshape(1, -1)
    ones = np.ones(cancel.shape[1], dtype=dtype)
    out32 = np.empty(1, dtype="f4")
    assert blosc2_ext._matmul_float(cancel, ones, out32, output_shape=(1, 1))
    terms = cancel.astype("f8") * ones.astype("f8")
    assert abs(out32[0] - terms.sum()) <= np.finfo("f4").eps * cancel.size * np.abs(terms).sum()


def test_bf16_contractions(tmp_path):
    if blosc2.Codec.NF12 not in blosc2.compressor_list(plugins=True):
        pytest.skip("requires native NF12")
    dtype = np.bfloat16 if hasattr(np, "bfloat16") else pytest.importorskip("ml_dtypes").bfloat16
    rng = np.random.default_rng(3584)
    cp = {"codec": blosc2.Codec.NF12}

    def values(shape):
        return (rng.integers(-15, 16, size=shape) / 8).astype(dtype)

    a, b = values((2, 1, 5, 65)), values((3, 65, 7))
    aa, bb = blosc2.asarray(a, cparams=cp), blosc2.asarray(b, cparams=cp)
    path = tmp_path / "product.b2nd"
    out = blosc2.matmul(aa, bb, chunks=(1, 2, 3, 4), cparams=cp, urlpath=path)
    assert out._native_execution_report["route"] == "native-bf16-gemm"
    expected = a.astype("f4") @ b.astype("f4")
    np.testing.assert_array_equal(blosc2.open(path)[:].view("u2"), expected.astype(dtype).view("u2"))
    np.testing.assert_array_equal(
        blosc2.matmul(aa, blosc2.asarray(b.swapaxes(-1, -2)), transpose_b=True, dtype="f4")[:], expected
    )

    w, rhs = values((33, 72)), values((72, 7))
    stored = blosc2.asarray(w, chunks=(16, 72), blocks=(4, 72), cparams=cp)
    for fused in (True, False):
        dst = np.empty((33, 7), dtype="f4")
        report = blosc2_ext._matmul_float(stored, rhs, dst, bf16_fused=fused)
        assert bool(report["fused_blocks"]) == fused
        np.testing.assert_array_equal(dst, w.astype("f4") @ rhs.astype("f4"))
    for axis, other in [(-1, values((1, 4, 5, 65))), (-2, values((1, 4, 5, 1)))]:
        vec = blosc2.vecdot(aa, blosc2.asarray(other, cparams=cp), axis=axis, dtype="f4")
        assert vec._native_execution_report["route"] == "native-bf16-vecdot"
        np.testing.assert_array_equal(vec[:], np.sum(a.astype("f4") * other.astype("f4"), axis=axis))

    for lhs, rhs, axes in [
        (w, values((19, 72)), ([-1], [-1])),
        (a, values((65, 2, 3)), ([0, -1], [1, 0])),
        (values((3, 2, 9)), values((9, 2, 3)), ([2, 0, 1], [0, 2, 1])),
        (values((3, 2)), values((2, 0, 3)), ([0], [-1])),
        (values((3, 0)), values((0, 3)), 1),
        (values((2, 0, 4)), values((0, 4, 3)), 2),
        (values((2,)), values((3, 4)), 0),
        (values(()), values((3,)), 0),
    ]:
        got = blosc2.tensordot(
            blosc2.asarray(lhs, cparams=cp), blosc2.asarray(rhs, cparams=cp), axes=axes, dtype="f4"
        )
        assert got._native_execution_report["route"] == "native-bf16-tensordot"
        np.testing.assert_array_equal(got[()], np.tensordot(lhs.astype("f4"), rhs.astype("f4"), axes=axes))
    with pytest.raises(ValueError):
        blosc2.tensordot(aa, aa, axes=([1, 1], [1, 1]))


def test_bf16_single_rounding_fallback(monkeypatch):
    dtype = np.bfloat16 if hasattr(np, "bfloat16") else pytest.importorskip("ml_dtypes").bfloat16
    monkeypatch.setattr(blosc2_ext, "_matmul_float", lambda *args, **kwargs: None)
    a = np.ones((4, 1025), dtype)
    a[:, :2] = 256
    a[:, -1] = -512
    x = np.ones((3, 1025), dtype)
    aa = blosc2.asarray(a, chunks=(2, 128))
    xx = blosc2.asarray(x, chunks=(1, 128))
    ref = a.astype("f4") @ x.astype("f4").T
    np.testing.assert_array_equal(blosc2.matmul(aa, xx, transpose_b=True, dtype="f4")[:], ref)
    np.testing.assert_array_equal(blosc2.matmul(aa, x[0], dtype="f4")[:], ref[:, 0])
    np.testing.assert_array_equal(blosc2.vecdot(aa, x[0], fast_path=False, dtype="f4")[:], ref[:, 0])
    np.testing.assert_array_equal(
        blosc2.tensordot(aa, xx, axes=([-1], [-1]), fast_path=False, dtype="f4")[:], ref
    )


def test_bf16_native_vector_reuse():
    if blosc2.Codec.NF12 not in blosc2.compressor_list(plugins=True):
        pytest.skip("requires native NF12")
    dtype = np.bfloat16 if hasattr(np, "bfloat16") else pytest.importorskip("ml_dtypes").bfloat16
    cp = {"codec": blosc2.Codec.NF12}
    dense = np.linspace(-1, 1, 2048, dtype="f4").astype(dtype)
    w = blosc2.asarray(np.tile(dense, (17, 1)), chunks=(8, 2048), blocks=(2, 2048), cparams=cp)
    rhs = blosc2.asarray(dense, chunks=(128,), cparams=cp)
    out = blosc2.matmul(w, rhs, dtype="f4")
    report = out._native_execution_report
    if report["bfdot_available"]:
        assert report["decodes"] == rhs.schunk.nchunks
    np.testing.assert_allclose(out[:], dense.astype("f8") @ dense.astype("f8"), rtol=2e-6)


def test_bf16_paired_dot_extreme_exponents():
    if blosc2.Codec.NF12 not in blosc2.compressor_list(plugins=True):
        pytest.skip("requires native NF12")
    dtype = np.bfloat16 if hasattr(np, "bfloat16") else pytest.importorskip("ml_dtypes").bfloat16
    words = np.zeros((3, 104), dtype="u2")
    rhs = np.zeros((104, 3), dtype="u2")
    words[0, 7] = words[1, 38] = 1  # Smallest BF16 subnormal.
    rhs[7, :2] = rhs[38, :2] = 0x4E80  # 2**30
    words[2, 102] = 0x4E80
    rhs[102, 2] = 1
    w = blosc2.asarray(
        words.view(dtype), chunks=(3, 104), blocks=(1, 104), cparams={"codec": blosc2.Codec.NF12}
    )
    for cols in (2, 3):
        x = rhs[:, :cols].copy().view(dtype)
        result = np.empty((3, cols), dtype="f4")
        assert blosc2_ext._matmul_float(w, x, result, bf16_fused=True)
        np.testing.assert_array_equal(result, words.view(dtype).astype("f8") @ x.astype("f8"))


@pytest.mark.parametrize("batch", [1, 7])
def test_bf16_projection_output_chunks(tmp_path, batch):
    if blosc2.Codec.NF12 not in blosc2.compressor_list(plugins=True):
        pytest.skip("requires native NF12")
    dtype = np.bfloat16 if hasattr(np, "bfloat16") else pytest.importorskip("ml_dtypes").bfloat16
    rng = np.random.default_rng(42)
    cp = {"codec": blosc2.Codec.NF12, "nthreads": 4}
    w = rng.standard_normal((1031, 72), dtype=np.float32).astype(dtype)
    x = rng.standard_normal((batch, 72), dtype=np.float32).astype(dtype)
    weights = blosc2.asarray(
        w, chunks=(64, 72), blocks=(8, 72), cparams=cp, urlpath=tmp_path / "weights.b2nd"
    )
    inputs = blosc2.asarray(x, chunks=(1, 24), blocks=(1, 8), cparams=cp)
    ref = x.astype("f8") @ w.astype("f8").T
    for chunks in (None, (1, 257)):
        path = tmp_path / f"result-{chunks is None}.b2nd"
        kwargs = {} if chunks is None else {"chunks": chunks}
        result = blosc2.matmul(inputs, weights, transpose_b=True, cparams=cp, urlpath=path, **kwargs)
        report = result._native_execution_report
        assert report["fused_blocks"]
        if report["backend"] != "cblas" or report["isolated_blas"]:
            assert report["workers"] > 1
            if chunks is None:
                assert report["tasks"] > result.schunk.nchunks
        if chunks is not None:
            assert result.chunks == chunks
        np.testing.assert_allclose(blosc2.open(path)[:].astype("f4"), ref, rtol=0.004, atol=0.001)
