#######################################################################
# Copyright (c) 2019-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#######################################################################

import math
from pathlib import Path

import numpy as np
import pytest

import blosc2

argnames = "shape, chunks, blocks, slices, dtype"
argvalues = [
    ([456], [258], [73], slice(0, 1), np.int32),
    ([77, 134, 13], [31, 13, 5], [7, 8, 3], (slice(3, 7), slice(50, 100), 7), np.float64),
    ([77, 134, 13], [31, 13, 5], [7, 8, 3], (slice(3, 56, 3), slice(100, 50, -4), 7), np.float64),
    ([12, 13, 14, 15, 16], [5, 5, 5, 5, 5], [2, 2, 2, 2, 2], (slice(1, 3), ..., slice(3, 6)), np.float32),
    (
        [12, 13, 14, 15, 16],
        [5, 5, 5, 5, 5],
        [2, 2, 2, 2, 2],
        (None, slice(1, 3), None, ..., slice(3, 6)),
        np.float32,
    ),
]


@pytest.mark.parametrize(argnames, argvalues)
def test_basic(shape, chunks, blocks, slices, dtype):
    size = int(np.prod(shape))
    nparray = np.arange(size, dtype=dtype).reshape(shape)
    a = blosc2.frombuffer(bytes(nparray), nparray.shape, dtype=dtype, chunks=chunks, blocks=blocks)
    nparray_slice = nparray[slices]
    np.testing.assert_almost_equal(a[slices], nparray_slice)


@pytest.mark.parametrize(argnames, argvalues)
def test_numpy(shape, chunks, blocks, slices, dtype):
    size = int(np.prod(shape))
    nparray = np.arange(size, dtype=dtype).reshape(shape)
    a = blosc2.asarray(nparray, chunks=chunks, blocks=blocks)
    nparray_slice = nparray[slices]
    a_slice = a[slices]

    np.testing.assert_almost_equal(a_slice, nparray_slice)


@pytest.mark.parametrize(argnames, argvalues)
def test_simple(shape, chunks, blocks, slices, dtype):
    size = int(np.prod(shape))
    nparray = np.arange(size, dtype=dtype).reshape(shape)
    a = blosc2.asarray(nparray)
    nparray_slice = nparray[slices]
    a_slice = a[slices]

    np.testing.assert_almost_equal(a_slice, nparray_slice)


def test_shapes():
    shape = (5, 5)
    slice_ = (slice(4, 6), slice(4, 6))

    npa = np.arange(int(np.prod(shape)), dtype=np.int32).reshape(shape)
    b2a = blosc2.asarray(npa)

    # One elem slice
    assert b2a[4, 4].shape == npa[4, 4].shape
    assert b2a[4:, 4].shape == npa[4:, 4].shape
    assert b2a[4, 4:].shape == npa[4, 4:].shape
    assert b2a[4:, 4:].shape == npa[4:, 4:].shape
    assert b2a[slice_].shape == npa[slice_].shape

    # More than one elem slice
    assert b2a[3:, 4].shape == npa[3:, 4].shape
    assert b2a[3, 4:].shape == npa[3, 4:].shape
    assert b2a[3:, 4:].shape == npa[3:, 4:].shape

    # Negative values for start
    assert b2a[-1, -1].shape == npa[-1, -1].shape
    assert b2a[-1:, -2].shape == npa[-1:, -2].shape
    assert b2a[-2, -3:].shape == npa[-2, -3:].shape
    # Negative values for stop
    assert b2a[1:-1, 1].shape == npa[1:-1, 1].shape
    assert b2a[1, :-2].shape == npa[1, :-2].shape
    assert b2a[1:-2, 2:-3].shape == npa[1:-2, 2:-3].shape


def int_array(shape):
    rng = np.random.Generator(np.random.PCG64(12345))
    return rng.integers(0, shape[0], size=shape)


@pytest.mark.parametrize(
    ("shape", "chunks", "blocks", "idx"),
    [
        ((5,), (2,), (1,), int_array((2,))),
        ((15,), (4,), (2,), int_array((3,))),
        ((501,), (22,), (11,), int_array((221,))),
    ],
)
def test_1d_values(shape, chunks, blocks, idx):
    npa = np.arange(int(np.prod(shape)), dtype=np.int32).reshape(shape)
    b2a = blosc2.asarray(npa)

    np.testing.assert_equal(b2a[idx], npa[idx])
    assert b2a[idx].dtype == npa[idx].dtype
    np.testing.assert_equal(b2a[list(idx)], npa[list(idx)])
    assert b2a[list(idx)].dtype == npa[list(idx)].dtype


def bool_array(shape):
    rng = np.random.Generator(np.random.PCG64(12345))
    return rng.choice([True, False], size=shape)


@pytest.mark.parametrize(
    ("shape", "chunks", "blocks", "idx"),
    [
        ((5,), (2,), (1,), bool_array((5,))),
        ((10, 10), (5, 5), (2, 2), bool_array((10, 10))),
        ((8, 8, 8), (4, 4, 4), (2, 2, 2), bool_array((8, 8, 8))),
        ((6, 5, 4, 3), (3, 2, 2, 1), (1, 1, 1, 1), bool_array((6, 5, 4, 3))),
        ((6, 5, 4, 3), (3, 2, 2, 1), (1, 1, 1, 1), bool_array((6, 5))),
        ((6, 5, 4, 3), (3, 2, 2, 1), (1, 1, 1, 1), bool_array((6, 0, 4))),
        ((6, 5, 4, 3), (3, 2, 2, 1), (1, 1, 1, 1), True),
        ((6, 5, 4, 3), (3, 2, 2, 1), (1, 1, 1, 1), False),
    ],
)
def test_bool_values(shape, chunks, blocks, idx):
    npa = np.arange(int(np.prod(shape)), dtype=np.int32).reshape(shape)
    b2a = blosc2.asarray(npa, chunks=chunks, blocks=blocks)

    assert b2a[idx].shape == npa[idx].shape
    assert b2a[idx].dtype == npa[idx].dtype
    assert b2a[idx].size == npa[idx].size
    assert b2a[idx].ndim == npa[idx].ndim


def test_dense_bool_ndarray_mask_no_recursion():
    nitems = 60_000
    npa = np.arange(nitems, dtype=np.int32)
    a = blosc2.asarray(npa, chunks=(20_000,))
    mask = blosc2.asarray(np.ones(nitems, dtype=np.bool_), chunks=(20_000,))

    np.testing.assert_array_equal(a[mask], npa)


def test_stored_boolean_mask_stays_compressed(monkeypatch):
    values = np.arange(11 * 19).reshape(11, 19)
    a = blosc2.asarray(values, chunks=(7, 8), blocks=(3, 5))
    selected = values % 7 == 1
    mask = blosc2.asarray(selected, chunks=(5, 6), blocks=(3, 4))
    read = blosc2.NDArray.__getitem__

    def checked(self, item):
        assert self is not mask
        return read(self, item)

    monkeypatch.setattr(blosc2.NDArray, "__getitem__", checked)
    np.testing.assert_array_equal(a[mask], values[selected])
    np.testing.assert_array_equal(a[selected[:, ::-1]], values[selected[:, ::-1]])


def test_lazyexpr_where_full_slice_no_recursion():
    nitems = 60_000
    a = blosc2.linspace(0, 1, nitems, chunks=(20_000,))
    expected = np.linspace(0, 1, nitems)

    np.testing.assert_allclose(a[a < 5][:], expected)


def test_where_full_slice_reuses_shared_cache(tmp_path):
    nitems = 60_000
    expected = np.linspace(0, 1, nitems)
    a = blosc2.asarray(
        expected, chunks=(20_000,), blocks=(2_000,), urlpath=str(tmp_path / "persisted.b2nd"), mode="w"
    )
    old_nthreads = blosc2.nthreads
    blosc2.set_nthreads(max(2, old_nthreads))
    try:
        for _ in range(10):
            np.testing.assert_allclose(a[a < 5][:], expected)
    finally:
        blosc2.set_nthreads(old_nthreads)


def test_where_full_slice_repeat_avoids_scan():
    nitems = 60_000
    expected = np.arange(5, dtype=np.int64)
    a = blosc2.asarray(np.arange(nitems, dtype=np.int64), chunks=(20_000,))

    np.testing.assert_allclose(a[a < 5][:], expected)
    repeated = a[a < 5]
    np.testing.assert_allclose(repeated[:], expected)
    assert repeated._native_execution_report["route"] == "cached-selection"


@pytest.mark.parametrize("mode", ["r", "a"])
def test_where_full_slice_hot_cache_no_persist(tmp_path, mode):
    nitems = 60_000
    expected = np.arange(5, dtype=np.int64)
    urlpath = tmp_path / "persisted_readonly.b2nd"
    blosc2.asarray(
        np.arange(nitems, dtype=np.int64), chunks=(20_000,), blocks=(2_000,), urlpath=urlpath, mode="w"
    )
    persisted = blosc2.open(urlpath, mode=mode)
    initial_size = urlpath.stat().st_size
    indexing = __import__("blosc2.indexing", fromlist=["QUERY_CACHE_VLMETA_KEY", "_hot_cache_clear"])
    payload_path = Path(indexing._query_cache_payload_path(persisted))
    indexing._hot_cache_clear()

    np.testing.assert_allclose(persisted[persisted < 5][:], expected)
    repeated = persisted[persisted < 5]
    np.testing.assert_allclose(repeated[:], expected)
    assert repeated._native_execution_report["route"] == "cached-selection"
    assert not payload_path.exists()
    assert urlpath.stat().st_size == initial_size
    assert indexing.QUERY_CACHE_VLMETA_KEY not in persisted.schunk.vlmeta


def test_sparse_bool_mask_routes_through_take_fastpath(monkeypatch):
    nitems = 120_000
    npa = np.arange(nitems, dtype=np.int32)
    a = blosc2.asarray(npa, chunks=(20_000,))
    mask = np.zeros(nitems, dtype=np.bool_)
    mask[[1, 10, 11_111, 55_555, nitems - 1]] = True

    call_count = {"take": 0}
    original_take = blosc2.take

    def wrapped_take(*args, **kwargs):
        call_count["take"] += 1
        return original_take(*args, **kwargs)

    monkeypatch.setattr(blosc2, "take", wrapped_take)

    np.testing.assert_array_equal(a[mask], npa[mask])
    assert call_count["take"] == 1


def test_dense_bool_mask_skips_take_fastpath(monkeypatch):
    nitems = 60_000
    npa = np.arange(nitems, dtype=np.int32)
    a = blosc2.asarray(npa, chunks=(20_000,))
    mask = np.ones(nitems, dtype=np.bool_)

    call_count = {"take": 0}
    original_take = blosc2.take

    def wrapped_take(*args, **kwargs):
        call_count["take"] += 1
        return original_take(*args, **kwargs)

    monkeypatch.setattr(blosc2, "take", wrapped_take)

    np.testing.assert_array_equal(a[mask], npa[mask])
    assert call_count["take"] == 0


@pytest.mark.parametrize(
    ("shape", "chunks", "blocks"),
    [
        ((5,), (2,), (1,)),
        ((10, 10), (5, 5), (2, 2)),
        ((8, 8, 8), (4, 4, 4), (2, 2, 2)),
        ((6, 5, 4, 3), (3, 2, 2, 1), (1, 1, 1, 1)),
    ],
)
def test_iter(shape, chunks, blocks):
    npa = np.arange(int(np.prod(shape)), dtype=np.int32).reshape(shape)
    b2a = blosc2.asarray(npa, chunks=chunks, blocks=blocks)

    for _i, (a, b) in enumerate(zip(b2a, npa, strict=False)):
        np.testing.assert_equal(a, b)
    assert _i == shape[0] - 1


@pytest.mark.parametrize("dtype", [np.int32, np.float32, np.float64])
def test_ndarray(dtype):
    # Check that we can slice a blosc2 array with a NDArray
    shape = (10,)
    size = math.prod(shape)
    ndarray = blosc2.arange(size - 1, -1, -1, dtype=np.int64, shape=shape)
    a = blosc2.linspace(0, 10, size, shape=shape, dtype=dtype)
    a_slice = a[ndarray]
    na = np.linspace(0, 10, size, dtype=dtype).reshape(shape)
    nparray = np.arange(size - 1, -1, -1, dtype=np.int64).reshape(shape)
    na_slice = na[nparray]
    np.testing.assert_almost_equal(a_slice, na_slice)


def test_take_1d_uses_sparse_path_matches_numpy(tmp_path):
    npa = np.arange(1000, dtype=np.int32)
    a = blosc2.asarray(npa, chunks=(128,), urlpath=tmp_path / "take_sparse.b2nd", mode="w")
    idx = np.array([999, 998, 997, 997, 500, 129, 128, 127, 126, 33, 32, 31, 31, 0], dtype=np.int64)

    np.testing.assert_array_equal(a.take(idx)[()], npa[idx])
    np.testing.assert_array_equal(a[idx], npa[idx])


def test_take_1d_sparse_path_negative_indices():
    npa = np.arange(20, dtype=np.int32)
    a = blosc2.asarray(npa, chunks=(8,))
    idx = np.array([-1, -5, 0, 3], dtype=np.int64)

    np.testing.assert_array_equal(a.take(idx)[()], npa[idx])
    np.testing.assert_array_equal(a[idx], npa[idx])


def test_take_1d_sparse_structured_partitions():
    """The 1-D sparse path, on structured dtypes with non-behaved partitions."""
    npa = np.empty((100,), dtype=[("a", np.int32), ("b", np.int32)])
    npa["a"] = np.arange(1, 101)
    npa["b"] = np.arange(200, 100, -1)
    a = blosc2.asarray(npa, chunks=(44,), blocks=(33,))

    for idx in [
        np.arange(2, 100),
        np.arange(99, 1, -1),
        np.array([5, 1, 5, 99, 0, 44, 43], dtype=np.int64),
    ]:
        np.testing.assert_array_equal(a.take(idx)[()], npa[idx])
        np.testing.assert_array_equal(a[idx], npa[idx])


def test_ndarray_take_1d_matches_numpy():
    npa = np.arange(20, dtype=np.int32)
    a = blosc2.asarray(npa, chunks=(7,))
    idx = np.array([5, 1, -1, 5, 0], dtype=np.int64)

    result = a.take(idx)
    assert isinstance(result, blosc2.NDArray)
    np.testing.assert_array_equal(result[()], np.take(npa, idx))


def test_take_axis_nd_indices_matches_numpy():
    npa = np.arange(3 * 4 * 5, dtype=np.int32).reshape(3, 4, 5)
    a = blosc2.asarray(npa, chunks=(2, 2, 3))
    idx = np.array([[3, 0], [1, -1]], dtype=np.int64)

    expected = np.take(npa, idx, axis=1)
    result = a.take(idx, axis=1)
    top_level_result = blosc2.take(a, idx, axis=1)
    assert isinstance(result, blosc2.NDArray)
    assert isinstance(top_level_result, blosc2.NDArray)
    np.testing.assert_array_equal(result[()], expected)
    np.testing.assert_array_equal(top_level_result[()], expected)


def test_take_axis_none_nd_matches_numpy():
    npa = np.arange(3 * 4 * 5, dtype=np.int32).reshape(3, 4, 5)
    a = blosc2.asarray(npa, chunks=(2, 2, 3))
    idx = np.array([[0, -1], [17, 5]], dtype=np.int64)

    expected = np.take(npa, idx, axis=None)
    result = a.take(idx)
    top_level_result = blosc2.take(a, idx)
    assert isinstance(result, blosc2.NDArray)
    assert isinstance(top_level_result, blosc2.NDArray)
    np.testing.assert_array_equal(result[()], expected)
    np.testing.assert_array_equal(top_level_result[()], expected)


def test_ndarray_take_rejects_bad_indices_and_axis():
    a = blosc2.asarray(np.arange(12, dtype=np.int32).reshape(3, 4))
    with pytest.raises(TypeError, match="integer"):
        a.take(np.array([1.5]), axis=0)
    with pytest.raises(ValueError, match="axis"):
        a.take([0], axis=2)
    with pytest.raises(IndexError, match="bounds"):
        a.take([3], axis=0)


@pytest.mark.parametrize(
    ("shape", "chunkshape", "axis", "indices"),
    [
        ((10, 10), (5, 5), 0, [0, 5, 9]),
        ((20, 15), (6, 7), 1, [1, 3, 7, 14]),
        ((30, 25), (10, 8), 0, [2, 10, 20]),
    ],
)
def test_take(shape, chunkshape, axis, indices):
    # Create predictable input
    np_arr = np.arange(np.prod(shape), dtype=np.int32).reshape(shape)

    # Wrap into Blosc2 NDArray
    a = blosc2.asarray(np_arr, chunks=chunkshape)

    # NumPy expected
    expected = np.take(np_arr, indices, axis=axis)

    # Blosc2 result
    result = blosc2.take(a, indices, axis=axis)

    # Compare
    np.testing.assert_array_equal(result[:], expected)


@pytest.mark.parametrize(
    ("shape", "chunkshape", "axis"),
    [
        ((8, 6), (4, 3), 1),
        ((12, 7), (6, 7), 0),
        ((5, 9), (5, 3), 1),
    ],
)
def test_take_along_axis(shape, chunkshape, axis):
    # Create predictable input
    np_arr = np.arange(np.prod(shape), dtype=np.int32).reshape(shape)

    # Wrap into Blosc2 NDArray
    a = blosc2.asarray(np_arr, chunks=chunkshape)

    # Make some indices with same shape except for the given axis
    indices_shape = list(shape)
    indices_shape[axis] = 2  # we'll take 2 indices along that axis
    rng = np.random.default_rng()
    indices = rng.integers(0, shape[axis], size=indices_shape)

    # NumPy expected
    expected = np.take_along_axis(np_arr, indices, axis=axis)

    # Blosc2 result
    result = blosc2.take_along_axis(a, indices, axis=axis)

    # Compare
    np.testing.assert_array_equal(result[()], expected)


@pytest.mark.parametrize(
    ("shape", "chunks", "blocks", "axis", "indices"),
    [
        # 2D
        ((6, 7), (4, 5), (3, 4), 0, [0, 3, 5]),
        ((6, 7), (4, 5), (3, 4), 1, [0, 3, 6]),
        ((20, 15), (6, 7), (3, 4), 0, [0, 10, 19]),
        ((20, 15), (6, 7), (3, 4), 1, [0, 7, 14]),
        # 3D
        ((5, 6, 7), (3, 4, 5), (2, 2, 3), 0, [0, 2, 4]),
        ((5, 6, 7), (3, 4, 5), (2, 2, 3), 1, [0, 3, 5]),
        ((5, 6, 7), (3, 4, 5), (2, 2, 3), 2, [0, 3, 6]),
        ((9, 10, 11), (4, 5, 6), (2, 3, 3), 0, [0, 4, 8]),
        ((9, 10, 11), (4, 5, 6), (2, 3, 3), 1, [0, 5, 9]),
        ((9, 10, 11), (4, 5, 6), (2, 3, 3), 2, [0, 5, 10]),
        # 4D
        ((4, 5, 6, 7), (3, 3, 4, 5), (2, 2, 2, 3), 0, [0, 2, 3]),
        ((4, 5, 6, 7), (3, 3, 4, 5), (2, 2, 2, 3), 2, [0, 3, 5]),
        ((4, 5, 6, 7), (3, 3, 4, 5), (2, 2, 2, 3), 3, [0, 3, 6]),
    ],
)
def test_ndarray_take_ndim(shape, chunks, blocks, axis, indices):
    npa = np.arange(np.prod(shape), dtype=np.float64).reshape(shape)
    a = blosc2.asarray(npa, chunks=chunks, blocks=blocks)

    expected = np.take(npa, indices, axis=axis)
    result = a.take(indices, axis=axis)
    top_result = blosc2.take(a, indices, axis=axis)

    assert isinstance(result, blosc2.NDArray)
    assert isinstance(top_result, blosc2.NDArray)
    np.testing.assert_array_equal(result[:], expected)
    np.testing.assert_array_equal(top_result[:], expected)


@pytest.mark.parametrize(
    ("shape", "chunks", "blocks", "indices"),
    [
        # 2D, 3D, 4D with axis=None
        ((6, 7), (4, 5), (3, 4), [0, 10, 41]),
        ((5, 6, 7), (3, 4, 5), (2, 2, 3), [0, 50, 209]),
        ((4, 5, 6, 7), (3, 3, 4, 5), (2, 2, 2, 3), [0, 100, 500, 839]),
    ],
)
def test_ndarray_take_ndim_axis_none(shape, chunks, blocks, indices):
    npa = np.arange(np.prod(shape), dtype=np.float64).reshape(shape)
    a = blosc2.asarray(npa, chunks=chunks, blocks=blocks)

    expected = np.take(npa, indices, axis=None)
    result = a.take(indices)
    top_result = blosc2.take(a, indices)

    assert isinstance(result, blosc2.NDArray)
    assert isinstance(top_result, blosc2.NDArray)
    np.testing.assert_array_equal(result[:], expected)
    np.testing.assert_array_equal(top_result[:], expected)


@pytest.mark.parametrize(
    ("shape", "chunks", "blocks", "axis", "indices"),
    [
        # 2D, 3D, 4D with multi-dim index arrays
        ((6, 7), (4, 5), (3, 4), 1, np.array([[0, 3], [6, 2]])),
        ((5, 6, 7), (3, 4, 5), (2, 2, 3), 0, np.array([[0, 2], [4, 1]])),
        ((4, 5, 6, 7), (3, 3, 4, 5), (2, 2, 2, 3), 2, np.array([[0, 3], [5, 1]])),
    ],
)
def test_ndarray_take_ndim_multidim_indices(shape, chunks, blocks, axis, indices):
    npa = np.arange(np.prod(shape), dtype=np.float64).reshape(shape)
    a = blosc2.asarray(npa, chunks=chunks, blocks=blocks)

    expected = np.take(npa, indices, axis=axis)
    result = a.take(indices, axis=axis)

    assert isinstance(result, blosc2.NDArray)
    np.testing.assert_array_equal(result[:], expected)


@pytest.mark.parametrize(
    ("shape", "chunks", "blocks", "axis", "indices"),
    [
        # Negative indices
        ((6, 7), (4, 5), (3, 4), 0, [-1, -3, 0]),
        ((6, 7), (4, 5), (3, 4), 1, [-1, -7, 3, 0]),
        ((5, 6, 7), (3, 4, 5), (2, 2, 3), 2, [-1, -7, 3]),
        # Duplicate indices
        ((6, 7), (4, 5), (3, 4), 0, [0, 5, 0, 5, 3]),
        ((5, 6, 7), (3, 4, 5), (2, 2, 3), 1, [3, 3, 5, 5, 0]),
        # Single index (scalar-like list)
        ((6, 7), (4, 5), (3, 4), 0, [3]),
        ((6, 7), (4, 5), (3, 4), 1, [0]),
        # Empty indices
        ((6, 7), (4, 5), (3, 4), 0, []),
        ((6, 7), (4, 5), (3, 4), 1, []),
        ((5, 6, 7), (3, 4, 5), (2, 2, 3), 0, []),
        ((5, 6, 7), (3, 4, 5), (2, 2, 3), 1, []),
        ((5, 6, 7), (3, 4, 5), (2, 2, 3), 2, []),
    ],
)
def test_ndarray_take_ndim_edge_cases(shape, chunks, blocks, axis, indices):
    npa = np.arange(np.prod(shape), dtype=np.float64).reshape(shape)
    a = blosc2.asarray(npa, chunks=chunks, blocks=blocks)

    expected = np.take(npa, indices, axis=axis)
    result = a.take(indices, axis=axis)

    assert isinstance(result, blosc2.NDArray)
    np.testing.assert_array_equal(result[:], expected)


@pytest.mark.parametrize(
    ("shape", "chunks", "blocks", "axis"),
    [
        # 2D with non-behaved (non-even) partitions
        ((7, 11), (5, 7), (3, 5), 0),
        ((7, 11), (5, 7), (3, 5), 1),
        # 3D with non-behaved partitions
        ((7, 11, 13), (5, 7, 8), (3, 4, 5), 0),
        ((7, 11, 13), (5, 7, 8), (3, 4, 5), 1),
        ((7, 11, 13), (5, 7, 8), (3, 4, 5), 2),
    ],
)
def test_ndarray_take_ndim_non_behaved_partitions(shape, chunks, blocks, axis):
    npa = np.arange(np.prod(shape), dtype=np.int32).reshape(shape)
    a = blosc2.asarray(npa, chunks=chunks, blocks=blocks)

    rng = np.random.default_rng(42)
    indices = rng.integers(0, shape[axis], size=min(shape[axis], 8)).tolist()

    expected = np.take(npa, indices, axis=axis)
    result = a.take(indices, axis=axis)

    assert isinstance(result, blosc2.NDArray)
    np.testing.assert_array_equal(result[:], expected)


@pytest.mark.parametrize(
    ("shape", "chunks", "blocks", "axis"),
    [
        # Different dtypes
        ((6, 7), (4, 5), (3, 4), 0),
        ((5, 6, 7), (3, 4, 5), (2, 2, 3), 1),
        ((4, 5, 6, 7), (3, 3, 4, 5), (2, 2, 2, 3), 2),
    ],
)
def test_ndarray_take_ndim_dtypes(shape, chunks, blocks, axis):
    for dtype in [np.int32, np.int64, np.float32, np.float64, np.complex128]:
        npa = np.arange(np.prod(shape), dtype=dtype).reshape(shape)
        a = blosc2.asarray(npa, chunks=chunks, blocks=blocks)

        rng = np.random.default_rng(42)
        indices = rng.integers(0, shape[axis], size=min(shape[axis], 5)).tolist()

        expected = np.take(npa, indices, axis=axis)
        result = a.take(indices, axis=axis)

        assert isinstance(result, blosc2.NDArray)
        np.testing.assert_array_equal(result[:], expected)


# --- __getitem__ fancy indexing with integer arrays (uses b2nd_get_sparse_cbuffer) ---


@pytest.mark.parametrize(
    ("shape", "chunks", "blocks", "indices"),
    [
        # 1-D with 1-D index (was already sparse, regression check)
        ((100,), (23,), (7,), [0, 5, 50, 99]),
        # 1-D with 2-D index (was fancy indexing before, now sparse)
        ((100,), (23,), (7,), [[1, 3], [5, 7]]),
        # 2-D with 1-D index (was fancy indexing before, now sparse)
        ((6, 7), (4, 5), (3, 4), [0, 3, 5]),
        ((20, 15), (6, 7), (3, 4), [0, 10, 19]),
        # 2-D with 2-D index (was fancy indexing before, now sparse)
        ((6, 7), (4, 5), (3, 4), [[0, 3], [5, 2]]),
        # 3-D with 1-D index
        ((5, 6, 7), (3, 4, 5), (2, 2, 3), [0, 2, 4]),
        # 3-D with 2-D index
        ((5, 6, 7), (3, 4, 5), (2, 2, 3), [[0, 2], [4, 1]]),
        # 4-D with 1-D index
        ((4, 5, 6, 7), (3, 3, 4, 5), (2, 2, 2, 3), [0, 2, 3]),
    ],
)
def test_getitem_integer_array_fancy_index(shape, chunks, blocks, indices):
    npa = np.arange(np.prod(shape), dtype=np.float64).reshape(shape)
    a = blosc2.asarray(npa, chunks=chunks, blocks=blocks)

    expected = npa[indices]
    result = a[indices]

    assert isinstance(result, np.ndarray)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    ("shape", "indices"),
    [
        ((6, 7), [-1, 0, 3, -3]),
        ((6, 7), [0, 5, 0, 5, 3]),
        ((6, 7), [3]),
        ((6, 7), []),
        ((5, 6, 7), [-1, 0, 4, -2]),
        ((5, 6, 7), [0, 4, 0, 2]),
        ((5, 6, 7), [2]),
        ((5, 6, 7), []),
    ],
)
def test_getitem_integer_array_edge_cases(shape, indices):
    npa = np.arange(np.prod(shape), dtype=np.float64).reshape(shape)
    a = blosc2.asarray(npa)

    expected = npa[indices]
    result = a[indices]

    assert isinstance(result, np.ndarray)
    np.testing.assert_array_equal(result, expected)


def test_getitem_integer_array_out_of_bounds():
    a = blosc2.asarray(np.arange(12, dtype=np.int32).reshape(3, 4))
    with pytest.raises(IndexError, match="bounds"):
        _ = a[[3]]
    with pytest.raises(IndexError, match="bounds"):
        _ = a[[-4]]


def test_getitem_int_array_fancy_for_boolean():
    """Boolean arrays should NOT be routed through the sparse path."""
    a = blosc2.asarray(np.arange(12, dtype=np.int32).reshape(3, 4))
    mask = np.array([True, False, True])
    expected = np.arange(12, dtype=np.int32).reshape(3, 4)[mask]
    result = a[mask]
    np.testing.assert_array_equal(result, expected)


# ---------------------------------------------------------------------------
# Strided-slice sparse-gather fast path (NDArray._try_subsample_gather)
# ---------------------------------------------------------------------------

from unittest import mock  # noqa: E402

from blosc2.ndarray import _SUBSAMPLE_GATHER_MAX_COORDS, get_ndarray_start_stop  # noqa: E402
from blosc2.utils import process_key  # noqa: E402


def _gather_gate(a, start, stop, step):
    """Mirror the helper's eligibility gate using the array's actual blocks."""
    if any(s <= 0 for s in step):
        return False
    counts = [max(0, (sp - st - 1) // stp + 1) for st, sp, stp in zip(start, stop, step, strict=True)]
    n = math.prod(counts)
    if not 0 < n <= _SUBSAMPLE_GATHER_MAX_COORDS:
        return False
    return any(step[d] > 1 and step[d] >= a.blocks[d] for d in range(a.ndim))


@pytest.mark.parametrize(
    ("shape", "blocks", "key"),
    [
        # 1-D coarse subsample: step >= block -> fast path
        ((100_000,), (64,), np.s_[::1000]),
        ((100_000,), (64,), np.s_[5:90_000:777]),
        # 1-D fine stride: step < block -> dense fallback (still correct)
        ((100_000,), (5000,), np.s_[::3]),
        # negative step -> dense fallback
        ((100_000,), (64,), np.s_[::-1000]),
        ((100_000,), (64,), np.s_[90_000:100:-321]),
        # 2-D strided + integer axis (squeeze) and newaxis parity
        ((200, 200), (8, 8), np.s_[::32, ::32]),
        ((200, 200), (8, 8), np.s_[::32, 5]),
        ((200, 200), (8, 8), np.s_[5, ::32]),
        ((200, 200), (8, 8), np.s_[None, ::32, ::16]),
        ((200, 200), (8, 8), np.s_[::32, :]),
        # 3-D with a fixed leading index
        ((8, 200, 200), (2, 8, 8), np.s_[3, ::32, ::32]),
        ((8, 200, 200), (2, 8, 8), np.s_[::2, ::64, 7]),
    ],
)
def test_getitem_strided_gather_matches_numpy(shape, blocks, key):
    npa = np.arange(math.prod(shape), dtype=np.float64).reshape(shape)
    a = blosc2.asarray(npa, blocks=blocks)
    np.testing.assert_array_equal(a[key], npa[key])


def _run_with_gather_spy(a, key):
    """Return (result, gather_used)."""
    orig = blosc2.NDArray._take_sparse_normalized
    calls = []

    def spy(self, indices, out=None):
        calls.append(indices)
        return orig(self, indices, out)

    with mock.patch.object(blosc2.NDArray, "_take_sparse_normalized", spy):
        result = a[key]
    return result, bool(calls)


@pytest.mark.parametrize(
    ("shape", "blocks", "key"),
    [
        ((100_000,), (64,), np.s_[::1000]),  # step >= block -> gather
        ((100_000,), (5000,), np.s_[::3]),  # step < block -> dense
        ((100_000,), (64,), np.s_[::-1000]),  # negative -> dense
        ((3_000_000,), (64,), np.s_[::2]),  # > 1M coords -> dense
        ((200, 200), (8, 8), np.s_[::32, 5]),
        ((200, 200), (8, 8), np.s_[5, ::32]),
    ],
)
def test_getitem_strided_gather_dispatch(shape, blocks, key):
    npa = np.arange(math.prod(shape), dtype=np.float64).reshape(shape)
    a = blosc2.asarray(npa, blocks=blocks)
    key_, _mask = process_key(key, a.shape)
    start, stop, step, _ = get_ndarray_start_stop(a.ndim, key_, a.shape)
    expected_gather = _gather_gate(a, start, stop, step)

    result, used = _run_with_gather_spy(a, key)
    np.testing.assert_array_equal(result, npa[key])
    assert used == expected_gather


def test_setitem_strided_does_not_use_gather():
    """The fast path is read-only; strided assignment must use the dense path."""
    npa = np.arange(100_000, dtype=np.float64)
    a = blosc2.asarray(npa, blocks=(64,))
    vals = np.full(a[::1000].shape, -1.0)

    orig = blosc2.NDArray._take_sparse_normalized
    calls = []

    def spy(self, indices, out=None):
        calls.append(indices)
        return orig(self, indices, out)

    with mock.patch.object(blosc2.NDArray, "_take_sparse_normalized", spy):
        a[::1000] = vals
    assert calls == []  # gather not used for setitem

    npa[::1000] = vals
    np.testing.assert_array_equal(a[:], npa)


# Keys exercising process_key's fast path (plain slices/ints) and its ndindex
# fallback (steps, ellipsis, newaxis, fancy, bool).  Compared against NumPy,
# the ground truth ndindex emulates.  Covers negative ints, OOB ints
# (IndexError), OOB slices (empty), and padded (short) tuples.
_FAST_KEYS_2D = [
    np.s_[2:4, :],
    np.s_[2:4, 1:3],
    np.s_[2, :],
    np.s_[2, 3],
    np.s_[-1, :],
    np.s_[-5:-1, :],
    np.s_[12:20, :],  # OOB slice -> empty
    np.s_[5:2, :],  # start > stop, in bounds -> empty
    np.s_[:, :],
    np.s_[:, 4],
    np.s_[:, -6],  # OOB int -> IndexError
    np.s_[50, :],  # OOB int -> IndexError
    np.s_[-50, :],  # OOB negative int -> IndexError
    np.s_[:3],  # padded 1-tuple
    np.s_[3],  # padded int
]
_FALLBACK_KEYS_2D = [
    np.s_[::2, :],  # step -> ndindex path
    np.s_[::-1, :],  # negative step -> ndindex path
    np.s_[1:9:3],  # padded + step
    np.s_[8:2:-1],  # padded + negative step
    np.s_[1, 2, 3],  # too many -> IndexError
    np.s_[np.array([0, 2]), :],  # fancy
    np.s_[[0, 1], :],  # fancy list
    np.s_[:, np.array([True, False, True, False, True])],  # bool array
    np.s_[..., :],  # ellipsis
    np.s_[None, :],  # newaxis
]


@pytest.mark.parametrize("shape", [(10, 5), (3, 7, 4)])
@pytest.mark.parametrize("key", _FAST_KEYS_2D + _FALLBACK_KEYS_2D)
def test_process_key_matches_numpy(shape, key):
    npa = np.arange(math.prod(shape), dtype=np.float64).reshape(shape)
    a = blosc2.asarray(npa)
    try:
        want = npa[key]
        want_exc = None
    except Exception as e:
        want, want_exc = None, type(e)
    try:
        got = a[key]
        got_exc = None
    except Exception as e:
        got, got_exc = None, type(e)
    assert got_exc == want_exc
    if want_exc is None:
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize(
    "key",
    [
        np.s_[3:10],
        np.s_[3],
        np.s_[-1],
        np.s_[-5:-1],
        np.s_[:30],
        np.s_[50],
        np.s_[:],
        np.s_[::2],
        np.s_[::-1],
        np.s_[...],
        np.s_[None],
        3,
        slice(3, 10),
        slice(None),
        -2,
    ],
)
def test_process_key_matches_numpy_1d(key):
    npa = np.arange(20, dtype=np.float64)
    a = blosc2.asarray(npa)
    try:
        want = npa[key]
        want_exc = None
    except Exception as e:
        want, want_exc = None, type(e)
    try:
        got = a[key]
        got_exc = None
    except Exception as e:
        got, got_exc = None, type(e)
    assert got_exc == want_exc
    if want_exc is None:
        np.testing.assert_array_equal(got, want)


# Scalar bools inside a tuple act as a single newaxis-like dimension (length 1
# if all True, 0 if any False) at the first bool's position -- numpy semantics
# that used to raise ValueError in get_fselection_numpy.
_BOOL_KEYS = [
    (True,),
    (False,),
    (True, slice(None)),
    (slice(None), True),
    (False, slice(None)),
    (slice(None), False),
    (True, 1),
    (1, True),
    (True, True),
    (True, False),
    (False, True),
    (False, False),
    (True, None),
    (None, True),
    (True, slice(None), 1),
    (slice(None), True, 1),
    (slice(None), True, True),
    (True, True, slice(None)),
    (np.True_, slice(None)),
    (np.False_,),
    (np.array(True), slice(None)),  # 0-d bool array
    (np.array(False),),
    (Ellipsis, True),
    (True, Ellipsis),
    (Ellipsis, False),
    (False, Ellipsis),
    (True, Ellipsis, False),
    (slice(1), False, 2),
    (slice(1), True, 2),
]


@pytest.mark.parametrize("shape", [(2, 3, 4, 5), (10, 5)])
@pytest.mark.parametrize("key", _BOOL_KEYS)
def test_scalar_bool_key_matches_numpy(shape, key):
    npa = np.arange(math.prod(shape), dtype=np.float64).reshape(shape)
    a = blosc2.asarray(npa)
    try:
        want = npa[key]
        want_exc = None
    except Exception as e:
        want, want_exc = None, type(e)
    try:
        got = a[key]
        got_exc = None
    except Exception as e:
        got, got_exc = None, type(e)
    assert got_exc == want_exc
    if want_exc is None:
        np.testing.assert_array_equal(got, want)


# Keys for NDArray.get_basic_numpy(), the fast path of __getitem__ for integers, unit-step slices,
# Ellipsis and None.  Mixed with keys it must leave to the general path (invalid, out of range, steps,
# bools, huge bounds, fancy), as any key must give the same result or exception either way.
def _random_key_item(rng, n):
    r = rng.random()
    if r < 0.3:
        i = int(rng.integers(-n - 2, n + 2))
        return i if rng.random() < 0.5 else np.dtype(rng.choice(["i1", "i8", "u2"])).type(abs(i) % 100)
    if r < 0.7:
        bounds = [None, *rng.integers(-n - 3, n + 3, size=2).tolist()]
        start, stop = rng.choice(bounds), rng.choice(bounds)
        step = rng.choice([None, None, 1, np.int64(1), 2, -1, True])
        return slice(start, stop, step)
    if r < 0.8:
        return Ellipsis
    if r < 0.9:
        return None
    return [True, 1.0, 2**64, slice(2**64), [0], np.array(1)][int(rng.integers(6))]


@pytest.mark.parametrize("on_disk", [False, True], ids=["memory", "disk"])
def test_basic_index_fast_path_matches_general_path(tmp_path, monkeypatch, on_disk):
    rng = np.random.default_rng(1)
    shapes = [(), (0,), (7,), (5, 0, 3), (6, 5), (4, 3, 5), (3, 2, 4, 3)]
    for ishape, shape in enumerate(shapes):
        npa = np.arange(math.prod(shape), dtype=np.int32).reshape(shape)
        kwargs = {"urlpath": tmp_path / f"basic{ishape}.b2nd", "mode": "w"} if on_disk else {}
        a = blosc2.asarray(npa, **kwargs)
        n = shape[0] if shape else 1
        for _ in range(150):
            items = tuple(_random_key_item(rng, n) for _ in range(int(rng.integers(0, len(shape) + 3))))
            key = items[0] if len(items) == 1 and rng.random() < 0.5 else items
            outcomes = []
            for general in (False, True):
                with monkeypatch.context() as m:
                    if general:
                        m.setattr(blosc2.NDArray, "get_basic_numpy", lambda self, key: None)
                    try:
                        outcomes.append(("ok", a[key]))
                    except Exception as e:
                        outcomes.append((type(e), str(e)))
            (fast, got), (general, want) = outcomes
            assert fast == general, key
            if fast == "ok":
                assert type(got) is type(want), key
                assert got.shape == want.shape, key
                assert got.dtype == want.dtype, key
                np.testing.assert_array_equal(got, want)
                if a.get_basic_numpy(key) is not None:  # the fast path took it: compare with NumPy
                    np.testing.assert_array_equal(got, npa[key])
                    assert got.shape == np.asarray(npa[key]).shape, key


def _assert_getitem_matches_numpy(npa, a, key):
    try:
        want = npa[key]
    except Exception as e:
        with pytest.raises(type(e)):
            a[key]
        return
    got = a[key]
    assert got.shape == np.shape(want), key
    np.testing.assert_array_equal(got, want)


# NumPy clamps slice bounds beyond the index range and reads bool bounds/steps as ints; next to ...,
# None or NumPy integers (the ndindex path) these used to raise
@pytest.mark.parametrize(
    "key",
    [
        (slice(-(2**70), 2**64), np.int64(1)),
        (Ellipsis, slice(2**64, None, -1)),
        (None, slice(None, 2**64, 2)),
        (slice(3, -(2**70), -1), np.uint8(0)),
        (slice(1, None, True), Ellipsis),
        (None, slice(True, 3)),
        slice(-(2**70), np.int32(-1), 3),
        (slice(None, None, 2**70), None),
        (slice(-(2**70), -2, 0), np.int64(0)),  # step 0: ValueError, as in NumPy
        (slice(1.5, 3), None),  # not an integer: TypeError, as in NumPy
    ],
)
def test_getitem_huge_slice_bounds_and_bool_steps(key):
    npa = np.arange(20).reshape(5, 4)
    _assert_getitem_matches_numpy(npa, blosc2.asarray(npa), key)


# NumPy indexes with 0-d integer arrays as with integers; they used to raise AttributeError
@pytest.mark.parametrize(
    "key",
    [
        np.array(2),
        np.array(-1, dtype=np.int8),
        (None, slice(None), np.array(2), np.int64(1)),
        (np.array(1), Ellipsis),
        (slice(1, 3), np.array(np.uint16(0)), None),
        (np.array(5),),  # out of range: IndexError, as in NumPy
    ],
)
def test_getitem_0d_integer_array(key):
    npa = np.arange(60).reshape(3, 4, 5)
    _assert_getitem_matches_numpy(npa, blosc2.asarray(npa), key)


# timedelta64 is a NumPy integer type, but no index (it has no __index__): IndexError, as in NumPy
@pytest.mark.parametrize(
    "key", [np.timedelta64(1, "ns"), (np.timedelta64(1, "ps"),), (1, np.timedelta64(2, "ns"))]
)
def test_timedelta64_key(key):
    npa = np.arange(20).reshape(4, 5)
    a = blosc2.asarray(npa)
    _assert_getitem_matches_numpy(npa, a, key)
    with pytest.raises(IndexError):
        npa[key] = 7
    with pytest.raises(IndexError):
        a[key] = 7
    np.testing.assert_array_equal(a[...], npa)


# NumPy places the dimension of scalar bools among the other advanced indices (integers count as
# such) when they are adjacent, else in front; also after an explicit None.  Shapes used to differ.
@pytest.mark.parametrize(
    "key",
    [
        (None, False, slice(-1, 0)),
        (None, np.False_, None),
        (None, True, 1, None),
        (0, Ellipsis, False),
        (0, Ellipsis, True),
        (1, slice(None), True),
        (True, slice(None), 0),
        (slice(None), True, slice(None), np.True_),
        (Ellipsis, 0, True),
        (True, 7),  # out of range: IndexError, as in NumPy
    ],
)
def test_getitem_scalar_bool_placement(key):
    npa = np.arange(24).reshape(2, 3, 4)
    _assert_getitem_matches_numpy(npa, blosc2.asarray(npa), key)


# Scalar bools next to array indices broadcast with them in NumPy (True: no effect, False: empty
# result or IndexError); they used to give AttributeError or a wrong shape
@pytest.mark.parametrize(
    "key",
    [
        (True, [0, 1]),
        ([0, 1], np.True_),
        ([[0], [1]], True, [1, 2]),
        (False, [0, 1]),  # shapes (0,) and (2,) do not broadcast: IndexError, as in NumPy
        (False, [0]),
        (slice(None), [0], np.False_),
        (np.array([True, False]), False),
        (False, slice(None), [0, 1]),
    ],
)
def test_getitem_scalar_bool_with_array_index(key):
    npa = np.arange(24).reshape(2, 3, 4)
    _assert_getitem_matches_numpy(npa, blosc2.asarray(npa), key)


def test_getitem_scalar_bool_separating_array_index():
    # NumPy moves the broadcast dimensions to the front here: a documented limitation
    a = blosc2.asarray(np.arange(24).reshape(2, 3, 4))
    with pytest.raises(NotImplementedError):
        a[True, :, [0, 1]]


# np.newaxis next to array indices used to raise AttributeError
@pytest.mark.parametrize(
    "key",
    [
        (None, [1, 0]),
        ([1, 0], None),
        (None, slice(None), [1, 0]),
        (slice(None), [1, 0], None, slice(1, 3)),
        (np.array([0, 1]), None),
        (None, [0, 1], [1, 2], None),
        (None, 1, [0, 2]),
        (Ellipsis, None, [[0], [1]]),
        (None, np.array([True, False]), Ellipsis, None),
        (None, [0, 5]),  # out of range: IndexError, as in NumPy
    ],
)
def test_getitem_newaxis_with_array_index(key):
    npa = np.arange(24).reshape(2, 3, 4)
    _assert_getitem_matches_numpy(npa, blosc2.asarray(npa), key)


def test_getitem_newaxis_separating_array_index():
    # NumPy moves the broadcast dimensions to the front here: a documented limitation
    a = blosc2.asarray(np.arange(24).reshape(2, 3, 4))
    with pytest.raises(NotImplementedError):
        a[[0, 1], None, [1, 2]]


# Keys for 0-d arrays: NumPy scalar bools used to raise AttributeError, integer lists ValueError
@pytest.mark.parametrize(
    "key", [np.True_, np.False_, True, np.array(False), (np.True_, None), [0], [1, 0], (Ellipsis, np.False_)]
)
def test_getitem_0d_array_scalar_bools_and_lists(key):
    npa = np.array(3.5)
    _assert_getitem_matches_numpy(npa, blosc2.asarray(npa), key)


def _random_numpy_key(rng, ndim, n):
    """A random key from the classes the general path used to get wrong (see the tests above):
    huge slice bounds, bool steps, 0-d integer arrays, scalar bools, and None next to integers
    and array indices.  All integers are valid for a dimension of size n."""
    items, nidx, ellipsis = [], 0, False
    bounds = [None, None, -n - 1, -1, 0, 1, n, 2**64, -(2**64), 2**70]
    for _ in range(int(rng.integers(0, ndim + 3))):
        r = rng.random()
        if r < 0.25 and nidx < ndim:
            step = [None, 1, True, np.int64(1), 2, -1][int(rng.integers(6))]
            items.append(
                slice(bounds[int(rng.integers(len(bounds)))], bounds[int(rng.integers(len(bounds)))], step)
            )
            nidx += 1
        elif r < 0.45 and nidx < ndim:
            i = int(rng.integers(-n, n))
            items.append([i, np.int64(i), np.array(i)][int(rng.integers(3))])
            nidx += 1
        elif r < 0.6:
            items.append(None)
        elif r < 0.75:
            items.append([True, False, np.True_, np.False_][int(rng.integers(4))])
        elif r < 0.85 and not ellipsis:
            items.append(Ellipsis)
            ellipsis = True
        elif nidx < ndim:
            items.append(rng.integers(-n, n, size=int(rng.integers(1, 3))).tolist())
            nidx += 1
    return tuple(items)


def _separates_advanced_indices(key):
    # Array indices (with integers and scalar bools) not adjacent: a documented limitation
    adv = [i for i, k in enumerate(key) if k is not None and k is not Ellipsis and not isinstance(k, slice)]
    has_array = any(isinstance(k, list) for k in key)
    return has_array and adv[-1] - adv[0] + 1 != len(adv)


@pytest.mark.parametrize("on_disk", [False, True], ids=["memory", "disk"])
def test_getitem_random_keys_match_numpy(tmp_path, on_disk):
    rng = np.random.default_rng(3)
    for ishape, shape in enumerate([(), (5,), (3, 3), (3, 3, 3), (2, 2, 2, 2)]):
        npa = np.arange(math.prod(shape), dtype=np.float32).reshape(shape)
        kwargs = {"urlpath": tmp_path / f"rnd{ishape}.b2nd", "mode": "w"} if on_disk else {}
        a = blosc2.asarray(npa, **kwargs)
        for _ in range(300):
            key = _random_numpy_key(rng, len(shape), shape[0] if shape else 1)
            try:
                want = npa[key]
            except Exception as e:
                want_exc = type(e)
            else:
                want_exc = None
            try:
                got, got_exc = a[key], None
            except Exception as e:
                got, got_exc = None, type(e)
            if got_exc is NotImplementedError:
                assert _separates_advanced_indices(key), key
                continue
            assert got_exc is want_exc, key
            if want_exc is None:
                assert got.shape == np.shape(want), key
                np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("fill", [True, False])
@pytest.mark.parametrize("modified", [False, True])
@pytest.mark.parametrize("nitems", [900, 1000])
def test_collect_flat_indices_clips_last_chunk(fill, modified, nitems):
    # The last chunk's padding holds the fill value, and must not yield indices past the end
    mask = blosc2.full(nitems, fill, dtype=np.bool_, chunks=(300,), blocks=(100,))
    if modified:
        mask[nitems - 50 : nitems - 40] = not fill  # makes the last chunk a regular one
    indices = (mask != 0).where(blosc2.asarray(np.arange(nitems)))[:]
    np.testing.assert_array_equal(indices, np.flatnonzero(mask[:]))
