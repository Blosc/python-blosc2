#######################################################################
# Copyright (c) 2019-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#######################################################################

import math

import numpy as np
import pytest

import blosc2
from blosc2.ndarray import get_chunks_idx
from conftest import expected_nthreads


def udf1p(inputs_tuple, output, offset):
    x = inputs_tuple[0]
    output[:] = x + 1


if blosc2._HAS_NUMBA:
    import numba

    # We should avoid parallel=True here because makes the complete test suite crash
    # in test_save_ludf.  I am not sure why, but it might be some interference with
    # a previous test, leaving the threading state in a bad way.
    # But all the examples and benchmarks seem to work with parallel=True.
    # XXX Investigate more.
    # @numba.jit(parallel=True)
    @numba.jit(nopython=True)
    def udf1p_numba(inputs_tuple, output, offset):
        x = inputs_tuple[0]
        # The persistence test needs a compiled UDF, not NumPy temporary/broadcast
        # lowering; scalar writes compile faster and exercise the same callback.
        for i in range(x.size):
            output[i] = x[i] + 1


@pytest.mark.parametrize("chunked_eval", [True, False])
@pytest.mark.parametrize(
    ("shape", "chunks", "blocks"),
    [
        # Test different shapes with and without padding
        (
            (10, 10),
            (10, 10),
            (10, 10),
        ),
        (
            (20, 20),
            (10, 10),
            (10, 10),
        ),
        (
            (20, 20),
            (10, 10),
            (5, 5),
        ),
        (
            (13, 13),
            (10, 10),
            (10, 10),
        ),
        (
            (13, 13),
            (10, 10),
            (5, 5),
        ),
        (
            (10, 10),
            (10, 10),
            (4, 4),
        ),
        (
            (13, 13),
            (10, 10),
            (4, 4),
        ),
    ],
)
def test_1p(shape, chunks, blocks, chunked_eval):
    npa = np.linspace(0, 1, np.prod(shape)).reshape(shape)
    npc = npa + 1

    expr = blosc2.lazyudf(
        udf1p, (npa,), npa.dtype, chunked_eval=chunked_eval, chunks=chunks, blocks=blocks, dparams={}
    )
    res = expr.compute()
    assert res.shape == shape
    assert res.chunks == chunks
    assert res.blocks == blocks
    assert res.dtype == npa.dtype

    tol = 1e-5 if res.dtype is np.float32 else 1e-14
    np.testing.assert_allclose(res[...], npc, rtol=tol, atol=tol)
    np.testing.assert_allclose(expr[...], npc, rtol=tol, atol=tol)


def udf2p(inputs_tuple, output, offset):
    x = inputs_tuple[0]
    y = inputs_tuple[1]
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            output[i, j] = x[i, j] ** 2 + y[i, j] ** 2 + 2 * x[i, j] * y[i, j] + 1


@pytest.mark.parametrize("chunked_eval", [True, False])
@pytest.mark.parametrize(
    ("shape", "chunks", "blocks"),
    [
        (
            (20, 20),
            (10, 10),
            (5, 5),
        ),
        (
            (13, 13, 10),
            (10, 10, 5),
            (5, 5, 3),
        ),
        (
            (13, 13),
            (10, 10),
            (5, 5),
        ),
    ],
)
def test_2p(shape, chunks, blocks, chunked_eval):
    npa = np.arange(0, np.prod(shape)).reshape(shape)
    npb = np.arange(1, np.prod(shape) + 1).reshape(shape)
    npc = npa**2 + npb**2 + 2 * npa * npb + 1

    b = blosc2.asarray(npb)
    expr = blosc2.lazyudf(
        udf2p, (npa, b), npa.dtype, chunked_eval=chunked_eval, chunks=chunks, blocks=blocks
    )
    res = expr.compute()

    np.testing.assert_allclose(res[...], npc)


def udf0p(inputs_tuple, output, offset):
    output[:] = 1


@pytest.mark.parametrize("chunked_eval", [True, False])
@pytest.mark.parametrize(
    ("shape", "chunks", "blocks"),
    [
        (
            (20, 20),
            (10, 10),
            (5, 5),
        ),
        (
            (13, 13, 10),
            (10, 10, 5),
            (5, 5, 3),
        ),
        (
            (13, 13),
            (10, 10),
            (5, 5),
        ),
    ],
)
def test_0p(shape, chunks, blocks, chunked_eval):
    npa = np.ones(shape)

    expr = blosc2.lazyudf(
        udf0p, (), npa.dtype, shape=shape, chunked_eval=chunked_eval, chunks=chunks, blocks=blocks
    )
    out = blosc2.empty(dtype=expr.dtype, shape=expr.shape)
    res = expr.compute(out=out)

    np.testing.assert_allclose(res[...], npa)


def udf_1dim(inputs_tuple, output, offset):
    x = inputs_tuple[0]
    y = inputs_tuple[1]
    z = inputs_tuple[2]
    output[:] = x + y + z


@pytest.mark.parametrize("chunked_eval", [True, False])
@pytest.mark.parametrize(
    ("shape", "chunks", "blocks"),
    [
        (
            (20,),
            (10,),
            (5,),
        ),
        (
            (23,),
            (10,),
            (3,),
        ),
    ],
)
def test_1dim(shape, chunks, blocks, chunked_eval):
    npa = np.arange(start=0, stop=np.prod(shape)).reshape(shape)
    npb = np.linspace(1, 2, np.prod(shape)).reshape(shape)
    py_scalar = np.e
    npc = npa + npb + py_scalar

    b = blosc2.asarray(npb)
    expr = blosc2.lazyudf(
        udf_1dim,
        (npa, b, py_scalar),
        np.float64,
        chunked_eval=chunked_eval,
        chunks=chunks,
        blocks=blocks,
    )
    res = expr.compute()

    tol = 1e-5 if res.dtype is np.float32 else 1e-14
    np.testing.assert_allclose(res[...], npc, rtol=tol, atol=tol)


@pytest.mark.parametrize("chunked_eval", [True, False])
def test_params(chunked_eval):
    shape = (23,)
    npa = np.arange(start=0, stop=np.prod(shape)).reshape(shape)
    array = blosc2.asarray(npa)

    # Assert that shape is computed correctly
    npc = npa + 1
    cparams = {"nthreads": 4}
    urlpath = "lazyarray.b2nd"
    urlpath2 = "eval.b2nd"
    blosc2.remove_urlpath(urlpath)
    blosc2.remove_urlpath(urlpath2)

    expr = blosc2.lazyudf(
        udf1p, (array,), np.float64, chunked_eval=chunked_eval, urlpath=urlpath, cparams=cparams
    )
    with pytest.raises(ValueError):
        _ = expr.compute(urlpath=urlpath)

    res = expr.compute(urlpath=urlpath2, chunks=(10,))
    np.testing.assert_allclose(res[...], npc)
    assert res.shape == npa.shape
    assert res.schunk.cparams.nthreads == expected_nthreads(cparams["nthreads"])
    assert res.schunk.urlpath == urlpath2
    assert res.chunks == (10,)

    res = expr.compute()
    np.testing.assert_allclose(res[...], npc)
    assert res.schunk.urlpath is None

    blosc2.remove_urlpath(urlpath)
    blosc2.remove_urlpath(urlpath2)

    # Pass list
    lnumbers = [1, 2, 3, 4, 5]
    expr = blosc2.lazyudf(udf1p, (lnumbers,), np.float64)
    res = expr.compute()
    npc = np.array(lnumbers) + 1
    np.testing.assert_allclose(res[...], npc)


@pytest.mark.parametrize("chunked_eval", [True, False])
@pytest.mark.parametrize(
    ("shape", "chunks", "blocks", "slices", "urlpath", "contiguous"),
    [
        ((40, 20), (30, 10), (5, 5), (slice(0, 5), slice(5, 20)), "eval.b2nd", False),
        ((13, 13, 10), (10, 10, 5), (5, 5, 3), (slice(0, 12), slice(3, 13), ...), "eval.b2nd", True),
        ((13, 13), (10, 10), (5, 5), (slice(3, 8), None, slice(9, 12)), None, False),
    ],
)
def test_getitem(shape, chunks, blocks, slices, urlpath, contiguous, chunked_eval):
    blosc2.remove_urlpath(urlpath)
    npa = np.arange(0, np.prod(shape)).reshape(shape)
    npb = np.arange(1, np.prod(shape) + 1).reshape(shape)
    npc = npa**2 + npb**2 + 2 * npa * npb + 1
    dparams = {"nthreads": 4}

    b = blosc2.asarray(npb)
    expr = blosc2.lazyudf(
        udf2p,
        (npa, b),
        npa.dtype,
        chunked_eval=chunked_eval,
        chunks=chunks,
        blocks=blocks,
        urlpath=urlpath,
        contiguous=contiguous,
        dparams=dparams,
    )
    lazy_eval = expr[slices]
    np.testing.assert_allclose(lazy_eval, npc[slices])

    res = expr.compute()
    np.testing.assert_allclose(res[...], npc)
    assert res.schunk.urlpath is None
    assert res.schunk.contiguous == contiguous
    # Check dparams after a getitem and an eval
    assert res.schunk.dparams.nthreads == expected_nthreads(dparams["nthreads"])

    lazy_eval = expr[slices]
    np.testing.assert_allclose(lazy_eval, npc[slices])

    blosc2.remove_urlpath(urlpath)


@pytest.mark.parametrize("chunked_eval", [True, False])
@pytest.mark.parametrize(
    ("shape", "chunks", "blocks", "slices", "urlpath", "contiguous"),
    [
        ((40, 20), (30, 10), (5, 5), (slice(0, 5), slice(5, 20)), "slice_eval.b2nd", False),
        ((13, 13, 10), (10, 10, 5), (5, 5, 3), (slice(0, 12), slice(3, 13), ...), "slice_eval.b2nd", True),
        ((13, 13), (10, 10), (5, 5), (slice(3, 8), slice(9, 12)), None, False),
    ],
)
def test_eval_slice(shape, chunks, blocks, slices, urlpath, contiguous, chunked_eval):
    blosc2.remove_urlpath(urlpath)
    npa = np.arange(0, np.prod(shape)).reshape(shape)
    npb = np.arange(1, np.prod(shape) + 1).reshape(shape)
    npc = npa**2 + npb**2 + 2 * npa * npb + 1
    dparams = {"nthreads": 4}
    b = blosc2.asarray(npb)
    expr = blosc2.lazyudf(
        udf2p,
        (npa, b),
        npa.dtype,
        chunked_eval=chunked_eval,
        chunks=chunks,
        blocks=blocks,
        urlpath=urlpath,
        contiguous=contiguous,
        dparams=dparams,
    )
    res = expr.compute(item=slices, chunks=None, blocks=None)
    np.testing.assert_allclose(res[...], npc[slices])
    assert res.schunk.urlpath is None
    assert res.schunk.contiguous == contiguous
    assert res.schunk.dparams.nthreads == expected_nthreads(dparams["nthreads"])
    assert res.schunk.cparams.nthreads == blosc2.nthreads
    assert res.shape == npc[slices].shape

    cparams = {"nthreads": 6}
    urlpath2 = "slice_eval2.b2nd"
    blosc2.remove_urlpath(urlpath2)

    res = expr.compute(item=slices, chunks=None, blocks=None, cparams=cparams, urlpath=urlpath2)
    np.testing.assert_allclose(res[...], npc[slices])
    assert res.schunk.urlpath == urlpath2
    assert res.schunk.contiguous == contiguous
    assert res.schunk.dparams.nthreads == expected_nthreads(dparams["nthreads"])
    assert res.schunk.cparams.nthreads == expected_nthreads(cparams["nthreads"])
    assert res.shape == npc[slices].shape

    blosc2.remove_urlpath(urlpath)
    blosc2.remove_urlpath(urlpath2)


def udf_offset(inputs_tuple, output, offset):
    x = inputs_tuple[0]
    coords = np.zeros_like(x)
    for n in range(x.ndim):
        for i in range(x.shape[n]):
            _slice = tuple(slice(None, None) if n != n_ else i for n_ in range(x.ndim))
            coords[_slice] += offset[n] + i
    output[:] = np.sin(coords)


@pytest.mark.parametrize("eval_mode", ["eval", "getitem"])
@pytest.mark.parametrize("chunked_eval", [True, False])
@pytest.mark.parametrize(
    ("shape", "chunks", "blocks", "slices"),
    [
        ((10,), (4,), (3,), ()),
        # ((10,), (4,), (3,), None),  # TODO: make this work (None is equivalent to newaxis)
        ((10,), (4,), (3,), (slice(None),)),
        ((10,), (4,), (3,), (slice(5),)),
        ((8, 8), (4, 4), (2, 2), (slice(None), slice(None))),
        ((9, 8), (4, 4), (2, 3), (slice(None), slice(None))),
        ((13, 13), (10, 10), (4, 3), (slice(None), slice(None))),
        ((8, 8), (4, 4), (2, 2), (slice(0, 5), slice(5, 8))),
        ((9, 8), (4, 4), (2, 3), (slice(0, 5), slice(5, 8))),
        ((40, 20), (30, 10), (5, 5), (slice(0, 5), slice(5, 20))),
        ((13, 13), (10, 10), (4, 3), (slice(3, 8), slice(9, 12))),
        ((13, 13, 10), (10, 10, 5), (5, 5, 3), (slice(0, 12), slice(3, 13), ...)),
    ],
)
def test_offset(shape, chunks, blocks, slices, chunked_eval, eval_mode):
    x = np.zeros(shape)
    bx = blosc2.asarray(x, chunks=chunks, blocks=blocks)

    # Compute the desired output
    out = np.zeros_like(x)
    coords = np.zeros_like(x)
    for n in range(x.ndim):
        for i in range(x.shape[n]):
            _slice = tuple(slice(None, None) if n != n_ else i for n_ in range(x.ndim))
            coords[_slice] += i
    out = np.sin(coords)

    expr = blosc2.lazyudf(
        udf_offset,
        (bx,),
        bx.dtype,
        chunked_eval=chunked_eval,
        chunks=chunks,
        blocks=blocks,
    )
    if eval_mode == "eval":
        res = expr.compute(slices)  # tests slices_eval
        res = res[:]
    else:
        res = expr[slices]
    np.testing.assert_allclose(res, out[slices])


@pytest.mark.parametrize(
    ("shape", "chunks", "blocks", "slices"),
    [
        ((40, 20), (30, 10), (5, 5), (slice(0, 5), slice(5, 20))),
        ((13, 13, 10), (10, 10, 5), (5, 5, 3), (slice(0, 12), slice(3, 13), ...)),
        ((13, 13), (10, 10), (5, 5), (slice(3, 8), slice(9, 12))),
    ],
)
def test_clip_logaddexp(shape, chunks, blocks, slices):
    npa = np.arange(0, np.prod(shape), dtype=np.float64).reshape(shape)
    npb = np.arange(1, np.prod(shape) + 1, dtype=np.int64).reshape(shape)
    b = blosc2.asarray(npb)
    a = blosc2.asarray(npa)

    npc = np.clip(npb, np.prod(shape) // 3, npb - 10)
    expr = blosc2.clip(b, np.prod(shape) // 3, npb - 10)
    res = expr.compute(item=slices)
    np.testing.assert_allclose(res[...], npc[slices])
    # clip is not a ufunc so will return np.ndarray
    expr = np.clip(b, np.prod(shape) // 3, npb - 10)
    assert isinstance(expr, np.ndarray)
    # test lazyexpr interface
    expr = blosc2.lazyexpr("clip(b, np.prod(shape) // 3, npb - 10)")
    res = expr.compute(item=slices)
    np.testing.assert_allclose(res[...], npc[slices])

    npc = np.logaddexp(npb, npa)
    expr = blosc2.logaddexp(b, a)
    res = expr.compute(item=slices)
    np.testing.assert_allclose(res[...], npc[slices])
    # test that ufunc has been overwritten successfully
    # (i.e. doesn't return np.ndarray)
    expr = np.logaddexp(b, a)
    assert isinstance(expr, blosc2.LazyArray)

    # test lazyexpr interface
    expr = blosc2.lazyexpr("logaddexp(a, b)")
    res = expr.compute(item=slices)
    np.testing.assert_allclose(res[...], npc[slices])

    # Both functions compose into one expression.
    expr = blosc2.logaddexp(b, a) + blosc2.clip(b, np.prod(shape) // 3, npb - 10)
    npc = np.logaddexp(npb, npa) + np.clip(npb, np.prod(shape) // 3, npb - 10)
    res = expr.compute(item=slices)
    np.testing.assert_allclose(res[...], npc[slices])

    assert isinstance(expr, blosc2.LazyExpr)
    expr = blosc2.evaluate("logaddexp(b, a) + clip(b, np.prod(shape) // 3, npb - 10)")
    np.testing.assert_allclose(expr, npc)
    expr = blosc2.evaluate("sin(logaddexp(b, a))")
    np.testing.assert_allclose(expr, np.sin(np.logaddexp(npb, npa)))
    expr = blosc2.evaluate("clip(logaddexp(b, a), 6, 12)")
    np.testing.assert_allclose(expr, np.clip(np.logaddexp(npb, npa), 6, 12))


@pytest.mark.parametrize("kind", ["i1", "i8", "u8", ">i4", "?"])
def test_logaddexp_expression_precision(kind, native_graph_runtime):
    a = blosc2.asarray(np.arange(17).astype(kind), chunks=(5,), blocks=(2,))
    expr = blosc2.lazyexpr("logaddexp(a, 2)", {"a": a})
    expected = blosc2.logaddexp(a, 2)[:]
    for item in (slice(None), slice(None, None, -2)):
        result = expr[item]
        assert result.dtype == expected.dtype == np.dtype("float32")
        np.testing.assert_allclose(result, expected[item], rtol=2e-6)
        assert expr._native_execution_report["route"].startswith("c-blosc2-")


def test_builtin_maps_use_native_bindings(native_graph_runtime):
    a = np.arange(10, dtype=np.int8)
    data = blosc2.asarray(a, chunks=(4,), blocks=(2,))
    expr = blosc2.logaddexp(data, 2, chunks=(3,), blocks=(2,))
    result = expr.compute()
    assert result.dtype == np.dtype("f4")
    assert result.chunks == (3,)
    np.testing.assert_allclose(result[:], np.logaddexp(a.astype("f4"), 2), rtol=2e-6)
    assert expr._native_execution_report["route"].startswith("c-blosc2-")
    bounded = blosc2.clip(data, 1.5, 6)
    np.testing.assert_array_equal(bounded[::-2], np.clip(a, 1.5, 6).astype("i1")[::-2])
    assert bounded._native_execution_report["route"] == "c-blosc2-typed-sources"


def test_save_ludf(tmp_path):
    shape = (23,)
    npa = np.arange(start=0, stop=np.prod(shape)).reshape(shape)
    array = blosc2.asarray(npa, urlpath=str(tmp_path / "a.b2nd"))

    # Assert that shape is computed correctly
    npc = npa + 1
    cparams = {"nthreads": 4}
    urlpath = str(tmp_path / "lazyarray.b2nd")

    expr = blosc2.lazyudf(udf1p, (array,), np.float64, cparams=cparams)

    with pytest.raises(TypeError, match="MenudetKernel"):
        expr.save(urlpath=urlpath)
    assert not (tmp_path / "lazyarray.b2nd").exists()
    assert isinstance(expr, blosc2.LazyUDF)
    res_lazyexpr = expr.compute()
    np.testing.assert_array_equal(res_lazyexpr[:], npc)

    if blosc2._HAS_NUMBA:
        expr = blosc2.lazyudf(udf1p_numba, (array,), np.float64)
        with pytest.raises(TypeError, match="MenudetKernel"):
            expr.save(urlpath=urlpath)
        assert not (tmp_path / "lazyarray.b2nd").exists()
        assert isinstance(expr, blosc2.LazyUDF)
        res_lazyexpr = expr.compute()
        np.testing.assert_array_equal(res_lazyexpr[:], npc)


def test_lazyudf_vlmeta_roundtrip(tmp_path):
    a_path = tmp_path / "a.b2nd"
    expr_path = tmp_path / "lazyudf_vlmeta.b2nd"
    array = blosc2.asarray(np.arange(5, dtype=np.int64), urlpath=str(a_path), mode="w")
    expr = blosc2.lazyudf(udf1p, (array,), np.float64)

    expr.vlmeta["name"] = "increment"
    expr.vlmeta["attrs"] = {"version": 1}
    with pytest.raises(TypeError, match="MenudetKernel"):
        expr.save(urlpath=str(expr_path))
    assert not expr_path.exists()
    assert expr.vlmeta["name"] == "increment"
    assert expr.vlmeta["attrs"] == {"version": 1}


# Test get_chunk method
def test_get_chunk():
    a = blosc2.linspace(0, 100, 100, shape=(10, 10), chunks=(3, 4), blocks=(2, 3))
    expr = blosc2.lazyudf(udf1p, (a,), dtype=a.dtype, shape=a.shape)
    nres = a[:] + 1
    chunksize = np.prod(expr.chunks) * expr.dtype.itemsize
    blocksize = np.prod(expr.blocks) * expr.dtype.itemsize
    _, nchunks = get_chunks_idx(expr.shape, expr.chunks)
    out = blosc2.empty(expr.shape, dtype=expr.dtype, chunks=expr.chunks, blocks=expr.blocks)
    for nchunk in range(nchunks):
        chunk = expr.get_chunk(nchunk)
        out.schunk.update_chunk(nchunk, chunk)
        chunksize_ = int.from_bytes(chunk[4:8], byteorder="little")
        blocksize_ = int.from_bytes(chunk[8:12], byteorder="little")
        # Sometimes the actual chunksize is smaller than the expected chunks due to padding
        assert chunksize <= chunksize_
        assert blocksize == blocksize_
    np.testing.assert_allclose(out[:], nres)


def udf_add(inputs_tuple, output, offset):
    output[:] = inputs_tuple[0] + inputs_tuple[1]


@pytest.mark.parametrize("shape", [(10,), (10, 10), (2, 3, 4), (1, 10), (10, 1)])
@pytest.mark.parametrize(
    "item",
    [
        (None,),
        (None, None),
        (slice(None), None),
        (None, slice(None), None),
        (3, None),
        (None, 3),
        (Ellipsis, None),
        (slice(None), 0),
        (0, slice(None)),
        (0, 0),
    ],
)
def test_getitem_none_and_int(shape, item):
    # None must insert axes and integers must drop them, exactly as NumPy does
    # (issues #403 and #319)
    npa = np.arange(math.prod(shape), dtype="f8").reshape(shape)
    a = blosc2.asarray(npa)
    try:
        expected = (npa + 1)[item]
    except IndexError:
        pytest.skip("invalid index for this shape")
    result = blosc2.lazyudf(udf1p, (a,), np.float64)[item]
    assert result.shape == expected.shape
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("bshape", [(10,), (1, 10)])
@pytest.mark.parametrize("item", [(None,), (slice(None), None), (None, 3), (3, None), (slice(None), 0)])
def test_getitem_none_with_broadcast_operand(bshape, item):
    # A None inserts an axis in the result, so it must insert one in the
    # broadcasting operand too, rather than shifting its axes (issue #403)
    npa = np.arange(100, dtype="f8").reshape(10, 10)
    npb = (np.arange(math.prod(bshape), dtype="f8") + 100).reshape(bshape)
    a, b = blosc2.asarray(npa), blosc2.asarray(npb)
    expected = (npa + npb)[item]
    result = blosc2.lazyudf(udf_add, (a, b), np.float64, shape=npa.shape)[item]
    assert result.shape == expected.shape
    np.testing.assert_array_equal(result, expected)
