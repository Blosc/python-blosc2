#######################################################################
# Copyright (c) 2019-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#######################################################################

import numpy as np
import pytest

import blosc2


@pytest.mark.parametrize(
    ("shape", "chunks", "blocks", "k", "clevel"),
    [
        ((17, 23), (7, 9), (4, 5), 0, 5),
        ((17, 23), (7, 9), (4, 5), 7, 0),
        ((23, 17), (7, 9), (4, 5), -7, 5),
        ((3, 31), (11, 7), (4, 3), 29, 5),
    ],
)
def test_eye_only_updates_diagonal_chunks(monkeypatch, shape, chunks, blocks, k, clevel):
    def forbidden(*args, **kwargs):
        pytest.fail("Diagonal dispatched to the Cython prefilter")

    result = blosc2.eye(
        *shape,
        k=k,
        chunks=chunks,
        blocks=blocks,
        jit=False,
        cparams={"codec": blosc2.Codec.LZ4, "nthreads": 2, "clevel": clevel},
    )
    column_chunks = (shape[1] + chunks[1] - 1) // chunks[1]
    diagonal = {
        i // chunks[0] * column_chunks + (i + k) // chunks[1]
        for i in range(shape[0])
        if 0 <= i + k < shape[1]
    }
    for chunk in result.iterchunks_info():
        if chunk.nchunk not in diagonal:
            assert chunk.special == blosc2.SpecialValue.ZERO
    np.testing.assert_array_equal(result[:], np.eye(*shape, k=k))


def test_blizz_constructors(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        pytest.fail("The constructor used a Python loop")

    monkeypatch.setattr(blosc2, "lazyudf", forbidden)
    options = {"chunks": (3, 4), "blocks": (2, 2), "cparams": {"codec": blosc2.Codec.BLIZZ, "filters": []}}
    path = tmp_path / "ramp.b2nd"
    a = blosc2.arange(30, shape=(5, 6), dtype="complex64", c_order=False, urlpath=path, **options)
    assert a.chunks == (3, 4)
    np.testing.assert_array_equal(blosc2.open(path)[:3, :4], np.arange(12).reshape(3, 4))
    np.testing.assert_array_equal(a[3:, 4:], np.arange(22, 26).reshape(2, 2))
    for dtype in ("float16", "S3", "M8[s]"):
        result = blosc2.eye(5, 6, 1, dtype=dtype, **options)
        np.testing.assert_array_equal(result[:], np.eye(5, 6, 1, dtype=dtype))


@pytest.mark.skipif(blosc2.IS_WASM, reason="Native prefilter scheduling is unavailable on WASM")
@pytest.mark.parametrize("contiguous", [False, True])
def test_eye_selected_chunks_persistent(tmp_path, contiguous):
    path = tmp_path / "eye.b2nd"
    result = blosc2.eye(
        23,
        17,
        k=-3,
        chunks=(7, 9),
        blocks=(4, 5),
        urlpath=path,
        contiguous=contiguous,
        jit=False,
    )
    expected = np.eye(23, 17, k=-3)
    np.testing.assert_array_equal(result[:], expected)
    del result
    np.testing.assert_array_equal(blosc2.open(path)[:], expected)


@pytest.mark.parametrize(("start", "step", "dtype"), [(2**53 + 7, -3, "i8"), (2**63 + 7, 3, "u8")])
def test_exact_integer_arange(start, step, dtype):
    actual = blosc2.arange(start, start + 11 * step, step, dtype=dtype, chunks=(7,), blocks=(4,))
    np.testing.assert_array_equal(actual[:], np.array([start + i * step for i in range(11)], dtype=dtype))
