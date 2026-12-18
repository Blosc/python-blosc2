#######################################################################
# Copyright (c) 2019-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#######################################################################

from dataclasses import asdict, fields

import numpy as np
import pytest

import blosc2
from conftest import expected_nthreads


@pytest.mark.parametrize(
    ("urlpath", "contiguous", "mode", "mmap_mode"),
    [
        (None, None, "w", None),
        (None, False, "a", None),
        (None, None, "r", None),
        (None, True, "a", None),
        ("b2frame", None, "r", None),
        ("b2frame", False, "a", None),
        ("b2frame", True, "w", None),
        ("b2frame", True, "r", "r"),
        ("b2frame", None, "w", "w+"),
    ],
)
def test_storage_values(contiguous, urlpath, mode, mmap_mode):
    storage = blosc2.Storage(contiguous=contiguous, urlpath=urlpath, mode=mode, mmap_mode=mmap_mode)
    if contiguous is None:
        if urlpath is not None:
            assert storage.contiguous
        else:
            assert not storage.contiguous
    else:
        assert storage.contiguous == contiguous

    assert storage.urlpath == urlpath
    assert storage.mode == mode
    assert storage.mmap_mode == mmap_mode


def test_storage_defaults():
    storage = blosc2.Storage()
    assert storage.contiguous is False
    assert storage.urlpath is None
    assert storage.mode == "a"
    assert storage.mmap_mode is None
    assert storage.initial_mapping_size is None
    assert storage.meta is None


@pytest.mark.parametrize(
    ("urlpath", "contiguous"),
    [
        (None, False),
        (None, True),
        ("b2frame", False),
        ("b2frame", True),
    ],
)
def test_raises_storage(contiguous, urlpath):
    storage = blosc2.Storage(contiguous=contiguous, urlpath=urlpath)
    blosc2.remove_urlpath(urlpath)

    for field in fields(blosc2.Storage):
        with pytest.raises(AttributeError):
            _ = blosc2.SChunk(storage=storage, **{str(field.name): {}})
        with pytest.raises(TypeError):
            _ = blosc2.SChunk(**{str(field.name): {}}, **asdict(storage))

        with pytest.raises(AttributeError):
            _ = blosc2.empty((30, 30), storage=storage, **{str(field.name): {}})
        with pytest.raises(TypeError):
            _ = blosc2.empty((30, 30), **{str(field.name): {}}, **asdict(storage))


@pytest.mark.parametrize(
    "cparams",
    [
        blosc2.CParams(
            codec=blosc2.Codec.LZ4, second_codec=blosc2.Codec.BLOSCLZ, filters=[blosc2.Filter.BITSHUFFLE]
        ),
        {"typesize": 4, "filters": [blosc2.Filter.TRUNC_PREC, blosc2.Filter.DELTA], "filters_meta": [0, 0]},
        blosc2.CParams(
            nthreads=5, filters=[blosc2.Filter.BITSHUFFLE, blosc2.Filter.BYTEDELTA], filters_meta=[0] * 3
        ),
        {
            "codec": blosc2.Codec.LZ4HC,
            "second_codec": 1,
            "typesize": 4,
            "filters": [blosc2.Filter.BYTEDELTA],
        },
    ],
)
def test_cparams_values(cparams):
    schunk = blosc2.SChunk(cparams=cparams)
    cparams_dataclass = cparams if isinstance(cparams, blosc2.CParams) else blosc2.CParams(**cparams)
    for field in fields(cparams_dataclass):
        if field.name in ["filters", "filters_meta"]:
            assert getattr(schunk.cparams, field.name)[
                : len(getattr(cparams_dataclass, field.name))
            ] == getattr(cparams_dataclass, field.name)
        else:
            expected = getattr(cparams_dataclass, field.name)
            if field.name == "nthreads":
                expected = expected_nthreads(expected)
            assert getattr(schunk.cparams, field.name) == expected

    array = blosc2.empty((30, 30), np.int32, cparams=cparams)
    for field in fields(cparams_dataclass):
        if field.name in ["filters", "filters_meta"]:
            assert getattr(array.schunk.cparams, field.name)[
                : len(getattr(cparams_dataclass, field.name))
            ] == getattr(cparams_dataclass, field.name)
        elif field.name == "typesize":
            assert getattr(array.schunk.cparams, field.name) == array.dtype.itemsize
        elif field.name != "blocksize":
            expected = getattr(cparams_dataclass, field.name)
            if field.name == "nthreads":
                expected = expected_nthreads(expected)
            assert getattr(array.schunk.cparams, field.name) == expected

    blosc2.set_nthreads(10)
    schunk = blosc2.SChunk(cparams=cparams)
    cparams_dataclass = cparams if isinstance(cparams, blosc2.CParams) else blosc2.CParams(**cparams)
    assert schunk.cparams.nthreads == expected_nthreads(cparams_dataclass.nthreads)

    array = blosc2.empty((30, 30), np.int32, cparams=cparams)
    assert array.schunk.cparams.nthreads == expected_nthreads(cparams_dataclass.nthreads)


def test_cparams_defaults():
    cparams = blosc2.CParams()
    assert cparams.codec == blosc2.Codec.ZSTD
    assert cparams.second_codec is None
    assert cparams.codec_meta == 0
    assert cparams.splitmode == blosc2.SplitMode.AUTO_SPLIT
    assert cparams.clevel == 1
    assert cparams.typesize == 8
    assert cparams.nthreads == blosc2.nthreads
    assert cparams.filters == [blosc2.Filter.NOFILTER] * 5 + [blosc2.Filter.SHUFFLE]
    assert cparams.filters_meta == [0] * 6
    assert not cparams.use_dict
    assert cparams.blocksize == 0
    assert cparams.tuner == blosc2.Tuner.STUNE

    blosc2.set_nthreads(1)
    cparams = blosc2.CParams()
    assert cparams.nthreads == blosc2.nthreads


def test_blizz_defaults(tmp_path):
    codec = blosc2.Codec.BLIZZ
    assert codec.value == 6
    if codec not in blosc2.compressor_list():
        pytest.skip("requires a C-Blosc2 build with Blizz")
    assert blosc2.clib_info(codec)[0] == b"Blizz"
    data = b"Blizz" * 200
    assert blosc2.decompress(blosc2.compress(data, codec=codec)) == data
    with pytest.raises(ValueError, match="Cannot compress"):
        blosc2.compress(data, codec=codec, filter=blosc2.Filter.BITSHUFFLE)
    params = blosc2.CParams(codec=6)
    assert params.filters == [blosc2.Filter.NOFILTER] * 6
    assert params.splitmode is blosc2.SplitMode.NEVER_SPLIT
    data = np.arange(1024, dtype=np.int32)
    for value in (6, codec):
        chunk = blosc2.compress2(data, codec=value)
        assert blosc2.get_clib(chunk) == "Blizz"
        assert blosc2.decompress2(chunk) == data.tobytes()

    path = tmp_path / "blizz.b2nd"
    a = blosc2.arange(data.size, dtype=data.dtype, cparams={"codec": codec}, urlpath=path)
    assert a.cparams.filters == params.filters
    assert a.cparams.splitmode is params.splitmode
    del a
    reopened = blosc2.open(path)
    assert reopened.cparams.codec is codec
    np.testing.assert_array_equal(reopened[:], data)

    # A Blizz destination must use buffered writes instead of a compression prefilter.
    src = blosc2.asarray(data, chunks=(512,), blocks=(128,))
    result = (src + 1).compute(cparams={"codec": codec})
    assert result.cparams.codec is codec
    np.testing.assert_array_equal(result[:], data + 1)


def test_second_codec_chunks(tmp_path):
    # Repeat noisy BF16 weights out of phase with Blizz's midpoint probe.
    words = np.random.default_rng(42).integers(0, 65536, 96, dtype="<u2")
    bits = np.resize((words & 0x83FF) | 0x3C00, 16384).astype("<u2")
    params = {
        "codec": blosc2.Codec.BLIZZ,
        "typesize": 2,
        "filters": [],
        "splitmode": blosc2.SplitMode.NEVER_SPLIT,
    }
    raw = bits.tobytes()
    chunk = blosc2.compress2(raw, second_codec=blosc2.Codec.BLOSCLZ.value, **params)
    assert chunk[30] & 0x1C == 0x04
    assert blosc2.decompress2(chunk) == raw

    path = tmp_path / "secondary.b2frame"
    schunk = blosc2.SChunk(chunksize=len(raw), urlpath=path, cparams=blosc2.CParams(**params))
    schunk.append_data(raw)
    schunk.cparams = blosc2.CParams(**params, second_codec=blosc2.Codec.LZ4HC)
    assert schunk.cparams.second_codec is blosc2.Codec.LZ4HC
    schunk.append_data(raw)
    with pytest.raises(ValueError, match="second codec"):
        schunk.cparams = blosc2.CParams(**params, second_codec=blosc2.Codec.BLIZZ)
    assert schunk.cparams.second_codec is blosc2.Codec.LZ4HC
    schunk.append_data(raw)
    schunk.cparams = blosc2.CParams(**params, second_codec=None)
    schunk.append_data(raw)
    del schunk
    reopened = blosc2.open(path)
    assert [reopened.get_chunk(i)[30] & 0x1C for i in range(4)] == [0, 0x08, 0x08, 0]
    assert all(reopened.decompress_chunk(i) == raw for i in range(4))


def test_storage_uses_default_clevel():
    assert blosc2.cparams_dflts["clevel"] == 1
    assert blosc2.SChunk().cparams.clevel == 1
    assert blosc2.zeros((10, 10)).cparams.clevel == 1


def test_raises_cparams():
    cparams = blosc2.CParams(codec=blosc2.Codec.LZ4, clevel=6, typesize=4)
    for field in fields(blosc2.CParams):
        with pytest.raises(ValueError):
            _ = blosc2.SChunk(cparams=cparams, **{str(field.name): {}})
        with pytest.raises(AttributeError):
            _ = blosc2.compress2(b"12345678" * 1000, cparams=cparams, **{str(field.name): {}})
        with pytest.raises(KeyError):
            _ = blosc2.empty((10, 10), cparams=cparams, **{str(field.name): {}})


@pytest.mark.parametrize(
    "dparams",
    [
        (blosc2.DParams()),
        (blosc2.DParams(nthreads=2)),
        ({}),
        ({"nthreads": 2}),
    ],
)
def test_dparams_values(dparams):
    schunk = blosc2.SChunk(dparams=dparams)
    dparams_dataclass = dparams if isinstance(dparams, blosc2.DParams) else blosc2.DParams(**dparams)
    array = blosc2.empty((30, 30), dparams=dparams)
    for field in fields(dparams_dataclass):
        expected = getattr(dparams_dataclass, field.name)
        if field.name == "nthreads":
            expected = expected_nthreads(expected)
        assert getattr(schunk.dparams, field.name) == expected
        assert getattr(array.schunk.dparams, field.name) == expected

    blosc2.set_nthreads(3)
    schunk = blosc2.SChunk(dparams=dparams)
    dparams_dataclass = dparams if isinstance(dparams, blosc2.DParams) else blosc2.DParams(**dparams)
    array = blosc2.empty((30, 30), dparams=dparams)
    assert schunk.dparams.nthreads == expected_nthreads(dparams_dataclass.nthreads)
    assert array.schunk.dparams.nthreads == expected_nthreads(dparams_dataclass.nthreads)


def test_dparams_defaults():
    dparams = blosc2.DParams()
    assert dparams.nthreads == blosc2.nthreads

    blosc2.set_nthreads(1)
    dparams = blosc2.DParams()
    assert dparams.nthreads == blosc2.nthreads


def test_raises_dparams():
    dparams = blosc2.DParams()
    for field in fields(blosc2.DParams):
        with pytest.raises(ValueError):
            _ = blosc2.SChunk(dparams=dparams, **{str(field.name): {}})
        with pytest.raises(AttributeError):
            _ = blosc2.decompress2(b"12345678" * 1000, dparams=dparams, **{str(field.name): {}})
