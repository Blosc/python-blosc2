#######################################################################
# Copyright (c) 2019-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#######################################################################

import numpy as np
import pytest

import blosc2


def test_reproducible_same_seed():
    a = blosc2.random.default_rng(42).random((100, 100), chunks=(17, 17))
    b = blosc2.random.default_rng(42).random((100, 100), chunks=(17, 17))
    np.testing.assert_array_equal(a[:], b[:])


def test_successive_calls_differ():
    rng = blosc2.random.default_rng(42)
    a = rng.random((1000,))
    b = rng.random((1000,))
    assert not np.array_equal(a[:], b[:])


def test_different_seeds_differ():
    a = blosc2.random.default_rng(1).random((1000,))
    b = blosc2.random.default_rng(2).random((1000,))
    assert not np.array_equal(a[:], b[:])


def test_seed_none_works():
    a = blosc2.random.default_rng(None).random((10,))
    assert a.shape == (10,)


@pytest.mark.parametrize("nthreads", [1, 2])
def test_random_distribution_sanity(nthreads, monkeypatch):
    monkeypatch.setattr(blosc2, "nthreads", nthreads)
    a = blosc2.random.default_rng(0).random((200, 200), chunks=(31, 31))[:]
    assert a.dtype == np.float64
    assert a.min() >= 0.0
    assert a.max() < 1.0
    assert abs(a.mean() - 0.5) < 0.05


def test_normal_distribution_sanity():
    a = blosc2.random.default_rng(0).normal(loc=5.0, scale=2.0, shape=(500, 500))[:]
    assert abs(a.mean() - 5.0) < 0.1
    assert abs(a.std() - 2.0) < 0.1


def test_normal_scalar_objects_retain_numpy_conversion():
    from decimal import Decimal

    seed = np.random.SeedSequence(42).spawn(1)[0].spawn(1)[0]
    expected = np.random.default_rng(seed).normal(Decimal("1.5"), Decimal("2.3"), 20)
    result = blosc2.random.default_rng(42).normal(Decimal("1.5"), Decimal("2.3"), shape=20, chunks=(20,))
    np.testing.assert_array_equal(result[:], expected)


def test_integers_bounds_dtype_endpoint():
    a = blosc2.random.default_rng(0).integers(
        0, 10, shape=(1000,), dtype=np.int32, endpoint=True, chunks=(100,)
    )[:]
    assert a.dtype == np.int32
    assert a.min() >= 0
    assert a.max() <= 10


def test_uniform_bounds():
    a = blosc2.random.default_rng(0).uniform(-3.0, 3.0, shape=(1000,))[:]
    assert a.min() >= -3.0
    assert a.max() < 3.0


def test_blosc2_kwargs_passthrough(tmp_path):
    urlpath = tmp_path / "r.b2nd"
    a = blosc2.random.default_rng(0).random(
        (100, 100), chunks=(20, 20), cparams={"clevel": 5}, urlpath=str(urlpath)
    )
    assert a.chunks == (20, 20)
    assert a.schunk.cparams.clevel == 5
    assert urlpath.exists()
    b = blosc2.open(str(urlpath))
    np.testing.assert_array_equal(a[:], b[:])


@pytest.mark.parametrize("use_storage", [False, True])
def test_random_default_compression_level(use_storage):
    cparams = {"nthreads": 1 if blosc2.IS_WASM else 4}
    options = {"cparams": cparams}
    kwargs = {"storage": options} if use_storage else options
    result = blosc2.random.default_rng(42).random(10003, chunks=(4097,), **kwargs)
    compressed = blosc2.random.default_rng(42).random(10003, chunks=(4097,), cparams={"clevel": 5})
    assert result.cparams.clevel == 0
    assert compressed.cparams.clevel == 5
    assert "clevel" not in cparams
    assert options == {"cparams": cparams}
    np.testing.assert_array_equal(result[:], compressed[:])


@pytest.mark.parametrize("use_storage", [False, True])
def test_random_complete_compression_settings(use_storage):
    cparams = blosc2.CParams(clevel=3)
    kwargs = {"storage": {"cparams": cparams}} if use_storage else {"cparams": cparams}
    result = blosc2.random.default_rng(0).random(100, **kwargs)
    assert result.cparams.clevel == cparams.clevel == 3


def test_random_global_compression_level(monkeypatch):
    monkeypatch.setitem(blosc2.cparams_dflts, "clevel", 4)
    rng = blosc2.random.default_rng(0)
    assert rng.random(100).cparams.clevel == 4
    assert rng.random(100, cparams={"clevel": 2}).cparams.clevel == 2
    assert rng.normal(shape=100).cparams.clevel == 4


def test_random_storage_compression_defaults():
    rng = blosc2.random.default_rng(42)
    assert rng.random(100, storage=blosc2.Storage()).cparams.clevel == 0
    assert rng.random(100, storage={}, cparams={"clevel": 3}).cparams.clevel == 3


def test_nd_shape():
    a = blosc2.random.default_rng(0).random((4, 5, 6), chunks=(2, 3, 3))
    assert a.shape == (4, 5, 6)


def test_shape_required():
    with pytest.raises(TypeError):
        blosc2.random.default_rng(0).normal()


def test_scheduling_independent_of_nthreads(monkeypatch):
    monkeypatch.setattr(blosc2, "nthreads", 1)
    serial = blosc2.random.default_rng(7).random((300, 300), chunks=(17, 23))[:]
    monkeypatch.setattr(blosc2, "nthreads", 8)
    parallel = blosc2.random.default_rng(7).random((300, 300), chunks=(17, 23))[:]
    np.testing.assert_array_equal(serial, parallel)


def _chunk_slices(a: blosc2.NDArray):
    for info in a.iterchunks_info():
        yield tuple(
            slice(c * s, min((c + 1) * s, sh))
            for c, s, sh in zip(info.coords, a.chunks, a.shape, strict=False)
        )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_native_random_matches_seeded_chunk_streams(dtype, tmp_path, monkeypatch):
    monkeypatch.setitem(blosc2.ucodecs_registry, 255, ("unrelated", None, None))
    monkeypatch.setitem(blosc2.ufilters_registry, 255, (None, None))
    monkeypatch.setattr(blosc2, "nthreads", 4)
    rng = blosc2.random.default_rng(12345)
    seeds = np.random.SeedSequence(12345)
    layouts = (
        ((7, 9), (3, 5), (2, 3), 1),
        ((7, 9), (4, 3), (2, 2), 1),
        ((120013,), (32773,), (1023,), 1),
        ((120013,), (32773,), (1023,), 0),
    )
    for call, (shape, chunks, blocks, clevel) in enumerate(layouts):
        path = tmp_path / f"random-{call}.b2nd"
        cparams = {"nthreads": 1 if blosc2.IS_WASM else 4, "clevel": clevel}
        result = rng.random(shape, dtype=dtype, chunks=chunks, blocks=blocks, cparams=cparams, urlpath=path)
        expected = np.empty(result.shape, dtype=dtype)
        child_seeds = seeds.spawn(1)[0].spawn(result.schunk.nchunks)
        for key, child in zip(_chunk_slices(result), child_seeds, strict=True):
            expected[key] = np.random.default_rng(child).random(expected[key].shape, dtype=dtype)
        np.testing.assert_array_equal(blosc2.open(path)[:], expected)


@pytest.mark.parametrize(
    ("method", "args", "options"),
    [
        ("uniform", (-3.0, 7.0), {}),
        ("integers", (-2147483648, 3), {"dtype": np.int32}),
        ("integers", (-(2**62), 2**62), {"dtype": np.int64}),
        ("integers", (0, 2**32 - 1), {"dtype": np.uint32, "endpoint": True}),
        ("integers", (0, 2**64 - 1), {"dtype": np.uint64, "endpoint": True}),
        ("normal", (-1.5, 2.3), {}),
        ("standard_normal", (), {"dtype": np.float32}),
        ("standard_normal", (), {"dtype": np.float64}),
    ],
)
def test_native_distribution_matches_numpy_chunks(method, args, options, monkeypatch, tmp_path):
    monkeypatch.setitem(blosc2.ucodecs_registry, 255, ("unrelated", None, None))
    monkeypatch.setitem(blosc2.ufilters_registry, 255, (None, None))
    monkeypatch.setattr(blosc2, "nthreads", 4)
    rng, reference = blosc2.random.default_rng(42), np.random.SeedSequence(42)
    for call in range(2):
        result = getattr(rng, method)(
            *args,
            shape=17003,
            chunks=(4097,),
            blocks=(1023,),
            cparams={"nthreads": 1 if blosc2.IS_WASM or call else 4},
            urlpath=tmp_path / f"draw-{call}.b2nd",
            **options,
        )
        children = reference.spawn(1)[0].spawn(result.schunk.nchunks)
        expected = np.concatenate(
            [
                getattr(np.random.default_rng(seed), method)(
                    *args, size=min(4097, 17003 - i * 4097), **options
                )
                for i, seed in enumerate(children)
            ]
        )
        np.testing.assert_array_equal(result[:], expected)


@pytest.mark.parametrize(
    ("method", "args", "options"),
    [
        ("random", (), {"dtype": np.float32}),
        ("random", (), {"dtype": np.float64}),
        ("uniform", (-3.0, 7.0), {}),
        ("integers", (-(2**62), 2**62), {"dtype": np.int64}),
        ("normal", (-1.5, 2.3), {}),
        ("standard_normal", (), {"dtype": np.float32}),
    ],
)
def test_native_multidimensional_streams_preserve_chunk_order(method, args, options, monkeypatch, tmp_path):
    monkeypatch.setattr(blosc2, "nthreads", 4)
    rng, reference = blosc2.random.default_rng(42), np.random.SeedSequence(42)
    layouts = [((13, 17), (5, 7), (3, 4)), ((3, 5, 11), (2, 3, 7), (1, 2, 4))]
    for call, (shape, chunks, blocks) in enumerate(layouts):
        result = getattr(rng, method)(
            *args,
            shape=shape,
            chunks=chunks,
            blocks=blocks,
            cparams={
                "nthreads": 1 if blosc2.IS_WASM or call else 4,
                "clevel": 5 if call else 0,
                "codec": blosc2.Codec.LZ4 if call else blosc2.Codec.ZSTD,
            },
            urlpath=tmp_path / f"draw-{call}.b2nd",
            **options,
        )
        children = reference.spawn(1)[0].spawn(result.schunk.nchunks)
        expected = np.empty(shape, dtype=result.dtype)
        for item, child in zip(_chunk_slices(result), children, strict=True):
            expected[item] = getattr(np.random.default_rng(child), method)(
                *args, size=tuple(s.stop - s.start for s in item), **options
            )
        np.testing.assert_array_equal(result[:], expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_native_random_nd_padding_preserves_streams(dtype, tmp_path, monkeypatch):
    rng, reference = blosc2.random.default_rng(42), np.random.SeedSequence(42)
    layouts = [
        ((7, 11), (4, 7), (3, 5)),
        ((5, 7, 9), (3, 4, 5), (2, 3, 3)),
        ((4, 6, 9, 15), (2, 3, 3, 5), (1, 1, 3, 5)),
        ((3, 5, 7, 9), (2, 3, 4, 5), (2, 2, 3, 3)),
    ]
    for call, (shape, chunks, blocks) in enumerate(layouts):
        result = rng.random(
            shape,
            dtype=dtype,
            chunks=chunks,
            blocks=blocks,
            cparams={"nthreads": 1 if blosc2.IS_WASM else 4, "clevel": 5 if call % 2 else 0},
            urlpath=tmp_path / f"nd-padding-{call}.b2nd",
        )
        children = reference.spawn(1)[0].spawn(result.schunk.nchunks)
        expected = np.empty(shape, dtype=dtype)
        for item, child in zip(_chunk_slices(result), children, strict=True):
            extent = tuple(s.stop - s.start for s in item)
            expected[item] = np.random.default_rng(child).random(extent, dtype=dtype)
        np.testing.assert_array_equal(result[:], expected)


_DIST_CASES = {
    "beta": (2.0, 5.0),
    "binomial": (10, 0.3),
    "chisquare": (3.0,),
    "exponential": (2.0,),
    "f": (5.0, 2.0),
    "gamma": (2.0, 3.0),
    "geometric": (0.3,),
    "gumbel": (0.0, 1.0),
    "hypergeometric": (10, 10, 5),
    "laplace": (0.0, 1.0),
    "logistic": (0.0, 1.0),
    "lognormal": (0.0, 1.0),
    "logseries": (0.5,),
    "negative_binomial": (5, 0.5),
    "noncentral_chisquare": (3.0, 2.0),
    "noncentral_f": (5.0, 2.0, 1.0),
    "pareto": (3.0,),
    "poisson": (4.0,),
    "power": (2.0,),
    "rayleigh": (1.0,),
    "standard_cauchy": (),
    "standard_exponential": (),
    "standard_gamma": (2.0,),
    "standard_normal": (),
    "standard_t": (5.0,),
    "triangular": (0.0, 0.5, 1.0),
    "vonmises": (0.0, 4.0),
    "wald": (1.0, 1.0),
    "weibull": (1.5,),
    "zipf": (2.0,),
}


@pytest.mark.parametrize(("method", "args"), _DIST_CASES.items(), ids=_DIST_CASES.keys())
def test_distribution_reproducible_and_finite(method, args):
    def draw():
        rng = getattr(blosc2.random.default_rng(0), method)
        return rng(*args, shape=(200,), chunks=(37,))[:]

    a, b = draw(), draw()
    np.testing.assert_array_equal(a, b)
    assert np.all(np.isfinite(a))


def test_poisson_mean_sanity():
    a = blosc2.random.default_rng(0).poisson(4.0, shape=(5000,))[:]
    assert abs(a.mean() - 4.0) < 0.2


def test_standard_normal_dtype():
    a = blosc2.random.default_rng(0).standard_normal(shape=(10,), dtype=np.float32)
    assert a.dtype == np.float32


def test_choice_int_a_bounds_and_reproducible():
    a = blosc2.random.default_rng(0).choice(5, shape=(1000,), chunks=(137,))
    b = blosc2.random.default_rng(0).choice(5, shape=(1000,), chunks=(137,))
    np.testing.assert_array_equal(a[:], b[:])
    assert a[:].min() >= 0
    assert a[:].max() < 5


def test_choice_array_a():
    a = blosc2.random.default_rng(0).choice(np.array(["x", "y", "z"]), shape=(20,))
    assert set(a[:].tolist()) <= {"x", "y", "z"}


def test_choice_replace_false_not_implemented():
    with pytest.raises(NotImplementedError):
        blosc2.random.default_rng(0).choice(5, shape=(10,), replace=False)


def test_choice_2d_a_not_implemented():
    with pytest.raises(NotImplementedError):
        blosc2.random.default_rng(0).choice(np.zeros((3, 3)), shape=(10,))


_VECTOR_DIST_CASES = {
    "dirichlet": (([1.0, 2.0, 3.0],), 3),
    "multinomial": ((10, [0.2, 0.3, 0.5]), 3),
    "multivariate_hypergeometric": (([3, 4, 5], 6), 3),
    "multivariate_normal": (([0.0, 0.0], [[1.0, 0.0], [0.0, 1.0]]), 2),
}


@pytest.mark.parametrize(
    ("method", "args", "k"),
    [(m, a, k) for m, (a, k) in _VECTOR_DIST_CASES.items()],
    ids=_VECTOR_DIST_CASES.keys(),
)
def test_vector_dist_reproducible_and_finite(method, args, k):
    def draw():
        rng = getattr(blosc2.random.default_rng(0), method)
        return rng(*args, shape=(40,))

    a = draw()
    assert a.shape == (40, k)
    assert a.chunks[-1] == k
    b = draw()
    np.testing.assert_array_equal(a[:], b[:])
    assert np.all(np.isfinite(a[:]))


def test_dirichlet_sums_to_one():
    a = blosc2.random.default_rng(0).dirichlet([1.0, 2.0, 3.0], shape=(50,), chunks=(7, 3))[:]
    np.testing.assert_allclose(a.sum(axis=-1), 1.0)


def test_vector_dist_chunks_mismatch_raises():
    with pytest.raises(ValueError):
        blosc2.random.default_rng(0).dirichlet([1.0, 2.0, 3.0], shape=(50,), chunks=(7, 2))


def test_vector_dist_scalar_leading_shape():
    a = blosc2.random.default_rng(0).dirichlet([1.0, 2.0, 3.0], shape=())
    assert a.shape == (3,)


def test_vector_dist_numpy_integer_shape():
    a = blosc2.random.default_rng(0).dirichlet([1.0, 2.0, 3.0], shape=np.int64(5))
    assert a.shape == (5, 3)


def test_permutation_int_is_valid_and_stable():
    a = blosc2.random.default_rng(0).permutation(10)
    b = blosc2.random.default_rng(0).permutation(10)
    np.testing.assert_array_equal(a[:], b[:])
    assert sorted(a[:].tolist()) == list(range(10))


def test_permutation_successive_calls_differ():
    rng = blosc2.random.default_rng(0)
    a = rng.permutation(1000)
    b = rng.permutation(1000)
    assert not np.array_equal(a[:], b[:])


def test_permutation_array_axis():
    arr = blosc2.arange(12).reshape((3, 4))
    p = blosc2.random.default_rng(1).permutation(arr, axis=1)
    assert p.shape == (3, 4)
    for row_before, row_after in zip(arr[:], p[:], strict=True):
        assert sorted(row_after.tolist()) == sorted(row_before.tolist())


def test_permutation_kwargs_passthrough():
    p = blosc2.random.default_rng(0).permutation(1000, chunks=(100,), cparams={"clevel": 5})
    assert p.chunks == (100,)
    assert p.schunk.cparams.clevel == 5


def test_permuted_is_a_permutation():
    a = blosc2.random.default_rng(2).permuted(np.arange(10))
    assert sorted(a[:].tolist()) == list(range(10))


def test_permuted_flattens_when_axis_none():
    a = blosc2.random.default_rng(2).permuted(blosc2.arange(12).reshape((3, 4)))
    assert a.shape == (3, 4)
    assert sorted(a[:].flatten().tolist()) == list(range(12))


def test_shuffle_in_place_preserves_multiset():
    a = blosc2.arange(10)
    before = a[:].copy()
    result = blosc2.random.default_rng(3).shuffle(a)
    after = a[:]
    assert result is None
    assert sorted(before.tolist()) == sorted(after.tolist())
    assert not np.array_equal(before, after)


def test_shuffle_requires_ndarray():
    with pytest.raises(TypeError):
        blosc2.random.default_rng(3).shuffle(np.arange(5))


def test_native_random_reserves_one_call_and_no_python_draws(monkeypatch, tmp_path):
    root = np.random.SeedSequence([2**60, 7], spawn_key=(22,), pool_size=8)
    reference = np.random.SeedSequence([2**60, 7], spawn_key=(22,), pool_size=8)
    rng = blosc2.random.default_rng(root)
    children = reference.spawn(1)[0].spawn(2)
    expected = np.concatenate(
        [
            np.random.default_rng(child).integers(-100, 88, size=n, dtype=np.int8)
            for child, n in zip(children, (8, 5), strict=True)
        ]
    )
    path = tmp_path / "existing.b2nd"
    previous = blosc2.arange(9, urlpath=path)
    with pytest.raises(ValueError):
        rng.poisson(-1, shape=3, mode="w", urlpath=path)
    assert root.n_children_spawned == 0
    np.testing.assert_array_equal(blosc2.open(path)[:], previous[:])
    blosc2.random._numpy_uniform_uses_fma()
    monkeypatch.setattr(np.random, "default_rng", lambda *a, **k: pytest.fail("Used a NumPy sampler"))
    np.testing.assert_array_equal(rng.integers(-100, 88, shape=13, chunks=(8,), dtype=np.int8)[:], expected)
    assert rng.gamma(0.5, shape=()).shape == ()
    assert rng.normal([0.5], shape=(17,)).shape == (17,)
    assert rng.choice([1, 2, 3], shape=7, p=[0, 0, 1])[:].tolist() == [3] * 7
    assert rng.permutation(16).shape == (16,)
    assert root.n_children_spawned == 5


def test_multivariate_singular_covariance_and_diagnostics():
    rng = blosc2.random.default_rng(42)
    drawn = rng.multivariate_normal([0, 0], [[1, 2], [2, 4]], shape=93, chunks=(16, 2))
    np.testing.assert_allclose(drawn[:, 1], 2 * drawn[:, 0], atol=1e-12)
    with pytest.warns(RuntimeWarning, match="covariance"):
        rng.multivariate_normal([0, 0], [[1, 2], [2, 1]], shape=3)
