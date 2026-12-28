#######################################################################
# Copyright (c) 2019-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#######################################################################
"""Chunk-parallel NumPy-quality random generators producing :class:`blosc2.NDArray`.

Each chunk gets its own independent stream spawned from a root
:class:`numpy.random.SeedSequence`. C-Blosc2 assigns the streams and generates
the samples. Results are reproducible on the same build for a given seed,
call order, shape and chunk grid, regardless of worker count. Transcendental
functions and covariance factorization can differ across numerical libraries.
"""

from __future__ import annotations

import operator
from functools import lru_cache
from typing import Any

import numpy as np

import blosc2

_INITIAL_DEFAULT_CLEVEL = blosc2.cparams_dflts["clevel"]


def _materialize(x) -> np.ndarray:
    return x[:] if isinstance(x, blosc2.NDArray) else np.asarray(x)


@lru_cache(maxsize=1)
def _numpy_uniform_uses_fma():
    values = np.random.default_rng(42).random(32)
    expected = np.random.default_rng(42).uniform(-3.0, 7.0, 32)
    return not np.array_equal(expected, -3.0 + 10.0 * values)


def _seed_words(root):
    def pack(seq):
        for value in seq:
            value = int(value)
            yield value & 0xFFFFFFFF
            while value > 0xFFFFFFFF:
                value >>= 32
                yield value & 0xFFFFFFFF

    entropy = root.entropy
    words = list(pack([entropy] if isinstance(entropy, int | np.integer) else entropy))
    if root.spawn_key:
        words.extend([0] * (root.pool_size - len(words)))
        words.extend(pack(root.spawn_key))
    return np.asarray(words, dtype=np.uint32)


def _scalar(value):
    # The previous size=1 parameter check accepted scalars and singleton vectors.
    if np.ndim(value) == 0:
        return value
    if np.shape(value) != (1,):
        raise ValueError("Distribution parameters must be scalars or singleton vectors")
    return value[0]


def _axis(axis, ndim):
    axis = operator.index(axis)
    if not -ndim <= axis < ndim:
        raise np.exceptions.AxisError(axis, ndim=ndim)
    return axis % ndim


_INT64_DRAWS = {
    "binomial",
    "geometric",
    "hypergeometric",
    "logseries",
    "negative_binomial",
    "poisson",
    "zipf",
    "multinomial",
    "multivariate_hypergeometric",
}


def _integer_range(args, dtype, endpoint):
    if dtype.kind not in "biu":
        raise TypeError("integers requires a Boolean or integer dtype")
    low, high = map(_scalar, args)
    low, high = (0, int(low)) if high is None else (int(low), int(high))
    high -= not endpoint
    limits = (0, 1) if dtype.kind == "b" else (np.iinfo(dtype).min, np.iinfo(dtype).max)
    if low > high or low < limits[0] or high > limits[1]:
        raise ValueError(f"Invalid bounds for {dtype}")
    return (low % (1 << (8 * dtype.itemsize)), high - low)


def _vector_parameters(method, args, shape, dtype, b2_kwargs):
    weights = data = None
    count = 0
    if method == "multivariate_hypergeometric":
        data = np.require(args[0], dtype=np.int64, requirements=["C", "A"])
        if data.ndim != 1:
            raise ValueError("colors must be a one-dimensional array")
        k, count = len(data), operator.index(args[1])
    else:
        weights = np.require(
            args[1 if method == "multinomial" else 0], dtype=np.float64, requirements=["C", "A"]
        )
        k = len(weights)
        if method == "multinomial":
            count = int(_scalar(args[0]))
        elif method == "multivariate_normal":
            data = np.require(args[1], dtype=np.float64, requirements=["C", "A"])
            if data.shape != (k, k):
                raise ValueError("cov must be square with the same length as mean")
    shape = ((shape,) if isinstance(shape, int | np.integer) else tuple(shape)) + (k,)
    chunks = b2_kwargs.get("chunks")
    if chunks is None:
        chunks, _ = blosc2.compute_chunks_blocks(shape, dtype=dtype)
        b2_kwargs["chunks"] = chunks[:-1] + (k,)
    elif not len(chunks) or chunks[-1] != k:
        raise ValueError(f"chunks[-1] must equal the trailing vector length {k}")
    return shape, k, weights, data, count


class Generator:
    """Chunk-parallel counterpart of :class:`numpy.random.Generator`.

    Create via :func:`default_rng`. Each method call draws a full
    :class:`~blosc2.NDArray` using one independent stream per chunk.
    """

    def __init__(self, seed=None):
        self._root = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
        self._words = _seed_words(self._root)

    def _fill(self, method, args, kwargs, shape, **b2_kwargs):
        if shape is None:
            raise TypeError("shape is required")
        dtype = np.dtype(kwargs.get("dtype", np.int64 if method in _INT64_DRAWS else np.float64))
        params = [0.0, 1.0, 0.0]
        counts = [0, 0, 0]
        bounds = (0, 0)
        weights = data = None
        k = 0
        if method == "integers":
            bounds = _integer_range(args, dtype, kwargs["endpoint"])
        elif method == "choice":
            if np.ndim(args[0]):
                data = np.require(_materialize(args[0]), requirements=["C", "A"])
                dtype, k = data.dtype, len(data)
            else:
                k = operator.index(args[0])
                dtype = np.dtype("int64")
            if k <= 0:
                raise ValueError("a must be positive or nonempty")
            if kwargs["p"] is not None:
                weights = np.require(kwargs["p"], dtype=np.float64, requirements=["C", "A"])
        elif method in ("dirichlet", "multinomial", "multivariate_normal", "multivariate_hypergeometric"):
            shape, k, weights, data, counts[0] = _vector_parameters(method, args, shape, dtype, b2_kwargs)
        elif method == "hypergeometric":
            counts = [int(_scalar(a)) for a in args]
        elif method == "binomial":
            counts[0], params[1] = int(_scalar(args[0])), float(_scalar(args[1]))
        else:
            params[: len(args)] = [float(_scalar(a)) for a in args]
            if method == "uniform":
                params[1] -= params[0]
                if not np.isfinite(params[1]):
                    raise OverflowError("high - low range exceeds valid bounds")
        return blosc2.blosc2_ext._random_generate(
            self._root,
            self._words,
            method,
            shape,
            dtype,
            params,
            counts,
            bounds,
            k,
            weights,
            data,
            _numpy_uniform_uses_fma(),
            b2_kwargs,
        )

    def random(self, shape, dtype=np.float64, **kwargs: Any) -> blosc2.NDArray:
        """Draw uniform floats in [0, 1). Mirrors :meth:`numpy.random.Generator.random`.

        Compression defaults to ``clevel=0``. Set ``cparams={"clevel": 1}`` to
        compress the samples. Explicit storage settings and a changed global
        compression level take precedence.
        """
        storage = kwargs.get("storage")
        options = kwargs
        if isinstance(storage, dict) and "cparams" in storage:
            options = storage.copy()
            kwargs["storage"] = options
        if blosc2.cparams_dflts["clevel"] == _INITIAL_DEFAULT_CLEVEL:
            cparams = options.get("cparams")
            if cparams is None or isinstance(cparams, dict):
                options["cparams"] = {"clevel": 0, **(cparams or {})}
        return self._fill("random", (), {"dtype": dtype}, shape, **kwargs)

    def integers(
        self, low, high=None, *, shape, dtype=np.int64, endpoint: bool = False, **kwargs: Any
    ) -> blosc2.NDArray:
        """Draw random integers. Mirrors :meth:`numpy.random.Generator.integers`."""
        return self._fill("integers", (low, high), {"dtype": dtype, "endpoint": endpoint}, shape, **kwargs)

    def normal(self, loc=0.0, scale=1.0, *, shape, **kwargs: Any) -> blosc2.NDArray:
        """Draw samples from a normal distribution. Mirrors :meth:`numpy.random.Generator.normal`."""
        return self._fill("normal", (loc, scale), {}, shape, **kwargs)

    def uniform(self, low=0.0, high=1.0, *, shape, **kwargs: Any) -> blosc2.NDArray:
        """Draw samples from a uniform distribution. Mirrors :meth:`numpy.random.Generator.uniform`."""
        return self._fill("uniform", (low, high), {}, shape, **kwargs)

    def beta(self, a, b, *, shape, **kwargs: Any) -> blosc2.NDArray:
        """Draw samples from a beta distribution. Mirrors :meth:`numpy.random.Generator.beta`."""
        return self._fill("beta", (a, b), {}, shape, **kwargs)

    def binomial(self, n, p, *, shape, **kwargs: Any) -> blosc2.NDArray:
        """Draw samples from a binomial distribution. Mirrors :meth:`numpy.random.Generator.binomial`."""
        return self._fill("binomial", (n, p), {}, shape, **kwargs)

    def chisquare(self, df, *, shape, **kwargs: Any) -> blosc2.NDArray:
        """Draw samples from a chi-square distribution. Mirrors :meth:`numpy.random.Generator.chisquare`."""
        return self._fill("chisquare", (df,), {}, shape, **kwargs)

    def exponential(self, scale=1.0, *, shape, **kwargs: Any) -> blosc2.NDArray:
        """Draw samples from an exponential distribution. Mirrors :meth:`numpy.random.Generator.exponential`."""
        return self._fill("exponential", (scale,), {}, shape, **kwargs)

    def f(self, dfnum, dfden, *, shape, **kwargs: Any) -> blosc2.NDArray:
        """Draw samples from an F distribution. Mirrors :meth:`numpy.random.Generator.f`."""
        return self._fill("f", (dfnum, dfden), {}, shape, **kwargs)

    def gamma(self, shape_param, /, scale=1.0, *, shape, **kwargs: Any) -> blosc2.NDArray:
        """Draw samples from a gamma distribution. Mirrors :meth:`numpy.random.Generator.gamma`.

        ``shape_param`` is numpy's ``shape`` (the gamma distribution's shape parameter,
        usually called *k*); renamed here, and made positional-only, to avoid colliding
        with the array-shape ``shape`` keyword.
        """
        return self._fill("gamma", (shape_param, scale), {}, shape, **kwargs)

    def geometric(self, p, *, shape, **kwargs: Any) -> blosc2.NDArray:
        """Draw samples from a geometric distribution. Mirrors :meth:`numpy.random.Generator.geometric`."""
        return self._fill("geometric", (p,), {}, shape, **kwargs)

    def gumbel(self, loc=0.0, scale=1.0, *, shape, **kwargs: Any) -> blosc2.NDArray:
        """Draw samples from a Gumbel distribution. Mirrors :meth:`numpy.random.Generator.gumbel`."""
        return self._fill("gumbel", (loc, scale), {}, shape, **kwargs)

    def hypergeometric(self, ngood, nbad, nsample, *, shape, **kwargs: Any) -> blosc2.NDArray:
        """Draw samples from a hypergeometric distribution. Mirrors :meth:`numpy.random.Generator.hypergeometric`."""
        return self._fill("hypergeometric", (ngood, nbad, nsample), {}, shape, **kwargs)

    def laplace(self, loc=0.0, scale=1.0, *, shape, **kwargs: Any) -> blosc2.NDArray:
        """Draw samples from a Laplace distribution. Mirrors :meth:`numpy.random.Generator.laplace`."""
        return self._fill("laplace", (loc, scale), {}, shape, **kwargs)

    def logistic(self, loc=0.0, scale=1.0, *, shape, **kwargs: Any) -> blosc2.NDArray:
        """Draw samples from a logistic distribution. Mirrors :meth:`numpy.random.Generator.logistic`."""
        return self._fill("logistic", (loc, scale), {}, shape, **kwargs)

    def lognormal(self, mean=0.0, sigma=1.0, *, shape, **kwargs: Any) -> blosc2.NDArray:
        """Draw samples from a log-normal distribution. Mirrors :meth:`numpy.random.Generator.lognormal`."""
        return self._fill("lognormal", (mean, sigma), {}, shape, **kwargs)

    def logseries(self, p, *, shape, **kwargs: Any) -> blosc2.NDArray:
        """Draw samples from a logarithmic series distribution. Mirrors :meth:`numpy.random.Generator.logseries`."""
        return self._fill("logseries", (p,), {}, shape, **kwargs)

    def negative_binomial(self, n, p, *, shape, **kwargs: Any) -> blosc2.NDArray:
        """Draw samples from a negative binomial distribution. Mirrors :meth:`numpy.random.Generator.negative_binomial`."""
        return self._fill("negative_binomial", (n, p), {}, shape, **kwargs)

    def noncentral_chisquare(self, df, nonc, *, shape, **kwargs: Any) -> blosc2.NDArray:
        """Draw samples from a noncentral chi-square distribution. Mirrors :meth:`numpy.random.Generator.noncentral_chisquare`."""
        return self._fill("noncentral_chisquare", (df, nonc), {}, shape, **kwargs)

    def noncentral_f(self, dfnum, dfden, nonc, *, shape, **kwargs: Any) -> blosc2.NDArray:
        """Draw samples from a noncentral F distribution. Mirrors :meth:`numpy.random.Generator.noncentral_f`."""
        return self._fill("noncentral_f", (dfnum, dfden, nonc), {}, shape, **kwargs)

    def pareto(self, a, *, shape, **kwargs: Any) -> blosc2.NDArray:
        """Draw samples from a Pareto distribution. Mirrors :meth:`numpy.random.Generator.pareto`."""
        return self._fill("pareto", (a,), {}, shape, **kwargs)

    def poisson(self, lam=1.0, *, shape, **kwargs: Any) -> blosc2.NDArray:
        """Draw samples from a Poisson distribution. Mirrors :meth:`numpy.random.Generator.poisson`."""
        return self._fill("poisson", (lam,), {}, shape, **kwargs)

    def power(self, a, *, shape, **kwargs: Any) -> blosc2.NDArray:
        """Draw samples from a power distribution. Mirrors :meth:`numpy.random.Generator.power`."""
        return self._fill("power", (a,), {}, shape, **kwargs)

    def rayleigh(self, scale=1.0, *, shape, **kwargs: Any) -> blosc2.NDArray:
        """Draw samples from a Rayleigh distribution. Mirrors :meth:`numpy.random.Generator.rayleigh`."""
        return self._fill("rayleigh", (scale,), {}, shape, **kwargs)

    def standard_cauchy(self, *, shape, **kwargs: Any) -> blosc2.NDArray:
        """Draw samples from a standard Cauchy distribution. Mirrors :meth:`numpy.random.Generator.standard_cauchy`."""
        return self._fill("standard_cauchy", (), {}, shape, **kwargs)

    def standard_exponential(
        self, *, shape, dtype=np.float64, method="zig", **kwargs: Any
    ) -> blosc2.NDArray:
        """Draw samples from a standard exponential distribution.

        Mirrors :meth:`numpy.random.Generator.standard_exponential`.
        """
        name = "standard_exponential" if method == "zig" else "standard_exponential_inv"
        return self._fill(name, (), {"dtype": dtype}, shape, **kwargs)

    def standard_gamma(self, shape_param, /, *, shape, dtype=np.float64, **kwargs: Any) -> blosc2.NDArray:
        """Draw samples from a standard gamma distribution.

        Mirrors :meth:`numpy.random.Generator.standard_gamma`; see :meth:`gamma` for why the
        distribution's ``shape`` parameter is renamed ``shape_param`` here.
        """
        return self._fill("standard_gamma", (shape_param,), {"dtype": dtype}, shape, **kwargs)

    def standard_normal(self, *, shape, dtype=np.float64, **kwargs: Any) -> blosc2.NDArray:
        """Draw samples from a standard normal distribution.

        Mirrors :meth:`numpy.random.Generator.standard_normal`.
        """
        return self._fill("standard_normal", (), {"dtype": dtype}, shape, **kwargs)

    def standard_t(self, df, *, shape, **kwargs: Any) -> blosc2.NDArray:
        """Draw samples from a standard Student's t distribution. Mirrors :meth:`numpy.random.Generator.standard_t`."""
        return self._fill("standard_t", (df,), {}, shape, **kwargs)

    def triangular(self, left, mode, right, *, shape, **kwargs: Any) -> blosc2.NDArray:
        """Draw samples from a triangular distribution. Mirrors :meth:`numpy.random.Generator.triangular`."""
        return self._fill("triangular", (left, mode, right), {}, shape, **kwargs)

    def vonmises(self, mu, kappa, *, shape, **kwargs: Any) -> blosc2.NDArray:
        """Draw samples from a von Mises distribution. Mirrors :meth:`numpy.random.Generator.vonmises`."""
        return self._fill("vonmises", (mu, kappa), {}, shape, **kwargs)

    def wald(self, mean, scale, *, shape, **kwargs: Any) -> blosc2.NDArray:
        """Draw samples from a Wald distribution. Mirrors :meth:`numpy.random.Generator.wald`."""
        return self._fill("wald", (mean, scale), {}, shape, **kwargs)

    def weibull(self, a, *, shape, **kwargs: Any) -> blosc2.NDArray:
        """Draw samples from a Weibull distribution. Mirrors :meth:`numpy.random.Generator.weibull`."""
        return self._fill("weibull", (a,), {}, shape, **kwargs)

    def zipf(self, a, *, shape, **kwargs: Any) -> blosc2.NDArray:
        """Draw samples from a Zipf distribution. Mirrors :meth:`numpy.random.Generator.zipf`."""
        return self._fill("zipf", (a,), {}, shape, **kwargs)

    def choice(self, a, *, shape, p=None, replace: bool = True, **kwargs: Any) -> blosc2.NDArray:
        """Draw samples from ``a`` with replacement. Mirrors :meth:`numpy.random.Generator.choice`.

        Only ``replace=True`` (numpy's default) and 1-D or scalar-int ``a`` are
        supported: sampling without replacement, or along an axis of a multi-dimensional
        ``a``, needs whole-array coordination across chunks that this module doesn't do.
        """
        if not replace:
            raise NotImplementedError(
                "blosc2.random.Generator.choice only supports replace=True: sampling "
                "without replacement needs whole-array coordination across chunks"
            )
        if np.ndim(a) > 1:
            raise NotImplementedError("blosc2.random.Generator.choice only supports 1-D or scalar `a`")
        return self._fill("choice", (a,), {"p": p, "replace": True}, shape, **kwargs)

    def dirichlet(self, alpha, *, shape, **kwargs: Any) -> blosc2.NDArray:
        """Draw samples from a Dirichlet distribution. Mirrors :meth:`numpy.random.Generator.dirichlet`.

        Output shape is ``shape + (len(alpha),)``; the
        trailing dimension holds one full draw and is never split across chunks.
        """
        return self._fill("dirichlet", (alpha,), {}, shape, **kwargs)

    def multinomial(self, n, pvals, *, shape, **kwargs: Any) -> blosc2.NDArray:
        """Draw samples from a multinomial distribution. Mirrors :meth:`numpy.random.Generator.multinomial`.

        Output shape is ``shape + (len(pvals),)``; see :meth:`dirichlet` for the
        trailing-dimension note.
        """
        return self._fill("multinomial", (n, pvals), {}, shape, **kwargs)

    def multivariate_hypergeometric(self, colors, nsample, *, shape, **kwargs: Any) -> blosc2.NDArray:
        """Draw samples from a multivariate hypergeometric distribution.

        Mirrors :meth:`numpy.random.Generator.multivariate_hypergeometric`. Output shape is
        ``shape + (len(colors),)``; see :meth:`dirichlet` for the trailing-dimension note.
        """
        return self._fill("multivariate_hypergeometric", (colors, nsample), {}, shape, **kwargs)

    def multivariate_normal(self, mean, cov, *, shape, **kwargs: Any) -> blosc2.NDArray:
        """Draw samples from a multivariate normal distribution.

        Mirrors :meth:`numpy.random.Generator.multivariate_normal`. Output shape is
        ``shape + (len(mean),)``; see :meth:`dirichlet` for the trailing-dimension note.
        """
        return self._fill("multivariate_normal", (mean, cov), {}, shape, **kwargs)

    def _permute(self, x, axis, independent, kwargs):
        from .lazyexpr import check_reopened_output

        if not independent and isinstance(x, int | np.integer):
            source, shape, dtype = None, (max(0, int(x)),), np.dtype("int64")
        else:
            source = x if isinstance(x, blosc2.NDArray) else np.asarray(x)
            shape, dtype = source.shape, source.dtype
            check_reopened_output({"source": source}, None, kwargs.get("urlpath"))
        axis = -1 if independent and axis is None else _axis(axis, len(shape))
        result = blosc2.empty(shape, dtype=dtype, **kwargs)
        return blosc2.blosc2_ext._random_permute(self._root, self._words, source, result, axis, independent)

    def permutation(self, x, *, axis: int = 0, **kwargs: Any) -> blosc2.NDArray:
        """Return a shuffled copy of ``x`` (or of ``arange(x)`` if ``x`` is an int).

        Mirrors :meth:`numpy.random.Generator.permutation`.

        Unlike the rest of this module, permuting is inherently sequential: it loads
        ``x`` fully into memory and shuffles it single-threaded, rather than generating
        chunks independently in parallel.
        """
        return self._permute(x, axis, False, kwargs)

    def permuted(self, x, *, axis: int | None = None, **kwargs: Any) -> blosc2.NDArray:
        """Return a copy of ``x`` with elements permuted along ``axis`` (flattened if ``None``).

        Mirrors :meth:`numpy.random.Generator.permuted`. See :meth:`permutation` for the
        single-threaded, full-materialization caveat.
        """
        return self._permute(x, axis, True, kwargs)

    def shuffle(self, x: blosc2.NDArray, *, axis: int = 0) -> None:
        """Shuffle ``x`` in place along ``axis``. Mirrors :meth:`numpy.random.Generator.shuffle`.

        ``x`` must be a :class:`~blosc2.NDArray`: its full contents are read into memory,
        shuffled single-threaded (see :meth:`permutation`), and written back. Returns
        ``None``, matching numpy.
        """
        if not isinstance(x, blosc2.NDArray):
            raise TypeError("blosc2.random.Generator.shuffle requires a blosc2.NDArray to shuffle in place")
        blosc2.blosc2_ext._random_permute(self._root, self._words, x, x, _axis(axis, x.ndim), False)


def default_rng(seed=None) -> Generator:
    """Construct a chunk-parallel :class:`Generator`, mirroring :func:`numpy.random.default_rng`.

    Parameters
    ----------
    seed: int, array-like, SeedSequence or None
        Seed for the root :class:`numpy.random.SeedSequence`. ``None`` (default) draws
        entropy from the OS.

    Returns
    -------
    out: :class:`Generator`
    """
    return Generator(seed)
