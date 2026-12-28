"""Measure compute-migration warm latency budgets independently."""

import json
import random
import statistics
import subprocess
import sys
import tempfile
import time
from functools import partial
from pathlib import Path


def complex_cases():
    import numpy as np

    import blosc2

    for size in (32, 262144):
        for dtype in (np.complex64, np.complex128):
            values = np.resize(np.array([1j, -1j, 1, -1], dtype=dtype), size)
            source = blosc2.asarray(values, chunks=(min(size, 8192),), blocks=(min(size, 1024),))
            for layout, data in (("resident", values), ("compressed", source)):
                expr = blosc2.lazyexpr("x", {"x": data})
                for method, ref in (
                    ("mean", np.mean),
                    ("cumulative_sum", np.cumsum),
                    ("cumulative_prod", np.cumprod),
                ):
                    call = getattr(expr, method)
                    yield f"{method}_{dtype.__name__}_{layout}_{size}", call, ref(values)
                    if method != "mean" and dtype is np.complex64:
                        yield (
                            f"{method}_complex64_to_complex128_{layout}_{size}",
                            partial(call, dtype=np.complex128),
                            ref(values, dtype=np.complex128),
                        )


def migration_cases():
    import numpy as np

    import blosc2

    values = np.resize(np.array([1j, -1j, 1, -1], dtype="complex128"), 65536)
    x = blosc2.asarray(values, chunks=(4096,), blocks=(1024,))
    expr = blosc2.lazyexpr("x", {"x": x})
    mask = np.arange(values.size) % 3 != 0
    yield (
        "narrowed_sum",
        partial(expr.cumulative_sum, dtype="complex64"),
        np.cumsum(values, dtype="complex64"),
    )
    yield (
        "narrowed_product",
        partial(expr.cumulative_prod, dtype="complex64"),
        np.cumprod(values, dtype="complex64"),
    )
    yield (
        "narrowed_masked_mean",
        partial(expr.mean, where=mask, dtype="complex64"),
        np.mean(values, where=mask, dtype="complex64"),
    )
    numbers = np.arange(32768, dtype="int32")
    data = blosc2.asarray(numbers)
    other = blosc2.asarray(numbers % 3)
    query = data[(data > 200) & (other < 2)]
    yield (
        "two_input_selection",
        partial(query.compute, _use_index=False),
        numbers[(numbers > 200) & (numbers % 3 < 2)],
    )
    keys = np.resize(np.array(["beta", "alpha", "", "alpha", "gamma"], dtype="U5"), 16384)
    records = np.empty(len(keys), dtype=[("key", "U5")])
    records["key"] = keys
    stored = blosc2.asarray(records)
    yield "text_argsort", partial(blosc2.argsort, stored, order="key"), np.argsort(keys, kind="stable")
    ramp = blosc2.arange(32768, lazy=True, jit=False)
    yield "lazy_ramp", partial(ramp.compute, chunks=(4096,), blocks=(512,)), numbers


def new_kernel_cases():
    import numpy as np

    import blosc2

    for size in (32, 262144):
        floats = np.resize([300.0, -300.0, np.nan, 1.0], size)
        complex_values = np.resize([0.75j, -0.75j, 0.25 + 0.5j, -0.25 - 0.5j], size)
        mapped = np.exp(complex_values)
        for layout in ("resident", "compressed"):
            x, z = floats, complex_values
            if layout == "compressed":
                grid = {"chunks": (min(size, 8192),), "blocks": (min(size, 1024),)}
                x, z = blosc2.asarray(x, **grid), blosc2.asarray(z, **grid)
            mean = blosc2.lazyexpr("x", {"x": x})
            exponential = blosc2.lazyexpr("exp(z)", {"z": z})
            yield f"saturating_mean_{layout}_{size}", partial(mean.mean, dtype="int8"), 0.0
            yield f"exponential_mean_{layout}_{size}", exponential.mean, mapped.mean()
            yield f"exponential_scan_{layout}_{size}", exponential.cumulative_sum, mapped.cumsum()


def array_specialized_cases():
    import numpy as np

    import blosc2
    from blosc2.dsl_kernel import SourceKernel
    from blosc2.menudet_kernel import prepare_menudet_kernel

    rng = np.random.default_rng(42)
    values = rng.integers(0, 100, (128, 257), dtype=np.int16)
    source = blosc2.asarray(values, chunks=(31, 57), blocks=(7, 13))
    right = values[:, ::-1]
    expr = blosc2.lazyexpr("x + y", {"x": source, "y": right})
    item = (slice(3, None, 2), slice(50, None, -3))
    yield "mixed_slice", partial(expr.__getitem__, item), (values + right)[item]
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "positions.b2nd"

        def sort_rows():
            path.unlink(missing_ok=True)
            return source.argsort(urlpath=path)

        yield "last_axis_argsort", sort_rows, np.argsort(values, kind="stable")
    yield "float16_eye", partial(blosc2.eye, 513, 641, -7, "float16"), np.eye(513, 641, -7, "float16")

    left = rng.integers(0, 100, (128, 135), dtype=np.int8)
    right = rng.integers(0, 100, (135, 117), dtype=np.int8)
    a = blosc2.asarray(left, chunks=(45, 37))
    b = blosc2.asarray(right, chunks=(49, 51))
    yield "integer_matmul", partial(blosc2.matmul, a, b, chunks=(64, 64)), left @ right

    size, chunk = 131072, 4096
    children = np.random.SeedSequence(11).spawn(1)[0].spawn(size // chunk)
    expected = np.concatenate([np.random.default_rng(child).random(chunk) for child in children])
    yield "seeded_random", lambda: blosc2.random.default_rng(11).random(size, chunks=(chunk,)), expected

    keys = rng.integers(0, 200, 200_003, dtype=np.uint16)
    with tempfile.TemporaryDirectory() as directory:
        stored = blosc2.asarray(keys, chunks=(4096,), blocks=(1024,), urlpath=Path(directory) / "keys.b2nd")
        yield "group_size", lambda: blosc2.group_reduce(stored)[1], np.bincount(keys)

    author = SourceKernel.from_source("def f(x):\n    return x + x\n")
    kernel = prepare_menudet_kernel(author, {"x": "int16"}, "int16", jit=False)
    lazy = kernel.lazy({"x": source})
    yield "borrowed_map", partial(lazy.__getitem__, slice(None)), values + values


def selected_specialized_cases():
    import numpy as np

    import blosc2

    blosc2.set_nthreads(8)
    for name, run, expected in array_specialized_cases():
        if name in {"last_axis_argsort", "group_size"}:
            yield name, run, expected
    values = np.arange(128 * 257, dtype=np.int16).reshape(128, 257)
    source = blosc2.asarray(values, chunks=(31, 57), blocks=(7, 13))
    right = values[:, ::-1]
    expr = source + right
    item = (slice(3, None, 2), slice(250, None, -3))
    mapped = (values + right)[item]
    yield "wide_mixed_slice", partial(expr.__getitem__, item), mapped
    # The checkpoint's compatibility reducer returns zeros for the wide reverse slice.
    mean_item = (slice(3, None, 2), slice(50, None, -3))
    yield (
        "selected_mean",
        partial(expr.mean, item=mean_item, axis=1),
        (values + right)[mean_item].mean(axis=1),
    )
    cases = (
        ("uniform", (-3.0, 7.0), {}, 1_048_583),
        ("integers", (0, 100), {"dtype": np.int32}, 1_048_583),
        ("integers", (0, 100), {"dtype": np.int64}, 1_048_583),
        ("normal", (-1.5, 2.3), {}, 1_048_583),
        ("standard_normal", (), {"dtype": np.float32}, 1_048_583),
        ("standard_normal", (), {"dtype": np.float32}, 4_194_311),
    )
    for method, args, options, size in cases:
        dtype = np.dtype(options.get("dtype", "float64"))
        chunk = 1024**2 // dtype.itemsize
        children = np.random.SeedSequence(11).spawn(1)[0].spawn((size + chunk - 1) // chunk)
        expected = np.concatenate(
            [
                getattr(np.random.default_rng(child), method)(
                    *args, size=min(chunk, size - i * chunk), **options
                )
                for i, child in enumerate(children)
            ]
        )

        def draw(method=method, args=args, options=options, chunk=chunk, dtype=dtype, size=size):
            return getattr(blosc2.random.default_rng(11), method)(
                *args,
                shape=size,
                chunks=(chunk,),
                blocks=(32768 // dtype.itemsize,),
                cparams={"nthreads": 8},
                **options,
            )

        suffix = "_large" if size > 1_048_583 else ""
        yield f"{method}_{dtype.name}{suffix}", draw, expected


def reader_contract_cases():
    import numpy as np

    import blosc2

    values = np.arange(64 * 65, dtype=np.float64).reshape(64, 65)
    source = blosc2.asarray(values, chunks=(16, 17), blocks=(7, 5))
    expr = blosc2.lazyexpr("x", {"x": source})
    mask = values % 3 != 0
    item = (slice(1, 63, 2), slice(15, None, -2))
    out = np.empty(62)[::2]
    yield (
        "masked_selected_mean",
        partial(expr.mean, item=item, axis=1, where=mask, out=out),
        values[item].mean(axis=1, where=mask[item]),
    )
    moment_item = (slice(1, 63, 2), slice(1, 16, 2))
    for operation in ("var", "std"):
        yield (
            f"selected_{operation}_out",
            partial(getattr(expr, operation), item=moment_item, axis=1, ddof=1, out=out),
            getattr(np, operation)(values[moment_item], axis=1, ddof=1),
        )


def grouped_numeric_cases():
    import numpy as np

    import blosc2

    blosc2.set_nthreads(8)
    rng = np.random.default_rng(42)
    keys = rng.integers(0, 200, 200_003, dtype=np.uint16)
    values = rng.integers(-20, 21, len(keys)).astype(np.float64)
    values[::17] = np.nan
    finite = ~np.isnan(values)
    sums = np.bincount(keys[finite], weights=values[finite], minlength=200)
    counts = np.bincount(keys[finite], minlength=200)
    with tempfile.TemporaryDirectory() as directory:
        stored_keys = blosc2.asarray(
            keys, chunks=(4096,), blocks=(1024,), urlpath=Path(directory) / "keys.b2nd"
        )
        stored_values = blosc2.asarray(values, chunks=(8191,), blocks=(1023,))
        for operation, expected in (("sum", sums), ("mean", sums / counts)):

            def run(operation=operation):
                return blosc2.group_reduce(stored_keys, stored_values, op=operation)[1]

            yield f"group_{operation}", run, expected


def multidimensional_random_cases():
    import numpy as np

    import blosc2

    blosc2.set_nthreads(8)
    shape, chunks, blocks = (1024, 1027), (128, 131), (16, 33)
    cases = (
        ("random", (), {"dtype": np.float32}),
        ("random", (), {"dtype": np.float64}),
        ("uniform", (-3.0, 7.0), {}),
        ("integers", (0, 100), {"dtype": np.int64}),
        ("normal", (-1.5, 2.3), {}),
        ("standard_normal", (), {"dtype": np.float32}),
    )
    grid = tuple((size + chunk - 1) // chunk for size, chunk in zip(shape, chunks, strict=True))
    for method, args, options in cases:
        dtype = np.dtype(options.get("dtype", "float64"))
        expected = np.empty(shape, dtype=dtype)
        children = np.random.SeedSequence(11).spawn(1)[0].spawn(np.prod(grid))
        for coords, child in zip(np.ndindex(grid), children, strict=True):
            item = tuple(
                slice(c * chunk, min((c + 1) * chunk, size))
                for c, chunk, size in zip(coords, chunks, shape, strict=True)
            )
            expected[item] = getattr(np.random.default_rng(child), method)(
                *args, size=tuple(s.stop - s.start for s in item), **options
            )

        def draw(method=method, args=args, options=options):
            return getattr(blosc2.random.default_rng(11), method)(
                *args,
                shape=shape,
                chunks=chunks,
                blocks=blocks,
                cparams={"nthreads": 8, "clevel": 0 if method == "random" else 1},
                **options,
            )

        yield f"{method}_{dtype.name}_2d", draw, expected


def aligned_random_cases():
    """Compare the experimental aligned-block prefilter with ordinary chunk generation."""
    import numpy as np

    import blosc2

    blosc2.set_nthreads(8)
    layouts = (
        ("wide", (2048, 4096), (256, 1024), (8, 1024), 0),
        ("square", (2048, 4096), (256, 1024), (64, 128), 0),
        ("large_chunk", (2048, 4096), (1024, 1024), (64, 128), 0),
        ("one_chunk", (1024, 1024), (1024, 1024), (64, 128), 0),
        ("lz4", (2048, 4096), (256, 1024), (8, 1024), 1),
    )
    for dtype in (np.float32, np.float64):
        # Odd row offsets exercise the cached high half of float32 PCG64 words.
        shape, chunks = (18, 30), (9, 15)
        children = np.random.SeedSequence(11).spawn(1)[0].spawn(4)
        expected = np.empty(shape, dtype=dtype)
        for (row, col), child in zip(np.ndindex(2, 2), children, strict=True):
            expected[row * 9 : (row + 1) * 9, col * 15 : (col + 1) * 15] = np.random.default_rng(
                child
            ).random(chunks, dtype=dtype)
        for workers in (1, 8):
            for level in (0, 1):
                actual = blosc2.random.default_rng(11).random(
                    shape,
                    dtype=dtype,
                    chunks=chunks,
                    blocks=(3, 5),
                    cparams={"nthreads": workers, "clevel": level, "codec": blosc2.Codec.LZ4},
                )
                np.testing.assert_array_equal(actual[:], expected)
        for name, shape, chunks, blocks, level in layouts:
            grid = tuple(s // c for s, c in zip(shape, chunks, strict=True))
            children = np.random.SeedSequence(11).spawn(1)[0].spawn(np.prod(grid))
            expected = np.empty(shape, dtype=dtype)
            for coords, child in zip(np.ndindex(grid), children, strict=True):
                item = tuple(slice(i * c, (i + 1) * c) for i, c in zip(coords, chunks, strict=True))
                expected[item] = np.random.default_rng(child).random(chunks, dtype=dtype)

            def draw(shape=shape, chunks=chunks, blocks=blocks, level=level, dtype=dtype):
                return blosc2.random.default_rng(11).random(
                    shape,
                    dtype=dtype,
                    chunks=chunks,
                    blocks=blocks,
                    cparams={
                        "nthreads": 8,
                        "clevel": level,
                        "codec": blosc2.Codec.LZ4,
                        "filters": [blosc2.Filter.NOFILTER] * 5 + [blosc2.Filter.SHUFFLE],
                    },
                )

            yield f"{name}_{np.dtype(dtype).name}", draw, expected


def nd_random_prefilter_cases():
    """N-D and padded uniform draws against the current chunk-parallel writer."""
    import numpy as np

    import blosc2

    blosc2.set_nthreads(8)
    layouts = (
        ("aligned_2d", (2048, 4096), (256, 1024), (8, 1024)),
        ("padded_2d", (2049, 4099), (256, 1024), (31, 257)),
        ("aligned_3d", (64, 256, 512), (8, 128, 256), (2, 16, 256)),
        ("padded_3d", (65, 257, 513), (8, 128, 256), (3, 17, 129)),
        ("aligned_4d", (8, 32, 64, 256), (2, 16, 32, 128), (1, 4, 8, 128)),
        ("padded_4d", (9, 33, 65, 257), (2, 16, 32, 128), (1, 5, 7, 65)),
    )
    for dtype in (np.float32, np.float64):
        for name, shape, chunks, blocks in layouts:
            grid = tuple(1 + (s - 1) // c for s, c in zip(shape, chunks, strict=True))
            children = np.random.SeedSequence(11).spawn(1)[0].spawn(np.prod(grid))
            expected = np.empty(shape, dtype=dtype)
            for coords, child in zip(np.ndindex(grid), children, strict=True):
                item = tuple(
                    slice(i * c, min((i + 1) * c, s)) for i, c, s in zip(coords, chunks, shape, strict=True)
                )
                extent = tuple(s.stop - s.start for s in item)
                expected[item] = np.random.default_rng(child).random(extent, dtype=dtype)

            def draw(shape=shape, chunks=chunks, blocks=blocks, dtype=dtype):
                return blosc2.random.default_rng(11).random(
                    shape,
                    dtype=dtype,
                    chunks=chunks,
                    blocks=blocks,
                    cparams={"nthreads": 8, "clevel": 0},
                )

            yield f"{name}_{np.dtype(dtype).name}", draw, expected


def cutover_cases():
    """Public cases beyond the original selection, scan and real GEMM guards."""
    import numpy as np

    import blosc2

    rng = np.random.default_rng(42)
    x = rng.normal(size=(512, 513))
    a = blosc2.asarray(x, chunks=(61, 127), blocks=(11, 64))
    scale = np.arange(513, dtype=np.float64)[::-1]
    expr = blosc2.lazyexpr("x * scale + 1", {"x": a, "scale": scale})
    item = (slice(3, None, 2), slice(3, 500, 7))
    yield "strided_broadcast", partial(expr.__getitem__, item), (x * scale + 1)[item]
    mask = x >= 0
    for op in ("min", "max"):
        yield (
            f"masked_{op}",
            partial(getattr(a, op), where=mask, initial=0.25),
            getattr(x, op)(where=mask, initial=0.25),
        )
    yield "permutation", partial(blosc2.permute_dims, a, (1, 0)), x.T
    yield "diagonal", partial(blosc2.diagonal, a), np.diagonal(x)

    w = rng.normal(size=(91, 131)) + 1j * rng.normal(size=(91, 131))
    matrix = blosc2.asarray(w, chunks=(17, 47), blocks=(8, 24))
    rhs = x[:131, :83]
    yield "mixed_matmul", partial(blosc2.matmul, matrix, rhs), w @ rhs
    yield "conjugate_vecdot", partial(blosc2.vecdot, matrix, w), (w.conj() * w).sum(axis=-1)
    cube = x.reshape(32, 16, 513)
    tensor = blosc2.asarray(cube, chunks=(8, 7, 137))
    weights = rng.normal(size=(16, 5, 32))
    axes = ([1, 0], [0, 2])
    yield (
        "multi_axis_dot",
        partial(blosc2.tensordot, tensor, weights, axes=axes),
        np.tensordot(cube, weights, axes=axes),
    )
    labels = rng.choice(["east", "west", "north", "south"], size=32768)
    sample = x.ravel()[: len(labels)]
    keys, values = blosc2.asarray(labels), blosc2.asarray(sample)
    expected = [sample[labels == k].mean() for k in np.unique(labels)]
    yield "text_groups", lambda: blosc2.group_reduce(keys, values, op="mean", sort=True)[1], expected

    size, chunk = 131072, 4096
    streams = np.random.SeedSequence(11).spawn(1)[0].spawn(size // chunk)
    expected = np.concatenate([np.random.default_rng(s).poisson(1.75, chunk) for s in streams])
    yield (
        "poisson",
        lambda: blosc2.random.default_rng(11).poisson(1.75, shape=size, chunks=(chunk,)),
        expected,
    )


def reduction_cases():
    """Keep vectorized moments and integer reduction fast paths under the same guard."""
    import numpy as np

    import blosc2

    n = 1_000_003
    data = np.arange(n, dtype="int32")
    other = np.arange(1, n + 1, dtype="uint32")
    real = np.linspace(-1, 1, n)
    original = blosc2.nthreads
    try:
        for workers in sorted({1, min(12, blosc2.ncores)}):
            blosc2.set_nthreads(workers)
            for name, x, y, ops in (
                ("mixed", data, other, ("sum", "min", "max", "var")),
                ("real", real, real, ("mean", "std")),
            ):
                inputs = {"x": x, "y": y}
                if workers > 1:
                    inputs = {
                        k: blosc2.asarray(v, chunks=(335611,), blocks=(18141,)) for k, v in inputs.items()
                    }
                expr = blosc2.lazyexpr("x + y", inputs)
                expected = x + y
                for op in ops:
                    yield f"{name}_{op}_{workers}t", getattr(expr, op), getattr(expected, op)()
    finally:
        blosc2.set_nthreads(original)


def historical_reduction_cases(*, moments):
    """Recheck the resident integer paths that motivated the compute migration."""
    import numpy as np

    import blosc2

    original = blosc2.nthreads
    try:
        workers = min(12, blosc2.ncores)
        blosc2.set_nthreads(workers)
        n = 8_000_000
        x = np.arange(n, dtype="int32")
        for dtype in ("int32", "uint32"):
            y = np.arange(1, n + 1, dtype=dtype)
            expr = blosc2.lazyexpr("x + y", {"x": x, "y": y})
            reference = x + y
            for operation in ("var", "std") if moments else ("min", "max"):
                yield f"{dtype}_{operation}_8m", getattr(expr, operation), getattr(reference, operation)()
        if moments:
            return
        del x, y, expr, reference
        n = 100_000_000
        expr = blosc2.lazyexpr(
            "x + y", {"x": np.arange(n, dtype="int32"), "y": np.arange(1, n + 1, dtype="uint32")}
        )
        for threads in sorted({1, workers}):
            blosc2.set_nthreads(threads)
            yield f"mixed_sum_100m_{threads}t", expr.sum, n * n
    finally:
        blosc2.set_nthreads(original)


def sample(complex_only=False):
    import numpy as np

    import blosc2

    if complex_only:
        return measure(complex_cases())
    rng = np.random.default_rng(42)
    x = np.arange(1024**2, dtype=np.int32).reshape(1024, 1024)
    mask = x % 3 != 0
    expr = blosc2.lazyexpr("x", {"x": blosc2.asarray(x)})
    records = np.rec.fromarrays(
        [rng.integers(0, 200, 100000, dtype=np.int32), rng.random(100000)], names=["i", "x"]
    )
    source = blosc2.asarray(records)
    values = rng.random(100_000)
    selected = blosc2.asarray(values)
    cases = (
        (
            "masked_mean",
            lambda: expr.mean(axis=1, dtype="i2", where=mask),
            np.sum(x, axis=1, dtype="i2", where=mask) / mask.sum(axis=1),
        ),
        (
            "structured_argsort",
            lambda: blosc2.argsort(source, order="i"),
            np.argsort(records, order="i", kind="stable"),
        ),
        ("short_strided_map", lambda: (selected + 2)[::3], (values + 2)[::3]),
    )
    return measure(cases)


def measure(cases, rtol=None):
    import numpy as np

    import blosc2

    timings = {}
    for name, run, expected in cases:
        result = run()
        actual = result[:] if isinstance(result, blosc2.NDArray) else result
        if rtol is None:
            np.testing.assert_array_equal(actual, expected)
        else:
            np.testing.assert_allclose(actual, expected, rtol=rtol, atol=1e-14)
        start = time.perf_counter_ns()
        run()
        batch = max(1, min(64, 10_000_000 // max(1, time.perf_counter_ns() - start)))
        samples = []
        for _ in range(9):
            start = time.perf_counter_ns()
            for _ in range(batch):
                result = run()
            samples.append((time.perf_counter_ns() - start) / batch)
        timings[name] = statistics.median(samples)
    return timings


def compare(environments, output, options=()):
    rng = random.Random(582)
    blocks = []
    first_arms = ["baseline", "candidate"] * 16
    rng.shuffle(first_arms)
    for first in first_arms:
        block = {}
        second = "candidate" if first == "baseline" else "baseline"
        for arm in (first, second):
            block[arm] = json.loads(
                subprocess.check_output([environments[arm], __file__, "--sample", *options])
            )
        blocks.append(block)
    results = {}
    for name in blocks[0]["baseline"]:
        ratios = [row["candidate"][name] / row["baseline"][name] for row in blocks]
        upper = sorted(statistics.median(rng.choices(ratios, k=len(ratios))) for _ in range(4000))[3800]
        baseline = statistics.median(row["baseline"][name] for row in blocks)
        deltas = [row["candidate"][name] - row["baseline"][name] for row in blocks]
        delta = sorted(statistics.median(rng.choices(deltas, k=len(deltas))) for _ in range(4000))[3800]
        results[name] = {
            "baseline_ns": baseline,
            "candidate_ns": statistics.median(row["candidate"][name] for row in blocks),
            "median_ratio": statistics.median(ratios),
            "upper_95": upper,
            "within_5_percent": upper <= 1.05,
            "upper_95_delta_ns": delta,
            "within_budget": delta <= 25000 if baseline < 1000000 else upper <= 1.05,
        }
    output.write_text(json.dumps({"blocks_ns": blocks, "cases": results}, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    if sys.argv[1:] == ["--sample", "--new-kernels"]:
        import numpy as np

        with np.errstate(invalid="ignore"):
            print(json.dumps(measure(new_kernel_cases(), rtol=1e-12)))
    elif sys.argv[1:] == ["--sample", "--reductions"]:
        print(json.dumps(measure(reduction_cases(), rtol=1e-12)))
    elif sys.argv[1:] in (["--sample", "--integer-throughput"], ["--sample", "--integer-moments"]):
        moments = sys.argv[-1] == "--integer-moments"
        print(
            json.dumps(measure(historical_reduction_cases(moments=moments), rtol=1e-12 if moments else None))
        )
    elif sys.argv[1:] == ["--sample", "--cutover"]:
        print(json.dumps(measure(cutover_cases(), rtol=1e-10)))
    elif sys.argv[1:] == ["--sample", "--array-specialized"]:
        print(json.dumps(measure(array_specialized_cases())))
    elif sys.argv[1:] == ["--sample", "--selected-specialized"]:
        print(json.dumps(measure(selected_specialized_cases())))
    elif sys.argv[1:] == ["--sample", "--ordering-groups"]:
        cases = (
            case for case in selected_specialized_cases() if case[0] in {"last_axis_argsort", "group_size"}
        )
        print(json.dumps(measure(cases)))
    elif sys.argv[1:] == ["--sample", "--selection-only"]:
        print(json.dumps(measure(case for case in migration_cases() if case[0] == "two_input_selection")))
    elif sys.argv[1:] == ["--sample", "--reader-contracts"]:
        print(json.dumps(measure(reader_contract_cases(), rtol=1e-12)))
    elif sys.argv[1:] == ["--sample", "--selected-moments"]:
        cases = (case for case in reader_contract_cases() if case[0] != "masked_selected_mean")
        print(json.dumps(measure(cases, rtol=1e-12)))
    elif sys.argv[1:] == ["--sample", "--grouped-numeric"]:
        print(json.dumps(measure(grouped_numeric_cases())))
    elif sys.argv[1:] == ["--sample", "--multidimensional-random"]:
        print(json.dumps(measure(multidimensional_random_cases())))
    elif sys.argv[1:] == ["--sample", "--aligned-random"]:
        print(json.dumps(measure(aligned_random_cases())))
    elif sys.argv[1:] == ["--sample", "--prefilter-2d-regressions"]:
        cases = (case for case in aligned_random_cases() if case[0] in {"wide_float64", "one_chunk_float64"})
        print(json.dumps(measure(cases)))
    elif sys.argv[1:] == ["--sample", "--nd-random-prefilter"]:
        print(json.dumps(measure(nd_random_prefilter_cases())))
    elif sys.argv[1:2] == ["--sample"]:
        print(
            json.dumps(
                measure(migration_cases())
                if "--migration" in sys.argv[2:]
                else sample("--complex" in sys.argv[2:])
            )
        )
    else:
        compare(json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]), sys.argv[3:])
