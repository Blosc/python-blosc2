"""Matched NumPy/C GEMM/GEMV reference; keep fixtures and raw results outside the repo."""

import argparse
import itertools
import json
import random
import resource
import shlex
import statistics
import struct
import subprocess
import sys
import time
from pathlib import Path

from linalg_views import blas_threads, fixture, thread_environment


def parameters(threads):
    import blosc2

    return {
        "cparams": {
            "codec": blosc2.Codec.LZ4,
            "clevel": 1,
            "nthreads": threads,
            "filters": [blosc2.Filter.NOFILTER] * 5 + [blosc2.Filter.SHUFFLE],
            "splitmode": blosc2.SplitMode.AUTO_SPLIT,
        },
        "dparams": {"nthreads": threads},
    }


def export(directory):
    import numpy as np

    import blosc2

    for threads, dtype, operation, profile in itertools.product(
        (1, 8),
        ("float32", "float64"),
        ("gemm", "gemv"),
        ("resident-contiguous", "resident-transposed", "compressed-contiguous"),
    ):
        rng = np.random.default_rng(42)
        shape = (1024, 1024) if operation == "gemm" else (4096, 2048)
        transposed = profile.endswith("transposed")
        a = rng.standard_normal(shape[::-1] if transposed else shape).astype(dtype)
        if transposed:
            a = a.T
        bshape = shape if operation == "gemm" else (shape[1],)
        b = rng.standard_normal(bshape).astype(dtype)
        if transposed and operation == "gemm":
            b = b.T
        with blas_threads(1):
            expected = np.matmul(a, b, order="C")
        compressed = profile.startswith("compressed")
        grid = 256 if operation == "gemm" else 512
        block = 64 if operation == "gemm" else 128
        options = parameters(threads)
        if compressed:
            a, b, expected = (
                blosc2.asarray(
                    x,
                    chunks=tuple(min(n, grid) for n in x.shape),
                    blocks=tuple(min(n, block) for n in x.shape),
                    **options,
                )
                for x in (a, b, expected)
            )
        target = Path(directory) / f"{operation}-{profile}-{dtype}-{threads}"
        target.mkdir(parents=True, exist_ok=True)
        fixture(target / "0.bin", a)
        if operation == "gemv":
            width = np.dtype(dtype).itemsize
            fixture(target / "1.bin", b, (shape[1], 1), (width, 0))
            fixture(target / "2.bin", expected, (shape[0], 1), (width, 0))
        else:
            fixture(target / "1.bin", b)
            fixture(target / "2.bin", expected)
        (target / "options.json").write_text(
            json.dumps(
                {
                    "operation": operation,
                    "profile": profile,
                    "dtype": dtype,
                    "threads": threads,
                    "shape": shape,
                    "compressed": compressed,
                }
            )
        )


def load(directory):
    import numpy as np

    metadata = json.loads((directory / "options.json").read_text())
    options = parameters(metadata["threads"]) if metadata["compressed"] else {}
    arrays = []
    for i in range(3):
        with (directory / f"{i}.bin").open("rb") as stream:
            h = struct.unpack("<90q", stream.read(720))
            body = stream.read()
        shape = tuple(v for v in h[39:56] if v)
        assert len(body) == h[3]
        assert h[0] in (4, 8)
        assert shape
        dtype = np.dtype(f"f{h[0]}")
        if h[2] >= 0:
            array = np.frombuffer(body, dtype=dtype).reshape(shape)
            if i < 2:
                import blosc2

                array = blosc2.asarray(array, chunks=h[56 : 56 + h[2]], blocks=h[73 : 73 + h[2]], **options)
            else:
                options.update(chunks=h[56 : 56 + h[2]], blocks=h[73 : 73 + h[2]])
        else:
            array = np.ndarray(
                shape,
                dtype=dtype,
                buffer=body,
                offset=h[4],
                strides=h[22 : 22 + len(shape)],
            )
        arrays.append(array)
        del body
    return arrays, options


def measure(call, expected, repeat):
    import numpy as np

    start = time.perf_counter_ns()
    result = call()
    cold = time.perf_counter_ns() - start
    actual = result if isinstance(result, np.ndarray) else result[()]
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    np.testing.assert_allclose(
        actual,
        expected,
        rtol=3e-4 if actual.itemsize == 4 else 3e-12,
        atol=3e-3 if actual.itemsize == 4 else 3e-11,
    )
    del actual
    for _ in range(2):
        result = call()
    start = time.perf_counter_ns()
    result = call()
    batch = max(1, min(32, 3_000_000 // max(1, time.perf_counter_ns() - start)))
    times = []
    for _ in range(repeat):
        start = time.perf_counter_ns()
        for _ in range(batch):
            result = call()
        times.append((time.perf_counter_ns() - start) / batch)
    return {
        "median_ms": statistics.median(times) / 1e6,
        "cold_ms": cold / 1e6,
        "peak_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "samples_ns": times,
        "report": getattr(result, "_native_execution_report", None),
    }


def sample(args):
    import numpy as np
    from threadpoolctl import threadpool_info

    rows = {}
    with blas_threads(args.threads):
        paths = [Path(args.fixture)] if args.fixture else sorted(Path(args.directory).iterdir())
        for directory in paths:
            metadata = json.loads((directory / "options.json").read_text())
            if metadata["threads"] != args.threads or (args.arm == "blosc2" and not metadata["compressed"]):
                continue
            if metadata["compressed"]:
                import blosc2

                blosc2.set_nthreads(args.threads)
            (a, b, expected), options = load(directory)
            if args.arm == "blosc2":

                def call(a=a, b=b, options=options):
                    return blosc2.matmul(a, b, **options)
            elif metadata["compressed"]:

                def call(a=a, b=b, options=options):
                    return blosc2.asarray(np.matmul(a[()], b[()], order="C"), **options)
            else:

                def call(a=a, b=b):
                    return np.matmul(a, b, order="C")

            rows[directory.name] = measure(call, expected, args.repeat)
    module = sys.modules.get("blosc2")
    print(
        json.dumps(
            {
                "cases": rows,
                "numpy": np.__version__,
                "numpy_path": np.__file__,
                "numpy_config": np.show_config(mode="dicts"),
                "blosc2": module.__file__ if module else None,
                "extension": module.blosc2_ext.__file__ if module else None,
                "providers": threadpool_info(),
            }
        )
    )


def summarize(blocks):
    rng = random.Random(582)
    results = {}
    for key in blocks[0]["numpy"]:
        results[key] = {}
        for arm in blocks[0]:
            if arm == "numpy" or key not in blocks[0][arm]:
                continue
            baseline = [b["numpy"][key]["median_ms"] for b in blocks]
            current = [b[arm][key]["median_ms"] for b in blocks]
            ratios = [c / a for a, c in zip(baseline, current, strict=True)]
            deltas = [c - a for a, c in zip(baseline, current, strict=True)]
            upper = sorted(statistics.median(rng.choices(ratios, k=len(blocks))) for _ in range(4000))[3800]
            upper_us = (
                sorted(statistics.median(rng.choices(deltas, k=len(blocks))) for _ in range(4000))[3800]
                * 1000
            )
            results[key][arm] = {
                "numpy_ms": statistics.median(baseline),
                "candidate_ms": statistics.median(current),
                "speedup": 1 / statistics.median(ratios),
                "upper_ratio": upper,
                "upper_delta_us": upper_us,
                "pass": upper_us <= 25 if statistics.median(baseline) < 1 else upper <= 1.05,
            }
    return results


def compare(args):
    rng = random.Random(582)
    arms = ("numpy", "control") if args.control else ("numpy", "blosc2", "c")
    orders = [rng.sample(arms, len(arms)) for _ in range(args.blocks // 2)]
    orders += [order[::-1] for order in orders]
    rng.shuffle(orders)
    blocks = []
    environments = {}
    fixtures = sorted(Path(args.directory).iterdir())
    command = shlex.split(args.python) + [
        str(Path(__file__).resolve()),
        "--directory",
        args.directory,
        "--sample",
        "--repeat",
        str(args.repeat),
    ]
    for order in orders:
        block = {}
        for arm in order:
            rows = {}
            for threads in (1, 8):
                environment = thread_environment(threads)
                if arm == "c":
                    if args.provider:
                        environment["B2ND_BENCH_BLAS"] = args.provider
                    paths = [
                        d
                        for d in fixtures
                        if json.loads((d / "options.json").read_text())["threads"] == threads
                    ]
                    rng.shuffle(paths)
                    for directory in paths:
                        rows[directory.name] = json.loads(
                            subprocess.check_output(
                                [
                                    args.direct_c,
                                    str(directory),
                                    str(threads),
                                    str(args.repeat),
                                ],
                                env=environment,
                            )
                        )
                else:
                    measured = json.loads(
                        subprocess.check_output(
                            command
                            + [
                                "--arm",
                                "numpy" if arm == "control" else arm,
                                "--threads",
                                str(threads),
                            ],
                            env=environment,
                        )
                    )
                    rows.update(measured["cases"])
                    environments.setdefault(arm, {})[threads] = {
                        k: v for k, v in measured.items() if k != "cases"
                    }
            block[arm] = rows
        if not args.control:
            for key, result in block["c"].items():
                threads = int(key.rsplit("-", 1)[1])
                name = environments["numpy"][threads]["numpy_config"]["Build Dependencies"]["blas"]["name"]
                expected = 2 if "accelerate" in name.lower() else 3
                assert result["backend"] == expected, f"C/NumPy BLAS mismatch: {key}, {name}, {result}"
            for key, result in block["blosc2"].items():
                expected = "accelerate" if block["c"][key]["backend"] == 2 else "cblas"
                assert result["report"]["backend"] == expected, f"Public/C BLAS mismatch: {key}"
        blocks.append(block)
        Path(args.output).write_text(json.dumps({"blocks": blocks, "environments": environments}))
        print(
            f"{'A/A' if args.control else 'NumPy/C/public'} {len(blocks)}/{args.blocks}",
            flush=True,
        )
    Path(args.output).write_text(
        json.dumps({"blocks": blocks, "cases": summarize(blocks), "environments": environments}, indent=2)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True)
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--fixture")
    parser.add_argument("--arm", choices=("numpy", "blosc2"), default="numpy")
    parser.add_argument("--threads", type=int, choices=(1, 8), default=8)
    parser.add_argument("--repeat", type=int, default=9)
    parser.add_argument("--blocks", type=int, default=32)
    parser.add_argument("--python")
    parser.add_argument("--direct-c")
    parser.add_argument("--provider")
    parser.add_argument("--output")
    args = parser.parse_args()
    assert 0 < args.repeat <= 1000
    assert args.blocks >= 2
    assert args.blocks % 2 == 0
    if args.export:
        export(args.directory)
    elif args.sample:
        sample(args)
    elif args.compare:
        assert args.python
        assert args.output
        assert args.control or args.direct_c
        compare(args)
    else:
        parser.error("choose --export, --sample or --compare")
