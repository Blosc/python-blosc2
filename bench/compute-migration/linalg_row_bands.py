"""Warm row-band GEMV/GEMM timings. Run separately against each installed revision.

The public Blosc2 call consumes two stored arrays and creates a compressed output.
The NumPy reference starts from those same arrays and compresses the result on each call.
Set the process BLAS thread limits before starting Python, as in linalg_numpy.py.
"""

import argparse
import json
import statistics
import time

import numpy as np
from linalg_views import blas_threads

import blosc2


def numpy_matmul(left, right, **options):
    return blosc2.asarray(left[()] @ right[()], **options)


def measure(call, left, right, options, repeat):
    result = call(left, right, **options)
    times = []
    for _ in range(repeat):
        start = time.perf_counter_ns()
        result = call(left, right, **options)
        times.append((time.perf_counter_ns() - start) / 1e6)
    return statistics.median(times), result


def store(x, level, threads, contiguous):
    chunks = (256, x.shape[1]) if x.ndim == 2 else x.shape
    blocks = (32, x.shape[1]) if x.ndim == 2 else (256,)
    return blosc2.asarray(
        x,
        chunks=chunks,
        blocks=blocks,
        contiguous=contiguous,
        cparams={"codec": blosc2.Codec.LZ4, "clevel": level, "nthreads": threads},
    )


def sample(threads, level, repeat, operations):
    blosc2.set_nthreads(threads)
    rng = np.random.default_rng(42)
    rows = []
    with blas_threads(threads):
        for op in operations:
            shape = (4096, 2048) if op == "gemv" else (1024, 1024)
            for dtype in (np.float32, np.float64):
                a = rng.standard_normal(shape).astype(dtype)
                b = rng.standard_normal((shape[1],) if op == "gemv" else shape).astype(dtype)
                expected = a @ b
                for contiguous in (False, True):
                    left = store(a, level, threads, contiguous)
                    right = store(b, level, threads, contiguous)
                    output = {
                        "chunks": (256,) if op == "gemv" else (256, 256),
                        "blocks": (64,) if op == "gemv" else (64, 64),
                        "cparams": {"codec": blosc2.Codec.LZ4, "clevel": 1, "nthreads": threads},
                    }
                    ms, result = measure(blosc2.matmul, left, right, output, repeat)
                    reference, decoded = measure(numpy_matmul, left, right, output, repeat)
                    for actual in (result, decoded):
                        np.testing.assert_allclose(
                            actual[:],
                            expected,
                            rtol=3e-4 if dtype == np.float32 else 3e-12,
                            atol=3e-3 if dtype == np.float32 else 3e-11,
                        )
                    rows.append(
                        {
                            "op": op,
                            "dtype": dtype.__name__,
                            "contiguous": contiguous,
                            "clevel": level,
                            "threads": threads,
                            "ms": ms,
                            "numpy_ms": reference,
                            "report": result._native_execution_report,
                        }
                    )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--clevel", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=9)
    parser.add_argument("--operations", nargs="+", choices=("gemv", "gemm"), default=("gemv", "gemm"))
    args = parser.parse_args()
    print(json.dumps(sample(args.threads, args.clevel, args.repeat, args.operations)))
