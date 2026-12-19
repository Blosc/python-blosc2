"""Measure stored GEMV/GEMM, vector batching, and disk layouts.

Use linalg_views.thread_environment before launch to match the BLAS allowance.
A separate process per repetition also allows paired comparisons across builds.
Keep JSON output outside the checkout.
"""

import argparse
import ctypes
import json
import os
import random
import statistics
import sys
import tempfile
import time
from functools import partial
from pathlib import Path

import numpy as np
from linalg_views import blas_threads

import blosc2


def values(rng, shape, dtype, correlated):
    if not correlated:
        return rng.standard_normal(shape).astype(dtype)
    # Model quantized measurements with correlated neighboring rows.
    coarse = rng.standard_normal(((shape[0] + 3) // 4, *shape[1:]))
    return np.repeat(np.rint(coarse * 32).astype(dtype) / 32, 4, axis=0)[: shape[0]]


def stored(x, threads, codec, level, layout="rows", path=None):
    if layout == "rows":
        chunks = (min(256, x.shape[0]), x.shape[1]) if x.ndim == 2 else x.shape
        blocks = (min(32, chunks[0]), chunks[1]) if x.ndim == 2 else (min(256, chunks[0]),)
    else:
        chunks = blocks = None
    opts = {"urlpath": str(path), "mode": "w"} if path else {}
    return blosc2.asarray(
        x,
        chunks=chunks,
        blocks=blocks,
        contiguous=path is not None,
        **opts,
        cparams={"codec": codec, "clevel": level, "nthreads": threads},
    )


def multiply(x, y, threads):
    grid = (256,) if y.ndim == 1 else (256, min(256, y.shape[1]))
    blocks = (64,) if y.ndim == 1 else (64, min(64, y.shape[1]))
    return blosc2.matmul(
        x,
        y,
        chunks=grid,
        blocks=blocks,
        cparams={"codec": blosc2.Codec.LZ4, "clevel": 1, "nthreads": threads},
    )


def check(y, expected):
    np.testing.assert_allclose(
        y[:],
        expected,
        rtol=3e-4 if y.dtype.itemsize == 4 else 3e-12,
        atol=3e-3 if y.dtype.itemsize == 4 else 3e-11,
    )


def timings(calls, repeat, rng):
    samples = {name: [] for name in calls}
    order = list(calls)
    for _ in range(repeat):
        rng.shuffle(order)
        for name in order:
            start = time.perf_counter_ns()
            result = calls[name]()
            samples[name].append((time.perf_counter_ns() - start) / 1e6)
            del result
    return {name: statistics.median(sample) for name, sample in samples.items()}


def storage_stats(arrays):
    chunks = sum(a.schunk.nchunks for a in arrays)
    # Chunk header byte 2, bit 1 is BLOSC_MEMCPYED in the C format.
    raw = sum(bool(a.schunk.get_chunk(i)[2] & 2) for a in arrays for i in range(a.schunk.nchunks))
    return {"chunks": chunks, "raw_chunks": raw, "stored_bytes": sum(a.schunk.cbytes for a in arrays)}


def compression(args, dtype, rng):
    codecs = {
        "raw": (blosc2.Codec.LZ4, 0),
        "lz4": (blosc2.Codec.LZ4, 1),
        "blosclz": (blosc2.Codec.BLOSCLZ, 1),
    }
    for op, shape in (("gemv", (4096, 2048)), ("gemm", (1024, 1024))):
        for correlated in (False, True):
            data = np.random.default_rng(42)
            a = values(data, shape, dtype, correlated)
            b = values(data, (shape[1],) if op == "gemv" else shape, dtype, correlated)
            expected = a @ b
            calls, info = {}, {}
            for name, (codec, level) in codecs.items():
                pair = [stored(x, args.threads, codec, level) for x in (a, b)]
                calls[name] = partial(multiply, *pair, args.threads)
                y = calls[name]()
                check(y, expected)
                info[name] = dict(report=y._native_execution_report, **storage_stats(pair))
            for name, ms in timings(calls, args.repeat, rng).items():
                yield dict(
                    op=op, profile="correlated" if correlated else "random", codec=name, ms=ms, **info[name]
                )


def batching(args, dtype, rng):
    data = np.random.default_rng(42)
    a = values(data, (4096, 2048), dtype, True)
    x = data.standard_normal((2048, 16)).astype(dtype)
    encode = partial(stored, threads=args.threads, codec=blosc2.Codec.LZ4, level=1)
    left = encode(a)
    for count in (2, 4, 8, 16):
        vectors = [encode(x[:, i].copy()) for i in range(count)]
        right = encode(x[:, :count].copy())
        expected = a @ x[:, :count]
        calls = {
            "separate": partial(separate, left, vectors, args.threads),
            "batch": partial(multiply, left, right, args.threads),
        }
        individual, batch = calls["separate"](), calls["batch"]()
        check(batch, expected)
        for i, y in enumerate(individual):
            check(y, expected[:, i])
        times = timings(calls, args.repeat, rng)
        yield {
            "vectors": count,
            "separate_ms_per_vector": times["separate"] / count,
            "batch_ms_per_vector": times["batch"] / count,
            "separate_decoded_bytes": sum(y._native_execution_report["decoded_bytes"] for y in individual),
            "batch_decoded_bytes": batch._native_execution_report["decoded_bytes"],
        }


def separate(left, vectors, threads):
    return [multiply(left, v, threads) for v in vectors]


def layouts(args, dtype, rng):
    data = np.random.default_rng(42)
    for op, shape in (("gemv", (4096, 2048)), ("gemm", (1024, 1024))):
        a = values(data, shape, dtype, True)
        b = values(data, (shape[1],) if op == "gemv" else shape, dtype, True)
        expected = a @ b
        for layout in ("rows", "default"):
            for level in (0, 1):
                encode = partial(
                    stored, threads=args.threads, codec=blosc2.Codec.LZ4, level=level, layout=layout
                )
                right = encode(b)
                for disk in (False, True):
                    with tempfile.TemporaryDirectory() as directory:
                        path = Path(directory) / "matrix.b2nd" if disk else None
                        left = encode(a, path=path)
                        evicted = False
                        if path is not None:
                            del left
                            with path.open("rb+") as f:
                                os.fsync(f.fileno())
                                if hasattr(os, "posix_fadvise") and sys.platform == "linux":
                                    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                                    evicted = True
                            left = blosc2.open(str(path), mode="r")
                        call = partial(multiply, left, right, args.threads)
                        start = time.perf_counter_ns()
                        y = call()
                        first = (time.perf_counter_ns() - start) / 1e6
                        # Warm timings follow the first call without inspecting input chunks.
                        warm = timings({"call": call}, args.repeat, rng)["call"]
                        check(y, expected)
                        yield {
                            "op": op,
                            "layout": layout,
                            "level": level,
                            "disk": disk,
                            "eviction_requested": evicted,
                            "first_ms": first,
                            "warm_ms": warm,
                            "chunks": left.chunks,
                            "blocks": left.blocks,
                            "report": y._native_execution_report,
                            "stored_bytes": left.schunk.cbytes,
                            "file_bytes": path.stat().st_size if path else None,
                        }
                        del left


def whole_gemv(library, a, x, out):
    """Bind the same LP64 CBLAS provider used by the native tiled path."""
    scalar = ctypes.c_float if a.dtype.itemsize == 4 else ctypes.c_double
    gemv = library.cblas_sgemv if a.dtype.itemsize == 4 else library.cblas_dgemv
    gemv.argtypes = [ctypes.c_int] * 4 + [
        scalar,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        scalar,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    gemv.restype = None
    transposed = a.flags.f_contiguous
    rows, cols = a.shape[::-1] if transposed else a.shape
    return partial(
        gemv,
        101,
        112 if transposed else 111,
        rows,
        cols,
        1,
        a.ctypes.data,
        cols,
        x.ctypes.data,
        1,
        0,
        out.ctypes.data,
        1,
    )


def resident(args, dtype, rng):
    from threadpoolctl import threadpool_info

    provider = Path(blosc2.blosc2_ext.get_loaded_matmul_cblas_library()).resolve()
    library = ctypes.CDLL(str(provider))
    library.openblas_get_num_threads.restype = ctypes.c_int
    if library.openblas_get_num_threads() != args.threads or not any(
        Path(p["filepath"]).resolve() == provider and p["internal_api"] == "openblas"
        for p in threadpool_info()
    ):
        raise RuntimeError("Run with a provider-matched LP64 OpenBLAS and the requested thread limit")
    data = np.random.default_rng(42)
    a = data.standard_normal((4096, 2048)).astype(dtype)
    x = data.standard_normal(2048).astype(dtype)
    target = np.empty(a.shape[0], dtype=dtype)
    for matrix, layout in ((a, "C"), (np.asfortranarray(a), "F")):
        ext = blosc2.blosc2_ext
        run = ext._contract_views if hasattr(ext, "_contract_views") else ext._matmul_float
        tiled = partial(run, matrix, x, target, output_shape=(len(target), 1))
        calls = {
            "tiled": tiled,
            "whole": whole_gemv(library, matrix, x, target),
            "numpy": partial(np.matmul, matrix, x, out=target),
        }
        expected = matrix @ x
        report = tiled()
        if report["backend"] != "cblas" or report["gathered_bytes"]:
            raise RuntimeError(f"Expected direct tiled CBLAS execution, got {report}")
        for call in calls.values():
            call()
            check(target, expected)
        yield {
            "layout": layout,
            "provider": str(provider),
            "report": report,
            "ms": timings(calls, args.repeat, rng),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("compression", "batching", "layouts", "resident"))
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42, help="timing order seed")
    args = parser.parse_args()
    blosc2.set_nthreads(args.threads)
    sample = {"compression": compression, "batching": batching, "layouts": layouts, "resident": resident}[
        args.suite
    ]
    with blas_threads(args.threads):
        for dtype in (np.float32, np.float64):
            rng = random.Random(args.seed)
            for row in sample(args, dtype, rng):
                print(json.dumps(dict(dtype=dtype.__name__, threads=args.threads, **row)), flush=True)


if __name__ == "__main__":
    main()
