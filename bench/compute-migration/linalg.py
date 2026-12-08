"""Reproducible public float GEMM/GEMV timings; write per-run JSON outside the repo."""

import argparse
import json
import statistics
import time

import numpy as np

import blosc2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case", choices=("gemm", "gemm-independent", "gemm-resident", "gemv", "vecmat"), default="gemm"
    )
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--repeat", type=int, default=9)
    parser.add_argument("--data", choices=("quantized", "normal"), default="normal")
    args = parser.parse_args()
    blosc2.set_nthreads(args.threads)
    rng = np.random.default_rng(42)
    shapes = (
        ((1024, 1024), (1024, 1024))
        if args.case.startswith("gemm")
        else (((4096, 2048), (2048,)) if args.case == "gemv" else ((2048,), (2048, 4096)))
    )
    arrays = [
        rng.standard_normal(shape).astype(args.dtype)
        if args.data == "normal"
        else rng.integers(-8, 9, size=shape).astype(args.dtype)
        for shape in shapes
    ]
    a, b = arrays
    expected = a @ b
    if args.case.startswith("gemm"):
        achunks, bchunks = (
            ((256, 256), (256, 256)) if args.case != "gemm-independent" else ((192, 256), (128, 224))
        )
        ablocks = bblocks = (64, 64)
        outchunks, outblocks = (256, 256), (64, 64)
    elif args.case == "gemv":
        achunks, bchunks, ablocks, bblocks = (512, 512), (512,), (128, 128), (128,)
        outchunks, outblocks = (512, 1), (128, 1)
    else:
        achunks, bchunks, ablocks, bblocks = (512,), (512, 512), (128,), (128, 128)
        outchunks, outblocks = (1, 512), (1, 128)
    cp = {"nthreads": args.threads, "codec": blosc2.Codec.LZ4, "clevel": 1}
    dp = {"nthreads": args.threads}
    if args.case != "gemm-resident":
        a = blosc2.asarray(a, chunks=achunks, blocks=ablocks, cparams=cp, dparams=dp)
        b = blosc2.asarray(b, chunks=bchunks, blocks=bblocks, cparams=cp, dparams=dp)
    options = {"chunks": outchunks, "blocks": outblocks, "cparams": cp, "dparams": dp}
    for _ in range(3):
        result = blosc2.matmul(a, b, **options)
    np.testing.assert_allclose(
        result[()],
        expected,
        rtol=2e-4 if args.dtype == "float32" else 2e-12,
        atol=2e-3 if args.dtype == "float32" else 2e-11,
    )
    elapsed = []
    for _ in range(args.repeat):
        start = time.perf_counter()
        result = blosc2.matmul(a, b, **options)
        elapsed.append(time.perf_counter() - start)
    print(
        json.dumps(
            {
                "case": args.case,
                "dtype": args.dtype,
                "data": args.data,
                "threads": args.threads,
                "median_ms": 1000 * statistics.median(elapsed),
                "times_ms": [1000 * t for t in elapsed],
                "report": getattr(result, "_native_execution_report", None),
            }
        )
    )


if __name__ == "__main__":
    main()
