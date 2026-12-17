"""Prepare matching Blosc2LZ/GEMV fixtures and time public Python calls.

Example: bf16_gemv.py prepare /tmp/random-matrix random
         bf16_gemv.py public /tmp/random-matrix fused --threads 1
The qwen and qwen-query cases take little-endian BF16 weights from Qwen2.5-7B layer 0 down_proj and q_proj.
"""

import argparse
import hashlib
import json
import statistics
import time
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
from linalg_compressed import multiply, values
from linalg_views import blas_threads

import blosc2

try:
    bf16 = np.bfloat16
except AttributeError:
    from ml_dtypes import bfloat16 as bf16

QWEN_PROJECTIONS = {
    "qwen": ((3584, 18944), "0a78c49969276dc140240a562db64368a2c58e9ee8a2549fe46e0bbcc16ef132"),
    "qwen-query": ((3584, 3584), "78d65273babb5185143ef615e459b3c418e0ad375e2a81c3f0fee15912411b52"),
}


def blosc2lz_stats(array):
    """Count escapes from v1 wire lengths, outside the timed interval."""
    import struct

    raw = blocks = groups = escapes = 0
    for i in range(array.schunk.nchunks):
        chunk = array.schunk.get_chunk(i)
        size, block, _ = struct.unpack_from("<3i", chunk, 4)
        count = (size + block - 1) // block
        blocks += count
        if chunk[2] & 2:
            raw += count
            continue
        if chunk[31] >> 4:
            continue
        for j in range(count):
            offset = struct.unpack_from("<i", chunk, 32 + 4 * j)[0]
            length = struct.unpack_from("<i", chunk, offset)[0]
            extent = min(block, size - j * block)
            if length == extent:
                raw += 1
            elif length > 0 and chunk[offset + 4] == 5 << 3:
                assert chunk[offset + 5] == 1
                n, tail = divmod(extent, 16)
                extra = length - 3 - 12 * n - tail
                assert 0 <= extra <= 16 * n
                assert extra % 16 == 0
                groups += n
                escapes += extra // 16
    return {"raw_blocks": raw, "blocks": blocks, "packed_groups": groups, "escapes": escapes}


def prepare(args):
    rng = np.random.default_rng(42)
    if args.fixture in QWEN_PROJECTIONS:
        shape, checksum = QWEN_PROJECTIONS[args.fixture]
        if args.weights is None:
            raise ValueError("Supply the raw projection with --weights")
        with args.weights.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != checksum:
                raise ValueError("Unexpected projection checksum")
        a = np.memmap(args.weights, mode="r", dtype="<u2", shape=shape).view(bf16)
    elif args.fixture == "high-escape":
        words = rng.integers(0, 65536, size=(1024, 1024), dtype=np.uint16)
        # Keep a broad exponent range while keeping the FP32 dot products finite.
        words = (words & 0x807F) | ((((words >> 7) % 120) + 60) << 7)
        a = words.view(bf16)
    else:
        shape = (128, 512) if args.fixture == "cache" else (4096, 2048)
        a = values(rng, shape, np.float32, args.fixture == "correlated").astype(bf16)
    x = rng.standard_normal(a.shape[1]).astype(bf16)
    args.directory.mkdir(parents=True)
    x.view("<u2").tofile(args.directory / "x.bin")
    ref = np.empty(a.shape[0], dtype="<f8")
    for row in range(0, len(ref), 64):
        ref[row : row + 64] = a[row : row + 64].astype("f8") @ x.astype("f8")
    ref.tofile(args.directory / "ref.bin")
    for name in ("raw", "lz4", "blosc2lz", "fp32"):
        data = a.astype("f4") if name == "fp32" else a
        cp = {
            "codec": blosc2.Codec.BLOSC2LZ if name == "blosc2lz" else blosc2.Codec.LZ4,
            "clevel": int(name in ("blosc2lz", "lz4")),
            "nthreads": 1,
        }
        if name == "blosc2lz":
            cp.update(filters=[blosc2.Filter.NOFILTER] * 6, splitmode=blosc2.SplitMode.NEVER_SPLIT)
        start = time.perf_counter()
        arr = blosc2.asarray(
            data,
            chunks=(min(256, len(ref)), a.shape[1]),
            blocks=(32, a.shape[1]),
            cparams=cp,
            urlpath=args.directory / f"{name}.b2nd",
            mode="w",
        )
        encode = time.perf_counter() - start
        start = time.perf_counter()
        decoded = arr[:]
        decode = time.perf_counter() - start
        np.testing.assert_array_equal(decoded.view(f"u{data.itemsize}"), data.view(f"u{data.itemsize}"))
        print(
            json.dumps(
                dict(
                    **(blosc2lz_stats(arr) if name == "blosc2lz" else {}),
                    arm=name,
                    bytes=arr.schunk.cbytes,
                    file_bytes=Path(arr.schunk.urlpath).stat().st_size,
                    bits_per_value=8 * arr.schunk.cbytes / a.size,
                    encode_GiBs=data.nbytes / 2**30 / encode,
                    decode_GiBs=data.nbytes / 2**30 / decode,
                )
            )
        )


def codec(args):
    """Time one-worker chunk compression and decompression of pre-existing BF16 bytes."""
    source = blosc2.open(args.directory / "raw.b2nd", mode="r")
    words = source[:].view("u2")
    step = source.chunks[0]
    bands = [words[i : i + step] for i in range(0, len(words), step)]
    dest = [np.empty_like(b) for b in bands]
    for name in ("raw", "lz4", "blosc2lz"):
        params = {
            "codec": blosc2.Codec.BLOSC2LZ if name == "blosc2lz" else blosc2.Codec.LZ4,
            "clevel": int(name != "raw"),
            "typesize": 2,
            "nthreads": 1,
            "blocksize": int(np.prod(source.blocks)) * 2,
        }
        if name == "blosc2lz":
            params.update(filters=[blosc2.Filter.NOFILTER] * 6, splitmode=blosc2.SplitMode.NEVER_SPLIT)
        enc, dec = [], []
        for i in range(args.repeat + 1):
            t = time.perf_counter()
            chunks = [blosc2.compress2(b, **params) for b in bands]
            t2 = time.perf_counter()
            for chunk, out in zip(chunks, dest, strict=True):
                blosc2.decompress2(chunk, dst=out, nthreads=1)
            t3 = time.perf_counter()
            if i:
                enc.append(t2 - t)
                dec.append(t3 - t2)
            else:
                for original, out in zip(bands, dest, strict=True):
                    np.testing.assert_array_equal(original, out)
            del chunks
        print(
            json.dumps(
                {
                    "arm": name,
                    "encode_GiBs": words.nbytes / 2**30 / statistics.median(enc),
                    "decode_GiBs": words.nbytes / 2**30 / statistics.median(dec),
                }
            )
        )


def public(args):
    filename = "blosc2lz" if args.arm in ("auto", "fused", "buffered") else args.arm
    path = args.directory / f"{filename}.b2nd"
    a = (
        blosc2.open(path, mode="r")
        if args.file
        else blosc2.ndarray_from_cframe(path.read_bytes(), copy=False)
    )
    x = np.fromfile(args.directory / "x.bin", "<u2").view(bf16)
    if args.arm == "fp32":
        x = x.astype("f4")
    ref = np.fromfile(args.directory / "ref.bin", "<f8")
    selection = nullcontext()
    if args.arm in ("buffered", "fused"):
        call = partial(blosc2.blosc2_ext._matmul_float, bf16_fused=args.arm == "fused")
        selection = patch.object(blosc2.blosc2_ext, "_matmul_float", call)
    with selection, blas_threads(args.threads):
        samples = []
        for i in range(args.repeat + 1):
            t = time.perf_counter_ns()
            y = multiply(a, x, args.threads)
            samples.append((time.perf_counter_ns() - t) / 1e6)
            if i == 0:
                report = y._native_execution_report
                assert report["route"] == ("native-gemv" if args.arm == "fp32" else "native-bf16-gemv")
                if args.directory.name == "qwen" and (
                    args.arm == "fused" or (args.arm == "auto" and report["bfdot_available"])
                ):
                    assert report["fused_blocks"] == 112
                    assert report["decoded_bytes"] == 0
                np.testing.assert_allclose(y[:].astype("f4"), ref, rtol=0.005, atol=0.001)
        print(
            json.dumps(
                dict(arm=args.arm, cold_ms=samples[0], median_ms=statistics.median(samples[1:]), **report)
            )
        )


def public_gemm(args):
    """Time public matmul including allocation, final rounding, and Blosc2LZ output compression."""
    w = blosc2.ndarray_from_cframe((args.directory / "blosc2lz.b2nd").read_bytes(), copy=False)
    seed = np.fromfile(args.directory / "x.bin", "<u2").view(bf16)
    cp = {"codec": blosc2.Codec.BLOSC2LZ, "nthreads": args.threads}
    with blas_threads(args.threads):
        for n in (1, 2, 4, 8, 16, 32, 64):
            x = np.stack([np.roll(seed, -37 * j) for j in range(n)], axis=1)
            rhs = blosc2.asarray(x, chunks=(min(2048, len(x)), n), cparams=cp)
            samples = []
            for i in range(args.repeat + 1):
                start = time.perf_counter_ns()
                y = blosc2.matmul(
                    w, rhs, chunks=(min(256, w.shape[0]), n), blocks=(min(64, w.shape[0]), n), cparams=cp
                )
                samples.append((time.perf_counter_ns() - start) / 1e6)
                if i == 0:
                    assert y._native_execution_report["route"].startswith("native-bf16-")
                    assert y.schunk.cparams.codec == blosc2.Codec.BLOSC2LZ
                    for row in range(0, w.shape[0], w.shape[0] // 3 + 1):
                        ref = w[row].astype("f8") @ x.astype("f8")
                        np.testing.assert_allclose(y[row].astype("f4"), ref, rtol=0.005, atol=0.001)
            print(
                json.dumps(
                    dict(
                        n=n,
                        ms=statistics.median(samples[1:]),
                        cold_ms=samples[0],
                        output_bytes=y.schunk.cbytes,
                        **y._native_execution_report,
                    )
                )
            )


def _timed_projection(layout, inputs, weight, chunks, blocks, out_params, raw_params):
    start = time.perf_counter_ns()
    if layout != "weight_first":
        grid = {} if layout == "default_grid" else {"chunks": chunks, "blocks": blocks}
        y = blosc2.matmul(inputs, weight, transpose_b=True, cparams=out_params, **grid)
        elapsed = time.perf_counter_ns() - start
        report = y._native_execution_report
    else:
        tmp = blosc2.matmul(
            weight,
            inputs,
            transpose_b=True,
            chunks=chunks[::-1],
            blocks=blocks[::-1],
            cparams=raw_params,
        )
        y = blosc2.permute_dims(tmp, (1, 0), chunks=chunks, blocks=blocks, cparams=out_params)
        elapsed = time.perf_counter_ns() - start
        report = tmp._native_execution_report
        del tmp
    return y, report, elapsed / 1e6


def production_projection(args):
    """Compare X @ W.T with (W @ X.T).T, including the final stored BF16 output."""
    if args.repeat < 1 or args.threads < 1:
        raise ValueError("repeat and threads must be positive")
    params = {
        "raw": {"codec": blosc2.Codec.LZ4, "clevel": 0, "nthreads": args.threads},
        "blosc2lz": {"codec": blosc2.Codec.BLOSC2LZ, "clevel": 1, "nthreads": args.threads},
    }
    weights = {}
    for name in params:
        path = args.directory / f"{name}.b2nd"
        weights[name] = (
            blosc2.open(path, mode="r")
            if args.file
            else blosc2.ndarray_from_cframe(path.read_bytes(), copy=False)
        )
    raw, blosc2lz = weights["raw"], weights["blosc2lz"]
    assert raw.dtype == blosc2lz.dtype == np.dtype(bf16)
    assert raw.shape == blosc2lz.shape
    assert raw.chunks == blosc2lz.chunks
    assert raw.blocks == blosc2lz.blocks
    assert raw.schunk.cparams.clevel == 0
    assert blosc2lz.schunk.cparams.codec == blosc2.Codec.BLOSC2LZ
    m, k = raw.shape
    batches = (1, 8, 32, 64)
    x = np.random.default_rng(42).standard_normal((max(batches), k), dtype=np.float32).astype(bf16)
    ref = np.empty((len(x), m), dtype=np.float64)
    x64 = x.astype("f8")
    for start in range(0, m, raw.chunks[0]):
        region = slice(start, min(start + raw.chunks[0], m))
        w = raw[region]
        np.testing.assert_array_equal(w.view("u2"), blosc2lz[region].view("u2"))
        ref[:, region] = x64 @ w.astype("f8").T
    del x64, w

    order = np.random.default_rng(args.order_seed)
    with blas_threads(args.threads):
        for batch in order.permutation(batches).tolist():
            inputs = blosc2.asarray(
                x[:batch],
                chunks=(batch, min(2048, k)),
                blocks=(batch, min(256, k)),
                cparams=params["blosc2lz"],
            )
            chunks, blocks = (batch, min(256, m)), (batch, min(64, m))
            layouts = ("default_grid",) if args.default_grid else ("transpose_b", "weight_first")
            cases = [(layout, w, out) for layout in layouts for w in params for out in params]
            samples = {case: [] for case in cases}
            digests, reports = {}, {}
            for rep in range(-1, args.repeat):
                for idx in order.permutation(len(cases)):
                    case = cases[idx]
                    layout, w, out = case
                    y, report, ms = _timed_projection(
                        layout, inputs, weights[w], chunks, blocks, params[out], params["raw"]
                    )
                    if rep < 0:
                        assert report["route"].startswith("native-bf16-")
                        assert y.dtype == np.dtype(bf16)
                        assert y.shape == (batch, m)
                        if layout != "default_grid":
                            assert y.chunks == chunks
                            assert y.blocks == blocks
                        assert y.schunk.cparams.codec == params[out]["codec"]
                        assert y.schunk.cparams.clevel == params[out]["clevel"]
                        values = y[:]
                        np.testing.assert_allclose(values.astype("f4"), ref[:batch], rtol=0.004, atol=0.001)
                        digest = hashlib.sha256(values.view("u2")).hexdigest()
                        # A different matmul kernel can change the last bit before BF16 rounding.
                        key = (layout, w) if layout == "weight_first" else layout
                        assert digest == digests.setdefault(key, digest)
                        reports[case] = dict(
                            output_bytes=y.schunk.cbytes,
                            result_sha256=digest,
                            chunks=y.chunks,
                            blocks=y.blocks,
                            **report,
                        )
                    else:
                        samples[case].append(ms)
                    del y
            for case, times in samples.items():
                layout, w, out = case
                print(
                    json.dumps(
                        dict(
                            batch=batch,
                            layout=layout,
                            weights=w,
                            output=out,
                            file=args.file,
                            ms=statistics.median(times),
                            **reports[case],
                        )
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    prep = subs.add_parser("prepare")
    prep.add_argument("directory", type=Path)
    prep.add_argument("fixture", choices=("random", "correlated", "cache", "high-escape", *QWEN_PROJECTIONS))
    prep.add_argument("--weights", type=Path)
    pack = subs.add_parser("codec")
    pack.add_argument("directory", type=Path)
    pack.add_argument("--repeat", type=int, default=7)
    run = subs.add_parser("public")
    run.add_argument("directory", type=Path)
    run.add_argument("arm", choices=("raw", "lz4", "buffered", "fused", "auto", "fp32"))
    run.add_argument("--threads", type=int, default=1)
    run.add_argument("--repeat", type=int, default=7)
    run.add_argument("--file", action="store_true")
    gemm = subs.add_parser("gemm")
    gemm.add_argument("directory", type=Path)
    gemm.add_argument("--threads", type=int, default=8)
    gemm.add_argument("--repeat", type=int, default=7)
    proj = subs.add_parser("projection")
    proj.add_argument("directory", type=Path)
    proj.add_argument("--threads", type=int, default=8)
    proj.add_argument("--repeat", type=int, default=7)
    proj.add_argument("--order-seed", type=int, default=0)
    proj.add_argument(
        "--default-grid", action="store_true", help="time X @ W.T with automatic output chunking"
    )
    proj.add_argument("--file", action="store_true", help="reopen stored weight frames from disk")
    args = parser.parse_args()
    {
        "prepare": prepare,
        "public": public,
        "codec": codec,
        "gemm": public_gemm,
        "projection": production_projection,
    }[args.action](args)
