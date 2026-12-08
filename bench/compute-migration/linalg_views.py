"""Strided/batched float linalg: warm public calls and paired process qualification.

Short-call budget is 25 us for baseline medians below 1 ms; otherwise 5%.
Run baseline/baseline calibration before interpreting a baseline/candidate gate.
Both commands must select isolated, matched builds and accept a script argument.
Raw results and optional direct-C fixtures belong outside the repository.
"""

import argparse
import ctypes
import json
import os
import random
import resource
import shlex
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

CASES = (
    "gemm",
    "gemm-independent",
    "gemm-transposed",
    "gemm-gapped",
    "batched-gemm",
    "batched-gemv",
    "gemv",
    "vecmat",
    "gemv-reversed",
    "vecdot",
    "vecdot-stored",
    "vecdot-batched",
    "tensordot",
    "small",
    "persistent",
)


@contextmanager
def blas_threads(threads):
    from threadpoolctl import threadpool_limits

    accelerate = None
    if sys.platform == "darwin":
        accelerate = ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
        accelerate.BLASGetThreading.restype = ctypes.c_uint
        accelerate.BLASSetThreading.argtypes = [ctypes.c_uint]
        previous = accelerate.BLASGetThreading()
        if accelerate.BLASSetThreading(1 if threads == 1 else 0) != 0:
            raise RuntimeError("Cannot establish Accelerate thread allowance")
    try:
        with threadpool_limits(threads, user_api="blas"):
            yield
    finally:
        if accelerate is not None and accelerate.BLASSetThreading(previous) != 0:
            raise RuntimeError("Cannot restore Accelerate thread policy")


def thread_environment(threads):
    environment = os.environ.copy()
    for key in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        environment[key] = str(threads)
    return environment


def prepare(case, dtype, threads, directory):  # noqa: C901
    import numpy as np

    import blosc2

    blosc2.set_nthreads(threads)
    rng = np.random.default_rng(42)
    cp = {
        "codec": blosc2.Codec.LZ4,
        "clevel": 1,
        "nthreads": threads,
        "splitmode": blosc2.SplitMode.AUTO_SPLIT,
    }
    dp = {"nthreads": threads}

    def numbers(shape):
        return rng.standard_normal(shape).astype(dtype)

    def stored(a, chunk=256):
        chunks = tuple(min(n, chunk) for n in a.shape)
        blocks = tuple(min(n, 64) for n in chunks)
        return blosc2.asarray(a, chunks=chunks, blocks=blocks, cparams=cp, dparams=dp)

    options = {"cparams": cp, "dparams": dp}
    kind = "matmul"
    axes = None
    if case in ("gemm", "gemm-independent"):
        a, b = (
            stored(numbers((1024, 1024))),
            stored(numbers((1024, 1024)), 192 if case.endswith("independent") else 256),
        )
        options.update(chunks=(256, 256), blocks=(64, 64))
    elif case == "gemm-transposed":
        a, b = numbers((512, 512)).T, numbers((512, 512)).T
        options.update(chunks=(256, 256), blocks=(64, 64))
    elif case == "gemm-gapped":
        a, b = numbers((512, 1024))[:, ::2], numbers((1024, 512))[::2, :]
        options.update(chunks=(256, 256), blocks=(64, 64))
    elif case == "batched-gemm":
        a, b = stored(numbers((4, 128, 128)), 128), numbers((1, 128, 128))
        options.update(chunks=(1, 128, 128), blocks=(1, 32, 32))
    elif case == "batched-gemv":
        a, b = stored(numbers((4, 64, 128))), numbers((128,))
        options.update(chunks=(1, 64, 1), blocks=(1, 32, 1))
    elif case == "vecmat":
        a, b = stored(numbers((2048,)), 512), stored(numbers((2048, 4096)), 512)
        options.update(chunks=(1, 512), blocks=(1, 128))
    elif case in ("gemv", "gemv-reversed", "persistent"):
        shape = (512, 512) if case == "gemv-reversed" else (4096, 2048)
        a, b = numbers(shape), numbers((shape[1],))
        if case == "gemv-reversed":
            a, b = a[:, ::-1], b[::-1]
        else:
            a, b = stored(a, 512), stored(b, 512)
        options.update(chunks=(512, 1), blocks=(128, 1))
        if case == "persistent":
            options.update(urlpath=str(Path(directory) / "result.b2nd"), mode="w")
    elif case.startswith("vecdot"):
        kind = "vecdot"
        shape = (128, 2048) if case.endswith("batched") else (1048576,)
        a, b = numbers(shape), numbers(shape)
        if case.endswith("stored"):
            a, b = stored(a, 32768), stored(b, 32768)
    elif case == "tensordot":
        kind, axes = "tensordot", ((0,), (0,))
        a, b = stored(numbers((512, 512))), stored(numbers((512, 512)))
        options.update(chunks=(256, 256), blocks=(64, 64))
    else:
        a, b = numbers((8, 8)), numbers((8, 8))
        options.update(chunks=(8, 8), blocks=(8, 8))

    def call():
        if kind == "tensordot":
            return blosc2.tensordot(a, b, axes=axes, **options)
        if kind == "vecdot":
            return blosc2.vecdot(a, b, **options)
        return blosc2.matmul(a, b, **options)

    return call, (a, b), kind, axes


def fixture(path, op, shape=None, strides=None):
    """Local little-endian fixture: 90 int64 metadata values then owning bytes."""
    import numpy as np

    import blosc2

    stored = isinstance(op, blosc2.NDArray)
    if not stored:
        op = np.asarray(op)
    if stored:
        owner = np.asarray(op[()])
    else:
        owner = op
        while isinstance(owner.base, np.ndarray):
            owner = owner.base
        assert owner.flags.c_contiguous or owner.flags.f_contiguous

    def pad(values):
        return list(values) + [0] * (17 - len(values))

    offset = 0 if stored else op.ctypes.data - owner.ctypes.data
    header = [
        op.dtype.itemsize,
        len(op.shape if shape is None else shape),
        op.ndim if stored else -1,
        owner.nbytes,
        offset,
    ]
    header += pad(op.shape if shape is None else shape)
    header += pad(
        op.strides if strides is None and not stored else (owner.strides if strides is None else strides)
    )
    header += pad(op.shape) + pad(op.chunks if stored else ()) + pad(op.blocks if stored else ())
    assert len(header) == 90
    Path(path).write_bytes(struct.pack("<90q", *header) + owner.tobytes(order="A"))


def sample(args):  # noqa: C901
    import numpy as np

    import blosc2

    rows = {}
    with tempfile.TemporaryDirectory() as directory:
        for threads in args.threads:
            with blas_threads(threads):
                for dtype in ("float32", "float64"):
                    for case in args.cases:
                        call, inputs, kind, axes = prepare(case, dtype, threads, directory)
                        start = time.perf_counter_ns()
                        result = call()
                        cold = time.perf_counter_ns() - start
                        plain = [x[()] if isinstance(x, blosc2.NDArray) else x for x in inputs]
                        with blas_threads(1):
                            expected = (
                                np.vecdot(*plain)
                                if kind == "vecdot"
                                else (np.tensordot(*plain, axes=axes) if axes else plain[0] @ plain[1])
                            )
                        actual = result[()] if isinstance(result, blosc2.NDArray) else result
                        np.testing.assert_allclose(
                            actual,
                            expected,
                            rtol=3e-4 if dtype == "float32" else 3e-12,
                            atol=3e-3 if dtype == "float32" else 3e-11,
                        )
                        for _ in range(2):
                            result = call()
                        start = time.perf_counter_ns()
                        result = call()
                        batch = max(1, min(32, 3_000_000 // max(1, time.perf_counter_ns() - start)))
                        times = []
                        for _ in range(args.repeat):
                            start = time.perf_counter_ns()
                            for _ in range(batch):
                                result = call()
                            times.append((time.perf_counter_ns() - start) / batch)
                        key = f"{case}/{dtype}/{threads}"
                        rows[key] = {
                            "ns": statistics.median(times),
                            "cold_ns": cold,
                            "samples_ns": times,
                            "report": getattr(result, "_native_execution_report", None),
                        }
                        if args.export:
                            target = Path(args.export) / key.replace("/", "-")
                            target.mkdir(parents=True, exist_ok=True)
                            for i, op in enumerate(inputs):
                                shape = list(op.shape)
                                strides = []
                                if isinstance(op, blosc2.NDArray):
                                    strides = [op.dtype.itemsize] * op.ndim
                                    for d in range(op.ndim - 2, -1, -1):
                                        strides[d] = strides[d + 1] * shape[d + 1]
                                else:
                                    strides = list(op.strides)
                                if kind == "vecdot":
                                    shape = shape[:-1] + ([1, shape[-1]] if i == 0 else [shape[-1], 1])
                                    strides = strides[:-1] + (
                                        [0, strides[-1]] if i == 0 else [strides[-1], 0]
                                    )
                                elif kind == "tensordot" and i == 0:
                                    shape.reverse()
                                    strides.reverse()
                                elif op.ndim == 1:
                                    shape = [1, *shape] if i == 0 else [*shape, 1]
                                    strides = [0, *strides] if i == 0 else [*strides, 0]
                                fixture(target / f"{i}.bin", op, shape, strides)
                            shape = list(result.shape)
                            if kind == "vecdot":
                                shape += [1, 1]
                            elif inputs[1].ndim == 1:
                                shape += [1]
                            elif inputs[0].ndim == 1:
                                shape = [1, *shape]
                            stride, strides = np.dtype(dtype).itemsize, [0] * len(shape)
                            for d in range(len(shape) - 1, -1, -1):
                                strides[d] = stride
                                stride *= shape[d]
                            fixture(target / "2.bin", result, shape, strides)
                            (target / "options.json").write_text(
                                json.dumps({"threads": threads, "persistent": case == "persistent"})
                            )
    print(json.dumps({"cases": rows, "peak_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}))


def resource_replay(args):  # noqa: C901
    import numpy as np

    import blosc2

    directory = Path(args.resource_fixture)
    metadata = json.loads((directory / "options.json").read_text())
    threads = metadata["threads"]
    blosc2.set_nthreads(threads)
    cp = {
        "codec": blosc2.Codec.LZ4,
        "clevel": 1,
        "nthreads": threads,
        "splitmode": blosc2.SplitMode.AUTO_SPLIT,
    }
    dp = {"nthreads": threads}
    operands = []
    output = None
    options = {"cparams": cp, "dparams": dp}
    case = directory.name.rsplit("-", 2)[0]
    for i in range(3):
        with (directory / f"{i}.bin").open("rb") as stream:
            h = struct.unpack("<90q", stream.read(720))
            body = stream.read()
        natural = tuple(v for v in h[39:56] if v)
        strides = h[22 : 22 + h[1]]
        if i < 2:
            if case.startswith("vecdot"):
                strides = strides[:-2] + (strides[-1] if i == 0 else strides[-2],)
            elif case == "tensordot" and i == 0:
                strides = strides[::-1]
            elif len(natural) == 1:
                strides = strides[1:] if i == 0 else strides[:-1]
        else:
            strides = None
        dtype = np.dtype(f"f{h[0]}")
        if h[2] >= 0:
            array = np.frombuffer(body, dtype=dtype).reshape(natural)
            if i < 2:
                array = blosc2.asarray(
                    array, chunks=h[56 : 56 + h[2]], blocks=h[73 : 73 + h[2]], cparams=cp, dparams=dp
                )
            else:
                output = array
                options.update(chunks=h[56 : 56 + h[2]], blocks=h[73 : 73 + h[2]])
        else:
            array = np.ndarray(natural, dtype=dtype, buffer=body, offset=h[4], strides=strides)
            if i == 2:
                output = array
        if i < 2:
            operands.append(array)
        del body
    del array
    if not case.startswith("vecdot") and case != "tensordot":
        for key in ("chunks", "blocks"):
            if key not in options:
                continue
            grid = list(options[key])
            if operands[0].ndim == 1:
                grid.insert(-1, 1)
            if operands[1].ndim == 1:
                grid.append(1)
            options[key] = tuple(grid)
    if metadata["persistent"]:
        options.update(urlpath=str(directory / "python-result.b2nd"), mode="w")

    def call():
        if case.startswith("vecdot"):
            return blosc2.vecdot(*operands, **options)
        if case == "tensordot":
            return blosc2.tensordot(*operands, axes=((0,), (0,)), **options)
        return blosc2.matmul(*operands, **options)

    with blas_threads(threads):
        start = time.perf_counter_ns()
        result = call()
        cold = time.perf_counter_ns() - start
        np.testing.assert_allclose(
            result[()] if isinstance(result, blosc2.NDArray) else result,
            output,
            rtol=3e-4 if dtype.itemsize == 4 else 3e-12,
            atol=3e-3 if dtype.itemsize == 4 else 3e-11,
        )
        for _ in range(2):
            result = call()
        start = time.perf_counter_ns()
        result = call()
        batch = max(1, min(32, 3_000_000 // max(1, time.perf_counter_ns() - start)))
        samples = []
        for _ in range(args.repeat):
            start = time.perf_counter_ns()
            for _ in range(batch):
                result = call()
            samples.append((time.perf_counter_ns() - start) / batch)
        print(
            json.dumps(
                {
                    "median_ms": statistics.median(samples) / 1e6,
                    "cold_ms": cold / 1e6,
                    "peak_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    "report": getattr(result, "_native_execution_report", None),
                }
            )
        )


def compare(args):
    rng = random.Random(582)
    blocks = []
    first_arms = [0, 1] * 16
    rng.shuffle(first_arms)
    for first in first_arms:
        block = {}
        for arm in (first, 1 - first):
            observations = {"cases": {}, "processes": []}
            for threads in args.threads:
                command = shlex.split(args.compare[arm]) + [
                    str(Path(__file__).resolve()),
                    "--sample",
                    "--repeat",
                    str(args.repeat),
                    "--threads",
                    str(threads),
                    "--cases",
                    *args.cases,
                ]
                measured = json.loads(subprocess.check_output(command, env=thread_environment(threads)))
                observations["cases"].update(measured["cases"])
                observations["processes"].append({"threads": threads, "peak_rss": measured["peak_rss"]})
            block[str(arm)] = observations
        blocks.append(block)
        Path(args.output).write_text(json.dumps({"blocks": blocks}))
    cases = {}
    for name in blocks[0]["0"]["cases"]:
        baseline = [b["0"]["cases"][name]["ns"] for b in blocks]
        candidate = [b["1"]["cases"][name]["ns"] for b in blocks]
        ratios = [c / a for a, c in zip(baseline, candidate, strict=True)]
        delta = [c - a for a, c in zip(baseline, candidate, strict=True)]
        upper = sorted(statistics.median(rng.choices(ratios, k=32)) for _ in range(4000))[3800]
        upper_delta = sorted(statistics.median(rng.choices(delta, k=32)) for _ in range(4000))[3800]
        short = statistics.median(baseline) < 1_000_000
        cases[name] = {
            "baseline_ms": statistics.median(baseline) / 1e6,
            "candidate_ms": statistics.median(candidate) / 1e6,
            "speedup": 1 / statistics.median(ratios),
            "upper_ratio": upper,
            "upper_delta_us": upper_delta / 1000,
            "pass": upper_delta <= 25_000 if short else upper <= 1.05,
        }
    Path(args.output).write_text(json.dumps({"blocks": blocks, "cases": cases}, indent=2))
    print(json.dumps(cases, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--compare", nargs=2, metavar=("BASELINE_COMMAND", "CANDIDATE_COMMAND"))
    parser.add_argument("--output")
    parser.add_argument("--export")
    parser.add_argument("--resource-fixture")
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 8])
    parser.add_argument("--repeat", type=int, default=9)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    options = parser.parse_args()
    if options.resource_fixture:
        resource_replay(options)
    elif options.compare:
        if not options.output:
            parser.error("--compare requires --output")
        compare(options)
    else:
        sample(options)
