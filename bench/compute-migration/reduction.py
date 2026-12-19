"""One public Python/direct C reduction case; write observations outside the checkout.

Run with conda Python -S and --package to select an independently installed wheel.
The paired qualification driver should launch arms in separate processes on an idle host.
"""

import argparse
import contextlib
import hashlib
import json
import os
import resource
import statistics
import subprocess
import sys
import sysconfig
import tempfile
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--dependency-path", type=Path, action="append", default=[])
    parser.add_argument("--direct-c", type=Path)
    parser.add_argument("--operation", choices=("sum", "min", "max", "mean", "var", "std"), required=True)
    parser.add_argument("--dtype", choices=("int32", "mixed", "float64"), default="int32")
    parser.add_argument("--items", type=int, default=1_000_000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--storage", choices=("resident", "compressed"), default="resident")
    parser.add_argument("--chunk", type=int, default=1_000_000)
    parser.add_argument("--block", type=int, default=15625)
    parser.add_argument("--random", action="store_true")
    parser.add_argument("--jit", action="store_true")
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--target-ms", type=float, default=50)
    args = parser.parse_args()
    if min(args.items, args.workers, args.chunk, args.block, args.samples, args.target_ms) <= 0:
        parser.error("sizes, workers and sampling settings must be positive")
    if args.block > args.chunk or args.workers > (os.cpu_count() or 1):
        parser.error("block exceeds chunk, or workers exceed available CPUs")
    package = args.package.resolve()
    sys.path[:0] = [
        str(package),
        *(str(p.resolve()) for p in args.dependency_path),
        sysconfig.get_path("purelib"),
        str(Path(__file__).resolve().parents[1]),
    ]
    import numpy as np
    from qualification.measurement import Settings, timed, warm_samples

    import blosc2

    for location in (blosc2.__file__, blosc2.blosc2_ext.__file__):
        if not Path(location).resolve().is_relative_to(package):
            raise RuntimeError(f"Import escaped the selected package: {location}")
    blosc2.set_nthreads(args.workers)
    rng = np.random.default_rng(42)
    arrays = {}
    for index, name in enumerate(("x", "y")):
        dtype = (
            "uint32" if args.dtype == "mixed" and index else "int32" if args.dtype == "mixed" else args.dtype
        )
        if args.random:
            values = (
                rng.random(args.items)
                if dtype == "float64"
                else rng.integers(0, 2**31, args.items, dtype=dtype)
            )
        elif dtype == "float64":
            values = np.linspace(index, index + 1, args.items, dtype=dtype)
        else:
            values = np.arange(index, index + args.items, dtype=dtype)
        arrays[name] = values
    mapped = arrays["x"] + arrays["y"]
    expected = getattr(mapped, args.operation)()
    del mapped
    cparams = blosc2.CParams(
        codec=blosc2.Codec.BLOSCLZ,
        clevel=5,
        typesize=arrays["x"].itemsize,
        nthreads=args.workers,
        filters=[blosc2.Filter.SHUFFLE, blosc2.Filter.BYTEDELTA],
    )
    inputs = (
        {
            name: blosc2.asarray(value, chunks=(args.chunk,), blocks=(args.block,), cparams=cparams)
            for name, value in arrays.items()
        }
        if args.storage == "compressed"
        else arrays
    )
    record = {
        **vars(args),
        "package": str(package),
        "dependency_path": [str(p) for p in args.dependency_path],
        "direct_c": str(args.direct_c) if args.direct_c else None,
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "blosc2_version": blosc2.__version__,
        "extension_sha256": hashlib.sha256(Path(blosc2.blosc2_ext.__file__).read_bytes()).hexdigest(),
    }
    with blosc2.jit_options(jit=True) if args.jit else contextlib.nullcontext():
        started = time.perf_counter_ns()
        expr = blosc2.lazyexpr("x + y", inputs)
        call = getattr(expr, args.operation)
        try:
            result = call()
        except Exception as error:
            record["error"] = f"{type(error).__name__}: {error}"
        else:
            cold_ns = time.perf_counter_ns() - started
            actual = np.asarray(result)
            assert actual.dtype == np.asarray(expected).dtype
            np.testing.assert_allclose(actual, expected, rtol=2e-6 if actual.dtype.itemsize == 4 else 1e-12)
            settings = Settings(samples=args.samples, target_ms=args.target_ms)
            _, first_ns = timed(call)
            samples = warm_samples(call, first_ns, settings, time.monotonic() + 300)
            record.update(
                cold_ns=cold_ns,
                samples=samples,
                median_ns=statistics.median(s["per_call_ns"] for s in samples),
                result_hex=actual.tobytes().hex(),
                dtype=actual.dtype.str,
                report=getattr(expr, "_native_execution_report", None),
            )
    record["peak_rss"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if args.direct_c:
        with tempfile.TemporaryDirectory(prefix="compute-reduction-") as temporary:
            paths = [Path(temporary) / name for name in ("x", "y")]
            for path, values in zip(paths, arrays.values(), strict=True):
                values.tofile(path)
            command = [
                str(args.direct_c.resolve()),
                args.operation,
                args.dtype,
                str(args.items),
                str(args.workers),
                args.storage,
                str(args.samples),
                str(args.chunk),
                str(args.block),
                "jit" if args.jit else "interpret",
                *(str(p) for p in paths),
            ]
            native = json.loads(subprocess.check_output(command, text=True))
            if args.storage == "compressed":
                assert native["input_cbytes"] == [a.schunk.cbytes for a in inputs.values()]
            native_result = np.frombuffer(
                bytes.fromhex(native["result_hex"]), dtype=np.asarray(expected).dtype
            )[0]
            np.testing.assert_allclose(native_result, expected, rtol=1e-12)
            record["direct_c_result"] = native
    print(json.dumps(record, sort_keys=True))


if __name__ == "__main__":
    main()
