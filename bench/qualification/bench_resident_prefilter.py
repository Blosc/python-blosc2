"""Compare serial and parallel executions of one C-Blosc2 resident schedule."""

import argparse
import hashlib
import json
import random
import runpy
import statistics
import tempfile
import time
from pathlib import Path

import numexpr as ne
import numpy as np

import blosc2
from blosc2.native_graph import prepare_resident


def timed(call):
    start = time.perf_counter_ns()
    result = call()
    return result, time.perf_counter_ns() - start


def compare(inputs, expected, schedule, workers, explicit, samples, seed, expression):
    outputs = {
        name: np.empty_like(expected) if explicit else None for name in ("serial", "parallel", "numexpr")
    }
    for out in outputs.values():
        if out is not None:
            out.fill(0)

    def serial():
        return schedule.execute(inputs, out=outputs["serial"], workers=1)

    def parallel():
        return schedule.execute(
            inputs, out=outputs["parallel"], workers=workers, max_worker_scratch=64 * 1024**2
        )

    def numexpr():
        return ne.evaluate(expression, local_dict=inputs, out=outputs["numexpr"]), {"route": "numexpr"}

    operations = {"serial": serial, "parallel": parallel, "numexpr": numexpr}
    first = {}
    for name, operation in operations.items():
        (result, report), elapsed = timed(operation)
        np.testing.assert_array_equal(result, expected)
        if explicit:
            assert result is outputs[name]
        first[name] = {"ns": elapsed, "report": report}
        del result
        for _ in range(3):
            result, report = operation()
            del result
    times = {name: [] for name in operations}
    reports = {}
    rng = random.Random(seed)
    for _ in range(samples):
        order = list(operations)
        rng.shuffle(order)
        for name in order:
            value, elapsed = timed(operations[name])
            result, report = value
            times[name].append(elapsed)
            reports[name] = report
            del result, value
    for operation in operations.values():
        result, _ = operation()
        np.testing.assert_array_equal(result, expected)
        del result
    return {
        "explicit_output": explicit,
        "first_execution": first,
        "samples_ns": times,
        "medians_ms": {name: statistics.median(values) / 1e6 for name, values in times.items()},
        "reports": reports,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=int, nargs="+", default=[1000000, 8000000])
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--samples", type=int, default=31)
    parser.add_argument("--expr", default="(x**2 - 1)")
    parser.add_argument("--jit", choices=["auto", "off", "tcc", "cc"], default="auto")
    parser.add_argument("--out", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.samples < 1 or args.threads < 1 or any(n < 1 for n in args.items):
        parser.error("Counts must be positive")
    benchmark = runpy.run_path(str(Path(__file__).resolve().parents[1] / "menudet-engines.py"))
    blosc2.set_nthreads(args.threads)
    ne.set_num_threads(args.threads)
    rows = []
    result = {
        "package": blosc2.__file__,
        "extension": blosc2.blosc2_ext.__file__,
        "extension_sha256": hashlib.sha256(Path(blosc2.blosc2_ext.__file__).read_bytes()).hexdigest(),
        "expression": args.expr,
        "requested_jit": args.jit,
        "threads": args.threads,
        "rows": rows,
        "limitations": [
            "Local timing only. NumExpr provides an independent reference.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for size in args.items:
        inputs, expected = benchmark["build_operands"](size, "numpy", "float64", expression=args.expr)
        with tempfile.TemporaryDirectory(prefix="resident-prefilter-bench-") as cache:
            with blosc2.jit_options(
                jit=None if args.jit == "auto" else args.jit != "off",
                jit_backend=args.jit if args.jit in ("cc", "tcc") else None,
                cache_dir=cache,
            ):
                prepared, preparation = timed(
                    lambda inputs=inputs: prepare_resident(args.expr, inputs, optimization="aggressive")
                )
                if prepared is None:
                    raise RuntimeError("Resident admission failed")
                schedule = prepared[2]
                has_jit = getattr(schedule, "kernel", prepared[1]).has_jit
                if args.jit in ("cc", "tcc") and not has_jit:
                    raise RuntimeError("Required JIT capability unavailable")
                row = compare(
                    inputs, expected, schedule, args.threads, args.out, args.samples, 42, args.expr
                )
                row.update(size=size, preparation_ns=preparation, has_jit=has_jit)
                rows.append(row)
                med = row["medians_ms"]
                print(
                    f"{size:>9} serial={med['serial']:.3f} parallel={med['parallel']:.3f} "
                    f"NumExpr={med['numexpr']:.3f} ms",
                    flush=True,
                )
                args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
