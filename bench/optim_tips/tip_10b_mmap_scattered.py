#######################################################################
# Copyright (c) 2019-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#######################################################################

"""Run tip 6's scattered reads concurrently. See README.md for plotting across hosts."""

import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np

import blosc2

ROWS, COLS, CHUNK = 200_000, 500, 500
READS = 8_000
READERS = (1, 4, 8)
PAIRS = 12
# Each reader draws the same starts as tip 6, or samples tip 10's random array.
# Values are the number of reads and the exclusive upper bound on the starting row.
CASES = {"scattered": (READS, ROWS - CHUNK), "small": (READS, 400_000 - 5), "large": (300, 400_000 - 2000)}


def _build(path):
    cols = blosc2.arange(COLS, dtype=np.float64)
    rows = blosc2.arange(0, ROWS * 0.001, 0.001, dtype=np.float64, shape=(ROWS, 1))
    (rows + cols).compute(chunks=(CHUNK, COLS), urlpath=str(path), mode="w")


def _init_worker(barrier):
    global _start
    _start = barrier


def _read(path, index, mapped, case):
    # Every reader repeats its own sequence for both modes.
    count, stop = CASES[case]
    starts = np.random.default_rng(1 + index).integers(0, stop, size=count)
    a = blosc2.open(str(path), mode="r", **({"mmap_mode": "r"} if mapped else {}))
    total = 0.0
    _start.wait()
    cpu = time.process_time()
    start = time.perf_counter()
    if case == "large":
        for i in starts:
            total += a[i : i + 2000].sum()
    else:
        for i in starts:
            total += a[i : i + 5, :50].sum()
    end = time.perf_counter()
    return start, end, time.process_time() - cpu, total


def _wave(pool, paths, mapped, case):
    jobs = [pool.submit(_read, path, i, mapped, case) for i, path in enumerate(paths)]
    starts, ends, cpu, sums = zip(*(job.result() for job in jobs), strict=True)
    return max(ends) - min(starts), sum(cpu), sums


def _measure(paths, case="scattered"):
    ctx = mp.get_context("spawn")
    n = len(paths)
    barrier = ctx.Barrier(n, timeout=60)
    with ProcessPoolExecutor(n, mp_context=ctx, initializer=_init_worker, initargs=(barrier,)) as pool:
        # Warm the workers and the page cache, then alternate which mode runs first.
        for mapped in (False, True):
            _wave(pool, paths, mapped, case)
        pairs = []
        for rep in range(PAIRS):
            order = (False, True) if rep % 2 == 0 else (True, False)
            results = {m: _wave(pool, paths, m, case) for m in order}
            io, cpu_io, sums = results[False]
            mm, cpu_mm, sums_mm = results[True]
            if sums != sums_mm:
                raise RuntimeError("The two read modes returned different sums")
            pairs.append((io, mm, io / mm, 1 - cpu_mm / cpu_io))
    io, mm, speedup, saved = map(median, zip(*pairs, strict=True))
    print(
        f"{case:9}  readers={n}  regular {io:.3f}s  mmap {mm:.3f}s  "
        f"speedup {speedup:.2f}×  CPU saved {saved:.1%}"
    )
    return speedup


def _benchmark(separate):
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "shared.b2nd"
        _build(path)
        # Read the file once before starting workers. Optionally give each an identical copy.
        data = path.read_bytes()
        paths = [path] * max(READERS)
        if separate:
            for i in range(1, len(paths)):
                paths[i] = path.with_name(f"reader-{i}.b2nd")
                paths[i].write_bytes(data)
        del data
        return [_measure(paths[:n]) for n in READERS]


def _compare_sizes():
    # Keep the array and timing method fixed while changing the access pattern.
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "random.b2nd"
        data = np.random.default_rng(0).random((400_000, 100))
        blosc2.asarray(data, urlpath=str(path), mode="w")
        del data
        for case in ("small", "large"):
            _measure([path] * max(READERS), case)


def _plot(files):
    import matplotlib.pyplot as plt
    from common import COLOR_NAIVE, COLOR_TIP, GRID, INK, MUTED, OUT_DIR

    fig, ax = plt.subplots(figsize=(8, 3.4))
    x = np.arange(len(READERS))
    width = 0.72 / len(files)
    for i, file in enumerate(files):
        series = json.loads(file.read_text())
        centers = x + (i - (len(files) - 1) / 2) * width
        bars = ax.bar(
            centers,
            series["speedup"],
            width * 0.92,
            label=series["label"],
            color=(COLOR_NAIVE, COLOR_TIP)[i],
        )
        ax.bar_label(
            bars,
            fmt="%.2f×",
            padding=5,
            fontsize=10,
            color=INK,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5},
        )
    ax.set_title(f"{READS:,} scattered 2 KB reads per process, warm cache", fontsize=11, color=INK)
    ax.set_xticks(x, ["1 reader", "4 readers", "8 readers"])
    ax.set_ylabel("mmap speedup over regular I/O", color=INK, fontsize=9)
    ax.axhline(1, color=MUTED, linestyle="--", linewidth=1, zorder=0)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.18)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.legend(loc="upper left", ncols=len(files), frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    output = OUT_DIR / "tip_10b_mmap_scattered.png"
    fig.savefig(output, dpi=150)
    print(f"Plot saved to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", default="Local machine", help="machine name in the chart")
    parser.add_argument("--output", type=Path, help="save the three median speedups as JSON")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--compare-sizes", action="store_true", help="time both access patterns on tip 10's array"
    )
    mode.add_argument("--separate-files", action="store_true", help="use one file copy per reader")
    mode.add_argument("--plot", type=Path, nargs="+", help="plot one or two saved results without timing")
    args = parser.parse_args()
    if args.output and (args.plot or args.compare_sizes):
        parser.error("--output is for runs with 1, 4 and 8 readers")
    if args.plot:
        if len(args.plot) > 2:
            parser.error("--plot accepts one or two results")
        _plot(args.plot)
    elif args.compare_sizes:
        _compare_sizes()
    else:
        speedup = _benchmark(args.separate_files)
        if args.output:
            args.output.write_text(json.dumps({"label": args.label, "speedup": speedup}) + "\n")
