# Optimization tips benchmarks

Small, self-contained scripts backing the tips in
[`doc/guides/optimization_tips.md`](../../doc/guides/optimization_tips.md). Each
script times a "naive" idiom against the recommended one, measures peak memory for
both, prints the numbers, and (re)writes its plot to `doc/guides/optim_tips/`.

Run one directly:

```
python tip_01_constructors.py
```

The numeric prefix in a script's filename is a stable ID, not a position: new
tips take the next free number, regardless of where their section is inserted
in the guide (whose sections are deliberately unnumbered).

Each `naive()`/`tip()` variant runs in its own fresh subprocess (see `common.py`),
so timings and peak-memory readings aren't skewed by whichever variant happens to
run first in the same process. Re-running a script regenerates its PNG in place;
commit the updated PNG alongside any script change so the guide stays in sync.

Tip 10b times the scattered reads from tip 6 with 1, 4 and 8 processes.
Run `python tip_10b_mmap_scattered.py` for local timings. Add `--separate-files`
to give each process an identical copy of the file. Use `--compare-sizes` to
time both access patterns on tip 10's random array with eight readers.
The workers open the files, start together and repeat the same reads in
both modes. Each trial divides regular I/O wall time by mmap wall time.
The script reports the median speedup over 12 paired trials.

To regenerate the two-machine chart, run the first two commands on the
respective machines, then collect both JSON files on one machine for plotting.

```sh
python tip_10b_mmap_scattered.py --label "Apple M2" --output /tmp/m2.json
python tip_10b_mmap_scattered.py --label "Apple M4 Pro" --output /tmp/m4pro.json
python tip_10b_mmap_scattered.py --plot /tmp/m2.json /tmp/m4pro.json
```

Tip 11 is a qualification experiment rather than a two-arm recommendation. It
compares a public `@menudet` integer hash, two explicitly internal
legacy controls, a serial Menudet materialization control, and NumPy PCG64 staging
(different sampling semantics). It
defaults to 200M items and system CC; use `--plot` to regenerate its PNG explicitly:

```sh
python tip_11_dsl_random.py --compiler cc --output tip11-results.json --plot
```

See [decorator contracts and 200M qualification](../../plans/menudet-api.md) and the
[native-build investigation](../../plans/tip11-parallel-qualification.md).
Do not publish its hash measurements as `blosc2.random` performance.
