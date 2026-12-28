"""Balanced fresh-process comparisons of the installed C replay on the real projection."""

import argparse
import json
import random
import statistics
import subprocess
from pathlib import Path

from linalg_views import thread_environment

rng = random.Random(582)
arms = {"raw": "raw", "raw2": "raw", "fused": "fused", "buffered": "buffered", "lz4": "lz4", "fp32": "fp32"}


def sample(args, fixture, arm, n, storage="ram", dest="fp32", repeats=7, *, replay=None):
    return json.loads(
        subprocess.check_output(
            [
                str((replay or args.replay).resolve()),
                "bf16",
                str(args.fixtures / fixture),
                arm,
                str(n),
                str(repeats),
                storage,
                dest,
            ],
            env=thread_environment(n),
        )
    )


def report(cells):
    result = {
        name: round(statistics.median(d["median_ms"] for d in samples), 4) for name, samples in cells.items()
    }
    comparisons = [("raw2", "raw"), ("fused", "raw"), ("fused", "buffered")]
    comparisons.extend(
        (arm, f"widen-{arm}") for arm in ("raw", "buffered", "fused") if f"widen-{arm}" in cells
    )
    for a, b in comparisons:
        ratios = [x["median_ms"] / y["median_ms"] for x, y in zip(cells[a], cells[b], strict=True)]
        result[a + "/" + b] = [
            round(statistics.median(ratios), 4),
            round(
                sorted(statistics.median(rng.choices(ratios, k=len(ratios))) for _ in range(4000))[3800], 4
            ),
        ]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument(
        "--widening-replay", type=Path, help="matched C replay built with HAVE_APPLE_BFDOT=OFF"
    )
    args = parser.parse_args()
    variants = dict(arms)
    if args.widening_replay:
        variants.update({f"widen-{arm}": arm for arm in ("raw", "buffered", "fused")})
    args.results.mkdir(parents=True, exist_ok=True)
    for n in [1, 8]:
        cells = {a: [] for a in variants}
        orders = []
        for _ in range(16):
            order = list(variants)
            rng.shuffle(order)
            orders.extend((order, order[::-1]))
        for order in orders:
            for a in order:
                widening = a.startswith("widen-")
                d = sample(
                    args, "qwen", variants[a], n, replay=args.widening_replay if widening else args.replay
                )
                if args.widening_replay:
                    assert d["bfdot_available"] == (not widening)
                if variants[a] == "fused":
                    assert d["fused_blocks"] == 112
                    assert d["decoded_bytes"] == 0
                cells[a].append(d)
            for prefix in ("", "widen-") if args.widening_replay else ("",):
                assert len({cells[prefix + arm][-1]["digest"] for arm in ("raw", "buffered", "fused")}) == 1
            (args.results / f"pairs-{n}.json").write_text(json.dumps(cells))
        print(n, report(cells), flush=True)
    with (args.results / "sweep.jsonl").open("w") as out:
        for f in ["random", "correlated", "cache", "high-escape", "qwen"]:
            for n in [1, 8]:
                for storage, dest in (
                    [("file", "fp32"), ("ram", "stored")] if f == "qwen" else [("ram", "fp32")]
                ):
                    for arm in ["raw", "lz4", "buffered", "fused", "fp32"]:
                        d = sample(args, f, arm, n, storage, dest)
                        print(
                            json.dumps(dict(fixture=f, threads=n, storage=storage, dest=dest, **d)), file=out
                        )


if __name__ == "__main__":
    main()
