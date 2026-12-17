"""Time raw BF16 and Blosc2LZ on the Qwen2.5-7B layer 0 MLP down projection.

Run with a BF16/Blosc2LZ-enabled Python-Blosc2 build and NumPy (or ml_dtypes for BF16):

    python bench/linalg-qwen-blosc2lz.py
    python bench/linalg-qwen-blosc2lz.py --secondary-codecs
    python bench/linalg-qwen-blosc2lz.py --weights /path/to/qwen.bf16 --threads 4

The first run downloads only the 129.5 MiB matrix into qwen.bf16 in the current
directory. Later runs use the SHA-256-verified copy offline. You can also export
model.layers.0.mlp.down_proj.weight as contiguous little-endian BF16 words from
the pinned Qwen/Qwen2.5-7B revision below and pass the file with --weights.

Timings are warm medians. Encode and decode include in-memory b2nd allocation.
Matmul includes allocating and encoding the BF16 output. X and Y always use Blosc2LZ.
The weight-first calls use 256-feature output chunks. The batch-first call uses
the public output defaults. The backend, workers and output grid identify each route.
"""

import argparse
import hashlib
import platform
import shutil
import statistics
import tempfile
import time
import urllib.request
from functools import partial
from pathlib import Path

import numpy as np

import blosc2

SHAPE = (3584, 18944)
REVISION = "d149729398750b98c0af14eb82c78cfe92750796"
SHARD = f"https://huggingface.co/Qwen/Qwen2.5-7B/resolve/{REVISION}/model-00001-of-00004.safetensors"
# The pinned safetensors header gives this absolute start and the BF16 shape above.
START = 1090011296
SIZE = 2 * SHAPE[0] * SHAPE[1]
SHA256 = "0a78c49969276dc140240a562db64368a2c58e9ee8a2549fe46e0bbcc16ef132"


def check_weights(path):
    if path.stat().st_size != SIZE:
        raise ValueError(f"{path} must contain exactly {SIZE:,} raw BF16 bytes")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError(f"{path} has the wrong SHA-256 for the pinned Qwen down projection")


def ensure_weights(path):
    if path.exists():
        check_weights(path)
        return
    span = f"{START}-{START + SIZE - 1}"
    request = urllib.request.Request(
        SHARD + "?download=true&tensor=down_proj",
        headers={"Range": f"bytes={span}", "Accept-Encoding": "identity"},
    )
    print(f"Downloading {SIZE / 2**20:.1f} MiB to {path} ...", flush=True)
    with urllib.request.urlopen(request, timeout=90) as response:
        if response.status != 206 or not response.headers.get("Content-Range", "").startswith(
            f"bytes {span}/"
        ):
            raise ValueError("The server did not return the requested tensor byte range")
        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            tmp = Path(directory) / "weights.bf16"
            with tmp.open("wb") as stream:
                shutil.copyfileobj(response, stream)
            check_weights(tmp)
            tmp.replace(path)


def timed(call, repeat):
    samples = []
    for i in range(repeat + 1):
        start = time.perf_counter()
        result = call()
        elapsed = time.perf_counter() - start
        if i:
            samples.append(elapsed)
        if i < repeat:
            del result
    return statistics.median(samples), result


def probe_secondary_codecs(w, weight, blosc2lz):
    """Measure native per-chunk secondary compression against Blosc2LZ at the same level."""
    store = partial(blosc2.asarray, w, chunks=weight.chunks, blocks=weight.blocks, contiguous=True)
    codecs = (blosc2.Codec.LZ4, blosc2.Codec.BLOSCLZ, blosc2.Codec.ZSTD)
    available = blosc2.compressor_list()
    print(f"  Native secondary compression on {weight.schunk.nchunks} Blosc2LZ chunks")
    for level in (1, 5, 9):
        params = dict(blosc2lz, clevel=level)
        baseline = store(cparams=dict(params, second_codec=None)).schunk.cbytes
        for codec in codecs:
            if codec not in available:
                continue
            chained = store(cparams=dict(params, second_codec=codec))
            if chained.cparams.second_codec != codec:
                raise RuntimeError("Rebuild the Python extension with second_codec support")
            np.testing.assert_array_equal(w.view("u2"), chained[:].view("u2"))
            saved = baseline - chained.schunk.cbytes
            print(f"    {codec.name:7} clevel={level}  {saved:,} bytes saved ({saved / baseline:.2%})")
            del chained
    print("  Matmul timings use the original Blosc2LZ weights.")


def benchmark(args):
    if getattr(blosc2.Codec, "BLOSC2LZ", None) not in blosc2.compressor_list():
        raise SystemExit("Install a Python-Blosc2 build linked to C-Blosc2 with the Blosc2LZ codec enabled.")
    try:
        dtype = np.bfloat16
    except AttributeError:
        from ml_dtypes import bfloat16 as dtype

    ensure_weights(args.weights)
    m, k = SHAPE
    w = np.memmap(args.weights, dtype="<u2", mode="r", shape=SHAPE).astype("=u2", copy=False).view(dtype)
    batch = args.batch
    activations = np.random.default_rng(42).standard_normal((batch, k), dtype=np.float32).astype(dtype)
    blosc2lz = {"codec": blosc2.Codec.BLOSC2LZ, "clevel": 1, "nthreads": args.threads}
    raw = {"codec": blosc2.Codec.LZ4, "clevel": 0, "nthreads": args.threads}
    x = blosc2.asarray(activations[0], chunks=(2048,), blocks=(256,), cparams=blosc2lz)
    X = blosc2.asarray(activations, chunks=(batch, 2048), blocks=(batch, 256), cparams=blosc2lz)
    # Check every batch row against FP64 at features spread across the full matrix.
    features = np.linspace(0, m - 1, 32, dtype=int)
    reference = activations.astype("f8") @ w[features].astype("f8").T
    print(f"{platform.platform()} | Python {platform.python_version()} | NumPy {np.__version__}")
    print(f"Python-Blosc2 {blosc2.__version__} | C-Blosc2 {blosc2.blosclib_version}")
    print(f"W={SHAPE}, batch={batch}, requested workers={args.threads}, median of {args.repeat} warm calls")
    print("Codec GB/s uses logical BF16 input size. All activations and results use Blosc2LZ.")
    for name, cp in (("raw BF16", raw), ("Blosc2LZ", blosc2lz)):
        encode, weight = timed(
            partial(blosc2.asarray, w, chunks=(256, k), blocks=(32, k), cparams=cp, contiguous=True),
            args.repeat,
        )
        decode, decoded = timed(partial(weight.__getitem__, slice(None)), args.repeat)
        np.testing.assert_array_equal(w.view("u2"), decoded.view("u2"))
        del decoded
        print(f"\n{name} weights: {weight.schunk.cbytes / 2**20:.3f} MiB")
        print(
            f"  encode {encode * 1000:.2f} ms ({SIZE / encode / 1e9:.2f} GB/s)"
            f"   decode {decode * 1000:.2f} ms ({SIZE / decode / 1e9:.2f} GB/s)"
        )
        if args.secondary_codecs and name == "Blosc2LZ":
            probe_secondary_codecs(w, weight, blosc2lz)
        cases = (
            ("GEMV W @ x", weight, x, {"chunks": (256,), "blocks": (64,)}, reference[:1]),
            (
                "GEMM W @ X.T",
                weight,
                X,
                {"transpose_b": True, "chunks": (256, batch), "blocks": (64, batch)},
                reference,
            ),
            ("projection X @ W.T", X, weight, {"transpose_b": True}, reference),
        )
        for label, left, right, options, expected in cases:
            elapsed, result = timed(
                partial(blosc2.matmul, left, right, cparams=blosc2lz, **options), args.repeat
            )
            values = np.atleast_2d(result[:].T) if left is weight else result[:]
            np.testing.assert_allclose(values[:, features].astype("f4"), expected, rtol=0.004, atol=0.001)
            if result.dtype != np.dtype(dtype) or result.schunk.cparams.codec != blosc2.Codec.BLOSC2LZ:
                raise RuntimeError("The projection did not produce stored Blosc2LZ BF16 output")
            report = getattr(result, "_native_execution_report", None)
            if not report or not report["route"].startswith("native-bf16-"):
                raise RuntimeError("The projection did not reach native BF16 matmul")
            gflops = 2 * m * k * len(expected) / elapsed / 1e9
            print(
                f"  {label:20} {elapsed * 1000:8.3f} ms  {gflops:6.1f} GFLOP/s   backend={report['backend']}, {report['workers']} workers,"
                f" chunks={result.chunks}, fused blocks={report['fused_blocks']}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--weights", type=Path, default=Path("qwen.bf16"), help="local BF16 file or download target"
    )
    parser.add_argument("--threads", type=int, default=min(8, blosc2.nthreads), help="requested workers")
    parser.add_argument("--batch", type=int, default=32, help="activation rows for GEMM")
    parser.add_argument("--repeat", type=int, default=5, help="warm calls per case")
    parser.add_argument(
        "--secondary-codecs",
        action="store_true",
        help="measure native LZ4, BloscLZ and Zstd after Blosc2LZ at levels 1, 5 and 9",
    )
    args = parser.parse_args()
    if min(args.threads, args.batch, args.repeat) < 1:
        parser.error("--threads, --batch and --repeat must be positive")
    benchmark(args)
