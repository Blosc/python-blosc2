Announcing Python-Blosc2 4.18.0
===============================

Python-Blosc2 4.18.0 exposes the new Blizz adaptive codec from C-Blosc2 3.10.1,
adds the ``b2info`` CLI for instant container inspection, trims core runtime
dependencies and wheel sizes, and adds a memory-mapped storage guide.

- **Blizz 1.0.0beta1 codec (``Codec.BLIZZ``).** Opt-in built-in adaptive
  lossless codec (ID 6) that handles filtering internally (byte shuffle, byte
  shuffle + ByteDelta, or bitshuffle per block) and supports lossless BF16
  packing at levels 1–5. Python-Blosc2 automatically configures unsplit blocks
  and no outer filters for Blizz, and C-Blosc2 3.10.1 adds parallel Blizz block
  assembly for tiled B2ND writes. Readers need Python-Blosc2 >= 4.18
  (C-Blosc2 >= 3.10) to decompress Blizz-encoded data.

- **C-Blosc2 3.10.1 bundled.** Includes BloscLZ 2.7.2 and parallel
  decompression/STUNE speedups, big-endian (``s390x``) and strict-alignment
  fixes, and security/robustness improvements for frame and metalayer parsing.

- **Lighter core dependencies and smaller wheels.** ``pydantic``,
  ``httpx[http2]``, and ``rich`` are no longer required core dependencies. Use
  ``pip install "blosc2[remote]"`` for remote Caterva2/HTTP access. Native and
  WASM wheels are also significantly smaller while keeping C-Blosc2 headers and
  libraries available in native wheels.

- **New ``b2info`` command-line tool.** Quickly inspect ``.b2nd``,
  ``.b2frame``, ``.b2d``, and ``.b2z`` containers without decompressing data,
  with optional ``--tree``, ``--attrs``, and ``--json`` output.

- **Memory-mapped storage guide.** New documentation covering ``mmap_mode``,
  double-partition alignment, concurrency, and memory profiling.

Install it with::

    pip install blosc2 --upgrade   # if you prefer wheels
    conda install -c conda-forge python-blosc2 mkl  # if you prefer conda and MKL

For more info, see the release notes at:

https://github.com/Blosc/python-blosc2/releases/tag/v4.18.0

What is Python-Blosc2?
----------------------

Python-Blosc2 is a high-performance compressor, compute engine, and format
for binary data containers that are portable and open-source. It comes with
a lazy expression engine allowing for complex calculations on compressed data,
whether stored in memory, on disk, or over the network (e.g., via
`Caterva2 <https://github.com/ironArray/Caterva2>`_).  It is especially
optimized for storing and retrieving data from N-dimensional arrays (`NDArray`)
and columnar tables (`CTable`), bringing a query/indexing layer too.  The main
use case is fast, compressed, out-of-core numerical data — especially when data
is too large to fit comfortably in RAM.

More info: https://www.blosc.org/python-blosc2/getting_started/overview.html


Sources repository
------------------

The sources and documentation are managed through GitHub services at:

https://github.com/Blosc/python-blosc2

Python-Blosc2 is distributed using the BSD license, see
https://github.com/Blosc/python-blosc2/blob/main/LICENSE.txt
for details.

Mastodon feed
-------------

Follow https://fosstodon.org/@Blosc2 to get informed about the latest
developments.

Enjoy!

- Blosc Development Team
  Compress Better, Compute Bigger
