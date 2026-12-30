# Working with memory-mapped (mmap) containers

When reading Blosc2 containers, enabling `mmap_mode="r"` reads data by
memory-mapping the file. This mode reads the compressed chunks through
OS-managed pages, rather than copying the chunks to intermediate buffers.
Opening containers through mmap is generally recommended for workloads with
random read patterns and/or concurrent read-only access. This guide
summarizes how mmap works in Blosc2, and related benchmarks.

## How mmap reads work

With an on-disk container, Blosc2 can process data in chunks without
loading the whole dataset into RAM. For example, a machine with 16 GB of
RAM can open a 100 GB container and read individual chunks without loading
all 100 GB. This is supported by both regular file I/O and mmap.

When chunks are read through regular I/O, the compressed data is copied into
an intermediate buffer via the `read` syscall. With mmap, we can instead
access the chunks by creating a mapping to the OS-managed pages:

```python
# Regular I/O
arr = blosc2.open(path)

# Mmap
arr = blosc2.open(path, mmap_mode="r")
```

![mmap.png](mmap.png)

The created mapping associates a range of virtual addresses with the
compressed data. Creating the mapping does not immediately load the entire
file into memory; instead the corresponding pages are loaded to the page
cache as needed on access. The mapping covers a fixed initial range; if a
file grows past that range, the mapping must be extended or replaced to
cover the new bytes.

## Modes

Four `mmap_mode` options can be used for memory mapping:

| `mmap_mode` | Can read? | Can modify in-memory? | Changes saved to file? | Use case |
| --- | --- | --- | --- | --- |
| `"r"` | Yes | No | No | Read an existing file. |
| `"c"` | Yes | Yes | No | Copy-on-write: make purely in-memory changes. |
| `"r+"` | Yes | Yes | Yes | Update or append to an existing file. |
| `"w+"` | Yes | Yes | Yes | Create or overwrite an existing file; specified in constructor. |

```{tip}
For `SChunk` and `NDArray`, `mmap_mode` overrides the separate `mode` argument.
`BatchArray`, `CTable` and general data stores (`EmbedStore`, `DictStore`, and
`TreeStore`) support only read-only memory mapping: use `mmap_mode="r"` together
with `mode="r"`. `mmap_mode="r"` with any other `mode` argument leads to a
`ValueError`.
```

```{tip}
Memory mapping requires a path to a contiguous file. To create a mapped file,
use `mmap_mode="w+"` in a constructor; `blosc2.open(..., mmap_mode="w+")` raises
`ValueError`.
```

When using a writable mode (`r+`, `w+`, `c`), the `initial_mapping_size` can be
optionally used to specify the mapping's initial size. It is recommended to use
this to reserve the maximum address space expected for the compressed file. This
is because a memory-mapped file extending beyond its initial mapping size
requires the file to be remapped, which can be costly for performance.

```{note}
On Windows, a file's size matches the size of corresponding mappings. For
example, with a 1 GB mapping and only 60 MB of compressed data, the file may
report a size of 1 GB while it is mapped. When Blosc2 releases the mapping, it
trims the unused space. In our example, this leaves a file of about 60 MB.
```

For more details on mmap modes, `initial_mapping_size`, and other container
parameters, see [`storage.py`](https://github.com/Blosc/python-blosc2/blob/main/src/blosc2/storage.py).

## Memory profiling for standard vs. mmap reads

This benchmark measures read time and peak memory while making 8,000
scattered slice reads with each opening mode:

![open(mmap_mode='r') vs plain open()](optim_tips/tip_06_mmap_read.png)

In this case, `mmap_mode="r"` was about 1.2x faster than regular I/O.
However, its reported memory peak was much higher. This is because the
measurement includes process RSS, which counts the mapped pages a
process has accessed. Regular file I/O reads those same cached pages
into a process buffer, but the cached pages are not counted in the
reader’s RSS.

This test uses one reader. See [Concurrency with mmap](#concurrency-with-mmap)
for the same access pattern with up to eight readers.

The {ref}`Optimization Tips <memory-map-read-only-opens>` guide
explains the result, and [`tip_06_mmap_read.py`](https://github.com/Blosc/python-blosc2/blob/main/bench/optim_tips/tip_06_mmap_read.py)
contains the benchmark.

## Chunk and block sizing for mmap

Arrays in Blosc2 have a double-partition, by which arrays are initially
split into chunks, and those chunks are split into blocks. Blocks are
sized to fit CPU caches, and are the individual units of decompression.
For the same-sized read, decompressing less blocks generally means
less work. With that said, aligning reads with blocks and chunks (as
opposed to having the reads cross boundaries) is good practice.

The {ref}`Optimization Tips <align-your-reads-with-the-double-partition>` guide benchmarks how
read time is affected by keeping reads aligned to the double-partition.
However, the benchmark was recorded with regular I/O instead of mmap.

For mmap reads, keeping reads aligned still matters. The following chart
shows how crossing blocks increases mmap read time on different block
sizes. It was recorded on an AMD Ryzen™ AI 7 PRO 350 machine, with fixed
sizes for read requests, chunks and the array itself:

![mmap-block-locality.png](mmap_block_locality.png)

In this run, reading across block boundaries leads to a 1.8-2x penalty
in wall time, compared to staying aligned with blocks. The penalty
increases when block size increases. The measured times account for the
combined cost of mapped-file access and decompression work, although it
does not separate them. See [`mmap_block_locality.py`](https://github.com/Blosc/python-blosc2/blob/main/bench/mmap_block_locality.py) to reproduce.

## Concurrency with mmap

Blosc2 supports these situations when sharing a file across processes:

| Situation | Access pattern | Mechanism | Availability | Mmap support |
| --- | --- | --- | --- | --- |
| Concurrent read-only readers | Multiple processes read an unchanged file | No coordination needed | Default | Yes |
| SWMR (single writer, multiple readers) | One process writes while others follow changes | Readers re-sync on access or with `refresh()` | Default | Not recommended |
| Locking | Multiple coordinated writers or readers | Sidecar file locks coordinate operations | Optional | No |

Memory-mapped readers do not follow mutations to container metadata reliably,
and so memory-mapping should be used cautiously with SWMR. Growth is one
example of this: Blosc2's `refresh()` function (for refreshing cached
container state) does not extend mappings to cover newly appended bytes.
In addition, memory-mapping cannot be combined with locking. See
[Sharing Containers Across Processes](sharing_across_processes.md) for more
details on concurrency options.

```{tip}
Passing `locking=True` with `mmap_mode` raises `ValueError`, while the
global variable `BLOSC_LOCKING` is ignored for mapped containers.
```

For concurrent reads of an unchanged file, try `mmap_mode="r"`. Regular
I/O copies each compressed block from the OS page cache into a private
buffer. With mmap, all readers can access the same cached pages directly.

![mmap_concurrency.png](mmap_concurrency.png)

The size and frequency of requests affect how much time mmap saves.
All speedups in this section are relative to regular file I/O with the
same number of concurrent readers.
In the [large-slice benchmark](https://github.com/Blosc/python-blosc2/blob/main/bench/optim_tips/tip_10_mmap_many_readers.py),
each process reads 300 random 1.6 MB slices from the same 269 MB array
on an Apple M4 Pro with a warm OS cache. The timings include process startup.

![Eight readers took 0.35 s with regular I/O and 0.33 s with mmap.](optim_tips/tip_10_mmap_many_readers.png)

At eight readers, mmap gave a **1.1× speedup** and used about 5% less total CPU
time. Larger slices spread the cost of each request over more data.

The [scattered-read benchmark](https://github.com/Blosc/python-blosc2/blob/main/bench/optim_tips/tip_10b_mmap_scattered.py)
uses the small slices from the single-reader example above. Each process
reads 8,000 scattered 2 KB slices from one shared array. We timed just the
read loop with a warm cache and took the median speedup over 12 paired trials.

![The mmap speedup grew from about 1.4× with one reader to 2.33× on the M2 and 3.87× on the M4 Pro with eight readers.](optim_tips/tip_10b_mmap_scattered.png)

With eight readers, mmap sped up these small reads by **2.33× on the M2**
and **3.87× on the M4 Pro**. Avoiding system calls and buffer copies matters
more for frequent small requests, especially when readers contend for the
same file. See
{ref}`Small, scattered reads <mmap-scattered-readers>` for a comparison
using the same array and timing method for both slice sizes.

```{note}
When comparing reader memory, we typically compare RSS (RAM occupied by
the process) and USS (RAM unique to the process). RSS counts mapped file
pages that the process has touched, but does not count page cache entries
for file I/O. This makes regular I/O readers appear much slimmer than
mmap readers. Alongside RSS, consider USS: in multi-reader examples, USS
is nearly identical for both regular and mapped access.
```
