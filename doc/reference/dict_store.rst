.. _DictStore:

DictStore
=========

A high‑level, dictionary‑like container to organize compressed arrays with Blosc2.

Overview
--------
DictStore lets you store and retrieve arrays by string keys (paths like ``"/dir/node"``), similar to a Python dict, while transparently handling efficient Blosc2 compression and persistence. It supports two on‑disk representations:

- ``.b2d``: a directory layout (B2DIR) where each external array is a separate file: ``.b2nd`` for NDArray and ``.b2f`` for SChunk; an embedded store file (``embed.b2e``) keeps small/in‑memory arrays.
- ``.b2z``: a single-file container (B2ZIP) that mirrors the directory structure above. You can pack a ``.b2d`` layout or write directly and later reopen it for reading. Besides being one file to ship, it is read (and memory-mapped) in place at member offsets, avoids per-file allocation slack, and updates via ``to_b2z()`` replace the file atomically — see :doc:`the optimization tips guide <../guides/optimization_tips>` for details.

Supported values include ``blosc2.NDArray``, ``blosc2.SChunk`` and ``blosc2.C2Array`` (as well as ``numpy.ndarray``, which is converted to NDArray). Small arrays (below a configurable compression‑size threshold) and in‑memory objects are kept inside the embedded store; larger or explicitly external arrays live as regular ``.b2nd`` (NDArray) or ``.b2f`` (SChunk) files. ``C2Array`` objects are always stored in the embedded store. You can mix all types seamlessly and use the usual mapping methods (``__getitem__``, ``__setitem__``, ``keys()``, ``items()``...).

For read-only workloads, DictStore supports memory-mapped opens via
``mmap_mode="r"`` (constructor or :func:`blosc2.open`). This works for both
``.b2d`` and ``.b2z`` containers.

Quick example
-------------

.. code-block:: python

   import numpy as np
   import blosc2

   # Create a store backed by a zip file
   with blosc2.DictStore("my_dstore.b2z", mode="w") as dstore:
       dstore["/node1"] = np.array([1, 2, 3])  # small -> embedded store
       dstore["/node2"] = blosc2.ones(2)  # small -> embedded store
       arr_ext = blosc2.arange(3, urlpath="n3.b2nd", mode="w")
       dstore["/dir1/node3"] = arr_ext  # external file referenced

   # Reopen and read using blosc2.open
   with blosc2.open("my_dstore.b2z", mode="r") as dstore:
       print(sorted(dstore.keys()))  # ['/dir1/node3', '/node1', '/node2']
       print(dstore["/node1"][:])  # [1 2 3]

   # Reopen in read-only mmap mode
   with blosc2.open("my_dstore.b2z", mmap_mode="r") as dstore_mmap:
       print(dstore_mmap["/dir1/node3"][1:3])

.. note::
   For store containers, only ``mmap_mode="r"`` is currently supported, and it
   requires ``mode="r"``.

Backend selection and native APIs
---------------------------------

``blosc2.DictStore()`` and ``blosc2.open()`` now select the C-backed
implementation by default. Pass ``_c_api=False`` for the Python backend.
``TreeStore`` continues to use its original Python implementation and explicitly
keeps its Python EmbedStore, independently of these defaults.

Native persistent DictStore paths must end in ``.b2d`` or ``.b2z``.
Custom ``tmpdir`` and inter-process locking require ``_c_api=False``; native
wrappers reject these options instead of ignoring them. The same applies to
persistent opens with ``BLOSC_LOCKING`` enabled.
Native key iteration order is unspecified.

For the C-backed implementation (also available as
``from blosc2.dict_store import DictStoreC``), ``mmap_mode="r"`` is forwarded
to the native I/O API when opening a disk store. It requires ``mode="r"``;
``initial_mapping_size`` is accepted only together with mmap. The native
API uses these I/O settings for the inner EmbedStore.

Assigning ``store.threshold`` changes the native embedding threshold for
subsequent writes. Existing entries are not moved. ``None`` disables embedding;
read-only or closed stores reject changes.

A sparse in-memory ``DictStoreC`` can be serialized as native ZIP bytes:

.. code-block:: python

   import blosc2
   from blosc2.dict_store import DictStoreC

   with DictStoreC() as store:
       store["/data"] = blosc2.arange(10)
       buffer = store.to_buffer()
   with DictStoreC.from_buffer(buffer) as restored:
       values = restored["/data"][:]

``from_buffer()`` creates a read-only store and defaults to
``deserialize="safe"``. It copies mutable input by default. With ``copy=False``,
the store retains the buffer exporter, but the caller must keep the bytes
unchanged. These are ZIP store buffers, not Blosc2 cframes: use
``DictStoreC.from_buffer()``, not ``blosc2.from_cframe()``.

The current native implementation rejects ``to_buffer()`` for disk stores and
stores opened from a buffer.

Store attributes
~~~~~~~~~~~~~~~~

``DictStoreC.attrs`` (also available as ``vlmeta``) is a live, store-wide
MessagePack mapping, independent of the stored arrays:

.. code-block:: python

   with DictStoreC("attributes.b2d", mode="w") as store:
       store.attrs["author"] = "Blosc"
       store.vlmeta[:] = {"units": "m/s", "empty": b""}
       print(store.attrs[:])

Reading an absent mapping does not create metadata. ``[:]`` reads a dictionary;
assigning to it merges entries, and an empty update is a no-op. Updates persist
on close or export. Read-only and closed stores reject modifications, and
attribute deserialization follows the store's ``deserialize`` policy.
The pure-Python DictStore does not yet expose this native metadata namespace.

External key encoding
~~~~~~~~~~~~~~~~~~~~~

DictStore external members use flat names: ``/`` becomes ``-``, while literal
hyphens, percent signs, ASCII uppercase letters and unsafe filename bytes use
``%HH`` escapes. Leading dots and otherwise literal DOS device names are escaped
too. Both backends use this encoding, including on case-insensitive filesystems.
Keys are passed to C verbatim, including leading slashes: ``"/key"`` and
``"key"`` are distinct native DictStore keys. The Python backend's embedded
store continues to require keys beginning with ``/``.
This replaces the previous external naming layout; existing legacy layouts are
not migrated automatically. TreeStore retains hierarchical ``/`` paths instead.

.. currentmodule:: blosc2

.. autoclass:: DictStore
    :members:
    :member-order: groupwise

    :Special Methods:

    .. autosummary::
        __init__
        __getitem__
        __setitem__
        __delitem__
        __contains__
        __len__
        __iter__
        __enter__
        __exit__

    Constructors
    ------------
    .. automethod:: __init__

    Dictionary Interface
    --------------------
    .. automethod:: __getitem__
    .. automethod:: __setitem__
    .. automethod:: __delitem__
    .. automethod:: __contains__
    .. automethod:: __len__
    .. automethod:: __iter__
    .. automethod:: keys
    .. automethod:: values
    .. automethod:: items

    Context Manager
    ---------------
    .. automethod:: __enter__
    .. automethod:: __exit__

    Persistence
    -----------
    Use :meth:`DictStore.to_b2z` to pack a directory-backed store into a
    ``.b2z`` archive, and :meth:`DictStore.to_b2d` to materialize a store as a
    ``.b2d`` directory.  :meth:`DictStore.member_window` says where a leaf's
    frame lies inside a ``.b2z``, for a reader that can take a byte window
    rather than the leaf itself.

    .. automethod:: member_window

    Public Members
    --------------
