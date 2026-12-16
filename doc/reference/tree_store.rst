.. _TreeStore:

TreeStore
=========

A hierarchical, tree‑like container to organize compressed arrays with Blosc2.

Overview
--------
TreeStore builds on top of DictStore by enforcing a strict hierarchical key
structure and by providing helpers to navigate the hierarchy. Keys are POSIX‑like
paths that must start with a leading slash (e.g. ``"/child0/child/leaf"``). Data is
stored only at leaf nodes; intermediate path segments are considered structural
nodes and are created implicitly as you assign arrays to leaves.

Like DictStore, TreeStore supports two on‑disk representations:

- ``.b2d``: a directory layout (B2DIR) where external arrays are regular ``.b2nd`` files and a small embedded store (``embed.b2e``) holds small/in‑memory arrays.
- ``.b2z``: a single-file container (B2ZIP) that mirrors the above directory structure. You can create it directly or convert from a ``.b2d`` layout. Besides being one file to ship, it is read (and memory-mapped) in place at member offsets, avoids per-file allocation slack, and updates via ``to_b2z()`` replace the file atomically — see :doc:`the optimization tips guide <../guides/optimization_tips>` for details.

Small arrays (below a size threshold) and in‑memory objects go to the embedded
store, while larger arrays or explicitly external arrays are stored as separate
``.b2nd`` files. You can traverse your dataset hierarchically with ``walk()``, query
children/descendants, or focus on a subtree view with ``get_subtree()``.

TreeStore also supports read-only memory-mapped opens via ``mmap_mode="r"``
(constructor or :func:`blosc2.open`) for both ``.b2d`` and ``.b2z`` formats.

Quick example
-------------

.. code-block:: python

   import numpy as np
   import blosc2

   # Create a hierarchical store backed by a zip file
   with blosc2.TreeStore("my_tree.b2z", mode="w") as tstore:
       # Data is stored at leaves; structural nodes are created implicitly
       tstore["/child0/leaf1"] = np.array([1, 2, 3])
       tstore["/child0/child1/leaf2"] = np.array([4, 5, 6])
       tstore["/child0/child2"] = np.array([7, 8, 9])

       # Inspect hierarchy
       for path, children, nodes in tstore.walk("/child0"):
           print(path, sorted(children), sorted(nodes))

       # Work with a subtree view rooted at /child0
       subtree = tstore.get_subtree("/child0")
       print(sorted(subtree.keys()))  # ['/child1/leaf2', '/child2', '/leaf1']
       print(subtree["/child1/leaf2"][:])  # [4 5 6]

   # Reopen using blosc2.open
   with blosc2.open("my_tree.b2z", mode="r") as tstore:
       print(sorted(tstore.keys()))

   # Reopen in read-only mmap mode
   with blosc2.open("my_tree.b2z", mmap_mode="r") as tstore_mmap:
       print(tstore_mmap["/child0/leaf1"][0:2])

.. note::
   For store containers, only ``mmap_mode="r"`` is currently supported, and it
   requires ``mode="r"``.

C-backed scoped attributes
-------------------------

The C-backed wrapper, currently available as
``from blosc2.tree_store_ import TreeStore``, exposes ``attrs`` and its alias
``vlmeta`` as mutable mappings. The root and each subtree have independent
attributes:

.. code-block:: python

   from blosc2.tree_store_ import TreeStore

   with TreeStore("attributes.b2z", mode="w") as tree:
       tree.attrs["author"] = "Blosc"
       group = tree.get_subtree("/measurements")
       group.vlmeta[:] = {"units": "m/s", "shape": (3, 2)}
       print(group.attrs[:])  # {'units': 'm/s', 'shape': (3, 2)}
       del group.attrs["shape"]

``[:]`` reads a dictionary; assigning to ``[:]`` merges entries rather than
replacing the mapping. An empty update is a no-op. Reading attributes does not
create a missing group. Writing creates the group, which remains visible even
after its last attribute is removed. Internal ``__vlmeta__`` carriers are hidden
from normal traversal and do not count as stored values.

Attributes are MessagePack-encoded, honor the store's ``deserialize`` policy,
and are persisted on close or export. Read-only stores reject modifications.
Attribute mappings from multiple views of the same group see each other's
updates; closing the owner makes its attribute mappings unusable.

Removing a group recursively removes its leaves and metadata, including
metadata-only groups. Removing ``"/"`` clears the handle's subtree and its
initial group's metadata; the owner's root remains reusable. In sparse memory
stores, Python references are released once per removed leaf, preserving aliases
outside the removed subtree and objects already returned to the caller.

Native ZIP buffers
------------------

The C-backed ``TreeStore`` also exposes ``to_buffer()`` and
``TreeStore.from_buffer(buffer, copy=True, deserialize="safe")``.
Serialization is supported for sparse in-memory owners only; disk stores,
subtree views and stores opened from a buffer are rejected by C.

The returned bytes contain a ZIP store, not a Blosc2 cframe. Loading creates
a read-only store, preserving group attributes and subtree navigation.
Mutable input is copied by default. With ``copy=False``, the owner and its
views keep the buffer exporter alive, but the caller must not modify its bytes.

.. currentmodule:: blosc2

.. autoclass:: TreeStore
    :members:
    :inherited-members:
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

    Tree Navigation
    ---------------
    .. automethod:: get_children
    .. automethod:: get_descendants
    .. automethod:: walk
    .. automethod:: get_subtree

    Properties
    ----------
    .. autoattribute:: attrs

    Public Members
    --------------

Notes
-----
- Keys must start with ``/``. The root is ``/``. Empty path segments (``//``) are not allowed.
- Leaf nodes hold the actual data (NumPy arrays, NDArray, C2Array). Structural
  nodes exist implicitly to organize leaves and are not directly assigned any data.
- For storage/embedding thresholds and external arrays behavior, see also
  :class:`DictStore` which TreeStore extends.
