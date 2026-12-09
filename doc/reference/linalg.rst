Linear Algebra
-----------------
The following functions can be used for computing linear algebra operations with :ref:`NDArray <NDArray>`.

.. currentmodule:: blosc2.linalg

.. autosummary::

    diagonal
    matmul
    matrix_transpose
    outer
    permute_dims
    tensordot
    transpose
    vecdot



.. autofunction:: blosc2.linalg.diagonal
.. autofunction:: blosc2.linalg.matmul
.. autofunction:: blosc2.linalg.matrix_transpose
.. autofunction:: blosc2.linalg.outer
.. autofunction:: blosc2.linalg.permute_dims
.. autofunction:: blosc2.linalg.tensordot
.. autofunction:: blosc2.linalg.transpose
.. autofunction:: blosc2.linalg.vecdot

Native floating matrix products
--------------------------------

Eligible equal-dtype float32/64 ``matmul`` calls execute as one C-Blosc2
request, including resident/compressed combinations and vector promotion.
Leading batches broadcast in C. Transposed, Fortran, reversed, gapped and
broadcast resident views need no whole-input normalization. Dense resident
matrix layouts are passed directly to BLAS, and vector promotion is metadata.
Singleton output axes select dedicated matrix-vector kernels. Eligible resident
matrices with contiguous vectors use direct GEMV without operand panels,
including transposed matrices and broadcast batches. C owns bounded
reads, packing, accumulation and complete output chunk writes. Independent
chunk/block grids and padded edges are supported. Input handles and their
compression/decompression settings are preserved.

For unbatched matrix-vector and matrix-matrix products, a b2nd matrix can
store bands of complete rows, for example ``chunks=(256, ncols)`` and
``blocks=(32, ncols)``. Sparse in-memory chunks with ``clevel=0`` can then
feed BLAS directly. Contiguous frames also qualify when their chunk payloads
are aligned. Compressed or unaligned bands are decoded into bounded scratch.
The output can use its own chunk grid.

The native executor uses Accelerate, an admitted CBLAS provider, or portable C.
It accounts for outer jobs and BLAS threading within the requested worker
allowance. Compatible OpenBLAS providers on glibc Linux use a private one-thread
pool, preserving NumPy's global provider settings. Unsupported storage callbacks and contracts retain compatibility
execution before any native write. Native execution errors propagate without
retrying the calculation through Python.

Accumulation uses the input precision. Backend and panel changes can alter
low-order bits; bitwise NumPy agreement and NumPy-specific floating exception
warning parity are not promised.

Equal-dtype floating ``vecdot`` also submits one native request, including
broadcast groups and non-final contraction axes. Two NumPy operands retain the
NumPy array/scalar return contract (including the NumPy 1.26 compatibility
helper). A rank-2 ``tensordot`` contracting one axis uses the same executor with
view permutations. Persistent vector outputs keep their public shape on reopen.
Existing source files cannot be reused as destinations.

Mixed dtypes, complex conjugating contractions, general multi-axis/higher-rank
``tensordot``, custom storage callbacks, and explicit compatibility overrides
retain their supported compatibility execution. These are not migrated families.
