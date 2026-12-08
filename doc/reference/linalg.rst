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
Singleton output axes select dedicated matrix-vector kernels. C owns bounded
reads, packing, accumulation and complete output chunk writes. Independent
chunk/block grids and padded edges are supported. Input handles and their
compression/decompression settings are preserved.

The native executor uses Accelerate, an admitted CBLAS provider, or portable C.
It accounts for outer jobs and BLAS threading within the requested worker
allowance. Unsupported storage callbacks and contracts retain compatibility
execution before any native write. Native execution errors propagate without
retrying the calculation through Python.

Accumulation uses the input precision. Backend and panel changes can alter
low-order bits; bitwise NumPy agreement and NumPy-specific floating exception
warning parity are not promised. Batched/mixed-dtype products and strided
resident inputs retain their existing routes.
