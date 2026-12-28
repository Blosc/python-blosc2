#######################################################################
# Copyright (c) 2019-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#######################################################################

from __future__ import annotations

import builtins
import operator
import warnings
from typing import TYPE_CHECKING, Any

import numpy as np

import blosc2

if TYPE_CHECKING:
    from collections.abc import Sequence


def _check_linalg_destination(x1, x2, urlpath):
    if urlpath is not None:
        from .lazyexpr import check_reopened_output

        try:
            check_reopened_output({"left": x1, "right": x2}, None, urlpath)
        except ValueError as exc:
            raise ValueError("Linear algebra destination aliases an input file.") from exc


def _bf16_pair(a, b):
    return a.dtype.name == "bfloat16" and a.dtype == b.dtype


def _contraction_dtype(a, b, kwargs):
    dtype = blosc2.result_type(a, b)
    if _bf16_pair(a, b):
        dtype = np.dtype(kwargs.pop("dtype", dtype))
        if dtype != a.dtype and dtype != np.dtype("float32"):
            raise ValueError("BF16 contractions support BF16 or float32 output")
    return dtype


def _contract(x1, x2, result, **layout):
    report = blosc2.blosc2_ext._contract_views(x1, x2, result, **layout)
    if report is None:
        raise ValueError("Unsupported contraction dtype, rank or storage layout")
    if isinstance(result, np.ndarray):
        return result[()] if not result.shape else result
    result._native_execution_report = report
    return result


def matmul(x1: blosc2.Array, x2: blosc2.NDArray, **kwargs: Any) -> blosc2.NDArray:
    """
    Computes the matrix product between two Blosc2 NDArrays.

    Parameters
    ----------
    x1: :ref:`NDArray` | np.ndarray
        The first input array.
    x2: :ref:`NDArray` | np.ndarray
        The second input array.
    transpose_b: bool, optional
        For BF16 inputs, multiply by the last-two-axis transpose of the stored
        right operand without materializing its transpose.
    dtype: dtype, optional
        BF16 inputs accumulate in float32. Select float32 to keep the accumulator
        precision or use the default BF16 result for a single final rounding.
    kwargs: Any, optional
        Keyword arguments that are supported by the :func:`empty` constructor.

    Returns
    -------
    out: :ref:`NDArray`
        The matrix product of the inputs. This is a scalar only when both x1,
        x2 are 1-d vectors.

    Raises
    ------
    ValueError
        If the last dimension of ``x1`` is not the same size as
        the second-to-last dimension of ``x2``.

        If a scalar value is passed in.

    References
    ----------
    `numpy.matmul <https://numpy.org/doc/stable/reference/generated/numpy.matmul.html>`_

    Examples
    --------
    For 2-D arrays it is the matrix product:

    >>> import numpy as np
    >>> import blosc2
    >>> a = np.array([[1, 2],
    ...               [3, 4]])
    >>> nd_a = blosc2.asarray(a)
    >>> b = np.array([[2, 3],
    ...               [2, 1]])
    >>> nd_b = blosc2.asarray(b)
    >>> blosc2.matmul(nd_a, nd_b)
    array([[ 6,  5],
           [14, 13]])

    For 2-D mixed with 1-D, the result is the usual.

    >>> a = np.array([[1, 3],
    ...               [0, 1]])
    >>> nd_a = blosc2.asarray(a)
    >>> v = np.array([1, 2])
    >>> nd_v = blosc2.asarray(v)
    >>> blosc2.matmul(nd_a, nd_v)
    array([7, 2])
    >>> blosc2.matmul(nd_v, nd_a)
    array([1, 5])

    """
    # Validate arguments are not scalars
    if np.isscalar(x1) or np.isscalar(x2):
        raise ValueError("Arguments can't be scalars.")

    # Makes a SimpleProxy if inputs are not blosc2 arrays
    x1, x2 = blosc2.as_simpleproxy(x1, x2)

    transpose_b = kwargs.pop("transpose_b", False)
    if transpose_b and (x2.ndim < 2 or not _bf16_pair(x1, x2)):
        raise ValueError("transpose_b requires BF16 operands and a matrix right operand")
    right_axes = list(range(x2.ndim))
    if transpose_b:
        right_axes[-2:] = right_axes[-2:][::-1]
    right_shape = tuple(x2.shape[i] for i in right_axes)

    # Validate matrix multiplication compatibility
    if not x1.ndim or not x2.ndim:
        raise ValueError("Arguments can't be scalars.")
    if x1.shape[-1] != right_shape[-2 if x2.ndim > 1 else -1]:
        raise ValueError("Shapes are not aligned for matrix multiplication.")

    _check_linalg_destination(x1, x2, kwargs.get("urlpath"))

    x1_is_vector, x2_is_vector = x1.ndim == 1, x2.ndim == 1
    n = 1 if x1_is_vector else x1.shape[-2]
    m = 1 if x2_is_vector else right_shape[-1]
    matrix_shape = np.broadcast_shapes(x1.shape[:-2], x2.shape[:-2]) + (n, m)
    vector_axes = {len(matrix_shape) - 2} if x1_is_vector else set()
    if x2_is_vector:
        vector_axes.add(len(matrix_shape) - 1)
    result_shape = tuple(size for d, size in enumerate(matrix_shape) if d not in vector_axes)
    # Accept both the historical promoted grid and the public result grid.
    for key in ("chunks", "blocks"):
        grid = kwargs.get(key)
        if grid is not None and len(grid) == len(matrix_shape):
            kwargs[key] = tuple(size for d, size in enumerate(grid) if d not in vector_axes)
    kwargs["_chunksize_reduc_factor"] = 1
    result = blosc2.zeros(result_shape, dtype=_contraction_dtype(x1, x2, kwargs), **kwargs)

    return _contract(
        x1, x2, result, output_shape=matrix_shape, axes=(range(x1.ndim), right_axes) if transpose_b else None
    )


def tensordot(
    x1: blosc2.NDArray,
    x2: blosc2.NDArray,
    axes: int | tuple[Sequence[int], Sequence[int]] = 2,
    **kwargs: Any,
) -> blosc2.NDArray:
    """
    Returns a tensor contraction of x1 and x2 over specific axes. The tensordot function corresponds to the
    generalized matrix product. Note: Neither argument is complex-conjugated or transposed. If conjugation and/or transposition is desired, these operations should be explicitly
    performed prior to computing the generalized matrix product.

    Parameters
    ----------
    x1: blosc2.NDArray
        First input array. Should have a numeric data type.

    x2: blosc2.NDArray
        Second input array. Should have a numeric data type. Corresponding contracted axes of x1 and x2
        must be equal.

    axes: int | tuple[Sequence[int], Sequence[int]]
        Number of axes (dimensions) to contract or explicit sequences of axis (dimension) indices for x1 and x2,
        respectively.

        * If axes is an int equal to N, then contraction is performed over the last N axes of x1 and the first N axes of x2 in order. The size of each corresponding axis (dimension) must match. Must be nonnegative.

        * If N equals 0, the result is the tensor (outer) product.

        * If N equals 1, the result is the tensor dot product.

        * If N equals 2, the result is the tensor double contraction (default).

        * If axes is a tuple of two sequences (x1_axes, x2_axes), the first sequence applies to x1 and the second sequence to x2.
          Both sequences must have the same length. Each axis (dimension) x1_axes[i] for x1 must have the same size as the respective
          axis (dimension) x2_axes[i] for x2. Each index referred to in a sequence must be unique. If x1 has rank (i.e, number of dimensions) N,
          a valid x1 axis must reside on the half-open interval [-N, N). If x2 has rank M, a valid x2 axis must reside on the half-open interval [-M, M).

    kwargs: Any, optional
        Keyword arguments that are supported by the :func:`empty` constructor.

    dtype: dtype, optional
        With BF16 operands, request a float32 result or keep the default BF16
        result. Both use float32 accumulation.

    Returns
    -------
    out: blosc2.NDArray
        An array containing the tensor contraction whose shape consists of the non-contracted axes (dimensions) of the first array x1, followed by
        the non-contracted axes (dimensions) of the second array x2.
    """
    kwargs.pop("fast_path", None)
    x1, x2 = blosc2.as_simpleproxy(x1, x2)
    _check_linalg_destination(x1, x2, kwargs.get("urlpath"))
    if isinstance(axes, (int, np.integer)):
        if not 0 <= axes <= builtins.min(x1.ndim, x2.ndim):
            raise ValueError("Invalid number of contraction axes")
        axes = (range(x1.ndim - axes, x1.ndim), range(axes))
    if not isinstance(axes, (list, tuple)) or len(axes) != 2:
        raise ValueError("Expected paired contraction axes")
    normalized, shape = [], []
    for op, group in zip((x1, x2), axes, strict=True):
        group = (group,) if isinstance(group, (int, np.integer)) else tuple(group)
        if any(not isinstance(i, (int, np.integer)) or not -op.ndim <= i < op.ndim for i in group):
            raise ValueError("Invalid contraction axis")
        group = tuple(i % op.ndim for i in group)
        if len(set(group)) != len(group):
            raise ValueError("Duplicate contraction axis")
        normalized.append(group)
        shape.extend(n for i, n in enumerate(op.shape) if i not in group)
    a, b = normalized
    if len(a) != len(b) or any(x1.shape[i] != x2.shape[j] for i, j in zip(a, b, strict=True)):
        raise ValueError("x1 and x2 must have same shapes along reduction dimensions")
    if x1.ndim == x2.ndim == 2 and len(a) == 1 and not _bf16_pair(x1, x2):
        if a == (1,) and b == (0,):
            return matmul(x1, x2, **kwargs)
        orders = ((1 - a[0], a[0]), (b[0], 1 - b[0]))
    else:
        orders = None
    result = blosc2.zeros(tuple(shape), dtype=_contraction_dtype(x1, x2, kwargs), **kwargs)
    return _contract(x1, x2, result, axes=orders, contract_axes=None if orders else normalized)


def vecdot(x1: blosc2.NDArray, x2: blosc2.NDArray, axis: int = -1, **kwargs) -> blosc2.NDArray:
    """
    Computes the (vector) dot product of two arrays. Complex conjugates x1.

    Parameters
    ----------
    x1: blosc2.NDArray
        First input array. Must have floating-point data type.

    x2: blosc2.NDArray
        Second input array. Must be compatible with x1 for all non-contracted axes (via broadcasting).
        The size of the axis over which to compute the dot product must be the same size as the respective axis in x1.
        Must have a floating-point data type.

    axis: int
        The axis (dimension) of x1 and x2 containing the vectors for which to compute the dot product.
        Should be an integer on the interval [-N, -1], where N is min(x1.ndim, x2.ndim). Default: -1.

    dtype: dtype, optional
        With BF16 operands, request a float32 result or keep the default BF16
        result. Both use float32 accumulation.

    Returns
    -------
    out: blosc2.NDArray
        If x1 and x2 are both one-dimensional arrays, a zero-dimensional containing the dot product;
        otherwise, a non-zero-dimensional array containing the dot products and having rank N-1,
        where N is the rank (number of dimensions) of the shape determined according to broadcasting
        along the non-contracted axes.
    """
    kwargs.pop("fast_path", None)
    resident = isinstance(x1, np.ndarray) and isinstance(x2, np.ndarray)
    if not resident:
        x1, x2 = blosc2.as_simpleproxy(x1, x2)
        _check_linalg_destination(x1, x2, kwargs.get("urlpath"))
    rank = builtins.min(x1.ndim, x2.ndim)
    if not isinstance(axis, (int, np.integer)):
        raise TypeError("axis must be an integer")
    if not -rank <= axis < (rank if resident else 0):
        if resident:
            from numpy.exceptions import AxisError

            raise AxisError(axis, ndim=rank)
        raise ValueError("Invalid vector axis")
    if x1.shape[axis] != x2.shape[axis]:
        raise ValueError("x1 and x2 must have same shapes along reduction dimensions")
    shape = np.broadcast_shapes(
        x1.shape[: axis % x1.ndim] + x1.shape[axis % x1.ndim + 1 :],
        x2.shape[: axis % x2.ndim] + x2.shape[axis % x2.ndim + 1 :],
    )
    dtype = _contraction_dtype(x1, x2, kwargs)
    result = np.empty(shape, dtype=dtype) if resident else blosc2.zeros(shape, dtype=dtype, **kwargs)
    return _contract(x1, x2, result, vector_axis=axis)


def permute_dims(
    arr: blosc2.Array, axes: tuple[int] | list[int] | None = None, **kwargs: Any
) -> blosc2.NDArray:
    """
    Permutes the axes (dimensions) of an array.

    Parameters
    ----------
    arr: :ref:`NDArray` | np.ndarray
        The input array.
    axes: tuple[int], list[int], optional
        The desired permutation of axes. If None, the axes are reversed by default.
        If specified, axes must be a tuple or list representing a permutation of
        ``[0, 1, ..., N-1]``, where ``N`` is the number of dimensions of the input array.
        Negative indices are also supported. The *i*-th axis of the result will correspond
        to the axis numbered ``axes[i]`` of the input.
    kwargs: Any, optional
        Keyword arguments that are supported by the :func:`empty` constructor.

    Returns
    -------
    out: :ref:`NDArray`
        A Blosc2 :ref:`NDArray` with axes transposed.

    Raises
    ------
    ValueError
        If ``axes`` is not a valid permutation of the dimensions of ``arr``.

    References
    ----------
    `numpy.transpose <https://numpy.org/doc/2.2/reference/generated/numpy.transpose.html>`_

    `permute_dims <https://data-apis.org/array-api/latest/API_specification/generated/array_api.permute_dims.html#permute-dims>`_

    Examples
    --------
    For 2-D arrays it is the matrix transposition as usual:

    >>> import blosc2
    >>> a = blosc2.arange(1, 10).reshape((3, 3))
    >>> a[:]
    array([[1, 2, 3],
           [4, 5, 6],
           [7, 8, 9]])
    >>> at = blosc2.permute_dims(a)
    >>> at[:]
    array([[1, 4, 7],
           [2, 5, 8],
           [3, 6, 9]])

    For 3-D arrays:

    >>> import blosc2
    >>> a = blosc2.arange(1, 25).reshape((2, 3, 4))
    >>> a[:]
    array([[[ 1,  2,  3,  4],
            [ 5,  6,  7,  8],
            [ 9, 10, 11, 12]],
           [[13, 14, 15, 16],
            [17, 18, 19, 20],
            [21, 22, 23, 24]]])

    >>> at = blosc2.permute_dims(a, axes=(1, 0, 2))
    >>> at[:]
    array([[[ 1,  2,  3,  4],
            [13, 14, 15, 16]],
           [[ 5,  6,  7,  8],
            [17, 18, 19, 20]],
           [[ 9, 10, 11, 12],
            [21, 22, 23, 24]]])
    """
    if np.isscalar(arr) or arr.ndim < 2:
        return arr

    # Makes a SimpleProxy if input is not blosc2 array
    arr = blosc2.as_simpleproxy(arr)

    ndim = arr.ndim

    if axes is None:
        axes = tuple(range(ndim))[::-1]
    else:
        axes = tuple(axis if axis >= 0 else ndim + axis for axis in axes)
        if sorted(axes) != list(range(ndim)):
            raise ValueError(f"axes {axes} is not a valid permutation of {ndim} dimensions")

    new_shape = tuple(arr.shape[axis] for axis in axes)
    if kwargs.get("chunks") is None and 0 not in new_shape:
        kwargs["chunks"] = tuple(arr.chunks[axis] for axis in axes)

    _check_linalg_destination(arr, None, kwargs.get("urlpath"))
    result = blosc2.empty(shape=new_shape, dtype=arr.dtype, **kwargs)
    return blosc2.blosc2_ext._store_view(arr, result, axes=axes)


def transpose(x, **kwargs: Any) -> blosc2.NDArray:
    """
    Returns a Blosc2 blosc2.NDArray with axes transposed.

    Only 2D arrays are supported for now.  Other dimensions raise an error.

    Parameters
    ----------
    x: :ref:`NDArray`
        The input array.
    kwargs: Any, optional
        Keyword arguments that are supported by the :func:`empty` constructor.

    Returns
    -------
    out: :ref:`NDArray`
        The Blosc2 blosc2.NDArray with axes transposed.

    References
    ----------
    `numpy.transpose <https://numpy.org/doc/2.2/reference/generated/numpy.transpose.html>`_
    """
    warnings.warn(
        "transpose is deprecated and will be removed in a future version. "
        "Use matrix_transpose or permute_dims instead.",
        DeprecationWarning,
        stacklevel=2,
    )

    # If arguments are dimension < 2, they are returned
    if np.isscalar(x) or x.ndim < 2:
        return x
    # Makes a SimpleProxy if input is not blosc2 array
    x = blosc2.as_simpleproxy(x)
    # Validate arguments are dimension 2
    if x.ndim > 2:
        raise ValueError("Transposing arrays with dimension greater than 2 is not supported yet.")
    return permute_dims(x, **kwargs)


def matrix_transpose(arr: blosc2.Array, **kwargs: Any) -> blosc2.NDArray:
    """
    Transposes a matrix (or a stack of matrices).

    Parameters
    ----------
    arr: :ref:`NDArray` | np.ndarray
        The input blosc2.NDArray having shape ``(..., M, N)`` and whose innermost two dimensions form
        ``MxN`` matrices.

    Returns
    -------
    out: :ref:`NDArray`
        A new :ref:`NDArray` containing the transpose for each matrix and having shape
        ``(..., N, M)``.
    """
    axes = None
    # Makes a SimpleProxy if input is not blosc2 array
    arr = blosc2.as_simpleproxy(arr)
    if not np.isscalar(arr) and arr.ndim > 2:
        axes = list(range(arr.ndim))
        axes[-2], axes[-1] = axes[-1], axes[-2]
    return permute_dims(arr, axes, **kwargs)


def diagonal(x: blosc2.blosc2.NDArray, offset: int = 0) -> blosc2.blosc2.NDArray:
    """
    Returns the specified diagonals of a matrix (or a stack of matrices) x.

    Parameters
    ----------
    x: blosc2.NDArray
        Input array having shape (..., M, N) and whose innermost two dimensions form MxN matrices.

    offset: int
        Offset specifying the off-diagonal relative to the main diagonal.

        * offset = 0: the main diagonal.
        * offset > 0: off-diagonal above the main diagonal.
        * offset < 0: off-diagonal below the main diagonal.

        Default: 0.

    Returns
    -------
    out: blosc2.NDArray
        An array containing the diagonals and whose shape is determined by
        removing the last two dimensions and appending a dimension equal to the size of the
        resulting diagonals.

    Reference: https://data-apis.org/array-api/latest/extensions/generated/array_api.linalg.diag.html#diag
    """
    # Makes a SimpleProxy if input is not blosc2 array
    x = blosc2.as_simpleproxy(x)
    n_rows, n_cols = x.shape[-2:]
    offset = operator.index(offset)
    size = max(0, min(n_rows + min(offset, 0), n_cols - max(offset, 0)))
    result = blosc2.empty((*x.shape[:-2], size), dtype=x.dtype)
    return blosc2.blosc2_ext._store_view(x, result, diagonal=offset)


def outer(x1: blosc2.blosc2.NDArray, x2: blosc2.blosc2.NDArray, **kwargs: Any) -> blosc2.blosc2.NDArray:
    """
    Returns the outer product of two vectors x1 and x2.

    Parameters
    ----------
    x1: blosc2.NDArray
        First one-dimensional input array of size N. Must have a numeric data type.

    x2: blosc2.NDArray
        Second one-dimensional input array of size M. Must have a numeric data type.

    kwargs: Any, optional
        Keyword arguments that are supported by the :func:`empty` constructor.

    Returns
    -------
    out: blosc2.NDArray
        A two-dimensional array containing the outer product and whose shape is (N, M).
    """
    x1, x2 = blosc2.as_simpleproxy(x1, x2)
    if (x1.ndim != 1) or (x2.ndim != 1):
        raise ValueError("outer only valid for 1D inputs.")
    return tensordot(x1, x2, ((), ()), **kwargs)


def cholesky(x: blosc2.blosc2.NDArray, upper: bool = False) -> blosc2.blosc2.NDArray:
    # """
    # Not Implemented
    # Reference: https://data-apis.org/array-api/latest/extensions/generated/array_api.linalg.cholesky.html#cholesky
    # """
    raise NotImplementedError


def cross(x1: blosc2.blosc2.NDArray, x2: blosc2.blosc2.NDArray, axis: int = -1) -> blosc2.blosc2.NDArray:
    # """
    # Not Implemented
    # Reference: https://data-apis.org/array-api/latest/extensions/generated/array_api.linalg.cross.html#cross
    # """
    raise NotImplementedError


def det(x: blosc2.blosc2.NDArray) -> blosc2.blosc2.NDArray:
    # """
    # Not Implemented
    # Reference: https://data-apis.org/array-api/latest/extensions/generated/array_api.linalg.det.html#det
    # """
    raise NotImplementedError


def eigh(x: blosc2.blosc2.NDArray) -> tuple[blosc2.blosc2.NDArray, blosc2.blosc2.NDArray]:
    # """
    # Not Implemented
    # Reference: https://data-apis.org/array-api/latest/extensions/generated/array_api.linalg.eigh.html#eigh
    # """
    raise NotImplementedError


def eigvalsh(x: blosc2.blosc2.NDArray) -> blosc2.blosc2.NDArray:
    # """
    # Not Implemented
    # Reference: https://data-apis.org/array-api/latest/extensions/generated/array_api.linalg.eigvalsh.html#eigvalsh
    # """
    raise NotImplementedError


def inv(x: blosc2.blosc2.NDArray) -> blosc2.blosc2.NDArray:
    # """
    # Not Implemented
    # Reference: https://data-apis.org/array-api/latest/extensions/generated/array_api.linalg.inv.html#inv
    # """
    raise NotImplementedError


def matrix_norm(
    x: blosc2.blosc2.NDArray, keepdims: bool = False, ord: int | float | str | None = "fro"
) -> blosc2.blosc2.NDArray:
    # """
    # Not Implemented but could be doable. ord may take values:
    #     * 'fro' - Frobenius norm
    #     * 'nuc' - nuclear norm
    #     * 1 - max(sum(abs(x), axis=-2))
    #     * 2 - largest singular value (sum(x**2, axis=[-1,-2]))
    #     * inf - max(sum(abs(x), axis=-1))
    #     * -1 - min(sum(abs(x), axis=-2))
    #     * -2 - smallest singular value
    #     * -inf - min(sum(abs(x), axis=-1))
    # Reference: https://data-apis.org/array-api/latest/extensions/generated/array_api.linalg.matrix_norm.html#matrix_norm
    # """
    raise NotImplementedError


def matrix_power(x: blosc2.blosc2.NDArray, n: int) -> blosc2.blosc2.NDArray:
    # """
    # Not Implemented
    # Reference: https://data-apis.org/array-api/latest/extensions/generated/array_api.linalg.matrix_power.html#matrix_power
    # """
    raise NotImplementedError


def matrix_rank(
    x: blosc2.blosc2.NDArray, rtol: float | blosc2.blosc2.NDArray | None = None
) -> blosc2.blosc2.NDArray:
    # """
    # Not Implemented
    # Reference: https://data-apis.org/array-api/latest/extensions/generated/array_api.linalg.matrix_rank.html#matrix_rank
    # """
    raise NotImplementedError


def pinv(
    x: blosc2.blosc2.NDArray, rtol: float | blosc2.blosc2.NDArray | None = None
) -> blosc2.blosc2.NDArray:
    # """
    # Not Implemented
    # Reference: https://data-apis.org/array-api/latest/extensions/generated/array_api.linalg.pinv.html#pinv
    # """
    raise NotImplementedError


def qr(
    x: blosc2.blosc2.NDArray, mode: str = "reduced"
) -> tuple[blosc2.blosc2.NDArray, blosc2.blosc2.NDArray]:
    # """
    # Not Implemented
    # Reference: https://data-apis.org/array-api/latest/extensions/generated/array_api.linalg.qr.html#qr
    # """
    raise NotImplementedError


def slogdet(x: blosc2.blosc2.NDArray) -> tuple[blosc2.blosc2.NDArray, blosc2.blosc2.NDArray]:
    # """
    # Not Implemented
    # Reference: https://data-apis.org/array-api/latest/extensions/generated/array_api.linalg.slogdet.html#slogdet
    # """
    raise NotImplementedError


def solve(x1: blosc2.blosc2.NDArray, x2: blosc2.blosc2.NDArray) -> blosc2.blosc2.NDArray:
    # """
    # Not Implemented
    # Reference: https://data-apis.org/array-api/latest/extensions/generated/array_api.linalg.solve.html#solve
    # """
    raise NotImplementedError


def svd(
    x: blosc2.blosc2.NDArray, full_matrices: bool = True
) -> tuple[blosc2.blosc2.NDArray, blosc2.blosc2.NDArray, blosc2.blosc2.NDArray]:
    # """
    # Not Implemented
    # Reference: https://data-apis.org/array-api/latest/extensions/generated/array_api.linalg.svd.html#svd
    # """
    raise NotImplementedError


def svdvals(x: blosc2.blosc2.NDArray) -> blosc2.blosc2.NDArray:
    # """
    # Not Implemented
    # Reference: https://data-apis.org/array-api/latest/extensions/generated/array_api.linalg.svdvals.html#svdvals
    # """
    raise NotImplementedError


def trace(x: blosc2.blosc2.NDArray, offset: int = 0, dtype: np.dtype | None = None) -> blosc2.blosc2.NDArray:
    # """
    # Not Implemented
    # Reference: https://data-apis.org/array-api/latest/extensions/generated/array_api.linalg.trace.html#trace
    # """
    raise NotImplementedError


def vector_norm(
    x: blosc2.blosc2.NDArray,
    axis: int | tuple[int] | None = None,
    keepdims: bool = False,
    ord: int | float = 2,
) -> blosc2.blosc2.NDArray:
    # """
    # Not Implemented but could be doable. ord may take values:
    #     * p: int - p-norm
    #     * inf - max(x)
    #     * -inf - min(abs(x))

    # Reference: https://data-apis.org/array-api/latest/extensions/generated/array_api.linalg.vector_norm.html#vector_norm
    # """
    raise NotImplementedError
