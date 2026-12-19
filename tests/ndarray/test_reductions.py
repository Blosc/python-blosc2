#######################################################################
# Copyright (c) 2019-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#######################################################################

import math

import numpy as np
import pytest

import blosc2
from blosc2.lazyexpr import ne_evaluate, npcumprod, npcumsum

NITEMS_SMALL = 1000
NITEMS = 10_000

_FAST_REDUCTION_OPS = [
    "sum",
    "prod",
    "min",
    "max",
    "any",
    "mean",
    "argmax",
    "cumulative_sum",
    pytest.param("all", marks=pytest.mark.heavy),
    pytest.param("std", marks=pytest.mark.heavy),
    pytest.param("var", marks=pytest.mark.heavy),
    pytest.param("argmin", marks=pytest.mark.heavy),
    pytest.param("cumulative_prod", marks=pytest.mark.heavy),
]

_SAVE_REDUCTION_OPS = [
    "sum",
    "prod",
    "min",
    "mean",
    "argmax",
    "cumulative_sum",
    pytest.param("max", marks=pytest.mark.heavy),
    pytest.param("any", marks=pytest.mark.heavy),
    pytest.param("all", marks=pytest.mark.heavy),
    pytest.param("std", marks=pytest.mark.heavy),
    pytest.param("var", marks=pytest.mark.heavy),
    pytest.param("argmin", marks=pytest.mark.heavy),
    pytest.param("cumulative_prod", marks=pytest.mark.heavy),
]

_MINIEXPR_REDUCTION_OPS = [
    "sum",
    "prod",
    "min",
    "mean",
    "argmax",
    pytest.param("max", marks=pytest.mark.heavy),
    pytest.param("any", marks=pytest.mark.heavy),
    pytest.param("all", marks=pytest.mark.heavy),
    pytest.param("std", marks=pytest.mark.heavy),
    pytest.param("var", marks=pytest.mark.heavy),
    pytest.param("argmin", marks=pytest.mark.heavy),
]


def _save_reduction_cases():
    # Keep every reducer on disk and in memory, rotating scalar/axis results.
    # The original tuple-axis and additional-reducer heavy cases stay heavy.
    cases = []
    for index, parameter in enumerate(_SAVE_REDUCTION_OPS):
        op = parameter if isinstance(parameter, str) else parameter.values[0]
        marks = () if isinstance(parameter, str) else parameter.marks
        for disk in (True, False):
            cases.append(pytest.param(op, (None, 0)[(index + disk) % 2], disk, marks=marks))
            cases.append(pytest.param(op, (0, 1), disk, marks=(*marks, pytest.mark.heavy)))
    return cases


def _fast_path_cases():
    layouts = [
        ((10, 50, 70), (10, 25, 50)),
        ((20, 50, 100), (10, 50, 100)),
        ((10, 50, 100), (6, 25, 75)),
        ((15, 30, 75), (7, 20, 50)),
        ((1, 50, 100), (1, 50, 60)),
    ]
    cases = []
    for parameter in _FAST_REDUCTION_OPS:
        op = parameter if isinstance(parameter, str) else parameter.values[0]
        for layout_index, (chunks, blocks) in enumerate(layouts):
            for axis_index, axis in enumerate((None, 0, 1)):
                for disk in (True, False):
                    for fill in (1, 0, 0.32):
                        heavy = (
                            not isinstance(parameter, str) or layout_index >= 2 or axis == 1 or fill == 0.32
                        )
                        if not heavy and (disk != bool(layout_index) or fill != axis_index):
                            continue
                        cases.append(
                            pytest.param(
                                chunks,
                                blocks,
                                disk,
                                fill,
                                op,
                                axis,
                                marks=pytest.mark.heavy if heavy else (),
                            )
                        )
    return cases


@pytest.fixture(params=[np.float32, np.float64])
def dtype_fixture(request):
    return request.param


@pytest.fixture(params=[(NITEMS,), (NITEMS // 100, 100)])
def shape_fixture(request):
    return request.param


@pytest.fixture
def array_fixture(dtype_fixture, shape_fixture):
    nelems = np.prod(shape_fixture)
    na1 = np.linspace(0, 10, nelems, dtype=dtype_fixture).reshape(shape_fixture)
    # For full generality, use different chunks and blocks
    # chunks = [c // 17 for c in na1.shape]
    # blocks = [c // 19 for c in na1.shape]
    # chunks1 = [c // 23 for c in na1.shape]
    # blocks1 = [c // 29 for c in na1.shape]
    chunks = [c // 4 for c in na1.shape]
    blocks = [c // 8 for c in na1.shape]
    chunks1 = [c // 10 for c in na1.shape]
    blocks1 = [c // 30 for c in na1.shape]
    a1 = blosc2.asarray(na1, chunks=chunks, blocks=blocks)
    na2 = np.copy(na1)
    a2 = blosc2.asarray(na2, chunks=chunks, blocks=blocks)
    na3 = np.copy(na1)
    # Let other operands have chunks1 and blocks1
    a3 = blosc2.asarray(na3, chunks=chunks1, blocks=blocks1)
    na4 = np.copy(na1)
    a4 = blosc2.asarray(na4, chunks=chunks1, blocks=blocks1)
    return a1, a2, a3, a4, na1, na2, na3, na4


# @pytest.mark.parametrize("reduce_op", ["sum"])
@pytest.mark.parametrize(
    ("reduce_op", "dtype_fixture", "shape_fixture"),
    [
        (op, dtype, ((NITEMS,), (NITEMS // 100, 100))[(index + dtype_index) % 2])
        for index, op in enumerate(
            (
                "sum",
                "prod",
                "min",
                "max",
                "any",
                "all",
                "argmax",
                "argmin",
                "cumulative_sum",
                "cumulative_prod",
            )
        )
        for dtype_index, dtype in enumerate((np.float32, np.float64))
    ],
    indirect=["dtype_fixture", "shape_fixture"],
)
def test_reduce_bool(array_fixture, reduce_op):
    a1, a2, a3, a4, na1, na2, na3, na4 = array_fixture
    expr = (a1 + a2) > (a3 * a4)
    nres = ne_evaluate("(na1 + na2) > (na3 * na4)")
    axis = None
    if reduce_op in {"cumulative_sum", "cumulative_prod"}:
        axis = 0
        oploc = "npcumsum" if reduce_op == "cumulative_sum" else "npcumprod"
        nres = eval(f"{oploc}(nres, axis={axis})")
    else:
        nres = getattr(nres, reduce_op)(axis=axis)
    res = getattr(expr, reduce_op)(axis=axis)
    tol = 1e-15 if a1.dtype == "float64" else 1e-6
    np.testing.assert_allclose(res, nres, atol=tol, rtol=tol)


# @pytest.mark.parametrize("reduce_op", ["sum"])
@pytest.mark.parametrize(
    ("reduce_op", "dtype_fixture", "shape_fixture"),
    [
        (op, dtype, ((NITEMS,), (NITEMS // 100, 100))[(index + dtype_index) % 2])
        for index, op in enumerate(
            (
                "sum",
                "prod",
                "min",
                "max",
                "any",
                "all",
                "argmax",
                "argmin",
                "cumulative_sum",
                "cumulative_prod",
            )
        )
        for dtype_index, dtype in enumerate((np.float32, np.float64))
    ],
    indirect=["dtype_fixture", "shape_fixture"],
)
def test_reduce_where(array_fixture, reduce_op):
    a1, a2, a3, a4, na1, na2, na3, na4 = array_fixture
    if reduce_op in {"prod", "cumulative_prod"}:
        # To avoid overflow, create a1 and a2 with small values
        na1 = np.linspace(0, 0.1, np.prod(a1.shape), dtype=np.float32).reshape(a1.shape)
        a1 = blosc2.asarray(na1)
        na2 = np.linspace(0, 0.5, np.prod(a1.shape), dtype=np.float32).reshape(a1.shape)
        a2 = blosc2.asarray(na2)
        expr = a1 + a2 - 0.2
        nres = eval("na1 + na2 - .2")
    else:
        expr = blosc2.where(a1 < a2, a2, a1)
        nres = eval("np.where(na1 < na2, na2, na1)")
    axis = None
    if reduce_op in {"cumulative_sum", "cumulative_prod"}:
        axis = 0
        oploc = "npcumsum" if reduce_op == "cumulative_sum" else "npcumprod"
        nres = eval(f"{oploc}(nres, axis={axis})")
    else:
        nres = getattr(nres, reduce_op)(axis=axis)
    res = getattr(expr, reduce_op)(axis=axis)
    # print("res:", res, nres, type(res), type(nres))
    tol = 1e-12 if a1.dtype == "float64" else 1e-5
    np.testing.assert_allclose(res, nres, atol=tol, rtol=tol)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("accuracy", [blosc2.FPAccuracy.MEDIUM, blosc2.FPAccuracy.HIGH])
def test_fp_accuracy(accuracy, dtype):
    a1 = blosc2.linspace(0, 10, NITEMS, dtype=dtype, chunks=(1000,), blocks=(500,))
    a2 = blosc2.linspace(0, 10, NITEMS, dtype=dtype, chunks=(1000,), blocks=(500,))
    a3 = blosc2.linspace(0, 10, NITEMS, dtype=dtype, chunks=(1000,), blocks=(500,))
    expr = blosc2.sin(a1) ** 2 - blosc2.cos(a2) ** 2 + blosc2.sqrt(a3)
    res = expr.sum(fp_accuracy=accuracy)
    na1 = a1[:]
    na2 = a2[:]
    na3 = a3[:]
    nres = eval("np.sin(na1) ** 2 - np.cos(na2) ** 2 + np.sqrt(na3)").sum()
    # print("res:", res, nres, type(res), type(nres))
    tol = 1e-6 if a1.dtype == "float32" else 1e-15
    np.testing.assert_allclose(res, nres, atol=tol, rtol=tol)


@pytest.mark.parametrize(
    "reduce_op",
    [
        "sum",
        "prod",
        "mean",
        "std",
        "var",
        "min",
        "max",
        "any",
        "all",
        "argmax",
        "argmin",
        "cumulative_sum",
        "cumulative_prod",
    ],
)
@pytest.mark.parametrize("axis", [1, (0, 1), None])
@pytest.mark.parametrize("keepdims", [True, False])
@pytest.mark.parametrize("dtype_out", [np.int16, np.float64])
@pytest.mark.parametrize(
    "kwargs",
    [{}, {"cparams": blosc2.CParams(clevel=1, filters=[blosc2.Filter.BITSHUFFLE], filters_meta=[0])}],
)
@pytest.mark.heavy
def test_reduce_params(array_fixture, axis, keepdims, dtype_out, reduce_op, kwargs):
    a1, a2, a3, a4, na1, na2, na3, na4 = array_fixture
    reduce_args = {"axis": axis}
    if reduce_op not in {"cumulative_sum", "cumulative_prod"}:
        reduce_args["keepdims"] = keepdims
    if reduce_op in ("mean", "std") and dtype_out == np.int16:
        # mean and std need float dtype as output
        dtype_out = np.float64
    if reduce_op in ("sum", "prod", "mean", "std"):
        reduce_args["dtype"] = dtype_out
    if axis is not None:
        if np.isscalar(axis):
            if len(a1.shape) <= axis:
                # axis out of bounds for this array
                return
        elif isinstance(axis, tuple):
            if any(ax >= len(a1.shape) for ax in axis) or reduce_op in ("argmax", "argmin"):
                return
            if reduce_op in {"cumulative_sum", "cumulative_prod"}:
                # numpy's cumsum/cumprod do not support tuple axes
                return
    if reduce_op in {"cumulative_sum", "cumulative_prod"}:
        if axis is None and len(a1.shape) > 1:
            # Blosc2 requires axis for cumulative ops on non-1D arrays
            return
        # NumPy uses cumsum/cumprod for these
        np_op = "cumsum" if reduce_op == "cumulative_sum" else "cumprod"
    if reduce_op in {"prod", "cumulative_prod"}:
        # To avoid overflow, create a1 and a2 with small values
        na1 = np.linspace(0, 0.1, np.prod(a1.shape), dtype=np.float32).reshape(a1.shape)
        a1 = blosc2.asarray(na1)
        na2 = np.linspace(0, 0.5, np.prod(a1.shape), dtype=np.float32).reshape(a1.shape)
        a2 = blosc2.asarray(na2)
        expr = a1 + a2 - 0.2
        nres = eval("na1 + na2 - .2")
    else:
        expr = a1 + a2 - a3 * a4
        nres = eval("na1 + na2 - na3 * na4")

    res = getattr(expr, reduce_op)(**reduce_args, **kwargs)
    if reduce_op in {"cumulative_sum", "cumulative_prod"}:
        # NumPy uses cumsum/cumprod
        nres_op = (npcumsum if reduce_op == "cumulative_sum" else npcumprod).__call__
        # Strip out include_initial from reduce_args for numpy (not supported)
        np_reduce_args = {k: v for k, v in reduce_args.items() if k != "include_initial"}
        nres = nres_op(nres, **np_reduce_args)
    else:
        nres = getattr(nres, reduce_op)(**reduce_args)
    if reduce_op in {"cumulative_sum", "cumulative_prod"}:
        # Cumulative ops through compressed chunks accumulate absolute error
        # across chunk boundaries. Use atol only (error is absolute, not relative).
        atol = 1e-8 if a1.dtype == "float64" else 1.0
        rtol = 0
    else:
        atol = 1e-15 if a1.dtype == "float64" else 1e-6
        rtol = atol
    if kwargs != {}:
        if np.ndim(res) > 0:
            assert isinstance(res, blosc2.NDArray)
        else:
            # Full reductions retain the public zero-dimensional array
            # contract even when storage options are supplied.
            assert isinstance(res, np.ndarray)
        np.testing.assert_allclose(res[()], nres, atol=atol, rtol=rtol)
    else:
        np.testing.assert_allclose(res, nres, atol=atol, rtol=rtol)


# TODO: "prod" is not supported here because it overflows with current values
@pytest.mark.parametrize(
    ("reduce_op", "shape_fixture", "axis"),
    [
        pytest.param(
            op,
            shape,
            axis,
            marks=[] if op in {"cumulative_sum", "sum", "min", "mean", "argmax"} else pytest.mark.heavy,
        )
        for op in (
            "cumulative_sum",
            "sum",
            "min",
            "mean",
            "argmax",
            "max",
            "std",
            "var",
            "any",
            "all",
            "argmin",
        )
        for shape in ((NITEMS_SMALL,), (NITEMS,), (NITEMS // 100, 100))
        for axis in (None, 0, 1)
        if (axis is None or axis < len(shape)) and not (op == "cumulative_sum" and axis is None)
    ],
    indirect=["shape_fixture"],
)
def test_reduce_expr_arr(array_fixture, axis, reduce_op):
    a1, a2, a3, a4, na1, na2, na3, na4 = array_fixture
    expr = a1 + a2 - a3 * a4
    nres = eval("na1 + na2 - na3 * na4")
    tol = 1e-12 if a1.dtype == "float64" else 5e-5
    res = getattr(expr, reduce_op)(axis=axis) + getattr(a1, reduce_op)(axis=axis)
    if reduce_op == "cumulative_sum":
        nres_ = npcumsum(nres, axis=axis) + npcumsum(na1, axis=axis)
    else:
        nres_ = getattr(nres, reduce_op)(axis=axis) + getattr(na1, reduce_op)(axis=axis)
    try:
        np.testing.assert_allclose(res, nres_, atol=tol, rtol=tol)
    except AssertionError as e:
        if reduce_op == "cumulative_sum":
            sl = tuple(slice(None, None) if i != axis else -1 for i in range(a1.ndim))
            _nres_ = np.sum(nres, axis=axis) + np.sum(na1, axis=axis)
            npcumsumVsnpsum = np.max(np.abs(nres_[sl] - _nres_))
            blosccumsumVsnpsum = np.max(np.abs(res[sl] - _nres_))
            print(blosccumsumVsnpsum, npcumsumVsnpsum)
            if blosccumsumVsnpsum < npcumsumVsnpsum:
                return
        raise


# Test broadcasting
@pytest.mark.parametrize("reduce_op", _FAST_REDUCTION_OPS)
@pytest.mark.parametrize("axis", [0, (0, 1), None])
@pytest.mark.parametrize("keepdims", [True, False])
@pytest.mark.parametrize(
    "shapes",
    [
        # Both former small sizes used identical ranks/broadcast directions.
        # Keep one small geometry and the opt-in large-array qualification.
        ((5, 5, 5), (5, 5), (5,)),
        pytest.param(((100, 100, 100), (100, 100), (100,)), marks=pytest.mark.heavy),
    ],
)
def test_broadcast_params(axis, keepdims, reduce_op, shapes):
    if reduce_op in ("argmax", "argmin", "cumulative_sum", "cumulative_prod"):
        axis = 1 if isinstance(axis, tuple) else axis
        axis = 0 if reduce_op[:3] == "cum" else axis
    # prod overflows for large array sizes; skip those cases
    if reduce_op == "prod" and np.prod(np.prod(shapes[1])) >= 1e4:
        return
    reduce_args = {"axis": axis}
    if reduce_op in {"cumulative_sum", "cumulative_prod"}:
        if npcumprod.__name__ == "cumulative_prod":
            reduce_args["include_initial"] = keepdims  # include_initial only available in cumulative_
    else:
        reduce_args["keepdims"] = keepdims
    na1 = np.linspace(0, 1, np.prod(shapes[0])).reshape(shapes[0])
    na2 = np.linspace(1, 2, np.prod(shapes[1])).reshape(shapes[1])
    na3 = np.linspace(2, 3, np.prod(shapes[2])).reshape(shapes[2])
    a1 = blosc2.asarray(na1)
    a2 = blosc2.asarray(na2)
    a3 = blosc2.asarray(na3)
    expr1 = a1 + a2 - a3
    assert expr1.shape == shapes[0]
    expr2 = a2 * a3 + 1
    assert expr2.shape == shapes[1]
    # print(f"res: {res.shape} expr1: {expr1.shape} expr2: {expr2.shape}")
    if reduce_op in {"cumulative_sum", "cumulative_prod"}:
        res = expr2 - getattr(expr1, reduce_op)(**reduce_args)
        oploc = "npcumsum" if reduce_op == "cumulative_sum" else "npcumprod"
        expr = f"na2 * na3 + 1 - {oploc}(na1 + na2 - na3, axis={axis}"
        include_initial = reduce_args.get("include_initial", False)
        expr += f", include_initial={keepdims})" if include_initial else ")"
    else:
        res = expr1 - getattr(expr2, reduce_op)(**reduce_args)
        expr = f"na1 + na2 - na3 - (na2 * na3 + 1).{reduce_op}(axis={axis}, keepdims={keepdims})"
    nres = eval(expr)

    tol = 1e-14 if a1.dtype == "float64" else 1e-5
    np.testing.assert_allclose(res[:], nres, atol=tol, rtol=tol)


# Test reductions with item parameter
@pytest.mark.parametrize(
    "reduce_op",
    [
        "sum",
        "prod",
        "min",
        "max",
        "any",
        "all",
        "mean",
        "std",
        "var",
        "argmax",
        "argmin",
        "cumulative_sum",
        "cumulative_prod",
    ],
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("stripes", ["rows", "columns"])
@pytest.mark.parametrize("stripe_len", [2, 10, 15, 100])
@pytest.mark.parametrize("shape", [(10, 30), (30, 10), (50, 50)])
@pytest.mark.parametrize("chunks", [None, (10, 15), (20, 30)])
@pytest.mark.heavy
def test_reduce_item(reduce_op, dtype, stripes, stripe_len, shape, chunks):
    na = np.linspace(0, 1, num=np.prod(shape), dtype=dtype).reshape(shape)
    a = blosc2.asarray(na, chunks=chunks)
    tol = 1e-6 if dtype == np.float32 else 1e-15
    for i in range(0, a.shape[0], stripe_len):
        if stripes == "rows":
            _slice = (slice(i, i + stripe_len), slice(None))
        else:
            _slice = (slice(None), slice(i, i + stripe_len))
        slice_ = na[_slice]
        if slice_.size == 0 and reduce_op not in ("sum", "prod", "cumulative_sum", "cumulative_prod"):
            # For mean, std, and var, numpy just raises a warning, so don't check
            if reduce_op in ("min", "max", "argmin", "argmax"):
                # Check that a ValueError is raised when the slice is empty
                with pytest.raises(ValueError):
                    getattr(a, reduce_op)(item=_slice)
                with pytest.raises(ValueError):
                    getattr(na[_slice], reduce_op)()
        else:
            if reduce_op in ("cumulative_sum", "cumulative_prod"):
                # Blosc2 requires axis for cumulative ops on non-1D arrays.
                # Use the dimension that the stripe iterates over (0 for rows, 1 for columns).
                axis = 0 if stripes == "rows" else 1
                res = getattr(a, reduce_op)(item=_slice, axis=axis)
                # NumPy uses cumsum/cumprod for these operations
                np_op = "cumsum" if reduce_op == "cumulative_sum" else "cumprod"
                nres = getattr(na[_slice], np_op)(axis=axis)
            else:
                res = getattr(a, reduce_op)(item=_slice)
                nres = getattr(na[_slice], reduce_op)()
            np.testing.assert_allclose(res, nres, atol=tol, rtol=tol)


@pytest.mark.parametrize(
    "reduce_op",
    [
        "sum",
        "prod",
        "min",
        "max",
        "any",
        "all",
        "mean",
        "std",
        "var",
        "argmax",
        "argmin",
        "cumulative_sum",
        "cumulative_prod",
    ],
)
def test_reduce_slice(reduce_op):
    shape = (8, 12, 5)
    na = np.linspace(0, 1, num=np.prod(shape)).reshape(shape)
    a = blosc2.asarray(na, chunks=(2, 5, 1))
    tol = 1e-6 if na.dtype == np.float32 else 1e-15
    _slice = (slice(1, 2, 1), slice(3, 7, 1))
    res = getattr(a, reduce_op)(item=_slice, axis=-1)
    if reduce_op == "cumulative_sum":
        oploc = "npcumsum"
    elif reduce_op == "cumulative_prod":
        oploc = "npcumprod"
    else:
        oploc = f"np.{reduce_op}"
    nres = eval(f"{oploc}(na[_slice], axis=-1)")
    np.testing.assert_allclose(res, nres, atol=tol, rtol=tol)

    # Test reductions with slices and strides
    _slice = (slice(1, 2, 1), slice(1, 9, 2))
    res = getattr(a, reduce_op)(item=_slice, axis=1)
    nres = eval(f"{oploc}(na[_slice], axis=1)")
    np.testing.assert_allclose(res, nres, atol=tol, rtol=tol)

    # Test reductions with ints
    _slice = (0, slice(1, 9, 1))
    res = getattr(a, reduce_op)(item=_slice, axis=1)
    nres = eval(f"{oploc}(na[_slice], axis=1)")
    np.testing.assert_allclose(res, nres, atol=tol, rtol=tol)

    _slice = (0, slice(1, 9, 2))
    res = getattr(a, reduce_op)(item=_slice, axis=1)
    nres = eval(f"{oploc}(na[_slice], axis=1)")
    np.testing.assert_allclose(res, nres, atol=tol, rtol=tol)


# Test fast path for reductions
@pytest.mark.parametrize(("chunks", "blocks", "disk", "fill_value", "reduce_op", "axis"), _fast_path_cases())
def test_fast_path(chunks, blocks, disk, fill_value, reduce_op, axis):
    shape = (20, 50, 100)
    urlpath = "a1.b2nd" if disk else None
    if fill_value != 0:
        a = blosc2.full(shape, fill_value, chunks=chunks, blocks=blocks, urlpath=urlpath, mode="w")
    else:
        a = blosc2.zeros(shape, dtype=np.float64, chunks=chunks, blocks=blocks, urlpath=urlpath, mode="w")
    if disk:
        a = blosc2.open(urlpath, mode="r", deserialize="full")
    na = a[:]
    if reduce_op in {"cumulative_sum", "cumulative_prod"}:
        axis = 0 if axis is None else axis
        oploc = "npcumsum" if reduce_op == "cumulative_sum" else "npcumprod"
        nres = eval(f"{oploc}(na, axis={axis})")
    else:
        nres = getattr(na, reduce_op)(axis=axis)
    res = getattr(a, reduce_op)(axis=axis)
    assert np.allclose(res, nres)

    # Try with a slice
    slice_ = (slice(5, 7),)
    if reduce_op in {"cumulative_sum", "cumulative_prod"}:
        axis = 0 if axis is None else axis
        oploc = "npcumsum" if reduce_op == "cumulative_sum" else "npcumprod"
        nres = eval(f"{oploc}((na - .1)[{slice_}], axis={axis})")
    else:
        nres = getattr((na - 0.1)[slice_], reduce_op)(axis=axis)
    res = getattr(a - 0.1, reduce_op)(axis=axis, item=slice_)
    assert np.allclose(res, nres)


# Test miniexpr with slice
@pytest.mark.parametrize(
    ("chunks", "blocks"),
    [
        ((2, 5, 10), (1, 5, 10)),
        pytest.param((1, 3, 7), (1, 3, 5), marks=pytest.mark.heavy),
        pytest.param((5, 6, 10), (3, 3, 7), marks=pytest.mark.heavy),
    ],
)
@pytest.mark.parametrize("disk", [True, False])
@pytest.mark.parametrize("fill_value", [0, 1, pytest.param(0.32, marks=pytest.mark.heavy)])
@pytest.mark.parametrize("reduce_op", _MINIEXPR_REDUCTION_OPS)
def test_miniexpr_slice(chunks, blocks, disk, fill_value, reduce_op):
    shape = (10, 10, 12)
    axis = None
    urlpath = "a1.b2nd" if disk else None
    if fill_value != 0:
        a = blosc2.full(shape, fill_value, chunks=chunks, blocks=blocks, urlpath=urlpath, mode="w")
    else:
        a = blosc2.zeros(shape, dtype=np.float64, chunks=chunks, blocks=blocks, urlpath=urlpath, mode="w")
    if disk:
        a = blosc2.open(urlpath, mode="r", deserialize="full")
    na = a[:]
    # Test slice
    # TODO: Make this work with miniexpr (currently just skips to normal reduction eval)
    slice_ = slice(2, 6)
    b = blosc2.linspace(0, 1, shape=shape, chunks=chunks, blocks=blocks, dtype=a.dtype)
    nb = b[:]
    res = getattr(a + b, reduce_op)(axis=axis, item=slice_)
    nres = getattr((na + nb)[slice_], reduce_op)(axis=axis)
    assert np.allclose(res, nres)


@pytest.mark.parametrize(
    "fill_value", [1, pytest.param(0, marks=pytest.mark.heavy), pytest.param(0.32, marks=pytest.mark.heavy)]
)
@pytest.mark.parametrize(("reduce_op", "axis", "disk"), _save_reduction_cases())
def test_save_version1(disk, fill_value, reduce_op, axis):
    shape = (20, 50, 100)
    if reduce_op in ("argmax", "argmin", "cumulative_sum", "cumulative_prod"):
        axis = 1 if isinstance(axis, tuple) else axis
        axis = 0 if (reduce_op[:3] == "cum" and axis is None) else axis
        shape = (20, 20, 100)
    urlpath = "a1.b2nd" if disk else None
    if fill_value != 0:
        a = blosc2.full(shape, fill_value, urlpath=urlpath, mode="w")
        b = blosc2.full(shape, fill_value - 0.1, urlpath="b.b2nd", mode="w")
    else:
        a = blosc2.zeros(shape, dtype=np.float64, urlpath=urlpath, mode="w")
        b = blosc2.zeros(shape, dtype=np.float64, urlpath="b.b2nd", mode="w") - 0.1
    if disk:
        a = blosc2.open(urlpath, mode="r", deserialize="full")
        b = blosc2.open("b.b2nd", mode="r", deserialize="full")
    na = a[:]
    nb = b[:]

    # A reduction in the back
    expr = f"a + {reduce_op}(b, axis={axis}) + 1"
    lexpr = blosc2.lazyexpr(expr)
    assert lexpr.shape == a.shape
    if disk:
        lexpr.save("out.b2nd")
        lexpr = blosc2.open("out.b2nd", mode="r", deserialize="full")
    res = lexpr.compute()
    if reduce_op in {"cumulative_sum", "cumulative_prod"}:
        oploc = "npcumsum" if reduce_op == "cumulative_sum" else "npcumprod"
        nres = na + eval(f"{oploc}(nb, axis={axis})") + 1
    else:
        nres = na + getattr(nb, reduce_op)(axis=axis) + 1
    assert np.allclose(res[()], nres)

    if disk:
        blosc2.remove_urlpath("a1.b2nd")
        blosc2.remove_urlpath("b.b2nd")
        blosc2.remove_urlpath("out.b2nd")


@pytest.mark.parametrize(
    "fill_value", [1, pytest.param(0, marks=pytest.mark.heavy), pytest.param(0.32, marks=pytest.mark.heavy)]
)
@pytest.mark.parametrize(("reduce_op", "axis", "disk"), _save_reduction_cases())
def test_save_version2(disk, fill_value, reduce_op, axis):
    shape = (20, 50, 100)
    if reduce_op in ("argmax", "argmin", "cumulative_sum", "cumulative_prod"):
        axis = 1 if isinstance(axis, tuple) else axis
        axis = 0 if (reduce_op[:3] == "cum" and axis is None) else axis
        shape = (20, 20, 100)
    urlpath = "a1.b2nd" if disk else None
    if fill_value != 0:
        a = blosc2.full(shape, fill_value, urlpath=urlpath, mode="w")
        b = blosc2.full(shape, fill_value - 0.1, urlpath="b.b2nd", mode="w")
    else:
        a = blosc2.zeros(shape, dtype=np.float64, urlpath=urlpath, mode="w")
        b = blosc2.zeros(shape, dtype=np.float64, urlpath="b.b2nd", mode="w") - 0.1
    if disk:
        a = blosc2.open(urlpath, mode="r", deserialize="full")
        b = blosc2.open("b.b2nd", mode="r", deserialize="full")
    na = a[:]
    nb = b[:]

    # A reduction in front
    expr = f"a.{reduce_op}(axis={axis}) + b"
    lexpr = blosc2.lazyexpr(expr, operands={"a": a, "b": b})
    if disk:
        lexpr.save("out.b2nd")
        lexpr = blosc2.open("out.b2nd", mode="r", deserialize="full")
    res = lexpr.compute()
    if reduce_op in {"cumulative_sum", "cumulative_prod"}:
        oploc = "npcumsum" if reduce_op == "cumulative_sum" else "npcumprod"
        nres = eval(f"{oploc}(na, axis={axis})") + nb
    else:
        nres = getattr(na, reduce_op)(axis=axis) + nb
    assert np.allclose(res[()], nres)

    if disk:
        blosc2.remove_urlpath("a1.b2nd")
        blosc2.remove_urlpath("b.b2nd")
        blosc2.remove_urlpath("out.b2nd")


@pytest.mark.parametrize(
    "fill_value", [1, pytest.param(0, marks=pytest.mark.heavy), pytest.param(0.32, marks=pytest.mark.heavy)]
)
@pytest.mark.parametrize(("reduce_op", "axis", "disk"), _save_reduction_cases())
def test_save_version3(disk, fill_value, reduce_op, axis):
    shape = (20, 50, 100)
    if reduce_op in ("argmax", "argmin", "cumulative_sum", "cumulative_prod"):
        axis = 1 if isinstance(axis, tuple) else axis
        axis = 0 if (reduce_op[:3] == "cum" and axis is None) else axis
        shape = (20, 20, 100)
    urlpath = "a1.b2nd" if disk else None
    if fill_value != 0:
        a = blosc2.full(shape, fill_value, urlpath=urlpath, mode="w")
        b = blosc2.full(shape, fill_value - 0.1, urlpath="b.b2nd", mode="w")
    else:
        a = blosc2.zeros(shape, dtype=np.float64, urlpath=urlpath, mode="w")
        b = blosc2.zeros(shape, dtype=np.float64, urlpath="b.b2nd", mode="w") - 0.1
    if disk:
        a = blosc2.open(urlpath, mode="r", deserialize="full")
        b = blosc2.open("b.b2nd", mode="r", deserialize="full")
    na = a[:]
    nb = b[:]

    # A reduction as a function
    expr = f"{reduce_op}(a, axis={axis}) + b"
    lexpr = blosc2.lazyexpr(expr, operands={"a": a, "b": b})
    if disk:
        lexpr.save("out.b2nd")
        lexpr = blosc2.open("out.b2nd", mode="r", deserialize="full")
    res = lexpr.compute()
    if reduce_op in {"cumulative_sum", "cumulative_prod"}:
        oploc = "npcumsum" if reduce_op == "cumulative_sum" else "npcumprod"
        nres = eval(f"{oploc}(na, axis={axis})") + nb
    else:
        nres = getattr(na, reduce_op)(axis=axis) + nb
    assert np.allclose(res[()], nres)

    if disk:
        blosc2.remove_urlpath("a1.b2nd")
        blosc2.remove_urlpath("b.b2nd")
        blosc2.remove_urlpath("out.b2nd")


@pytest.mark.parametrize(
    "fill_value", [1, pytest.param(0, marks=pytest.mark.heavy), pytest.param(0.32, marks=pytest.mark.heavy)]
)
@pytest.mark.parametrize(("reduce_op", "axis", "disk"), _save_reduction_cases())
def test_save_version4(disk, fill_value, reduce_op, axis):
    if reduce_op in ("argmax", "argmin", "cumulative_sum", "cumulative_prod"):
        axis = 1 if isinstance(axis, tuple) else axis
        axis = 0 if (reduce_op[:3] == "cum" and axis is None) else axis
        shape = (20, 20, 100)
    shape = (20, 50, 100)
    urlpath = "a1.b2nd" if disk else None
    if fill_value != 0:
        a = blosc2.full(shape, fill_value, urlpath=urlpath, mode="w")
        b = blosc2.full(shape, fill_value - 0.1, urlpath="b.b2nd", mode="w")
    else:
        a = blosc2.zeros(shape, dtype=np.float64, urlpath=urlpath, mode="w")
        b = blosc2.zeros(shape, dtype=np.float64, urlpath="b.b2nd", mode="w") - 0.1
    if disk:
        a = blosc2.open(urlpath, mode="r", deserialize="full")
        b = blosc2.open("b.b2nd", mode="r", deserialize="full")
    na = a[:]

    # Just a single reduction
    expr = f"a.{reduce_op}(axis={axis})"
    lexpr = blosc2.lazyexpr(expr, operands={"a": a})
    if disk:
        lexpr.save("out.b2nd")
        lexpr = blosc2.open("out.b2nd", mode="r", deserialize="full")
    res = lexpr.compute()
    if reduce_op in {"cumulative_sum", "cumulative_prod"}:
        oploc = "npcumsum" if reduce_op == "cumulative_sum" else "npcumprod"
        nres = eval(f"{oploc}(na, axis={axis})")
    else:
        nres = getattr(na, reduce_op)(axis=axis)
    assert np.allclose(res[()], nres)

    if disk:
        blosc2.remove_urlpath("a1.b2nd")
        blosc2.remove_urlpath("b.b2nd")
        blosc2.remove_urlpath("out.b2nd")


@pytest.mark.parametrize("shape", [(10,), (10, 10), (10, 10, 10)])
@pytest.mark.parametrize("disk", [True, False])
@pytest.mark.parametrize("compute", [True, False])
def test_save_constructor_reduce(shape, disk, compute):
    lshape = math.prod(shape)
    urlpath_a = "a.b2nd" if disk else None
    urlpath_b = "b.b2nd" if disk else None
    a = blosc2.arange(lshape, shape=shape, urlpath=urlpath_a, mode="w")
    b = blosc2.ones(shape, urlpath=urlpath_b, mode="w")
    expr = f"arange({lshape}).sum() + a + ones({shape}).sum() + b + 1"
    lexpr = blosc2.lazyexpr(expr)
    if disk:
        lexpr.save("out.b2nd")
        lexpr = blosc2.open("out.b2nd", mode="r", deserialize="full")
    if compute:
        res = lexpr.compute()
        res = res[()]  # for later comparison with nres
    else:
        res = lexpr[()]
    na = np.arange(lshape).reshape(shape).sum()
    nb = np.ones(shape).sum()
    nres = na + a[:] + nb + b[:] + 1
    assert np.allclose(res[()], nres)
    if disk:
        blosc2.remove_urlpath(urlpath_a)
        blosc2.remove_urlpath(urlpath_b)
        blosc2.remove_urlpath("out.b2nd")


@pytest.mark.parametrize("shape", [(10,), (10, 10), (10, 10, 10)])
@pytest.mark.parametrize("disk", [True, False])
@pytest.mark.parametrize("compute", [True, False])
def test_save_constructor_reduce2(shape, disk, compute):
    lshape = math.prod(shape)
    urlpath_a = "a.b2nd" if disk else None
    urlpath_b = "b.b2nd" if disk else None
    a = blosc2.arange(lshape, shape=shape, urlpath=urlpath_a, mode="w")
    b = blosc2.ones(shape, urlpath=urlpath_b, mode="w")
    expr = "sum(a + 1) + (b + 2).sum() + 3"
    lexpr = blosc2.lazyexpr(expr)
    if disk:
        lexpr.save("out.b2nd")
        lexpr = blosc2.open("out.b2nd", mode="r", deserialize="full")
    if compute:
        res = lexpr.compute()
        res = res[()]  # for later comparison with nres
    else:
        res = lexpr[()]
    na = np.arange(lshape).reshape(shape)
    nb = np.ones(shape)
    nres = np.sum(na + 1) + (nb + 2).sum() + 3
    assert np.allclose(res, nres)
    assert res.dtype == nres.dtype
    if disk:
        blosc2.remove_urlpath(urlpath_a)
        blosc2.remove_urlpath(urlpath_b)
        blosc2.remove_urlpath("out.b2nd")


def test_reduction_index():
    shape = (20, 20)
    a = blosc2.linspace(0, 20, num=np.prod(shape), shape=shape)
    arr = blosc2.lazyexpr("sum(a, axis=0)", {"a": a})
    newarr = arr.compute()
    assert arr[:10].shape == (10,)
    assert arr[0].shape == ()
    assert arr.shape == newarr.shape

    a = blosc2.ones(shape=(0, 0))
    with pytest.raises(np.exceptions.AxisError):
        arr = blosc2.lazyexpr("sum(a, axis=(0, 1, 2))", {"a": a})
    with pytest.raises(ValueError):
        arr = blosc2.lazyexpr("sum(a, axis=(0, 0))", {"a": a})


def test_reduction_scalar_getitem():
    # Issue #457: slicing a full-reduction expression must slice the operands
    # first, e.g. lazyexpr("mean(a + b)")[:10] means mean((a + b)[:10]).
    na = np.arange(20, dtype=np.float64)
    nb = na * 2
    a = blosc2.asarray(na)
    b = blosc2.asarray(nb)
    for op in ("sum", "mean", "max", "min", "prod", "std", "var"):
        lexpr = blosc2.lazyexpr(f"{op}(a + b)", {"a": a, "b": b})
        expected = getattr(np, op)((na + nb)[:10])
        np.testing.assert_allclose(lexpr[:10], expected)
        np.testing.assert_allclose(lexpr.slice(slice(0, 10)), expected)
    # Full slice and numpy operands
    lexpr = blosc2.lazyexpr("mean(a + b)", {"a": a, "b": b})
    np.testing.assert_allclose(lexpr[:], np.mean(na + nb))
    lexpr = blosc2.lazyexpr("mean(a + b)", {"a": na, "b": nb})
    np.testing.assert_allclose(lexpr[:10], np.mean((na + nb)[:10]))


@pytest.mark.parametrize(
    ("shape_x", "shape_y"),
    [((10, 10), (10,)), ((10, 10), (10, 1)), ((10, 10), (1, 10)), ((2, 3, 4), (4,)), ((2, 3, 4), (3, 1))],
)
@pytest.mark.parametrize("item", [slice(0, 3), (slice(0, 3), slice(0, 2)), (Ellipsis, slice(0, 2))])
def test_reduction_scalar_getitem_broadcast(shape_x, shape_y, item):
    # An operand that only broadcasts has fewer axes than the expression, so it
    # cannot take the index verbatim (issue #457)
    nx = np.arange(math.prod(shape_x), dtype="f8").reshape(shape_x)
    ny = (np.arange(math.prod(shape_y), dtype="f8") + 1).reshape(shape_y)
    lexpr = blosc2.lazyexpr("mean(x + y)", {"x": blosc2.asarray(nx), "y": blosc2.asarray(ny)})
    np.testing.assert_allclose(lexpr[item], np.mean((nx + ny)[item]))


@pytest.mark.parametrize(
    "item", [np.array([0, 1, 2]), np.array([True] * 5 + [False] * 5), np.int64(1), 1, slice(0, 3)]
)
def test_reduction_partial_getitem_fancy(item):
    # Indexing a partial reduction slices its result, and the index may well be
    # an array: deciding that must not compare an array against a slice
    npa = np.arange(100, dtype="f8").reshape(10, 10)
    lexpr = blosc2.lazyexpr("sum(x, axis=0)", {"x": blosc2.asarray(npa)})
    np.testing.assert_allclose(lexpr[item], npa.sum(axis=0)[item])


@pytest.mark.parametrize(
    "item",
    [
        (slice(0, 3), np.array([0, 1])),
        (slice(0, 3), [0, 1]),
        (slice(0, 3), np.array([True] * 5 + [False] * 5)),
        (slice(0, 3), np.int64(1)),
        (slice(0, 3), 1),
        (1, slice(0, 3)),
        (slice(0, 3), None),
        (slice(0, 3), Ellipsis),
    ],
)
def test_reduction_scalar_getitem_mixed_tuple(item):
    # A tuple pairing a slice with a fancy component keeps NumPy's meaning when
    # the operands share a shape; the broadcast machinery only knows slices
    npa = np.arange(100, dtype="f8").reshape(10, 10)
    npb = np.ones((10, 10), dtype="f8")
    lexpr = blosc2.lazyexpr("mean(x + z)", {"x": blosc2.asarray(npa), "z": blosc2.asarray(npb)})
    np.testing.assert_allclose(lexpr[item], np.mean((npa + npb)[item]))


@pytest.mark.parametrize("item", [np.array([0, 1, 2]), np.int64(1), 1, [0, 1]])
def test_reduction_scalar_getitem_non_slice(item):
    # A full reduction is 0-d, so a non-slice index is as invalid as in NumPy
    na = np.arange(20, dtype="f8")
    lexpr = blosc2.lazyexpr("mean(a)", {"a": blosc2.asarray(na)})
    with pytest.raises(IndexError):
        lexpr[item]


def test_reduction_scalar_getitem_mixed_index():
    # A tuple mixing a slice with a fancy array indexes each operand directly;
    # it cannot go through the broadcast-slice machinery (which assumes slices)
    nx = np.arange(100, dtype="f8").reshape(10, 10)
    lexpr = blosc2.lazyexpr("mean(x + y)", {"x": blosc2.asarray(nx), "y": blosc2.asarray(np.ones((1, 10)))})
    np.testing.assert_allclose(lexpr[0:3, np.array([0, 1])], np.mean((nx + 1)[0:3, [0, 1]]))
    # ... and a broadcast-only operand degrades to NumPy's own error
    lexpr = blosc2.lazyexpr("mean(x + y)", {"x": nx, "y": np.ones(10)})
    with pytest.raises(IndexError):
        lexpr[0:3, np.array([0, 1])]


@pytest.mark.parametrize("idx", [0, 1, (0,), slice(1, 2), (slice(0, 1),), slice(0, 4), (0, 2)])
def test_reduction_index2(idx):
    N = 10
    shape = (N, N, N)
    a = blosc2.linspace(0, 1, num=np.prod(shape), shape=(N, N, N))
    expr = blosc2.lazyexpr("a.sum(axis=1)")
    out = expr[idx]
    na = blosc2.asarray(a)
    nout = na.sum(axis=1)[idx]
    assert out.shape == nout.shape
    assert np.allclose(out, nout)


def test_slice_lazy():
    shape = (20, 20)
    a = blosc2.linspace(0, 20, num=np.prod(shape), shape=shape)
    arr = blosc2.lazyexpr("anarr.slice(slice(10,15)) + 1", {"anarr": a})
    newarr = arr.compute()
    np.testing.assert_allclose(newarr[:], a.slice(slice(10, 15))[:] + 1)


def test_slicebrackets_lazy():
    shape = (20, 20)
    a = blosc2.linspace(0, 20, num=np.prod(shape), shape=shape)
    arr = blosc2.lazyexpr("sum(anarr[10:15], axis=0) + anarr[10:15] + arange(20) + 1", {"anarr": a})
    newarr = arr.compute()
    np.testing.assert_allclose(newarr[:], np.sum(a[10:15], axis=0) + a[10:15] + np.arange(20) + 1)

    # Try with getitem
    a = blosc2.linspace(0, 20, num=np.prod(shape), shape=shape)
    arr = blosc2.lazyexpr("sum(anarr[10:15], axis=0) + anarr[10:15] + arange(20) + 1", {"anarr": a})
    newarr = arr[:3]
    res = np.sum(a[10:15], axis=0) + a[10:15] + np.arange(20) + 1
    np.testing.assert_allclose(newarr, res[:3])

    # Test other cases
    arr = blosc2.lazyexpr("anarr[10:15, 2:9] + 1", {"anarr": a})
    newarr = arr.compute()
    np.testing.assert_allclose(newarr[:], a[10:15, 2:9] + 1)

    arr = blosc2.lazyexpr("anarr[10:15][2:9] + 1", {"anarr": a})
    newarr = arr.compute()
    np.testing.assert_allclose(newarr[:], a[10:15][2:9] + 1)

    arr = blosc2.lazyexpr("sum(anarr[10:15], axis=1) + 1", {"anarr": a})
    newarr = arr.compute()
    np.testing.assert_allclose(newarr[:], np.sum(a[10:15], axis=1) + 1)

    arr = blosc2.lazyexpr("anarr[10] + 1", {"anarr": a})
    newarr = arr.compute()
    np.testing.assert_allclose(newarr[:], a[10] + 1)

    arr = blosc2.lazyexpr("anarr[10, 1] + 1", {"anarr": a})
    newarr = arr[:]
    np.testing.assert_allclose(newarr, a[10, 1] + 1)


def test_reduce_string():
    shape = (10, 10, 2)

    # Create a NDArray from a NumPy array
    npa = np.linspace(0, 1, np.prod(shape), dtype=np.float32).reshape(shape)
    npb = np.linspace(1, 2, np.prod(shape), dtype=np.float64).reshape(shape)
    npc = npa**2 + npb**2 + 2 * npa * npb + 1

    a = blosc2.asarray(npa)
    b = blosc2.asarray(npb)

    # Get a LazyExpr instance
    c = a**2 + b**2 + 2 * a * b + 1
    # Evaluate: output is a NDArray
    d = blosc2.lazyexpr("sl + c.sum() + a.std()", operands={"a": a, "c": c, "sl": a.slice((1, 1))})
    sum = d[()]
    npsum = npa[1, 1] + np.sum(npc) + np.std(npa)
    np.testing.assert_allclose(sum, npsum, rtol=1e-6, atol=1e-6)


def test_reductions_where_ndarray_and_lazyexpr():
    na = np.arange(1, 7, dtype=np.float64).reshape(2, 3)
    a = blosc2.asarray(na)
    mask = a > 2
    nmask = na > 2

    np.testing.assert_allclose(a.sum(axis=0, where=mask), np.sum(na, axis=0, where=nmask))
    np.testing.assert_allclose((a * 2).sum(axis=0, where=mask), np.sum(na * 2, axis=0, where=nmask))
    np.testing.assert_allclose(a.prod(axis=0, where=mask), np.prod(na, axis=0, where=nmask))
    np.testing.assert_allclose(a.mean(axis=0, where=mask), np.mean(na, axis=0, where=nmask))
    np.testing.assert_allclose(a.var(axis=0, where=mask), np.var(na, axis=0, where=nmask))
    np.testing.assert_allclose(a.std(axis=0, where=mask), np.std(na, axis=0, where=nmask))
    np.testing.assert_allclose(a.min(axis=0, where=mask), np.min(na, axis=0, where=nmask, initial=np.inf))
    np.testing.assert_allclose(a.max(axis=0, where=mask), np.max(na, axis=0, where=nmask, initial=-np.inf))


@pytest.mark.parametrize(
    ("dtype", "op", "ddof", "keepdims", "offset"),
    [
        (dtype, op, (offset_index + dtype_index) % 2, bool((offset_index + op_index) % 2), offset)
        for dtype_index, dtype in enumerate((np.float32, np.float64))
        for op_index, op in enumerate(("std", "var"))
        for offset_index, offset in enumerate((0, 1e4, -1e4))
    ],
)
def test_std_var_full_reduction(dtype, op, ddof, keepdims, offset):
    rng = np.random.default_rng(42)
    na = (offset + rng.normal(scale=3, size=(37, 40, 50))).astype(dtype)
    a = blosc2.asarray(na, chunks=(10, 20, 50), blocks=(5, 10, 25))
    res = getattr(a, op)(ddof=ddof, keepdims=keepdims)
    expected = getattr(na.astype(np.float64), op)(ddof=ddof, keepdims=keepdims)
    assert np.asarray(res).dtype == getattr(na, op)().dtype
    assert np.shape(res) == np.shape(expected)
    np.testing.assert_allclose(res, expected, rtol=1e-5 if dtype == np.float32 else 1e-12)
    # Same through a lazy expression and the module-level functions
    res = getattr(blosc2, op)(a + 1, ddof=ddof, keepdims=keepdims)
    assert np.asarray(res).dtype == getattr(na, op)().dtype
    np.testing.assert_allclose(res, expected, rtol=1e-5 if dtype == np.float32 else 1e-12)


@pytest.mark.parametrize("op", ["std", "var"])
def test_std_var_full_reduction_wider_dtype(op):
    # A float64 result of float32 data takes float64 deviations from the mean, as NumPy does
    rng = np.random.default_rng(1)
    na = (rng.random(400_000) + 1e6).astype(np.float32)
    a = blosc2.asarray(na)
    res = getattr(a, op)(dtype=np.float64)
    assert np.asarray(res).dtype == np.float64
    np.testing.assert_allclose(res, getattr(np, op)(na, dtype=np.float64), rtol=1e-6)


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_std_var_full_reduction_nonfinite(value):
    na = np.arange(1000, dtype=np.float64).reshape(10, 100)
    na[3, 7] = value
    a = blosc2.asarray(na, chunks=(5, 50), blocks=(5, 10))
    with np.errstate(invalid="ignore"):
        np.testing.assert_array_equal(a.std(), np.std(na))
        np.testing.assert_array_equal(a.var(), np.var(na))


@pytest.mark.parametrize(
    ("chunks", "blocks", "axis", "op"),
    [
        ((10, 20, 50), ((5, 20, 50), (1, 4, 50), (5, 10, 25))[(op_index + axis_index) % 3], axis, op)
        for op_index, op in enumerate(("sum", "max", "argmin", "cumulative_sum"))
        for axis_index, axis in enumerate((0, 1, 2, (0, 2), None))
        if not (op in ("argmin", "cumulative_sum") and isinstance(axis, tuple))
        and not (op == "cumulative_sum" and axis is None)
    ],
)
def test_reduction_axis_chunk_layouts(chunks, blocks, axis, op):
    rng = np.random.default_rng(3)
    na = rng.integers(-1000, 1000, size=(37, 45, 50)).astype(np.float64)
    nb = rng.integers(-1000, 1000, size=(37, 45, 50)).astype(np.float64)
    a = blosc2.asarray(na, chunks=chunks, blocks=blocks)
    b = blosc2.asarray(nb, chunks=chunks, blocks=blocks)
    for expr, nexpr in [(a, na), (a + b, na + nb)]:
        res = getattr(expr, op)(axis=axis)
        # npcumsum: np.cumulative_sum is NumPy >= 2.1 only
        expected = (npcumsum if op == "cumulative_sum" else getattr(np, op))(nexpr, axis=axis)
        np.testing.assert_array_equal(res[()] if isinstance(res, blosc2.NDArray) else res, expected)
        if op in ("sum", "max"):
            res = getattr(expr, op)(axis=axis, keepdims=True)
            np.testing.assert_array_equal(res, getattr(np, op)(nexpr, axis=axis, keepdims=True))


@pytest.mark.parametrize("case", ["float32_literal", "int64_literal", "int64_inexact_literal"])
def test_comparison_reduction_preserves_operand_typing(case):
    if case == "float32_literal":
        data = np.full(12, 0.1, dtype=np.float32)
        literal = 0.1
    else:
        data = 2**53 + np.arange(-6, 6, dtype=np.int64)
        literal = 2**53 + (case == "int64_inexact_literal")
    a = blosc2.asarray(data, chunks=(6,), blocks=(3,))
    expr = a > literal if case == "float32_literal" else a == literal
    expected = data > literal if case == "float32_literal" else data == literal

    for name in ("sum", "any", "all"):
        np.testing.assert_array_equal(getattr(expr, name)(), getattr(expected, name)())
    np.testing.assert_array_equal(expr.sum(item=slice(1, 10)), expected[1:10].sum())


@pytest.mark.skipif(blosc2.IS_WASM, reason="Native scalar reductions are disabled on WASM")
def test_numeric_reduction_retains_miniexpr(monkeypatch, native_graph_runtime):
    data = np.arange(12, dtype=np.float32)
    a = blosc2.asarray(data, chunks=(6,), blocks=(3,))
    from blosc2.typed_graph import TypedGraphSchedule

    owner, method = TypedGraphSchedule, "execute_arrays"
    original = getattr(owner, method)
    reports = []

    def record_typed(self, *args, **kwargs):
        result, report = original(self, *args, **kwargs)
        reports.append(report)
        return result, report

    monkeypatch.setattr(owner, method, record_typed)
    np.testing.assert_array_equal(a.sum(), data.sum())
    assert len(reports) == 1
    assert reports[0]["route"] == "c-blosc2-typed-storage"


@pytest.mark.parametrize(
    ("dtype", "axis", "keepdims", "use_where"),
    [
        (dtype, axis, bool((dtype_index + axis_index + masked) % 2), masked)
        for dtype_index, dtype in enumerate((np.float32, np.float64, np.complex64, np.int32, np.bool_))
        for axis_index, axis in enumerate((None, 0))
        for masked in (False, True)
    ],
)
def test_mean_dtype_matches_numpy(dtype, axis, keepdims, use_where):
    # A float32 mean stays float32: NumPy 1.x makes a float32 scalar over a Python int float64
    # (and an array over a count above 65535), and the int64 counts of where= do so in any version
    rng = np.random.default_rng(0)
    na = (10 * rng.normal(size=(70_000, 3))).astype(dtype)
    nmask = rng.random(na.shape) < 0.7
    a, mask = blosc2.asarray(na), blosc2.asarray(nmask)
    kwargs = {"axis": axis, "keepdims": keepdims, **({"where": nmask} if use_where else {})}
    res = a.mean(**{**kwargs, "where": mask} if use_where else kwargs)
    assert np.asarray(res).dtype == np.mean(na, **kwargs).dtype
    # Values against a float64 reference: these means are close to 0
    expected = np.mean(na.astype(np.result_type(na.dtype, np.float64)), **kwargs)
    assert np.shape(res) == np.shape(expected)
    np.testing.assert_allclose(res, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    ("pos", "fill", "reduce_op"),
    [
        (pos, fill, op)
        for op in ("min", "max", "any", "all")
        for fill in (False, True)
        for pos in (None, (0, 0), (36, 40), (18, 3))
        if op in ("min", "max") or pos in (None, (36, 40))
    ],
)
def test_reduce_bool_padded_blocks(fill, reduce_op, pos):
    # Chunks and blocks that do not tile the shape leave unwritten padding blocks, whose
    # starting value must be the reduction's identity: True for min, False for max. The
    # result stays bool on every path.
    na = np.full((37, 41), fill)
    if pos is not None:
        na[pos] = not fill
    a = blosc2.asarray(na, chunks=(20, 25), blocks=(8, 10))
    for arr, narr in ((a, na), (~a, ~na)):
        for axis in (None, 0):
            res = getattr(arr, reduce_op)(axis=axis)
            np.testing.assert_array_equal(res, getattr(narr, reduce_op)(axis=axis))
            assert np.asarray(res).dtype == np.bool_


def test_reduction_dtype_and_storage_bindings(tmp_path):
    a = np.array([[1.5, 2.5, 3.5], [2, 4, 6]], dtype=np.float64)
    x = blosc2.asarray(a, chunks=(2, 2), blocks=(1, 2))
    expr = x + 0
    path = str(tmp_path / "reduced.b2nd")
    out = expr.sum(axis=np.int64(1), dtype=np.int16, chunks=(1,), blocks=(1,), urlpath=path)
    assert out.urlpath == path
    assert out.chunks == (1,)
    np.testing.assert_array_equal(out[:], [6, 12])
    assert expr._native_execution_report
    np.testing.assert_allclose(expr.var(axis=[1], dtype="i1"), [2 / 3, 8 / 3])
    assert expr._native_execution_report
    np.testing.assert_array_equal(expr.cumulative_sum(axis=1, dtype="c16"), a.cumsum(1, dtype="c16"))
    assert expr._native_execution_report


def test_complex_statistics_real_mean_and_filtered_positions():
    a = np.array([0, 3 + 4j, 0, 1 + 1j, 1 + 1j, 0])
    x = blosc2.asarray(a, chunks=(3,), blocks=(2,))
    expr = (x != 0).where(x)
    assert expr.argmin() == 1
    assert expr._native_execution_report
    assert expr.var() == pytest.approx(a[a != 0].var())
    with pytest.warns(np.exceptions.ComplexWarning):
        actual = expr.var(dtype=np.float64)
    assert actual == pytest.approx(np.mean(np.abs(a[a != 0] - a[a != 0].real.mean()) ** 2))
    with pytest.raises(ValueError, match="zero-size array"):
        (x == 8).where(x).max()


def test_half_variance_rounds_after_accumulation():
    a = np.random.default_rng(42).integers(0, 4, (3, 7)).astype(np.float16)
    x = blosc2.asarray(a, chunks=(2, 4), blocks=(1, 3))
    expected = a.astype(np.float64).var(axis=0).astype(np.float16)
    result = x.var(axis=0)
    assert result.dtype == np.dtype("f2")
    np.testing.assert_array_equal(result, expected)


def test_truth_reductions_bind_masks():
    a = np.arange(33).reshape(3, 11)
    x = blosc2.asarray(a, chunks=(2, 4), blocks=(1, 3))
    for op in ("any", "all"):
        mask = a % 2 == 1
        result = getattr(x, op)(axis=1, where=mask)
        np.testing.assert_array_equal(result, getattr(a, op)(axis=1, where=mask))
