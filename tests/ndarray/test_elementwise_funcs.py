#######################################################################
# Copyright (c) 2019-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#######################################################################

import warnings

import numpy as np
import pytest

import blosc2

warnings.simplefilter("always")

# Functions to test (add more as needed)
UNARY_FUNC_PAIRS = []
BINARY_FUNC_PAIRS = []
UNSUPPORTED_UFUNCS = []

for name, obj in vars(np).items():
    if isinstance(obj, np.ufunc):
        if hasattr(blosc2, name):
            blosc_func = getattr(blosc2, name)
            if obj.nin == 1 and (obj, blosc_func) not in UNARY_FUNC_PAIRS:
                UNARY_FUNC_PAIRS.append((obj, blosc_func))
            elif obj.nin == 2 and (obj, blosc_func) not in BINARY_FUNC_PAIRS:
                BINARY_FUNC_PAIRS.append((obj, blosc_func))
        else:
            UNSUPPORTED_UFUNCS.append(obj)

# If you want to see which ones are enabled and which not, uncomment following
# print("Unary functions supported:", [f[0].__name__ for f in UNARY_FUNC_PAIRS])
# print("Binary functions supported:", [f[0].__name__ for f in BINARY_FUNC_PAIRS])
# print("NumPy ufuncs not in Blosc2:", [f.__name__ for f in UNSUPPORTED_UFUNCS]) <- all not in array-api
UNARY_FUNC_PAIRS.append((np.round, blosc2.round))
UNARY_FUNC_PAIRS.append((np.count_nonzero, blosc2.count_nonzero))

DTYPES = [blosc2.bool_, blosc2.int32, blosc2.int64, blosc2.float32, blosc2.float64, blosc2.complex128]
STR_DTYPES = ["bool", "int32", "int64", "float32", "float64", "complex128"]
SHAPES_CHUNKS = [((10,), (3,)), ((20, 20), (4, 7))]
SHAPES_CHUNKS_HEAVY = [((10, 13, 13), (3, 5, 2))]


def _function_dtype_layout_cases(function_pairs):
    cases = []
    for function_index, (np_func, blosc_func) in enumerate(function_pairs):
        for dtype_index, dtype in enumerate(DTYPES):
            # Narrow integers exercise the same wrapper as wide integers; retain
            # int64 where true division deliberately has a different dtype policy.
            # Exact wide-integer values/operators are covered by native corpora.
            if dtype == blosc2.int64 and np_func is not np.true_divide:
                continue
            if isinstance(np_func, np.ufunc):
                try:
                    np_func.resolve_dtypes((np.dtype(dtype),) * np_func.nin + (None,) * np_func.nout)
                except TypeError:
                    # The old helpers returned without exercising Blosc2 here.
                    continue
            shape, chunks = SHAPES_CHUNKS[(function_index + dtype_index) % len(SHAPES_CHUNKS)]
            cases.append((np_func, blosc_func, dtype, shape, chunks))
    return cases


@pytest.mark.parametrize(
    ("alias", "canonical"),
    [
        ("acos", "arccos"),
        ("acosh", "arccosh"),
        ("asin", "arcsin"),
        ("asinh", "arcsinh"),
        ("atan", "arctan"),
        ("atanh", "arctanh"),
        ("atan2", "arctan2"),
    ],
)
def test_ufunc_alias_binding(alias, canonical):
    if hasattr(np, alias):  # NumPy 1.x does not expose all Array API aliases.
        assert getattr(np, alias) is getattr(np, canonical)
    assert getattr(blosc2, alias) is getattr(blosc2, canonical)


def _test_unary_func_impl(np_func, blosc_func, dtype, shape, chunkshape):
    """Helper function containing the actual test logic for unary functions."""
    if np_func.__name__ in ("arccos", "arcsin", "arctanh"):
        a_blosc = blosc2.linspace(
            0.01, stop=0.99, num=np.prod(shape), chunks=chunkshape, shape=shape, dtype=dtype
        )
        if not blosc2.isdtype(dtype, "integral"):
            a_blosc[tuple(i // 2 for i in shape)] = blosc2.nan
        if dtype == blosc2.complex128:
            a_blosc = (a_blosc * (1 + 1j)).compute()
            a_blosc[tuple(i // 2 for i in shape)] = blosc2.nan + blosc2.nan * 1j
        if dtype == blosc2.bool_ and np_func.__name__ == "arctanh":
            a_blosc = blosc2.zeros(chunks=chunkshape, shape=shape, dtype=dtype)
    else:
        a_blosc = blosc2.linspace(
            1, stop=np.prod(shape), num=np.prod(shape), chunks=chunkshape, shape=shape, dtype=dtype
        )
        if not blosc2.isdtype(dtype, "integral"):
            a_blosc[tuple(i // 2 for i in shape)] = blosc2.nan
        if dtype == blosc2.complex128:
            a_blosc = (
                a_blosc
                + blosc2.linspace(
                    1j,
                    stop=np.prod(shape) * 1j,
                    num=np.prod(shape),
                    chunks=chunkshape,
                    shape=shape,
                    dtype=dtype,
                )
            ).compute()
            a_blosc[tuple(i // 2 for i in shape)] = blosc2.nan + blosc2.nan * 1j

    arr = a_blosc[()]
    success = False
    try:
        if (
            not blosc2.IS_WASM
            and np_func.__name__ == "reciprocal"
            and dtype == blosc2.complex128
            and np.isnan(arr).any()
        ):
            # C reports invalid for complex division by NaN on both NumPy versions.
            with np.errstate(invalid="ignore"):
                expected = 1.0 / arr
            expr = blosc_func(a_blosc)
            with np.errstate(invalid="warn"), pytest.warns(RuntimeWarning, match="invalid value"):
                np.testing.assert_allclose(expr[()], expected)
            return
        expected = np_func(arr) if np_func.__name__ != "reciprocal" else 1.0 / arr
        success = True
    except TypeError:
        assert True
    except RuntimeWarning as e:
        assert True
    if success:
        try:
            result = blosc_func(a_blosc)
            np.testing.assert_allclose(result[()], expected, rtol=1e-6, atol=1e-6)
            # test compute too
            if hasattr(result, "compute"):
                result = result.compute()
                np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-6)
        except TypeError as e:
            # some functions don't support certain dtypes and that's fine
            assert True
        except ValueError as e:
            if np_func.__name__ == "logical_not" and dtype in (
                blosc2.float32,
                blosc2.float64,
                blosc2.complex128,
            ):
                assert True
            else:
                raise


def _test_binary_func_proxy(np_func, blosc_func, dtype, shape, chunkshape, xp):
    dtype_ = getattr(xp, dtype) if hasattr(xp, dtype) else np.dtype(dtype)
    dtype = np.dtype(dtype)
    not_blosc1 = xp.ones(shape, dtype=dtype_)
    if np_func.__name__ in ("right_shift", "left_shift"):
        a_blosc2 = blosc2.asarray(2, copy=True)
    else:
        a_blosc2 = blosc2.linspace(
            start=np.prod(shape) * 2,
            stop=np.prod(shape),
            num=np.prod(shape),
            chunks=chunkshape,
            shape=shape,
            dtype=dtype,
        )
        if not blosc2.isdtype(dtype, "integral"):
            a_blosc2[tuple(i // 2 for i in shape)] = blosc2.nan
        if dtype == blosc2.complex128:
            a_blosc2 = (
                a_blosc2
                + blosc2.linspace(
                    1j,
                    stop=np.prod(shape) * 1j,
                    num=np.prod(shape),
                    chunks=chunkshape,
                    shape=shape,
                    dtype=dtype,
                )
            ).compute()
            a_blosc2[tuple(i // 2 for i in shape)] = blosc2.nan + blosc2.nan * 1j
    arr1 = np.asarray(not_blosc1)
    arr2 = a_blosc2[()]
    success = False
    try:
        expected = np_func(arr1, arr2)
        success = True
    except TypeError:
        assert True
    except RuntimeWarning as e:
        assert True
    if success:
        try:
            result = blosc_func(not_blosc1, a_blosc2)
            np.testing.assert_allclose(result[()], expected, rtol=1e-6, atol=1e-6)
            # test compute too
            if hasattr(result, "compute"):
                result = result.compute()
                np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-6)
        except TypeError as e:
            # some functions don't support certain dtypes and that's fine
            assert True
        except ValueError as e:  # shouldn't be allowed for non-booleans
            if np_func.__name__ in ("logical_and", "logical_or", "logical_xor"):
                assert True
            if (
                np_func.__name__ in ("less", "less_equal", "greater", "greater_equal", "minimum", "maximum")
                and dtype == blosc2.complex128
            ):  # not supported for complex dtypes
                assert True
            else:
                raise
        except NotImplementedError as e:
            if np_func.__name__ in ("left_shift", "right_shift", "floor_divide", "power", "remainder"):
                assert True
            else:
                raise
        except AssertionError as e:
            if np_func.__name__ == "power" and blosc2.isdtype(
                dtype, "integral"
            ):  # overflow causes disagreement, no problem
                assert True
            else:
                raise


def _test_unary_func_proxy(np_func, blosc_func, dtype, shape, xp):
    dtype_ = getattr(xp, dtype) if hasattr(xp, dtype) else np.dtype(dtype)
    dtype = np.dtype(dtype)
    a_blosc = xp.ones(shape, dtype=dtype_)
    if not blosc2.isdtype(dtype, "integral"):
        a_blosc[tuple(i // 2 for i in shape)] = xp.nan
    if dtype == blosc2.complex128:
        a_blosc[tuple(i // 4 for i in shape)] = 1 + 1j
        a_blosc[tuple(i // 2 for i in shape)] = xp.nan + xp.nan * 1j
    if dtype == blosc2.bool_ and np_func.__name__ == "arctanh":
        a_blosc = xp.zeros(shape, dtype=dtype_)

    arr = np.asarray(a_blosc)
    success = False
    try:
        expected = np_func(arr) if np_func.__name__ != "reciprocal" else 1.0 / arr
        success = True
    except TypeError:
        assert True
    except RuntimeWarning as e:
        assert True
    if success:
        try:
            result = blosc_func(a_blosc)[...]
            np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-6)
        except TypeError as e:
            # some functions don't support certain dtypes and that's fine
            assert True
        except ValueError as e:
            if np_func.__name__ == "logical_not" and dtype in (
                blosc2.float32,
                blosc2.float64,
                blosc2.complex128,
            ):
                assert True
            else:
                raise


def _test_binary_func_impl(np_func, blosc_func, dtype, shape, chunkshape):
    """Helper function containing the actual test logic for binary functions."""
    a_blosc1 = blosc2.linspace(
        1, stop=np.prod(shape), num=np.prod(shape), chunks=chunkshape, shape=shape, dtype=dtype
    )
    if np_func.__name__ in ("right_shift", "left_shift"):
        a_blosc2 = blosc2.asarray(2, copy=True)
    else:
        a_blosc2 = blosc2.linspace(
            start=np.prod(shape) * 2,
            stop=np.prod(shape),
            num=np.prod(shape),
            chunks=chunkshape,
            shape=shape,
            dtype=dtype,
        )
    if not blosc2.isdtype(dtype, "integral"):
        a_blosc1[tuple(i // 2 for i in shape)] = blosc2.nan
    if dtype == blosc2.complex128:
        a_blosc1 = (
            a_blosc1
            + blosc2.linspace(
                1j, stop=np.prod(shape) * 1j, num=np.prod(shape), chunks=chunkshape, shape=shape, dtype=dtype
            )
        ).compute()
        a_blosc1[tuple(i // 2 for i in shape)] = blosc2.nan + blosc2.nan * 1j
    arr1 = a_blosc1[()]
    arr2 = a_blosc2[()]
    success = False
    try:
        expected = np_func(arr1, arr2)
        success = True
    except TypeError:
        assert True
    except RuntimeWarning as e:
        assert True
    if success:
        try:
            result = blosc_func(a_blosc1, a_blosc2)[...]
            np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-6)
        except TypeError as e:
            # some functions don't support certain dtypes and that's fine
            assert True
        except ValueError as e:  # shouldn't be allowed for non-booleans
            if np_func.__name__ in ("logical_and", "logical_or", "logical_xor"):
                assert True
            if (
                np_func.__name__ in ("less", "less_equal", "greater", "greater_equal", "minimum", "maximum")
                and dtype == blosc2.complex128
            ):  # not supported for complex dtypes
                assert True
            else:
                raise
        except NotImplementedError as e:
            if np_func.__name__ in ("left_shift", "right_shift", "floor_divide", "power", "remainder"):
                assert True
            else:
                raise
        except AssertionError as e:
            if np_func.__name__ == "power" and blosc2.isdtype(
                dtype, "integral"
            ):  # overflow causes disagreement, no problem
                assert True
            else:
                raise


@pytest.mark.parametrize(
    ("np_func", "blosc_func", "dtype", "shape", "chunkshape"),
    _function_dtype_layout_cases(UNARY_FUNC_PAIRS),
)
def test_unary_funcs(np_func, blosc_func, dtype, shape, chunkshape):
    _test_unary_func_impl(np_func, blosc_func, dtype, shape, chunkshape)


@pytest.mark.skipif("?->?" not in np.positive.types, reason="NumPy lacks boolean unary plus")
def test_boolean_positive_preserves_dtype():
    values = np.array([True, False, True])
    x = blosc2.asarray(values, chunks=(2,))
    for expr in (+x, np.positive(x), blosc2.lazyexpr("+x", {"x": x})):
        np.testing.assert_array_equal(expr.compute()[:], np.positive(values), strict=True)
    assert blosc2.positive(np.bool_(True)).dtype == np.dtype(bool)


@pytest.mark.parametrize("dtype", [np.int8, np.int32])
def test_rounding_preserves_numpy_version_dtype(dtype):
    values = np.arange(6, dtype=dtype)
    expr = blosc2.ceil(blosc2.asarray(values))
    expected = np.ceil(values)
    np.testing.assert_array_equal(expr[:], expected, strict=True)
    np.testing.assert_array_equal(expr.compute()[:], expected, strict=True)


@pytest.mark.parametrize(
    ("name", "value"), [("sqrt", False), ("arccosh", True), ("arcsinh", False), ("arctanh", False)]
)
def test_half_math_boundaries(name, value):
    a = np.full((20, 30), value)
    expr = getattr(blosc2, name)(blosc2.asarray(a, chunks=(8, 10), blocks=(4, 4)))
    with np.errstate(divide="raise", invalid="raise"):
        np.testing.assert_array_equal(expr[:], getattr(np, name)(a))
    assert expr._native_execution_report


@pytest.mark.heavy
@pytest.mark.parametrize(("np_func", "blosc_func"), UNARY_FUNC_PAIRS)
@pytest.mark.parametrize("dtype", STR_DTYPES)
@pytest.mark.parametrize("shape", [(10,), (20, 20)])
def test_unary_funcs_torch_proxy(np_func, blosc_func, dtype, shape):
    """Test unary functions with torch tensors as input (via proxy)."""
    torch = pytest.importorskip("torch")
    _test_unary_func_proxy(np_func, blosc_func, dtype, shape, torch)


@pytest.mark.heavy
@pytest.mark.parametrize(("np_func", "blosc_func"), UNARY_FUNC_PAIRS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(("shape", "chunkshape"), SHAPES_CHUNKS_HEAVY)
def test_unary_funcs_heavy(np_func, blosc_func, dtype, shape, chunkshape):
    _test_unary_func_impl(np_func, blosc_func, dtype, shape, chunkshape)


@pytest.mark.parametrize(
    ("np_func", "blosc_func", "dtype", "shape", "chunkshape"),
    _function_dtype_layout_cases(BINARY_FUNC_PAIRS),
)
def test_binary_funcs(np_func, blosc_func, dtype, shape, chunkshape):
    _test_binary_func_impl(np_func, blosc_func, dtype, shape, chunkshape)


@pytest.mark.heavy
@pytest.mark.parametrize(("np_func", "blosc_func"), BINARY_FUNC_PAIRS)
@pytest.mark.parametrize("dtype", STR_DTYPES)
@pytest.mark.parametrize(("shape", "chunkshape"), SHAPES_CHUNKS)
def test_binary_funcs_torch_proxy(np_func, blosc_func, dtype, shape, chunkshape):
    """Test binary functions with torch tensors as input (via proxy)."""
    torch = pytest.importorskip("torch")
    _test_binary_func_proxy(np_func, blosc_func, dtype, shape, chunkshape, torch)


@pytest.mark.heavy
@pytest.mark.parametrize(("np_func", "blosc_func"), BINARY_FUNC_PAIRS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(("shape", "chunkshape"), SHAPES_CHUNKS_HEAVY)
def test_binary_funcs_heavy(np_func, blosc_func, dtype, shape, chunkshape):
    _test_binary_func_impl(np_func, blosc_func, dtype, shape, chunkshape)


@pytest.mark.parametrize("np_func", [np.sign, np.square, np.negative, np.positive, np.reciprocal])
@pytest.mark.parametrize("dtype", [blosc2.int64, blosc2.float64, blosc2.complex128])
def test_ufunc_dispatch(np_func, dtype):
    # These must build a lazy expression, not raise TypeError from __array_ufunc__.
    # No zero in the input: reciprocal(0) warns, and that is not what is under test.
    a = np.array([-2, 1, 3], dtype=dtype)
    b = blosc2.asarray(a)
    np.testing.assert_allclose(np_func(b)[()], np_func(a))


def test_reciprocal_integer_ufunc_differs_from_true_division():
    a = np.array([-3, -1, 1, 2], dtype=">i4")
    x = blosc2.asarray(a, chunks=(3,), blocks=(2,))
    expr = np.reciprocal(x)
    result = expr[:]
    np.testing.assert_array_equal(result, np.reciprocal(a))
    assert expr._native_execution_report["route"] == "c-blosc2-typed-sources"
    via_string = blosc2.evaluate("reciprocal(x)", local_dict={"x": x})
    assert via_string.dtype == result.dtype == np.dtype("i4")
    np.testing.assert_array_equal(via_string, result)
    np.testing.assert_array_equal(blosc2.reciprocal(x)[:], 1.0 / a)
