"""Public reduction results retain array semantics, including full reductions."""

import numpy as np
import pytest

import blosc2

REDUCERS = ("sum", "prod", "min", "max", "mean", "std", "var", "any", "all", "argmin", "argmax")
NUMERIC_REDUCERS = REDUCERS[:7]


@pytest.mark.parametrize("op", REDUCERS)
@pytest.mark.parametrize("frontend", ["function", "method", "expression"])
def test_full_reduction_array_result(op, frontend):
    _check_reduction_result(op, frontend, axis=None, keepdims=False)


@pytest.mark.parametrize(
    ("op", "axis", "keepdims"),
    [("sum", None, True), ("mean", 0, False), ("all", 1, True), ("argmax", 1, True)],
)
def test_shaped_reduction_array_result(op, axis, keepdims):
    # Cover rank retention and partial reductions without retesting every wrapper.
    _check_reduction_result(op, "method", axis, keepdims)


def _check_reduction_result(op, frontend, axis, keepdims):
    values = np.linspace(0.5, 1.5, 24).reshape(4, 6)
    if op in ("any", "all"):
        values = values > 1
    arr = blosc2.asarray(values, chunks=(2, 3), blocks=(1, 3))
    operand = blosc2.lazyexpr("a", {"a": arr}) if frontend == "expression" else arr
    if frontend == "function":
        result = getattr(blosc2, op)(operand, axis=axis, keepdims=keepdims)
    else:
        result = getattr(operand, op)(axis=axis, keepdims=keepdims)
    expected = getattr(np, op)(values, axis=axis, keepdims=keepdims)
    assert not np.isscalar(result)
    assert result.shape == np.shape(expected)
    # Index reductions document DEFAULT_INDEX rather than np.intp, which is
    # narrower on 32-bit WASM targets.
    expected_dtype = blosc2.DEFAULT_INDEX if op in ("argmin", "argmax") else np.asarray(expected).dtype
    assert result.dtype == np.dtype(expected_dtype)
    np.testing.assert_allclose(np.asarray(result), expected)


@pytest.mark.parametrize("op", ["sum", "prod", "any", "all"])
def test_empty_reduction_array_result(op):
    dtype = np.bool_ if op in ("any", "all") else np.float64
    values = np.empty((0,), dtype=dtype)
    result = getattr(blosc2.asarray(values), op)()
    assert isinstance(result, np.ndarray)
    assert result.shape == ()
    np.testing.assert_equal(result, getattr(np, op)(values))


@pytest.mark.parametrize("op", NUMERIC_REDUCERS)
def test_masked_reduction_array_result(op):
    values = np.linspace(0.5, 1.5, 24)
    arr = blosc2.asarray(values, chunks=(6,), blocks=(3,))
    mask = blosc2.asarray(values > 1)
    result = getattr(arr, op)(where=mask)
    assert isinstance(result, np.ndarray)
    assert result.shape == ()
    np.testing.assert_allclose(result, getattr(np, op)(values[values > 1]))


def test_basic_index_shapes_and_half_math_stay_native():
    values = np.arange(60, dtype=np.int8).reshape(6, 10)
    a = blosc2.asarray(values, chunks=(4, 6), blocks=(2, 3))
    expected = np.sqrt(values)
    for key in [(None, 1, slice(None, None, -1)), (2, 4), (slice(None), None, ...)]:
        expr = blosc2.sqrt(a)
        actual = expr[key]
        assert actual.dtype == expected.dtype
        assert actual.shape == expected[key].shape
        np.testing.assert_array_equal(actual, expected[key])
        assert expr._native_execution_report["route"] == "c-blosc2-typed-sources"


def test_resolved_constructor_uses_c_map():
    values = np.arange(59, dtype=np.int32)
    a = blosc2.asarray(values, chunks=(11,), blocks=(3,))
    expr = blosc2.lazyexpr("a + arange(59, dtype='int32')", {"a": a})
    np.testing.assert_array_equal(expr[2::3], (2 * values)[2::3])
    assert expr._native_execution_report["route"] == "c-blosc2-typed-sources"


def test_structured_sources_share_a_single_request(monkeypatch):
    records = np.empty((11, 8), dtype=[("a", "i2"), ("b", "f8")])
    records["a"] = np.arange(88).reshape(11, 8)
    records["b"] = records["a"] / 2
    a = blosc2.asarray(records, chunks=(3, 5), blocks=(2, 2))
    expr = a.fields["a"] + a.fields["b"]
    key = (slice(10, None, -3), slice(None, None, 2))
    expected = records["a"] + records["b"]
    monkeypatch.setattr(blosc2.NDField, "__getitem__", lambda *a, **k: pytest.fail("materialized a field"))
    np.testing.assert_array_equal(expr[key], expected[key])
    np.testing.assert_array_equal(expr.sum(axis=0), expected.sum(axis=0))
    np.testing.assert_array_equal(expr.mean(item=key, axis=1), expected[key].mean(axis=1))
    assert len(expr._native_execution_report["source_chunk_decodes"]) == 2


def test_count_nonzero_array_result():
    arr = blosc2.asarray([0, 1, 2])
    result = blosc2.count_nonzero(arr)
    assert isinstance(result, np.ndarray)
    assert result.shape == ()
    assert result[()] == 2


@pytest.mark.parametrize("axis", [None, 0, (0, 1)])
def test_count_nonzero_structured_field(axis, monkeypatch):
    records = np.ones((5, 7), dtype=[("other", "i2"), ("value", "i4")])
    records["value"] = np.arange(35).reshape(5, 7) % 3 - 1
    arr = blosc2.asarray(records, chunks=(3, 4), blocks=(2, 2))
    field = arr.fields["value"]

    def reject_field_slice(*args, **kwargs):
        pytest.fail("Native count materialized a field slice")

    monkeypatch.setattr(type(field), "__getitem__", reject_field_slice)
    result = blosc2.count_nonzero(field, axis=axis)
    assert isinstance(result, np.ndarray)
    np.testing.assert_array_equal(result, np.count_nonzero(records["value"], axis=axis))


@pytest.mark.parametrize(
    ("op", "axis"),
    [(op, ()) for op in NUMERIC_REDUCERS] + [("sum", (0, 1)), ("std", (0, 1))],
)
def test_interpreter_reduction_array_result(op, axis):
    values = np.linspace(0.9, 1.1, 120).reshape(10, 12)
    arr = blosc2.asarray(values, chunks=(5, 6), blocks=(1, 3))
    with blosc2.jit_options(jit=False):
        result = getattr(arr, op)(axis=axis)
    expected = getattr(np, op)(values, axis=axis)
    assert not np.isscalar(result)
    assert result.shape == np.shape(expected)
    np.testing.assert_allclose(result, expected)
