"""Automatic evaluation preserves value-dependent NumPy 1 promotions."""

import importlib

import numpy as np
import pytest

import blosc2

lazy = importlib.import_module("blosc2.lazyexpr")
native = importlib.import_module("blosc2.native_graph")
evaluator = importlib.import_module("blosc2.expression_evaluator")


@pytest.fixture
def value_promotion_policy(monkeypatch):
    # Exercise admission on modern hosts too; numerical expectations always use
    # the installed NumPy. Actual NumPy 1.26 CI checks its promotion semantics.
    for module in (lazy, native, evaluator):
        monkeypatch.setattr(module, "_NUMPY_VALUE_PROMOTION", True)


@pytest.mark.parametrize("persisted", [False, True])
def test_automatic_evaluation_binds_stable_scalar(value_promotion_policy, monkeypatch, tmp_path, persisted):
    values = np.arange(96, dtype=np.float32).reshape(12, 8)
    options = {"urlpath": str(tmp_path / "a.b2nd")} if persisted else {}
    a = blosc2.asarray(values, chunks=(3, 8), blocks=(1, 4), **options)

    def forbidden(*args, **kwargs):
        pytest.fail("A stable float scalar reached Python chunk evaluation")

    monkeypatch.setattr(lazy, "evaluate_chunk", forbidden)
    expr = blosc2.lazyexpr("a + 0.1", {"a": a})
    expected = values + 0.1
    assert expr.dtype == expected.dtype
    assert expr.shape == expected.shape
    np.testing.assert_array_equal(expr[:], expected)
    np.testing.assert_array_equal(expr.compute()[:], expected)
    np.testing.assert_allclose(expr.sum(), expected.sum(), rtol=1e-6)
    np.testing.assert_allclose(expr.sum(axis=0), expected.sum(axis=0), rtol=1e-6)
    np.testing.assert_array_equal(expr[2:5], expected[2:5])
    out = np.empty((12, 16), dtype=expected.dtype)[:, ::2]
    assert expr.compute(out=out) is out
    np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize("value", [0.1, 65536, -65537, np.float64(0.1), np.array(0.1)])
def test_resident_and_cached_scalar_promotion(value_promotion_policy, value):
    x = np.arange(24, dtype=np.float32)
    for _ in range(2):
        operands = {"x": x, "y": value}
        expr = blosc2.lazyexpr("x + y", operands)
        for actual in (blosc2.evaluate("x + y", local_dict=operands), expr[:]):
            expected = x + value
            assert actual.dtype == expected.dtype
            np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("formula", ["x + 1", "x * x"])
def test_dtype_stable_maps_and_reductions_use_c(value_promotion_policy, formula, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("A dtype-stable expression reached a Python reduction loop")

    monkeypatch.setattr(lazy, "chunked_eval", forbidden)
    values = np.arange(60, dtype=np.int16).reshape(6, 10)
    x = blosc2.asarray(values, chunks=(3, 5), blocks=(1, 3))
    expr = blosc2.lazyexpr(formula, {"x": x})
    expected = values + 1 if formula == "x + 1" else values * values
    np.testing.assert_array_equal(expr[:], expected)
    assert expr._native_execution_report
    np.testing.assert_array_equal(expr.sum(axis=0), expected.sum(axis=0))


def test_explicit_native_apis_remain_available(value_promotion_policy, native_graph_runtime):
    x = np.arange(24, dtype=np.float64)
    expr = blosc2.lazyexpr("x + 1", {"x": x})
    np.testing.assert_array_equal(expr.compute(_require_native=True)[:], x + 1)
    kernel = expr.native_kernel()
    np.testing.assert_array_equal(kernel.evaluate_block({"o0": x}, block_shape=x.shape), x + 1)


@pytest.mark.parametrize("scalar", [0.1, np.float64(0.1), np.array(0.1, dtype=np.float64)])
def test_fallback_metadata_preserves_scalar_promotion(value_promotion_policy, monkeypatch, scalar):
    values = np.full(24, 0.1, dtype=np.float32)
    a = blosc2.asarray(values, chunks=(6,), blocks=(3,))

    def forbidden(*args, **kwargs):
        pytest.fail("Metadata preparation read compressed input values")

    with monkeypatch.context() as patch:
        patch.setattr(blosc2.NDArray, "__getitem__", forbidden)
        expr = blosc2.lazyexpr("a + scalar", {"a": a, "scalar": scalar})
        assert expr.dtype == (values + scalar).dtype
        assert expr.shape == values.shape
    np.testing.assert_array_equal(expr[:], values + scalar)
    comparison = blosc2.lazyexpr("a > scalar", {"a": a, "scalar": scalar})
    np.testing.assert_array_equal(comparison[:], values > scalar)
    assert comparison.sum() == (values > scalar).sum()


def test_binding_reuses_scalar_at_different_precisions(value_promotion_policy):
    a = np.full(27, 0.1, dtype="f4")
    b = np.ones(27, dtype="f8")
    k = np.array(0.1, dtype="f8")
    expr = blosc2.lazyexpr("(a + k) * (b + k)", {"a": blosc2.asarray(a), "b": b, "k": k})
    for scalar in (0.1, 0.3):
        k[()] = scalar
        expected = (a + k) * (b + k)
        np.testing.assert_array_equal(expr[:], expected)
        assert expr._native_execution_report
        assert expr.sum() == pytest.approx(expected.sum())


@pytest.mark.skipif(not native._NUMPY_VALUE_PROMOTION, reason="NumPy 1.x value-dependent widening")
def test_integer_literal_widens_before_reduction():
    x = np.arange(60, dtype=np.int16)
    expr = blosc2.lazyexpr("x + 65536", {"x": blosc2.asarray(x)})
    np.testing.assert_array_equal(expr[:], x + 65536)
    assert expr._native_execution_report
    assert expr.sum() == (x + 65536).sum()
