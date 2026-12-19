"""The stable core owns formula discovery and portable JIT probes."""

import numpy as np
import pytest

import blosc2


def test_formula_width_discovery():
    assert blosc2.blosc2_ext.me_output_dtype("x + y", {"x": "U3", "y": "U2"}) == np.dtype("U5")
    assert blosc2.blosc2_ext.me_output_dtype("sum(x)", {"x": "float64"}) is None
    assert blosc2.blosc2_ext.me_output_dtype("x", {"x": "S7"}) == np.dtype("S7")


def test_jit_probe_uses_portable_preparation():
    def scale(x, n):
        return x * n

    result = blosc2.validate_dsl_jit(scale, {"x": np.float64, "n": 3}, np.float64)
    assert result["valid"]
    assert result["compiled"]
    assert result["status"] == "ME_COMPILE_SUCCESS"


@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize("strings", [False, True])
def test_formula_padded_rows(jit, strings):
    shape, chunks, blocks = (3, 5), (2, 4), (2, 3)
    if strings:
        x = np.full(shape, "abc", dtype="U3")
        y = np.full(shape, "de", dtype="U2")
        expected = np.full(shape, "abcde", dtype="U5")
    else:
        x = np.arange(15, dtype="float64").reshape(shape)
        y = x / 2
        expected = x + y
    operands = {
        "x": blosc2.asarray(x, chunks=chunks, blocks=blocks),
        "y": blosc2.asarray(y, chunks=chunks, blocks=blocks),
    }
    out = blosc2.empty(shape, dtype=expected.dtype, chunks=chunks, blocks=blocks)
    expr = blosc2.lazyexpr("x + y", operands)
    assert expr.compute(out=out, jit=jit) is out
    np.testing.assert_array_equal(out[:], expected)
    assert not out.schunk._has_prefilter


def test_rejected_formula_leaves_destination_usable():
    x = blosc2.asarray(np.arange(8, dtype="float64"))
    out = blosc2.zeros(x.shape, dtype=x.dtype, chunks=x.chunks, blocks=x.blocks)
    with pytest.raises((ValueError, NameError, TypeError)):
        blosc2.lazyexpr("unknown(x)", {"x": x}).compute(out=out, jit=True)
    np.testing.assert_array_equal(out[:], np.zeros(8))
    assert not out.schunk._has_prefilter
    assert (x + 1).compute(out=out) is out
    np.testing.assert_array_equal(out[:], np.arange(8) + 1)
