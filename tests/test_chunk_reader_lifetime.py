"""Persisted chunk prefetch belongs to one invocation, including nested UDF calls."""

import importlib

import numpy as np
import pytest

import blosc2


@pytest.mark.skipif(blosc2.IS_WASM, reason="Persisted prefetch uses Python threads")
@pytest.mark.parametrize("nested_error", [False, True])
def test_nested_persisted_evaluation_owns_and_closes_reader(monkeypatch, tmp_path, nested_error):
    module = importlib.import_module("blosc2.lazyexpr")
    original = module.read_nchunk
    closed = []

    def tracked_reader(arrays, info):
        try:
            yield from original(arrays, info)
        finally:
            closed.append(tuple(array.urlpath for array in arrays))

    monkeypatch.setattr(module, "read_nchunk", tracked_reader)
    values = np.arange(12, dtype=np.int64)
    nested_values = np.arange(100, 104, dtype=np.int64)
    a = blosc2.asarray(values, chunks=(4,), blocks=(2,), urlpath=str(tmp_path / "a.b2nd"))
    b = blosc2.asarray(nested_values, chunks=(4,), blocks=(2,), urlpath=str(tmp_path / "b.b2nd"))

    def fail(inputs, output, offset):
        raise RuntimeError("Nested evaluation failed")

    def increment(inputs, output, offset):
        output[:] = inputs[0] + 1

    nested = blosc2.lazyudf(fail if nested_error else increment, [b], dtype=np.int64)

    def identity(inputs, output, offset):
        output[:] = inputs[0]
        if nested_error:
            with pytest.raises(RuntimeError, match="Nested evaluation failed"):
                nested[:]
        else:
            np.testing.assert_array_equal(nested[:], nested_values + 1)

    result = blosc2.lazyudf(identity, [a], dtype=np.int64)[:]
    np.testing.assert_array_equal(result, values)
    assert closed.count((a.urlpath,)) == 1
    assert closed.count((b.urlpath,)) == 3
