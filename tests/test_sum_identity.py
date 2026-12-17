"""Proven identity maps bypass evaluation without changing sum semantics."""

import numpy as np
import pytest

import blosc2

pytestmark = pytest.mark.skipif(
    blosc2.IS_WASM or not getattr(blosc2.blosc2_ext, "menudet_pairwise_sum_available", lambda: False)(),
    reason="Requires native fixed-leaf sums",
)


@pytest.mark.parametrize(
    ("dtype", "chunks", "blocks", "codec"),
    [
        ("float32", 1024, 256, blosc2.Codec.BLOSCLZ),
        ("float64", 1000, 100, blosc2.Codec.ZSTD),
        ("float32", 65, 5, blosc2.Codec.ZSTD),
    ],
)
def test_identity_sum(monkeypatch, automatic_native_runtime, dtype, chunks, blocks, codec):
    from blosc2 import native_graph, resident_execution

    monkeypatch.setattr(native_graph, "MINIMUM_COMPRESSED_GRAPH_ITEMS", 1)
    monkeypatch.setattr(resident_execution, "MINIMUM_WORKER_ITEMS", 1)
    values = np.random.default_rng(42).normal(size=2051).astype(dtype)
    array = blosc2.asarray(values, chunks=(chunks,), blocks=(blocks,), cparams={"codec": codec})
    baseline = None
    previous = blosc2.nthreads
    try:
        for threads in (1, 4):
            blosc2.set_nthreads(threads)
            for expr_str in ("sum(a)", "sum(a + 0)"):
                expr = blosc2.lazyexpr(expr_str, {"a": array})
                result = np.asarray(expr.compute())
                report = expr._native_execution_report
                if baseline is None:
                    baseline = result.tobytes()
                assert result.tobytes() == baseline
                assert report["route"] == "c-blosc2-typed-storage"
                assert report["summation"] == "fixed-pairwise"
            np.testing.assert_array_equal(array[:], values)
            assert not array.schunk._has_postfilter
    finally:
        blosc2.set_nthreads(previous)


@pytest.mark.parametrize(
    ("clevel", "value"), [(0, 0.0), (0, 1.0), (1, 0.0), (1, 1.0), (1, np.inf), (1, np.nan)]
)
def test_identity_special_chunks(clevel, value):
    array = blosc2.full(
        (2051,), value, dtype="float64", chunks=(1000,), blocks=(100,), cparams={"clevel": clevel}
    )
    results = []
    for expr_str in ("sum(a)", "sum(a + 0)"):
        result = np.asarray(blosc2.lazyexpr(expr_str, {"a": array}).compute())
        results.append(result.copy())
    for result in results[1:]:
        np.testing.assert_array_equal(result, results[0])


def test_identity_delta_filter():
    values = np.arange(10003, dtype="float64") + 1000
    array = blosc2.asarray(
        values,
        chunks=(1000,),
        blocks=(100,),
        cparams={"filters": [blosc2.Filter.DELTA, blosc2.Filter.SHUFFLE]},
    )
    for expr_str in ("sum(a)", "sum(a + 0)"):
        result = blosc2.lazyexpr(expr_str, {"a": array}).compute()
        assert result == values.sum()
    np.testing.assert_array_equal(array[:], values)


@pytest.mark.parametrize("invalid", [False, True])
def test_pairwise_fp_flags_with_map_evaluation(monkeypatch, automatic_native_runtime, invalid):
    from blosc2 import native_graph, resident_execution

    monkeypatch.setattr(native_graph, "MINIMUM_COMPRESSED_GRAPH_ITEMS", 1)
    monkeypatch.setattr(resident_execution, "MINIMUM_WORKER_ITEMS", 1)
    values = np.zeros(1024)
    values[0] = np.inf if invalid else np.finfo("float64").max
    values[128] = -np.inf if invalid else np.finfo("float64").max
    array = blosc2.asarray(values, chunks=(256,), blocks=(128,))
    expr = blosc2.lazyexpr("sum(a + 0)", {"a": array})
    result = expr.compute()
    report = expr._native_execution_report
    assert report["route"] == "c-blosc2-typed-storage"
    assert report["summation"] == "fixed-pairwise"
    assert np.isnan(result) if invalid else np.isinf(result)
    if report["fp_supported"]:
        assert report["fp_flags"] & (1 if invalid else 4)
