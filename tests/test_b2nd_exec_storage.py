"""Native compressed bindings share the typed resident schedule; no replay."""

import numpy as np
import pytest

import blosc2
from blosc2 import blosc2_ext
from blosc2.graph_plan import NativeGraph
from blosc2.menudet_kernel import MenudetError
from conftest import admitted_storage_tasks

pytestmark = pytest.mark.skipif(
    not getattr(blosc2_ext, "_b2nd_exec_available", lambda: False)(),
    reason="requires opt-in C-Blosc2 typed executor",
)


def storage_inputs():
    x = np.arange(35, dtype=np.float64).reshape(5, 7) + 10
    y = np.arange(35, dtype=np.float64).reshape(5, 7) + 100
    return {
        "x": blosc2.asarray(x, chunks=(3, 4), blocks=(2, 3), contiguous=False),
        "y": blosc2.asarray(y, chunks=(4, 3), blocks=(3, 2), contiguous=False),
    }


def test_storage_read_only_destination(tmp_path):
    values = np.arange(12.0)
    path = tmp_path / "destination.b2nd"
    destination = blosc2.asarray(values, urlpath=path, mode="w")
    del destination
    destination = blosc2.open(path, mode="r")
    graph = NativeGraph.from_expression("x + x", {"x": "float64"}, jit=False, _executor="c-blosc2")
    schedule = graph.specialize({"x": ("float64", values.shape)}, 8)
    inputs = {"x": blosc2.asarray(values)}
    with pytest.raises(ValueError, match="reading mode"):
        schedule.admit_array_output(inputs, destination)
    with pytest.raises(ValueError, match="reading mode"):
        schedule.execute_arrays(inputs, out=destination)
    np.testing.assert_array_equal(destination[:], values)
    np.testing.assert_array_equal(blosc2.open(path, mode="r")[:], values)


@pytest.mark.usefixtures("legacy_graph_adapter")
def test_storage_same_plan_different_layouts_and_no_python_reads(monkeypatch):
    inputs = storage_inputs()
    adapter = NativeGraph.from_expression(
        "min(x + y)", {"x": "float64", "y": "float64"}, jit=False, _executor="adapter"
    )
    expected = adapter.evaluate_sources(inputs, tile_items=8)
    typed = NativeGraph.from_expression(
        "min(x + y)", {"x": "float64", "y": "float64"}, jit=False, _executor="c-blosc2"
    )
    with blosc2.compute_options(jit_backend="cc"):
        preferred = NativeGraph.from_expression(
            "min(x + y)", {"x": "float64", "y": "float64"}, jit=True, _executor="c-blosc2"
        )

    def forbidden(*args, **kwargs):
        pytest.fail("native compressed execution reached a Python reader or adapter")

    monkeypatch.setattr(blosc2.NDArray, "__getitem__", forbidden)
    monkeypatch.setattr("blosc2.native_graph.evaluate_graph_sources", forbidden)
    actual, report = typed.evaluate_sources(inputs, tile_items=8, return_report=True)
    assert actual.tobytes() == expected.tobytes()
    assert report["route"] == "c-blosc2-typed-storage"
    assert report["tiles"] == report["map_calls"] == 5
    assert report["decode_bytes"] == (4 + 6) * 4 * 6 * 8  # Four/six chunks, at most eight slots each.
    assert report["gather_bytes"] == 2 * 8 * 8
    assert report["gathered_bytes"] == 2 * 35 * 8
    assert report["read_spans"] == 10
    assert report["decodes"] > 0
    assert report["decode_cache_hits"] + report["decodes"] == 70
    assert report["input_materialization_bytes"] == 0
    assert report["fp_flags"] == 0
    assert report["tasks"] == 1
    compiled, compiled_report = preferred.evaluate_sources(inputs, tile_items=8, return_report=True)
    assert compiled.tobytes() == expected.tobytes()
    assert compiled_report["has_jit"] == preferred.has_jit
    assert compiled_report["jit_calls"] == (5 if preferred.has_jit else 0)


def test_storage_preflight_budgets_and_invocation_reuse():
    from concurrent.futures import ThreadPoolExecutor

    inputs = storage_inputs()
    typed = NativeGraph.from_expression(
        "min(x + y)", {"x": "float64", "y": "float64"}, jit=False, _executor="c-blosc2"
    )
    schedule = typed.specialize({name: (a.dtype, a.shape) for name, a in inputs.items()}, 8)
    output = np.array(-77.0)
    for budget in ({"max_decode_bytes": 383}, {"max_gather_bytes": 127}):
        with pytest.raises(ValueError, match="budget"):
            schedule.execute_arrays(inputs, out=output, **budget)
        assert output == -77
    result, report = schedule.execute_arrays(inputs, out=output)
    assert result is output
    assert result == 110
    inputs["x"][0, 0] = -100.0
    changed, fresh_report = schedule.execute_arrays(inputs)
    assert changed == 0
    assert fresh_report["decodes"] == report["decodes"]
    if not blosc2.IS_WASM:
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(schedule.execute_arrays, [inputs] * 4))
        for result, concurrent_report in results:
            assert result == 0
            assert concurrent_report["decodes"] == report["decodes"]


@pytest.mark.skipif(blosc2.IS_WASM, reason="WASM cannot observe floating-point exception flags")
def test_storage_fp_failure_does_not_publish_reduction():
    x = np.arange(35, dtype=np.float64) + 10
    x.view(np.uint64).flat[-1] = 0x7FF0000000000001
    inputs = {"x": blosc2.asarray(x, chunks=(9,), blocks=(4,), contiguous=False)}
    typed = NativeGraph.from_expression("min(x + x)", {"x": "float64"}, jit=False, _executor="c-blosc2")
    output = np.array(-77.0)
    with pytest.raises(MenudetError) as error:
        typed.evaluate_sources(inputs, tile_items=8, raise_mask=1, out=output)
    assert error.value.fp_status["flags"] & 1
    assert output == -77
    actual, report = typed.evaluate_sources(inputs, tile_items=8, return_report=True)
    assert np.isnan(actual)
    assert report["fp_flags"] & 1
    assert report["tiles"] == 5


def test_storage_identity_reduction_with_special_chunks():
    values = blosc2.zeros((17,), dtype="float64", chunks=(9,), blocks=(4,), contiguous=False)
    typed = NativeGraph.from_expression("min(x)", {"x": "float64"}, jit=False, _executor="c-blosc2")
    actual, report = typed.evaluate_sources({"x": values}, tile_items=8, return_report=True)
    assert actual == 0
    assert report["map_calls"] == 0
    assert report["direct_tiles"] == 3
    assert report["temporary_bytes"] == 0
    # Only [8:16] crosses the chunk boundary; the other tiles borrow decoded spans.
    assert report["gathered_bytes"] == 8 * 8


@pytest.mark.parametrize("contiguous", [False, True])
def test_ordered_sum_chunk_lru_budgets_preserve_logical_order(contiguous):
    values = (np.arange(17 * 19, dtype="float64") % 113 / 8).reshape(17, 19)
    values.flat[:3] = [1e16, 1, -1e16]  # Reordering logical leaves would change the result.
    array = blosc2.asarray(values, chunks=(5, 6), blocks=(2, 4), contiguous=contiguous)
    graph = NativeGraph.from_expression("sum(x)", {"x": "float64"}, jit=False, _executor="c-blosc2")
    schedule = graph.specialize({"x": ("float64", values.shape)}, 7)
    expected, reference = schedule.execute({"x": values})
    cache_bytes = np.prod(array.ext_chunks).item() * 8
    decodes = []
    for slots in (1, 2, 4, 8):
        actual, report = schedule.execute_arrays({"x": array}, max_decode_bytes=slots * cache_bytes)
        assert actual.tobytes() == expected.tobytes()
        assert report["fp_flags"] == reference["fp_flags"]
        assert report["tasks"] == 1
        assert report["decode_bytes"] == slots * cache_bytes
        assert report["decoded_bytes"] == report["decodes"] * cache_bytes
        decodes.append(report["decodes"])
    assert decodes == [68, 68, 16, 16]


def test_storage_unsupported_bindings_do_not_replay(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("unsupported native storage binding replayed the adapter")

    monkeypatch.setattr("blosc2.native_graph.evaluate_graph_sources", forbidden)
    graph = NativeGraph.from_expression("min(x)", {"x": "float64"}, jit=False, _executor="c-blosc2")
    non_native_b2 = blosc2.asarray(np.arange(17, dtype=">f8"), chunks=(9,), blocks=(4,), contiguous=False)
    f64_sched = graph.specialize({"x": ("float64", (17,))}, 8)
    with pytest.raises(NotImplementedError, match="storage binding"):
        f64_sched.execute_arrays({"x": non_native_b2})
    x_np = np.arange(17, dtype="float64")
    c_in = blosc2.asarray(x_np, chunks=(9,), blocks=(4,), contiguous=True)
    np.testing.assert_array_equal(graph.evaluate_sources({"x": c_in}), np.min(x_np))


@pytest.mark.parametrize(
    ("expr", "dtype", "values", "expected"),
    [
        ("sum(x)", "int16", np.arange(-5, 30, dtype=np.int16).reshape(5, 7), np.int64(420)),
        ("min(x)", "float32", (np.arange(35, dtype=np.float32).reshape(5, 7) + 1) * 0.5, np.float32(0.5)),
        ("any(x)", "bool", np.array([False] * 34 + [True]).reshape(5, 7), np.bool_(True)),
    ],
)
def test_storage_numeric_dtypes(expr, dtype, values, expected):
    arr = blosc2.asarray(values, chunks=(3, 4), blocks=(2, 3), contiguous=False)
    graph = NativeGraph.from_expression(expr, {"x": dtype}, jit=False, _executor="c-blosc2")
    actual, report = graph.evaluate_sources({"x": arr}, tile_items=8, return_report=True)
    assert actual == expected
    assert actual.dtype == np.asarray(expected).dtype
    assert report["route"] == "c-blosc2-typed-storage"


def test_storage_mixed_resident_and_parallel_execution(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("mixed/parallel storage execution reached a Python reader or adapter")

    monkeypatch.setattr(blosc2.NDArray, "__getitem__", forbidden)
    monkeypatch.setattr("blosc2.native_graph.evaluate_graph_sources", forbidden)
    x_np = (np.arange(35, dtype=np.float32).reshape(5, 7) + 1) * 0.5
    y_np = np.arange(35, dtype=np.float32).reshape(5, 7) * 2.0
    x_b2 = blosc2.asarray(x_np, chunks=(3, 4), blocks=(2, 3), contiguous=False)

    min_graph = NativeGraph.from_expression(
        "min(x + y)", {"x": "float32", "y": "float32"}, jit=False, _executor="c-blosc2"
    )
    actual, report = min_graph.evaluate_sources(
        {"x": x_b2, "y": y_np}, tile_items=8, workers=3, return_report=True
    )
    assert actual == np.float32(0.5)
    assert report["tasks"] == admitted_storage_tasks(3)
    # One base decode slot per admitted storage task, within the request.
    assert report["decode_bytes"] % (24 * 4) == 0
    # Four slots per requested worker, distributed over the admitted tasks.
    assert 24 * 4 <= report["decode_bytes"] <= 3 * 4 * 24 * 4

    add_graph = NativeGraph.from_expression(
        "x + y", {"x": "float32", "y": "float32"}, jit=False, _executor="c-blosc2"
    )
    sum_out, add_report = add_graph.evaluate_sources(
        {"x": x_b2, "y": y_np}, tile_items=8, workers=3, return_report=True
    )
    np.testing.assert_array_equal(sum_out, x_np + y_np)
    assert add_report["tasks"] == admitted_storage_tasks(3)

    sched = add_graph.specialize({"x": ("float32", (5, 7)), "y": ("float32", (5, 7))}, 8)
    capped_out, capped_report = sched.execute_arrays(
        {"x": x_b2, "y": y_np}, workers=3, max_decode_bytes=2 * 24 * 4
    )
    np.testing.assert_array_equal(capped_out, x_np + y_np)
    assert capped_report["tasks"] == admitted_storage_tasks(2)
    assert 24 * 4 <= capped_report["decode_bytes"] <= 2 * 24 * 4

    with pytest.raises(ValueError, match="decode budget"):
        sched.execute_arrays({"x": x_b2, "y": y_np}, workers=3, max_decode_bytes=24 * 4 - 1)

    non_native_out, _ = sched.execute_arrays({"x": x_b2, "y": y_np.astype(">f4")}, workers=2)
    np.testing.assert_array_equal(non_native_out, x_np + y_np)

    sum_graph = NativeGraph.from_expression("sum(x)", {"x": "int16"}, jit=False, _executor="c-blosc2")
    x16 = blosc2.asarray(
        np.arange(-5, 30, dtype=np.int16).reshape(5, 7), chunks=(3, 4), blocks=(2, 3), contiguous=False
    )
    actual, report = sum_graph.evaluate_sources({"x": x16}, tile_items=8, workers=2, return_report=True)
    assert actual == 420
    assert report["tasks"] == admitted_storage_tasks(2)
    sum_sched = sum_graph.specialize({"x": ("int16", (5, 7))}, 8)
    actual, report = sum_sched.execute_arrays({"x": x16}, workers=2, max_decode_bytes=24 * 2)
    assert actual == 420
    assert report["tasks"] == 1


def test_storage_compressed_sink_matched_and_mismatched(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("compressed sink execution reached a Python reader/writer or adapter")

    x_np = np.arange(35, dtype=np.float64).reshape(5, 7) + 10
    y_np = np.arange(35, dtype=np.float64).reshape(5, 7) + 100
    x_b2 = blosc2.asarray(x_np, chunks=(3, 4), blocks=(2, 3), contiguous=False)
    y_match = blosc2.asarray(y_np, chunks=(3, 4), blocks=(2, 3), contiguous=False)
    y_mis = blosc2.asarray(y_np, chunks=(4, 3), blocks=(3, 2), contiguous=False)

    graph = NativeGraph.from_expression(
        "x + y", {"x": "float64", "y": "float64"}, jit=False, _executor="c-blosc2"
    )
    out_match = blosc2.uninit((5, 7), dtype="float64", chunks=(3, 4), blocks=(2, 3), contiguous=False)
    out_mis = blosc2.uninit((5, 7), dtype="float64", chunks=(2, 5), blocks=(2, 2), contiguous=False)
    with monkeypatch.context() as m:
        m.setattr(blosc2.NDArray, "__getitem__", forbidden)
        m.setattr(blosc2.NDArray, "__setitem__", forbidden)
        m.setattr("blosc2.native_graph.evaluate_graph_sources", forbidden)
        res_match, rep_match = graph.evaluate_sources(
            {"x": x_b2, "y": y_match}, tile_items=8, out=out_match, workers=3, return_report=True
        )
        res_mis, rep_mis = graph.evaluate_sources(
            {"x": x_b2, "y": y_mis}, tile_items=8, out=out_mis, workers=3, return_report=True
        )
    assert res_match is out_match
    assert rep_match["route"] == "c-blosc2-typed-storage-sink"
    assert rep_match["gather_bytes"] == 0
    assert rep_match["decodes"] > 0
    np.testing.assert_array_equal(out_match[...], x_np + y_np)

    assert res_mis is out_mis
    assert rep_mis["route"] == "c-blosc2-typed-storage-sink"
    assert rep_mis["gather_bytes"] > 0
    np.testing.assert_array_equal(out_mis[...], x_np + y_np)


def test_storage_compressed_sink_mixed_and_rejections(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("compressed sink execution replayed adapter")

    monkeypatch.setattr("blosc2.native_graph.evaluate_graph_sources", forbidden)
    x_np = (np.arange(35, dtype=np.float32).reshape(5, 7) + 1) * 0.5
    y_np = np.arange(35, dtype=np.float32).reshape(5, 7) * 2.0
    x_b2 = blosc2.asarray(x_np, chunks=(3, 4), blocks=(2, 3), contiguous=False)

    graph = NativeGraph.from_expression(
        "x + y", {"x": "float32", "y": "float32"}, jit=False, _executor="c-blosc2"
    )
    out_b2 = blosc2.uninit((5, 7), dtype="float32", chunks=(3, 4), blocks=(2, 3), contiguous=False)
    _, rep = graph.evaluate_sources(
        {"x": x_b2, "y": y_np.astype(">f4")}, tile_items=8, out=out_b2, workers=3, return_report=True
    )
    assert rep["route"] == "c-blosc2-typed-storage-sink"
    np.testing.assert_array_equal(out_b2[...], x_np + y_np)

    sched = graph.specialize({"x": ("float32", (5, 7)), "y": ("float32", (5, 7))}, 8)
    _, rep_cap = sched.execute_arrays(
        {"x": x_b2, "y": y_np}, out=out_b2, workers=3, max_decode_bytes=2 * 6 * 4
    )
    assert rep_cap["tasks"] <= 2

    with pytest.raises(NotImplementedError, match="Aliased"):
        graph.evaluate_sources({"x": out_b2, "y": y_np}, tile_items=8, out=out_b2)

    dict_out = blosc2.uninit(
        (5, 7),
        dtype="float32",
        chunks=(3, 4),
        blocks=(2, 3),
        contiguous=False,
        cparams={"use_dict": True, "codec": blosc2.Codec.LZ4},
    )
    with pytest.raises(NotImplementedError, match="compression parameters"):
        graph.evaluate_sources({"x": x_b2, "y": y_np}, tile_items=8, out=dict_out)

    contig_out = blosc2.uninit((5, 7), dtype="float32", chunks=(3, 4), blocks=(2, 3), contiguous=True)
    res_contig, rep_contig = graph.evaluate_sources(
        {"x": x_b2, "y": y_np}, tile_items=8, out=contig_out, return_report=True
    )
    assert res_contig is contig_out
    assert rep_contig["route"] == "c-blosc2-typed-storage-sink"
    np.testing.assert_array_equal(contig_out[...], x_np + y_np)

    min_graph = NativeGraph.from_expression("min(x)", {"x": "float32"}, jit=False, _executor="c-blosc2")
    min_out = blosc2.uninit((5, 7), dtype="float32", chunks=(3, 4), blocks=(2, 3), contiguous=False)
    with pytest.raises(NotImplementedError, match=r"elementwise|reduction destination"):
        min_graph.evaluate_sources({"x": x_b2}, tile_items=8, out=min_out)

    min_graph = NativeGraph.from_expression(
        "min(x, keepdims=True)", {"x": "float32"}, jit=False, _executor="c-blosc2"
    )
    min_out = blosc2.uninit((1, 1), dtype="float32", chunks=(1, 1), blocks=(1, 1))
    assert min_graph.evaluate_sources({"x": x_b2}, tile_items=8, out=min_out) is min_out
    np.testing.assert_array_equal(min_out[:], np.min(x_np, keepdims=True))

    if not blosc2.IS_WASM:
        x_snan = np.arange(35, dtype=np.float64).reshape(5, 7) + 1
        x_snan.view(np.uint64).flat[-1] = 0x7FF0000000000001
        x_snan_b2 = blosc2.asarray(x_snan, chunks=(3, 4), blocks=(2, 3), contiguous=False)
        f64_graph = NativeGraph.from_expression("x + x", {"x": "float64"}, jit=False, _executor="c-blosc2")
        out_snan = blosc2.uninit((5, 7), dtype="float64", chunks=(3, 4), blocks=(2, 3), contiguous=False)
        with pytest.raises(MenudetError) as err:
            f64_graph.evaluate_sources({"x": x_snan_b2}, tile_items=8, raise_mask=1, out=out_snan)
        assert err.value.fp_status["flags"] & 1


def test_storage_broadcast_and_partial_axis_reductions(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("broadcast/partial-axis storage execution reached Python reader or adapter")

    x_np = np.arange(35, dtype=np.float64).reshape(5, 7) + 10
    row_np = np.arange(7, dtype=np.float64) * 10.0 + 1.0
    col_np = np.arange(5, dtype=np.float64).reshape(5, 1) * 100.0 + 2.0
    y_np = np.arange(35, dtype=np.float64).reshape(5, 7) + 100
    x_b2 = blosc2.asarray(x_np, chunks=(3, 4), blocks=(2, 3), contiguous=False)
    y_b2 = blosc2.asarray(y_np, chunks=(4, 3), blocks=(3, 2), contiguous=False)
    row_b2 = blosc2.asarray(row_np, chunks=(4,), blocks=(3,), contiguous=False)
    col_b2 = blosc2.asarray(col_np, chunks=(3, 1), blocks=(2, 1), contiguous=False)

    bcast_graph = NativeGraph.from_expression(
        "x + r", {"x": "float64", "r": "float64"}, jit=False, _executor="c-blosc2"
    )
    out_sink = blosc2.uninit((5, 7), dtype="float64", chunks=(2, 5), blocks=(2, 2), contiguous=False)

    with monkeypatch.context() as m:
        m.setattr(blosc2.NDArray, "__getitem__", forbidden)
        m.setattr(blosc2.NDArray, "__setitem__", forbidden)
        m.setattr("blosc2.native_graph.evaluate_graph_sources", forbidden)
        out_res = bcast_graph.evaluate_sources({"x": x_b2, "r": row_b2}, tile_items=8, workers=3)
        res_sink, rep_sink = bcast_graph.evaluate_sources(
            {"x": x_b2, "r": col_b2}, tile_items=8, out=out_sink, workers=3, return_report=True
        )
    np.testing.assert_array_equal(out_res, x_np + row_np)
    assert res_sink is out_sink
    assert rep_sink["route"] == "c-blosc2-typed-storage-sink"
    np.testing.assert_array_equal(out_sink[...], x_np + col_np)

    # Partial-axis reductions (including (1, 7) axis=1, axis=0/1, keepdims, initial, pairwise, parallel min)
    plan = blosc2_ext._TypedExecPlan(
        [{"op": 0, "dtype": "float64", "slot": 0}, {"op": 7, "args": [0], "axes": [1]}], 1, 1
    )
    unit_sched = plan.specialize([("float64", (1, 7))], 4)
    unit_b2 = blosc2.asarray(np.ones((1, 7)), chunks=(1, 5), blocks=(1, 3), contiguous=False)
    with monkeypatch.context() as m:
        m.setattr(blosc2.NDArray, "__getitem__", forbidden)
        m.setattr("blosc2.native_graph.evaluate_graph_sources", forbidden)
        unit_out, _ = unit_sched.execute_arrays((unit_b2,))
        np.testing.assert_array_equal(unit_out, np.array([7.0]))

        sum0 = NativeGraph.from_expression(
            "sum(x, axis=0)", {"x": "float64"}, jit=False, _executor="c-blosc2"
        )
        np.testing.assert_array_equal(sum0.evaluate_sources({"x": x_b2}, tile_items=4), x_np.sum(axis=0))

        sum1_kd = NativeGraph.from_expression(
            "sum(x, axis=1, keepdims=True)", {"x": "float64"}, jit=False, _executor="c-blosc2"
        )
        np.testing.assert_array_equal(
            sum1_kd.evaluate_sources({"x": x_b2}, tile_items=4), x_np.sum(axis=1, keepdims=True)
        )

        sum_init_pw = NativeGraph.from_expression(
            "sum(x, axis=0, initial=1.5)", {"x": "float64"}, jit=False, _executor="c-blosc2"
        ).specialize({"x": ("float64", (5, 7))}, tile_items=4, pairwise_sum=True)
        pw_out, _ = sum_init_pw.execute_arrays({"x": x_b2})
        np.testing.assert_allclose(pw_out, 1.5 + x_np.sum(axis=0))

        min0 = NativeGraph.from_expression(
            "min(x + y, axis=0)", {"x": "float64", "y": "float64"}, jit=False, _executor="c-blosc2"
        )
        min_out, min_rep = min0.evaluate_sources(
            {"x": x_b2, "y": y_b2}, tile_items=3, workers=3, return_report=True
        )
        np.testing.assert_array_equal(min_out, (x_np + y_np).min(axis=0))
        assert min_rep["tasks"] == admitted_storage_tasks(3)


def test_storage_frames_and_moments_argextrema(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("frame/moments/argextrema storage execution reached Python reader/writer or adapter")

    x_np = ((np.arange(35, dtype=np.float64) * 7) % 13 - 4.0).reshape(5, 7)
    x_np.flat[3] = -0.0
    x_np.flat[9] = 0.0
    x_np.flat[17] = -4.0
    y_np = ((np.arange(35, dtype=np.float64) % 5) * 0.5).reshape(5, 7)

    x_disk = blosc2.asarray(
        x_np, chunks=(3, 4), blocks=(2, 3), contiguous=True, urlpath=str(tmp_path / "x.b2nd"), mode="w"
    )
    y_cf = blosc2.asarray(y_np, chunks=(4, 3), blocks=(3, 2), contiguous=True)
    out_disk = blosc2.uninit(
        (5, 7),
        dtype="float64",
        chunks=(2, 5),
        blocks=(2, 2),
        contiguous=True,
        urlpath=str(tmp_path / "out.b2nd"),
        mode="w",
    )

    add_graph = NativeGraph.from_expression(
        "x + y", {"x": "float64", "y": "float64"}, jit=False, _executor="c-blosc2"
    )
    with monkeypatch.context() as m:
        m.setattr(blosc2.NDArray, "__getitem__", forbidden)
        m.setattr(blosc2.NDArray, "__setitem__", forbidden)
        m.setattr("blosc2.native_graph.evaluate_graph_sources", forbidden)
        res_disk, rep_disk = add_graph.evaluate_sources(
            {"x": x_disk, "y": y_cf}, tile_items=8, workers=3, out=out_disk, return_report=True
        )
        res_arr = add_graph.evaluate_sources({"x": x_disk, "y": y_cf}, tile_items=8, workers=3)
    assert res_disk is out_disk
    assert rep_disk["route"] == "c-blosc2-typed-storage-sink"
    np.testing.assert_array_equal(out_disk[...], x_np + y_np)
    np.testing.assert_array_equal(res_arr, x_np + y_np)

    for op in ("argmin", "argmax"):
        g_all = NativeGraph.from_expression(f"{op}(x)", {"x": "float64"}, jit=False, _executor="c-blosc2")
        g_ax = NativeGraph.from_expression(
            f"{op}(x, axis=0, keepdims=True)", {"x": "float64"}, jit=False, _executor="c-blosc2"
        )
        with monkeypatch.context() as m:
            m.setattr(blosc2.NDArray, "__getitem__", forbidden)
            m.setattr("blosc2.native_graph.evaluate_graph_sources", forbidden)
            act_all, rep_all = g_all.evaluate_sources(
                {"x": x_disk}, tile_items=6, workers=3, return_report=True
            )
            act_ax = g_ax.evaluate_sources({"x": y_cf}, tile_items=2, workers=3)
        assert act_all == getattr(np, op)(x_np)
        assert rep_all["tasks"] == admitted_storage_tasks(3)
        np.testing.assert_array_equal(act_ax, getattr(np, op)(y_np, axis=0, keepdims=True))

    for op in ("var", "std"):
        for ddof in (0, 1):
            g_all = NativeGraph.from_expression(
                f"{op}(x, ddof={ddof})", {"x": "float64"}, jit=False, _executor="c-blosc2"
            )
            g_ax = NativeGraph.from_expression(
                f"{op}(x, axis=1, ddof={ddof}, keepdims=True)",
                {"x": "float64"},
                jit=False,
                _executor="c-blosc2",
            )
            with monkeypatch.context() as m:
                m.setattr(blosc2.NDArray, "__getitem__", forbidden)
                m.setattr("blosc2.native_graph.evaluate_graph_sources", forbidden)
                act_all = g_all.evaluate_sources({"x": x_disk}, tile_items=6, workers=3)
                act_ax = g_ax.evaluate_sources({"x": y_cf}, tile_items=3, workers=3)
            np.testing.assert_allclose(act_all, getattr(np, op)(x_np, ddof=ddof), rtol=1e-13)
            np.testing.assert_allclose(
                act_ax, getattr(np, op)(y_np, axis=1, ddof=ddof, keepdims=True), rtol=1e-13
            )
