import numpy as np
import pytest

import blosc2
from blosc2.dsl_kernel import SourceKernel
from conftest import admitted_tasks


@pytest.fixture(autouse=True)
def runtime():
    previous = blosc2.nthreads
    blosc2.set_nthreads(4)
    yield
    blosc2.set_nthreads(previous)


def kernel(source="def k(x, y):\n    return x + (y - 1)\n", dtype="float64", output=None, jit=True):
    author = SourceKernel.from_source(source)
    return blosc2.MenudetKernel.from_json(author.export({"x": dtype, "y": dtype}, output or dtype), jit=jit)


def assert_parallel_owner(report):
    assert report["route"] == "c-blosc2-typed-storage"
    assert report["tasks"] == admitted_tasks(4)
    assert report["gathered_bytes"] == 0


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.skipif(blosc2.IS_WASM, reason="Parallel resident execution requires host threads")
def test_full_read_parallel(dtype, jit):
    values = np.arange(600_003, dtype=dtype).reshape(3, 200001)
    lazy = kernel(dtype=dtype, jit=jit).lazy({"x": values, "y": values})
    np.testing.assert_array_equal(lazy[:], values + (values - 1))
    report = lazy._source_execution_report
    assert_parallel_owner(report)


@pytest.mark.parametrize("dtype", ["int8", "int64", "uint64"])
@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.skipif(blosc2.IS_WASM, reason="Parallel resident execution requires host threads")
def test_integer_modular_full_read(dtype, jit, monkeypatch):
    bounds = np.iinfo(dtype)
    # Include wrap boundaries and a worker tail, without overflowing Python scalars.
    values = np.resize(np.array([bounds.min, bounds.max, 0, 1], dtype=dtype), 600_003)
    # Exhaustive dtype/operator arithmetic parity belongs in miniexpr. Here,
    # exercise binding and actual parallel dispatch for a nested integer recipe.
    native = kernel(dtype=dtype, jit=jit)
    lazy = native.lazy({"x": values, "y": values})
    expected = values + (values - 1)
    np.testing.assert_array_equal(lazy[:], expected)
    assert_parallel_owner(lazy._source_execution_report)


@pytest.mark.parametrize(
    "case", ["small", "strided", "broadcast", "partial", "single-thread", "conversion", "weak", "mixed"]
)
def test_integer_conservative_fallback(case, monkeypatch):
    values = np.arange(1027, dtype="int64")
    other = values
    expression = "x + y"
    output = "float64" if case == "conversion" else "int64"
    if case == "small":
        values = other = values[:10]
    elif case == "strided":
        values = other = values[::-1]
    elif case == "broadcast":
        other = values[:1]
    elif case == "single-thread":
        blosc2.set_nthreads(1)
    elif case == "mixed":
        other = other.astype("int32")
    elif case == "weak":
        expression = "x + (1 + 2)"
    author = SourceKernel.from_source(f"def k(x, y):\n    return {expression}\n")
    native = blosc2.MenudetKernel.from_json(author.export({"x": values.dtype, "y": other.dtype}, output))
    lazy = native.lazy({"x": values, "y": other})

    selection = slice(0, 100) if case == "partial" else slice(None)
    expected = values + 3 if case == "weak" else values + other
    np.testing.assert_array_equal(lazy[selection], expected.astype(output)[selection])


@pytest.mark.parametrize("case", ["small", "strided", "broadcast", "partial", "single-thread"])
def test_conservative_fallback(case, monkeypatch):
    values = np.arange(600_003.0)
    other = values
    if case == "small":
        values = other = values[:1000]
    elif case == "strided":
        values = other = values[::-1]
    elif case == "broadcast":
        other = values[:1]
    elif case == "single-thread":
        blosc2.set_nthreads(1)
    lazy = kernel().lazy({"x": values, "y": other})

    selection = slice(0, 100) if case == "partial" else slice(None)
    np.testing.assert_array_equal(lazy[selection], (values + (other - 1))[selection])


def test_threadless_runtime_keeps_serial_values(monkeypatch):
    values = np.arange(600_003.0)
    lazy = kernel().lazy({"x": values, "y": values})
    monkeypatch.setattr(blosc2, "IS_WASM", True)

    np.testing.assert_array_equal(lazy[:], values + (values - 1))


def test_reduction_retains_logical_partition(monkeypatch):
    # Keep four workers eligible without a large interpreted block reduction.
    # If the reduction gate regresses, this still schedules forbidden workers.
    values = np.arange(1027.0)
    native = kernel("def k(x, y):\n    return x + block_sum(y)\n")
    lazy = native.lazy({"x": values, "y": values})

    np.testing.assert_array_equal(lazy[:], values + values.sum())


@pytest.mark.skipif(blosc2.IS_WASM, reason="Parallel FP aggregation requires host threads")
def test_fp_status_aggregation():
    values = np.linspace(-1, 1, 600_003)
    native = kernel("def k(x, y):\n    return sqrt(x) + y\n")
    expected, status = native.evaluate_block({"x": values, "y": values}, return_status=True)
    lazy = native.lazy({"x": values, "y": values})
    np.testing.assert_array_equal(lazy[:], expected)
    assert lazy._source_execution_report["fp_flags"] == status["flags"]
    assert lazy._source_execution_report["fp_supported"] == status["supported"]


@pytest.mark.skipif(blosc2.IS_WASM, reason="Parallel resident execution requires host threads")
def test_boolean_output():
    values = np.linspace(-1, 1, 600_003)
    native = kernel("def k(x, y):\n    return x > y\n", output="bool")
    lazy = native.lazy({"x": values, "y": np.zeros_like(values)})
    np.testing.assert_array_equal(lazy[:], values > 0)
    assert_parallel_owner(lazy._source_execution_report)


@pytest.mark.parametrize("dtype", ["int64", "float64"])
def test_selected_resident_views(dtype, monkeypatch):
    values = np.arange(513, dtype=dtype).reshape(3, 171)[:, ::-1]
    other = np.array([2], dtype=dtype)
    native = kernel(dtype=dtype)
    lazy = native.lazy({"x": values, "y": other}, partitions=(1, 57))
    expected = values + (other - 1)
    for selection in (
        (slice(None), slice(2, 160, 2)),
        (1, slice(None, None, -2)),
        (slice(None), slice(0, 0)),
        (-1, -1),
    ):
        np.testing.assert_array_equal(lazy[selection], expected[selection])
        assert lazy._source_execution_report["route"] in (
            "c-blosc2-typed-storage",
            "c-blosc2-logical-partitions",
        )


@pytest.mark.skipif(blosc2.IS_WASM, reason="Parallel resident execution requires host threads")
def test_integer_comparison_parallel_and_selected():
    values = np.arange(600_003, dtype="int64")
    lazy = kernel("def k(x, y):\n    return x < y\n", dtype="int64", output="bool").lazy(
        {"x": values, "y": values[::-1].copy()}
    )
    np.testing.assert_array_equal(lazy[:], values < values[::-1])
    assert_parallel_owner(lazy._source_execution_report)
    np.testing.assert_array_equal(lazy[::2], (values < values[::-1])[::2])
    assert lazy._source_execution_report["route"] == "c-blosc2-typed-storage"
    # The automatic C schedule admits one worker per 128 Ki selected values.
    assert lazy._source_execution_report["tasks"] == admitted_tasks(2)
    assert lazy._source_execution_report["gathered_bytes"] == 2 * values[::2].nbytes


def test_private_output_rejects_alias_and_wrong_dtype():
    native = kernel()
    values = np.arange(10.0)
    with pytest.raises(ValueError, match="alias"):
        native._handle.evaluate_block({"x": values, "y": values}, values.shape, _output=values)
    with pytest.raises(ValueError, match="signature"):
        native._handle.evaluate_block(
            {"x": values, "y": values}, values.shape, _output=np.empty(10, dtype="float32")
        )


@pytest.mark.skipif(blosc2.IS_WASM, reason="Concurrent artifact reads require host threads")
def test_concurrent_reads_share_prepared_artifact():
    from concurrent.futures import ThreadPoolExecutor

    values = np.arange(600_003.0)
    native = kernel()

    def evaluate(_):
        return native.lazy({"x": values, "y": values})[:]

    with ThreadPoolExecutor(max_workers=2) as pool:
        for result in pool.map(evaluate, range(4)):
            np.testing.assert_array_equal(result, values * 2 - 1)
