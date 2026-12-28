import gc
import weakref

import numpy as np
import pytest
from test_menudet_descriptor import manifest

import blosc2
from blosc2 import blosc2_ext
from blosc2.dsl_kernel import SourceKernel


def kernel(source, *, scalar=False, nd=False, string=False):
    dtype = "unicode32" if string else "int64"
    inputs = [{"name": "x", "dtype": dtype}]
    output = {"dtype": dtype, "contract": "block_scalar" if scalar else "elementwise"}
    requires = ["numeric"]
    if string:
        inputs[0]["itemsize"] = output["itemsize"] = 16
        requires.append("fixed-strings")
    if scalar or "block_sum(" in source:
        requires.append("block-reductions")
    if nd:
        requires.append("nd-context")
    return blosc2.MenudetKernel.from_json(
        manifest(source, inputs, output, requires=requires, ndim=2 if nd else 0), jit=False
    )


@pytest.mark.parametrize("scalar", [False, True])
def test_logical_partitions_feed_another_request(monkeypatch, scalar):
    values = np.arange(11 * 13, dtype=np.int64).reshape(11, 13)
    a = blosc2.asarray(values, chunks=(4, 7), blocks=(2, 3))
    formula = "block_sum(x)" if scalar else "x + block_sum(x)"
    lazy = kernel(f"def k(x):\n    return {formula}\n", scalar=scalar).lazy({"x": a}, partitions=(3, 5))
    expected = lazy[:]
    key = (slice(None, None, -2), slice(1, None))

    def forbidden(*args, **kwargs):
        pytest.fail("The outer expression materialized a Menudet operand through Python")

    monkeypatch.setattr(type(lazy), "__getitem__", forbidden)
    np.testing.assert_array_equal(lazy.sum(axis=0), expected.sum(axis=0))
    expr = lazy + 1
    np.testing.assert_array_equal(expr[key], (expected + 1)[key])
    assert expr._native_execution_report["route"] == "c-blosc2-typed-sources"
    np.testing.assert_array_equal(expr.sum(item=key, axis=1), (expected + 1)[key].sum(axis=1))
    a[:] = 0
    np.testing.assert_array_equal(expr[:], np.ones_like(expected))


def test_storage_uses_menudet_kind(tmp_path):
    from blosc2.b2objects import decode_b2object_payload, encode_b2object_payload
    from blosc2.menudet_lazy import MenudetLazyArray

    source = blosc2.asarray(np.arange(6, dtype="int64"), urlpath=tmp_path / "source.b2nd")
    lazy = kernel("def k(x):\n    return x + 1\n").lazy({"x": source})
    assert isinstance(lazy, MenudetLazyArray)
    payload = encode_b2object_payload(lazy)
    assert payload["kind"] == "menudet"
    restored = decode_b2object_payload(payload)
    np.testing.assert_array_equal(restored[:], np.arange(6) + 1)
    with pytest.raises(ValueError, match="Unsupported persisted Blosc2 object kind"):
        decode_b2object_payload({**payload, "kind": "portable"})


@pytest.mark.parametrize("scalar", [False, True])
def test_safe_graph_native_partition_buffers_release_without_cyclic_gc(monkeypatch, scalar):
    native = kernel(
        "def k(x):\n    return block_sum(x)\n" if scalar else "def k(x):\n    return x + 1\n", scalar=scalar
    )
    data = np.arange(4096, dtype="int64")
    source = blosc2.asarray(data, chunks=(128,), blocks=(32,))
    lazy = native.lazy({"x": source}, partitions=(128,))
    refs = []
    original = blosc2_ext._execute_selected_schedule

    def execute(*args, **kwargs):
        result = original(*args, **kwargs)
        refs.append(weakref.ref(result[0]))
        return result

    monkeypatch.setattr(blosc2_ext, "_execute_selected_schedule", execute)
    expr = blosc2.lazyexpr("x + 2", {"x": lazy}, evaluation="safe")
    expected = data.reshape(-1, 128).sum(axis=1) + 2 if scalar else data + 3
    enabled = gc.isenabled()
    gc.disable()
    try:
        for _ in range(4):
            np.testing.assert_array_equal(expr[2:5], expected[2:5])
            report = expr._native_execution_report
            assert report["route"] == "c-blosc2-typed-sources"
            assert report["read_items"] == 3
            blocks = lazy.partitions[0] // source.blocks[0]
            assert sum(report["source_block_decodes"].values()) == blocks * (3 if scalar else 1)
            assert refs
            assert all(ref() is None for ref in refs)
    finally:
        if enabled:
            gc.enable()


@pytest.mark.parametrize("mutation", ["kernel", "handle", "metadata", "artifact", "native_rebinding"])
def test_safe_graph_checks_menudet_kernel_closure_before_hooks(monkeypatch, mutation):
    native = kernel("def k(x):\n    return x + 1\n")
    lazy = native.lazy({"x": blosc2.asarray(np.arange(4, dtype="int64"))})
    expr = blosc2.lazyexpr("x + 1", {"x": lazy}, evaluation="safe")
    np.testing.assert_array_equal(expr[:], np.arange(4) + 2)

    class Hostile:
        @property
        def output_dtype(self):
            pytest.fail("Read hostile portable output dtype")

        def __eq__(self, other):
            pytest.fail("Compared hostile portable metadata")

    if mutation == "kernel":
        monkeypatch.setattr(lazy, "kernel", Hostile())
    elif mutation == "handle":
        monkeypatch.setattr(native, "_handle", Hostile())
    elif mutation == "metadata":
        monkeypatch.setitem(native._info, "output_dtype", Hostile())
    elif mutation == "artifact":
        monkeypatch.setattr(native, "_artifact", b"{}")
    else:
        other = kernel("def k(x):\n    return x + 2\n")
        monkeypatch.setattr(native, "_handle", other._handle)
    with pytest.raises((blosc2.UnsafeDeserializationError, ValueError)):
        expr.compute()


@pytest.mark.parametrize("mutation", ["mapping", "domain", "partitions", "shape", "grid", "input_dtype"])
def test_safe_graph_checks_menudet_domain_and_binding_metadata(monkeypatch, mutation):
    lazy = kernel("def k(x):\n    return x + 1\n").lazy(
        {"x": blosc2.asarray(np.arange(4, dtype="int64"))}, partitions=(2,)
    )
    expr = blosc2.lazyexpr("x + 1", {"x": lazy}, evaluation="safe")

    class HostileMapping:
        def values(self):
            pytest.fail("Read hostile portable input mapping")

    if mutation == "mapping":
        monkeypatch.setattr(lazy, "inputs", HostileMapping())
    elif mutation == "domain":
        monkeypatch.setattr(lazy, "_domain", (object(),))
    elif mutation == "partitions":
        monkeypatch.setattr(lazy, "_partitions", (0,))
    elif mutation == "shape":
        monkeypatch.setattr(lazy, "_shape", (5,))
    elif mutation == "grid":
        monkeypatch.setattr(lazy, "_grid", (5,))
    else:
        monkeypatch.setitem(lazy.inputs, "x", blosc2.asarray(np.arange(4, dtype="float64")))
    with pytest.raises((blosc2.UnsafeDeserializationError, ValueError)):
        expr.compute()


@pytest.mark.parametrize("scalar", [False, True])
def test_logical_groups_partial_and_rechunk(tmp_path, scalar):
    values = np.arange(35, dtype="int64").reshape(5, 7)
    stored = blosc2.asarray(values, chunks=(3, 4), blocks=(1, 2), urlpath=tmp_path / "input.b2nd")
    k = kernel(
        "def k(x):\n    return block_sum(x)\n" if scalar else "def k(x):\n    return x + _flat_idx\n",
        scalar=scalar,
        nd=not scalar,
    )
    lazy = k.lazy({"x": stored}, partitions=(2, 3))
    expected = (
        np.array([[values[i : i + 2, j : j + 3].sum() for j in range(0, 7, 3)] for i in range(0, 5, 2)])
        if scalar
        else values * 2
    )
    assert lazy.partitions == (2, 3)
    np.testing.assert_array_equal(lazy[:], expected)
    np.testing.assert_array_equal(lazy[1:, ::2], expected[1:, ::2])
    np.testing.assert_array_equal(
        lazy.compute(item=(slice(1, None), slice(None, None, 2)))[:], expected[1:, ::2]
    )
    np.testing.assert_array_equal(lazy.rechunk(chunks=(1, 2), blocks=(1, 1))[:], expected)
    path = tmp_path / "lazy.b2nd"
    lazy.save(path)
    reopened = blosc2.open(path)
    assert reopened.partitions == (2, 3)
    np.testing.assert_array_equal(reopened[:], expected)
    mixed = lazy + 3
    mixed.save(tmp_path / "mixed.b2nd")
    np.testing.assert_array_equal(blosc2.open(tmp_path / "mixed.b2nd")[:], expected + 3)


def test_string_roundtrip_and_native_only_load(tmp_path, monkeypatch):
    values = np.array(["ß a", "ab", "z"], dtype="U4")
    stored = blosc2.asarray(values, urlpath=tmp_path / "text.b2nd")
    lazy = kernel("def k(x):\n    return upper(x)\n", string=True).lazy({"x": stored}, partitions=(2,))
    lazy.save(tmp_path / "textlazy.b2nd")
    import importlib

    dsl_module = importlib.import_module("blosc2.dsl_kernel")
    monkeypatch.setattr(
        dsl_module, "kernel_from_source", lambda *a, **k: pytest.fail("Python reconstruction")
    )
    np.testing.assert_array_equal(blosc2.open(tmp_path / "textlazy.b2nd")[:], ["SS A", "AB", "Z"])


def test_contiguous_context_slices_preserve_whole_partitions(monkeypatch):
    values = np.arange(7, dtype="int64").reshape(1, 7)
    native = kernel("def k(x):\n    return x + block_sum(x) + _flat_idx\n", nd=True)
    lazy = native.lazy({"x": values}, shape=(5, 7), partitions=(2, 3))
    expected = np.broadcast_to(values, (5, 7)).copy() + np.arange(35).reshape(5, 7)
    for i in range(0, 5, 2):
        for j in range(0, 7, 3):
            expected[i : i + 2, j : j + 3] += values[:, j : j + 3].sum() * min(2, 5 - i)
    extents = []
    evaluate = blosc2.MenudetKernel.evaluate_block

    def track(self, operands, **kwargs):
        extents.append(kwargs["block_shape"])
        return evaluate(self, operands, **kwargs)

    def no_index_grid(*args, **kwargs):
        pytest.fail("Contiguous selection must not construct advanced-index grids")

    monkeypatch.setattr(blosc2.MenudetKernel, "evaluate_block", track)
    monkeypatch.setattr(np, "ix_", no_index_grid)
    np.testing.assert_array_equal(lazy[1:4, -6:-1], expected[1:4, -6:-1])
    report = getattr(lazy, "_source_execution_report", {})
    if report.get("route") == "c-blosc2-logical-partitions":
        assert report["evaluated_groups"] == 4
        assert report["max_group_items"] == 6
    else:
        assert extents == [(2, 3)] * 4
    np.testing.assert_array_equal(lazy[3:1, :], expected[3:1, :])
    np.testing.assert_array_equal(lazy.rechunk(chunks=(3, 4), blocks=(1, 2))[:], expected)


def test_preflight_preserves_destination(tmp_path):
    lazy = kernel("def k(x):\n    return x + 1\n").lazy({"x": np.arange(3, dtype="int64")})
    path = tmp_path / "existing"
    path.write_bytes(b"sentinel")
    with pytest.raises((TypeError, ValueError)):
        lazy.save(path)
    assert path.read_bytes() == b"sentinel"


@pytest.mark.parametrize("route", ["frame", "msgpack", "embed", "dict", "tree"])
def test_container_routes(tmp_path, route):
    from blosc2.msgpack_utils import msgpack_packb, msgpack_unpackb

    source = blosc2.asarray(np.arange(9, dtype="int64"), urlpath=tmp_path / "source.b2nd")
    lazy = kernel("def k(x):\n    return block_sum(x)\n", scalar=True).lazy({"x": source}, partitions=(4,))
    expected = np.array([6, 22, 8])
    if route == "frame":
        reopened = blosc2.from_cframe(lazy.to_cframe())
    elif route == "msgpack":
        reopened = msgpack_unpackb(msgpack_packb(lazy), deserialize="safe")
    else:
        cls = {"embed": blosc2.EmbedStore, "dict": blosc2.DictStore, "tree": blosc2.TreeStore}[route]
        with cls(str(tmp_path / "store.b2z"), mode="w") as store:
            store["/lazy"] = lazy
            reopened = store["/lazy"]
            np.testing.assert_array_equal(reopened[:], expected)
        with cls(str(tmp_path / "store.b2z"), mode="r") as store:
            reopened = store["/lazy"]
            np.testing.assert_array_equal(reopened[:], expected)
        return
    np.testing.assert_array_equal(reopened[:], expected)


def test_partial_reads_only_original_groups():
    class Operand:
        dtype = np.dtype("int64")
        shape = (12,)

        def __init__(self):
            self.reads = []

        def __getitem__(self, item):
            self.reads.append(item)
            return np.arange(12, dtype="int64")[item]

    operand = Operand()
    lazy = kernel("def k(x):\n    return block_sum(x)\n", scalar=True).lazy({"x": operand}, partitions=(4,))
    np.testing.assert_array_equal(lazy[1:2], [22])
    assert operand.reads == [(slice(4, 8),)]
    assert lazy[1] == 22
    np.testing.assert_array_equal(lazy[::-1], [38, 22, 6])
    author = SourceKernel.from_source("def k(x):\n    return x + block_sum(x)\n")
    elementwise = blosc2.MenudetKernel.from_json(author.export({"x": "int64"}, "int64", version="0.1"))
    grouped = elementwise.lazy({"x": operand}, partitions=(4,))
    operand.reads.clear()
    np.testing.assert_array_equal(grouped[7:3:-2], [29, 27])
    assert operand.reads == [(slice(4, 8),)]
    np.testing.assert_array_equal(grouped[4:4], np.array([], dtype="int64"))
    assert operand.reads == [(slice(4, 8),)]


def test_broadcast_coordinates_keep_output_domain():
    values = np.arange(7, dtype="int64").reshape(1, 7)
    k = kernel("def k(x):\n    return x + _flat_idx\n", nd=True)
    lazy = k.lazy({"x": values}, shape=(5, 7), partitions=(2, 3))
    expected = values + np.arange(35).reshape(5, 7)
    np.testing.assert_array_equal(lazy[3:, 4:], expected[3:, 4:])
