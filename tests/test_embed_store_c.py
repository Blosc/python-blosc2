#######################################################################
# Copyright (c) 2026-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#######################################################################

import gc

import numpy as np
import pytest

import blosc2
from blosc2.embed_store import EmbedStoreC


@pytest.fixture(params=[False, True])
def store(request, tmp_path):
    path = tmp_path / "store.b2e" if request.param else None
    with EmbedStoreC(path, mode="w") as result:
        yield result


def test_mapping_and_native_version(store):
    assert store.version() == 2
    assert "b2embed" in store.storage.meta
    assert "absent" not in store.storage.meta
    assert store.storage.meta["b2embed"] == {"version": 2}
    store["plain"] = np.arange(3)
    store["/á/data"] = blosc2.ones(2)
    assert set(store) == {"plain", "/á/data"}
    assert len(store) == 2
    assert store.get("/absent", 42) == 42
    with pytest.raises(KeyError):
        store["/absent"]
    with pytest.raises(ValueError):
        store["plain"] = np.arange(4)
    np.testing.assert_array_equal(store["plain"][:], np.arange(3))
    del store["plain"]
    assert "plain" not in store
    with pytest.raises(KeyError):
        del store["plain"]
    store["plain"] = np.arange(4)
    assert {key for key, _ in store.items()} == set(store)
    assert len(list(store.values())) == 2


def test_compression_without_storage_and_no_argument_mutation():
    cparams = blosc2.CParams(codec=blosc2.Codec.BLOSCLZ, typesize=8, clevel=3)
    dparams = blosc2.DParams(nthreads=1)
    store = EmbedStoreC(cparams=cparams, dparams=dparams)
    assert cparams.typesize == 8
    assert store.cparams.typesize == 1
    assert store.cparams.codec == blosc2.Codec.BLOSCLZ
    assert store.dparams.nthreads == 1
    store["/array"] = np.arange(100, dtype=np.int32)
    result = store["/array"]
    assert result.cparams.codec == blosc2.Codec.BLOSCLZ
    np.testing.assert_array_equal(result[:], np.arange(100))
    assert store.mmap_mode is None
    assert store.get_mmap_mode() is None


def test_append_new_existing_and_overwrite(tmp_path):
    path = tmp_path / "nested" / "store.b2e"
    first = EmbedStoreC(path)
    first["/first"] = np.arange(3)
    second = EmbedStoreC(path, mode="a")
    assert "/first" in second
    second["/second"] = np.arange(4)
    with EmbedStoreC(path, mode="r") as reader:
        assert set(reader) == {"/first", "/second"}
    replacement = EmbedStoreC(path, mode="w")
    assert len(replacement) == 0
    replacement["/new"] = np.arange(2)
    with EmbedStoreC(path, mode="r") as reader:
        assert set(reader) == {"/new"}


def test_storage_urlpath_and_custom_parameters(tmp_path):
    path = tmp_path / "storage.b2e"
    storage = blosc2.Storage(urlpath=path, contiguous=True)
    cparams = {"codec": blosc2.Codec.LZ4, "typesize": 8, "clevel": 1}
    with EmbedStoreC(storage=storage, cparams=cparams) as store:
        assert store.urlpath == str(path)
        assert store.storage.urlpath == str(path)
        assert store.cparams.codec == blosc2.Codec.LZ4
        store["/array"] = np.arange(3)
    assert cparams["typesize"] == 8
    with EmbedStoreC(path, mode="r") as store:
        np.testing.assert_array_equal(store["/array"][:], np.arange(3))
    with pytest.raises(ValueError, match="must agree"):
        EmbedStoreC(tmp_path / "other.b2e", storage=storage)


def test_metadata_is_real_and_keeps_owner_alive(tmp_path):
    path = tmp_path / "metadata.b2e"
    store = EmbedStoreC(path, mode="w", meta={"label": "first"})
    assert set(store.storage.meta) == {"b2embed", "label"}
    assert store.storage.meta["label"] == "first"
    store.storage.meta["label"] = "other"
    store["/array"] = np.arange(3)
    metadata = store.storage.meta
    del store
    gc.collect()
    assert metadata["label"] == "other"
    assert metadata[:]["b2embed"] == {"version": 2}
    with pytest.raises(ValueError, match="reserved"):
        metadata["b2embed"] = {"version": 1}
    with EmbedStoreC(path, mode="r") as reader:
        assert reader.storage.meta.get("label") == "other"
        assert reader.storage.meta.get("absent", 42) == 42
        with pytest.raises(ValueError, match="read-only"):
            reader.storage.meta["label"] = "again"


def test_readonly_and_mmap_export(tmp_path):
    path = tmp_path / "readonly.b2e"
    writer = EmbedStoreC(path, mode="w")
    writer["/array"] = np.arange(10)
    for mmap_mode in (None, "r"):
        reader = EmbedStoreC(path, mode="r", mmap_mode=mmap_mode)
        assert reader.mmap_mode == mmap_mode
        assert reader.get_mmap_mode() == mmap_mode
        np.testing.assert_array_equal(reader["/array"][:], np.arange(10))
        with pytest.raises(ValueError):
            reader["/new"] = np.arange(2)
        with pytest.raises(ValueError):
            del reader["/array"]
        restored = blosc2.from_cframe(reader.to_cframe(), _c_api=True)
        assert isinstance(restored, EmbedStoreC)
        np.testing.assert_array_equal(restored["/array"][:], np.arange(10))
        del reader
        gc.collect()


def test_owned_values_survive_store_and_iterators_keep_it_alive():
    store = EmbedStoreC()
    store["/value"] = np.arange(5)
    iterator = store.items()
    del store
    gc.collect()
    key, value = next(iterator)
    assert key == "/value"
    del iterator
    gc.collect()
    np.testing.assert_array_equal(value[:], np.arange(5))


def test_iteration_exhaustion_and_mutation(store):
    store["/first"] = np.arange(3)
    for iterator in (store.keys(), store.values(), store.items()):
        list(iterator)
        for _ in range(2):
            with pytest.raises(StopIteration):
                next(iterator)
    iterator = store.keys()
    store["/second"] = np.arange(4)
    with pytest.raises(RuntimeError, match="changed"):
        next(iterator)


def test_nested_contexts_and_exception_propagation(tmp_path):
    path = tmp_path / "context.b2e"
    store = EmbedStoreC(path, mode="w")
    with store:
        store["/first"] = np.arange(3)
        with store:
            store["/second"] = np.arange(4)
        with EmbedStoreC(path, mode="r") as reader:
            assert len(reader) == 0
    with EmbedStoreC(path, mode="r") as reader:
        assert set(reader) == {"/first", "/second"}

    def failing_body():
        with store:
            store["/third"] = np.arange(5)
            raise RuntimeError("body")

    with pytest.raises(RuntimeError, match="body"):
        failing_body()
    with EmbedStoreC(path, mode="r") as reader:
        assert "/third" in reader


def test_from_schunk_is_an_owned_snapshot():
    original = EmbedStoreC()
    original["/first"] = np.arange(3)
    backing = blosc2.schunk_from_cframe(original.to_cframe(), copy=False)
    snapshot = blosc2.EmbedStore(_from_schunk=backing, _c_api=True)
    assert isinstance(snapshot, EmbedStoreC)
    snapshot["/second"] = np.arange(4)
    assert set(snapshot) == {"/first", "/second"}
    del snapshot
    gc.collect()
    another = blosc2.EmbedStore(_from_schunk=backing, _c_api=True)
    assert set(another) == {"/first"}
    del backing, original
    gc.collect()
    np.testing.assert_array_equal(another["/first"][:], np.arange(3))


@pytest.mark.parametrize("copy", [False, True])
def test_cframe_lifetime_and_mutation(copy):
    source = EmbedStoreC()
    source["/first"] = np.arange(3)
    frame = source.to_cframe()
    restored = blosc2.estore_from_cframe(frame, copy=copy, _c_api=True)
    backing = restored.get_schunk()
    original_size = backing.nbytes
    del frame, source
    gc.collect()
    np.testing.assert_array_equal(restored["/first"][:], np.arange(3))
    restored["/second"] = np.arange(4)
    assert backing.nbytes >= original_size
    assert backing.meta["b2embed"] == {"version": 2}
    del restored["/first"]
    again = blosc2.from_cframe(restored.to_cframe(), copy=copy, _c_api=True)
    del backing, restored
    gc.collect()
    assert set(again) == {"/second"}
    np.testing.assert_array_equal(again["/second"][:], np.arange(4))


def test_low_level_initialization_guards():
    from blosc2 import stores_ext

    store = stores_ext.EmbedStore()
    for operation in (store.keys, store.get_schunk, store.get_storage, store.version, store.to_cframe):
        with pytest.raises(RuntimeError, match="not been initialized"):
            operation()
    store.init_new()
    with pytest.raises(RuntimeError, match="already been initialized"):
        store.init_new()
    assert len(store) == 0


def test_from_readonly_schunk_preserves_access_mode(tmp_path):
    path = tmp_path / "source.b2e"
    original = EmbedStoreC(path, mode="w")
    original["/value"] = np.arange(3)
    backing = blosc2.blosc2_ext.open(str(path), mode="r", offset=0)
    snapshot = blosc2.EmbedStore(_from_schunk=backing, _c_api=True)
    assert isinstance(snapshot, EmbedStoreC)
    assert snapshot.mode == "r"
    assert snapshot.storage.mode == "r"
    del backing
    gc.collect()
    np.testing.assert_array_equal(snapshot["/value"][:], np.arange(3))
    with pytest.raises(ValueError):
        snapshot["/new"] = np.arange(2)


def test_legacy_read_and_native_write_upgrade(tmp_path):
    path = tmp_path / "legacy.b2e"
    original = blosc2.EmbedStore(path, mode="w", _c_api=False, _serialize_version=1)
    original["/first"] = np.arange(3)
    reader = EmbedStoreC(path, mode="r")
    assert reader.version() == 1
    np.testing.assert_array_equal(reader["/first"][:], np.arange(3))
    reader.to_cframe()
    assert reader.version() == 1
    del reader
    writer = EmbedStoreC(path, mode="a")
    writer["/second"] = np.arange(4)
    assert writer.version() == 2
    for native in (False, True):
        reopened = blosc2.EmbedStore(str(path), mode="r", _c_api=native)
        assert set(reopened) == {"/first", "/second"}
        np.testing.assert_array_equal(reopened["/second"][:], np.arange(4))


def test_python_v2_index_records_remain_native_arrays(tmp_path, monkeypatch):
    path = tmp_path / "python-v2.b2e"
    monkeypatch.setattr(blosc2.c2array, "info", lambda *args, **kwargs: {"schunk": {"cparams": {}}})
    remote = blosc2.C2Array("dataset/array.b2nd", urlbase="https://example.invalid/")
    with blosc2.EmbedStore(path, mode="w", _c_api=False, _serialize_version=2) as writer:
        writer["/array"] = np.arange(3)
        writer["/remote"] = remote
    with EmbedStoreC(path, mode="r") as reader:
        assert set(reader) == {"/array", "/remote"}
        np.testing.assert_array_equal(reader["/array"][:], np.arange(3))
        with pytest.raises(blosc2.UnsafeDeserializationError):
            reader["/remote"]


def test_invalid_backing_schunk_does_not_consume_original():
    original = blosc2.SChunk(data=b"source bytes")
    with pytest.raises(RuntimeError):
        EmbedStoreC(_from_schunk=original)
    assert original[:] == b"source bytes"


def test_loaded_value_is_an_independent_snapshot(store):
    store["/array"] = np.arange(3)
    result = store["/array"]
    result[:] = np.ones(3)
    np.testing.assert_array_equal(store["/array"][:], np.arange(3))


@pytest.mark.parametrize("kind", ["objectarray", "batcharray"])
def test_container_reconstruction(store, kind):
    if kind == "objectarray":
        source = blosc2.ObjectArray()
        expected = ["alpha", {"nested": True}, None]
    else:
        source = blosc2.BatchArray(items_per_block=2)
        expected = [[{"id": 1}, {"id": 2}], [{"id": 3}]]
    source.extend(expected)
    store["/container"] = source
    restored = blosc2.from_cframe(store.to_cframe(), _c_api=True)
    result = restored["/container"]
    assert isinstance(result, type(source))
    actual = list(result) if kind == "objectarray" else [batch[:] for batch in result]
    assert actual == expected


def test_remote_policy_is_shared_by_get_and_iterators(monkeypatch, tmp_path):
    monkeypatch.setattr(blosc2.c2array, "info", lambda *args, **kwargs: {"schunk": {"cparams": {}}})
    remote = blosc2.C2Array("dataset/array.b2nd", urlbase="https://example.invalid/")
    path = tmp_path / "remote.b2e"
    writer = EmbedStoreC(path, mode="w")
    writer["/remote"] = remote
    calls = []

    def open_remote(urlpath, **kwargs):
        calls.append((urlpath, kwargs))
        return blosc2.asarray(np.arange(3))

    monkeypatch.setattr(blosc2, "open", open_remote)
    reader = EmbedStoreC(path, mode="r")
    for read in (lambda: reader["/remote"], lambda: next(reader.values()), lambda: next(reader.items())):
        with pytest.raises(blosc2.UnsafeDeserializationError):
            read()
    assert calls == []
    full_reader = EmbedStoreC(path, mode="r", deserialize="full")
    np.testing.assert_array_equal(full_reader["/remote"][:], np.arange(3))
    assert calls[0][0].urlbase == remote.urlbase
    assert calls[0][0].path == remote.path
    assert calls[0][1] == {"mode": "r", "deserialize": "full"}


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"mode": "invalid"}, ValueError),
        ({"mode": "r"}, ValueError),
        ({"mode": "a", "mmap_mode": "r"}, ValueError),
        ({"mmap_mode": "r+"}, ValueError),
        ({"chunksize": 0}, ValueError),
        ({"blocksize": -1}, ValueError),
        ({"initial_mapping_size": 1024}, ValueError),
        ({"deserialize": "unknown"}, ValueError),
    ],
)
def test_constructor_validation(kwargs, error):
    with pytest.raises(error):
        EmbedStoreC(**kwargs)


def test_key_validation_and_missing_file(tmp_path):
    store = EmbedStoreC()
    with pytest.raises(TypeError):
        store[1] = np.arange(2)
    with pytest.raises(ValueError):
        store["bad\0key"] = np.arange(2)
    with pytest.raises(OSError):
        EmbedStoreC(tmp_path / "missing.b2e", mode="r")
