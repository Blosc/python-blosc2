#######################################################################
# Copyright (c) 2026-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#######################################################################

import gc
import weakref
import zipfile

import numpy as np
import pytest

import blosc2
from blosc2.dict_store import DictStoreC, DictStorePython
from blosc2.tree_store import TreeStorePython
from blosc2.tree_store_ import TreeStore


@pytest.fixture(params=[DictStoreC, TreeStore], ids=["dict", "tree"])
def store_type(request):
    return request.param


@pytest.fixture
def python_store_type(store_type):
    return DictStorePython if store_type is DictStoreC else TreeStorePython


def _assert_embed_index(path, expected_version=None):
    # Inspect a detached frame so this check cannot leave a Windows file mapping open.
    if path.is_dir():
        frame = (path / "embed.b2e").read_bytes()
    else:
        with zipfile.ZipFile(path) as archive:
            frame = archive.read("embed.b2e")
    backing = blosc2.schunk_from_cframe(frame, copy=True)
    version = backing.meta["b2embed"]["version"]
    assert version in (1, 2)
    if expected_version is not None:
        assert version == expected_version
    index = backing.vlmeta["estore_metadata"]
    if version == 1:
        assert isinstance(index, dict)
        assert set(index) == {"current_offset", "embed_map"}
    else:
        assert isinstance(index, list)
        assert len(index) == 2
        assert isinstance(index[0], int)
        assert isinstance(index[1], dict)


@pytest.mark.parametrize("suffix", ["b2d", "b2z"])
@pytest.mark.parametrize("threshold", [0, 1024], ids=["external", "embedded"])
def test_v1_native_migration_and_second_write(store_type, python_store_type, tmp_path, suffix, threshold):
    path = tmp_path / f"migration.{suffix}"
    kept = blosc2.asarray(np.arange(6, dtype=np.int32))
    kept.attrs["units"] = "m"
    compressed = kept.schunk.get_chunk(0)
    expected = {
        "/group/keep": np.arange(6, dtype=np.int32),
        "/group/replace": np.arange(3),
        "/group/remove": np.arange(2),
    }
    with python_store_type(path, mode="w", threshold=threshold, _serialize_version=1) as writer:
        for key, value in expected.items():
            writer[key] = kept if key == "/group/keep" else value
        if store_type is TreeStore:
            writer.attrs["title"] = "legacy"
            writer.get_subtree("/group").attrs["phase"] = 0
    _assert_embed_index(path, 1)

    for phase in (1, 2):
        with store_type(path, mode="a", threshold=threshold) as writer:
            if phase == 1:
                del writer["/group/remove"]
                del expected["/group/remove"]
                expected["/group/replace"] = np.arange(5) + 10
                expected["/group/added"] = np.arange(4)
                writer["/group/replace"] = expected["/group/replace"]
                writer["/group/added"] = expected["/group/added"]
            else:
                expected["/group/later"] = np.arange(7)
                writer["/group/later"] = expected["/group/later"]
            if store_type is TreeStore:
                writer.attrs["title"] = "migrated"
                writer.get_subtree("/group").attrs["phase"] = phase
        _assert_embed_index(path, 2)

        for reader_type in (python_store_type, store_type):
            with reader_type(path, mode="r") as reader:
                expected_keys = set(expected) | ({"/group"} if store_type is TreeStore else set())
                assert set(reader) == expected_keys
                assert "/group/remove" not in reader
                for key, value in expected.items():
                    np.testing.assert_array_equal(reader[key][:], value)
                unchanged = reader["/group/keep"]
                assert unchanged.attrs["units"] == "m"
                assert unchanged.schunk.get_chunk(0) == compressed
                if store_type is TreeStore:
                    assert reader.attrs["title"] == "migrated"
                    assert reader["/group"].attrs["phase"] == phase


@pytest.mark.parametrize(("source_suffix", "target_suffix"), [("b2d", "b2z"), ("b2z", "b2d")])
@pytest.mark.parametrize("threshold", [0, 1024], ids=["external", "embedded"])
def test_v1_readonly_export_preserves_source(
    store_type, python_store_type, tmp_path, source_suffix, target_suffix, threshold
):
    source = tmp_path / f"source.{source_suffix}"
    target = tmp_path / f"exported.{target_suffix}"
    data = blosc2.asarray(np.arange(6, dtype=np.int32))
    data.attrs["units"] = "m"
    compressed = data.schunk.get_chunk(0)
    with python_store_type(source, mode="w", threshold=threshold, _serialize_version=1) as writer:
        writer["/group/data"] = data
        if store_type is TreeStore:
            writer.attrs["title"] = "legacy"
            writer.get_subtree("/group").attrs["shape"] = (2, 3)
    _assert_embed_index(source, 1)
    before = (
        {path.relative_to(source): path.read_bytes() for path in source.rglob("*") if path.is_file()}
        if source.is_dir()
        else source.read_bytes()
    )
    with store_type(source, mode="r") as reader:
        if target_suffix == "b2z":
            reader.to_b2z(filename=target)
        else:
            reader.to_b2d(target)
    after = (
        {path.relative_to(source): path.read_bytes() for path in source.rglob("*") if path.is_file()}
        if source.is_dir()
        else source.read_bytes()
    )
    assert after == before
    _assert_embed_index(source, 1)
    # A read-only export may preserve V1 or write a V2 snapshot, but its marker
    # must agree with the serialized index and both backends must be able to read it.
    _assert_embed_index(target)
    for path in (source, target):
        for reader_type in (python_store_type, store_type):
            with reader_type(path, mode="r") as reader:
                leaf = reader["/group/data"]
                np.testing.assert_array_equal(leaf[:], np.arange(6, dtype=np.int32))
                assert leaf.attrs["units"] == "m"
                assert leaf.schunk.get_chunk(0) == compressed
                if store_type is TreeStore:
                    assert reader.attrs["title"] == "legacy"
                    assert reader["/group"].attrs["shape"] == (2, 3)


def test_buffer_roundtrip_and_value_lifetime(store_type):
    store = store_type()
    store["/group/data"] = np.arange(10)
    gc.collect()
    buffer = store.to_buffer()
    assert isinstance(buffer, bytes)
    assert buffer.startswith(b"PK")
    restored = store_type.from_buffer(buffer, copy=False)
    del store, buffer
    gc.collect()
    assert restored.mode == "r"
    np.testing.assert_array_equal(restored["/group/data"][:], np.arange(10))
    values = list(restored.values())
    value = restored["/group/data"]
    with pytest.raises(ValueError):
        restored["/new"] = np.arange(3)
    with pytest.raises(ValueError):
        del restored["/group/data"]
    with pytest.raises(ValueError):
        restored.threshold = 100
    del restored, values
    gc.collect()
    np.testing.assert_array_equal(value[:], np.arange(10))


def test_buffer_copy_and_borrow_contract(store_type):
    class Buffer(bytearray):
        pass

    source = store_type()
    source["/data"] = np.arange(5)
    raw = Buffer(source.to_buffer())
    copied = store_type.from_buffer(raw)
    raw[:] = b"\0" * len(raw)
    np.testing.assert_array_equal(copied["/data"][:], np.arange(5))
    raw = Buffer(source.to_buffer())
    exporter = weakref.ref(raw)
    borrowed = store_type.from_buffer(raw, copy=False)
    del raw, source
    gc.collect()
    assert exporter() is not None
    np.testing.assert_array_equal(borrowed["/data"][:], np.arange(5))
    del borrowed
    gc.collect()
    assert exporter() is None


def test_buffer_validation(store_type):
    with pytest.raises(ValueError, match="empty"):
        store_type.from_buffer(b"")
    with pytest.raises((ValueError, RuntimeError, OSError)):
        store_type.from_buffer(b"not a ZIP archive")
    with pytest.raises((ValueError, BufferError)):
        store_type.from_buffer(memoryview(b"12345678")[::2], copy=False)


def test_buffer_metadata_honors_safe_deserialization(store_type):
    source = store_type()
    value = blosc2.asarray(np.arange(3))
    remote = blosc2.C2Array(
        "dataset/array.b2nd", urlbase="https://example.invalid/", _meta={"schunk": {"cparams": {}}}
    )
    value.vlmeta["remote"] = remote
    source["/data"] = value
    restored = store_type.from_buffer(source.to_buffer())
    for read in (
        lambda: restored["/data"],
        lambda: next(restored.values()),
        lambda: next(restored.items())[1],
    ):
        leaf = read()
        with pytest.raises(blosc2.UnsafeDeserializationError):
            leaf.vlmeta["remote"]


def test_tree_buffer_views_and_attrs():
    source = TreeStore()
    source.attrs["root"] = "root"
    source.get_subtree("/group").attrs["owner"] = "group"
    source["/group/data"] = np.arange(5)
    restored = TreeStore.from_buffer(source.to_buffer(), copy=False)
    assert restored.attrs["root"] == "root"
    view = restored["/group"]
    del source, restored
    gc.collect()
    assert view.attrs["owner"] == "group"
    np.testing.assert_array_equal(view["/data"][:], np.arange(5))
    with pytest.raises(ValueError):
        view.attrs["owner"] = "changed"
    with pytest.raises(ValueError):
        view.to_buffer()


@pytest.mark.parametrize("suffix", ["b2d", "b2z"])
def test_disk_buffers_are_rejected(store_type, suffix, tmp_path):
    with store_type(str(tmp_path / f"store.{suffix}"), mode="w") as store:
        store["/data"] = np.arange(2)
        with pytest.raises(ValueError):
            store.to_buffer()


def test_contiguous_buffer_serialization_contract():
    source = DictStoreC()
    source["/data"] = np.arange(3)
    restored = DictStoreC.from_buffer(source.to_buffer())
    with pytest.raises(ValueError):
        restored.to_buffer()
    tree = TreeStore()
    tree["/data"] = np.arange(3)
    restored_tree = TreeStore.from_buffer(tree.to_buffer())
    with pytest.raises(ValueError):
        restored_tree.to_buffer()


@pytest.mark.parametrize("suffix", ["b2d", "b2z"])
def test_dict_threshold_updates_native_embedding(suffix, tmp_path):
    path = str(tmp_path / f"threshold.{suffix}")
    with DictStoreC(path, mode="w", threshold=0) as store:
        assert store.threshold == store.get_threshold() == 0
        store["/external"] = np.arange(4, dtype=np.int32)
        store.threshold = 64
        assert store.threshold == store.get_threshold() == 64
        store["/embedded"] = np.arange(4, dtype=np.int32)
        store.threshold = None
        assert store.threshold is None
        assert store.get_threshold() == -1
        store["/disabled"] = np.arange(4, dtype=np.int32)
    with DictStoreC(path, mode="r") as store:
        for key in ("/external", "/embedded", "/disabled"):
            np.testing.assert_array_equal(store[key][:], np.arange(4))
        if suffix == "b2z":
            assert store.member_window("/external") is not None
            assert store.member_window("/embedded") is None
            assert store.member_window("/disabled") is not None
        with pytest.raises(ValueError, match="read-only"):
            store.threshold = 1
    with DictStoreC(path, mode="a", threshold=128) as store:
        assert store.get_threshold() == 128


@pytest.mark.parametrize("suffix", ["b2d", "b2z"])
def test_dict_real_mmap_open(suffix, tmp_path):
    path = str(tmp_path / f"mmap.{suffix}")
    with DictStoreC(path, mode="w", threshold=1024) as store:
        store["/embedded"] = np.arange(4)
        store["/external"] = np.arange(1000)
    with DictStoreC(path, mode="r", mmap_mode="r", initial_mapping_size=4096) as reader:
        np.testing.assert_array_equal(reader["/embedded"][:], np.arange(4))
        result = reader["/external"]
        np.testing.assert_array_equal(result[:], np.arange(1000))
    del reader
    gc.collect()
    np.testing.assert_array_equal(result[:], np.arange(1000))


def test_dict_low_level_constructor_guards_and_mmap_validation(tmp_path):
    store = blosc2.stores_ext.DictStore()
    with pytest.raises(RuntimeError, match="not been initialized"):
        store.to_buffer()
    with pytest.raises(RuntimeError, match="not been initialized"):
        store.get_threshold()
    with pytest.raises(ValueError, match="requires mmap_mode"):
        store.init_open(tmp_path / "missing.b2z", "r", initial_mapping_size=1024)
    with pytest.raises(ValueError, match="requires mode='r'"):
        store.init_open(tmp_path / "missing.b2z", "a", mmap_mode="r")
    store.init_new(None, None, None, None, 0)
    with pytest.raises(RuntimeError, match="already been initialized"):
        store.init_from_buffer(b"buffer")
    with pytest.raises(ValueError, match="requires mmap_mode"):
        DictStoreC(initial_mapping_size=1024)
    with pytest.raises(ValueError, match="requires a path or buffer"):
        DictStoreC(mode="r", mmap_mode="r")


def test_dict_memory_owner_survives_until_serialization():
    store = DictStoreC()
    original = blosc2.asarray(np.arange(4))
    owner = weakref.ref(original)
    store["/first"] = original
    store["/alias"] = original
    del original
    gc.collect()
    assert owner() is not None
    del store["/first"]
    gc.collect()
    assert owner() is not None
    buffer = store.to_buffer()
    value = store["/alias"]
    del store
    gc.collect()
    np.testing.assert_array_equal(value[:], np.arange(4))
    restored = DictStoreC.from_buffer(buffer)
    np.testing.assert_array_equal(restored["/alias"][:], np.arange(4))
