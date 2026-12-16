#######################################################################
# Copyright (c) 2026-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#######################################################################

import gc
import weakref

import numpy as np
import pytest

import blosc2
from blosc2.dict_store import DictStoreC
from blosc2.tree_store_ import TreeStore


@pytest.fixture(params=[DictStoreC, TreeStore], ids=["dict", "tree"])
def store_type(request):
    return request.param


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
