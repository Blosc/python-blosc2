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
from blosc2.stores_ext import TreeStore

import blosc2


def new_store(**kwargs):
    store = TreeStore()
    store.init_new(**kwargs)
    return store


def test_sparse_owner_lifetime():
    store = new_store()
    array = blosc2.asarray(np.arange(10))
    owner = weakref.ref(array)
    store.set("/array", array)
    del array
    gc.collect()
    assert owner() is not None
    assert store.get("/array") is owner()
    np.testing.assert_array_equal(store.get("/array")[:], np.arange(10))
    del store
    gc.collect()
    assert owner() is None


def test_numpy_and_schunk():
    store = new_store()
    data = np.arange(10, dtype=np.int32)
    store.set("/numpy", data)
    schunk = blosc2.SChunk(data=data, chunksize=data.nbytes, cparams={"typesize": 4})
    store.set("/schunk", schunk)
    del schunk
    gc.collect()
    np.testing.assert_array_equal(store.get("/numpy")[:], data)
    assert store.get("/schunk").decompress_chunk(0) == data.tobytes()


def test_alias_counts_and_same_pointer_replacement():
    store = new_store()
    array = blosc2.asarray(np.arange(10))
    owner = weakref.ref(array)
    store.set("/first", array)
    store.set("/second", array)
    store.set("//first/", array)
    del array
    store.remove("/first")
    gc.collect()
    assert owner() is not None
    np.testing.assert_array_equal(store.get("/second")[:], np.arange(10))
    store.remove("/second")
    gc.collect()
    assert owner() is None


def test_replacement_and_returned_values():
    store = new_store()
    array = blosc2.asarray(np.arange(10))
    owner = weakref.ref(array)
    store.set("/array", array)
    result = store.get("/array")
    del array
    store.set("/array", np.arange(3))
    assert owner() is result
    np.testing.assert_array_equal(result[:], np.arange(10))
    del result
    gc.collect()
    assert owner() is None
    result = store.get("/array")
    store.remove("/array")
    del store
    gc.collect()
    np.testing.assert_array_equal(result[:], np.arange(3))


def test_recursive_remove_releases_each_alias():
    store = new_store()
    array = blosc2.asarray(np.arange(10))
    owner = weakref.ref(array)
    store.set("/group/a", array)
    store.set("/group/nested/b", array)
    store.set("/other/c", array)
    del array

    store.remove("/group")
    gc.collect()
    assert len(store) == 1
    assert not store.contains("/group/a")
    assert not store.contains("/group/nested/b")
    assert owner() is not None
    assert store.get("/other/c") is owner()

    store.remove("/other")
    gc.collect()
    assert owner() is None
    assert len(store) == 0


@pytest.mark.parametrize("key", ["/group", "/"])
def test_recursive_remove_from_nested_view_releases_owners(key):
    store = new_store()
    view = store.get_subtree("/a").get_subtree("/b")
    array = blosc2.asarray(np.arange(10))
    owner = weakref.ref(array)
    view.set("/group/value", array)
    view.set("/group/alias", array)
    del array, store

    view.remove(key)
    gc.collect()
    assert owner() is None
    assert len(view) == 0
    view.set("/reused", np.arange(3))
    np.testing.assert_array_equal(view.get("/reused")[:], np.arange(3))


def test_clear_sparse_root_preserves_returned_value_and_reuses_store():
    store = new_store()
    array = blosc2.asarray(np.arange(10))
    owner = weakref.ref(array)
    store.set("/a", array)
    store.set("/g/alias", array)
    result = store.get("/a")
    del array

    store.remove("/")
    gc.collect()
    assert len(store) == 0
    assert owner() is result
    np.testing.assert_array_equal(result[:], np.arange(10))
    del result
    gc.collect()
    assert owner() is None
    store.set("/reused", np.arange(3))
    np.testing.assert_array_equal(store.get("/reused")[:], np.arange(3))


def test_failed_recursive_remove_keeps_owners():
    store = new_store()
    array = blosc2.asarray(np.arange(10))
    owner = weakref.ref(array)
    store.set("/group/a", array)
    store.set("/group/b", array)
    del array
    store.close()

    with pytest.raises(ValueError):
        store.remove("/group")
    gc.collect()
    assert len(store) == 2
    assert owner() is not None
    assert store.get("/group/a") is owner()
    assert store.get("/group/b") is owner()
    del store
    gc.collect()
    assert owner() is None


def test_replacing_one_alias_releases_only_one_participation():
    store = new_store()
    array = blosc2.asarray(np.arange(10))
    owner = weakref.ref(array)
    store.set("/first", array)
    store.set("/second", array)
    del array
    store.set("/first", np.arange(3))
    gc.collect()
    assert owner() is not None
    store.remove("/second")
    gc.collect()
    assert owner() is None
    np.testing.assert_array_equal(store.get("/first")[:], np.arange(3))


def test_failed_group_replacement_does_not_retain_input():
    store = new_store()
    store.set("/group/value", np.arange(3))
    array = blosc2.asarray(np.arange(10))
    owner = weakref.ref(array)
    with pytest.raises(ValueError):
        store.set("/group", array)
    del array
    gc.collect()
    assert owner() is None
    np.testing.assert_array_equal(store.get("/group/value")[:], np.arange(3))


def test_reference_cycles_are_collectable():
    store = new_store()
    array = blosc2.asarray(np.arange(10))
    array.store = store
    owner = weakref.ref(array)
    store.set("/array", array)
    del array, store
    gc.collect()
    assert owner() is None


def test_views_share_owners():
    store = new_store()
    array = blosc2.asarray(np.arange(10))
    owner = weakref.ref(array)
    store.set("/a/b/value", array)
    view = store.get_subtree("/a")
    nested = TreeStore()
    nested.init_from_store(view, "/b")
    assert nested.get("/value") is array
    nested.set("/alias", array)
    del array
    nested.remove("/value")
    del store, view
    gc.collect()
    assert owner() is not None
    assert nested.get("/alias") is owner()
    nested.close()
    nested.set("/other", np.arange(2))
    nested.remove("/alias")
    gc.collect()
    assert owner() is None


def test_view_root_is_a_value():
    store = new_store()
    store.set("/array", np.arange(4))
    view = store.get_subtree("/array")
    assert len(view) == 1
    assert list(view) == ["/"]
    assert dict(view.items())["/"] is store.get("/array")
    assert list(view.values())[0] is store.get("/array")
    view.remove("/")
    assert not store.contains("/array")


def test_failed_set_rolls_back_retention():
    store = new_store()
    previous = blosc2.asarray(np.arange(10))
    previous_owner = weakref.ref(previous)
    store.set("/array", previous)
    del previous
    store.close()
    replacement = blosc2.asarray(np.arange(3))
    replacement_owner = weakref.ref(replacement)
    with pytest.raises(ValueError):
        store.set("/array", replacement)
    del replacement
    gc.collect()
    assert replacement_owner() is None
    assert store.get("/array") is previous_owner()
    with pytest.raises(ValueError):
        store.remove("/array")
    gc.collect()
    assert previous_owner() is not None
    del store
    gc.collect()
    assert previous_owner() is None


def test_missing_and_invalid_values():
    store = new_store()
    assert store.get("/missing", 42) == 42
    with pytest.raises(RuntimeError):
        store.remove("/missing")
    with pytest.raises(TypeError):
        store.set("/invalid", object())
    with pytest.raises(ValueError):
        store.set("", np.arange(3))
    assert len(store) == 0


def test_iterators_retain_owner_and_stay_exhausted():
    store = new_store()
    for path in ("/root", "/a/one", "/a/two"):
        store.set(path, np.arange(3))
    expected = {"/root", "/a/one", "/a/two"}
    assert set(store) == expected
    assert {key for key, value in store.items()} == expected
    assert len(list(store.values())) == 3
    for iterator in (store.keys(), store.values(), store.items(), store.walk()):
        assert iter(iterator) is iterator
        list(iterator)
        for _ in range(2):
            with pytest.raises(StopIteration):
                next(iterator)
    iterator = store.items()
    del store
    gc.collect()
    assert {key for key, value in iterator} == expected


def test_walk_and_names():
    store = new_store()
    store.set("/á/数据", np.arange(3))
    assert store.get_children("/") == ["/á"]
    assert store.get_children("/á/数据") == []
    assert set(store.get_descendants("/")) == {"/", "/á", "/á/数据"}
    assert list(store.walk())[0] == ("/", ["á"], [])
    assert list(store.walk(topdown=False))[-1] == ("/", ["á"], [])


def test_custom_parameters():
    cparams = blosc2.CParams(typesize=8, clevel=1)
    store = new_store(cparams=cparams, dparams=blosc2.DParams(nthreads=1))
    store.set("/array", np.arange(3))
    assert cparams.typesize == 8
    np.testing.assert_array_equal(store.get("/array")[:], np.arange(3))


@pytest.mark.parametrize("suffix", [".b2d", ".b2z"])
def test_open_disk_without_retaining_input(tmp_path, suffix):
    path = tmp_path / ("store" + suffix)
    store = TreeStore()
    store.init_open(path, "w")
    array = blosc2.asarray(np.arange(10))
    owner = weakref.ref(array)
    store.set("/a/array", array)
    del array
    gc.collect()
    assert owner() is None
    store.close()
    del store
    store = TreeStore()
    store.init_open(path, "r")
    result = store.get("/a/array")
    view = store.get_subtree("/a")
    np.testing.assert_array_equal(view.get("/array")[:], np.arange(10))
    np.testing.assert_array_equal(dict(store.items())["/a/array"][:], np.arange(10))
    with pytest.raises(ValueError):
        store.set("/bad", np.arange(3))
    with pytest.raises(ValueError):
        store.remove("/a/array")
    del store, view
    gc.collect()
    np.testing.assert_array_equal(result[:], np.arange(10))


def test_new_disk(tmp_path):
    path = tmp_path / "store.b2d"
    store = new_store(urlpath=path)
    store.set("/array", np.arange(3))
    store.close()
    restored = TreeStore()
    restored.init_open(path)
    np.testing.assert_array_equal(restored.get("/array")[:], np.arange(3))


def test_mmap_open(tmp_path):
    path = tmp_path / "store.b2d"
    store = new_store(urlpath=path)
    store.set("/array", np.arange(3))
    store.close()
    del store
    restored = TreeStore()
    restored.init_open(path, "r", mmap_mode="r")
    np.testing.assert_array_equal(restored.get("/array")[:], np.arange(3))
    del restored
    gc.collect()


def test_member_window_and_subtree(tmp_path):
    path = tmp_path / "windows.b2z"
    writer = new_store(urlpath=path, threshold=0)
    writer.set("/group/á", np.arange(10))
    writer.set_threshold(1024)
    writer.set("/embedded", np.arange(2))
    assert writer.member_window("/group/á") is None
    writer.close()

    reader = TreeStore()
    reader.init_open(path, "r")
    offset, length = reader.member_window("/group/á")
    frame = path.read_bytes()[offset : offset + length]
    np.testing.assert_array_equal(blosc2.from_cframe(frame)[:], np.arange(10))
    view = reader.get_subtree("/group")
    assert view.member_window("/á") == (offset, length)
    assert view.member_window("/missing") is None
    for key in ("/", "/group", "/missing", "/embedded"):
        assert reader.member_window(key) is None


def test_member_window_validation():
    store = TreeStore()
    with pytest.raises(RuntimeError, match="not been initialized"):
        store.member_window("/array")
    store.init_new()
    assert store.member_window("/array") is None
    with pytest.raises(TypeError):
        store.member_window(1)
    for key in ("", "bad\0key"):
        with pytest.raises(ValueError):
            store.member_window(key)


def test_constructor_guards(tmp_path):
    store = TreeStore()
    with pytest.raises(RuntimeError):
        store.get("/array")
    with pytest.raises(RuntimeError):
        store.get_subtree("/")
    with pytest.raises(ValueError):
        store.init_open(None)
    with pytest.raises(ValueError):
        store.init_open(tmp_path / "missing.b2d", "a", mmap_mode="r")
    with pytest.raises(ValueError):
        store.init_open(tmp_path / "missing.b2d", initial_mapping_size=1024)
    with pytest.raises(OSError):
        store.init_open(tmp_path / "missing.b2d")
    store.init_new()
    with pytest.raises(RuntimeError):
        store.init_new()
    with pytest.raises(RuntimeError):
        store.init_open(tmp_path / "missing.b2d")
    with pytest.raises(RuntimeError):
        store.init_from_store(store)
    store.set("/array", np.arange(3))
    assert store.contains("/array")


def test_attr_bytes_bindings_and_view_lifetime():
    store = new_store()
    view = store.get_subtree("/group")
    assert store.attr_get_names("/missing") == []
    assert not store.attr_exists("/", "missing")
    with pytest.raises(KeyError):
        store.attr_get("/", "missing")
    with pytest.raises(KeyError):
        store.attr_remove("/", "missing")
    source = bytearray(b"\x00\xffopaque bytes")
    view.attr_set("/", "á", source)
    source[:] = b"x" * len(source)
    assert store.attr_get("/group", "á") == b"\x00\xffopaque bytes"
    assert store.attr_get_names("/group") == ["á"]
    with pytest.raises(ValueError, match="length"):
        store.attr_set("/", "empty", b"")
    assert not store.attr_exists("/", "empty")
    del store
    gc.collect()
    assert view.attr_get("/", "á") == b"\x00\xffopaque bytes"
    view.attr_remove("/", "á")
    assert view.attr_get_names("/") == []


def test_attr_bindings_initialization_and_string_validation():
    store = TreeStore()
    operations = (
        lambda: store.attr_get("/", "name"),
        lambda: store.attr_set("/", "name", b"data"),
        lambda: store.attr_remove("/", "name"),
        lambda: store.attr_exists("/", "name"),
        lambda: store.attr_get_names("/"),
    )
    for operation in operations:
        with pytest.raises(RuntimeError, match="not been initialized"):
            operation()
    store.init_new()
    for path, name in (("", "name"), ("/", ""), ("/", "bad\0name"), ("/bad\0path", "name")):
        with pytest.raises(ValueError):
            store.attr_set(path, name, b"value")
    with pytest.raises(TypeError):
        store.attr_set("/", 1, b"value")
