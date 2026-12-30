########################################################################
# Copyright (c) 2026-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
########################################################################

"""Public default-backend dispatch.

The shared DictStore mapping contract and explicit Python/C interoperability
remain in test_dict_store_no_tree_store.py.
"""

import dataclasses
import pathlib
import shutil
import zipfile

import numpy as np
import pytest

import blosc2
from blosc2.dict_store import DictStoreC, DictStorePython
from blosc2.embed_store import EmbedStoreC, EmbedStorePythonBackend
from blosc2.tree_store import TreeStore, TreeStorePython


@pytest.mark.parametrize("kind", ["embed", "dict", "tree"])
def test_default_constructors_use_native_backend(kind):
    public, backend = {
        "embed": (blosc2.EmbedStore, EmbedStoreC),
        "dict": (blosc2.DictStore, DictStoreC),
        "tree": (blosc2.TreeStore, TreeStore),
    }[kind]
    with public() as store:
        assert type(store) is backend
        assert isinstance(store, public)
        store["/data"] = np.arange(3)
        np.testing.assert_array_equal(store["/data"][:], np.arange(3))


@pytest.mark.parametrize("suffix", ["b2e", "b2d", "b2z"])
def test_open_dispatches_to_native_backend(tmp_path, suffix):
    public = blosc2.EmbedStore if suffix == "b2e" else blosc2.DictStore
    backend = EmbedStoreC if suffix == "b2e" else DictStoreC
    path = tmp_path / f"native.{suffix}"
    with public(path, mode="w") as store:
        store["/data"] = np.arange(3)
    with blosc2.open(path, mode="r") as store:
        assert type(store) is backend
        assert isinstance(store, public)
        np.testing.assert_array_equal(store["/data"][:], np.arange(3))
    with blosc2.open(path, mode="r", _c_api=False) as store:
        assert not isinstance(store, backend)
        np.testing.assert_array_equal(store["/data"][:], np.arange(3))


@pytest.mark.parametrize("kind", ["embed", "dict", "tree"])
def test_python_backend_is_explicitly_available(tmp_path, kind):
    public, backend = {
        "embed": (blosc2.EmbedStore, EmbedStorePythonBackend),
        "dict": (blosc2.DictStore, DictStorePython),
        "tree": (blosc2.TreeStore, TreeStorePython),
    }[kind]
    path = tmp_path / ("legacy.b2e" if kind == "embed" else "legacy.b2z")
    with public(path, mode="w", _c_api=False) as store:
        assert isinstance(store, backend)
        store["/data"] = np.arange(3)
    with blosc2.open(path, mode="r") as store:
        np.testing.assert_array_equal(store["/data"][:], np.arange(3))


def test_embed_cframe_dispatch_defaults_to_native_backend():
    with blosc2.EmbedStore() as store:
        store["/data"] = np.arange(3)
    frame = store.to_cframe()
    for load in (blosc2.estore_from_cframe, blosc2.from_cframe):
        restored = load(frame, copy=True)
        assert type(restored) is EmbedStoreC
        np.testing.assert_array_equal(restored["/data"][:], np.arange(3))
        legacy = load(frame, copy=True, _c_api=False)
        assert isinstance(legacy, EmbedStorePythonBackend)
        np.testing.assert_array_equal(legacy["/data"][:], np.arange(3))


def test_public_dict_buffer_constructor():
    with blosc2.DictStore() as store:
        store["/data"] = np.arange(3)
        store.attrs["title"] = "native"
        buffer = store.to_buffer()
    with blosc2.DictStore.from_buffer(buffer) as restored:
        assert type(restored) is DictStoreC
        assert restored.attrs["title"] == "native"
        np.testing.assert_array_equal(restored["/data"][:], np.arange(3))


@pytest.mark.parametrize("kind", ["embed", "dict"])
def test_default_backends_preserve_pending_listarray_rows(tmp_path, kind):
    public = blosc2.EmbedStore if kind == "embed" else blosc2.DictStore
    path = tmp_path / ("lists.b2e" if kind == "embed" else "lists.b2z")
    values = [[1, 2], [], [3]]
    array = blosc2.ListArray(item_spec=blosc2.int32(), storage="batch", batch_rows=4)
    array.extend(values)
    with public(path, mode="w") as store:
        store["/lists"] = array
    with blosc2.open(path, mode="r") as store:
        for result in (
            store["/lists"],
            store.get("/lists"),
            next(store.values()),
            dict(store.items())["/lists"],
        ):
            assert isinstance(result, blosc2.ListArray)
            assert result[:] == values
        sentinel = object()
        assert store.get("/missing", sentinel) is sentinel


@pytest.mark.parametrize(("suffix", "store_type"), [("b2z", blosc2.TreeStore), ("b2d", blosc2.DictStore)])
def test_open_store_written_by_4_0_0(tmp_path, suffix, store_type):
    # A DictStore written by 4.0.0 (no b2dict marker yet) with an embedded leaf,
    # an external one and a nested key; it opens by its extension, as in 4.0.0
    fixture = pathlib.Path(__file__).parent / "data" / "legacy_store_v4.0.0" / "dictstore.b2z"
    path = tmp_path / f"legacy.{suffix}"
    if suffix == "b2z":
        shutil.copy(fixture, path)
    else:  # the same members, unzipped
        with zipfile.ZipFile(fixture) as zf:
            zf.extractall(path)
    expected = {
        "/embedded": np.arange(12, dtype="<i4").reshape(3, 4),
        "external": np.arange(20_000, dtype="<i4"),
        "/group/leaf": np.linspace(0, 1, 5, dtype="<f4"),
    }

    # The default mode, then "a" (a .b2z is written back on close), then again
    for kwargs in ({}, {"mode": "a"}, {"mode": "r"}):
        with blosc2.open(str(path), **kwargs) as store:
            assert isinstance(store, store_type)
            for key, value in expected.items():
                np.testing.assert_array_equal(store[key][:], value)


@pytest.mark.parametrize("suffix", ["b2d", "b2z"])
def test_tree_defaults_to_native_and_preserves_attributes(tmp_path, suffix):
    path = tmp_path / f"tree.{suffix}"
    with blosc2.TreeStore(path, mode="w") as tree:
        assert type(tree) is TreeStore
        tree.attrs["title"] = "native TreeStore"
        tree["/data"] = np.arange(3)
    with blosc2.open(path) as tree:
        assert type(tree) is TreeStore
        assert tree.attrs["title"] == "native TreeStore"
        np.testing.assert_array_equal(tree["/data"][:], np.arange(3))
    with blosc2.open(path, mode="r", _c_api=False) as tree:
        assert type(tree) is TreeStorePython
        assert isinstance(tree, blosc2.TreeStore)
        assert tree.attrs["title"] == "native TreeStore"
        assert isinstance(tree.get_subtree("/"), TreeStorePython)


def test_public_tree_buffer_constructor():
    with blosc2.TreeStore() as tree:
        tree["/group/data"] = np.arange(3)
        tree.attrs["title"] = "buffer"
        buffer = tree.to_buffer()
    with blosc2.TreeStore.from_buffer(buffer) as restored:
        assert type(restored) is TreeStore
        assert restored.attrs["title"] == "buffer"
        np.testing.assert_array_equal(restored["/group/data"][:], np.arange(3))


@pytest.mark.parametrize("suffix", ["b2d", "b2z", "b2t"])
def test_root_ctable_keeps_python_storage_backend(tmp_path, suffix):
    @dataclasses.dataclass
    class Row:
        x: int

    path = tmp_path / f"table.{suffix}"
    with blosc2.CTable(Row, [(1,), (2,)], urlpath=path, mode="w") as table:
        assert isinstance(table._storage._open_store(), TreeStorePython)
    with blosc2.open(path, mode="r") as table:
        assert isinstance(table, blosc2.CTable)
        assert isinstance(table._storage._open_store(), TreeStorePython)
        np.testing.assert_array_equal(table["x"][:], [1, 2])


def test_inline_ctable_requires_explicit_python_tree(tmp_path):
    @dataclasses.dataclass
    class Row:
        x: int

    table = blosc2.CTable(Row, [(1,), (2,)])
    with blosc2.TreeStore() as native:
        with pytest.raises(NotImplementedError, match="_c_api=False"):
            native["/table"] = table
    path = tmp_path / "inline.b2z"
    with blosc2.TreeStore(path, mode="w", _c_api=False) as legacy:
        legacy["/table"] = table
    with blosc2.open(path, mode="r", _c_api=False) as legacy:
        with legacy["/table"] as restored:
            np.testing.assert_array_equal(restored["x"][:], [1, 2])


@pytest.mark.parametrize("kind", ["embed", "dict", "tree"])
def test_native_locking_is_not_silently_ignored(tmp_path, kind, monkeypatch):
    public = {"embed": blosc2.EmbedStore, "dict": blosc2.DictStore, "tree": blosc2.TreeStore}[kind]
    path = tmp_path / ("shared.b2e" if kind == "embed" else "shared.b2d")
    storage = blosc2.Storage(contiguous=True, locking=True)
    with pytest.raises(NotImplementedError, match="_c_api=False"):
        public(path, mode="w", storage=storage)
    assert not path.exists()
    monkeypatch.setenv("BLOSC_LOCKING", "1")
    with pytest.raises(NotImplementedError, match="_c_api=False"):
        public(path, mode="w")
    assert not path.exists()


def test_invalid_native_path_does_not_remove_existing_file(tmp_path):
    path = tmp_path / "not-a-store.dat"
    path.write_bytes(b"keep this file")
    with pytest.raises(ValueError, match="paths must end"):
        blosc2.DictStore(path, mode="w")
    assert path.read_bytes() == b"keep this file"


def test_native_custom_tmpdir_is_not_silently_ignored(tmp_path):
    path = tmp_path / "store.b2z"
    with pytest.raises(NotImplementedError, match="_c_api=False"):
        blosc2.DictStore(path, mode="w", tmpdir=tmp_path)
    assert not path.exists()


def test_member_window_of_a_tree_group(tmp_path):
    path = tmp_path / "grouped.b2z"
    with blosc2.TreeStore(path, mode="w") as tree:
        tree["/g/leaf"] = np.arange(10, dtype="i4")
    with blosc2.open(path) as tree:
        assert tree.member_window("/g/leaf") is not None
        assert tree.member_window("/g") is None


def _repack(source, target, deflate):
    with zipfile.ZipFile(source) as src, zipfile.ZipFile(target, "w") as dst:
        for info in src.infolist():
            kind = zipfile.ZIP_DEFLATED if info.filename in deflate else zipfile.ZIP_STORED
            dst.writestr(info.filename, src.read(info.filename), compress_type=kind)
    return target


def test_a_deflated_tree_member_is_not_read_as_a_frame(tmp_path):
    path = tmp_path / "stored.b2z"
    with blosc2.TreeStore(path, mode="w") as tree:
        tree["/a"] = np.arange(1000, dtype="i4")
        tree["/b"] = np.arange(1000, dtype="i4")
    mixed = _repack(path, tmp_path / "mixed.b2z", {"a.b2nd"})
    with blosc2.open(mixed) as store:
        assert "/a" not in store
        assert store.member_window("/a") is None
        np.testing.assert_array_equal(store["/b"][:], np.arange(1000, dtype="i4"))


def test_a_deflated_tree_embed_store_is_rejected(tmp_path):
    path = tmp_path / "wholestore.b2z"
    with blosc2.TreeStore(path, mode="w") as tree:
        tree["/a"] = np.arange(1000, dtype="i4")
    deflated = _repack(path, tmp_path / "deflated.b2z", {"a.b2nd", "embed.b2e"})
    with pytest.raises(ValueError, match=r"compressed embed\.b2e"):
        blosc2.open(deflated)
