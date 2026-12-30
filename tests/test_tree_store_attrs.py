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
from blosc2.tree_store import TreeStorePython
from blosc2.tree_store_ import TreeStore


@pytest.fixture(params=["memory", "b2d", "b2z"])
def tree(request, tmp_path):
    path = None if request.param == "memory" else tmp_path / f"attrs.{request.param}"
    with TreeStore(path, mode="w") as store:
        yield store


def test_attrs_mapping_and_vlmeta_alias(tree):
    attrs = tree.attrs
    assert dict(attrs) == {}
    assert attrs[:] == {}
    assert attrs.get("missing", 42) == 42
    with pytest.raises(KeyError):
        attrs["missing"]
    with pytest.raises(KeyError):
        del attrs["missing"]
    attrs["author"] = "Blosc"
    tree.vlmeta["version"] = 1
    attrs[:] = {"shape": (3, 2), "options": {"flags": [True, None]}, "raw": b"\x00\xff"}
    assert tree.attrs["author"] == "Blosc"
    assert attrs["shape"] == (3, 2)
    assert attrs["options"] == {"flags": [True, None]}
    assert attrs["raw"] == b"\x00\xff"
    assert "version" in attrs
    assert len(attrs) == 5
    attrs["author"] = "A much longer author name"
    assert tree.vlmeta["author"] == "A much longer author name"
    del tree.vlmeta["version"]
    assert "version" not in attrs
    assert set(dict(attrs)) == {"author", "shape", "options", "raw"}
    assert len(tree) == 0
    assert list(tree) == []


def test_subtree_attrs_are_live_and_scoped(tree):
    tree["/group/data"] = np.arange(3)
    group = tree["/group"]
    attrs = group.attrs
    attrs["owner"] = "group"
    tree.attrs["owner"] = "root"
    sibling = tree.get_subtree("/group")
    sibling.vlmeta["scale"] = 1.5
    assert attrs[:] == {"owner": "group", "scale": 1.5}
    assert tree.vlmeta[:] == {"owner": "root"}
    nested = group.get_subtree("/nested")
    nested.attrs["owner"] = "nested"
    assert tree["/group/nested"].attrs["owner"] == "nested"
    assert group.attrs["owner"] == "group"
    assert set(tree) == {"/group", "/group/data", "/group/nested"}
    assert list(tree.walk()) == [
        ("/", ["group"], []),
        ("/group", ["nested"], ["data"]),
        ("/group/nested", [], []),
    ]


def test_reading_attrs_does_not_create_group(tree):
    attrs = tree.get_subtree("/missing").attrs
    assert attrs[:] == {}
    assert "missing" not in attrs
    assert attrs.get("missing") is None
    attrs[:] = {}
    assert "/missing" not in tree
    assert tree.get_children("/") == []


def test_metadata_only_group_stays_visible_after_last_attribute_removed(tree):
    group = tree.get_subtree("/metadata")
    group.attrs["note"] = "metadata only"
    assert "/metadata" in tree
    assert tree["/metadata"].attrs["note"] == "metadata only"
    del group.attrs["note"]
    assert tree["/metadata"].attrs[:] == {}
    assert tree.get_children("/") == ["/metadata"]
    assert list(tree.walk()) == [("/", ["metadata"], []), ("/metadata", [], [])]
    assert len(tree) == 0
    assert list(tree.items())[0][0] == "/metadata"
    assert isinstance(next(tree.values()), TreeStore)


def test_recursive_remove_mixed_and_metadata_only_groups(tree):
    array = blosc2.asarray(np.arange(5))
    owner = weakref.ref(array)
    tree["/mixed/data"] = array
    tree["/mixed/nested/alias"] = array
    tree.get_subtree("/mixed").attrs["note"] = "group"
    tree.get_subtree("/mixed/nested").attrs["note"] = "nested"
    tree.get_subtree("/onlymeta").attrs["note"] = "no leaves"
    tree.get_subtree("/survivor").attrs["note"] = "keep"
    del array

    tree.remove("/mixed")
    gc.collect()
    assert owner() is None
    assert "/mixed" not in tree
    assert len(tree) == 0
    tree.remove("/onlymeta")
    assert "/onlymeta" not in tree
    assert tree["/survivor"].attrs["note"] == "keep"
    tree.remove("/")
    assert tree.get_children("/") == []
    assert tree.attrs[:] == {}
    tree["/reused"] = np.arange(3)
    np.testing.assert_array_equal(tree["/reused"][:], np.arange(3))


@pytest.mark.parametrize("suffix", ["b2d", "b2z"])
@pytest.mark.parametrize("threshold", [0, 1024])
def test_attrs_persistence_append_and_readonly(tmp_path, suffix, threshold):
    path = tmp_path / f"persist.{suffix}"
    with TreeStore(path, mode="w", threshold=threshold) as tree:
        tree.attrs["title"] = "root"
        tree.get_subtree("/empty").attrs["temporary"] = True
        del tree["/empty"].attrs["temporary"]
        tree.get_subtree("/group/child").attrs["shape"] = (2, 3)
    with TreeStore(path, mode="a", threshold=threshold) as tree:
        assert tree.attrs["title"] == "root"
        tree.attrs["title"] = "updated"
        tree["/group/child"].attrs["extra"] = b"data"
    with TreeStore(path, mode="r") as tree:
        assert tree.vlmeta[:] == {"title": "updated"}
        assert tree["/group/child"].attrs[:] == {"shape": (2, 3), "extra": b"data"}
        assert tree["/empty"].attrs[:] == {}
        assert set(tree) == {"/empty", "/group", "/group/child"}
        for attrs in (tree.attrs, tree["/group/child"].attrs):
            with pytest.raises(ValueError, match="read-only"):
                attrs["new"] = 1
            with pytest.raises(ValueError, match="read-only"):
                attrs[:] = {}
            with pytest.raises(ValueError, match="read-only"):
                del attrs[next(iter(attrs))]
    with TreeStore(path, mode="r", mmap_mode="r") as tree:
        assert tree.attrs["title"] == "updated"
        assert tree["/group/child"].attrs["shape"] == (2, 3)


@pytest.mark.parametrize("suffix", ["b2d", "b2z"])
def test_attrs_export_rebases_subtree(tmp_path, suffix):
    with TreeStore() as tree:
        tree.attrs["owner"] = "root"
        tree.get_subtree("/group").attrs["owner"] = "group"
        child = tree.get_subtree("/group/child")
        child.attrs["temporary"] = 1
        del child.attrs["temporary"]
        tree["/group/data"] = np.arange(3)
        path = tmp_path / f"export.{suffix}"
        if suffix == "b2d":
            tree["/group"].to_b2d(path)
        else:
            tree["/group"].to_b2z(path)
    with TreeStore(path, mode="r") as tree:
        assert tree.attrs[:] == {"owner": "group"}
        assert tree["/child"].attrs[:] == {}
        assert set(tree) == {"/child", "/data"}
        np.testing.assert_array_equal(tree["/data"][:], np.arange(3))


@pytest.mark.parametrize("suffix", ["b2d", "b2z"])
@pytest.mark.parametrize("threshold", [0, 1024])
@pytest.mark.parametrize("native_writer", [False, True])
def test_attrs_interoperate_with_python_backend(tmp_path, suffix, threshold, native_writer):
    path = tmp_path / f"interoperable.{suffix}"
    writer, reader = (TreeStore, TreeStorePython) if native_writer else (TreeStorePython, TreeStore)
    with writer(path, mode="w", threshold=threshold) as tree:
        tree.attrs["author"] = "Blosc"
        tree.get_subtree("/group").attrs["shape"] = (2, 3)
        tree.get_subtree("/empty").attrs["temporary"] = True
        del tree["/empty"].attrs["temporary"]
    with reader(str(path), mode="r") as tree:
        assert tree.attrs[:] == {"author": "Blosc"}
        assert tree["/group"].attrs[:] == {"shape": (2, 3)}
        assert tree["/empty"].attrs[:] == {}
        assert set(tree) == {"/group", "/empty"}


@pytest.mark.parametrize(("source_suffix", "target_suffix"), [("b2d", "b2z"), ("b2z", "b2d")])
def test_disk_conversion_preserves_pending_attrs(tmp_path, source_suffix, target_suffix):
    source = tmp_path / f"source.{source_suffix}"
    target = tmp_path / f"target.{target_suffix}"
    with TreeStore(source, mode="w") as tree:
        tree.attrs["title"] = "original"
    with TreeStore(source, mode="a") as tree:
        tree.attrs["title"] = "pending update"
        tree.get_subtree("/group").attrs["note"] = "also pending"
        if target_suffix == "b2d":
            tree.to_b2d(target)
        else:
            tree.to_b2z(target)
        assert tree.attrs["title"] == "pending update"
    for path in (source, target):
        with TreeStore(path, mode="r") as tree:
            assert tree.attrs[:] == {"title": "pending update"}
            assert tree["/group"].attrs[:] == {"note": "also pending"}


def test_attrs_proxy_keeps_store_alive_and_checks_closed_owner():
    tree = TreeStore()
    attrs = tree.get_subtree("/group").attrs
    del tree
    gc.collect()
    attrs["note"] = "retained"
    assert attrs["note"] == "retained"
    tree = TreeStore()
    attrs = tree.get_subtree("/group").attrs
    tree.close()
    with pytest.raises(ValueError, match="closed"):
        attrs[:]
    with pytest.raises(ValueError, match="closed"):
        attrs["new"] = 1


def test_attrs_proxy_refetches_container_after_recursive_remove():
    with TreeStore() as tree:
        group = tree.get_subtree("/group")
        attrs = group.attrs
        attrs["old"] = 1
        tree.remove("/group")
        assert attrs[:] == {}
        attrs["new"] = b""
        assert attrs[:] == {"new": b""}
        assert tree["/group"].attrs[:] == {"new": b""}


def test_attribute_serialization_and_safe_policy(tmp_path, monkeypatch):
    path = tmp_path / "policy.b2d"
    calls = []

    def remote_info(*args, **kwargs):
        calls.append(args)
        return {"schunk": {"cparams": {}}}

    monkeypatch.setattr(blosc2.c2array, "info", remote_info)
    remote = blosc2.C2Array(
        "dataset/array.b2nd", urlbase="https://example.invalid/", _meta={"schunk": {"cparams": {}}}
    )
    with TreeStore(path, mode="w") as tree:
        tree.attrs["remote"] = remote
        tree.attrs["array"] = np.arange(3, dtype=np.int16)
    with TreeStore(path, mode="r") as tree:
        assert "remote" in tree.attrs  # Membership does not deserialize values.
        assert set(tree.attrs) == {"remote", "array"}
        np.testing.assert_array_equal(tree.attrs["array"], np.arange(3, dtype=np.int16))
        with pytest.raises(blosc2.UnsafeDeserializationError):
            tree.attrs["remote"]
        with pytest.raises(blosc2.UnsafeDeserializationError):
            tree.attrs[:]
    assert calls == []
    with TreeStore(path, mode="r", deserialize="full") as tree:
        restored = tree.attrs["remote"]
        assert isinstance(restored, blosc2.C2Array)
        assert restored.path == remote.path
        assert restored.urlbase == remote.urlbase
    assert len(calls) == 1


def test_attrs_validation(tree):
    for key in ("", "bad\0name"):
        with pytest.raises(ValueError):
            tree.attrs[key] = 1
    with pytest.raises(TypeError):
        tree.attrs[1] = "invalid name"
    for key in (slice(0, 1), slice(None, None, 2)):
        with pytest.raises(NotImplementedError):
            tree.attrs[key]
        with pytest.raises(NotImplementedError):
            tree.attrs[key] = {}
    tree["/leaf"] = np.arange(3)
    with pytest.raises(ValueError):
        tree.get_subtree("/leaf").attrs["invalid"] = 1
    with pytest.raises(ValueError):
        tree.get_subtree("/leaf/subgroup").attrs["invalid"] = 1
    assert tree.attrs[:] == {}


def test_internal_carriers_are_hidden(tree):
    tree.attrs["root"] = 1
    tree.get_subtree("/group").attrs["note"] = "group"
    assert set(tree) == {"/group"}
    assert all("__vlmeta__" not in str(row) for row in tree.walk())
    for path in ("/__vlmeta__", "/group/__vlmeta__", "/group/__VLMETA__"):
        assert path not in tree
        with pytest.raises(ValueError):
            tree[path]
        with pytest.raises(ValueError):
            tree[path] = blosc2.SChunk()
