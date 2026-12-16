########################################################################
# Copyright (c) 2026-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
########################################################################

"""Compatibility of the opt-in native TreeStore, without changing public dispatch."""

import numpy as np
import pytest

import blosc2
from blosc2.tree_store_ import TreeStore


@pytest.mark.parametrize("suffix", ["b2d", "b2z"])
@pytest.mark.parametrize("threshold", [0, 10**9])
@pytest.mark.parametrize("storage", ["batch", "vl"])
def test_listarray_roundtrip(tmp_path, suffix, threshold, storage):
    path = tmp_path / f"lists.{suffix}"
    array = blosc2.ListArray(item_spec=blosc2.int32(), storage=storage, batch_rows=4)
    expected = [[1, 2], [], [3]]
    array.extend(expected)
    with TreeStore(path, mode="w", threshold=threshold) as tree:
        tree.get_subtree("/group")["/lists"] = array
    with TreeStore(path, mode="r") as tree:
        group = tree["/group"]
        for result in (
            group["/lists"],
            group.get("/lists"),
            next(group.values()),
            dict(group.items())["/lists"],
        ):
            assert isinstance(result, blosc2.ListArray)
            assert result[:] == expected


@pytest.mark.parametrize("storage", ["batch", "vl"])
def test_listarray_buffer_roundtrip(storage):
    array = blosc2.ListArray(item_spec=blosc2.int32(), storage=storage, batch_rows=4)
    array.extend([[1], [], [2, 3]])
    with TreeStore() as tree:
        tree.get_subtree("/group")["/lists"] = array
        buffer = tree.to_buffer()
    with TreeStore.from_buffer(buffer) as restored:
        result = restored.get_subtree("/group")["/lists"]
        assert isinstance(result, blosc2.ListArray)
        assert result[:] == [[1], [], [2, 3]]


@pytest.mark.parametrize("suffix", ["b2d", "b2z"])
@pytest.mark.parametrize("threshold", [0, 10**9])
def test_nested_references_and_lazy_recipes(tmp_path, suffix, threshold):
    path = tmp_path / f"recipes.{suffix}"
    with TreeStore(path, mode="w", threshold=threshold) as tree:
        tree["/arrays/nested/data"] = np.arange(6)
    with TreeStore(path, mode="a", threshold=threshold) as tree:
        group = tree.get_subtree("/arrays").get_subtree("/nested").get_subtree("/")
        data = group["data"]
        ref = blosc2.Ref.from_object(data)
        assert ref == blosc2.Ref.dictstore_key(str(path), "/arrays/nested/data")
        tree["/recipes/first"] = data * 2
        tree["/recipes/nested"] = tree["/recipes/first"] + data
    for policy in ("safe", "full"):
        with TreeStore(path, mode="r", deserialize=policy) as tree:
            np.testing.assert_array_equal(tree["/recipes/first"][:], np.arange(6) * 2)
            np.testing.assert_array_equal(tree["/recipes/nested"][:], np.arange(6) * 3)
            restored_ref = blosc2.Ref.from_dict(ref.to_dict())
            np.testing.assert_array_equal(restored_ref.open(deserialize=policy)[:], np.arange(6))


@pytest.mark.parametrize("suffix", ["b2d", "b2z"])
def test_preflight_failure_preserves_existing_leaf(tmp_path, suffix):
    path = tmp_path / f"preflight.{suffix}"
    legacy = blosc2.asarray(np.arange(3), meta={"LazyArray": 1})
    with TreeStore(path, mode="w") as tree:
        tree["/group/value"] = np.arange(4)
        with pytest.raises(TypeError, match="legacy"):
            tree["/group/value"] = legacy
        np.testing.assert_array_equal(tree["/group/value"][:], np.arange(4))
    with TreeStore(path, mode="r") as tree:
        np.testing.assert_array_equal(tree["/group/value"][:], np.arange(4))


@pytest.mark.parametrize("suffix", ["b2d", "b2z"])
def test_remotearray_carrier_roundtrip(tmp_path, suffix):
    fsspec = pytest.importorskip("fsspec")
    url = f"memory://native-tree-{suffix}/array.b2nd"
    expected = np.arange(6)
    fsspec.filesystem("memory").pipe_file(url, blosc2.asarray(expected).to_cframe())
    path = tmp_path / f"remote.{suffix}"
    with blosc2.RemoteArray(
        url, cache_policy=blosc2.CachePolicy.DISK, cache_path=tmp_path / "cache.b2nd"
    ) as array:
        np.testing.assert_array_equal(array[:], expected)
        with TreeStore(path, mode="w") as tree:
            tree["/group/remote"] = array
    with TreeStore(path, mode="r") as tree:
        with pytest.raises(blosc2.UnsafeDeserializationError):
            tree["/group/remote"]
    with TreeStore(path, mode="r", deserialize="full") as tree:
        with tree["/group/remote"] as result:
            assert isinstance(result, blosc2.RemoteArray)
            np.testing.assert_array_equal(result[:], expected)


@pytest.mark.parametrize("native_writer", [False, True])
@pytest.mark.parametrize("suffix", ["b2d", "b2z"])
@pytest.mark.parametrize("threshold", [0, 10**9])
def test_python_native_leaf_interoperability(tmp_path, native_writer, suffix, threshold):
    path = tmp_path / f"interop.{suffix}"
    writer, reader = (TreeStore, blosc2.TreeStore) if native_writer else (blosc2.TreeStore, TreeStore)
    with writer(path, mode="w", threshold=threshold) as tree:
        tree["/group/data"] = np.arange(4)
        tree.attrs["title"] = "root"
        tree.get_subtree("/group").attrs["units"] = "m"
    with reader(path, mode="r") as tree:
        np.testing.assert_array_equal(tree["/group/data"][:], np.arange(4))
        assert tree.attrs["title"] == "root"
        assert tree.get_subtree("/group").attrs["units"] == "m"
    # Appending to V2 native stores from Python must keep the native index shape.
    # Native append to a legacy V1 store needs a C-side version migration fix.
    if native_writer:
        with reader(path, mode="a", threshold=threshold) as tree:
            tree["/group/extra"] = np.arange(2)
        with writer(path, mode="r") as tree:
            np.testing.assert_array_equal(tree["/group/extra"][:], np.arange(2))
            assert tree.get_subtree("/group").attrs["units"] == "m"


@pytest.mark.parametrize("option", ["locking", "storage", "environment"])
def test_locking_is_not_silently_ignored(tmp_path, monkeypatch, option):
    path = tmp_path / "shared.b2d"
    options = {}
    if option == "locking":
        options["locking"] = True
    elif option == "storage":
        options["storage"] = blosc2.Storage(locking=True)
    else:
        monkeypatch.setenv("BLOSC_LOCKING", "1")
    with pytest.raises(NotImplementedError, match="locking"):
        TreeStore(path, mode="w", **options)
    assert not path.exists()


def test_public_navigation_validation_and_closed_handles(tmp_path):
    path = tmp_path / "validation.b2z"
    tree = TreeStore(path, mode="w")
    tree["/group/data"] = np.arange(3)
    view = tree.get_subtree("/group")
    assert tree.contains("group")
    assert view.contains("data")
    assert not view.contains("../data")
    with pytest.raises(ValueError):
        view.member_window("../data")
    tree.close()
    for handle in (tree, view):
        for operation in (
            lambda handle=handle: handle.threshold,
            lambda handle=handle: handle.contains("/"),
            lambda handle=handle: handle.member_window("/"),
        ):
            with pytest.raises(ValueError, match="closed"):
                operation()
    assert blosc2.TreeStore is not TreeStore
