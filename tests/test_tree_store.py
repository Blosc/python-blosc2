#######################################################################
# Copyright (c) 2026-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#######################################################################

import gc
import subprocess
import sys
import time
import zipfile

import numpy as np
import pytest

import blosc2
from blosc2.tree_store_ import TreeStore


@pytest.fixture(params=["b2d", "b2z"])
def populated_tree_store(request, tmp_path):
    path = tmp_path / f"tree.{request.param}"
    external_path = tmp_path / "source.b2nd"
    with TreeStore(path, mode="w", threshold=None) as tree:
        tree["/node1"] = np.array([1, 2, 3])
        tree["/node2"] = blosc2.ones(2)
        external = blosc2.arange(3, urlpath=external_path, mode="w")
        external.vlmeta["description"] = "external source"
        tree["/dir1/node3"] = external
        yield tree, path


def value_digest(value):
    if isinstance(value, TreeStore):
        return tuple(sorted(value.keys()))
    if isinstance(value, blosc2.SChunk):
        return bytes(value[:])
    return np.ascontiguousarray(value[:]).tobytes()


def rename_member(path, old_name, new_name):
    if path.is_dir():
        (path / old_name).rename(path / new_name)
        return
    staging = path.with_suffix(".tmp")
    with zipfile.ZipFile(path) as source, zipfile.ZipFile(staging, "w") as destination:
        for info in source.infolist():
            name = new_name if info.filename == old_name else info.filename
            destination.writestr(name, source.read(info.filename), compress_type=zipfile.ZIP_STORED)
    staging.replace(path)


def test_basic_tree_store(populated_tree_store):
    tree, path = populated_tree_store
    assert "b2tree" in tree.storage.meta
    assert set(tree) == {"/node1", "/node2", "/dir1", "/dir1/node3"}
    assert isinstance(tree["/dir1"], TreeStore)
    np.testing.assert_array_equal(tree["/node1"][:], [1, 2, 3])
    np.testing.assert_array_equal(tree["/node2"][:], np.ones(2))
    node = tree["/dir1/node3"]
    assert node.vlmeta["description"] == "external source"
    del tree["/node1"]
    assert "/node1" not in tree
    tree.close()
    with TreeStore(path, mode="r") as reopened:
        assert "b2tree" in reopened.storage.meta
        assert set(reopened) == {"/node2", "/dir1", "/dir1/node3"}
        node = reopened["/dir1/node3"]
        assert node.vlmeta["description"] == "external source"
        np.testing.assert_array_equal(node[:], np.arange(3))


def test_external_value_set(populated_tree_store):
    tree, path = populated_tree_store
    node = tree["/dir1/node3"]
    node[:] = np.ones(3)
    np.testing.assert_array_equal(node[:], np.ones(3))
    tree.close()
    with TreeStore(path, mode="r") as reopened:
        np.testing.assert_array_equal(reopened["/dir1/node3"][:], np.ones(3))


def test_len_and_iter(populated_tree_store):
    tree, path = populated_tree_store
    for i in range(3, 10):
        tree[f"/node_{i}"] = np.full(5, i)
    tree.close()
    with TreeStore(path, mode="r") as reopened:
        assert len(reopened) == 10
        expected = {"/node1", "/node2", "/dir1", "/dir1/node3"} | {f"/node_{i}" for i in range(3, 10)}
        assert set(reopened) == expected


def test_get_existing_and_default(populated_tree_store):
    tree, path = populated_tree_store
    np.testing.assert_array_equal(tree.get("/node1")[:], [1, 2, 3])
    np.testing.assert_array_equal(tree.get("/dir1/node3")[:], np.arange(3))
    assert isinstance(tree.get("/dir1"), TreeStore)
    assert tree.get("/missing") is None
    assert tree.get("/missing", 42) == 42
    with pytest.raises(KeyError):
        tree["/missing"]
    tree.close()
    with TreeStore(path, mode="r") as reopened:
        assert reopened.get("/missing", "default") == "default"
        np.testing.assert_array_equal(reopened.get("/node2")[:], np.ones(2))


def test_delitem_and_missing(populated_tree_store):
    tree, path = populated_tree_store
    del tree["/dir1/node3"]
    assert "/dir1/node3" not in tree
    assert "/dir1" not in tree
    assert len(tree) == 2
    del tree["/node1"]
    assert set(tree) == {"/node2"}
    with pytest.raises(KeyError):
        del tree["/nonexistent"]
    tree.close()
    with TreeStore(path, mode="r") as reopened:
        assert set(reopened) == {"/node2"}


def test_delete_group_and_navigate(populated_tree_store):
    tree, _ = populated_tree_store
    tree["/dir1/deeper/value"] = np.arange(4)
    subtree = tree.get_subtree("/dir1")
    assert set(subtree) == {"/node3", "/deeper", "/deeper/value"}
    assert subtree.get_children("/") == ["/deeper", "/node3"]
    del tree["/dir1"]
    assert "/dir1" not in tree
    assert set(tree) == {"/node1", "/node2"}


def test_values_match_items(populated_tree_store):
    tree, path = populated_tree_store
    tree["/A"] = np.arange(4)
    tree["/B"] = blosc2.ones(3)
    tree.close()
    with TreeStore(path, mode="r") as reopened:
        from_items = {value_digest(value) for _, value in reopened.items()}
        from_values = {value_digest(value) for value in reopened.values()}
        assert from_items == from_values
        assert {key for key, _ in reopened.items()} == set(reopened)


@pytest.mark.parametrize("suffix", ["b2d", "b2z"])
@pytest.mark.parametrize("threshold", [None, 10**9])
def test_schunk_roundtrip(tmp_path, suffix, threshold):
    path = tmp_path / f"schunk.{suffix}"
    data = b"This is a small SChunk"
    schunk = blosc2.SChunk(data=data)
    schunk.vlmeta["description"] = "SChunk metadata"
    with TreeStore(path, mode="w", threshold=threshold) as tree:
        tree["/data/schunk"] = schunk
        result = tree["/data/schunk"]
        assert isinstance(result, blosc2.SChunk)
        assert result[:] == data
    with TreeStore(path, mode="r") as tree:
        result = tree["/data/schunk"]
        assert isinstance(result, blosc2.SChunk)
        assert result.nbytes == len(data)
        assert result[:] == data
        assert result.vlmeta["description"] == "SChunk metadata"


@pytest.mark.parametrize("suffix", ["b2d", "b2z"])
@pytest.mark.parametrize("kind", ["objectarray", "batcharray"])
@pytest.mark.parametrize("threshold", [0, 10**9])
def test_variable_length_container_roundtrip(tmp_path, suffix, kind, threshold):
    path = tmp_path / f"objects.{suffix}"
    if kind == "objectarray":
        values = [{"name": "alpha", "count": 1}, None, ("tuple", 2), [1, "two", b"three"]]
        original = blosc2.ObjectArray()
    else:
        values = [[{"id": 1}, {"id": 2}], [{"id": 3}]]
        original = blosc2.BatchArray(items_per_block=2)
    original.extend(values)
    original.vlmeta["description"] = kind
    with TreeStore(path, mode="w", threshold=threshold) as tree:
        tree["/data/value"] = original
        result = tree["/data/value"]
        assert isinstance(result, type(original))
    with TreeStore(path, mode="r") as tree:
        result = tree["/data/value"]
        assert isinstance(result, type(original))
        actual = list(result) if kind == "objectarray" else [batch[:] for batch in result]
        assert actual == values
        assert result.vlmeta["description"] == kind


@pytest.mark.parametrize("suffix", ["b2d", "b2z"])
def test_external_schunk_file_roundtrip(tmp_path, suffix):
    source = tmp_path / "external.b2f"
    path = tmp_path / f"store.{suffix}"
    value = blosc2.SChunk(data=b"external data", storage=blosc2.Storage(urlpath=source, mode="w"))
    value.vlmeta["description"] = "external SChunk"
    with TreeStore(path, mode="w", threshold=None) as tree:
        tree["/dir/schunk"] = value
    with TreeStore(path, mode="r") as tree:
        result = tree["/dir/schunk"]
        assert isinstance(result, blosc2.SChunk)
        assert result[:] == b"external data"
        assert result.vlmeta["description"] == "external SChunk"


@pytest.mark.parametrize("suffix", ["b2d", "b2z"])
def test_reopen_renamed_ndarray(tmp_path, suffix):
    path = tmp_path / f"renamed.{suffix}"
    with TreeStore(path, mode="w", threshold=None) as tree:
        value = blosc2.arange(5)
        value.vlmeta["description"] = "renamed NDArray"
        tree["/dir/value"] = value
    rename_member(path, "dir/value.b2nd", "dir/value.weird")
    with TreeStore(path, mode="r") as tree:
        result = tree["/dir/value"]
        assert isinstance(result, blosc2.NDArray)
        np.testing.assert_array_equal(result[:], np.arange(5))
        assert result.vlmeta["description"] == "renamed NDArray"


@pytest.mark.parametrize("suffix", ["b2d", "b2z"])
@pytest.mark.parametrize("kind", ["objectarray", "batcharray"])
def test_reopen_renamed_variable_container(tmp_path, suffix, kind):
    path = tmp_path / f"renamed.{suffix}"
    if kind == "objectarray":
        value = blosc2.ObjectArray()
        expected = ["alpha", {"nested": True}, None]
    else:
        value = blosc2.BatchArray(items_per_block=2)
        expected = [[{"id": 1}, {"id": 2}], [{"id": 3}]]
    value.extend(expected)
    with TreeStore(path, mode="w", threshold=0) as tree:
        tree["/dir/value"] = value
    extension = "b2b" if kind == "batcharray" else "b2f"
    rename_member(path, f"dir/value.{extension}", "dir/value.renamed")
    with TreeStore(path, mode="r") as tree:
        result = tree["/dir/value"]
        assert isinstance(result, type(value))
        actual = list(result) if kind == "objectarray" else [batch[:] for batch in result]
        assert actual == expected


def test_metadata_discovery_reopens_lazyexpr(tmp_path):
    path = tmp_path / "recipes.b2d"
    with TreeStore(path, mode="w") as tree:
        tree["/array"] = np.arange(3)
    left = blosc2.asarray(np.arange(5), urlpath=tmp_path / "left.b2nd", mode="w")
    right = blosc2.asarray(np.arange(5), urlpath=tmp_path / "right.b2nd", mode="w")
    expression = left + right
    expression.save(str(path / "expression.b2nd"))
    with TreeStore(path, mode="r", deserialize="full") as tree:
        assert "/expression" in tree
        result = tree["/expression"]
        assert isinstance(result, blosc2.LazyExpr)
        np.testing.assert_array_equal(result[:], np.arange(5) * 2)


@pytest.mark.parametrize("suffix", ["b2d", "b2z"])
@pytest.mark.parametrize(("initial_size", "replacement_size"), [(3, 4), (3, 1000), (1000, 3)])
def test_overwrite_across_tiers(tmp_path, suffix, initial_size, replacement_size):
    path = tmp_path / f"overwrite.{suffix}"
    with TreeStore(path, mode="w", threshold=100) as tree:
        tree["/value"] = np.arange(initial_size)
        tree["/value"] = np.arange(replacement_size) + 10
        assert len(tree) == 1
        assert set(tree) == {"/value"}
        np.testing.assert_array_equal(tree["/value"][:], np.arange(replacement_size) + 10)
    with TreeStore(path, mode="a") as tree:
        assert len(tree) == 1
        np.testing.assert_array_equal(tree["/value"][:], np.arange(replacement_size) + 10)
        del tree["/value"]
        assert "/value" not in tree
        assert len(tree) == 0
    with TreeStore(path, mode="r") as tree:
        assert tree.get("/value") is None
        assert list(tree) == []


@pytest.mark.parametrize("suffix", ["b2d", "b2z"])
def test_append_and_overwrite_modes(tmp_path, suffix):
    path = tmp_path / f"modes.{suffix}"
    with TreeStore(path, mode="a") as tree:
        tree["/first"] = np.arange(3)
    with TreeStore(path, mode="a") as tree:
        np.testing.assert_array_equal(tree["/first"][:], np.arange(3))
        tree["/second"] = np.arange(4)
    with TreeStore(path, mode="r") as tree:
        assert set(tree) == {"/first", "/second"}
    with TreeStore(path, mode="w") as tree:
        assert list(tree) == []
        tree["/replacement"] = np.arange(2)
    with TreeStore(path, mode="r") as tree:
        assert set(tree) == {"/replacement"}


@pytest.mark.parametrize("suffix", ["b2d", "b2z"])
def test_empty_store_roundtrip(tmp_path, suffix):
    path = tmp_path / f"empty.{suffix}"
    with TreeStore(path, mode="w") as tree:
        assert len(tree) == 0
        assert list(tree) == []
    with TreeStore(path, mode="r") as tree:
        assert len(tree) == 0
        assert list(tree.items()) == []


def test_in_memory_constructors_and_shared_values():
    with TreeStore() as tree:
        original = blosc2.arange(5)
        tree["/group/value"] = original
        tree["/alias"] = original
        view = tree.get_subtree("/group")
        np.testing.assert_array_equal(view["/value"][:], np.arange(5))
        del tree["/alias"]
        del original
        gc.collect()
        np.testing.assert_array_equal(view["/value"][:], np.arange(5))
        with view:
            view["/other"] = np.arange(3)
        assert "/group/other" in tree


@pytest.mark.parametrize("suffix", ["b2d", "b2z"])
def test_constructor_compression_parameters(tmp_path, suffix):
    cparams = blosc2.CParams(clevel=1, typesize=8)
    path = tmp_path / f"params.{suffix}"
    with TreeStore(
        path, mode="w", cparams=cparams, dparams=blosc2.DParams(nthreads=1), threshold=100
    ) as tree:
        assert tree.threshold == 100
        tree["/value"] = np.arange(3)
    assert cparams.typesize == 8
    with TreeStore(path, mode="r") as tree:
        np.testing.assert_array_equal(tree["/value"][:], np.arange(3))


@pytest.mark.parametrize("suffix", ["b2d", "b2z"])
def test_append_constructor_applies_threshold(tmp_path, suffix):
    path = tmp_path / f"threshold.{suffix}"
    with TreeStore(path, mode="w", threshold=0):
        pass
    with TreeStore(path, mode="a", threshold=10000) as tree:
        assert tree.threshold == 10000
        tree["/group/value"] = np.arange(3)
        assert set(tree) == {"/group", "/group/value"}
    with TreeStore(path, mode="r") as tree:
        assert set(tree) == {"/group", "/group/value"}
        assert list(tree.walk()) == [("/", ["group"], []), ("/group", [], ["value"])]


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"mode": "invalid"}, ValueError),
        ({"mode": "r", "mmap_mode": "r+"}, ValueError),
        ({"mode": "a", "mmap_mode": "r"}, ValueError),
        ({"initial_mapping_size": 1024}, ValueError),
        ({"tmpdir": "custom"}, NotImplementedError),
        ({"locking": True}, NotImplementedError),
    ],
)
def test_constructor_validation(tmp_path, kwargs, error):
    with pytest.raises(error):
        TreeStore(tmp_path / "store.b2z", **kwargs)


def test_missing_store_and_memory_readonly():
    with pytest.raises(ValueError):
        TreeStore(mode="r")
    with pytest.raises(ValueError):
        TreeStore(mode="r", mmap_mode="r")


@pytest.mark.parametrize("suffix", ["b2d", "b2z"])
def test_missing_disk_store(tmp_path, suffix):
    with pytest.raises(OSError):
        TreeStore(tmp_path / f"missing.{suffix}", mode="r")


def test_key_validation_and_missing_values():
    with TreeStore() as tree:
        tree["group/value"] = np.arange(3)
        assert "/group/value" in tree
        for key in ("", "bad//path", "trailing/", "/../value", "bad\0key"):
            with pytest.raises(ValueError):
                tree[key] = np.arange(2)
        with pytest.raises(TypeError):
            tree[123] = np.arange(2)
        with pytest.raises(TypeError):
            tree["/object"] = object()
        with pytest.raises(KeyError):
            del tree["/absent"]


@pytest.mark.parametrize("suffix", ["b2d", "b2z"])
def test_readonly_and_mmap(tmp_path, suffix):
    path = tmp_path / f"readonly.{suffix}"
    with TreeStore(path, mode="w", threshold=100) as tree:
        tree["/embedded"] = np.arange(3)
        tree["/external"] = np.arange(32)
    with TreeStore(path, mode="r", mmap_mode="r") as tree:
        np.testing.assert_array_equal(tree["/embedded"][:], np.arange(3))
        np.testing.assert_array_equal(tree["/external"][11:15], np.arange(11, 15))
        with pytest.raises(ValueError):
            tree["/new"] = np.arange(3)
        with pytest.raises(ValueError):
            del tree["/external"]
        value = tree["/external"]
        with pytest.raises(ValueError):
            value[:] = np.ones(32)


def test_context_exception_and_idempotent_close(tmp_path):
    path = tmp_path / "exception.b2z"
    tree = TreeStore(path, mode="w")

    def use_tree():
        with tree:
            tree["/value"] = np.arange(3)
            raise RuntimeError("body")

    with pytest.raises(RuntimeError, match="body"):
        use_tree()
    tree.close()
    with pytest.raises(ValueError, match="closed"):
        tree["/value"]
    with TreeStore(path, mode="r") as reopened:
        np.testing.assert_array_equal(reopened["/value"][:], np.arange(3))


@pytest.mark.parametrize(("source_suffix", "destination_suffix"), [("b2d", "b2z"), ("b2z", "b2d")])
def test_export_readonly_store(tmp_path, source_suffix, destination_suffix):
    source = tmp_path / f"source.{source_suffix}"
    destination = tmp_path / f"destination.{destination_suffix}"
    with TreeStore(source, mode="w", threshold=100) as tree:
        tree["/group/small"] = np.arange(3)
        tree["/large"] = np.arange(50)
    with TreeStore(source, mode="r") as tree:
        result = tree.to_b2z(destination) if destination_suffix == "b2z" else tree.to_b2d(destination)
        assert result == str(destination.resolve())
    with TreeStore(destination, mode="r") as tree:
        np.testing.assert_array_equal(tree["/group/small"][:], np.arange(3))
        np.testing.assert_array_equal(tree["/large"][:], np.arange(50))


@pytest.mark.parametrize("suffix", ["b2d", "b2z"])
def test_export_memory_and_view(tmp_path, suffix):
    destination = tmp_path / f"memory.{suffix}"
    subtree_destination = tmp_path / f"view.{suffix}"
    with TreeStore() as tree:
        tree["/group/value"] = np.arange(4)
        tree["/outside"] = np.arange(2)
        view = tree.get_subtree("/group")
        if suffix == "b2z":
            tree.to_b2z(filename=destination)
            view.to_b2z(filename=subtree_destination)
        else:
            tree.to_b2d(destination)
            view.to_b2d(subtree_destination)
    with TreeStore(destination, mode="r") as tree:
        assert "/outside" in tree
    with TreeStore(subtree_destination, mode="r") as tree:
        assert set(tree) == {"/value"}
        np.testing.assert_array_equal(tree["/value"][:], np.arange(4))


@pytest.mark.parametrize("suffix", ["b2d", "b2z"])
def test_view_export_cannot_overwrite_owner(tmp_path, suffix):
    path = tmp_path / f"source.{suffix}"
    with TreeStore(path, mode="w") as tree:
        tree["/group/value"] = np.arange(3)
        tree["/outside"] = np.arange(4)
        view = tree.get_subtree("/group")
        export = view.to_b2z if suffix == "b2z" else view.to_b2d
        destination = {"filename": path} if suffix == "b2z" else {"dirname": path}
        with pytest.raises(ValueError, match="source"):
            export(overwrite=True, **destination)
    with TreeStore(path, mode="r") as tree:
        assert "/outside" in tree


@pytest.mark.parametrize("suffix", ["b2d", "b2z"])
def test_export_overwrite_and_validation(tmp_path, suffix):
    destination = tmp_path / f"destination.{suffix}"
    with TreeStore() as tree:
        tree["/value"] = np.arange(3)
        export = tree.to_b2z if suffix == "b2z" else tree.to_b2d
        export(destination)
        with pytest.raises(FileExistsError):
            export(destination)
        tree["/value"] = np.arange(4)
        if suffix == "b2z":
            export(filename=destination, overwrite=True)
        else:
            export(destination, overwrite=True)
        with pytest.raises(ValueError):
            export(tmp_path / "wrong.extension")
    with TreeStore(destination, mode="r") as tree:
        np.testing.assert_array_equal(tree["/value"][:], np.arange(4))


@pytest.mark.parametrize("suffix", ["b2d", "b2z"])
def test_export_same_owner_format_raises(tmp_path, suffix):
    path = tmp_path / f"store.{suffix}"
    with TreeStore(path, mode="w") as tree:
        tree["/value"] = np.arange(3)
    with TreeStore(path, mode="r") as tree:
        export = tree.to_b2z if suffix == "b2z" else tree.to_b2d
        with pytest.raises(ValueError):
            export(tmp_path / f"another.{suffix}")


def test_directory_close_does_not_create_zip(tmp_path):
    path = tmp_path / "directory.b2d"
    with TreeStore(path, mode="w") as tree:
        tree["/value"] = np.arange(3)
    assert path.is_dir()
    assert not path.with_suffix(".b2z").exists()
    with TreeStore(path, mode="r") as tree:
        np.testing.assert_array_equal(tree["/value"][:], np.arange(3))


def test_double_open_append_does_not_corrupt_zip(tmp_path):
    path = tmp_path / "double.b2z"
    with TreeStore(path, mode="w") as tree:
        tree["/array"] = np.arange(20)
    first = TreeStore(path, mode="a")
    np.testing.assert_array_equal(first["/array"][:], np.arange(20))
    del first
    gc.collect()
    with TreeStore(path, mode="a") as tree:
        np.testing.assert_array_equal(tree["/array"][:], np.arange(20))


def test_info_and_walk_include_embedded_groups(tmp_path):
    path = tmp_path / "info.b2z"
    with TreeStore(path, mode="w", threshold=10000) as tree:
        assert dict(tree.info_items)["entries"] == 0
        tree["/group/a"] = np.arange(3)
        tree["/other&b"] = np.arange(2)
        assert dict(tree.info_items)["type"] == "TreeStore"
        assert dict(tree.info_items)["entries"] == 2
        assert "other&b" in str(tree.info)
        assert list(tree.walk()) == [("/", ["group"], ["other&b"]), ("/group", [], ["a"])]
        assert list(tree.walk(topdown=False))[-1][0] == "/"


@pytest.mark.parametrize("mode", ["w", "r", "a"])
def test_extensionless_path_is_rejected(tmp_path, mode):
    # The C backend selects the store from the urlpath suffix, so the suffix is a
    # requirement rather than a gap. Reject it before touching the filesystem.
    path = tmp_path / "extensionless"
    with pytest.raises(ValueError, match=r"must end in '\.b2d' or '\.b2z'"):
        TreeStore(path, mode=mode)
    assert not path.exists()


@pytest.mark.parametrize("suffix", ["b2d", "b2z"])
def test_member_window(tmp_path, suffix):
    path = tmp_path / f"window.{suffix}"
    with TreeStore(path, mode="w", threshold=0) as tree:
        tree["/group/value"] = np.arange(10)
    with TreeStore(path, mode="r") as tree:
        assert tree.member_window("/missing") is None
        assert tree.member_window("/group") is None
        window = tree.member_window("/group/value")
        if suffix == "b2d":
            assert window is None
        else:
            offset, length = window
            frame = path.read_bytes()[offset : offset + length]
            np.testing.assert_array_equal(blosc2.from_cframe(frame)[:], np.arange(10))


def repack(source, destination, compressed):
    with zipfile.ZipFile(source) as source_zip, zipfile.ZipFile(destination, "w") as destination_zip:
        for info in source_zip.infolist():
            method = zipfile.ZIP_DEFLATED if info.filename in compressed else zipfile.ZIP_STORED
            destination_zip.writestr(info.filename, source_zip.read(info.filename), compress_type=method)


def test_deflated_member_is_not_exposed_as_a_frame(tmp_path):
    source = tmp_path / "source.b2z"
    destination = tmp_path / "mixed.b2z"
    with TreeStore(source, mode="w") as tree:
        tree["/a"] = np.arange(1000)
        tree["/b"] = np.arange(1000)
    repack(source, destination, {"a.b2nd"})
    with TreeStore(destination, mode="r") as tree:
        assert "/a" not in tree
        assert "/b" in tree
        np.testing.assert_array_equal(tree["/b"][:], np.arange(1000))


@pytest.mark.parametrize(("mode", "mmap_mode"), [("r", None), ("r", "r"), ("a", None)])
def test_deflated_store_reports_compression(tmp_path, mode, mmap_mode):
    source = tmp_path / "source.b2z"
    destination = tmp_path / "deflated.b2z"
    with TreeStore(source, mode="w") as tree:
        tree["/value"] = np.arange(1000)
    repack(source, destination, {"embed.b2e", "value.b2nd"})
    with pytest.raises(ValueError, match=r"compressed embed\.b2e"):
        TreeStore(destination, mode=mode, mmap_mode=mmap_mode)


@pytest.mark.parametrize(
    ("kind", "error"), [("missing", OSError), ("invalid_zip", OSError), ("missing_embed", RuntimeError)]
)
def test_open_error_is_not_misreported_as_compression(tmp_path, kind, error):
    path = tmp_path / "broken.b2z"
    if kind == "invalid_zip":
        path.write_bytes(b"not a ZIP archive")
    elif kind == "missing_embed":
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("other", b"data", compress_type=zipfile.ZIP_DEFLATED)
    with pytest.raises(error, match="Could not open TreeStore"):
        TreeStore(path, mode="r")


@pytest.mark.heavy
@pytest.mark.skipif(sys.platform == "win32", reason="an in-use target cannot be replaced on Windows")
@pytest.mark.skipif(blosc2.IS_WASM, reason="wasm32 does not support subprocesses")
def test_to_b2z_atomic_replace(tmp_path):
    source = tmp_path / "source.b2d"
    destination = tmp_path / "shared.b2z"
    with TreeStore(source, mode="w") as tree:
        tree["/value"] = np.arange(1000)
    with TreeStore(source, mode="r") as tree:
        tree.to_b2z(destination)
        script = """
import sys
import time
import numpy as np
from blosc2.tree_store_ import TreeStore
path, deadline = sys.argv[1], float(sys.argv[2])
reads = 0
while time.time() < deadline:
    with TreeStore(path, mode="r") as tree:
        np.testing.assert_array_equal(tree["/value"][:], np.arange(1000))
    reads += 1
print(reads)
"""
        deadline = time.time() + 2.5
        script = "import sys\nsys.path[:0] = " + repr(sys.path) + "\n" + script
        reader = subprocess.Popen(
            [sys.executable, "-S", "-c", script, str(destination), str(deadline)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        writes = 0
        try:
            while time.time() < deadline:
                tree.to_b2z(filename=destination, overwrite=True)
                writes += 1
            output, error = reader.communicate(timeout=60)
        finally:
            if reader.poll() is None:
                reader.kill()
                reader.communicate()
        assert reader.returncode == 0, error
        assert int(output) > 0
        assert writes > 0
        assert not list(tmp_path.glob(".tmp-tree-*"))
