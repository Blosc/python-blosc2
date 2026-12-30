########################################################################
# Copyright (c) 2026-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
########################################################################

import numpy as np
import pytest

import blosc2
from blosc2.store_links import REMOTE_STORE_LEAF
from blosc2.tree_store import TreeStorePython
from blosc2.tree_store_ import TreeStore

fsspec = pytest.importorskip("fsspec")


@pytest.fixture
def remote_source(tmp_path):
    path = tmp_path / "source.b2z"
    with blosc2.TreeStore(path, mode="w", threshold=0) as source:
        source["/group/data"] = np.arange(6)
        source.get_subtree("/group").attrs["units"] = "m"
    url = f"memory://{tmp_path.name}/source.b2z"
    fsspec.filesystem("memory").pipe_file(url, path.read_bytes())
    return {
        "kind": "b2z",
        "version": 1,
        "urlpath": url,
        "dataset": "group",
        "assume_immutable": True,
    }


@pytest.mark.parametrize("writer", [TreeStore, TreeStorePython])
@pytest.mark.parametrize("suffix", ["b2d", "b2z"])
def test_link_roundtrip_between_backends(tmp_path, remote_source, writer, suffix):
    path = tmp_path / f"catalog.{suffix}"
    with blosc2.RemoteStore._from_reference(remote_source) as linked:
        with writer(path, mode="w", threshold=0) as tree:
            tree.get_subtree("/catalog")["weather"] = linked
            tree["/local"] = np.arange(2)
    if suffix == "b2d":
        assert not (path / "catalog").exists()  # No external descriptor, even at threshold=0.
    for reader in (TreeStore, TreeStorePython):
        with reader(path, mode="r") as tree:
            assert set(tree) == {"/catalog", "/catalog/weather", "/local"}
            assert tree.get_children("/catalog") == ["/catalog/weather"]
            assert tree.get_children("/catalog/weather") == []
            with tree["/catalog"]["weather"] as linked:
                assert linked._owner is None
                assert linked.source["dataset"] == "group"
                np.testing.assert_array_equal(linked["data"][:], np.arange(6))
            with tree.open_remote("/catalog/weather", storage_options={"marker": "runtime"}) as linked:
                assert linked._deferred_runtime["storage_options"] == {"marker": "runtime"}


def test_links_are_lazy_and_runtime_options_are_not_persisted(tmp_path, monkeypatch, remote_source):
    from blosc2.remote_store import RemoteDiscovery

    def no_network(*args, **kwargs):
        pytest.fail("A descriptor operation must not discover the remote source")

    monkeypatch.setattr(RemoteDiscovery, "__init__", no_network)
    path = tmp_path / "lazy.b2z"
    with blosc2.RemoteStore._from_reference(
        remote_source, storage_options={"secret": "not-persisted"}, cache_dir=tmp_path / "private"
    ) as linked:
        with TreeStore(path, mode="w") as tree:
            tree["/nested/link"] = linked
            assert linked._owner is None
            assert len(tree) == 1
            assert set(tree) == {"/nested", "/nested/link"}
            assert list(tree.walk()) == [("/", ["nested"], []), ("/nested", [], ["link"])]
            assert list(tree.walk("/nested/link")) == []
            with next(tree["/nested"].values()) as restored:
                assert restored._owner is None
    with TreeStore(path, mode="r") as tree:
        with tree["/nested/link"] as restored:
            assert restored._owner is None
            assert restored._deferred_runtime == {}
            assert "secret" not in repr(restored._deferred_reference)
        with tree.open_remote(
            "/nested/link", cache_policy=blosc2.CachePolicy.NONE, max_cache_bytes=0
        ) as restored:
            assert restored._deferred_runtime["cache_policy"] is blosc2.CachePolicy.NONE
        with pytest.raises(ValueError, match="read-only"):
            del tree["/nested/link"]


def test_link_boundaries_deletion_and_live_views(tmp_path, remote_source):
    path = tmp_path / "boundaries.b2d"
    with TreeStore(path, mode="w") as tree:
        early = tree.get_subtree("/group/link")
        early_attrs = early.attrs
        with blosc2.RemoteStore._from_reference(remote_source) as linked:
            tree["/group/link"] = linked
            for key in ("/group/link", "/group/link/child"):
                with pytest.raises(ValueError, match="link"):
                    tree[key] = np.arange(2)
                with pytest.raises(ValueError):
                    tree[key] = linked
            with pytest.raises(ValueError):
                tree["/"] = linked
        assert "/group/link" in tree
        assert "/group/link/child" not in tree
        assert tree.member_window("/group/link") is None
        with pytest.raises(KeyError):
            tree["/group/link/child"]
        with pytest.raises(ValueError, match="link"):
            tree.get_subtree("/group/link")
        with pytest.raises(ValueError, match="link"):
            early["/child"] = np.arange(2)
        with pytest.raises(ValueError, match="link"):
            _ = early.attrs
        with pytest.raises(ValueError, match="link"):
            early_attrs["units"] = "m"
        with pytest.raises(ValueError, match="link"):
            del tree["/group/link/child"]
        with pytest.raises(ValueError, match="reserved"):
            tree[f"/group/link/{REMOTE_STORE_LEAF}"]
        tree["/group/local"] = np.arange(3)
        del tree["/group/link"]
        assert len(tree) == 1
        early["/replacement"] = np.arange(4)
        del tree["/group"]
        assert len(tree) == 0
    with TreeStore(path, mode="r") as tree:
        assert "/group/link" not in tree
    with blosc2.RemoteStore._from_reference(remote_source) as linked:
        np.testing.assert_array_equal(linked["data"][:], np.arange(6))


def test_links_reject_structural_and_leaf_conflicts(tmp_path, remote_source):
    with TreeStore(tmp_path / "conflicts.b2z", mode="w") as tree:
        tree["/leaf"] = np.arange(2)
        tree["/group/child"] = np.arange(2)
        tree.get_subtree("/metadata").attrs["units"] = "m"
        with blosc2.RemoteStore._from_reference(remote_source) as linked:
            for key in ("/leaf", "/leaf/child", "/group", "/metadata"):
                with pytest.raises(ValueError):
                    tree[key] = linked
                assert tree.threshold == 0
        assert tree["/leaf"][:].tolist() == [0, 1]


def test_invalid_descriptor_does_not_change_tree_or_threshold(tmp_path, remote_source):
    with TreeStore(tmp_path / "invalid.b2z", mode="w", threshold=None) as tree:
        with blosc2.RemoteStore._from_reference(remote_source) as linked:
            linked._deferred_reference["urlpath"] = "https://user:secret@example.invalid/store.b2z"
            with pytest.raises(ValueError):
                tree["/bad"] = linked
        assert tree.threshold is None
        assert "/bad" not in tree
        assert len(tree) == 0


def test_closed_remote_handle_cannot_be_stored(tmp_path, remote_source):
    linked = blosc2.RemoteStore._from_reference(remote_source)
    linked.close()
    with TreeStore(tmp_path / "closed.b2z", mode="w") as tree:
        with pytest.raises(RuntimeError, match="closed"):
            tree["/link"] = linked
        assert len(tree) == 0


def test_links_survive_buffers_and_subtree_export(tmp_path, remote_source):
    with TreeStore() as tree:
        with blosc2.RemoteStore._from_reference(remote_source) as linked:
            tree["/catalog/link"] = linked
        tree["/outside"] = np.arange(2)
        blob = tree.to_buffer()
        tree.get_subtree("/catalog").to_b2z(tmp_path / "subtree.b2z")
        tree.get_subtree("/catalog").to_b2d(tmp_path / "subtree.b2d")
    assert not list((tmp_path / "subtree.b2d").rglob("*" + REMOTE_STORE_LEAF + "*"))
    for restored in (TreeStore.from_buffer(blob), TreeStore(tmp_path / "subtree.b2z", mode="r")):
        with restored:
            key = "/catalog/link" if "/catalog" in restored else "/link"
            with restored[key] as linked:
                np.testing.assert_array_equal(linked["data"][:], np.arange(6))


def test_remote_discovery_and_materialization(tmp_path, remote_source):
    path = tmp_path / "host.b2z"
    with TreeStore(path, mode="w") as tree:
        tree.attrs["title"] = "catalog"
        tree.get_subtree("/nested").attrs["description"] = "local group"
        tree["/local"] = np.arange(3)
        with blosc2.RemoteStore._from_reference(remote_source) as linked:
            tree["/nested/link"] = linked
    url = f"memory://{tmp_path.name}/host.b2z"
    fsspec.filesystem("memory").pipe_file(url, path.read_bytes())
    with blosc2.RemoteStore(url) as outer:
        assert outer.kind("nested/link") == "remote_store"
        with outer["nested/link/data"] as array:
            np.testing.assert_array_equal(array[:], np.arange(6))
    with TreeStore(path, mode="r") as tree:
        destination = tree.materialize(tmp_path / "materialized.b2d")
        tree["/nested"].materialize(tmp_path / "subtree-materialized.b2z")
    with blosc2.open(destination) as tree:
        assert tree.attrs["title"] == "catalog"
        assert tree["/nested"].attrs["description"] == "local group"
        assert tree["/nested/link"].attrs["units"] == "m"
        np.testing.assert_array_equal(tree["/nested/link/data"][:], np.arange(6))
    with blosc2.open(tmp_path / "subtree-materialized.b2z") as tree:
        np.testing.assert_array_equal(tree["/link/data"][:], np.arange(6))


def test_materialization_cycle_preserves_destination(tmp_path):
    fs = fsspec.filesystem("memory")
    url = f"memory://{tmp_path.name}/cycle.b2z"
    descriptor = {"kind": "b2z", "version": 1, "urlpath": url, "dataset": ""}
    host = tmp_path / "cycle.b2z"
    with TreeStore(host, mode="w") as tree:
        with blosc2.RemoteStore._from_reference(descriptor) as linked:
            tree["/self"] = linked
    fs.pipe_file(url, host.read_bytes())
    destination = tmp_path / "existing.b2z"
    destination.write_bytes(b"keep this")
    with TreeStore(host, mode="r") as tree:
        with pytest.raises(ValueError, match="cycle"):
            tree.materialize(destination, overwrite=True)
    assert destination.read_bytes() == b"keep this"


def test_legacy_registry_links_still_resolve(tmp_path, remote_source):
    path = tmp_path / "legacy.b2z"
    with TreeStorePython(path, mode="w") as tree:
        tree._register_object(
            "/legacy", kind="remote_store", version=1, layout="reference", source=remote_source, strict=True
        )
    with blosc2.open(path, _c_api=False) as tree:
        with tree["/legacy"] as linked:
            np.testing.assert_array_equal(linked["data"][:], np.arange(6))
