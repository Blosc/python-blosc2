"""Public remote discovery, shared readers and dependent handle lifetime."""

import dataclasses
import gc
import json
import sys
import weakref
from types import SimpleNamespace

import numpy as np
import pytest

import blosc2

fsspec = pytest.importorskip("fsspec")


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("native_writer", [False, True])
@pytest.mark.usefixtures("b2z_range_reads")
def test_flat_dictstore_external_keys_are_decoded(tmp_path, cached, native_writer):
    from blosc2.dict_store import DictStore

    path = tmp_path / "dict.b2z"
    keys = ["/region/Case-value", "/region/Case/value", "/region/literal%41", "/region/case-value"]
    with DictStore(path, mode="w", threshold=0, _c_api=native_writer) as store:
        for i, key in enumerate(keys):
            store[key] = np.arange(3) + i
    url = f"memory://{tmp_path.name}-dict.b2z"
    fsspec.filesystem("memory").pipe(url, path.read_bytes())
    cache = tmp_path / "cache" if cached else None
    for _ in range(2):
        with blosc2.RemoteStore(url, dataset="region", cache_dir=cache) as store:
            for i, key in enumerate(keys):
                np.testing.assert_array_equal(store[key.removeprefix("/region/")][:], np.arange(3) + i)


@pytest.mark.parametrize("threshold", [0, 1024])
@pytest.mark.parametrize("native_writer", [False, True])
@pytest.mark.usefixtures("b2z_range_reads")
def test_tree_metadata_and_external_arrays_from_both_backends(
    tmp_path, threshold, native_writer, monkeypatch
):
    from blosc2.b2z_source import B2ZNDSource
    from blosc2.tree_store import TreeStorePython
    from blosc2.tree_store_ import TreeStore

    writer = TreeStore if native_writer else TreeStorePython
    path = tmp_path / "tree.b2z"
    data = np.arange(600, dtype=np.int32).reshape(30, 20)
    with writer(path, mode="w", threshold=threshold) as store:
        store.attrs["title"] = "root"
        store.get_subtree("/group").attrs["title"] = "group"
        store.get_subtree("/group/empty").attrs["empty"] = True
        store["/group/Case-value"] = blosc2.asarray(data, chunks=(10, 10), blocks=(5, 5))
        store["/group/literal%41"] = data + 1
        store["/small"] = np.arange(1)
    url = f"memory://{tmp_path.name}-tree.b2z"
    fsspec.filesystem("memory").pipe(url, path.read_bytes())

    def no_leaf_reads(*args, **kwargs):
        pytest.fail("Discovery must not construct an array reader")

    with monkeypatch.context() as patch:
        patch.setattr(B2ZNDSource, "__init__", no_leaf_reads)
        with blosc2.RemoteStore(url) as store:
            assert store.get_info("group/Case-value").kind == "ndarray"
            assert store.get_info("group/empty").attrs == {"empty": True}
    for _ in range(2):
        with blosc2.RemoteStore(url, cache_dir=tmp_path / "cache") as store:
            assert store.attrs == {"title": "root"}
            assert store.get_info("group").attrs == {"title": "group"}
            assert store.get_info("group/empty").attrs == {"empty": True}
            np.testing.assert_array_equal(store["group/Case-value"][:], data)
            np.testing.assert_array_equal(store["group/literal%41"][:], data + 1)
            if threshold:
                assert store.get_info("small").kind == "unsupported"
                with pytest.raises(NotImplementedError, match="Embedded"):
                    store["small"]
            else:
                np.testing.assert_array_equal(store["small"][:], np.arange(1))


def test_native_dict_attributes_are_available_remotely(tmp_path):
    from blosc2.dict_store import DictStoreC

    path = tmp_path / "dict.b2z"
    with DictStoreC(path, mode="w", threshold=0) as store:
        store.attrs["title"] = "dictionary"
        store.attrs["options"] = {"empty": b"", "shape": (2, 3)}
        store["/data"] = np.arange(3)
    url = f"memory://{tmp_path.name}-attrs.b2z"
    fsspec.filesystem("memory").pipe(url, path.read_bytes())
    with blosc2.RemoteStore(url) as store:
        assert store.attrs == {"title": "dictionary", "options": {"empty": b"", "shape": (2, 3)}}
        np.testing.assert_array_equal(store["data"][:], np.arange(3))


@pytest.mark.parametrize("backend", ["dict", "tree-external", "tree-embedded"])
def test_native_remote_attributes_enforce_safe_deserialization(tmp_path, monkeypatch, backend):
    from blosc2.dict_store import DictStoreC
    from blosc2.tree_store_ import TreeStore

    def no_remote_calls(*args, **kwargs):
        pytest.fail("Reading attributes must not open a referenced remote object")

    monkeypatch.setattr(blosc2.c2array, "info", no_remote_calls)
    remote = blosc2.C2Array(
        "array.b2nd", urlbase="https://example.invalid/", _meta={"schunk": {"cparams": {}}}
    )
    path = tmp_path / "unsafe-attrs.b2z"
    writer = DictStoreC if backend == "dict" else TreeStore
    with writer(path, mode="w", threshold=1024 if backend == "tree-embedded" else 0) as store:
        store.attrs["remote"] = remote
    url = f"memory://{tmp_path.name}-unsafe.b2z"
    fsspec.filesystem("memory").pipe(url, path.read_bytes())
    with pytest.raises(blosc2.UnsafeDeserializationError):
        blosc2.RemoteStore(url)


def test_parquet_table_root_uses_store_owner(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    path = tmp_path / "data.parquet"
    pq.write_table(pa.table({"value": [1, 2, 3, 4]}), path, row_group_size=2)
    with blosc2.RemoteStore(path, allow_table_root=True, _allow_local_source=True) as store:
        assert store.kind("") == "ctable"
        with store[""] as table:
            assert table._storage._owner is store._owner
            np.testing.assert_array_equal(table["value"][:], [1, 2, 3, 4])


def test_parquet_shared_cache_export_and_refresh(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    path = tmp_path / "data.parquet"
    pq.write_table(pa.table({"value": [1, 2, 3, 4]}), path, row_group_size=2)
    url = "memory:///store-root.parquet"
    fs = fsspec.filesystem("memory")
    fs.pipe("/store-root.parquet", path.read_bytes())
    cache = tmp_path / "cache"
    archive = tmp_path / "warm.b2z"

    def read(store):
        with store[""] as table:
            return table["value"][3]

    with blosc2.RemoteStore.with_sparse_cache(url, cache) as store:
        table = store[""]
        assert table._storage._owner is store._owner
        assert store.read_cached_table(read) == (False, None)
        assert table["value"][3] == 4
        assert store.read_cached_table(read) == (True, 4)
        source = store._owner.disk.source
        store.save(archive)
        table.close()

    with blosc2.open(archive, deserialize="full") as table:
        before = table.traffic.requests
        assert table["value"][3] == 4
        assert table.traffic.requests == before

    with blosc2.RemoteStore.with_sparse_cache(url, cache) as store:
        before = store.traffic.requests
        with store[""] as table:
            assert table["value"][3] == 4
        assert store.traffic.requests == before

    removed, remaining = blosc2.RemoteStore.trim_sparse_cache(cache, source, 0)
    assert removed
    assert remaining == 0

    with blosc2.RemoteStore.with_sparse_cache(url, cache) as store:
        assert store.read_cached_table(read) == (False, None)
        old = store[""]
        pq.write_table(pa.table({"value": [5, 6, 7, 8]}), path, row_group_size=2)
        fs.pipe("/store-root.parquet", path.read_bytes())
        store.refresh()
        with pytest.raises(RuntimeError, match="stale"):
            old["value"][3]
        old.close()
        with store[""] as table:
            assert table["value"][3] == 8


def test_parquet_standalone_refresh_replaces_cache(tmp_path, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    path = tmp_path / "refresh.parquet"
    pq.write_table(pa.table({"value": [1, 2]}), path)
    with blosc2.RemoteCTable(path, cache_dir=tmp_path / "cache") as table:
        old = table["value"]
        assert old[0] == 1
        pq.write_table(pa.table({"value": [3, 4]}), path)
        table.refresh()
        with pytest.raises(RuntimeError, match=r"stale|closed"):
            old[0]
        assert table["value"][0] == 3
        import blosc2.remote_parquet as parquet

        def fail(*args):
            raise OSError("discovery failed")

        with monkeypatch.context() as patch:
            patch.setattr(parquet, "discover_parquet", fail)
            with pytest.raises(OSError, match="discovery failed"):
                table.refresh()
        assert table["value"][0] == 3


@dataclasses.dataclass
class NestedIndexedRow:
    value: int = blosc2.field(blosc2.int64(), chunks=(64,), blocks=(16,))


def test_shared_memory_lru_and_revisit(hierarchy):
    url, data = hierarchy
    with blosc2.RemoteStore(url) as store:
        assert store.max_cache_bytes == 256 * 1024**2
        a, b = store["group/a"], store["group/b"]
        # Start cold even when B2Z opening prefetched these small arrays.
        a.trim_cache(0)
        b.trim_cache(0)
        first = np.s_[:10, :10]
        second = np.s_[10:20, :10]
        for array, offset in ((a, 0), (b, 1), (a, 0)):
            np.testing.assert_array_equal(array[first], data[first] + offset)
        assert store.cache_bytes == a.cache_bytes + b.cache_bytes
        a.close()
        with store["group"] as group, group["a"] as alias:
            before = store.traffic.nbytes
            np.testing.assert_array_equal(alias[first], data[first])
            assert store.traffic.nbytes == before
            # Calibrate the limit from actual compressed payloads, then force
            # eviction of B's chunk after touching A's chunk.
            coordinator = store._owner.cache_coordinator
            coordinator.max_cache_bytes = store.cache_bytes
            np.testing.assert_array_equal(alias[second], data[second])
            assert store.cache_bytes <= coordinator.max_cache_bytes
            assert not b.cache_contains(first)
            assert alias.cache_contains(second)
            assert store.cache_bytes == alias.cache_bytes + b.cache_bytes
        b.close()


def test_shared_memory_partial_and_failed_publication(hierarchy, monkeypatch):
    url, data = hierarchy
    with blosc2.RemoteStore(url, max_cache_bytes=1) as store, store["group/a"] as a:
        proxy = a._proxy
        # Fail after publishing a native chunk. The operation's finally block
        # must still enforce the store budget before propagating the failure.
        original = proxy._store_chunk

        def fail(*args, **kwargs):
            original(*args, **kwargs)
            raise OSError("publication failed")

        with monkeypatch.context() as patch:
            patch.setattr(proxy, "_store_chunk", fail)
            with pytest.raises(OSError, match="publication failed"):
                a.get_chunk(0)
        assert store.cache_bytes == 0
        np.testing.assert_array_equal(a[:2, :2], data[:2, :2])
        assert store.cache_bytes == 0

    with blosc2.RemoteStore(url) as store, store["group/a"] as a:
        for item in (np.s_[:2, :2], np.s_[:5, :5], np.s_[:10, :10]):
            np.testing.assert_array_equal(a[item], data[item])
            proxy = a._proxy
            expected = sum(proxy._cache_sizes.values()) + sum(
                len(payload) for blocks in proxy._hot_payloads.values() for payload in blocks.values()
            )
            assert store.cache_bytes == a.cache_bytes == expected
        a.trim_cache(0)
        assert store.cache_bytes == 0


def test_shared_memory_failed_eviction_keeps_charge(hierarchy, monkeypatch):
    url, data = hierarchy
    with blosc2.RemoteStore(url) as store, store["group/a"] as a:
        np.testing.assert_array_equal(a[:10, :10], data[:10, :10])
        before = store.cache_bytes
        schunk = a._proxy.schunk
        original = type(schunk).update_special

        def fail(self, *args, **kwargs):
            if self is schunk:
                raise OSError("eviction failed")
            return original(self, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(type(schunk), "update_special", fail)
            with pytest.raises(OSError, match="eviction failed"):
                a.trim_cache(0)
        assert store.cache_bytes == before
        a.trim_cache(0)
        assert store.cache_bytes == 0


def test_shared_memory_oversized_and_concurrent(hierarchy):
    from concurrent.futures import ThreadPoolExecutor

    url, data = hierarchy
    with blosc2.RemoteStore(url, max_cache_bytes=1) as store:
        a, b = store["group/a"], store["group/b"]
        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(lambda array: array[:], (a, b)))
        np.testing.assert_array_equal(results[0], data)
        np.testing.assert_array_equal(results[1], data + 1)
        assert store.cache_bytes == a.cache_bytes == b.cache_bytes == 0
        a.close()
        b.close()


@pytest.mark.parametrize("limit", [None, True, 0, -1, 1.5])
def test_store_rejects_invalid_memory_limit(limit):
    with pytest.raises((ValueError, TypeError), match="positive integer"):
        blosc2.RemoteStore("memory://missing.b2z", max_cache_bytes=limit)


def test_store_none_rejects_limit():
    with pytest.raises(ValueError, match="not applicable"):
        blosc2.RemoteStore(
            "memory://missing.b2z", cache_policy=blosc2.CachePolicy.NONE, max_cache_bytes=None
        )


def test_b2z_disk_cache_trusts_snapshot_until_refresh(tmp_path, monkeypatch):
    path = tmp_path / "source.b2z"
    url = f"memory://{tmp_path.name}/source.b2z"
    fs = fsspec.filesystem("memory")
    cache = tmp_path / "cache"
    for value in (1, 2):
        with blosc2.TreeStore(path, mode="w", threshold=0) as tree:
            tree["a"] = blosc2.asarray(np.full(10, value, dtype="i4"))
        fs.pipe(url, path.read_bytes())
        if value == 1:
            with blosc2.RemoteStore(url, cache_dir=cache) as store, store["a"] as array:
                np.testing.assert_array_equal(array[:], 1)

    def forbidden(*args, **kwargs):
        pytest.fail("Immutable reopening must not contact the remote source")

    with monkeypatch.context() as patch:
        patch.setattr(type(fs), "info", forbidden)
        patch.setattr(type(fs), "cat_file", forbidden)
        with blosc2.RemoteStore(url, cache_dir=cache) as store, store["a"] as array:
            np.testing.assert_array_equal(array[:], 1)

    with blosc2.RemoteStore(url, cache_dir=cache) as store:
        store.refresh()
        with store["a"] as array:
            np.testing.assert_array_equal(array[:], 2)


def test_disk_reopen_all_leaves_and_refresh(hierarchy, tmp_path, monkeypatch):
    url, data = hierarchy
    parent = tmp_path / "cache"
    with blosc2.RemoteStore(url, cache_dir=parent) as store:
        assert store.cache_policy is blosc2.CachePolicy.DISK
        with store["group/a"] as a, store["group/b"] as b:
            np.testing.assert_array_equal(a[:10, :10], data[:10, :10])
            np.testing.assert_array_equal(b[:10, :10], data[:10, :10] + 1)
        retained = store.cache_bytes
        assert retained > 0
        assert store.metadata_bytes > 0
        with pytest.raises(RuntimeError, match="already owned"):
            blosc2.RemoteStore(url, cache_dir=parent)
    with monkeypatch.context() as patch:

        def forbidden(*args, **kwargs):
            raise AssertionError("reopen fetched remote bytes")

        patch.setattr(type(fsspec.filesystem("memory")), "cat_file", forbidden)
        patch.setattr(type(fsspec.filesystem("memory")), "info", forbidden)
        reopened = blosc2.RemoteStore(url, cache_dir=parent)
        reopened.close()
    with blosc2.RemoteStore(url, cache_dir=parent) as store:
        # Partial B2Z blocks may have in-memory duplicates in the first session.
        assert 0 < store.cache_bytes <= retained
        assert len(store._owner.caches) == 2
        with store["group/a"] as a:
            before = store.traffic.nbytes
            np.testing.assert_array_equal(a[:10, :10], data[:10, :10])
            assert store.traffic.nbytes == before
        group = store["group"]
        a = group["a"]
        store.refresh()
        assert store.cache_bytes == 0
        b2d_dirs = list(parent.glob("**/*.b2d"))
        assert len(b2d_dirs) == 1
        assert b2d_dirs[0].name == f"{store._owner.generation}.b2d"
        with pytest.raises(RuntimeError, match="stale"):
            a[:1]
        with pytest.raises(RuntimeError, match="stale"):
            group.keys()
        a.close()
        group.close()
        with store["group/a"] as a:
            np.testing.assert_array_equal(a[:], data)
    with blosc2.RemoteStore(url, cache_dir=parent, max_cache_bytes=1) as store:
        assert store.cache_bytes == 0


def test_disk_cache_partitions_storage_options(hierarchy, tmp_path):
    url, data = hierarchy
    cache = tmp_path / "cache"

    for endpoint in ("one", "two"):
        with blosc2.RemoteStore(url, cache_dir=cache, storage_options={"endpoint": endpoint}) as store:
            with store["group/a"] as a:
                np.testing.assert_array_equal(a[:2, :2], data[:2, :2])

    # Different backends must not share a manifest or its leaf payloads.
    assert (
        len(
            [
                path
                for path in cache.iterdir()
                if path.is_dir() and path.name not in {"hdf5-sources", "b2z-sources"}
            ]
        )
        == 2
    )


def test_artifact_keeps_storage_options_identity(hierarchy, tmp_path):
    url, data = hierarchy
    artifact = tmp_path / "warm.b2z"
    with blosc2.RemoteStore(url, storage_options={"endpoint": "one"}) as store:
        with store["group/a"] as a:
            np.testing.assert_array_equal(a[:2, :2], data[:2, :2])
        store.save(artifact)

    # The access-configuration fingerprint is recorded, not required: a warm
    # artifact stays portable and reopens without live credentials.
    with blosc2.open(artifact, deserialize="full") as restored:
        with restored["group/a"] as a:
            np.testing.assert_array_equal(a[:2, :2], data[:2, :2])


def test_mutable_artifact_refresh_preserves_runtime_storage(hierarchy, tmp_path):
    url, data = hierarchy
    artifact = tmp_path / "refresh.b2z"
    with blosc2.RemoteStore(url) as store:
        store.save(artifact, mutable=True)
    with blosc2.open(artifact, max_cache_bytes=4096, deserialize="full") as store:
        store.mutable = True
        cache_root = store._owner.disk.path
        cleanup = store._owner._cleanup_dir
        store.refresh()
        assert cache_root.exists()
        assert store._owner._cleanup_dir is cleanup
        assert store.mutable is True
        manifest = store._owner.disk.load()
        assert manifest["max_cache_bytes"] == 4096
        assert manifest["mutable"] is True
        with pytest.raises(ValueError, match="source artifact"):
            store.save(artifact, overwrite=True)
        with store["group/a"] as a:
            np.testing.assert_array_equal(a[:], data)
    assert not cache_root.exists()


def test_disk_lock_outlives_root(hierarchy, tmp_path):
    url, data = hierarchy
    root = blosc2.RemoteStore(url, cache_dir=tmp_path)
    leaf = root["group/a"]
    root.close()
    with pytest.raises(RuntimeError, match="already owned"):
        blosc2.RemoteStore(url, cache_dir=tmp_path)
    np.testing.assert_array_equal(leaf[:2], data[:2])
    leaf.close()
    with blosc2.RemoteStore(url, cache_dir=tmp_path):
        pass


def test_disk_manifest_rejects_corruption_and_releases_lock(hierarchy, tmp_path):
    import json

    url, _ = hierarchy
    with blosc2.RemoteStore(url, cache_dir=tmp_path) as store:
        active_path = store._owner.disk.path / "active_generation.json"
        gen = json.loads(active_path.read_text(encoding="utf-8"))["generation"]
        embed_path = store._owner.disk.path / f"{gen}.b2d" / "embed.b2e"
    carrier = blosc2.blosc2_ext.open(str(embed_path), "a", 0)
    manifest = dict(carrier.vlmeta["b2remote_manifest"])
    manifest["caches"] = ["../escape"]
    carrier.vlmeta["b2remote_manifest"] = manifest
    del carrier
    for _ in range(2):
        with pytest.raises(ValueError, match="Unsafe path"):
            blosc2.RemoteStore(url, cache_dir=tmp_path)


def test_disk_failed_refresh_and_portable_export(hierarchy, tmp_path, monkeypatch):
    url, data = hierarchy
    with blosc2.RemoteStore(url, cache_dir=tmp_path, max_cache_bytes=None) as store:
        with store["group/a"] as a:
            np.testing.assert_array_equal(a[:10, :10], data[:10, :10])
            generation = store._owner.generation

            def fail(*args):
                raise OSError("manifest publication failed")

            with monkeypatch.context() as patch:
                patch.setattr(store._owner.disk, "publish", fail)
                with pytest.raises(OSError, match="publication failed"):
                    store.refresh()
            assert store._owner.generation == generation
            np.testing.assert_array_equal(a[:10, :10], data[:10, :10])
            exported = blosc2.from_cframe(a.to_cframe(include_cache=True), deserialize="full")
    before = exported.traffic.nbytes
    np.testing.assert_array_equal(exported[:10, :10], data[:10, :10])
    assert exported.traffic.nbytes == before


def test_disk_lock_crash_release(tmp_path):
    import subprocess
    import sys

    from blosc2.remote_store_cache import StoreDiskCache

    code = """
import sys
from blosc2.remote_store_cache import StoreDiskCache
cache = StoreDiskCache(sys.argv[1], {"urlpath": "https://example.com/data.b2z"})
print("locked", flush=True)
sys.stdin.read()
"""
    process = subprocess.Popen(
        [sys.executable, "-c", code, str(tmp_path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )
    try:
        assert process.stdout.readline().strip() == "locked"
        with pytest.raises(RuntimeError, match="already owned"):
            StoreDiskCache(tmp_path, {"urlpath": "https://example.com/data.b2z"})
        process.kill()
        process.wait(timeout=10)
        cache = StoreDiskCache(tmp_path, {"urlpath": "https://example.com/data.b2z"})
        cache.close()
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)
        process.stdin.close()
        process.stdout.close()


@pytest.fixture(params=["b2z", "h5", "zarr2", "zarr3"])
def hierarchy(request, tmp_path):
    backend = request.param
    data = np.arange(600, dtype="int32").reshape(30, 20)
    url = f"memory://remote-store/{backend}/hierarchy."
    fs = fsspec.filesystem("memory")
    if backend == "b2z":
        path = tmp_path / "hierarchy.b2z"
        with blosc2.TreeStore(path, mode="w", threshold=0) as root:
            root.attrs["title"] = "root"
            root.get_subtree("/group").attrs["title"] = "child"
            root.get_subtree("/group/empty").attrs["empty"] = True
            for name, values in (("a", data), ("b", data + 1)):
                root[f"/group/{name}"] = blosc2.asarray(values, chunks=(10, 10), blocks=(5, 5))
            root["/bad"] = blosc2.SChunk(data=b"unsupported")
        url += "b2z"
        fs.pipe_file(url, path.read_bytes())
    elif backend == "h5":
        h5py = pytest.importorskip("h5py")
        path = tmp_path / "hierarchy.h5"
        with h5py.File(path, "w") as root:
            root.attrs["title"] = "root"
            group = root.create_group("group")
            group.attrs["title"] = "child"
            group.create_group("empty").attrs["empty"] = True
            group.create_dataset("a", data=data, chunks=(10, 10), compression="gzip")
            group.create_dataset("b", data=data + 1, chunks=(10, 10))
            root.create_dataset("bad", shape=None, dtype="i4")
        url += "h5"
        fs.pipe_file(url, path.read_bytes())
    else:
        zarr = pytest.importorskip("zarr")
        url += "zarr"
        root = zarr.open_group(url, mode="w", zarr_format=int(backend[-1]))
        root.attrs["title"] = "root"
        group = root.create_group("group")
        group.attrs["title"] = "child"
        group.create_group("empty").attrs["empty"] = True
        group.create_array("a", data=data, chunks=(10, 10))
        group.create_array("b", data=data + 1, chunks=(10, 10))
    return url, data


def test_remote_store_info(hierarchy, tmp_path, monkeypatch):
    url, _ = hierarchy
    with blosc2.RemoteStore(url, cache_dir=tmp_path / "info-cache") as store:

        def no_leaf_reads(*args):
            pytest.fail("info must not open a leaf")

        monkeypatch.setattr(store._owner, "open_source", no_leaf_reads)
        items = dict(store.info_items)
        assert items["type"] == "RemoteStore"
        assert items["source"]["urlpath"] == url
        assert items["cache_policy"] == "DISK"
        assert "group [group]" in items["contents"]
        assert "a [ndarray]" in items["contents"]
        assert not store._owner.caches
        assert store.cache_bytes == 0
        before = store.traffic.requests
        assert "└──" in str(store.info)
        assert "<pre>" in store.info._repr_html_()
        assert store.traffic.requests == before
        with store["group"] as group:
            assert dict(group.info_items)["entries"] == 3
            assert dict(group.info_items)["contents"].startswith("/group\n")
    with pytest.raises(RuntimeError, match="closed"):
        str(store.info)


def test_open_remote_hierarchy(hierarchy, tmp_path):
    url, data = hierarchy
    for path in (None, "group"):
        with blosc2.open(url, path=path, cache_dir=tmp_path / "cache", deserialize="full") as store:
            assert isinstance(store, blosc2.RemoteStore)
            key = "group/a" if path is None else "a"
            with store[key] as array:
                np.testing.assert_array_equal(array[:2, :3], data[:2, :3])
    with blosc2.open(url, path="group/a", deserialize="full") as array:
        assert isinstance(array, blosc2.RemoteArray)
        np.testing.assert_array_equal(array[:2, :3], data[:2, :3])
    if url.endswith(".zarr"):
        with pytest.raises(NotImplementedError, match="cache_dir"):
            blosc2.open(url, cache_path=tmp_path / "group.b2nd", deserialize="full")


def test_nested_remote_store_discovery_and_traversal(hierarchy, tmp_path):
    url, data = hierarchy
    host = tmp_path / "nested-host.b2z"
    with blosc2.RemoteStore(url, dataset="group") as linked:
        with blosc2.TreeStore(host, mode="w") as tree:
            tree["/external/weather"] = linked
            tree["/local"] = np.arange(3)

    host_url = f"memory://{tmp_path.name}-nested-host.b2z"
    fsspec.filesystem("memory").pipe(host_url, host.read_bytes())
    with blosc2.RemoteStore(host_url) as outer:
        assert outer.keys() == ["external", "local"]
        assert outer.kind("external/weather") == "remote_store"
        linked = outer["external/weather"]
        assert linked._owner is None
        assert linked.keys() == ["a", "b", "empty"]
        with linked["a"] as array:
            np.testing.assert_array_equal(array[:2, :3], data[:2, :3])
        with outer["external/weather/b"] as array:
            np.testing.assert_array_equal(array[:2, :3], data[:2, :3] + 1)
        np.testing.assert_array_equal(outer["local"][:], np.arange(3))


@pytest.mark.parametrize(
    "policy", [blosc2.CachePolicy.NONE, blosc2.CachePolicy.MEMORY, blosc2.CachePolicy.DISK]
)
def test_nested_remote_store_uses_outer_cache_owner(hierarchy, tmp_path, policy):
    url, data = hierarchy
    host = tmp_path / f"nested-cache-{policy.value}.b2z"
    with blosc2.RemoteStore(url, dataset="group") as linked:
        with blosc2.TreeStore(host, mode="w") as tree:
            tree["/left"] = linked
            tree["/right"] = linked
    host_url = f"memory://{tmp_path.name}-nested-cache-{policy.value}.b2z"
    fsspec.filesystem("memory").pipe(host_url, host.read_bytes())

    kwargs = {"cache_dir": tmp_path / "outer-cache"} if policy is blosc2.CachePolicy.DISK else {}
    with blosc2.RemoteStore(host_url, cache_policy=policy, **kwargs) as outer:
        with outer["left/a"] as left, outer["right/a"] as right:
            np.testing.assert_array_equal(left[:2, :3], data[:2, :3])
            np.testing.assert_array_equal(right[:2, :3], data[:2, :3])
            assert left.cache_policy is right.cache_policy is policy
            assert left.traffic is right.traffic is outer.traffic
            if policy is not blosc2.CachePolicy.NONE:
                assert left._proxy._cache_coordinator is outer._owner.cache_coordinator
                assert right._proxy._cache_coordinator is outer._owner.cache_coordinator
                assert left._proxy._cache_key != right._proxy._cache_key
                assert outer.cache_bytes == left.cache_bytes + right.cache_bytes
            else:
                assert outer.cache_bytes == 0


def test_nested_remote_store_sparse_cache_reuse(hierarchy, tmp_path):
    url, data = hierarchy
    host = tmp_path / "nested-sparse.b2z"
    with blosc2.RemoteStore(url, dataset="group") as linked:
        with blosc2.TreeStore(host, mode="w") as tree:
            tree["/linked"] = linked
    host_url = f"memory://{tmp_path.name}-nested-sparse.b2z"
    fsspec.filesystem("memory").pipe(host_url, host.read_bytes())
    cache = tmp_path / "shared-nested"

    with blosc2.RemoteStore.with_sparse_cache(host_url, cache) as first:
        with first["linked/a"] as array:
            np.testing.assert_array_equal(array[:2, :3], data[:2, :3])
    with blosc2.RemoteStore.with_sparse_cache(host_url, cache) as second:
        with second["linked/a"] as array:
            second.traffic.reset()
            np.testing.assert_array_equal(array[:2, :3], data[:2, :3])
        assert second.traffic.requests == 0


def test_nested_remote_store_credentials_and_refresh(hierarchy, tmp_path):
    url, _ = hierarchy
    host = tmp_path / "nested-runtime.b2z"
    with blosc2.RemoteStore(url, dataset="group") as linked:
        with blosc2.TreeStore(host, mode="w") as tree:
            tree["/linked"] = linked
            local = tree.open_remote("/linked", storage_options={"marker": "local"})
            assert local._deferred_runtime["storage_options"] == {"marker": "local"}
            local.close()
    host_url = f"memory://{tmp_path.name}-nested-runtime.b2z"
    fsspec.filesystem("memory").pipe(host_url, host.read_bytes())
    seen = []

    def resolve(descriptor):
        seen.append(descriptor["urlpath"])
        return {}

    with blosc2.RemoteStore(host_url, nested_storage_options=resolve) as outer:
        linked = outer["linked"]
        assert seen == []
        assert linked.keys()
        assert seen == [url]
        outer.refresh()
        with pytest.raises(RuntimeError, match="stale"):
            linked.keys()


def test_nested_remote_store_ctable_index_uses_outer_cache(tmp_path):
    target = tmp_path / "nested-table-target.b2z"
    table = blosc2.CTable(NestedIndexedRow, [(i,) for i in range(200)], create_summary_index=False)
    with blosc2.TreeStore(target, mode="w", _c_api=False) as tree:
        tree["/measurements"] = table
        inline = tree["/measurements"]
        inline.create_index("value", kind="summary")
        inline.close()
    target_url = f"memory://{tmp_path.name}-nested-table-target.b2z"
    fsspec.filesystem("memory").pipe(target_url, target.read_bytes())

    host = tmp_path / "nested-table-host.b2z"
    with blosc2.RemoteStore(target_url) as linked:
        with blosc2.TreeStore(host, mode="w") as tree:
            tree["/remote"] = linked
    host_url = f"memory://{tmp_path.name}-nested-table-host.b2z"
    fsspec.filesystem("memory").pipe(host_url, host.read_bytes())

    with blosc2.RemoteStore(host_url, max_cache_bytes=1024**2) as outer:
        with outer["remote/measurements"] as remote_table:
            np.testing.assert_array_equal(remote_table.where("value >= 197").value[:], [197, 198, 199])
            assert remote_table.cache_policy is outer.cache_policy
            assert remote_table.traffic is outer.traffic
        materialized = tmp_path / "nested-table-materialized.b2z"
        outer.materialize(materialized)
    with blosc2.open(materialized, deserialize="full", _c_api=False) as local:
        table = local["/remote/measurements"]
        assert table._get_index_catalog()["value"]["kind"] == "summary"
        np.testing.assert_array_equal(table.where("value >= 197").value[:], [197, 198, 199])


def test_nested_remote_store_table_root(tmp_path):
    target = tmp_path / "table-root-target.b2z"
    blosc2.CTable(NestedIndexedRow, [(1,), (2,)], create_summary_index=False).to_b2z(target)
    target_url = f"memory://{tmp_path.name}-table-root-target.b2z"
    fs = fsspec.filesystem("memory")
    fs.pipe(target_url, target.read_bytes())
    host = tmp_path / "table-root-host.b2z"
    with (
        blosc2.RemoteStore(target_url, allow_table_root=True) as linked,
        blosc2.TreeStore(host, mode="w") as tree,
    ):
        tree["linked"] = linked
    host_url = f"memory://{tmp_path.name}-table-root-host.b2z"
    fs.pipe(host_url, host.read_bytes())
    with blosc2.RemoteStore(host_url) as outer:
        assert outer.kind("linked") == "remote_store"
        with outer["linked"] as linked:
            assert linked.kind("") == "ctable"
            with linked[""] as table:
                np.testing.assert_array_equal(table.value[:], [1, 2])


def test_remote_store_table_root_refresh(tmp_path):
    source = tmp_path / "refresh-table.b2z"
    url = f"memory://{tmp_path.name}-refresh-table.b2z"
    fs = fsspec.filesystem("memory")
    blosc2.CTable(NestedIndexedRow, [(1,)], create_summary_index=False).to_b2z(source)
    fs.pipe(url, source.read_bytes())
    with blosc2.RemoteStore(url, allow_table_root=True, _filesystem=fs) as store:
        old = store[""]
        assert old.value[0] == 1
        blosc2.CTable(NestedIndexedRow, [(2,)], create_summary_index=False).to_b2z(source, overwrite=True)
        fs.pipe(url, source.read_bytes())
        store.refresh()
        with pytest.raises(RuntimeError, match="stale"):
            old.value[0]
        with store[""] as fresh:
            assert fresh.value[0] == 2
        old.close()


def test_nested_remote_store_reference_artifact_cold_and_warm(tmp_path, monkeypatch):
    data = np.arange(200, dtype="int32")
    target = tmp_path / "artifact-target.b2z"
    with blosc2.TreeStore(target, mode="w") as tree:
        tree["/group/data"] = blosc2.asarray(data, chunks=(50,), blocks=(10,))
    target_url = f"memory://{tmp_path.name}-artifact-target.b2z"
    fs = fsspec.filesystem("memory")
    fs.pipe(target_url, target.read_bytes())

    host = tmp_path / "artifact-host.b2z"
    with blosc2.RemoteStore(target_url, dataset="group") as linked:
        with blosc2.TreeStore(host, mode="w") as tree:
            tree["/linked"] = linked
    host_url = f"memory://{tmp_path.name}-artifact-host.b2z"
    fs.pipe(host_url, host.read_bytes())

    cold = tmp_path / "nested-cold.b2z"
    warm = tmp_path / "nested-warm.b2z"
    with blosc2.RemoteStore(host_url) as outer:
        outer.traffic.reset()
        outer.save(cold, include_cache=False)
        assert outer.traffic.requests == 0
        with outer["linked/data"] as array:
            np.testing.assert_array_equal(array[:20], data[:20])
        outer.traffic.reset()
        outer.save(warm, include_cache=True)
        assert outer.traffic.requests == 0

    with blosc2.open(cold, deserialize="full") as reopened:
        np.testing.assert_array_equal(reopened["linked/data"][:20], data[:20])

    seed = tmp_path / "linked-seed.b2z"
    seed.write_bytes(warm.read_bytes())
    with blosc2.RemoteStore.with_sparse_cache(host_url, tmp_path / "shared-linked", carrier=seed):
        pass
    seed.unlink()
    with blosc2.RemoteStore.with_sparse_cache(host_url, tmp_path / "shared-linked") as shared:
        with monkeypatch.context() as patch:
            patch.setattr(blosc2.B2ZNDSource, "get_chunk", lambda *args: pytest.fail("lost linked seed"))
            with shared["linked/data"] as array:
                np.testing.assert_array_equal(array[:20], data[:20])

    visited = []

    def deny(url):
        visited.append(url)
        raise PermissionError("linked source denied")

    with (
        blosc2.RemoteStore(host_url, _filesystem=fs, _filesystem_resolver=deny) as outer,
        pytest.raises(PermissionError, match="linked source denied"),
    ):
        outer["linked/data"]
    assert visited == [target_url]

    fs.rm(target_url)
    with blosc2.open(warm, deserialize="full") as reopened:
        with reopened["linked/data"] as array:
            reopened.traffic.reset()
            np.testing.assert_array_equal(array[:20], data[:20])
            assert reopened.traffic.requests == 0


def test_nested_remote_store_materialize_mixed_source(hierarchy, tmp_path):
    url, data = hierarchy
    host = tmp_path / "materialize-host.b2z"
    with blosc2.RemoteStore(url, dataset="group") as linked:
        with blosc2.TreeStore(host, mode="w") as tree:
            tree["/remote"] = linked
            tree["/repeat"] = linked
            tree["/local"] = np.arange(4)
    host_url = f"memory://{tmp_path.name}-materialize-host.b2z"
    fs = fsspec.filesystem("memory")
    fs.pipe(host_url, host.read_bytes())

    destination = tmp_path / "materialized.b2z"
    with blosc2.RemoteStore(host_url) as outer:
        outer.materialize(destination)
    fs.rm(url, recursive=True)
    fs.rm(host_url)

    with blosc2.open(destination, deserialize="full") as local:
        assert all(not isinstance(local[key], blosc2.RemoteStore) for key in local)
        assert local["/remote/empty"].attrs["empty"] is True
        assert local.get_subtree("/remote").attrs["title"] == "child"
        np.testing.assert_array_equal(local["/remote/a"][:2, :3], data[:2, :3])
        np.testing.assert_array_equal(local["/remote/b"][:2, :3], data[:2, :3] + 1)
        np.testing.assert_array_equal(local["/repeat/a"][:2, :3], data[:2, :3])
        np.testing.assert_array_equal(local["/local"][:], np.arange(4))


def test_local_tree_materialize_remote_reference_to_b2d(tmp_path):
    remote = _nested_materialize_source(tmp_path)
    catalog = tmp_path / "local-catalog.b2z"
    with remote:
        with blosc2.TreeStore(catalog, mode="w") as tree:
            tree["/mount"] = remote
    destination = tmp_path / "local-materialized.b2d"
    with blosc2.TreeStore(catalog, mode="r") as tree:
        tree.materialize(destination)
    with blosc2.open(destination, deserialize="full") as local:
        np.testing.assert_array_equal(local["/mount/data"][:], np.arange(20))


def test_nested_remote_store_materialize_multiple_levels(tmp_path):
    source = _nested_materialize_source(tmp_path)
    middle_path = tmp_path / "middle.b2z"
    with source:
        with blosc2.TreeStore(middle_path, mode="w") as middle:
            middle["/inner"] = source
    middle_url = f"memory://{tmp_path.name}-middle.b2z"
    fsspec.filesystem("memory").pipe(middle_url, middle_path.read_bytes())

    outer_path = tmp_path / "outer.b2z"
    with blosc2.RemoteStore(middle_url) as middle:
        with blosc2.TreeStore(outer_path, mode="w") as outer:
            outer["/middle"] = middle
    outer_url = f"memory://{tmp_path.name}-outer.b2z"
    fsspec.filesystem("memory").pipe(outer_url, outer_path.read_bytes())

    destination = tmp_path / "multiple-levels.b2z"
    with blosc2.RemoteStore(outer_url) as outer:
        outer.materialize(destination)
    with blosc2.open(destination, deserialize="full") as local:
        np.testing.assert_array_equal(local["/middle/inner/data"][:], np.arange(20))


def _nested_materialize_source(tmp_path):
    target = tmp_path / "materialize-source.b2z"
    with blosc2.TreeStore(target, mode="w") as tree:
        tree["/data"] = np.arange(20)
    url = f"memory://{tmp_path.name}-materialize-source.b2z"
    fsspec.filesystem("memory").pipe(url, target.read_bytes())
    return blosc2.RemoteStore(url)


def test_nested_remote_store_materialize_cycle_preserves_destination(tmp_path):
    fs = fsspec.filesystem("memory")
    url_a = f"memory://{tmp_path.name}-cycle-a.b2z"
    url_b = f"memory://{tmp_path.name}-cycle-b.b2z"

    def descriptor(url):
        return {
            "kind": "b2z",
            "version": 1,
            "urlpath": url,
            "dataset": "",
            "assume_immutable": True,
        }

    for name, mount, linked_url, remote_url in (
        ("a", "/b", url_b, url_a),
        ("b", "/a", url_a, url_b),
    ):
        path = tmp_path / f"cycle-{name}.b2z"
        with blosc2.TreeStore(path, mode="w", _c_api=False) as tree:
            tree._register_object(
                mount,
                kind="remote_store",
                version=1,
                layout="reference",
                source=descriptor(linked_url),
                strict=True,
            )
        fs.pipe(remote_url, path.read_bytes())

    destination = tmp_path / "existing.b2z"
    destination.write_bytes(b"existing")
    with blosc2.RemoteStore(url_a) as root:
        with pytest.raises(ValueError, match="cycle"):
            root.materialize(destination, overwrite=True)
    assert destination.read_bytes() == b"existing"


@pytest.mark.parametrize("api", ["factory", "open"])
def test_sparse_store_shared_handles(hierarchy, tmp_path, api):
    url, data = hierarchy
    parent = tmp_path / "shared"

    def open_shared():
        if api == "open":
            return blosc2.open(url, cache_dir=parent, shared_cache=True, deserialize="full")
        return blosc2.RemoteStore.with_sparse_cache(url, parent)

    with open_shared() as first:
        assert first.max_cache_bytes == 256 << 20
        with open_shared() as second:
            with first["group/a"] as a, second["group/a"] as b:
                np.testing.assert_array_equal(a[:], data)
                second.traffic.reset()
                np.testing.assert_array_equal(b[:], data)
                assert second.traffic.requests == 0
                assert first.cache_bytes == second.cache_bytes > 0
                assert a._proxy._cache.schunk.contiguous is False
            second.refresh()
            with pytest.raises(RuntimeError, match="stale"):
                first.keys()


@pytest.mark.parametrize("limit", [None, 1])
def test_open_shared_cache_budget_and_selected_array(hierarchy, tmp_path, limit):
    url, data = hierarchy
    with blosc2.open(
        url, cache_dir=tmp_path / "cache", shared_cache=True, max_cache_bytes=limit, deserialize="full"
    ) as store:
        assert store.max_cache_bytes == limit
        with store["group/a"] as array:
            np.testing.assert_array_equal(array[:], data)
        assert (store.cache_bytes > 0) if limit is None else (store.cache_bytes <= limit)
    with blosc2.open(
        url,
        path="group/a",
        cache_dir=tmp_path / "selected",
        shared_cache=True,
        max_concurrency=2,
        deserialize="full",
    ) as array:
        assert isinstance(array, blosc2.RemoteArray)
        np.testing.assert_array_equal(array[:], data)
        assert array._proxy._cache.schunk.contiguous is False
        assert array.src.max_concurrency == 2


def test_open_shared_cache_explicit_source_format(tmp_path):
    path = tmp_path / "source.b2z"
    with blosc2.TreeStore(path, mode="w") as store:
        store["a"] = blosc2.arange(10)
    url = f"memory://{tmp_path.name}/no-suffix"
    fsspec.filesystem("memory").pipe(url, path.read_bytes())
    for _ in range(2):
        with blosc2.open(
            url, source_format="b2z", cache_dir=tmp_path / "cache", shared_cache=True, deserialize="full"
        ) as store:
            with store["a"] as array:
                np.testing.assert_array_equal(array[:], np.arange(10))


@pytest.mark.parametrize(
    ("url", "options", "error", "message"),
    [
        ("memory://table.b2z", {"shared_cache": 1}, TypeError, "shared_cache must be a bool"),
        ("local.b2z", {}, ValueError, "remote URL or Caterva2 URLPath"),
        ("memory://table.b2z", {"cache_dir": None}, ValueError, "requires cache_dir"),
        ("memory://table.b2z", {"lazy": False}, ValueError, "requires lazy=True"),
        ("memory://table.b2z", {"assume_immutable": False}, ValueError, "assume_immutable=True"),
        (
            "memory://table.b2z",
            {"cache_policy": blosc2.CachePolicy.MEMORY},
            ValueError,
            "CachePolicy.DISK",
        ),
        ("memory://table.b2z", {"cache_path": "cache.b2nd"}, ValueError, "mutually exclusive"),
        ("memory://table.b2z", {"mode": "a"}, NotImplementedError, "mode='r'"),
        ("memory://table.b2z", {"offset": 1, "lazy": True}, NotImplementedError, "offset"),
        ("memory://table.b2z", {"mmap_mode": "r"}, NotImplementedError, "mmap_mode"),
    ],
)
def test_open_shared_cache_invalid_options(tmp_path, url, options, error, message):
    kwargs = {"cache_dir": tmp_path / "cache", "shared_cache": True, **options}
    with pytest.raises(error, match=message):
        blosc2.open(url, **kwargs, deserialize="full")
    assert not (tmp_path / "cache").exists()


def test_sparse_store_trim_export_recovery(hierarchy, tmp_path):
    url, data = hierarchy
    parent = tmp_path / "shared"
    with blosc2.RemoteStore.with_sparse_cache(url, parent) as store:
        with store["group/a"] as a:
            np.testing.assert_array_equal(a[:], data)
        store.save(tmp_path / "warm.b2z")
        store.save(tmp_path / "cold.b2z", include_cache=False)
        source = store._owner.disk.source
        evicted, remaining = blosc2.RemoteStore.trim_sparse_cache(parent, source, 0)
        assert evicted
        assert remaining == 0
        assert store.cache_bytes == 0
    with blosc2.open(tmp_path / "warm.b2z", deserialize="full") as restored:
        with restored["group/a"] as a:
            np.testing.assert_array_equal(a[:], data)


def test_sparse_store_reopen_reuses_payload(hierarchy, tmp_path):
    url, data = hierarchy
    for repeat in range(3):
        with blosc2.RemoteStore.with_sparse_cache(url, tmp_path / "cache") as store:
            with store["group/a"] as array:
                store.traffic.reset()
                np.testing.assert_array_equal(array[:], data)
                if repeat:
                    assert store.traffic.requests == 0


def test_sparse_store_imports_warm_artifact(hierarchy, tmp_path):
    url, data = hierarchy
    artifact = tmp_path / "seed.b2z"
    with blosc2.RemoteStore(url) as store:
        with store["group/a"] as array:
            np.testing.assert_array_equal(array[:], data)
        store.save(artifact)
    with blosc2.RemoteStore.with_sparse_cache(url, tmp_path / "cache", carrier=artifact) as store:
        with store["group/a"] as array:
            store.traffic.reset()
            np.testing.assert_array_equal(array[:], data)
            assert store.traffic.requests == 0


def test_sparse_store_missing_key_preserves_handles(hierarchy, tmp_path):
    url, data = hierarchy
    with blosc2.RemoteStore.with_sparse_cache(url, tmp_path / "cache") as store:
        with store["group/a"] as array:
            with pytest.raises(KeyError):
                store["missing"]
            np.testing.assert_array_equal(array[:], data)


def _shared_fs():
    from fsspec.implementations.local import LocalFileSystem

    fs = LocalFileSystem(skip_instance_cache=True)
    fs._strip_protocol = lambda path: LocalFileSystem._strip_protocol(
        str(path).removeprefix("https://fixture.example")
    )
    return fs


def _shared_reader(url, cache, barrier, results):
    try:
        with blosc2.RemoteStore.with_sparse_cache(
            url, cache, max_cache_bytes=1 << 20, _filesystem=_shared_fs()
        ) as store:
            with store["a"] as array:
                barrier.wait(timeout=30)
                np.testing.assert_array_equal(array[:], np.arange(10000, dtype="i4"))
                barrier.wait(timeout=30)
                store.traffic.reset()
                np.testing.assert_array_equal(array[:], np.arange(10000, dtype="i4"))
                results.put((store.traffic.requests, store.cache_bytes))
    except BaseException as exc:
        results.put(repr(exc))


def _shared_crash(url, cache):
    import os

    store = blosc2.RemoteStore.with_sparse_cache(url, cache, _filesystem=_shared_fs())
    array = store["a"]
    array.trim_cache(0)  # Force a publication after whole-member prefetch.
    original = blosc2.Proxy._store_chunk

    def die(self, *args):
        original(self, *args)
        os._exit(17)

    blosc2.Proxy._store_chunk = die
    array[:]
    os._exit(18)


def test_sparse_store_processes_and_crash(tmp_path):
    import multiprocessing

    source = tmp_path / "source.b2z"
    with blosc2.TreeStore(source, mode="w", threshold=0) as tree:
        tree["a"] = blosc2.asarray(np.arange(10000, dtype="i4"), chunks=(1000,), blocks=(1000,))
    url, cache = "https://fixture.example" + str(source), str(tmp_path / "shared")
    ctx = multiprocessing.get_context("spawn")
    barrier, results = ctx.Barrier(4), ctx.Queue()
    workers = [ctx.Process(target=_shared_reader, args=(url, cache, barrier, results)) for _ in range(4)]
    # The crash uses a separate cache, so overlap its interpreter startup.
    crash_cache = str(tmp_path / "crash")
    crash_worker = ctx.Process(target=_shared_crash, args=(url, crash_cache))
    for worker in [*workers, crash_worker]:
        worker.start()
    try:
        answers = [results.get(timeout=60) for _ in workers]
        assert all(isinstance(answer, tuple) and answer[0] == 0 and answer[1] > 0 for answer in answers), (
            answers
        )
        for worker in workers:
            worker.join(timeout=10)
            assert worker.exitcode == 0
        crash_worker.join(timeout=30)
    finally:
        for worker in [*workers, crash_worker]:
            if worker.is_alive():
                worker.terminate()
                worker.join()
        results.close()
    assert crash_worker.exitcode == 17
    with (
        blosc2.RemoteStore.with_sparse_cache(url, crash_cache, _filesystem=_shared_fs()) as store,
        store["a"] as array,
    ):
        np.testing.assert_array_equal(array[:], np.arange(10000, dtype="i4"))


@pytest.mark.usefixtures("b2z_range_reads")
def test_discovery_aliases_sources_and_lifetime(hierarchy, tmp_path, monkeypatch):
    url, data = hierarchy
    translations = []
    if url.endswith(".h5"):
        import blosc2.hdf5_source as hdf5_source

        scan = hdf5_source.scan_hdf5_index

        def counted(*args, **kwargs):
            translations.append(1)
            return scan(*args, **kwargs)

        monkeypatch.setattr(hdf5_source, "scan_hdf5_index", counted)

    with monkeypatch.context() as no_payload:

        def forbidden(*args, **kwargs):
            raise AssertionError("discovery constructed an array reader or cache")

        for cls in (blosc2.B2ZNDSource, blosc2.HDF5NDSource, blosc2.ZarrNDSource, blosc2.Proxy):
            no_payload.setattr(cls, "__init__", forbidden)
        root = blosc2.RemoteStore(url, cache_policy=blosc2.CachePolicy.NONE)
        owner = root._owner
        assert "group" in list(root)
        assert root.attrs == {"title": "root"}
        assert root.get_info("group").attrs == {"title": "child"}
        assert root.kind("group/empty") == "group"
        assert owner.sources == {}
    assert root.cache_policy is blosc2.CachePolicy.NONE
    assert root.cache_bytes == 0
    assert root.max_cache_bytes is None
    leaf = root["group/a"]
    group = root["group"]
    alias = group["a"]
    assert isinstance(leaf, blosc2.RemoteArray)
    assert leaf.src is alias.src
    assert leaf.traffic is alias.traffic is group.traffic is root.traffic
    assert leaf.source == alias.source
    assert group.keys() == ["a", "b", "empty"]
    with group["empty"] as empty:
        assert empty.keys() == []
        assert empty.attrs == {"empty": True}
    with pytest.raises(KeyError):
        root["missing"]
    if "bad" in root:
        assert root.get_info("bad").kind == "unsupported"
        assert root.get_info("bad").diagnostic
        with pytest.raises(NotImplementedError):
            root["bad"]
    for path in ("../group", "group/../a", "group//a", "group\\a"):
        with pytest.raises(ValueError):
            root[path]
    with pytest.raises(TypeError):
        root[1]
    with pytest.raises(TypeError):
        root.attrs["title"] = "changed"
    with group["b"] as other:
        np.testing.assert_array_equal(other[:2, :3], data[:2, :3] + 1)
        if owner.format == "b2z":
            assert other.src._archive is leaf.src._archive is owner.archive
            with pytest.raises(ValueError, match="does not match its archive"):
                blosc2.B2ZNDSource("memory://wrong.b2z", "group/a", _archive=owner.archive)
        elif owner.format == "hdf5":
            assert other.src._hdf5_index is leaf.src._hdf5_index is owner.hdf5_index
            assert translations == [1]
        else:
            assert other.src.array.store is leaf.src.array.store is owner.zstore
    np.testing.assert_array_equal(leaf[:2, :3], data[:2, :3])
    before = root.traffic.nbytes
    np.testing.assert_array_equal(alias[:2, :3], data[:2, :3])
    if owner.format == "hdf5":
        assert root.traffic.nbytes == before  # Retained small-file bytes serve later reads.
    else:
        assert root.traffic.nbytes > before  # NONE fetches again.
    assert leaf.cache is None
    assert leaf.cache_bytes == root.cache_bytes == 0
    np.testing.assert_array_equal((leaf + 2)[:], data + 2)

    export = tmp_path / "leaf.b2nd"
    leaf.save(export)
    np.testing.assert_array_equal(blosc2.open(export, deserialize="full")[:2, :3], data[:2, :3])
    if owner.format == "hdf5":
        assert translations == [1]  # The standalone export contains its own index.

    root.close()
    root.close()
    with pytest.raises(RuntimeError, match="closed"):
        root.keys()
    assert group.attrs == {"title": "child"}
    group.close()
    leaf.close()
    with pytest.raises(RuntimeError, match="closed"):
        leaf[:]
    with pytest.raises(RuntimeError, match="closed"):
        _ = leaf.shape
    assert not owner._closed
    np.testing.assert_array_equal(alias[:2, :3], data[:2, :3])
    alias.close()
    assert owner._closed
    if owner.archive is not None:
        assert owner.archive.file.closed


def test_subgroup_and_garbage_collection(hierarchy):
    url, data = hierarchy
    root = blosc2.RemoteStore(url, dataset="group")
    assert root.source["dataset"] == "group"
    assert root.keys() == ["a", "b", "empty"]
    leaf = root["a"]
    owner = root._owner
    root_ref = weakref.ref(root)
    del root
    gc.collect()
    assert root_ref() is None
    assert not owner._closed
    np.testing.assert_array_equal(leaf[:2, :3], data[:2, :3])
    del leaf
    gc.collect()
    assert owner._closed


def test_owned_filesystem_session_is_left_to_fsspec_finalizer():
    from blosc2.remote_store import RemoteDiscovery

    closed = []
    close_calls = []
    archive = SimpleNamespace(close=lambda: closed.append(True))
    filesystem = SimpleNamespace(
        loop=object(), _s3creator=object(), close_session=lambda *args: close_calls.append(args)
    )
    owner = SimpleNamespace(
        _closed=False,
        archive=archive,
        zstore=None,
        sources={},
        caches={},
        nodes={},
        attrs={},
        listed={},
        hdf5_index=None,
        filesystem=filesystem,
        _external_filesystem=None,
    )

    RemoteDiscovery._close_resources(owner)

    assert closed == [True]
    assert owner.archive is None
    assert owner.filesystem is None
    assert close_calls == []


@pytest.mark.parametrize("consolidated", [False, True])
@pytest.mark.parametrize("zarr_format", [2, 3])
def test_http_zarr_without_directory_listing(monkeypatch, consolidated, zarr_format):
    zarr = pytest.importorskip("zarr")
    url = f"memory://http-listing-{zarr_format}-{consolidated}.zarr"
    root = zarr.open_group(url, mode="w", zarr_format=zarr_format)
    root.create_array("group/values", data=np.arange(3), chunks=(3,))
    if consolidated:
        zarr.consolidate_metadata(url)

    async def no_listing(*args, **kwargs):
        for name in ():
            yield name

    monkeypatch.setattr(zarr.storage.FsspecStore, "list_dir", no_listing)
    with blosc2.RemoteStore(url) as store:
        # Simulate an HTTP object endpoint which returns no directory links.
        store._owner.urlpath = "https://example.org/data.zarr"
        items = dict(store.info_items)
        if consolidated:
            assert items["entries"] == 2
            assert "values [ndarray]" in items["contents"]
            assert store.keys() == ["group"]
        else:
            assert items["entries"] == "0 known (listing incomplete)"
            assert "consolidate_metadata" in items["listing"]
            with pytest.raises(OSError, match="consolidated metadata"):
                store.keys()
            assert store.kind("group/values") == "ndarray"


def test_zarr_direct_lookup_without_listing(hierarchy, monkeypatch):
    url, data = hierarchy
    if not url.endswith(".zarr"):
        pytest.skip("Zarr-specific listing")
    import zarr

    async def denied(self, prefix):
        raise PermissionError("LIST denied")
        yield

    monkeypatch.setattr(zarr.storage.FsspecStore, "list_dir", denied)
    with blosc2.RemoteStore(url) as store:
        with store["group/a"] as leaf:
            np.testing.assert_array_equal(leaf[:2, :3], data[:2, :3])
        with pytest.raises(OSError, match="LIST permission"):
            store.keys()


def test_zarr_unsupported_codec():
    zarr = pytest.importorskip("zarr")
    url = "memory://remote-store/unsupported.zarr"
    root = zarr.open_group(url, mode="w", zarr_format=2)
    root.create_array("bad", data=np.arange(10))
    fs = fsspec.filesystem("memory")
    key = url + "/bad/.zarray"
    metadata = json.loads(fs.cat_file(key))
    metadata["compressor"] = {"id": "no-such-codec"}
    fs.pipe_file(key, json.dumps(metadata).encode())
    with blosc2.RemoteStore(url) as store:
        assert store.keys() == ["bad"]
        assert store.kind("bad") == "unsupported"
        assert "codec" in store.get_info("bad").diagnostic
        with pytest.raises(NotImplementedError, match="codec"):
            store["bad"]


def test_store_validation():
    with pytest.raises(TypeError, match="dataset must be a string"):
        blosc2.RemoteStore("memory://a.b2z", dataset=1)
    with pytest.raises(TypeError, match="dataset must be a string"):
        blosc2.open("memory://a.b2z", dataset=1, deserialize="full")
    with pytest.raises(ValueError, match="cache_dir"):
        blosc2.RemoteStore("memory://a.b2z", cache_policy=blosc2.CachePolicy.DISK)
    with pytest.raises(TypeError, match="CachePolicy"):
        blosc2.RemoteStore("memory://a.b2z", cache_policy="none")
    with pytest.raises(ValueError, match="user information"):
        blosc2.RemoteStore("https://user:password@example.com/a.b2z")


def test_discovery_node_limit(hierarchy, tmp_path):
    url, _ = hierarchy
    with pytest.raises(ValueError, match="node limit"):
        with blosc2.RemoteStore(url, _max_nodes=1) as store:
            store.keys()  # Zarr discovers children lazily.
    with blosc2.RemoteStore(url, cache_dir=tmp_path / "cache") as store:
        store.keys()
    with pytest.raises(ValueError, match="node limit"):
        blosc2.RemoteStore(url, cache_dir=tmp_path / "cache", _max_nodes=1)


@pytest.mark.parametrize("key", ["../escape", "/absolute", "group/../../escape", "group\\escape"])
def test_cache_payload_path_rejects_unsafe_keys(tmp_path, key):
    from blosc2.remote_store_cache import StoreDiskCache

    cache = StoreDiskCache(tmp_path, {"urlpath": "https://example.com/data.b2z"})
    try:
        with pytest.raises(ValueError, match="Unsafe path"):
            cache.payload_path("a" * 32, key)
        assert not (cache.path / f"{'a' * 32}.b2d").exists()
    finally:
        cache.close()


def test_cache_payload_paths_are_case_safe(tmp_path):
    from blosc2.remote_store_cache import StoreDiskCache

    cache = StoreDiskCache(tmp_path, {"urlpath": "https://example.com/data.b2z"})
    try:
        upper = cache.payload_path("a" * 32, "region/Case-value")
        lower = cache.payload_path("a" * 32, "region/case-value")
        assert str(upper).casefold() != str(lower).casefold()
        assert upper.name.endswith(".b2nd")
        assert lower.name.endswith(".b2nd")
    finally:
        cache.close()


def test_save_and_reopen_immutable_and_mutable(hierarchy, tmp_path):
    import hashlib

    url, data = hierarchy
    live_cache = tmp_path / "live_cache"
    with blosc2.RemoteStore(url, cache_dir=live_cache) as store:
        assert store.mutable is False
        assert store.is_cache_mutable is True
        with store["group/a"] as a:
            a.trim_cache(0)  # Export a partial cache, even for a prefetched member.
            np.testing.assert_array_equal(a[:10, :10], data[:10, :10])
        assert store.cache_bytes > 0
        snapshot_imm = tmp_path / "snapshot_imm.b2z"
        snapshot_mut = tmp_path / "snapshot_mut.b2z"
        snapshot_cold = tmp_path / "snapshot_cold.b2z"
        store.save(snapshot_imm)
        store.save(snapshot_mut, mutable=True)
        store.save(snapshot_cold, include_cache=False)

    # 1. Test immutable reopen
    with blosc2.open(snapshot_imm, deserialize="full") as restored:
        assert isinstance(restored, blosc2.RemoteStore)
        assert restored.mutable is False
        assert restored.is_cache_mutable is False
        assert restored.cache_bytes > 0
        with restored["group/a"] as a:
            restored.traffic.reset()
            np.testing.assert_array_equal(a[:10, :10], data[:10, :10])
            assert restored.traffic.requests == 0
            assert a.get_chunk(0)
            assert restored.traffic.requests == 0
            before_bytes = restored.cache_bytes
            assert a.get_chunk(2)
            assert not a.cache_contains(nchunk=2)
            with pytest.raises(RuntimeError, match="immutable"):
                a.fetch()
            with pytest.raises(RuntimeError, match="immutable"):
                a.trim_cache(0)
            np.testing.assert_array_equal(a[10:20, :10], data[10:20, :10])
            assert restored.cache_bytes == before_bytes
        with pytest.raises(ValueError, match="immutable"):
            restored.refresh()

    # Verify read-only permissions (chmod 0o444) and byte preservation
    snapshot_imm.chmod(0o444)
    sha_before = hashlib.sha256(snapshot_imm.read_bytes()).hexdigest()
    with blosc2.open(snapshot_imm, deserialize="full") as ro_store:
        with ro_store["group/a"] as a:
            np.testing.assert_array_equal(a[:10, :10], data[:10, :10])
            np.testing.assert_array_equal(a[10:20, :10], data[10:20, :10])
    sha_after = hashlib.sha256(snapshot_imm.read_bytes()).hexdigest()
    assert sha_after == sha_before
    snapshot_imm.chmod(0o644)

    # 2. Test budget rejection on immutable snapshot
    with pytest.raises(ValueError, match="smaller than retained immutable payload"):
        blosc2.open(snapshot_imm, max_cache_bytes=10, deserialize="full")
    with pytest.raises(ValueError, match=r"CachePolicy\.NONE"):
        blosc2.open(snapshot_imm, cache_policy=blosc2.CachePolicy.NONE, deserialize="full")

    # 3. Test mutable reopen
    mut_sha_before = hashlib.sha256(snapshot_mut.read_bytes()).hexdigest()
    with blosc2.open(snapshot_mut, deserialize="full") as restored_mut:
        assert isinstance(restored_mut, blosc2.RemoteStore)
        assert restored_mut.mutable is False  # export default is False
        assert restored_mut.is_cache_mutable is True
        with restored_mut["group/a"] as a:
            restored_mut.traffic.reset()
            np.testing.assert_array_equal(a[:10, :10], data[:10, :10])
            assert restored_mut.traffic.requests == 0
            # Exercise growth even if opening prefetched the entire B2Z member.
            a.trim_cache(0)
            np.testing.assert_array_equal(a[:10, :10], data[:10, :10])
            before_cbytes = restored_mut.cache_bytes
            np.testing.assert_array_equal(a[10:20, :10], data[10:20, :10])
            mut_cbytes = restored_mut.cache_bytes
            assert mut_cbytes > before_cbytes
    # Archive file on disk remains unchanged
    mut_sha_after = hashlib.sha256(snapshot_mut.read_bytes()).hexdigest()
    assert mut_sha_after == mut_sha_before

    # 4. Test mutable trim on smaller requested allowance
    with blosc2.open(snapshot_mut, max_cache_bytes=mut_cbytes // 2, deserialize="full") as trimmed:
        assert trimmed.cache_bytes <= mut_cbytes // 2
        assert trimmed.max_cache_bytes == mut_cbytes // 2

    # 5. Test cold reopen
    with blosc2.open(snapshot_cold, deserialize="full") as restored_cold:
        assert restored_cold.cache_bytes == 0
        with restored_cold["group/a"] as a:
            np.testing.assert_array_equal(a[:10, :10], data[:10, :10])


def test_subtree_export(hierarchy, tmp_path):
    url, data = hierarchy
    with blosc2.RemoteStore(url, cache_dir=tmp_path / "live") as store:
        with store["group/a"] as a:
            np.testing.assert_array_equal(a[:10, :10], data[:10, :10])
        group = store["group"]
        subtree_path = tmp_path / "subtree.b2z"
        group.save(subtree_path)

    with blosc2.open(subtree_path, deserialize="full") as sub:
        assert isinstance(sub, blosc2.RemoteStore)
        assert set(sub.keys()) >= {"a", "b", "empty"}
        assert sub.attrs.get("title") == "child"
        assert sub["empty"].attrs.get("empty") is True
        sub.traffic.reset()
        np.testing.assert_array_equal(sub["a"][:10, :10], data[:10, :10])
        assert sub.traffic.requests == 0
        np.testing.assert_array_equal(sub["b"][:10, :10], data[:10, :10] + 1)


def test_hdf5_single_index_preserved(hierarchy, tmp_path, monkeypatch):
    url, data = hierarchy
    if not url.endswith(".h5"):
        pytest.skip("HDF5 specific test")
    import blosc2.hdf5_source as hdf5_source

    translations = []
    original_scan = hdf5_source.scan_hdf5_index

    def counted(*args, **kwargs):
        translations.append(1)
        return original_scan(*args, **kwargs)

    monkeypatch.setattr(hdf5_source, "scan_hdf5_index", counted)
    snapshot = tmp_path / "h5_snap.b2z"
    with blosc2.RemoteStore(url, cache_dir=tmp_path / "live") as store:
        with store["group/a"] as a:
            np.testing.assert_array_equal(a[:10, :10], data[:10, :10])
        store.save(snapshot)
    assert len(translations) == 1

    translations.clear()
    with blosc2.open(snapshot, deserialize="full") as restored:
        with restored["group/a"] as a, restored["group/b"] as b:
            np.testing.assert_array_equal(a[:10, :10], data[:10, :10])
            np.testing.assert_array_equal(b[:10, :10], data[:10, :10] + 1)
            assert a.src._hdf5_index is b.src._hdf5_index is restored._owner.hdf5_index
    assert len(translations) == 0


def test_hdf5_array_attrs_survive_manifest_and_export(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "attrs.h5"
    with h5py.File(path, "w") as file:
        file.attrs["numbers"] = np.arange(3, dtype="i8")
        file.attrs["labels"] = np.array(["alpha", "beta"], dtype=object)
        file.create_dataset("data", data=np.arange(20, dtype="i4"), chunks=(10,))
    url = "memory://array-attrs.h5"
    fsspec.filesystem("memory").pipe_file(url, path.read_bytes())

    snapshot = tmp_path / "array-attrs.b2z"
    with blosc2.RemoteStore(url, cache_dir=tmp_path / "cache") as store:
        np.testing.assert_array_equal(store.attrs["numbers"], np.arange(3, dtype="i8"))
        np.testing.assert_array_equal(store.attrs["labels"], ["alpha", "beta"])
        store.save(snapshot)

    with blosc2.open(snapshot, deserialize="full") as restored:
        np.testing.assert_array_equal(restored.attrs["numbers"], np.arange(3, dtype="i8"))
        np.testing.assert_array_equal(restored.attrs["labels"], ["alpha", "beta"])


def test_mutability_property_and_inheritance(hierarchy):
    url, _ = hierarchy
    with blosc2.RemoteStore(url) as store:
        assert isinstance(store, blosc2.RemoteObject)
        assert store.mutable is False
        with store["group"] as group, store["group/a"] as array:
            assert isinstance(group, blosc2.RemoteObject)
            assert isinstance(array, blosc2.RemoteObject)
            assert group.mutable is False
            assert array.mutable is False

        store.mutable = True
        assert store.mutable is True
        assert store["group"].mutable is True
        assert store["group/a"].mutable is True

        store["group"].mutable = False
        assert store.mutable is False
        assert store["group"].mutable is False
        assert store["group/a"].mutable is False

        with pytest.raises(TypeError, match="boolean"):
            store.mutable = "invalid"


def test_save_destination_and_budget_validation(hierarchy, tmp_path):
    url, data = hierarchy
    with blosc2.RemoteStore(url, cache_dir=tmp_path / "live") as store:
        with store["group/a"] as a:
            np.testing.assert_array_equal(a[:10, :10], data[:10, :10])
        with pytest.raises(ValueError, match=r"\.b2z extension"):
            store.save(tmp_path / "not_b2z.txt")
        dir_b2z = tmp_path / "somedir.b2z"
        dir_b2z.mkdir()
        with pytest.raises(ValueError, match="directory"):
            store.save(dir_b2z)
        target = tmp_path / "exist.b2z"
        target.write_text("x")
        with pytest.raises(FileExistsError):
            store.save(target)
        store.save(target, overwrite=True)
        assert target.exists()

        with pytest.raises(ValueError, match="inside live cache"):
            store.save(store._owner.disk.path / "nested.b2z")

        store._owner.max_cache_bytes = 10
        with pytest.raises(ValueError, match="exceeds max_cache_bytes"):
            store.save(tmp_path / "exceeded.b2z")


def test_memory_store_save_and_reopen(hierarchy, tmp_path):
    """MEMORY is the default policy; every backend must export through it."""
    import os

    url, data = hierarchy
    with blosc2.RemoteStore(url) as store:
        assert store.cache_policy is blosc2.CachePolicy.MEMORY
        with store["group/a"] as a:
            np.testing.assert_array_equal(a[:10, :10], data[:10, :10])
        retained = store.cache_bytes
        assert retained > 0

        warm = tmp_path / "mem_warm.b2z"
        writable = tmp_path / "mem_mut.b2z"
        cold = tmp_path / "mem_cold.b2z"
        assert store.save(warm) == os.path.abspath(warm)
        store.save(writable, mutable=True)
        store.save(cold, include_cache=False)
        # A cold export references discovery metadata only and must not clear
        # the live cache it was taken from.
        assert store.cache_bytes == retained

    with blosc2.open(warm, deserialize="full") as restored:
        assert restored.is_cache_mutable is False
        assert restored.cache_bytes > 0
        with restored["group/a"] as a:
            restored.traffic.reset()
            np.testing.assert_array_equal(a[:10, :10], data[:10, :10])
            assert restored.traffic.requests == 0
            before = restored.cache_bytes
            np.testing.assert_array_equal(a[20:30, :10], data[20:30, :10])
            assert restored.cache_bytes == before  # misses are transient

    with blosc2.open(writable, deserialize="full") as restored:
        assert restored.is_cache_mutable is True
        with restored["group/a"] as a:
            restored.traffic.reset()
            np.testing.assert_array_equal(a[:10, :10], data[:10, :10])
            assert restored.traffic.requests == 0


def test_cold_artifact_reopens_under_none(hierarchy, tmp_path):
    url, data = hierarchy
    with blosc2.RemoteStore(url, cache_dir=tmp_path / "live") as store:
        with store["group/a"] as a:
            np.testing.assert_array_equal(a[:10, :10], data[:10, :10])
        cold = tmp_path / "cold.b2z"
        warm = tmp_path / "warm.b2z"
        store.save(cold, include_cache=False)
        store.save(warm)

    with blosc2.open(cold, cache_policy=blosc2.CachePolicy.NONE, deserialize="full") as restored:
        assert restored.cache_policy is blosc2.CachePolicy.NONE
        assert restored.cache_bytes == 0
        with restored["group/a"] as a:
            np.testing.assert_array_equal(a[:10, :10], data[:10, :10])

    with pytest.raises(ValueError, match=r"warm RemoteStore artifact with CachePolicy\.NONE"):
        blosc2.open(warm, cache_policy=blosc2.CachePolicy.NONE, deserialize="full")


def test_artifact_reopen_modes_and_policies(hierarchy, tmp_path):
    url, data = hierarchy
    with blosc2.RemoteStore(url, cache_dir=tmp_path / "live") as store:
        with store["group/a"] as a:
            np.testing.assert_array_equal(a[:10, :10], data[:10, :10])
        immutable = tmp_path / "immutable.b2z"
        writable = tmp_path / "writable.b2z"
        store.save(immutable)
        store.save(writable, mutable=True)

    with pytest.raises(ValueError, match="only support modes"):
        blosc2.open(immutable, mode="w", deserialize="full")
    with pytest.raises(ValueError, match="read-only"):
        blosc2.open(immutable, mode="a", deserialize="full")
    with pytest.raises(ValueError, match=r"require CachePolicy\.DISK"):
        blosc2.open(writable, cache_policy=blosc2.CachePolicy.MEMORY, deserialize="full")

    # Neither artifact may be saved over itself, mutable or not.
    with blosc2.open(immutable, deserialize="full") as restored:
        with pytest.raises(ValueError, match="source artifact"):
            restored.save(immutable, overwrite=True)
    with blosc2.open(writable, deserialize="full") as restored:
        with pytest.raises(ValueError, match="source artifact"):
            restored.save(writable, overwrite=True)


def _rewrite_artifact(path, *, compress=False, mutate_manifest=None):
    """Rewrite a .b2z artifact, optionally deflating its leaves or editing its manifest."""
    import zipfile

    with zipfile.ZipFile(path) as zf:
        members = {info.filename: zf.read(info.filename) for info in zf.infolist()}
    embed_bytes = members.pop("embed.b2e")
    if mutate_manifest is not None:
        embed_path = path.parent / "embed.b2e"
        embed_path.write_bytes(embed_bytes)
        embed = blosc2.blosc2_ext.open(str(embed_path), "a", 0)
        manifest = dict(embed.vlmeta["b2remote_manifest"])
        mutate_manifest(manifest)
        embed.vlmeta["b2remote_manifest"] = manifest
        del embed
        members["embed.b2e"] = embed_path.read_bytes()
        embed_path.unlink()
    else:
        members["embed.b2e"] = embed_bytes
    with zipfile.ZipFile(path, "w") as zf:
        for name, content in members.items():
            # embed.b2e stays stored so dispatch still reaches _open_artifact.
            deflated = compress and name != "embed.b2e"
            zf.writestr(
                name,
                content,
                compress_type=zipfile.ZIP_DEFLATED if deflated else zipfile.ZIP_STORED,
            )


@pytest.mark.parametrize("bad_generation", ["absolute", "../escaped", "x" * 32, None])
def test_artifact_generation_validated_before_staging(hierarchy, tmp_path, bad_generation):
    url, _ = hierarchy
    artifact = tmp_path / "generation.b2z"
    with blosc2.RemoteStore(url) as store:
        store.save(artifact, mutable=True)
    if bad_generation == "absolute":
        bad_generation = str(tmp_path / "escaped")
    _rewrite_artifact(artifact, mutate_manifest=lambda m: m.update(generation=bad_generation))
    cache_dir = tmp_path / "destination"
    with pytest.raises(ValueError, match="generation"):
        blosc2.open(artifact, cache_dir=cache_dir, deserialize="full")
    assert not cache_dir.exists()
    assert not (tmp_path / "escaped.b2d").exists()


def test_artifact_extraction_failure_releases_owner(hierarchy, tmp_path, monkeypatch):
    import zipfile

    url, _ = hierarchy
    artifact = tmp_path / "extract.b2z"
    cache_dir = tmp_path / "staged"
    with blosc2.RemoteStore(url) as store:
        store.save(artifact, mutable=True)

    def fail(*args, **kwargs):
        raise OSError("extraction failed")

    with monkeypatch.context() as patch:
        patch.setattr(zipfile.ZipFile, "extractall", fail)
        with pytest.raises(OSError, match="extraction failed"):
            blosc2.open(artifact, cache_dir=cache_dir, deserialize="full")
    assert not list(cache_dir.rglob("active_generation.json"))
    with blosc2.open(artifact, cache_dir=cache_dir, deserialize="full") as reopened:
        assert reopened.is_cache_mutable


def test_artifact_manifest_and_member_validation(hierarchy, tmp_path):
    import shutil

    url, data = hierarchy
    with blosc2.RemoteStore(url, cache_dir=tmp_path / "live") as store:
        with store["group/a"] as a:
            np.testing.assert_array_equal(a[:10, :10], data[:10, :10])
        artifact = tmp_path / "artifact.b2z"
        store.save(artifact)

    def inject_credentials(manifest):
        manifest["source"] = dict(manifest["source"])
        manifest["source"]["urlpath"] = "https://user:pass@example.com/x.b2z"

    bad_url = tmp_path / "bad_url.b2z"
    shutil.copy2(artifact, bad_url)
    _rewrite_artifact(bad_url, mutate_manifest=inject_credentials)
    with pytest.raises(ValueError, match="user information"):
        blosc2.open(bad_url, deserialize="full")

    compressed = tmp_path / "compressed.b2z"
    shutil.copy2(artifact, compressed)
    _rewrite_artifact(compressed, compress=True)
    with pytest.raises(ValueError, match="ZIP_STORED"):
        blosc2.open(compressed, deserialize="full")


def test_save_failure_preserves_destination_and_live_cache(hierarchy, tmp_path, monkeypatch):
    url, data = hierarchy
    with blosc2.RemoteStore(url, cache_dir=tmp_path / "live") as store:
        with store["group/a"] as a:
            np.testing.assert_array_equal(a[:10, :10], data[:10, :10])

        def fail(self, *args, **kwargs):
            raise OSError("export failed")

        destination = tmp_path / "out.b2z"
        destination.write_bytes(b"sentinel")
        with monkeypatch.context() as patch:
            patch.setattr(type(store._owner), "_copy_leaf_carrier", fail)
            with pytest.raises(OSError, match="export failed"):
                store.save(destination, overwrite=True)
        assert destination.read_bytes() == b"sentinel"
        assert not [p for p in tmp_path.iterdir() if p.name.startswith("b2z-export-")]

        fresh = tmp_path / "fresh.b2z"
        with monkeypatch.context() as patch:
            patch.setattr(type(store._owner), "_copy_leaf_carrier", fail)
            with pytest.raises(OSError, match="export failed"):
                store.save(fresh)
        assert not fresh.exists()

        # The live store is still usable after a failed export.
        with store["group/a"] as a:
            np.testing.assert_array_equal(a[:10, :10], data[:10, :10])


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="in-process HTTP servers not supported on Windows",
)
@pytest.mark.network
def test_artifact_reopens_in_fresh_process(tmp_path):
    """A locally transported .b2z must be readable by another interpreter."""
    import functools
    import hashlib
    import http.server
    import subprocess
    import threading

    data = np.arange(600, dtype="int32").reshape(30, 20)
    served = tmp_path / "served"
    served.mkdir()
    tree = served / "hierarchy.b2z"
    with blosc2.TreeStore(tree, mode="w", threshold=0) as root:
        root["/group/a"] = blosc2.asarray(data, chunks=(10, 10), blocks=(5, 5))

    class Ranged(http.server.SimpleHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *args):
            pass

        def do_GET(self):
            span = self.headers.get("Range")
            if not span:
                return super().do_GET()
            body = (served / self.path.lstrip("/")).read_bytes()
            first, _, last = span.removeprefix("bytes=").partition("-")
            if not first:
                first, last = max(0, len(body) - int(last)), len(body) - 1
            else:
                first, last = int(first), int(last) if last else len(body) - 1
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {first}-{last}/{len(body)}")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(last - first + 1))
            self.send_header("ETag", hashlib.sha256(body).hexdigest())
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body[first : last + 1])
            return None

        def do_HEAD(self):
            body = (served / self.path.lstrip("/")).read_bytes()
            self.send_response(200)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("ETag", hashlib.sha256(body).hexdigest())
            self.send_header("Connection", "close")
            self.end_headers()

    handler = functools.partial(Ranged, directory=str(served))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/{tree.name}"
        with blosc2.RemoteStore(url, cache_dir=tmp_path / "live") as store:
            with store["group/a"] as a:
                np.testing.assert_array_equal(a[:10, :10], data[:10, :10])
            artifact = tmp_path / "snapshot.b2z"
            store.save(artifact)
        script = (
            "import sys\n"
            "import numpy as np\n"
            "import blosc2\n"
            "with blosc2.open(sys.argv[1]) as store:\n"
            "    with store['group/a'] as a:\n"
            "        print(int(np.asarray(a[:10, :10]).sum()))\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", script, str(artifact)],
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        )
    finally:
        server.shutdown()
        server.server_close()
    assert int(result.stdout.strip()) == int(data[:10, :10].sum())


@pytest.mark.parametrize("remote", [False, True])
def test_materialize_preserves_metadata_and_expression_indexes(tmp_path, remote):
    source = tmp_path / "materialize-metadata.b2z"
    data = blosc2.arange(8, meta={"units": "metres"})
    data.attrs["description"] = "distance"
    with blosc2.TreeStore(source, mode="w", _c_api=False) as tree:
        tree["array"] = data
        tree["table"] = blosc2.CTable(NestedIndexedRow, [(i,) for i in range(8)], create_summary_index=False)
        table = tree["table"]
        table.create_index(expression="value * 2", kind="full", name="double")
        table.create_index("value", kind="summary", granularity="chunk", name="values")
        table.close()
    if remote:
        url = f"memory://{tmp_path.name}-materialize-metadata.b2z"
        fsspec.filesystem("memory").pipe(url, source.read_bytes())
        store = blosc2.RemoteStore(url)
    else:
        store = blosc2.TreeStore(source, mode="r", _c_api=False)
    destination = tmp_path / "materialized.b2z"
    with store:
        store.materialize(destination)
    with blosc2.open(destination, deserialize="full", _c_api=False) as tree:
        array = tree["array"]
        assert array.schunk.meta["units"] == "metres"
        assert array.attrs["description"] == "distance"
        np.testing.assert_array_equal(array[:], np.arange(8))
        table = tree["table"]
        assert table.index(expression="value * 2").name == "double"
        assert table.index("value").name == "values"
        assert set(table.index("value").descriptor["levels"]) == {"chunk"}
        np.testing.assert_array_equal(table.where("value * 2 >= 10")["value"][:], [5, 6, 7])
        table.close()


@pytest.mark.parametrize(
    "row_counts",
    [(65, 33), pytest.param((5000, 3000), marks=pytest.mark.heavy)],
    ids=["small", "large"],
)
def test_materialize_table_reads_bounded_row_batches(tmp_path, monkeypatch, row_counts):
    from blosc2 import store_materialize

    fixed_rows, payload_rows = row_counts
    batch_rows = 32 if fixed_rows == 65 else 2048
    monkeypatch.setattr(store_materialize, "TABLE_BATCH_ROWS", batch_rows)

    @dataclasses.dataclass
    class Payload:
        value: bytes = blosc2.field(blosc2.vlbytes(batch_rows=16 if fixed_rows == 65 else 128))

    source = tmp_path / "large-table.b2z"
    with blosc2.TreeStore(source, mode="w", _c_api=False) as tree:
        tree["table"] = blosc2.CTable(
            NestedIndexedRow, [(i,) for i in range(fixed_rows)], create_summary_index=False
        )
        tree["batch"] = blosc2.CTable(
            Payload, [(bytes([i % 251]),) for i in range(payload_rows)], create_summary_index=False
        )
    url = f"memory://{tmp_path.name}-large-table.b2z"
    fsspec.filesystem("memory").pipe(url, source.read_bytes())

    def no_full_copy(*args, **kwargs):
        raise AssertionError("materialization must not copy the whole table into memory")

    reads = []
    original_getitem = blosc2.CTable.__getitem__

    def bounded_getitem(table, item):
        if isinstance(item, slice):
            reads.append((item.start, min(item.stop, len(table))))
            assert item.stop - item.start <= batch_rows
        return original_getitem(table, item)

    with blosc2.RemoteStore(url) as store:
        with monkeypatch.context() as patch:
            patch.setattr(blosc2.CTable, "copy", no_full_copy)
            patch.setattr(blosc2.CTable, "__getitem__", bounded_getitem)
            store.materialize(tmp_path / "bounded-table.b2d")
    assert sum(hi - lo for lo, hi in reads) == fixed_rows + payload_rows
    assert len(reads) > 2
    with blosc2.open(tmp_path / "bounded-table.b2d", deserialize="full", _c_api=False) as tree:
        with tree["table"] as table:
            np.testing.assert_array_equal(table["value"][:], np.arange(fixed_rows))
        with tree["batch"] as table:
            assert len(table) == payload_rows
            assert table["value"][0] == b"\x00"
            assert table["value"][payload_rows - 1] == bytes([(payload_rows - 1) % 251])


def test_nested_reference_preserves_batch_cache(tmp_path):
    @dataclasses.dataclass
    class Payload:
        value: bytes = blosc2.field(blosc2.vlbytes(batch_rows=1))

    value = np.random.default_rng(1).bytes(128_000)
    source = tmp_path / "batch-source.b2z"
    with blosc2.TreeStore(source, mode="w", threshold=0, _c_api=False) as tree:
        tree["table"] = blosc2.CTable(Payload, [(value,)], create_summary_index=False)
    fs = fsspec.filesystem("memory")
    source_url = f"memory://{tmp_path.name}-batch-source.b2z"
    fs.pipe(source_url, source.read_bytes())
    host = tmp_path / "batch-host.b2z"
    with blosc2.RemoteStore(source_url) as remote, blosc2.TreeStore(host, mode="w") as tree:
        tree["linked"] = remote
    host_url = f"memory://{tmp_path.name}-batch-host.b2z"
    fs.pipe(host_url, host.read_bytes())
    snapshot = tmp_path / "batch-snapshot.b2z"
    with blosc2.RemoteStore(host_url) as root:
        with root["linked/table"] as table:
            assert table["value"][0] == value
        retained = root.cache_bytes
        root.save(snapshot)
    fs.rm(source_url)
    fs.rm(host_url)
    with blosc2.open(snapshot, deserialize="full") as root:
        with root["linked/table"] as table:
            assert root.cache_bytes == retained
            assert table["value"][0] == value
            assert root.traffic.requests == 0


def test_shared_generation_reload_replaces_batch_and_linked_owners(tmp_path):
    @dataclasses.dataclass
    class Payload:
        value: bytes = blosc2.field(blosc2.vlbytes(batch_rows=1))

    source = tmp_path / "generation-source.b2z"
    with blosc2.TreeStore(source, mode="w", threshold=0, _c_api=False) as tree:
        tree["table"] = blosc2.CTable(Payload, [(b"old",)], create_summary_index=False)
    fs = fsspec.filesystem("memory")
    source_url = f"memory://{tmp_path.name}-generation-source.b2z"
    fs.pipe(source_url, source.read_bytes())
    with blosc2.open(
        source_url, cache_dir=tmp_path / "leaf-cache", shared_cache=True, deserialize="full"
    ) as root:
        with root["table"] as table:
            assert table["value"][0] == b"old"
        old_batch = next(iter(root._owner.batch_caches.values()))
        with root._owner.disk.guard():
            manifest = root._owner.disk.load()
            manifest["generation"] = "b" * 32
            root._owner.disk.publish(manifest)
        with root._owner.lock:
            pass
        assert all(cache is not old_batch for cache in root._owner.batch_caches.values())

    host = tmp_path / "generation-host.b2z"
    with blosc2.RemoteStore(source_url) as linked, blosc2.TreeStore(host, mode="w") as tree:
        tree["linked"] = linked
    host_url = f"memory://{tmp_path.name}-generation-host.b2z"
    fs.pipe(host_url, host.read_bytes())

    with blosc2.open(host_url, cache_dir=tmp_path / "cache", shared_cache=True, deserialize="full") as root:
        with root["linked/table"] as table:
            assert table["value"][0] == b"old"
        old_linked = root._owner.linked_stores["linked"]._owner
        old_batch = next(iter(old_linked.batch_caches.values()))
        with root._owner.disk.guard():
            manifest = root._owner.disk.load()
            manifest["generation"] = "a" * 32
            root._owner.disk.publish(manifest)
        with root._owner.lock:
            pass
        assert not root._owner.linked_stores
        assert old_linked._closed
        assert all(cache is not old_batch for cache in old_linked.batch_caches.values())
