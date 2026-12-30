"""Read-only CTable access through fsspec-backed B2Z archives."""

from __future__ import annotations

import dataclasses
import io
import itertools
import json
import os
import pathlib
import zipfile

import numpy as np
import pytest
from utf8_compat import needs_utf8, utf8_spec

import blosc2

fsspec = pytest.importorskip("fsspec")


@dataclasses.dataclass
class Row:
    x: int = blosc2.field(blosc2.int64(null_storage="mask"))
    vec: np.ndarray = blosc2.field(  # noqa: RUF009
        blosc2.ndarray((2,), dtype=blosc2.float32())
    )
    tag: str = blosc2.field(blosc2.string(max_length=8), default="")


@dataclasses.dataclass
class IndexedRow:
    x: int = blosc2.field(blosc2.int64(), chunks=(256,), blocks=(64,))
    y: int = blosc2.field(blosc2.int64(), chunks=(256,), blocks=(64,))


def remote_table_url(tmp_path, table, name="table"):
    path = tmp_path / f"{name}.b2z"
    table.to_b2z(path)
    url = f"memory://{tmp_path.name}-{name}.b2z"
    fsspec.filesystem("memory").pipe(url, path.read_bytes())
    return url


@pytest.mark.parametrize("text_spec", [pytest.param(utf8_spec(), marks=needs_utf8), blosc2.vlstring()])
def test_preview_opens_only_visible_columns(tmp_path, monkeypatch, text_spec):
    @dataclasses.dataclass
    class WideRow:
        left: int
        hidden: list[int] = blosc2.field(blosc2.list(blosc2.int64()))  # noqa: RUF009
        note: str = blosc2.field(text_spec)
        right: int = 0

    local = blosc2.CTable(WideRow, [(1, [2, 3], "note", 4)])
    url = remote_table_url(tmp_path, local)
    with blosc2.open(url) as table:
        for name in table.col_names:
            assert table._col_dtype(name) == getattr(local._cols[name], "dtype", None)
        storage = table._remote_read_storage()
        original = storage.open_columns
        opened = []

        def open_columns(table, names, load):
            # Width fitting must leave opening to the concurrent reader.
            assert not dict.keys(table._cols)
            opened.extend(names)
            return original(table, names, load)

        monkeypatch.setattr(storage, "open_columns", open_columns)
        result = table.to_string(max_rows=10, max_width=60)
        assert "left" in result
        assert "right" in result
        assert "hidden" not in result
        assert "note" not in result
        assert opened == ["left", "right"]
        assert set(dict.keys(table._cols)) == {"left", "right"}


def test_reopen_root_table_artifact(tmp_path):
    url = remote_table_url(tmp_path, blosc2.CTable(Row, [(1, [2, 3], "one")]))
    artifact = tmp_path / "remote-table.b2z"
    with blosc2.RemoteCTable(url) as table:
        table.save(artifact)
    with blosc2.RemoteCTable(artifact) as reopened:
        assert reopened.x[:] == [1]


def test_remote_ctable_shared_seed_restores_batch_payload(tmp_path, monkeypatch):
    @dataclasses.dataclass
    class BatchRow:
        text: str = blosc2.field(blosc2.vlstring(batch_rows=2))

    url = remote_table_url(
        tmp_path, blosc2.CTable(BatchRow, [("one",), ("two",)], create_summary_index=False)
    )
    artifact = tmp_path / "warm.b2z"
    with blosc2.RemoteCTable(url, cache_dir=tmp_path / "creator") as table:
        assert table.text[:] == ["one", "two"]
        table.save(artifact)

    from blosc2.b2z_source import B2ZBatchSource

    with blosc2.RemoteCTable.with_sparse_cache(url, tmp_path / "shared", carrier=artifact) as table:
        source = table._remote_storage()._owner.disk.source
        monkeypatch.setattr(
            B2ZBatchSource,
            "get_chunk",
            lambda *args: pytest.fail("warm batch fetched from source"),
        )
        assert table.text[:] == ["one", "two"]
    removed, remaining = blosc2.RemoteStore.trim_sparse_cache(tmp_path / "shared", source, 0)
    assert removed
    assert remaining == 0
    with blosc2.RemoteStore.with_sparse_cache(url, tmp_path / "shared") as store:
        with monkeypatch.context() as patch:
            patch.setattr(
                type(fsspec.filesystem("memory")),
                "cat_file",
                lambda *args, **kwargs: pytest.fail("cached-only read contacted source"),
            )
            hit, value = store.read_cached_table(lambda runtime: runtime[""].text[:])
        assert not hit
        assert value is None

    def deny_batch(source):
        assert source.dataset.endswith("_cols/text")
        raise ValueError("batch exceeds limit")

    with blosc2.RemoteCTable(url, _batch_validator=deny_batch) as table:
        with pytest.raises(ValueError, match="batch exceeds limit"):
            table.text[:]


def test_remote_ctable_carrier_column_authorizes_before_open(tmp_path, monkeypatch):
    from types import SimpleNamespace

    source = tmp_path / "column.b2nd"
    blosc2.asarray(np.array([1, 2], dtype="i8"), urlpath=source)
    fs = fsspec.filesystem("memory")
    column_url = f"memory://{tmp_path.name}-column.b2nd"
    fs.pipe_file(column_url, source.read_bytes())
    carrier = tmp_path / "carrier.b2nd"
    with blosc2.RemoteArray(column_url) as array:
        array.save(carrier)
    destinations = []

    def deny(url):
        destinations.append(url)
        raise PermissionError("secondary source denied")

    raw = blosc2.ndarray_from_cframe(carrier.read_bytes(), copy=True)
    owner = SimpleNamespace(filesystem_resolver=deny)
    with pytest.raises(PermissionError, match="secondary source denied"):
        blosc2.RemoteArray._from_carrier_with_owner(raw, owner, "x")
    assert destinations == [column_url]


def pytables_hdf5_url(
    name="pytables-table.h5",
    *,
    indexed=False,
    indexed_field="id",
    index_dtype="u8",
    indexed_rows=21,
    padding=0,
):
    h5py = pytest.importorskip("h5py")
    rows = [(1, 1.5, b"one"), (2, 2.5, b"two"), (3, 3.5, b"three")]
    if indexed:
        rows = [
            (value, value + 0.5, str(value).encode())
            for value in np.random.default_rng(4).permutation(indexed_rows)
        ]
    data = np.array(rows, dtype=[("id", "<i4"), ("value", "<f8"), ("label", "S8")])
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as h5file:
        table = h5file.create_dataset("table", data=data, chunks=(2,))
        table.attrs["CLASS"] = np.bytes_(b"TABLE")
        table.attrs["VERSION"] = np.bytes_(b"2.7")
        table.attrs["NROWS"] = np.int64(len(data))
        table.attrs["TITLE"] = np.bytes_(b"example")
        table.attrs["owner"] = "test"
        for index, field in enumerate(data.dtype.names):
            table.attrs[f"FIELD_{index}_NAME"] = np.bytes_(field.encode())
        if indexed:
            group = h5file.create_group(f"_i_table/{indexed_field}")
            group.attrs["CLASS"] = np.bytes_(b"INDEX")
            group.attrs["DIRTY"] = np.int32(0)
            group.attrs["slicesize"] = np.uint32(16)
            group.attrs["chunksize"] = np.uint32(8)
            group.attrs["optlevel"] = np.int32(6)
            group.attrs["is_csi"] = np.uint8(0)
            regular = len(data) // 16 * 16
            regular_order = np.argsort(data[indexed_field][:regular].reshape(-1, 16), axis=1, kind="stable")
            regular_values = np.take_along_axis(
                data[indexed_field][:regular].reshape(-1, 16), regular_order, axis=1
            )
            offsets = np.arange(0, regular, 16)[:, None]
            tail_order = np.argsort(data[indexed_field][regular:], kind="stable")
            group.create_dataset("sorted", data=regular_values, chunks=(1, 16) if padding else None)
            group.create_dataset(
                "indices",
                data=(regular_order + offsets).astype(index_dtype),
                chunks=(1, 16) if padding else None,
            )
            sorted_lr = group.create_dataset(
                "sortedLR", data=data[indexed_field][regular:][tail_order], chunks=(1,) if padding else None
            )
            indices_lr = group.create_dataset(
                "indicesLR",
                data=(tail_order + regular).astype(index_dtype),
                chunks=(1,) if padding else None,
            )
            sorted_lr.attrs["nelements"] = np.int32(len(tail_order))
            indices_lr.attrs["nelements"] = np.int32(len(tail_order))
        if padding:
            h5file.create_dataset("padding", data=np.zeros(padding, dtype="u1"))
    url = f"memory://{name}"
    fsspec.filesystem("memory").pipe(url, buffer.getvalue())
    return url, data


def test_remote_pytables_table_scan_and_shared_records():
    url, data = pytables_hdf5_url()
    with blosc2.RemoteCTable(url, dataset="table", cache_policy=blosc2.CachePolicy.MEMORY) as table:
        assert table.col_names == ["id", "value", "label"]
        np.testing.assert_array_equal(table.id[:], data["id"])
        np.testing.assert_array_equal(table.where("id >= 2").label[:], data["label"][1:])
        assert table.attrs["owner"] == "test"
        assert table.attrs["TITLE"] == b"example"
        assert table._cols["id"].records is table._cols["label"].records
        assert sum(isinstance(array, blosc2.RemoteArray) for array in table._storage._arrays) == 1
        assert table.nbytes == data.nbytes + len(data)
        assert table.cbytes == 0
        sliced = table.slice(1, 3)
        np.testing.assert_array_equal(sliced.label[:], data["label"][1:3])


def test_remote_pytables_info_omits_shared_column_sizes(tmp_path):
    url, data = pytables_hdf5_url("pytables-info.h5", indexed=True)
    with blosc2.RemoteCTable(url, dataset="table", cache_dir=tmp_path) as table:
        for read in (False, True):
            if read:
                np.testing.assert_array_equal(table.id[:], data["id"])
            info = dict(table.info_items)
            assert info["cbytes"] == info["cratio"] == "n/a"
            assert "nbytes" in info
            for name, summary in info["columns"].items():
                assert "cbytes" not in repr(summary)
                assert "cratio" not in repr(summary)
                column_info = dict(table[name].info_items)
                assert "cbytes" not in column_info
                assert "cratio" not in column_info
                assert "nbytes" in column_info
            assert info["indexes"]["id"] == "[opsi]"
            assert getattr(table, "_cached_index_catalog", None) is None
        np.testing.assert_array_equal(table.where("id < 3").id[:], data["id"][data["id"] < 3])


def test_remote_pytables_full_index_is_native_opsi(monkeypatch):
    from blosc2 import hdf5_source

    scans = []
    scan = hdf5_source.scan_hdf5_allocations_many

    def count_scan(*args, **kwargs):
        scans.append(args[1])
        return scan(*args, **kwargs)

    monkeypatch.setattr(hdf5_source, "scan_hdf5_allocations_many", count_scan)
    url, data = pytables_hdf5_url(
        "pytables-batched-allocations.h5", indexed=True, indexed_rows=2049, padding=9 << 20
    )
    with blosc2.RemoteCTable(url, dataset="table", cache_policy=blosc2.CachePolicy.MEMORY) as table:
        descriptor = table._get_index_catalog()["id"]
        assert descriptor["kind"] == "opsi"
        assert descriptor["opsi"]["values_path"] is None
        paths = table._storage._owner.hdf5_index["datasets"]["table"]["pytables_indexes"]["id"]
        assert scans == [[paths[key] for key in ("sorted", "indices", "sortedLR", "indicesLR")]]
        expected = data["label"][(data["id"] >= 5) & (data["id"] < 9)]
        np.testing.assert_array_equal(table.where("(id >= 5) & (id < 9)").label[:], expected)


def test_remote_pytables_index_merged_ranges():
    url, data = pytables_hdf5_url(
        "pytables-merged-index.h5", indexed=True, indexed_rows=2049, padding=9 << 20
    )
    with blosc2.RemoteCTable(url, dataset="table") as table:
        owner = table._storage._owner
        owner.ensure_pytables_indexes("table")
        for path in owner.hdf5_index["datasets"]["table"]["pytables_indexes"]["id"].values():
            if isinstance(path, str):
                owner.ensure_hdf5_allocations(path)
        table.traffic.reset()
        assert table._get_index_catalog()["id"]["kind"] == "opsi"
        assert table.traffic.requests <= 2
        np.testing.assert_array_equal(table.where("id < 3").id[:], data["id"][data["id"] < 3])


def test_remote_pytables_light_index_falls_back_to_scan():
    url, data = pytables_hdf5_url("pytables-light.h5", indexed=True, index_dtype="u1")
    with blosc2.RemoteCTable(url, dataset="table") as table:
        assert table._get_index_catalog() == {}
        np.testing.assert_array_equal(table.where("id < 3").id[:], data["id"][data["id"] < 3])


@pytest.mark.parametrize("shared_cache", [False, True])
def test_open_dispatches_remote_pytables_table(tmp_path, shared_cache):
    url, data = pytables_hdf5_url(f"{tmp_path.name}-open-pytables.h5")
    cache = tmp_path / "cache"

    with blosc2.open(url, lazy=True, cache_dir=cache, shared_cache=shared_cache) as store:
        assert isinstance(store, blosc2.RemoteStore)
        assert "table" in store

    for target, options in ((url, {"dataset": "table"}), (url + "::table", {})):
        with blosc2.open(target, lazy=True, cache_dir=cache, shared_cache=shared_cache, **options) as table:
            assert isinstance(table, blosc2.RemoteCTable)
            np.testing.assert_array_equal(table["id"][:], data["id"])
            assert "RemoteCTable" in str(table.info)


def test_open_remote_pytables_table_uses_one_cache_directory(tmp_path):
    name = f"{tmp_path.name}-one-cache.h5"
    url, data = pytables_hdf5_url(name, indexed=True)
    cache = tmp_path / "cache"

    with blosc2.open(url + "::table", cache_dir=cache) as table:
        np.testing.assert_array_equal(table.where("id < 3").id[:], data["id"][data["id"] < 3])
    with blosc2.open(url + "::table", cache_dir=cache) as table:
        assert table.traffic.requests == 0
    assert len(list(cache.glob(f"{name}--*"))) == 1


@pytest.mark.parametrize("shared_cache", [False, True])
def test_open_dispatches_remote_pytables_table_with_json_sidecar(monkeypatch, tmp_path, shared_cache):
    import blosc2.hdf5_source as hdf5_source

    url, data = pytables_hdf5_url("pytables-sidecar.h5", indexed=True)
    sidecar = "memory://pytables-sidecar.json"
    fsspec.filesystem("memory").pipe(sidecar, json.dumps(blosc2.scan_hdf5_index(url)).encode())
    monkeypatch.setattr(
        hdf5_source,
        "scan_hdf5_index",
        lambda *args, **kwargs: pytest.fail("explicit sidecar must skip source discovery"),
    )
    with blosc2.open(
        url + "::table", hdf5_index=sidecar, cache_dir=tmp_path / "cache", shared_cache=shared_cache
    ) as table:
        assert isinstance(table, blosc2.RemoteCTable)
        np.testing.assert_array_equal(table.id[:], data["id"])
        assert table._get_index_catalog()["id"]["kind"] == "opsi"
    with blosc2.RemoteCTable(url, dataset="table", hdf5_index=sidecar) as table:
        np.testing.assert_array_equal(table.id[:], data["id"])


def test_small_remote_pytables_file_is_retained():
    url, _ = pytables_hdf5_url("pytables-retained.h5", indexed=True, indexed_rows=2049)
    with blosc2.open(url + "::table") as table:
        assert table.traffic.requests == 1
        str(table)
        table._get_index_catalog()
        assert table.traffic.requests == 1


def test_pytables_source_cache_survives_reopen_and_failed_refresh(tmp_path, monkeypatch):
    import blosc2.hdf5_source as hs

    url, data = pytables_hdf5_url("pytables-disk-source.h5", indexed=True)
    with blosc2.open(url + "::table", cache_dir=tmp_path) as table:
        # Discovery alone must leave the source available for later index conversion.
        assert table.traffic.requests == 1
    with blosc2.RemoteCTable(url, dataset="table", cache_dir=tmp_path) as table:
        repr(table.info)
        assert table._get_index_catalog()["id"]["kind"] == "opsi"
        np.testing.assert_array_equal(table.id[:], data["id"])
        assert table.traffic.requests == 0
        path = hs.hdf5_source_cache_path(url, tmp_path)
        before = hs.load_hdf5_source_cache(path)
        owner = table._storage._owner
        generation = owner.generation

        def fail(*args, **kwargs):
            raise OSError("refresh failed")

        with monkeypatch.context() as patch:
            patch.setattr(hs, "scan_hdf5_index", fail)
            with pytest.raises(OSError, match="refresh failed"):
                table.refresh()
        assert owner.generation == generation
        assert hs.load_hdf5_source_cache(path) == before
        np.testing.assert_array_equal(table.id[:], data["id"])


def test_remote_pytables_fixed_string_full_index():
    url, data = pytables_hdf5_url("pytables-string-index.h5", indexed=True, indexed_field="label")
    with blosc2.RemoteCTable(url, dataset="table") as table:
        assert table._get_index_catalog()["label"]["kind"] == "opsi"
        np.testing.assert_array_equal(
            table.where(table.label == b"5").id[:], data["id"][data["label"] == b"5"]
        )


def test_remote_pytables_index_disk_cache_reuse(tmp_path):
    url, _ = pytables_hdf5_url("pytables-disk-index.h5", indexed=True)
    options = {"dataset": "table", "cache_policy": blosc2.CachePolicy.DISK, "cache_dir": tmp_path}
    with blosc2.RemoteCTable(url, **options) as table:
        descriptor = table._get_index_catalog()["id"]
        marker = pathlib.Path(descriptor["opsi"]["values_path"]).parent / "complete.json"
        assert marker.is_file()

    with blosc2.RemoteCTable(url, **options) as table:
        table.traffic.reset()
        descriptor = table._get_index_catalog()["id"]
        assert descriptor["persistent"]
        assert table.traffic.requests == 0


def test_remote_pytables_incomplete_index_import_is_rebuilt(tmp_path):
    url, data = pytables_hdf5_url("pytables-interrupted-index.h5", indexed=True)
    options = {"dataset": "table", "cache_policy": blosc2.CachePolicy.DISK, "cache_dir": tmp_path}
    with blosc2.RemoteCTable(url, **options) as table:
        descriptor = table._get_index_catalog()["id"]
        values_path = pathlib.Path(descriptor["opsi"]["values_path"])
        marker = values_path.parent / "complete.json"
    marker.write_text("interrupted")
    values_path.unlink()

    with blosc2.RemoteCTable(url, **options) as table:
        descriptor = table._get_index_catalog()["id"]
        assert pathlib.Path(descriptor["opsi"]["values_path"]).is_file()
        np.testing.assert_array_equal(table.where("id < 3").id[:], data["id"][data["id"] < 3])


def test_remote_pytables_source_change_requires_refresh(tmp_path):
    name = "pytables-changing-index.h5"
    url, _ = pytables_hdf5_url(name, indexed=True)
    options = {"dataset": "table", "cache_policy": blosc2.CachePolicy.DISK, "cache_dir": tmp_path}
    with blosc2.RemoteCTable(url, **options) as table:
        table._get_index_catalog()
        generation = table._storage._owner.generation

    url, data = pytables_hdf5_url(name, indexed=True, indexed_rows=25)
    with blosc2.RemoteCTable(url, **options) as table:
        assert table._storage._owner.generation == generation
        assert len(table) != 25
        table.refresh()
        assert table._storage._owner.generation != generation
        assert len(table) == 25
        np.testing.assert_array_equal(table.where("id >= 22").id[:], data["id"][data["id"] >= 22])


def indexed_remote_table_url(tmp_path, kind, *, name=None, rows=1000, **kwargs):
    name = name or f"indexed-{kind}"
    path = tmp_path / f"{name}.b2z"
    with blosc2.CTable(
        IndexedRow,
        [(i, rows - i) for i in range(rows)],
        urlpath=path,
        mode="w",
        create_summary_index=False,
    ) as table:
        table.create_index("x", kind=kind, **kwargs)
    url = f"memory://{tmp_path.name}-{name}.b2z"
    fsspec.filesystem("memory").pipe(url, path.read_bytes())
    return url, path


def test_remote_scalar_index_catalog_is_lazy_and_resolvable(tmp_path):
    from blosc2.indexing import _open_level_summary_handle

    url, path = indexed_remote_table_url(tmp_path, "summary", granularity="block")
    with blosc2.RemoteCTable(url) as remote:
        opened = len(remote._remote_storage()._arrays)
        catalog = remote._get_index_catalog()
        assert catalog["x"]["kind"] == "summary"
        assert catalog["x"]["levels"]["block"]["path"].startswith("remote-index://")
        assert len(remote._remote_storage()._arrays) == opened
        column = remote._cols["x"]
        summaries = _open_level_summary_handle(column, catalog["x"], "block")
        assert summaries.shape[0] > 0

    with blosc2.open(path) as local:
        np.testing.assert_array_equal(local[local.x < 3].y[:], [1000, 999, 998])


@pytest.mark.parametrize("granularity", ["chunk", "block"])
def test_remote_summary_index_prunes_queries(tmp_path, granularity):
    url, _ = indexed_remote_table_url(
        tmp_path, "summary", name=f"summary-{granularity}", granularity=granularity
    )
    with blosc2.RemoteCTable(url) as remote:
        indexed = remote[remote.x < 10].y[:]
        np.testing.assert_array_equal(indexed, np.arange(1000, 990, -1))
        assert any("_indexes/x/summary." in (array.dataset or "") for array in remote._storage._arrays)


@pytest.mark.parametrize("policy", [blosc2.CachePolicy.NONE, blosc2.CachePolicy.MEMORY])
@pytest.mark.usefixtures("b2z_range_reads")
def test_remote_summary_single_payload_request_and_cache(tmp_path, policy):
    from blosc2.indexing import _open_level_summary_handle

    url, _ = indexed_remote_table_url(tmp_path, "summary", granularity="block")
    with blosc2.RemoteCTable(url, cache_policy=policy) as remote:
        descriptor = remote._get_index_catalog()["x"]
        column = remote._cols["x"]
        remote.traffic.reset()
        summary = _open_level_summary_handle(column, descriptor, "block")
        assert remote.traffic.requests == 1  # sidecar frame metadata
        remote.traffic.reset()
        expected = summary[:]
        assert remote.traffic.requests == (1 if policy is blosc2.CachePolicy.NONE else 0)
        remote.traffic.reset()
        np.testing.assert_array_equal(summary[:], expected)
        assert remote.traffic.requests == (1 if policy is blosc2.CachePolicy.NONE else 0)


def test_remote_summary_warm_reference_and_sparse_cache(tmp_path):
    from blosc2.indexing import _SIDECAR_HANDLE_CACHE, _open_level_summary_handle

    url, _ = indexed_remote_table_url(tmp_path, "summary", granularity="block")
    artifact = tmp_path / "summary-reference.b2z"
    with blosc2.RemoteCTable(url, cache_policy=blosc2.CachePolicy.MEMORY) as remote:
        descriptor = remote._get_index_catalog()["x"]
        summary = _open_level_summary_handle(remote._cols["x"], descriptor, "block")
        expected = summary[:]
        remote.save(artifact)
        assert any(handle is summary for handle in _SIDECAR_HANDLE_CACHE.values())

    assert all(handle is not summary for handle in _SIDECAR_HANDLE_CACHE.values())

    with blosc2.open(artifact) as reopened:
        descriptor = reopened._get_index_catalog()["x"]
        summary = _open_level_summary_handle(reopened._cols["x"], descriptor, "block")
        reopened.traffic.reset()
        np.testing.assert_array_equal(summary[:], expected)
        assert reopened.traffic.requests == 0

    cache = tmp_path / "summary-sparse-cache"
    with blosc2.RemoteCTable.with_sparse_cache(url, cache) as first:
        descriptor = first._get_index_catalog()["x"]
        summary = _open_level_summary_handle(first._cols["x"], descriptor, "block")
        np.testing.assert_array_equal(summary[:], expected)
    with blosc2.RemoteCTable.with_sparse_cache(url, cache) as second:
        descriptor = second._get_index_catalog()["x"]
        summary = _open_level_summary_handle(second._cols["x"], descriptor, "block")
        second.traffic.reset()
        np.testing.assert_array_equal(summary[:], expected)
        assert second.traffic.requests == 0

    with blosc2.RemoteCTable(url, cache_policy=blosc2.CachePolicy.MEMORY) as refreshed:
        descriptor = refreshed._get_index_catalog()["x"]
        old_summary = _open_level_summary_handle(refreshed._cols["x"], descriptor, "block")
        refreshed.refresh()
        with pytest.raises(RuntimeError, match=r"stale|closed"):
            old_summary[:]


def test_sparse_cache_storage_options_partition(tmp_path):
    url = remote_table_url(
        tmp_path, blosc2.CTable(IndexedRow, [(1, 2)], create_summary_index=False), "options"
    )
    cache = tmp_path / "cache"
    for endpoint in ("one", "two"):
        with blosc2.RemoteCTable.with_sparse_cache(
            url, cache, storage_options={"endpoint": endpoint}
        ) as table:
            assert table["x"][0] == 1
    assert len([path for path in cache.iterdir() if path.is_dir()]) == 2


@pytest.mark.parametrize(("expression", "expected"), [("x == 7", [4993]), ("x == 5000", [])])
def test_remote_full_index_selective_lookup(tmp_path, expression, expected):
    url, _ = indexed_remote_table_url(tmp_path, "full", rows=5000)
    with blosc2.RemoteCTable(url, cache_policy=blosc2.CachePolicy.MEMORY) as remote:
        result = remote.where(expression).y[:]
        np.testing.assert_array_equal(result, expected)
        datasets = [array.dataset or "" for array in remote._storage._arrays]
        assert any("_indexes/x/full.values" in path for path in datasets)
        assert any("_indexes/x/full.positions" in path for path in datasets)


@pytest.mark.parametrize("kind", ["partial", "opsi", "bucket"])
def test_remote_positional_index_lookup(tmp_path, kind, monkeypatch):
    from blosc2.storage_readers import StorageReader

    reads = []
    original = StorageReader.read

    def spy(self, indices):
        reads.append(len(indices))
        return original(self, indices)

    monkeypatch.setattr(StorageReader, "read", spy)
    rows = 1025  # Five 256-row chunks, with a partial final chunk.
    url, _ = indexed_remote_table_url(tmp_path, kind, rows=rows)
    with blosc2.RemoteCTable(url, cache_policy=blosc2.CachePolicy.MEMORY) as remote:
        np.testing.assert_array_equal(remote.where("x == 7").y[:], [rows - 7])
        if kind == "bucket":
            assert reads
            assert max(reads) <= 256
        np.testing.assert_array_equal(remote.where("x == 0").y[:], [rows])
        # Cross a chunk boundary, and check the partial tail and an empty result.
        np.testing.assert_array_equal(remote.where("(x >= 255) & (x < 258)").y[:], [770, 769, 768])
        np.testing.assert_array_equal(remote.where("x == 1024").y[:], [1])
        np.testing.assert_array_equal(remote.where("x == 1025").y[:], [])
        assert any(f"_indexes/x/{kind}." in (array.dataset or "") for array in remote._storage._arrays)


def test_remote_full_index_merges_incremental_runs(tmp_path):
    from blosc2.ctable_indexing import _CTableBuildProxy
    from blosc2.indexing import (
        _DATA_CACHE,
        _DESCRIPTOR_OWNERS,
        _IN_MEMORY_INDEXES,
        _SIDECAR_HANDLE_CACHE,
        _store_full_run_descriptor,
    )

    path = tmp_path / "full-runs.b2z"
    with blosc2.CTable(
        IndexedRow,
        [(i, 1000 - i) for i in range(1000)],
        urlpath=path,
        mode="w",
        create_summary_index=False,
    ) as table:
        table.create_index("x", kind="full")
        descriptor = table._get_index_catalog()["x"]
        table.extend([(1000 + i, -i) for i in range(4)])
        proxy = _CTableBuildProxy(table._cols["x"], table._storage.index_anchor_path("x"))
        values = np.arange(1000, 1004, dtype=np.int64)
        positions = np.arange(1000, 1004, dtype=np.int64)
        run = _store_full_run_descriptor(proxy, descriptor, 0, values, positions)
        descriptor["full"]["runs"] = [run]
        descriptor["full"]["next_run_id"] = 1
        descriptor["stale"] = False
        descriptor["built_value_epoch"] = table._storage.get_epoch_counters()[0]
        table._storage.save_index_catalog({"x": descriptor})

    url = f"memory://{tmp_path.name}-full-runs.b2z"
    fsspec.filesystem("memory").pipe(url, path.read_bytes())
    with blosc2.RemoteCTable(url, cache_policy=blosc2.CachePolicy.MEMORY) as remote:
        np.testing.assert_array_equal(remote.where("(x >= 1000) & (x < 1004)").y[:], [0, -1, -2, -3])
        assert len(remote._get_index_catalog()["x"]["full"]["runs"]) == 1
        key = id(remote._cols["x"])
        scope = ("memory", key)
        assert any(cache_key[0] == scope for cache_key in _SIDECAR_HANDLE_CACHE)

    assert key not in _IN_MEMORY_INDEXES
    assert not any(cache_key[0] == scope for cache_key in _SIDECAR_HANDLE_CACHE)
    assert not any(cache_key[0] == scope for cache_key in _DATA_CACHE)
    assert not any(owner_key[0] == scope for owner_key in _DESCRIPTOR_OWNERS)


@pytest.mark.parametrize("api", ["factory", "open"])
def test_sparse_cache_shared_handles_and_refresh(tmp_path, api):
    local = blosc2.CTable(Row, [(i, (i, i + 1), f"r{i}") for i in range(20)])
    url = remote_table_url(tmp_path, local, "sparse-shared")
    cache = tmp_path / "sparse-cache"

    def open_shared():
        if api == "open":
            return blosc2.open(url, cache_dir=cache, shared_cache=True, max_concurrency=2)
        return blosc2.RemoteCTable.with_sparse_cache(url, cache, max_concurrency=2)

    with open_shared() as first:
        assert first.max_cache_bytes == 256 << 20
        assert first.max_concurrency == 2
        with open_shared() as second:
            np.testing.assert_array_equal(first.x[:], np.arange(20))
            second.traffic.reset()
            np.testing.assert_array_equal(second.x[:], np.arange(20))
            assert second.traffic.requests == 0
            assert first.cache_bytes == second.cache_bytes > 0
            assert second.cache_policy is blosc2.CachePolicy.DISK

            second.refresh()
            with pytest.raises(RuntimeError, match="stale"):
                first.x[:]


@pytest.mark.parametrize("limit", [None, 1])
def test_sparse_table_cache_budget(tmp_path, limit):
    local = blosc2.CTable(Row, [(i, (i, i + 1), f"r{i}") for i in range(20)])
    url = remote_table_url(tmp_path, local)
    with blosc2.RemoteCTable.with_sparse_cache(url, tmp_path / "cache", max_cache_bytes=limit) as table:
        assert table.max_cache_bytes == limit
        np.testing.assert_array_equal(table.x[:], np.arange(20))
        assert (table.cache_bytes > 0) if limit is None else (table.cache_bytes <= limit)


@pytest.mark.parametrize("include_note", [False, True])
@pytest.mark.parametrize("nrows", [0, 2, 20, 21])
@needs_utf8
def test_remote_example_total_timing(tmp_path, capsys, include_note, nrows):
    import runpy
    from pathlib import Path
    from types import SimpleNamespace

    fields = [("x", int)]
    rows = [(i,) for i in range(nrows)]
    if include_note:
        fields.append(("note", str, blosc2.field(blosc2.utf8())))
        rows = [(i, f"café 東京 #{i}") for i in range(nrows)]
    local = blosc2.CTable(dataclasses.make_dataclass("Sample", fields), rows, create_summary_index=False)
    url = remote_table_url(tmp_path, local)
    example = runpy.run_path(str(Path(__file__).resolve().parents[2] / "examples/ctable/remote_handling.py"))
    ticks = iter(range(10))
    access = example["access_table"]
    access.__globals__["time"] = SimpleNamespace(perf_counter=lambda: next(ticks))
    access(SimpleNamespace(url=url, cache_dir=None))
    output = capsys.readouterr().out
    expected_ms = 5000 if include_note else 3000
    assert f"\n\nTotal network : {expected_ms:7.1f} ms  (" in output
    assert "\nRetained cache:" in output
    assert "  - Total network" not in output
    start = max(0, nrows // 2 - 2)
    stop = min(start + 5, nrows)
    heading = f"Sample rows [{start}:{stop}] around the midpoint (1st fetch):\n"
    sample = output.split(heading)[1].split("\nTiming & Network Traffic:")[0].strip()
    assert sample == str(local[start:stop]).strip()


@needs_utf8
def test_remote_example_cache_dir(tmp_path, capsys, monkeypatch):
    import runpy
    import sys
    from pathlib import Path

    local = blosc2.CTable(dataclasses.make_dataclass("Sample", [("x", int)]), [(i,) for i in range(20)])
    url = remote_table_url(tmp_path, local)
    cache_dir = tmp_path / "cache"
    script = Path(__file__).resolve().parents[2] / "examples/ctable/remote_handling.py"
    example = runpy.run_path(str(script))
    monkeypatch.setattr(sys, "argv", [str(script), url, "--cache-dir", str(cache_dir)])
    for _ in range(2):
        assert example["main"]() == 0
        output = capsys.readouterr().out
        assert "cache_policy : DISK" in output
    assert any(cache_dir.iterdir())
    assert "(0 requests," in output.split("Total network :")[1]


@needs_utf8
def test_remote_example_batch_columns(tmp_path, capsys):
    import runpy
    from pathlib import Path
    from types import SimpleNamespace

    script = Path(__file__).resolve().parents[2] / "examples/ctable/remote_handling.py"
    example = runpy.run_path(str(script))
    path = tmp_path / "example-batches.b2z"
    example["write_table"](SimpleNamespace(write=path, rows=100, batch_size=37, overwrite=False, full=None))
    with blosc2.open(path) as local:
        assert local["message"][47] is None
        assert local["tags"][53] is None
        assert local["region"][59] is None
        for name, period in (("temperature", 17), ("humidity", 29), ("status", 41), ("note", 43)):
            np.testing.assert_array_equal(np.flatnonzero(local[name].is_null()), np.arange(0, 100, period))

    url = f"memory://{tmp_path.name}-example-batches.b2z"
    fsspec.filesystem("memory").pipe(url, path.read_bytes())
    capsys.readouterr()
    example["access_table"](SimpleNamespace(url=url, cache_dir=None))
    output = capsys.readouterr().out
    assert "cold batch read" in output
    assert "warm batch read" in output
    assert "Dictionary costs (codes first, then full vocabulary on first decode)" in output


@pytest.mark.parametrize(("format_flag", "suffix"), [("pytables", ".h5"), ("parquet", ".parquet")])
@pytest.mark.parametrize("explicit", [False, True])
@needs_utf8
def test_remote_example_external_formats(tmp_path, capsys, monkeypatch, format_flag, suffix, explicit):
    import runpy
    import sys
    from pathlib import Path

    pytest.importorskip("tables" if format_flag == "pytables" else "pyarrow")
    script = Path(__file__).resolve().parents[2] / "examples/ctable/remote_handling.py"
    example = runpy.run_path(str(script))
    path = tmp_path / f"readings{suffix}"
    args = [str(script), "--write", str(path), "--rows", "120", "--batch-size", "37"]
    if explicit:
        args.insert(1, f"--{format_flag}")
    if format_flag == "pytables":
        args += ["--full", "station_id"]
    monkeypatch.setattr(sys, "argv", args)
    assert example["main"]() == 0

    if format_flag == "parquet":
        import pyarrow as pa
        import pyarrow.parquet as pq

        source = pq.read_table(path)
        assert source.column_names == [field.name for field in dataclasses.fields(example["Reading"])]
        assert pa.types.is_large_string(source.schema.field("note").type)
        assert pa.types.is_large_string(source.schema.field("message").type)
        assert source.schema.field("tags").type == pa.list_(pa.int16())
        assert pa.types.is_dictionary(source.schema.field("region").type)
        assert source["temperature"].null_count == 8
        assert source["humidity"].null_count == 5
        assert source["status"].null_count == 3
        assert source["note"].null_count == 3
        assert source["message"].null_count == 3
        assert source["tags"].null_count == 3
        assert source["region"].null_count == 3
        row_group = pq.read_metadata(path).row_group(0)
        for name in ("id", "temperature", "note", "message"):
            column = next(
                row_group.column(i)
                for i in range(row_group.num_columns)
                if row_group.column(i).path_in_schema == name
            )
            assert "RLE_DICTIONARY" not in column.encodings

    url = f"memory://{tmp_path.name}-readings{suffix}"
    fsspec.filesystem("memory").pipe(url, path.read_bytes())
    if format_flag == "parquet":
        with blosc2.open(url, source_format="parquet") as remote:
            assert remote.to_arrow().to_pylist() == source.to_pylist()
    monkeypatch.setattr(sys, "argv", [str(script), *([f"--{format_flag}"] if explicit else []), url])
    assert example["main"]() == 0
    output = capsys.readouterr().out
    assert "first ids: [42]" in output
    assert f"[Format: {'PyTables/HDF5' if format_flag == 'pytables' else 'Parquet'}]" in output


@pytest.mark.parametrize("explicit", [False, True])
@needs_utf8
def test_remote_example_blosc2_flag_and_inference(tmp_path, capsys, monkeypatch, explicit):
    import runpy
    import sys
    from pathlib import Path

    script = Path(__file__).resolve().parents[2] / "examples/ctable/remote_handling.py"
    example = runpy.run_path(str(script))
    path = tmp_path / "readings.b2z"
    flag = ["--blosc2"] if explicit else []
    monkeypatch.setattr(sys, "argv", [str(script), *flag, "--write", str(path), "--rows", "120"])
    assert example["main"]() == 0
    url = f"memory://{tmp_path.name}-readings.b2z"
    fsspec.filesystem("memory").pipe(url, path.read_bytes())
    monkeypatch.setattr(sys, "argv", [str(script), *flag, url])
    assert example["main"]() == 0
    assert "[Format: Blosc2 B2Z" in capsys.readouterr().out


@needs_utf8
def test_remote_example_unknown_extension(tmp_path, monkeypatch, capsys):
    import runpy
    import sys
    from pathlib import Path

    script = Path(__file__).resolve().parents[2] / "examples/ctable/remote_handling.py"
    example = runpy.run_path(str(script))
    for args in (["--write", str(tmp_path / "readings.csv")], ["memory://readings.csv"]):
        monkeypatch.setattr(sys, "argv", [str(script), *args])
        with pytest.raises(SystemExit, match="2"):
            example["main"]()
    assert "cannot infer format" in capsys.readouterr().err


@needs_utf8
def test_remote_example_url_extension_ignores_query_string(monkeypatch):
    import runpy
    import sys
    from pathlib import Path

    script = Path(__file__).resolve().parents[2] / "examples/ctable/remote_handling.py"
    example = runpy.run_path(str(script))
    selected = []
    monkeypatch.setitem(
        example["main"].__globals__, "access_external_table", lambda args: selected.append(args.parquet)
    )
    monkeypatch.setattr(sys, "argv", [str(script), "https://example.com/readings.parquet?version=1"])
    assert example["main"]() == 0
    assert selected == [True]


def test_disk_cache_metadata_key_order(tmp_path, monkeypatch):
    local = blosc2.CTable(dataclasses.make_dataclass("Sample", [("x", int)]), [(i,) for i in range(20)])
    url = remote_table_url(tmp_path, local)
    cache_dir = tmp_path / "cache"
    with blosc2.open(url, cache_dir=cache_dir) as table:
        np.testing.assert_array_equal(table["x"][:], np.arange(20))

    fs = fsspec.filesystem("memory")
    original_info = type(fs).info

    def reordered_info(self, path, **kwargs):
        return dict(reversed(list(original_info(self, path, **kwargs).items())))

    monkeypatch.setattr(type(fs), "info", reordered_info)
    with blosc2.open(url, cache_dir=cache_dir) as table:
        np.testing.assert_array_equal(table["x"][:], np.arange(20))
        assert table.traffic.requests == 0

    def changed_info(self, path, **kwargs):
        return {**original_info(self, path, **kwargs), "ETag": "changed"}

    monkeypatch.setattr(type(fs), "info", changed_info)
    # Immutable reopening trusts the persisted identity, even if remote metadata changes.
    with blosc2.open(url, cache_dir=cache_dir) as table:
        np.testing.assert_array_equal(table["x"][:], np.arange(20))


@pytest.mark.parametrize("max_concurrency", [1, 8])
@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.usefixtures("b2z_range_reads")
@needs_utf8
def test_disk_cache_reuses_ctable_bootstrap(tmp_path, monkeypatch, max_concurrency, legacy):
    schema = dataclasses.make_dataclass("Sample", [("x", float), ("note", str, blosc2.field(blosc2.utf8()))])
    values = np.random.default_rng(42).random(20_000)
    local = blosc2.CTable(
        schema,
        [(x, f"東京 café #{i}") for i, x in enumerate(values)],
        create_summary_index=False,
    )
    local._cols["x"] = blosc2.asarray(values, chunks=(2000,), blocks=(200,))
    local.attrs["description"] = "Persistent UTF-8 metadata"
    url = remote_table_url(tmp_path, local)
    # Export rechunks columns; retain a multi-chunk fixture for cold-row checks.
    path = tmp_path / "grids.b2z"
    with zipfile.ZipFile(tmp_path / "table.b2z") as source, zipfile.ZipFile(path, "w") as dest:
        for info in source.infolist():
            data = local._cols["x"].to_cframe() if info.filename == "_cols/x.b2nd" else source.read(info)
            dest.writestr(info, data)
    fsspec.filesystem("memory").pipe(url, path.read_bytes())
    cache_dir = tmp_path / "cache"
    options = {"cache_dir": cache_dir, "max_concurrency": max_concurrency}
    with blosc2.open(url, **options) as table:
        nbytes = table.nbytes
        attrs = dict(table.attrs)
        sample = list(table[9998:10003])
        notes = table["note"][-5:].tolist()
        if legacy:
            from fsspec.utils import tokenize

            owner = table._remote_storage()._owner
            # Before object_info was persisted, stamps used native backend types
            # (including memory:// creation datetimes), not normalized strings.
            info = owner.archive._fs.info(owner.archive._path)
            for key, source in owner.sources.items():
                stamp = tokenize(url, sorted(info.items()), key, source.member_offset, source.member_length)
                owner.caches[key].schunk.vlmeta["proxy-stamp"] = stamp
            owner.archive.metadata.pop("ctable_seeds")
            owner.archive.metadata.pop("object_info")
            owner.archive.metadata.pop("member_stamps")
            owner.attrs.clear()

    if legacy:
        # Old caches acquire bootstraps and attributes on their next access.
        with blosc2.open(url, **options) as table:
            assert table.nbytes == nbytes
            assert dict(table.attrs) == attrs

    def unexpected_read(*args, **kwargs):
        pytest.fail("Warm metadata/rows must not download archive bytes")

    with monkeypatch.context() as patch:
        patch.setattr(type(fsspec.filesystem("memory")), "cat_file", unexpected_read)
        patch.setattr(type(fsspec.filesystem("memory")), "info", unexpected_read)
        with blosc2.open(url, **options) as table:
            assert table.nbytes == nbytes
            assert dict(table.attrs) == attrs
            assert list(table[9998:10003]) == sample
            assert table["note"][-5:].tolist() == notes
            assert table.traffic.requests == 0

    # Restored bootstraps must still support transport for uncached rows.
    with blosc2.open(url, **options) as table:
        np.testing.assert_array_equal(table["x"][:5], values[:5])
        assert table["note"][:5].tolist() == [f"東京 café #{i}" for i in range(5)]
        assert table.traffic.requests > 0


@pytest.mark.parametrize("max_concurrency", [1, 8])
@pytest.mark.usefixtures("b2z_range_reads")
def test_disk_cache_reuses_batch_column_prefixes(tmp_path, monkeypatch, max_concurrency):
    @dataclasses.dataclass
    class Mixed:
        x: int
        message: str = blosc2.field(blosc2.vlstring(batch_rows=32))
        tags: list[int] = blosc2.field(blosc2.list(blosc2.int64(), batch_rows=32))  # noqa: RUF009
        region: str = blosc2.field(blosc2.dictionary())

    local = blosc2.CTable(
        Mixed,
        [(i, f"message {i}", [i, i + 1], "east" if i % 2 else "west") for i in range(2000)],
        cparams={"clevel": 0},
        create_summary_index=False,
    )
    url = remote_table_url(tmp_path, local)
    options = {"cache_dir": tmp_path / "cache", "max_concurrency": max_concurrency}
    with blosc2.open(url, **options) as table:
        expected = list(table.where("x < 3"))

    def unexpected_read(*args, **kwargs):
        pytest.fail("Warm batch column metadata must not download archive bytes")

    monkeypatch.setattr(type(fsspec.filesystem("memory")), "cat_file", unexpected_read)
    monkeypatch.setattr(type(fsspec.filesystem("memory")), "info", unexpected_read)
    with blosc2.open(url, **options) as table:
        assert list(table.where("x < 3")) == expected
        assert table.traffic.requests == 0


@pytest.mark.parametrize(
    "policy", [blosc2.CachePolicy.NONE, blosc2.CachePolicy.MEMORY, blosc2.CachePolicy.DISK]
)
@needs_utf8
def test_remote_ctable_refresh(tmp_path, policy):
    schema = dataclasses.make_dataclass("Sample", [("x", int), ("note", str, blosc2.field(blosc2.utf8()))])
    local = blosc2.CTable(schema, [(1, "old"), (2, "café")], create_summary_index=False)
    url = remote_table_url(tmp_path, local)
    options = {"cache_policy": policy, "max_concurrency": 2, "row_buffer_bytes": 1 << 20}
    if policy is blosc2.CachePolicy.DISK:
        options["cache_dir"] = tmp_path / "cache"
    with blosc2.RemoteCTable(url, **options) as table:
        column, raw = table["x"], table["x"].raw
        view, projection = table[:1], table.select("x")
        assert column[:].tolist() == [1, 2]
        changed_schema = dataclasses.make_dataclass(
            "Changed", [("x", int), ("note", str, blosc2.field(blosc2.utf8())), ("active", bool)]
        )
        changed_path = str(tmp_path / "changed.b2d")
        with blosc2.CTable(
            changed_schema, [(9, "東京", True)], create_summary_index=False, urlpath=changed_path, mode="w"
        ) as changed:
            changed.attrs["version"] = 2
        with blosc2.CTable.open(changed_path) as changed:
            remote_table_url(tmp_path, changed, "changed")
        fsspec.filesystem("memory").pipe(url, (tmp_path / "changed.b2z").read_bytes())
        assert table.refresh() is None
        assert table.col_names == ["x", "note", "active"]
        assert table.nrows == 1
        assert table["x"][:].tolist() == [9]
        assert table["note"][:].tolist() == ["東京"]
        assert dict(table.attrs) == {"version": 2}
        assert table.max_concurrency == 2
        assert table.row_buffer_bytes == 1 << 20
        for read in (lambda: column[:], lambda: raw[:], lambda: list(view), lambda: list(projection)):
            with pytest.raises(RuntimeError, match=r"stale|closed"):
                read()
        table.refresh()
        assert table["x"][:].tolist() == [9]
    if policy is blosc2.CachePolicy.DISK:
        with blosc2.RemoteCTable(url, **options) as table:
            assert table["note"][:].tolist() == ["東京"]


@pytest.mark.parametrize("failure", ["discovery", "initialization", "publication"])
def test_remote_ctable_failed_refresh(tmp_path, monkeypatch, failure):
    local = blosc2.CTable(dataclasses.make_dataclass("Sample", [("x", int)]), [(1,), (2,)])
    url = remote_table_url(tmp_path, local)
    cache = tmp_path / "cache"
    with blosc2.RemoteCTable(url, cache_dir=cache) as table:
        column = table["x"]
        assert column[:].tolist() == [1, 2]
        owner = table._remote_storage()._owner
        generation = owner.generation

        def fail(*args, **kwargs):
            raise OSError("refresh failed")

        with monkeypatch.context() as patch:
            if failure == "discovery":
                patch.setattr(type(fsspec.filesystem("memory")), "info", fail)
            elif failure == "initialization":
                from blosc2.ctable_storage import RemoteTableStorage

                patch.setattr(RemoteTableStorage, "open_valid_rows", fail)
            else:
                patch.setattr(owner.disk, "publish", fail)
            with pytest.raises(OSError, match="refresh failed"):
                table.refresh()
        assert owner.generation == generation
        assert column[:].tolist() == [1, 2]
        assert table["x"][:].tolist() == [1, 2]
        table.refresh()
        assert table["x"][:].tolist() == [1, 2]


def test_remote_ctable_is_cache_mutable(tmp_path, monkeypatch):
    local = blosc2.CTable(dataclasses.make_dataclass("Sample", [("x", int)]), [(1,)])
    url = remote_table_url(tmp_path, local)
    with blosc2.RemoteCTable(url) as table:
        assert isinstance(table, blosc2.RemoteObject)
        assert isinstance(table, blosc2.CTable)
        assert table.mutable is False
        table.mutable = True
        assert table.mutable is True
        with pytest.raises(TypeError, match="boolean"):
            table.mutable = "invalid"
        assert table.is_cache_mutable is True
        with monkeypatch.context() as patch:
            patch.setattr(table._remote_storage()._owner, "is_mutable", False)
            assert table.is_cache_mutable is False
        with pytest.raises(AttributeError):
            table.is_cache_mutable = False
    with pytest.raises(RuntimeError, match="closed"):
        _ = table.is_cache_mutable
    with pytest.raises(RuntimeError, match="closed"):
        _ = table.mutable


def test_remote_ctable_fixed_width_reads_and_queries(tmp_path):
    rows = [
        (1, np.array([1, 2], dtype=np.float32), "one"),
        (None, np.array([3, 4], dtype=np.float32), "missing"),
        (3, np.array([5, 6], dtype=np.float32), "three"),
        (4, np.array([7, 8], dtype=np.float32), "four"),
    ]
    local = blosc2.CTable(Row, rows, create_summary_index=False)
    persistent = str(tmp_path / "persistent.b2d")
    local.save(persistent)
    with blosc2.CTable.open(persistent, mode="a") as table:
        table.attrs["source"] = "test"
    with blosc2.CTable.open(persistent) as table:
        url = remote_table_url(tmp_path, table)

    with blosc2.RemoteCTable(url) as table:
        assert len(table) == 4
        assert table.col_names == ["x", "vec", "tag"]
        assert table.attrs["source"] == "test"
        assert table["x"][0] == 1
        assert table["x"].is_null().tolist() == [False, True, False, False]
        assert table["tag"][1:3].tolist() == ["missing", "three"]
        np.testing.assert_array_equal(table["vec"][2], [5, 6])
        np.testing.assert_array_equal(table.where(table["x"] > 2)["x"][:], [3, 4])
        assert table["x"].sum() == 8
        assert table.source["urlpath"] == url
        assert table.cache_policy is blosc2.CachePolicy.MEMORY
        assert table.cache_bytes > 0
        with pytest.raises(ValueError, match="read-only"):
            table.append((5, [9, 10], "five"))

    with pytest.raises(RuntimeError, match="closed"):
        table["tag"][:]


def test_remote_ctable_nullable_vlstring_none_cache(tmp_path, monkeypatch):
    @dataclasses.dataclass
    class TextRow:
        text: str = blosc2.field(blosc2.vlstring(nullable=True, batch_rows=32))

    rng = np.random.default_rng(42)
    values = np.asarray(
        [
            None if i % 19 == 0 else "" if i % 23 == 0 else f"café 東京 {i} " + rng.bytes(1024).hex()
            for i in range(160)
        ],
        dtype=object,
    )
    local = blosc2.CTable(TextRow, [(value,) for value in values], create_summary_index=False)
    url = remote_table_url(tmp_path, local, "vlstring-none")
    fs = fsspec.filesystem("memory")
    reads = []
    original = type(fs).cat_file

    def counted(self, path, start=None, end=None, **kwargs):
        reads.append((start, end))
        return original(self, path, start=start, end=end, **kwargs)

    monkeypatch.setattr(type(fs), "cat_file", counted)
    with blosc2.RemoteCTable(url, cache_policy=blosc2.CachePolicy.NONE) as remote:
        assert remote.col_names == ["text"]
        column = remote["text"]
        reads.clear()
        assert column[-1] == values[-1]
        transferred = sum(end - start for start, end in reads)
        assert transferred < (tmp_path / "vlstring-none.b2z").stat().st_size
        assert column[0] is None
        assert column[23] == ""
        assert column[31:34] == values[31:34].tolist()


@pytest.mark.parametrize("policy", [blosc2.CachePolicy.MEMORY, blosc2.CachePolicy.DISK])
def test_remote_ctable_vlstring_cache_and_reopen(tmp_path, policy):
    @dataclasses.dataclass
    class Mixed:
        x: int
        text: str = blosc2.field(blosc2.vlstring(batch_rows=16))

    rng = np.random.default_rng(7)
    values = [rng.bytes(1024).hex() for _ in range(128)]
    local = blosc2.CTable(Mixed, list(enumerate(values)), create_summary_index=False)
    url = remote_table_url(tmp_path, local, f"vlstring-{policy.value}")
    options = {"cache_policy": policy, "max_cache_bytes": 48 << 10}
    if policy is blosc2.CachePolicy.DISK:
        options["cache_dir"] = tmp_path / "cache"

    with blosc2.RemoteCTable(url, **options) as remote:
        assert remote["text"][80:85] == values[80:85]
        requests = remote.traffic.requests
        assert remote["text"][80:85] == values[80:85]
        assert remote.traffic.requests == requests
        np.testing.assert_array_equal(remote["x"][80:85], np.arange(80, 85))
        assert remote.cache_bytes <= options["max_cache_bytes"]

    if policy is blosc2.CachePolicy.DISK:
        with blosc2.RemoteCTable(url, **options) as remote:
            requests = remote.traffic.requests
            assert remote["text"][80:85] == values[80:85]
            assert remote.traffic.requests == requests


def test_remote_ctable_batch_wrappers_and_dictionary(tmp_path):
    @dataclasses.dataclass
    class Rich:
        data: bytes = blosc2.field(blosc2.vlbytes(nullable=True, batch_rows=2))
        tags: list[int] = blosc2.field(  # noqa: RUF009
            blosc2.list(blosc2.int64(nullable=True), nullable=True, batch_rows=2)
        )
        props: dict = blosc2.field(  # noqa: RUF009
            blosc2.struct({"count": blosc2.int32(), "name": blosc2.vlstring()}, nullable=True)
        )
        payload: object = blosc2.field(blosc2.object(nullable=True, batch_rows=2))
        category: str = blosc2.field(blosc2.dictionary(nullable=True))

    rows = [
        (b"one", [1, None, 2], {"count": 1, "name": "one"}, {"x": [1, 2]}, "a"),
        (None, [], None, ("tuple", 2), None),
        (b"", None, {"count": 3, "name": "東京"}, np.arange(3), "b"),
        (b"four", [4], {"count": 4, "name": "four"}, {1, 2}, "a"),
    ]
    local = blosc2.CTable(Rich, rows, create_summary_index=False)
    url = remote_table_url(tmp_path, local, "batch-wrappers")
    with blosc2.RemoteCTable(url) as remote:
        assert remote["data"][:] == [row[0] for row in rows]
        assert remote["tags"][:] == [row[1] for row in rows]
        assert remote["props"][:] == [row[2] for row in rows]
        assert remote["payload"][:2] == [row[3] for row in rows[:2]]
        np.testing.assert_array_equal(remote["payload"][2], np.arange(3))
        assert remote["payload"][3] == {1, 2}
        assert remote["category"][:] == [row[4] for row in rows]
        assert remote.where(remote["category"] == "a")["data"][:] == [b"one", b"four"]


def test_remote_ctable_arrow_list(tmp_path):
    pytest.importorskip("pyarrow")

    @dataclasses.dataclass
    class Lists:
        values: list[int] = blosc2.field(  # noqa: RUF009
            blosc2.list(blosc2.int64(nullable=True), serializer="arrow", nullable=True, batch_rows=2)
        )

    rows = [([1, None, 2],), (None,), ([],), ([3],)]
    local = blosc2.CTable(Lists, rows, create_summary_index=False)
    url = remote_table_url(tmp_path, local, "arrow-list")
    with blosc2.RemoteCTable(url) as remote:
        assert remote["values"][:] == [row[0] for row in rows]


@pytest.mark.parametrize("serializer", ["msgpack", "arrow"])
def test_remote_ctable_nested_list(tmp_path, serializer):
    if serializer == "arrow":
        pytest.importorskip("pyarrow")

    @dataclasses.dataclass
    class Lists:
        values: list[list[int]] = blosc2.field(  # noqa: RUF009
            blosc2.list(
                blosc2.list(blosc2.int64(nullable=True), nullable=True),
                nullable=True,
                serializer=serializer,
                batch_rows=2,
            )
        )

    rows = [(None,), ([],), ([None, [], [1, None, 2]],), ([[3]],)]
    local = blosc2.CTable(Lists, rows, create_summary_index=False)
    url = remote_table_url(tmp_path, local, f"nested-list-{serializer}")
    with blosc2.RemoteCTable(url) as remote:
        assert remote["values"][:] == [row[0] for row in rows]
        assert remote[remote["values"].contains([1, None, 2])]["values"][:] == [[None, [], [1, None, 2]]]
        assert remote[remote["values"].overlaps([[3], [4]])]["values"][:] == [[[3]]]


@pytest.mark.usefixtures("b2z_range_reads")
def test_remote_ctable_membership_index_avoids_list_payload(tmp_path, monkeypatch):
    @dataclasses.dataclass
    class Rows:
        tags: list[int] = blosc2.field(  # noqa: RUF009
            blosc2.list(blosc2.int32(nullable=True), nullable=True, batch_rows=2)
        )
        value: int = blosc2.field(blosc2.int32())

    rows = [([1, None], 0), (None, 1), ([], 2), ([2, 3], 3), ([3], 4)]
    local = blosc2.CTable(
        Rows,
        rows,
        urlpath=tmp_path / "membership-index.b2d",
        mode="w",
        create_summary_index=False,
    )
    local.create_index("tags", kind="membership")
    url = remote_table_url(tmp_path, local, "membership-index")

    fs = fsspec.filesystem("memory")
    reads = []
    original = type(fs).cat_file

    def counted(self, path, start=None, end=None, **kwargs):
        reads.append((start, end))
        return original(self, path, start=start, end=end, **kwargs)

    monkeypatch.setattr(type(fs), "cat_file", counted)
    with blosc2.RemoteCTable(url, cache_policy=blosc2.CachePolicy.NONE) as remote:
        reads.clear()
        assert remote._get_index_catalog()["tags"]["kind"] == "membership"
        assert remote[remote["tags"].contains(3)]["value"][:].tolist() == [3, 4]
        assert reads
        assert not dict.__contains__(remote._cols, "tags")


def test_remote_ctable_rejects_unsafe_object_extension(tmp_path):
    @dataclasses.dataclass
    class Unsafe:
        payload: object = blosc2.field(blosc2.object())

    nested = blosc2.arange(3)
    local = blosc2.CTable(Unsafe, [(nested,)], create_summary_index=False)
    url = remote_table_url(tmp_path, local, "unsafe-object")
    with blosc2.RemoteCTable(url) as remote:
        with pytest.raises(blosc2.UnsafeDeserializationError, match="embedded cframe"):
            remote["payload"][0]


def test_remote_ctable_rejects_vl_list_storage(tmp_path):
    @dataclasses.dataclass
    class Lists:
        values: list[int] = blosc2.field(blosc2.list(blosc2.int64(), storage="vl"))  # noqa: RUF009

    local = blosc2.CTable(Lists, [([1, 2],), ([],)], create_summary_index=False)
    url = remote_table_url(tmp_path, local, "vl-list")
    with blosc2.RemoteCTable(url) as remote:
        with pytest.raises(NotImplementedError, match="storage='vl'"):
            remote["values"][:]


def test_remote_ctable_missing_dictionary_companion_isolated(tmp_path):
    @dataclasses.dataclass
    class Mixed:
        x: int
        category: str = blosc2.field(blosc2.dictionary())

    local = blosc2.CTable(Mixed, [(1, "a"), (2, "b")], create_summary_index=False)
    remote_table_url(tmp_path, local, "missing-dictionary")
    path = tmp_path / "missing-dictionary.b2z"
    rewritten = tmp_path / "missing-dictionary-rewritten.b2z"
    with zipfile.ZipFile(path) as source, zipfile.ZipFile(rewritten, "w") as target:
        for info in source.infolist():
            if info.filename != "_cols/category_dict.b2b":
                target.writestr(info, source.read(info))
    url = "memory://missing-dictionary.b2z"
    fsspec.filesystem("memory").pipe(url, rewritten.read_bytes())

    with blosc2.RemoteCTable(url) as remote:
        np.testing.assert_array_equal(remote["x"][:], [1, 2])
        with pytest.raises(NotImplementedError, match="category_dict"):
            remote["category"][:]


@pytest.mark.usefixtures("b2z_range_reads")
def test_remote_batch_reads_mutation_lifetime_and_copy(tmp_path, monkeypatch):
    @dataclasses.dataclass
    class Mixed:
        text: str = blosc2.field(blosc2.vlstring(batch_rows=3))
        tags: list[int] = blosc2.field(blosc2.list(blosc2.int64(), batch_rows=3))  # noqa: RUF009
        category: str = blosc2.field(blosc2.dictionary())

    rows = [(f"text {i}", [i, i + 1], "even" if i % 2 == 0 else "odd") for i in range(8)]
    local = blosc2.CTable(Mixed, rows, create_summary_index=False)
    url = remote_table_url(tmp_path, local, "batch-read-lifetime")
    fs = fsspec.filesystem("memory")
    reads = []
    original = type(fs).cat_file

    def counted(self, path, start=None, end=None, **kwargs):
        reads.append((start, end))
        return original(self, path, start=start, end=end, **kwargs)

    monkeypatch.setattr(type(fs), "cat_file", counted)
    remote = blosc2.RemoteCTable(url, cache_policy=blosc2.CachePolicy.NONE)
    text, tags, category = (remote[name].raw for name in ("text", "tags", "category"))
    reads.clear()
    assert tags[[0, 2, 1]] == [[0, 1], [2, 3], [1, 2]]
    assert len(reads) == 1
    for item in (slice(None, None, 2), slice(None, None, -1), [7, 0, 7, 3]):
        assert text[item] == local["text"].raw[item]
        assert tags[item] == local["tags"].raw[item]
    assert list(text) == [row[0] for row in rows]
    assert list(tags) == [row[1] for row in rows]
    assert remote["category"][:] == [row[2] for row in rows]
    assert text.nbytes > 0
    assert text.cbytes > 0
    assert "text 0" in str(remote[:2])

    for mutate in (
        lambda: text.append("new"),
        lambda: text.extend(["new"]),
        lambda: text.set_all(["new"] * len(text)),
        lambda: text.__setitem__(0, "new"),
        lambda: tags.append([9]),
        lambda: tags.extend([[9]]),
        lambda: tags.__setitem__(0, [9]),
        lambda: category.__setitem__(0, "new"),
    ):
        with pytest.raises(ValueError, match="read-only"):
            mutate()
    assert text._pending == []
    assert tags._pending_cells == []
    assert category._value_to_code is not None
    assert "new" not in category._value_to_code
    with pytest.raises(TypeError):
        text._backend.vlmeta["new"] = 1

    detached = remote.copy()
    cached_batch = tags._backend[0]
    assert cached_batch[:] == [[0, 1], [1, 2], [2, 3]]
    remote.close()
    with pytest.raises(RuntimeError, match="closed"):
        text[[]]
    with pytest.raises(RuntimeError, match="closed"):
        tags[:1]
    with pytest.raises(RuntimeError, match="closed"):
        cached_batch[:]
    detached["text"][0] = "changed"
    detached["tags"][0] = [99]
    detached["category"][0] = "changed"
    assert detached[0].text == "changed"
    assert detached[0].tags == [99]
    assert detached[0].category == "changed"


def test_remote_batch_refresh_invalidates_raw_wrapper(tmp_path):
    @dataclasses.dataclass
    class Text:
        value: str = blosc2.field(blosc2.vlstring(batch_rows=2))

    url = remote_table_url(
        tmp_path, blosc2.CTable(Text, [("old",), ("values",)], create_summary_index=False), "batch-refresh"
    )
    with blosc2.RemoteCTable(url) as remote:
        raw = remote["value"].raw
        assert raw[:] == ["old", "values"]
        replacement = blosc2.CTable(Text, [("new",)], create_summary_index=False)
        path = tmp_path / "replacement.b2z"
        replacement.to_b2z(path)
        fsspec.filesystem("memory").pipe(url, path.read_bytes())
        remote.refresh()
        assert remote["value"][:] == ["new"]
        with pytest.raises(RuntimeError, match=r"stale|closed"):
            raw[:]


def test_remote_store_batch_table_outlives_parent(tmp_path):
    @dataclasses.dataclass
    class Text:
        value: str = blosc2.field(blosc2.vlstring(batch_rows=2))

    source = tmp_path / "batch-tree.b2z"
    with blosc2.TreeStore(source, mode="w", threshold=0, _c_api=False) as tree:
        tree["table"] = blosc2.CTable(Text, [("a",), ("b",)], create_summary_index=False)
    url = "memory://batch-tree.b2z"
    fsspec.filesystem("memory").pipe(url, source.read_bytes())
    store = blosc2.RemoteStore(url)
    remote = store["table"]
    store.close()
    assert remote["value"][:] == ["a", "b"]
    remote.close()


@pytest.mark.parametrize("lengths", [None, [-1]])
def test_remote_batch_invalid_lengths_are_column_local(tmp_path, lengths):
    @dataclasses.dataclass
    class Mixed:
        x: int
        text: str = blosc2.field(blosc2.vlstring(batch_rows=2))

    local = blosc2.CTable(Mixed, [(1, "a"), (2, "b")], create_summary_index=False)
    remote_table_url(tmp_path, local, "invalid-lengths")
    source_path = tmp_path / "invalid-lengths.b2z"
    broken_path = tmp_path / "invalid-lengths-broken.b2z"
    with zipfile.ZipFile(source_path) as source:
        frame = source.read("_cols/text.b2b")
        schunk = blosc2.schunk_from_cframe(frame, copy=True)
        if lengths is None:
            del schunk.vlmeta["_batch_array_metadata"]
        else:
            schunk.vlmeta["_batch_array_metadata"] = {"batch_lengths": lengths}
        replacement = schunk.to_cframe()
        with zipfile.ZipFile(broken_path, "w") as target:
            for info in source.infolist():
                target.writestr(
                    info, replacement if info.filename == "_cols/text.b2b" else source.read(info)
                )
    url = "memory://invalid-lengths.b2z"
    fsspec.filesystem("memory").pipe(url, broken_path.read_bytes())
    with blosc2.RemoteCTable(url) as remote:
        np.testing.assert_array_equal(remote["x"][:], [1, 2])
        with pytest.raises(ValueError, match=r"column 'text'.*batch length"):
            remote["text"][:]


def test_remote_store_returns_table_with_independent_lifetime(tmp_path):
    source = tmp_path / "tree.b2z"
    table = blosc2.CTable(Row, [(1, [1, 2], "one"), (2, [3, 4], "two")], create_summary_index=False)
    with blosc2.TreeStore(source, mode="w", threshold=0, _c_api=False) as root:
        root["/group/table"] = table
        root["/group/array"] = blosc2.arange(3)
    url = f"memory://{tmp_path.name}-tree.b2z"
    fsspec.filesystem("memory").pipe(url, source.read_bytes())

    with blosc2.RemoteStore(url) as store:
        assert store.kind("group/table") == "ctable"
        remote = store["group/table"]
        assert isinstance(remote, blosc2.RemoteCTable)
    np.testing.assert_array_equal(remote["x"][:], [1, 2])
    remote.close()

    with blosc2.RemoteCTable(url, dataset="group/table") as direct:
        np.testing.assert_array_equal(direct["x"][:], [1, 2])

    with blosc2.RemoteCTable.with_sparse_cache(
        url, tmp_path / "nested-sparse-cache", dataset="group/table"
    ) as sparse:
        np.testing.assert_array_equal(sparse["x"][:], [1, 2])


@pytest.mark.usefixtures("b2z_range_reads")
@needs_utf8
def test_remote_ctable_reference_save_roundtrip(tmp_path):
    @dataclasses.dataclass
    class TextRow:
        x: int = blosc2.field(blosc2.int64(null_storage="mask"))
        text: str = blosc2.field(blosc2.utf8())

    local = blosc2.CTable(
        TextRow,
        [(1, "café"), (None, "東京"), (3, "three")],
        create_summary_index=False,
    )
    local.attrs["title"] = "remote table"
    url = remote_table_url(tmp_path, local, "reference-source")
    warm_path = tmp_path / "warm-reference.b2z"
    cold_path = tmp_path / "cold-reference.b2z"
    mutable_path = tmp_path / "mutable-reference.b2z"

    with blosc2.RemoteCTable(url) as remote:
        np.testing.assert_array_equal(remote["x"][:], [1, 0, 3])
        assert remote.attrs["title"] == "remote table"
        before = remote.traffic.requests
        assert remote.save(warm_path) == os.path.abspath(warm_path)
        assert remote.save(urlpath=cold_path, include_cache=False) == os.path.abspath(cold_path)
        remote.save(mutable_path, mutable=True)
        assert remote.traffic.requests == before

    with blosc2.open(warm_path) as warm:
        assert isinstance(warm, blosc2.RemoteCTable)
        assert warm.attrs["title"] == "remote table"
        warm.traffic.reset()
        np.testing.assert_array_equal(warm["x"][:], [1, 0, 3])
        assert warm.traffic.requests == 0
        assert warm["text"][:].tolist() == ["café", "東京", "three"]
        assert warm.traffic.requests > 0

    with blosc2.open(cold_path) as cold:
        assert isinstance(cold, blosc2.RemoteCTable)
        assert cold.cache_bytes == 0
        cold.traffic.reset()
        np.testing.assert_array_equal(cold["x"][:], [1, 0, 3])
        assert cold.traffic.requests > 0

    with blosc2.open(mutable_path) as mutable:
        assert isinstance(mutable, blosc2.RemoteCTable)
        assert mutable.is_cache_mutable
        mutable.refresh()
        assert mutable.attrs["title"] == "remote table"

    with blosc2.RemoteCTable(url) as remote, pytest.raises(FileExistsError):
        remote.save(warm_path)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("mutable", [False, True])
def test_reference_max_concurrency(tmp_path, nested, mutable):
    local = blosc2.CTable(Row, [(1, [1, 2], "one")])
    source = tmp_path / "source.b2z"
    if nested:
        with blosc2.TreeStore(source, mode="w", _c_api=False) as tree:
            tree["table"] = local
    else:
        local.to_b2z(source)
    url = f"memory://{tmp_path.name}-settings.b2z"
    fsspec.filesystem("memory").pipe(url, source.read_bytes())
    artifact = tmp_path / "reference.b2z"
    with blosc2.open(url) as remote:
        remote.save(artifact, mutable=mutable)
    options = {"dataset": "table"} if nested else {}
    with blosc2.open(artifact, max_concurrency=1, **options) as reopened:
        assert reopened.max_concurrency == 1
        np.testing.assert_array_equal(reopened["x"][:], [1])
    with pytest.raises(ValueError, match="max_concurrency must be a positive integer"):
        blosc2.open(artifact, max_concurrency=0, **options)


@pytest.mark.parametrize("mutation", ["metadata", "kind", "schema", "source_kind"])
def test_remote_ctable_reference_rejects_invalid_manifest(tmp_path, mutation):
    local = blosc2.CTable(Row, [(1, [1, 2], "one")], create_summary_index=False)
    url = remote_table_url(tmp_path, local, f"invalid-{mutation}")
    artifact = tmp_path / f"reference-{mutation}.b2z"
    with blosc2.RemoteCTable(url) as remote:
        remote.save(artifact)

    unpacked = tmp_path / f"unpacked-{mutation}"
    with zipfile.ZipFile(artifact) as archive:
        archive.extractall(unpacked)
    embed = blosc2.blosc2_ext.open(str(unpacked / "embed.b2e"), "a", 0)
    manifest = dict(embed.vlmeta["b2remote_manifest"])
    root = manifest["source"]["dataset"]
    nodes = dict(manifest["nodes"])
    metadata = dict(nodes[root][1])
    if mutation == "metadata":
        metadata = None
    elif mutation == "kind":
        metadata["kind"] = "group"
    elif mutation == "schema":
        metadata["schema"] = None
    else:
        manifest["source"] = {**manifest["source"], "kind": "hdf5"}
    nodes[root] = ("ctable", metadata)
    manifest["nodes"] = nodes
    embed.vlmeta["b2remote_manifest"] = manifest
    del embed

    broken = tmp_path / f"broken-{mutation}.b2z"
    with zipfile.ZipFile(broken, "w", zipfile.ZIP_STORED) as archive:
        for member in unpacked.rglob("*"):
            if member.is_file():
                archive.write(member, member.relative_to(unpacked))
    with pytest.raises(ValueError, match="Invalid RemoteStore CTable node"):
        blosc2.open(broken)


def test_nested_remote_ctable_reference_save(tmp_path):
    source = tmp_path / "tree.b2z"
    table = blosc2.CTable(Row, [(1, [1, 2], "one"), (2, [3, 4], "two")])
    with blosc2.TreeStore(source, mode="w", threshold=0, _c_api=False) as root:
        root["group/table"] = table
        root["group/sibling"] = blosc2.arange(10)
    url = f"memory://{tmp_path.name}-reference-tree.b2z"
    fsspec.filesystem("memory").pipe(url, source.read_bytes())
    destination = tmp_path / "nested-reference.b2z"
    group_destination = tmp_path / "group-reference.b2z"

    with blosc2.RemoteStore(url) as store, store["group/table"] as remote:
        np.testing.assert_array_equal(remote["x"][:], [1, 2])
        with store["group/sibling"] as sibling:
            np.testing.assert_array_equal(sibling[:], np.arange(10))
        remote.save(destination)
        with store["group"] as group:
            group.save(group_destination)

    with zipfile.ZipFile(destination) as archive:
        names = archive.namelist()
        assert any(name.startswith("group/table/") for name in names)
        assert not any(name.startswith("group/sibling") for name in names)
    with zipfile.ZipFile(group_destination) as archive:
        assert any(name.startswith("group/sibling") for name in archive.namelist())

    with blosc2.open(destination) as reopened:
        assert isinstance(reopened, blosc2.RemoteCTable)
        assert reopened.source["dataset"] == "group/table"
        reopened.traffic.reset()
        np.testing.assert_array_equal(reopened["x"][:], [1, 2])
        assert reopened.traffic.requests == 0

    with blosc2.open(group_destination) as group:
        assert isinstance(group, blosc2.RemoteStore)
        with group["table"] as reopened:
            assert isinstance(reopened, blosc2.RemoteCTable)
            np.testing.assert_array_equal(reopened["x"][:], [1, 2])
        with group["sibling"] as sibling:
            assert isinstance(sibling, blosc2.RemoteArray)


def test_remote_ctable_batch_column_is_lazy(tmp_path):
    @dataclasses.dataclass
    class Mixed:
        x: int = 0
        text: str = blosc2.field(blosc2.vlstring(), default="")

    url = remote_table_url(
        tmp_path,
        blosc2.CTable(Mixed, [(1, "a"), (2, "bb")], create_summary_index=False),
        "mixed",
    )
    with blosc2.RemoteCTable(url, cache_policy=blosc2.CachePolicy.NONE) as table:
        np.testing.assert_array_equal(table["x"][:], [1, 2])
        assert table["text"][:] == ["a", "bb"]


@pytest.mark.parametrize("policy", list(blosc2.CachePolicy))
@pytest.mark.parametrize("null_storage", ["mask", "sentinel"])
@pytest.mark.parametrize("deleted", [False, True])
@needs_utf8
def test_remote_ctable_utf8(tmp_path, policy, null_storage, deleted):
    @dataclasses.dataclass
    class TextRow:
        x: int
        text: str = blosc2.field(blosc2.utf8(null_storage=null_storage))

    values = ["", "café", "東京", "🌦️", None, "long" * 2000, "last"]
    local = blosc2.CTable(TextRow, list(enumerate(values)), create_summary_index=False)
    if deleted:
        local.delete([1, 3])
    url = remote_table_url(tmp_path, local)
    kwargs = {"cache_policy": policy}
    if policy == blosc2.CachePolicy.DISK:
        kwargs["cache_dir"] = tmp_path / "cache"
    with blosc2.CTable.open(tmp_path / "table.b2z") as local, blosc2.RemoteCTable(url, **kwargs) as remote:
        assert remote.nbytes == local.nbytes
        assert remote.cbytes == local.cbytes
        assert remote.cratio == local.cratio
        raw = remote["text"].raw
        assert isinstance(raw.offsets, blosc2.RemoteArray)
        assert isinstance(raw.data, blosc2.RemoteArray)
        for item in (
            0,
            -1,
            slice(None),
            slice(1, 4),
            slice(None, None, 2),
            slice(None, None, -1),
            [2, 0, 2],
        ):
            np.testing.assert_array_equal(remote["text"][item], local["text"][item])
        np.testing.assert_array_equal(remote["text"].is_null(), local["text"].is_null())
        assert remote["text"].null_count() == local["text"].null_count()
        assert list(remote["text"]) == list(local["text"])
        for expression in ('text == "東京"', 'text != ""', '(text >= "café") & (x > 0)'):
            np.testing.assert_array_equal(remote.where(expression)["x"][:], local.where(expression)["x"][:])
        assert str(remote[:3])
        before = (len(raw), raw._pending[:], raw._pending_chars)
        for write in (
            lambda: raw.append("new"),
            lambda: raw.extend(["new"]),
            lambda: raw.set_all(["new"]),
            lambda: raw.__setitem__(0, "new"),
        ):
            with pytest.raises(ValueError, match="read-only"):
                write()
            assert (len(raw), raw._pending, raw._pending_chars) == before
        copied = remote.copy()
        assert type(copied) is blosc2.CTable
        np.testing.assert_array_equal(copied["text"][:], local["text"][:])
        copied["text"][0] = "changed"
        raw[:2]
        requests = remote.traffic.requests
        raw[:2]
        if policy != blosc2.CachePolicy.NONE:
            assert remote.traffic.requests == requests
    for read in (
        lambda: raw[:0],
        lambda: len(raw),
        lambda: raw.dtype,
        lambda: raw.nbytes,
        lambda: raw.flush(),
    ):
        with pytest.raises(RuntimeError, match="closed"):
            read()


@pytest.mark.parametrize("deleted", [[], [1, 4], list(range(3, 11)), list(range(11))])
def test_remote_ctable_info_with_validity_mask(tmp_path, deleted):
    local = blosc2.CTable(
        Row, urlpath=str(tmp_path / "source.b2d"), mode="w", expected_size=11, create_summary_index=False
    )
    # Exercise multiple mask chunks, including a partial tail chunk.
    local._valid_rows = local._storage.create_valid_rows(shape=(11,), chunks=(4,), blocks=(2,))
    local.extend([(i, [i, i + 1], str(i)) for i in range(11)])
    if deleted:
        local.delete(deleted)
    live = np.flatnonzero(local._valid_rows[:])
    expected = int(live[-1]) + 1 if len(live) else 0
    url = remote_table_url(tmp_path, local)
    local.close()
    with blosc2.open(url, cache_dir=tmp_path / "cache") as remote:
        assert isinstance(remote._valid_rows, blosc2.RemoteArray)
        assert remote._resolve_last_pos() == expected
        assert remote._last_pos == expected
        remote._last_pos = None  # Exercise resolution through the report, too.
        info = dict(remote.info_items)
        assert ("valid_rows" in info) == (expected > len(live))
        assert info["nrows"] == len(live)
        assert "RemoteCTable" in repr(remote.info)


def test_remote_ctable_deleted_rows_and_disk_cache(tmp_path):
    source = str(tmp_path / "deleted.b2d")
    table = blosc2.CTable(Row, urlpath=source, mode="w", expected_size=8, create_summary_index=False)
    table.extend([(i, [i, i + 1], str(i)) for i in range(6)])
    table.delete([1, 4])
    table.close()
    with blosc2.CTable.open(source) as table:
        url = remote_table_url(tmp_path, table, "deleted")

    cache = tmp_path / "cache"
    with blosc2.RemoteCTable(url, cache_dir=cache) as remote:
        np.testing.assert_array_equal(remote["x"][:], [0, 2, 3, 5])
        assert remote["x"][1] == 2
        assert list(remote["x"]) == [0, 2, 3, 5]
        assert remote["x"].sum() == 10
        assert remote.cache_policy is blosc2.CachePolicy.DISK

        materialized = remote.materialize()
        assert type(materialized) is blosc2.CTable
        np.testing.assert_array_equal(materialized["x"][:], [0, 2, 3, 5])

        destination = tmp_path / "materialized.b2z"
        persisted = remote.materialize(urlpath=destination)
        assert type(persisted) is blosc2.CTable
        np.testing.assert_array_equal(persisted["x"][:], [0, 2, 3, 5])

    with blosc2.RemoteCTable(url, cache_dir=cache) as reopened:
        np.testing.assert_array_equal(reopened["x"][:], [0, 2, 3, 5])

    np.testing.assert_array_equal(materialized["x"][:], [0, 2, 3, 5])
    np.testing.assert_array_equal(persisted["x"][:], [0, 2, 3, 5])
    materialized.close()
    persisted.close()


@pytest.mark.parametrize("empty", [False, True])
@needs_utf8
def test_remote_utf8_nested_lifetime(tmp_path, empty):
    @dataclasses.dataclass
    class TextRow:
        text: str = blosc2.field(blosc2.utf8())

    local = blosc2.CTable(TextRow, [] if empty else [("café",), ("東京",)], create_summary_index=False)
    local.rename_column("text", "nested.text")
    path = tmp_path / "tree.b2z"
    with blosc2.TreeStore(path, mode="w", threshold=0, _c_api=False) as tree:
        tree["group/table"] = local
    url = f"memory://{tmp_path.name}-tree.b2z"
    fsspec.filesystem("memory").pipe(url, path.read_bytes())
    with blosc2.RemoteStore(url) as store:
        table = store["group/table"]
        raw = table["nested.text"].raw
        np.testing.assert_array_equal(raw[:], local["nested.text"][:])
        assert raw.nbytes == local["nested.text"].raw.nbytes
        view = table[:1]
        with pytest.raises(ValueError, match="root RemoteStore"):
            table.refresh()
        store.refresh()
        for read in (lambda: raw[:0], lambda: raw.shape, lambda: raw.cbytes, lambda: view["nested.text"][:]):
            with pytest.raises(RuntimeError, match="stale"):
                read()
        table.close()
        table = store["group/table"]
    try:
        np.testing.assert_array_equal(table["nested.text"][:], local["nested.text"][:])
        dest = tmp_path / "copy.b2z"
        table.to_b2z(dest)
        with blosc2.CTable.open(dest) as copied:
            np.testing.assert_array_equal(copied["nested.text"][:], local["nested.text"][:])
    finally:
        table.close()


@pytest.mark.parametrize("bad_data", [None, np.arange(4, dtype="int64")])
@needs_utf8
def test_remote_utf8_invalid_companion(tmp_path, bad_data):
    @dataclasses.dataclass
    class TextRow:
        x: int
        text: str = blosc2.field(blosc2.utf8())

    local = blosc2.CTable(TextRow, [(1, "abc")], create_summary_index=False)
    path = tmp_path / "bad.b2z"
    local.to_b2z(path)
    # Repack only the companion, retaining all table metadata unchanged.
    with zipfile.ZipFile(path) as archive:
        members = {info.filename: archive.read(info) for info in archive.infolist()}
    member = "_cols/text.utf8.b2nd"
    if bad_data is None:
        del members[member]
    else:
        members[member] = blosc2.asarray(bad_data).to_cframe()
    broken = tmp_path / "broken.b2z"
    with zipfile.ZipFile(broken, "w", zipfile.ZIP_STORED) as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    url = f"memory://{tmp_path.name}-broken.b2z"
    fsspec.filesystem("memory").pipe(url, broken.read_bytes())
    with blosc2.RemoteCTable(url) as table:
        assert table["x"][0] == 1
        handles = len(table._storage._arrays)
        for _ in range(2):
            with pytest.raises((ValueError, NotImplementedError), match=r"(data array|unavailable)"):
                table["text"][:]
            assert len(table._storage._arrays) == handles


@pytest.mark.parametrize("policy", list(blosc2.CachePolicy))
@pytest.mark.parametrize("blocks", [False, True])
@pytest.mark.usefixtures("b2z_range_reads")
@needs_utf8
def test_remote_utf8_bounded_transfer(tmp_path, monkeypatch, policy, blocks):
    from blosc2 import proxy_source
    from blosc2._utf8_array import UTF8Array

    # Lower only the cost threshold so a small fixture exercises both native paths.
    monkeypatch.setattr(proxy_source, "BLOCK_MIN_CBYTES", 0 if blocks else 1 << 30)

    @dataclasses.dataclass
    class TextRow:
        text: str = blosc2.field(blosc2.utf8())

    rng = np.random.default_rng(7)
    lengths = rng.integers(80, 120, size=20000)
    offsets = np.concatenate(([0], np.cumsum(lengths)))
    data = rng.integers(32, 127, size=offsets[-1], dtype="uint8")
    values = [data[a:b].tobytes().decode() for a, b in itertools.pairwise(offsets)]
    local = blosc2.CTable(TextRow, [(s,) for s in values], create_summary_index=False)
    local._cols["text"] = UTF8Array(
        blosc2.utf8(),
        blosc2.asarray(offsets, chunks=(8192,), blocks=(256,)),
        blosc2.asarray(data, chunks=(262144,), blocks=(4096,)),
    )
    url = remote_table_url(tmp_path, local)
    # Table export reconstructs UTF-8 arrays with default grids. Install the
    # smaller fixture grids in the archive to exercise multi-chunk reads.
    raw = local["text"].raw
    replacements = {
        "_cols/text.b2nd": raw.offsets.to_cframe(),
        "_cols/text.utf8.b2nd": raw.data.to_cframe(),
    }
    path = tmp_path / "grids.b2z"
    with zipfile.ZipFile(tmp_path / "table.b2z") as source, zipfile.ZipFile(path, "w") as dest:
        for info in source.infolist():
            dest.writestr(info, replacements.get(info.filename, source.read(info)))
    fsspec.filesystem("memory").pipe(url, path.read_bytes())
    kwargs = {"cache_policy": policy}
    if policy != blosc2.CachePolicy.NONE:
        kwargs["max_cache_bytes"] = 1 << 20
    if policy == blosc2.CachePolicy.DISK:
        kwargs["cache_dir"] = tmp_path / "cache"
    plans = []
    original = proxy_source.ByteRangeNDSource.block_plan

    def record_plan(source, *args):
        plans.append(source.dataset)
        return original(source, *args)

    monkeypatch.setattr(proxy_source.ByteRangeNDSource, "block_plan", record_plan)
    with blosc2.RemoteCTable(url, **kwargs) as table:
        assert not table._storage._arrays[1:]  # Only validity is opened eagerly.
        assert table.nbytes > 0
        assert table.cbytes > 0
        assert table.traffic.nbytes < (tmp_path / "table.b2z").stat().st_size // 4
        # Metadata prefetch can warm the entire small offsets member.
        table["text"].raw.offsets.trim_cache(0)
        table["text"].raw.data.trim_cache(0)
        before = table.traffic.nbytes
        np.testing.assert_array_equal(table["text"][10000:10003], values[10000:10003])
        assert table.traffic.nbytes - before < len(data) // 4
        if blocks:
            assert set(plans) >= {"_cols/text", "_cols/text.utf8"}
        else:
            assert not plans
        before = table.traffic.requests
        np.testing.assert_array_equal(table["text"][10000:10003], values[10000:10003])
        if policy != blosc2.CachePolicy.NONE:
            assert table.traffic.requests == before
        assert table.cache_bytes <= kwargs.get("max_cache_bytes", 0)
        boundary = int(np.searchsorted(offsets, 262144))
        for item in (slice(8190, 8195), slice(boundary - 1, boundary + 2), slice(9990, 10010, 3)):
            np.testing.assert_array_equal(table["text"][item], values[item])
    if policy == blosc2.CachePolicy.DISK:
        with blosc2.RemoteCTable(url, **kwargs) as table:
            before = table.traffic.requests
            np.testing.assert_array_equal(table["text"][10000:10003], values[10000:10003])
            assert table.traffic.requests == before


def test_remote_store_rejects_table_root(tmp_path):
    url = remote_table_url(
        tmp_path,
        blosc2.CTable(Row, [(1, [1, 2], "one")], create_summary_index=False),
        "root",
    )
    with pytest.raises(ValueError, match="use RemoteCTable"):
        blosc2.RemoteStore(url)
    with blosc2.RemoteStore(url, allow_table_root=True) as store:
        with store[""] as table:
            assert table.nrows == 1


@pytest.mark.parametrize("policy", list(blosc2.CachePolicy))
@needs_utf8
def test_open_dispatches_local_and_remote_tables(tmp_path, policy):
    @dataclasses.dataclass
    class TextRow:
        text: str = blosc2.field(blosc2.utf8(null_storage="mask"))

    local = blosc2.CTable(TextRow, [("café",), (None,), ("東京",)], create_summary_index=False)
    url = remote_table_url(tmp_path, local)
    with blosc2.open(tmp_path / "table.b2z") as table:
        assert type(table) is blosc2.CTable
        assert table["text"][0] == "café"
    options = {"cache_policy": policy}
    if policy == blosc2.CachePolicy.DISK:
        options["cache_dir"] = tmp_path / "cache"
    with blosc2.open(url, **options) as table:
        assert isinstance(table, blosc2.RemoteCTable)
        assert table.cache_policy == policy
        assert table["text"][-1] == "東京"
        assert table["text"].null_count() == 1
    with pytest.raises(RuntimeError, match="closed"):
        table["text"][:]
    with blosc2.open(url) as table:
        assert table.cache_policy == blosc2.CachePolicy.MEMORY


def test_open_local_b2z_with_cache_dir(tmp_path):
    local = blosc2.CTable(Row, [(1, [1, 2], "one")], create_summary_index=False)
    path = tmp_path / "table.b2z"
    local.to_b2z(path)
    cache_dir = tmp_path / "cache"

    with blosc2.open(path, cache_dir=cache_dir) as table:
        assert isinstance(table, blosc2.RemoteCTable)
        assert table.where("x == 1").x[:].tolist() == [1]
    assert cache_dir.exists()
    assert list(cache_dir.rglob("active_generation.json"))
    assert list(cache_dir.rglob("*.b2nd"))
    with pytest.raises(NotImplementedError, match="cache_dir, not cache_path"):
        blosc2.open(path, cache_path=tmp_path / "table-cache.b2nd")


@pytest.mark.parametrize("suffix", [".b2z", ""])
def test_open_dispatches_remote_table_hierarchy(tmp_path, suffix, monkeypatch):
    local = blosc2.CTable(Row, [(1, [1, 2], "one")], create_summary_index=False)
    path = tmp_path / "tree.b2z"
    with blosc2.TreeStore(path, mode="w", threshold=0, _c_api=False) as tree:
        tree["group/table"] = local
        tree["group/array"] = blosc2.arange(5)
    url = f"memory://{tmp_path.name}-tree{suffix}"
    format_options = {} if suffix else {"source_format": "b2z"}
    fsspec.filesystem("memory").pipe(url, path.read_bytes())
    reads = []
    filesystem_type = type(fsspec.filesystem("memory"))
    original = filesystem_type.cat_file

    def counted(self, path, start=None, end=None, **kwargs):
        result = original(self, path, start=start, end=end, **kwargs)
        reads.append(len(result))
        return result

    monkeypatch.setattr(filesystem_type, "cat_file", counted)
    with blosc2.open(url, **format_options) as store:
        assert isinstance(store, blosc2.RemoteStore)
        table = store["group/table"]
    assert table["x"][0] == 1
    table.close()
    for target, options in (
        (url, {"dataset": "group/table"}),
        (url + "::group/table", {}),
        (url + "/group/table", {"lazy": True}),
    ):
        if not suffix and target != url:
            continue  # URL suffix parsing requires a recognizable archive suffix.
        reads.clear()
        with blosc2.open(target, **options, **format_options) as table:
            assert isinstance(table, blosc2.RemoteCTable)
            assert table["x"][0] == 1
            assert table.traffic.requests == len(reads)
            assert table.traffic.nbytes == sum(reads)
    with blosc2.open(url, dataset="group", **format_options) as group:
        assert isinstance(group, blosc2.RemoteStore)
        assert group.keys() == ["array", "table"]
        group.refresh()
        assert group.keys() == ["array", "table"]
    with blosc2.open(url, dataset="group/array", **format_options) as array:
        assert isinstance(array, blosc2.RemoteArray)
        np.testing.assert_array_equal(array[:], np.arange(5))
    with blosc2.open(
        url, lazy=False, cache_dir=tmp_path / "localized", _c_api=False, **format_options
    ) as store:
        assert isinstance(store, blosc2.TreeStore)
        assert store["group/table"]["x"][0] == 1


@pytest.mark.usefixtures("b2z_range_reads")
@needs_utf8
def test_parallel_metadata_benchmark(tmp_path, monkeypatch):
    import runpy
    import time
    from pathlib import Path

    benchmark = runpy.run_path(str(Path(__file__).resolve().parents[2] / "bench/remote_ctable_metadata.py"))

    @dataclasses.dataclass
    class TextRow:
        x: int
        y: float
        text: str = blosc2.field(blosc2.utf8(null_storage="mask"))

    local = blosc2.CTable(TextRow, [(1, 2.0, "café"), (2, 3.0, None)], create_summary_index=False)
    url = remote_table_url(tmp_path, local)
    filesystem_type = type(fsspec.filesystem("memory"))
    original = filesystem_type.cat_file

    def delayed(self, *args, **kwargs):
        time.sleep(0.002)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(filesystem_type, "cat_file", delayed)
    serial, expected = benchmark["run"](url, 1)
    buffered, buffered_values = benchmark["run"](url, 1)
    parallel, actual = benchmark["run"](url, 4)
    assert actual == expected
    assert buffered_values == expected
    assert serial["peak_metadata_reads"] == 1
    assert parallel["peak_metadata_reads"] > 1
    assert parallel["metadata"]["bytes"] <= serial["metadata"]["bytes"]
    assert buffered["metadata"]["bytes"] == parallel["metadata"]["bytes"]
    assert buffered["metadata"]["requests"] == parallel["metadata"]["requests"]
    with blosc2.open(url) as table:
        archive = table._remote_storage()._owner.archive
        original_read = archive._read_archive

        def fail(*args):
            raise OSError("injected range failure")

        with monkeypatch.context() as patch:
            patch.setattr(archive, "_read_archive", fail)
            with pytest.raises(OSError, match="injected range failure"):
                benchmark["metadata"](table)
            assert archive._read_archive is fail
        assert archive._read_archive == original_read
        assert benchmark["metadata"](table) == expected[0]

    # Large, uncompressed columns keep payloads out of the metadata prefixes.
    local = blosc2.CTable(
        TextRow,
        [(i, i / 7, None if i % 3 == 0 else f"東京 café {i}") for i in range(20000)],
        cparams={"clevel": 0},
        create_summary_index=False,
    )
    url = remote_table_url(tmp_path, local, name="row-payloads")
    serial, expected = benchmark["run"](url, 1, row_workers=1)
    buffered, buffered_values = benchmark["run"](url, 1)
    parallel, actual = benchmark["run"](url, 4)
    assert actual == buffered_values == expected
    assert serial["peak_row_reads"] == 1
    assert parallel["peak_row_reads"] > 1
    for key in ("requests", "bytes"):
        assert parallel["cold_rows"][key] == buffered["cold_rows"][key] == serial["cold_rows"][key]
    assert parallel["cache_bytes"] == serial["cache_bytes"]
    with blosc2.open(url) as table:
        benchmark["metadata"](table)
        archive = table._remote_storage()._owner.archive
        original_read = archive.read_transport
        with monkeypatch.context() as patch:
            patch.setattr(archive, "read_transport", fail)
            with pytest.raises(OSError, match="injected range failure"):
                list(table[:5])
            assert archive.read_transport is fail
        assert archive.read_transport == original_read
        assert repr(list(table[:5])) == expected[1]


@pytest.fixture(scope="module")
def parallel_rows_archive(tmp_path_factory):
    @dataclasses.dataclass
    class Mixed:
        x: int = blosc2.field(blosc2.int64(null_storage="mask"))
        y: float = blosc2.field(blosc2.float64())
        text: str = blosc2.field(blosc2.utf8(null_storage="mask"))

    # Only the first 16 live rows are selected; keep export after deletion cheap.
    # Uncompressed columns still exceed the 128-byte buffer and 1 KiB cache budgets.
    local = blosc2.CTable(
        Mixed,
        [(None if i % 7 == 0 else i, i / 3, None if i % 5 == 0 else f"🌦 café 東京 {i}") for i in range(128)],
        cparams={"clevel": 0},
        create_summary_index=False,
    )
    local.delete([2, 9])
    archive = tmp_path_factory.mktemp("parallel-rows") / "table.b2z"
    local.to_b2z(archive)
    return local, archive.read_bytes()


@pytest.mark.parametrize(
    "policy", [blosc2.CachePolicy.NONE, blosc2.CachePolicy.MEMORY, blosc2.CachePolicy.DISK]
)
@pytest.mark.parametrize("budget", [128, 1 << 20])
@needs_utf8
def test_parallel_rows_cache_policies(tmp_path, parallel_rows_archive, policy, budget):
    # Reuse only immutable source bytes; each case gets a distinct URL and fresh
    # caches, so no policy/budget case can benefit from another one's warm reads.
    local, archive = parallel_rows_archive
    url = f"memory://{tmp_path.name}-parallel-rows.b2z"
    fsspec.filesystem("memory").pipe(url, archive)
    options = {"cache_policy": policy, "row_buffer_bytes": budget, "metadata_buffer_bytes": budget}
    if policy == blosc2.CachePolicy.DISK:
        options["cache_dir"] = tmp_path / "cache"
    if policy != blosc2.CachePolicy.NONE:
        options["max_cache_bytes"] = 1024
    with blosc2.RemoteCTable(url, **options) as table:
        for selection in (slice(0, 5), slice(3, 12, 2), slice(8, 1, -2), [15, 0, 15, 3]):
            assert repr(list(table[selection])) == repr(list(local[selection]))
        assert repr(table[3]) == repr(local[3])
        assert table[:4].to_string() == local[:4].to_string()
        pd = pytest.importorskip("pandas")
        pd.testing.assert_frame_equal(table[:12].to_pandas(), local[:12].to_pandas())
        pytest.importorskip("pyarrow")
        assert table[:12].to_arrow().equals(local[:12].to_arrow())
        assert table.cache_bytes <= 1024
        if policy == blosc2.CachePolicy.NONE:
            assert table.cache_bytes == 0


def test_parallel_table_settings(tmp_path):
    local = blosc2.CTable(Row, [(1, [1, 2], "one")], create_summary_index=False)
    url = remote_table_url(tmp_path, local)
    with blosc2.open(url, max_concurrency=2) as table:
        assert table.max_concurrency == 2
        assert table.metadata_buffer_bytes == 8 << 20
        assert table.row_buffer_bytes == 64 << 20
        table.row_buffer_bytes = 256 << 20
        assert table[:1]._remote_read_storage().row_buffer_bytes == 256 << 20
        for name in ("max_concurrency", "metadata_buffer_bytes", "row_buffer_bytes"):
            for value, error in ((0, ValueError), (-1, ValueError), (True, TypeError), (1.5, TypeError)):
                with pytest.raises(error):
                    setattr(table, name, value)
                with pytest.raises(error):
                    blosc2.RemoteCTable(url, **{name: value})
        assert repr(list(table[:1])) == repr(list(local[:1]))
    for name in ("metadata_buffer_bytes", "row_buffer_bytes"):
        with pytest.raises((TypeError, NotImplementedError), match=name):
            blosc2.open(url, **{name: 1024})
    with blosc2.RemoteStore(url, _allow_array_root=True) as store:
        first, second = store[""], store[""]
        first.max_concurrency = 1
        assert second.max_concurrency == 8
        first.close()
        second.close()


def test_parallel_scheduler_budget_and_cleanup():
    import threading
    import time

    from blosc2.ctable_remote_read import run_reads

    lock = threading.Lock()
    active = peak = 0
    closed = []

    def fetch(size):
        nonlocal active, peak
        with lock:
            active += size
            peak = max(peak, active)
        try:
            time.sleep(0.01)
            return bytes(size)
        finally:
            with lock:
                active -= size

    def reader(i, size):
        try:
            data = yield fetch, (size,), size
            return len(data)
        finally:
            closed.append(i)

    values, reserved = run_reads(((i, reader(i, 4)) for i in range(12)), 8, 10)
    assert values == dict.fromkeys(range(12), 4)
    assert 4 < peak <= reserved <= 10
    assert sorted(closed) == list(range(12))
    values, reserved = run_reads(((i, reader(i, 20)) for i in range(2)), 8, 10)
    assert reserved == 20  # One oversized unit alone, never two together.
    assert active == 0

    closed.clear()

    def fail():
        raise OSError("injected worker failure")

    def broken():
        try:
            yield fail, (), 4
        finally:
            closed.append("broken")

    with pytest.raises(OSError, match="injected worker failure"):
        run_reads([(0, broken()), (1, reader(1, 4))], 2, 10)
    assert active == 0
    assert set(closed) == {"broken", 1}


@pytest.mark.parametrize(
    "policy", [blosc2.CachePolicy.NONE, blosc2.CachePolicy.MEMORY, blosc2.CachePolicy.DISK]
)
def test_parallel_rows_blocks_and_reopen(tmp_path, monkeypatch, policy):
    import threading

    @dataclasses.dataclass
    class Numbers:
        x: float
        y: float

    rng = np.random.default_rng(42)
    local = blosc2.CTable(
        Numbers,
        {"x": rng.normal(size=400000), "y": rng.normal(size=400000)},
        create_summary_index=False,
    )
    url = remote_table_url(tmp_path, local)
    writes = []
    original = blosc2.Proxy._write_blocks

    def write(self, *args):
        writes.append(threading.current_thread())
        return original(self, *args)

    monkeypatch.setattr(blosc2.Proxy, "_write_blocks", write)
    options = {"cache_policy": policy}
    if policy == blosc2.CachePolicy.DISK:
        options["cache_dir"] = tmp_path / "cache"
    with blosc2.RemoteCTable(url, **options) as table:
        before = table.traffic.nbytes
        assert list(table[:10]) == list(local[:10])
        assert table.traffic.nbytes - before < 2 << 20
        assert writes
        assert all(t is threading.current_thread() for t in writes)
    if policy == blosc2.CachePolicy.DISK:
        with blosc2.RemoteCTable(url, **options) as table:
            before = table.traffic.requests
            assert list(table[:10]) == list(local[:10])
            assert table.traffic.requests == before
            assert list(table[399990:]) == list(local[399990:])


@needs_utf8
def test_parallel_timestamp_and_projection(tmp_path):
    @dataclasses.dataclass
    class Timed:
        time: object = blosc2.field(blosc2.timestamp(unit="ns", null_storage="mask"))
        vec: object = blosc2.field(blosc2.ndarray((2,), dtype=blosc2.float32(), null_storage="mask"))
        text: str = blosc2.field(blosc2.utf8())

    local = blosc2.CTable(
        Timed,
        [(np.datetime64("2025-01-01", "ns"), [1, 2], "東京"), (None, None, "")],
        create_summary_index=False,
    )
    url = remote_table_url(tmp_path, local)
    with blosc2.open(url) as table:
        assert repr(list(table)) == repr(list(local))
        assert table.to_string() == local.to_string()
        pd = pytest.importorskip("pandas")
        pd.testing.assert_frame_equal(table.to_pandas(), local.to_pandas())
        pytest.importorskip("pyarrow")
        assert table.to_arrow().equals(local.to_arrow())
    with blosc2.open(url) as table:
        view = table[["text"]]
        assert list(view) == list(local[["text"]])
        assert "_cols/time" not in table._remote_storage()._owner.sources
        assert "_cols/vec" not in table._remote_storage()._owner.sources


@pytest.mark.parametrize("policy", [blosc2.CachePolicy.MEMORY, blosc2.CachePolicy.DISK])
@pytest.mark.parametrize("mutable", [False, True])
def test_batch_reference_preserves_warm_payload(tmp_path, policy, mutable):
    @dataclasses.dataclass
    class Payload:
        value: bytes = blosc2.field(blosc2.vlbytes(batch_rows=1))

    values = [np.random.default_rng(i).bytes(128_000) for i in range(2)]
    local = blosc2.CTable(Payload, [(value,) for value in values], create_summary_index=False)
    url = remote_table_url(tmp_path, local, "warm-batches")
    options = {"cache_dir": tmp_path / "cache"} if policy is blosc2.CachePolicy.DISK else {}
    artifact = tmp_path / "warm.b2z"
    cold = tmp_path / "cold.b2z"
    with blosc2.RemoteCTable(url, cache_policy=policy, **options) as table:
        assert table["value"][0] == values[0]
        retained = table.cache_bytes
        table.traffic.reset()
        table.save(artifact, mutable=mutable)
        table.save(cold, include_cache=False)
        assert table.traffic.requests == 0
    with blosc2.open(cold) as table:
        assert table.cache_bytes == 0
    with pytest.raises(ValueError, match="warm RemoteStore"):
        blosc2.open(artifact, cache_policy=blosc2.CachePolicy.NONE)
    if not mutable:
        with pytest.raises(ValueError, match="smaller than retained"):
            blosc2.open(artifact, max_cache_bytes=1)
    fsspec.filesystem("memory").rm(url)
    again = tmp_path / "again.b2z"
    with blosc2.open(artifact) as table:
        assert table.cache_bytes == retained
        table.traffic.reset()
        assert table["value"][0] == values[0]
        assert table.traffic.requests == 0
        table.save(again)
        with pytest.raises(FileNotFoundError):
            table["value"][1]
    with blosc2.open(again) as table:
        assert table["value"][0] == values[0]


def test_remote_legacy_list_metadata(tmp_path, monkeypatch):
    from blosc2.schema import ListSpec

    @dataclasses.dataclass
    class Lists:
        tags: list[int] = blosc2.field(blosc2.list(blosc2.int64(), batch_rows=None))  # noqa: RUF009

    original = ListSpec.to_metadata_dict

    def legacy_metadata(spec):
        result = original(spec)
        if result.get("batch_rows") is None:
            result.pop("batch_rows", None)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(ListSpec, "to_metadata_dict", legacy_metadata)
        local = blosc2.CTable(Lists, [([1, 2],), ([3],)], create_summary_index=False)
        url = remote_table_url(tmp_path, local, "legacy-list")
    with blosc2.open(url) as table:
        assert table["tags"][:] == [[1, 2], [3]]


def test_hdf5_table_source_and_virtual_validity():
    from blosc2.ctable_storage import _AllValidRows

    url, _ = pytables_hdf5_url("source-kind.h5")
    with blosc2.open(url, path="table") as table:
        assert table.source["kind"] == "hdf5"
    # Slicing a billion-row virtual mask must not allocate a billion-byte buffer.
    valid = _AllValidRows(10**9, (1024,))
    selected = valid[10:20]
    assert selected.strides == (0,)
    assert selected.all()
    np.testing.assert_array_equal(valid[[-1, 0]], [True, True])
    with pytest.raises(IndexError):
        valid[[10**9]]
