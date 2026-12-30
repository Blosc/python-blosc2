#######################################################################
# Copyright (c) 2026-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#######################################################################

"""DictStore tests, run against both backends (no TreeStore).

Every test here is meant to run against the Python backend and the C backend
(``_c_api=True``) via the ``c_api`` fixture.  Tests that exercise Python-only
internals (``map_tree``, ``working_dir``, ``member_window``, ...) or features the
C backend does not implement yet are skipped for ``c_api=True`` with a reason.
"""

import os
import pathlib
import shutil
import subprocess
import sys
import time
import zipfile

import numpy as np
import pytest

import blosc2
from blosc2.dict_store import DictStore


@pytest.fixture(params=[False, True], ids=["py", "c_api"])
def c_api(request):
    """Select the backend under test: Python (False) or C (True)."""
    return request.param


def make_dict_store(path, c_api, **kwargs):
    """Build a DictStore on the selected backend."""
    store = DictStore(path, _c_api=c_api, **kwargs)
    store._c_api = c_api
    return store


def test_store_tree_with_root_entry():
    from blosc2.info import format_store_tree

    assert format_store_tree({"": "", "a": ""}) == "/\n└── a"


@pytest.mark.parametrize("suffix", ["b2d", "b2z"])
@pytest.mark.parametrize("threshold", [0, 1024])
@pytest.mark.parametrize("native_writer", [False, True])
def test_percent_keys_interoperate(tmp_path, suffix, threshold, native_writer):
    path = tmp_path / f"keys.{suffix}"
    keys = ["/group/data", "/group-data", "/literal%41", "/Case", "/case", "/con", "/ñ"]
    if threshold == 0:
        # The Python EmbedStore disallows colons; external filenames escape them.
        keys.append("/a:b")
    with DictStore(path, mode="w", _c_api=native_writer, threshold=threshold) as writer:
        for i, key in enumerate(keys):
            writer[key] = np.arange(3) + i
    with DictStore(path, mode="r", _c_api=not native_writer) as reader:
        assert set(reader) == set(keys)
        for i, key in enumerate(keys):
            np.testing.assert_array_equal(reader[key][:], np.arange(3) + i)


@pytest.mark.parametrize("backend", ["memory", "b2d", "b2z"])
def test_native_keys_preserve_leading_slashes(tmp_path, backend):
    path = None if backend == "memory" else tmp_path / f"verbatim.{backend}"
    with DictStore(path, mode="w", _c_api=True, threshold=0) as store:
        store["/key"] = np.arange(3)
        store["key"] = np.arange(3) + 10
        assert set(store) == {"/key", "key"}
        assert set(store.keys()) == {"/key", "key"}
        assert {key for key, _ in store.items()} == {"/key", "key"}
        np.testing.assert_array_equal(store["/key"][:], np.arange(3))
        np.testing.assert_array_equal(store["key"][:], np.arange(3) + 10)
        del store["/key"]
        assert "/key" not in store
        assert "key" in store
        np.testing.assert_array_equal(store["key"][:], np.arange(3) + 10)
    if path is not None:
        with DictStore(path, mode="r", _c_api=True) as store:
            assert set(store) == {"key"}
            np.testing.assert_array_equal(store["key"][:], np.arange(3) + 10)


@pytest.mark.parametrize("backend", ["memory", "b2d", "b2z"])
def test_c_backend_creates_contiguous_inner_embed_store(tmp_path, backend):
    # C rejects non-contiguous inner stores, including when parameters are
    # supplied and the wrapper constructs the EmbedStore itself.
    path = None if backend == "memory" else str(tmp_path / f"contiguous.{backend}")
    expected = np.arange(4, dtype=np.int32)
    with DictStore(
        path,
        mode="w",
        _c_api=True,
        threshold=1024,
        cparams=blosc2.CParams(typesize=1, clevel=1),
    ) as store:
        store["/embedded"] = expected
        assert len(store) == 1
        np.testing.assert_array_equal(store["/embedded"][:], expected)
    if path is not None:
        with DictStore(path, mode="r", _c_api=True) as store:
            np.testing.assert_array_equal(store["/embedded"][:], expected)


@pytest.mark.parametrize("suffix", ["b2d", "b2z"])
def test_store_info(tmp_path, monkeypatch, suffix, c_api):
    with make_dict_store(tmp_path / f"info.{suffix}", c_api, mode="w") as store:
        assert dict(store.info_items)["entries"] == 0
        store["/group/a"] = np.arange(3)
        store["/other&b"] = np.arange(2)

        def no_leaf_reads(*args):
            pytest.fail("info must not open a leaf")

        monkeypatch.setattr(blosc2.DictStore, "__getitem__", no_leaf_reads)
        items = dict(store.info_items)
        assert items["type"] == type(store).__name__
        assert items["format"] == suffix
        assert "other&b" in str(store.info)
        assert "other&amp;b" in store.info._repr_html_()
        assert items["entries"] == 2
        assert items["contents"] == "/group/a\n/other&b"


def _rename_store_member(store_path, old_name, new_name):
    """Rename an external leaf inside a .b2d/.b2z store without changing its contents."""
    if str(store_path).endswith(".b2d"):
        old_path = os.path.join(store_path, old_name.replace("/", os.sep))
        new_path = os.path.join(store_path, new_name.replace("/", os.sep))
        os.rename(old_path, new_path)
        return

    tmp_zip = f"{store_path}.tmp"
    with zipfile.ZipFile(store_path, "r") as src, zipfile.ZipFile(tmp_zip, "w", zipfile.ZIP_STORED) as dst:
        for info in src.infolist():
            arcname = new_name if info.filename == old_name else info.filename
            dst.writestr(arcname, src.read(info.filename), compress_type=zipfile.ZIP_STORED)
    os.replace(tmp_zip, store_path)


@pytest.fixture(params=["b2d", "b2z"])
def populated_dict_store(request, c_api):
    """Create and populate a DictStore for tests.

    It is parametrized to use both zip (.b2z) and directory (.b2d)
    storage formats. It also handles cleanup of created files and
    directories.
    """
    storage_type = request.param
    path = f"test_dstore.{storage_type}"
    ext_path = "ext_node3.b2nd"

    # Setup: create and populate the store
    with make_dict_store(path, c_api, mode="w", threshold=None) as dstore:
        dstore["/node1"] = np.array([1, 2, 3])
        dstore["/node2"] = blosc2.ones(2)
        arr_external = blosc2.arange(3, urlpath=ext_path, mode="w")
        arr_external.vlmeta["description"] = "This is vlmeta for /dir1/node3"
        dstore["/dir1/node3"] = arr_external
        yield dstore, path

    # Teardown: clean up created files and directories
    if os.path.exists(ext_path):
        os.remove(ext_path)
    if os.path.isfile(path):
        os.remove(path)
    elif os.path.isdir(path):
        shutil.rmtree(path)


def test_basic_dstore(populated_dict_store):
    dstore, path = populated_dict_store
    assert "b2dict" in dstore.storage.meta
    assert set(dstore.keys()) == {"/node1", "/node2", "/dir1/node3"}
    assert np.all(dstore["/node1"][:] == np.array([1, 2, 3]))
    assert np.all(dstore["/node2"][:] == np.ones(2))
    assert np.all(dstore["/dir1/node3"][:] == np.arange(3))
    # The next is insecure, as vlmeta can be reclaimed by garbage collection
    # assert dstore["/dir1/node3"].vlmeta["description"] == "This is vlmeta for /dir1/node3"
    # This is safe, as we keep a reference to the node
    node3 = dstore["/dir1/node3"]
    assert node3.vlmeta["description"] == "This is vlmeta for /dir1/node3"

    del dstore["/node1"]
    assert "/node1" not in dstore

    # Persist and reopen
    dstore.close()
    with make_dict_store(path, dstore._c_api) as dstore_read:
        assert "b2dict" in dstore_read.storage.meta
        keys = set(dstore_read.keys())
        assert "/node2" in keys
        assert "/dir1/node3" in keys
        for key, value in dstore_read.items():
            assert hasattr(value, "shape")
            assert hasattr(value, "dtype")
            if key == "/dir1/node3":
                node3 = dstore_read["/dir1/node3"]
                assert node3.vlmeta["description"] == "This is vlmeta for /dir1/node3"


def test_external_value_set(populated_dict_store, c_api):
    dstore, _ = populated_dict_store
    node3 = dstore["/dir1/node3"]
    node3[:] = np.ones(3)
    assert np.all(node3[:] == np.ones(3))


def test_to_b2z_and_reopen(populated_dict_store):
    dstore, path = populated_dict_store
    dstore["/nodeA"] = np.arange(5)
    dstore["/nodeB"] = np.arange(6)
    dstore.close()

    with make_dict_store(path, dstore._c_api) as dstore_read:
        assert "/nodeA" in dstore_read
        assert "/nodeB" in dstore_read
        assert np.all(dstore_read["/nodeA"][:] == np.arange(5))
        assert np.all(dstore_read["/nodeB"][:] == np.arange(6))


def test_extensionless_path_policy(tmp_path, c_api):
    path = tmp_path / "test_dstore_extless"
    if c_api:
        # Required by the redesigned C API: no extensionless directory stores.
        for mode in ("w", "a", "r"):
            with pytest.raises(ValueError):
                make_dict_store(str(path), c_api, mode=mode)
            assert not path.exists()
        return

    with make_dict_store(str(path), c_api, mode="w") as dstore:
        dstore["/node1"] = np.arange(4)

    assert path.is_dir()
    assert (path / "embed.b2e").exists()

    with make_dict_store(str(path), c_api, mode="r") as dstore:
        assert np.array_equal(dstore["/node1"][:], np.arange(4))

    opened = blosc2.open(str(path), mode="r", _c_api=c_api)
    assert isinstance(opened, DictStore)
    assert np.array_equal(opened["/node1"][:], np.arange(4))


def test_to_b2z_from_readonly_b2d(tmp_path, c_api):
    b2d_path = str(tmp_path / "test_to_b2z_from_readonly.b2d")
    b2z_path = str(tmp_path / "test_to_b2z_from_readonly.b2z")

    with make_dict_store(b2d_path, c_api, mode="w") as dstore:
        dstore["/nodeA"] = np.arange(5)
        dstore["/nodeB"] = np.arange(6)

    with make_dict_store(b2d_path, c_api, mode="r") as dstore:
        packed = dstore.to_b2z(filename=b2z_path)
        assert packed.endswith(b2z_path)

    with make_dict_store(b2z_path, c_api, mode="r") as dstore:
        assert np.all(dstore["/nodeA"][:] == np.arange(5))
        assert np.all(dstore["/nodeB"][:] == np.arange(6))


def test_to_b2z_accepts_positional_filename(tmp_path, c_api):
    b2d_path = str(tmp_path / "test_to_b2z_positional_filename.b2d")
    b2z_path = str(tmp_path / "test_to_b2z_positional_filename.b2z")

    with make_dict_store(b2d_path, c_api, mode="w") as dstore:
        dstore["/nodeA"] = np.arange(5)

    with make_dict_store(b2d_path, c_api, mode="r") as dstore:
        packed = dstore.to_b2z(b2z_path)
        assert packed.endswith(b2z_path)

    with make_dict_store(b2z_path, c_api, mode="r") as dstore:
        assert np.all(dstore["/nodeA"][:] == np.arange(5))


def test_to_b2d_from_readonly_b2z(tmp_path, c_api):
    b2z_path = tmp_path / "test_to_b2d_src.b2z"
    b2d_path = tmp_path / "test_to_b2d_dst.b2d"

    with make_dict_store(str(b2z_path), c_api, mode="w") as dstore:
        dstore["/nodeA"] = np.arange(5)
        dstore["/nodeB"] = np.arange(6)

    with make_dict_store(str(b2z_path), c_api, mode="r") as dstore:
        unpacked = dstore.to_b2d(str(b2d_path))
        assert unpacked == os.path.abspath(b2d_path)

    with make_dict_store(str(b2d_path), c_api, mode="r") as dstore:
        assert np.all(dstore["/nodeA"][:] == np.arange(5))
        assert np.all(dstore["/nodeB"][:] == np.arange(6))


def test_to_b2d_overwrite_existing_raises(tmp_path, c_api):
    b2z_path = tmp_path / "test_to_b2d_existing.b2z"
    b2d_path = tmp_path / "test_to_b2d_existing.b2d"

    with make_dict_store(str(b2z_path), c_api, mode="w") as dstore:
        dstore["/nodeA"] = np.arange(5)
    b2d_path.mkdir()

    with make_dict_store(str(b2z_path), c_api, mode="r") as dstore, pytest.raises(FileExistsError):
        dstore.to_b2d(str(b2d_path))

    with make_dict_store(str(b2z_path), c_api, mode="r") as dstore:
        dstore.to_b2d(str(b2d_path), overwrite=True)

    with make_dict_store(str(b2d_path), c_api, mode="r") as dstore:
        assert np.all(dstore["/nodeA"][:] == np.arange(5))


def test_to_b2d_accepts_non_b2z_urlpath_extension(tmp_path, c_api):
    if c_api:
        pytest.skip("C API requires .b2d/.b2z paths; arbitrary directory suffixes are Python-only")
    b2z_path = tmp_path / "test_to_b2d_src.b2z"
    b2d_path = tmp_path / "test_to_b2d_dst.b2nd"

    with make_dict_store(str(b2z_path), c_api, mode="w") as dstore:
        dstore["/nodeA"] = np.arange(5)

    with make_dict_store(str(b2z_path), c_api, mode="r") as dstore:
        unpacked = dstore.to_b2d(str(b2d_path))
        assert unpacked == os.path.abspath(b2d_path)

    with make_dict_store(str(b2d_path), c_api, mode="r") as dstore:
        assert np.all(dstore["/nodeA"][:] == np.arange(5))


def test_to_b2z_from_readonly_b2z_raises(tmp_path, c_api):
    b2z_path = str(tmp_path / "test_to_b2z_readonly_zip.b2z")
    out_path = str(tmp_path / "test_to_b2z_readonly_zip_out.b2z")

    with make_dict_store(b2z_path, c_api, mode="w") as dstore:
        dstore["/nodeA"] = np.arange(5)

    with (
        make_dict_store(b2z_path, c_api, mode="r") as dstore,
        pytest.raises(ValueError, match=r"\.b2z (DictStore )?opened in read mode"),
    ):
        dstore.to_b2z(filename=out_path)


def test_map_tree_precedence(populated_dict_store, c_api):
    if c_api:
        pytest.skip("C backend has no map_tree")
    dstore, path = populated_dict_store
    # Create external file and add to dstore
    ext_path = "ext_nodeX.b2nd"
    arr_external = blosc2.arange(4, urlpath=ext_path, mode="w")
    dstore["/nodeX"] = np.arange(4)  # in embed store
    dstore["/externalX"] = arr_external  # in map_tree
    dstore.close()

    # Reopen and check map_tree precedence
    with make_dict_store(path, c_api, mode="r") as dstore_read:
        # Should prefer external file if key is in map_tree
        assert "/externalX" in dstore_read.map_tree
        arr = dstore_read["/externalX"]
        assert np.all(arr[:] == np.arange(4))
    if os.path.exists(ext_path):
        os.remove(ext_path)


def test_len_and_iter(populated_dict_store):
    dstore, path = populated_dict_store
    # The fixture already adds 3 nodes
    for i in range(3, 10):
        dstore[f"/node_{i}"] = np.full((5,), i)
    dstore.close()

    with make_dict_store(path, dstore._c_api) as dstore_read:
        keys = set(dstore_read)
        assert len(dstore_read) == 10
        expected_keys = {"/node1", "/node2", "/dir1/node3"} | {f"/node_{i}" for i in range(3, 10)}
        assert keys == expected_keys


def test_without_embed(populated_dict_store, c_api):
    if c_api:
        pytest.skip("C backend has no map_tree / working_dir")
    dstore, path = populated_dict_store
    # For this test, we want to start with a clean state
    if os.path.isfile(path):
        os.remove(path)
    elif os.path.isdir(path):
        shutil.rmtree(path)

    # Create a DictStore without embed files
    with make_dict_store(path, c_api, mode="w", threshold=None) as dstore_new:
        ext_path = "ext_node3.b2nd"
        arr_external = blosc2.arange(3, urlpath=ext_path, mode="w")
        arr_external.vlmeta["description"] = "This is vlmeta for /dir1/node3"
        dstore_new["/dir1/node3"] = arr_external
        assert "/dir1/node3" in dstore_new.map_tree

    if path.endswith(".b2z"):
        with zipfile.ZipFile(path, "r") as zf:
            # Check that the external file is present
            assert "-dir1-node3.b2nd" in zf.namelist()

    # Reopen and check vlmeta
    with make_dict_store(path, c_api, mode="r") as dstore_read:
        assert list(dstore_read.keys()) == ["/dir1/node3"]
        node3 = dstore_read["/dir1/node3"]
        assert node3.vlmeta["description"] == "This is vlmeta for /dir1/node3"
        # Check that the value is read-only
        with pytest.raises(ValueError):
            node3[:] = np.arange(5)


def test_store_and_retrieve_schunk_in_dict(tmp_path, c_api):
    # Create a small SChunk and store it in a DictStore
    data = b"This is a tiny schunk"
    schunk = blosc2.SChunk(chunksize=None, data=data)
    vlmeta = "DictStore tiny schunk"
    schunk.vlmeta["description"] = vlmeta

    path = str(tmp_path / "test_dstore_schunk_embed.b2z")
    with make_dict_store(path, c_api, mode="w") as dstore:
        dstore["/schunk"] = schunk
        value = dstore["/schunk"]
        assert isinstance(value, blosc2.SChunk)
        assert value.nbytes == len(data)
        assert value[:] == data
        assert value.vlmeta["description"] == vlmeta


def test_external_schunk_file_and_reopen(tmp_path, c_api):
    if c_api:
        pytest.skip("C backend has no map_tree")
    essch_extern = str(tmp_path / "ext_schunk.b2f")

    # Create an external SChunk on disk with '.b2f'
    data = b"External schunk data"
    storage = blosc2.Storage(urlpath=essch_extern, mode="w")
    schunk_ext = blosc2.SChunk(chunksize=None, data=data, storage=storage)
    schunk_ext.vlmeta["description"] = "External SChunk"

    path = str(tmp_path / "test_dstore_schunk_external.b2z")
    with make_dict_store(path, c_api, mode="w", threshold=None) as dstore:
        # With threshold=None and external value, it should be stored as external file in map_tree
        dstore["/dir1/schunk_ext"] = schunk_ext
        assert "/dir1/schunk_ext" in dstore.map_tree
        # It should point to a .b2f file
        assert dstore.map_tree["/dir1/schunk_ext"].endswith(".b2f")

    # Zip should contain the .b2f
    with zipfile.ZipFile(path, "r") as zf:
        assert "-dir1-schunk_ext.b2f" in zf.namelist()

    # Reopen and verify contents and type
    with make_dict_store(path, c_api, mode="r") as dstore_read:
        value = dstore_read["/dir1/schunk_ext"]
        assert isinstance(value, blosc2.SChunk)
        assert value[:] == data
        assert value.vlmeta["description"] == "External SChunk"


def test_store_and_retrieve_objectarray_in_dict(tmp_path, c_api):
    if c_api:
        pytest.skip("C backend set() does not support ObjectArray yet")
    path = tmp_path / "test_dstore_objectarray_embed.b2z"
    values = [{"name": "alpha", "count": 1}, None, ("tuple", 2), [1, "two", b"three"]]

    oarr = blosc2.ObjectArray()
    oarr.extend(values)

    with make_dict_store(str(path), c_api, mode="w") as dstore:
        dstore["/objectarray"] = oarr
        value = dstore["/objectarray"]
        assert isinstance(value, blosc2.ObjectArray)
        assert list(value) == values

    with make_dict_store(str(path), c_api, mode="r") as dstore_read:
        value = dstore_read["/objectarray"]
        assert isinstance(value, blosc2.ObjectArray)
        assert list(value) == values


def test_external_objectarray_file_and_reopen(tmp_path, c_api):
    if c_api:
        pytest.skip("C backend set() does not support ObjectArray yet")
    ext_path = tmp_path / "ext_objectarray.b2frame"
    path = tmp_path / "test_dstore_objectarray_external.b2z"
    values = ["alpha", {"nested": True}, None, (1, 2, 3)]

    oarr = blosc2.ObjectArray(urlpath=str(ext_path), mode="w", contiguous=True)
    oarr.extend(values)
    oarr.vlmeta["description"] = "External ObjectArray"

    with make_dict_store(str(path), c_api, mode="w", threshold=None) as dstore:
        dstore["/dir1/objectarray_ext"] = oarr
        assert "/dir1/objectarray_ext" in dstore.map_tree
        assert dstore.map_tree["/dir1/objectarray_ext"].endswith(".b2f")

    with zipfile.ZipFile(path, "r") as zf:
        assert "-dir1-objectarray_ext.b2f" in zf.namelist()

    with make_dict_store(str(path), c_api, mode="r") as dstore_read:
        value = dstore_read["/dir1/objectarray_ext"]
        assert isinstance(value, blosc2.ObjectArray)
        assert list(value) == values
        assert value.vlmeta["description"] == "External ObjectArray"


@pytest.mark.parametrize("storage_type", ["b2d", "b2z"])
def test_discovery_reopens_renamed_ndarray(storage_type, tmp_path, c_api):
    if c_api:
        pytest.skip("C backend has no map_tree / metadata discovery")
    path = tmp_path / f"test_renamed_ndarray.{storage_type}"
    ext_path = tmp_path / "renamed_array_source.b2nd"

    with make_dict_store(str(path), c_api, mode="w", threshold=None) as dstore:
        arr_external = blosc2.arange(5, urlpath=str(ext_path), mode="w")
        arr_external.vlmeta["description"] = "Renamed NDArray"
        dstore["/dir1/node3"] = arr_external

    old_name = "-dir1-node3.b2nd"
    new_name = "-dir1-node3.weird"
    _rename_store_member(str(path), old_name, new_name)

    with pytest.warns(UserWarning, match=r"node3\.weird'.*NDArray.*expected '\.b2nd'"):
        dstore_read = make_dict_store(str(path), c_api, mode="r")
    with dstore_read:
        assert dstore_read.map_tree["/dir1/node3"] == new_name
        node3 = dstore_read["/dir1/node3"]
        assert isinstance(node3, blosc2.NDArray)
        assert np.array_equal(node3[:], np.arange(5))
        assert node3.vlmeta["description"] == "Renamed NDArray"


@pytest.mark.parametrize("storage_type", ["b2d", "b2z"])
def test_discovery_reopens_renamed_objectarray(storage_type, tmp_path, c_api):
    if c_api:
        pytest.skip("C backend has no map_tree / metadata discovery")
    path = tmp_path / f"test_renamed_objectarray.{storage_type}"
    ext_path = tmp_path / "renamed_objectarray_source.b2frame"
    values = ["alpha", {"nested": True}, None, (1, 2, 3)]

    oarr = blosc2.ObjectArray(urlpath=str(ext_path), mode="w", contiguous=True)
    oarr.extend(values)
    oarr.vlmeta["description"] = "Renamed ObjectArray"

    with make_dict_store(str(path), c_api, mode="w", threshold=None) as dstore:
        dstore["/dir1/objectarray_ext"] = oarr

    old_name = "-dir1-objectarray_ext.b2f"
    new_name = "-dir1-objectarray_ext.renamed"
    _rename_store_member(str(path), old_name, new_name)

    with pytest.warns(UserWarning, match=r"objectarray_ext\.renamed'.*ObjectArray.*expected '\.b2f'"):
        dstore_read = make_dict_store(str(path), c_api, mode="r")
    with dstore_read:
        assert dstore_read.map_tree["/dir1/objectarray_ext"] == new_name
        value = dstore_read["/dir1/objectarray_ext"]
        assert isinstance(value, blosc2.ObjectArray)
        assert list(value) == values
        assert value.vlmeta["description"] == "Renamed ObjectArray"


def test_metadata_discovery_reopens_lazyexpr_leaf(tmp_path, c_api):
    if c_api:
        pytest.skip("C backend has no map_tree / metadata discovery")
    path = tmp_path / "test_unsupported_lazyexpr.b2d"

    with make_dict_store(str(path), c_api, mode="w") as dstore:
        dstore["/embedded"] = np.arange(3)

    a = blosc2.asarray(np.arange(5), urlpath=str(tmp_path / "a.b2nd"), mode="w")
    b = blosc2.asarray(np.arange(5), urlpath=str(tmp_path / "b.b2nd"), mode="w")
    expr = a + b
    expr_path = path / "-unsupported_lazyexpr.b2nd"
    expr.save(str(expr_path))

    dstore_read = make_dict_store(str(path), c_api, mode="r", deserialize="full")
    with dstore_read:
        assert "/unsupported_lazyexpr" in dstore_read
        assert "/embedded" in dstore_read
        value = dstore_read["/unsupported_lazyexpr"]
        assert isinstance(value, blosc2.LazyExpr)
        np.testing.assert_array_equal(value[:], np.arange(5) * 2)


def _digest_value(value):
    """Return a bytes digest of a stored value."""
    if isinstance(value, blosc2.SChunk):
        return bytes(value[:])
    # NDArray and potentially C2Array expose slicing to get numpy array
    arr = value[:]
    try:
        # numpy-like
        return np.ascontiguousarray(arr).tobytes()
    except Exception:
        # Fallback to bytes if possible
        return bytes(arr)


def test_values_union_and_precedence(tmp_path, c_api):
    if c_api:
        pytest.skip("C backend has no map_tree precedence")
    # Build a store where a key exists both in embed and as external; external should take precedence in values()
    path = tmp_path / "test_values.dstore.b2z"
    ext_path = tmp_path / "dup_external.b2nd"
    with make_dict_store(str(path), c_api, mode="w", threshold=None) as dstore:
        # First, put an embedded value for /dup
        embed_arr = np.arange(3)
        dstore["/dup"] = embed_arr
        embed_digest = np.ascontiguousarray(embed_arr).tobytes()
        # Now, create an external array for the same key; map_tree should take precedence
        arr_external = blosc2.arange(5, urlpath=str(ext_path), mode="w")
        dstore["/dup"] = arr_external
        assert "/dup" in dstore.map_tree
    # Reopen read-only and verify
    with make_dict_store(str(path), c_api, mode="r") as dstore_read:
        # Collect digests from values()
        values_digests = {_digest_value(v) for v in dstore_read.values()}
        # The external content digest should be present, and the embedded one absent
        external_digest = (
            np.arange(5).astype(np.int64).tobytes()
            if np.arange(5).dtype != np.int64
            else np.arange(5).tobytes()
        )
        assert external_digest in values_digests
        assert embed_digest not in values_digests


def test_values_match_items_values(populated_dict_store, c_api):
    dstore, path = populated_dict_store
    # Add a couple of extra nodes
    dstore["/A"] = np.arange(4)
    dstore["/B"] = blosc2.ones(3)
    # Overwrite one with external to ensure mix
    ext_path = "A_ext.b2nd"
    arr_external = blosc2.arange(4, urlpath=ext_path, mode="w")
    dstore["/A"] = arr_external
    dstore.close()

    with make_dict_store(path, c_api, mode="r") as dstore_read:
        items_values = {_digest_value(v) for _, v in dstore_read.items()}
        values_values = {_digest_value(v) for v in dstore_read.values()}
        assert items_values == values_values

    if os.path.exists(ext_path):
        os.remove(ext_path)


def test_b2d_close_no_b2z_creation(tmp_path, c_api):
    """Test that closing a .b2d DictStore doesn't create a .b2z file."""
    b2d_path = str(tmp_path / "test_no_b2z.b2d")
    expected_b2z_path = str(tmp_path / "test_no_b2z.b2z")

    # Create and use a .b2d DictStore
    with make_dict_store(b2d_path, c_api, mode="w") as dstore:
        dstore["/node1"] = np.array([1, 2, 3])
        dstore["/node2"] = blosc2.ones(5)

    # After closing, the .b2d directory should exist but no .b2z file should be created
    assert os.path.isdir(b2d_path), "The .b2d directory should exist"
    assert not os.path.exists(expected_b2z_path), "No .b2z file should be created from .b2d directory"

    # Verify we can reopen the directory store
    with make_dict_store(b2d_path, c_api, mode="r") as dstore_read:
        assert "/node1" in dstore_read
        assert "/node2" in dstore_read
        assert np.array_equal(dstore_read["/node1"][:], [1, 2, 3])
        assert np.array_equal(dstore_read["/node2"][:], np.ones(5))


def test_get_method_with_map_tree(populated_dict_store):
    """Test that get() method works with both map_tree and embed store keys."""
    dstore, path = populated_dict_store

    # Test getting existing keys from both stores
    assert np.array_equal(dstore.get("/node1"), np.array([1, 2, 3]))  # embed store
    assert np.array_equal(dstore.get("/dir1/node3"), np.arange(3))  # map_tree

    # Test getting non-existent key returns default
    assert dstore.get("/nonexistent") is None
    assert dstore.get("/nonexistent", "default") == "default"

    # Test after reopening
    dstore.close()
    with make_dict_store(path, dstore._c_api) as dstore_read:
        assert np.array_equal(dstore_read.get("/node2"), np.ones(2))  # embed store
        assert np.array_equal(dstore_read.get("/dir1/node3"), np.arange(3))  # map_tree
        assert dstore_read.get("/missing", 42) == 42


def test_delitem_with_map_tree_keys(populated_dict_store, c_api):
    """Test that __delitem__ properly handles both map_tree and embed store keys."""
    if c_api:
        pytest.skip("C backend has no map_tree / _estore")
    dstore, path = populated_dict_store

    # Verify initial state
    assert "/dir1/node3" in dstore.map_tree
    assert "/node1" in dstore._estore
    assert len(dstore) == 3

    # Delete external file (map_tree key)
    del dstore["/dir1/node3"]
    assert "/dir1/node3" not in dstore.map_tree
    assert "/dir1/node3" not in dstore
    assert len(dstore) == 2

    # Delete embed store key
    del dstore["/node1"]
    assert "/node1" not in dstore._estore
    assert "/node1" not in dstore
    assert len(dstore) == 1

    # Verify remaining key
    assert "/node2" in dstore

    # Test deleting non-existent key raises KeyError
    with pytest.raises(KeyError, match="Key '/nonexistent' not found"):
        del dstore["/nonexistent"]


def test_delitem_removes_physical_files(tmp_path, c_api):
    """Test that deleting map_tree keys removes the actual files from disk."""
    if c_api:
        pytest.skip("C backend has no working_dir")
    path = str(tmp_path / "test_delitem_files.b2d")
    ext_path = str(tmp_path / "test_external.b2nd")

    with make_dict_store(path, c_api, mode="w", threshold=None) as dstore:
        # Create external file
        arr_external = blosc2.arange(5, urlpath=ext_path, mode="w")
        dstore["/external"] = arr_external

        # Verify file exists in working directory
        expected_file = os.path.join(dstore.working_dir, "-external.b2nd")
        assert os.path.exists(expected_file)

        # Delete the key
        del dstore["/external"]

        # Verify file is removed
        assert not os.path.exists(expected_file)
        assert "/external" not in dstore.map_tree


def test_get_with_different_types(tmp_path, c_api):
    """Test get() method with different value types (NDArray, SChunk)."""
    path = str(tmp_path / "test_get_types.b2z")

    with make_dict_store(path, c_api, mode="w") as dstore:
        # Store different types
        dstore["/ndarray"] = np.array([1, 2, 3])
        dstore["/ones"] = blosc2.ones(3)

        # Create SChunk
        schunk = blosc2.SChunk(chunksize=None, data=b"test data")
        dstore["/schunk"] = schunk

        # Test getting each type
        ndarray_val = dstore.get("/ndarray")
        assert isinstance(ndarray_val, blosc2.NDArray)
        assert np.array_equal(ndarray_val[:], [1, 2, 3])

        ones_val = dstore.get("/ones")
        assert isinstance(ones_val, blosc2.NDArray)
        assert np.array_equal(ones_val[:], np.ones(3))

        schunk_val = dstore.get("/schunk")
        assert isinstance(schunk_val, blosc2.SChunk)
        assert schunk_val[:] == b"test data"


def test_open_context_manager(populated_dict_store, c_api):
    """Test opening via blosc2.open as a context manager."""
    dstore_fixture, path = populated_dict_store
    # Close the fixture store to ensure data is written to disk
    dstore_fixture.close()

    # blosc2.open forwards _c_api to the DictStore factory, so each backend reopens its own store
    # (a DictStore's container carries both b2embed and b2dict, and b2dict is checked first).
    with blosc2.open(path, mode="r", mmap_mode="r", _c_api=c_api) as dstore:
        assert isinstance(dstore, DictStore)
        assert "b2dict" in dstore.storage.meta
        assert "/node1" in dstore
        assert np.array_equal(dstore["/node1"][:], np.array([1, 2, 3]))


@pytest.mark.parametrize("storage_type", ["b2d", "b2z"])
def test_python_store_is_readable_by_the_c_backend(storage_type, tmp_path):
    """A DictStore written by the Python backend keeps the inner EmbedStore's own `b2embed`
    signature next to the container's `b2dict` marker, so it is still a valid EmbedStore and
    the C backend can open it (cross-backend read)."""
    path = str(tmp_path / f"cross_backend.{storage_type}")

    with DictStore(path, mode="w", _c_api=False) as dstore:
        dstore["/node1"] = np.arange(3)

    with DictStore(path, mode="r", _c_api=True) as dstore:
        assert "b2dict" in dstore.storage.meta
        assert np.array_equal(dstore["/node1"][:], np.arange(3))


@pytest.mark.parametrize("storage_type", ["b2d", "b2z"])
def test_c_store_is_readable_by_the_python_backend(storage_type, tmp_path):
    """The C backend records its V2 serialization in `b2embed`; the Python backend detects that
    version on open, so it reads a C-written store without a `_serialize_version` hint."""
    path = str(tmp_path / f"cross_backend_c.{storage_type}")

    with DictStore(path, mode="w", _c_api=True) as dstore:
        dstore["/node1"] = np.arange(3)

    with DictStore(path, mode="r", _c_api=False) as dstore:
        assert np.array_equal(dstore["/node1"][:], np.arange(3))


@pytest.mark.parametrize("storage_type", ["b2d", "b2z"])
def test_mmap_mode_read_access(storage_type, tmp_path, c_api):
    path = tmp_path / f"test_mmap_dstore.{storage_type}"
    external_path = tmp_path / "external_node.b2nd"

    with make_dict_store(str(path), c_api, mode="w", threshold=None) as dstore:
        dstore["/embedded"] = np.arange(16)
        external = blosc2.arange(32, urlpath=str(external_path), mode="w")
        dstore["/external"] = external

    with make_dict_store(str(path), c_api, mode="r", mmap_mode="r") as dstore:
        assert np.array_equal(dstore["/embedded"][3:7], np.arange(3, 7))
        assert np.array_equal(dstore["/external"][11:15], np.arange(11, 15))


def test_mmap_mode_validation(tmp_path, c_api):
    path = tmp_path / "test_mmap_validation.b2z"

    with pytest.raises(ValueError, match="mmap_mode must be None or 'r'"):
        make_dict_store(str(path), c_api, mode="r", mmap_mode="r+")

    with pytest.raises(ValueError, match="mmap_mode='r' requires mode='r'"):
        make_dict_store(str(path), c_api, mode="a", mmap_mode="r")


def test_b2z_double_open_append_no_corruption(tmp_path, c_api):
    """Opening a .b2z store twice in append mode must not corrupt the archive.

    Regression test: previously, GC of the first open's DictStore triggered
    ``to_b2z()`` which overwrote the archive with a near-empty ZIP, causing the
    second open to fail with ``blosc2_schunk_open_offset`` returning NULL.
    """
    path = str(tmp_path / "double_open.b2z")

    with make_dict_store(path, c_api, mode="w") as ds:
        ds["/arr"] = blosc2.arange(20)

    # First open — no explicit close (simulates the GC-triggered path)
    ds1 = make_dict_store(path, c_api, mode="a")
    assert np.array_equal(ds1["/arr"][:], np.arange(20))
    del ds1  # GC; must NOT corrupt the archive

    # Second open — must succeed and see correct data
    with make_dict_store(path, c_api, mode="a") as ds2:
        assert np.array_equal(ds2["/arr"][:], np.arange(20))


B2Z_READER_SCRIPT = """
import sys
import time
import numpy as np
from blosc2.dict_store import DictStore

path, deadline = sys.argv[1], float(sys.argv[2])
nreads = 0
while time.time() < deadline:
    with DictStore(path, mode="r") as dstore:
        assert np.array_equal(dstore["/node1"][:], np.arange(1000))
    nreads += 1
print(nreads)
"""


@pytest.mark.heavy
@pytest.mark.skipif(sys.platform == "win32", reason="an in-use target cannot be replaced on Windows")
@pytest.mark.skipif(blosc2.IS_WASM, reason="wasm32 does not support subprocesses")
def test_to_b2z_atomic_replace(tmp_path):
    """Rewriting a .b2z with to_b2z() must never expose a torn file to readers.

    A subprocess keeps re-opening and reading the target while the parent
    rewrites it in a loop; zero read failures allowed (the pre-atomic-replace
    behavior wrote the zip in place, so readers saw truncated archives).
    """
    b2d_path = str(tmp_path / "src.b2d")
    b2z_path = str(tmp_path / "shared.b2z")

    with DictStore(b2d_path, mode="w") as dstore:
        dstore["/node1"] = np.arange(1000)
        dstore.to_b2z(filename=b2z_path)

    deadline = time.time() + 2.5
    with DictStore(b2d_path, mode="r") as dstore:
        reader = subprocess.Popen(
            [sys.executable, "-c", B2Z_READER_SCRIPT, b2z_path, str(deadline)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        nwrites = 0
        while time.time() < deadline:
            dstore.to_b2z(filename=b2z_path, overwrite=True)
            nwrites += 1
        out, err = reader.communicate(timeout=60)

    assert reader.returncode == 0, f"reader failed after {nwrites} rewrites:\n{err}"
    assert int(out) > 0, "the reader never completed a read"
    assert nwrites > 0
    # No temp leftovers next to the target
    leftovers = [f for f in os.listdir(tmp_path) if f.endswith(".b2z.tmp")]
    assert leftovers == []


def test_dict_store_overwrite_key_across_tiers(tmp_path, c_api):
    # Regression: overwrite semantics used to depend on value size.  Embedded
    # keys refused overwrite ("already exists"), and an embed->external
    # overwrite kept the stale embedded value, double-counting the key and
    # resurrecting the old value after a delete.
    # embed -> embed
    with make_dict_store(str(tmp_path / "d1.b2z"), c_api, mode="w", threshold=10**9) as dstore:
        dstore["/a"] = np.array([1, 2, 3])
        dstore["/a"] = np.array([4, 5, 6])
        assert dstore["/a"][:].tolist() == [4, 5, 6]
        assert len(dstore) == 1

    # embed -> external, then delete
    with make_dict_store(str(tmp_path / "d2.b2z"), c_api, mode="w", threshold=100) as dstore:
        dstore["/k"] = np.array([1, 2, 3], dtype=np.int8)  # embedded
        dstore["/k"] = np.arange(1000)  # external overwrite
        assert len(dstore) == 1
        assert dstore["/k"][:5].tolist() == [0, 1, 2, 3, 4]
        del dstore["/k"]
        assert "/k" not in dstore

    # external -> embed
    with make_dict_store(str(tmp_path / "d3.b2z"), c_api, mode="w", threshold=100) as dstore:
        dstore["/k"] = np.arange(1000)  # external
        dstore["/k"] = np.array([9], dtype=np.int8)  # embedded overwrite
        assert len(dstore) == 1
        assert dstore["/k"][:].tolist() == [9]


def test_member_window(populated_dict_store, c_api):
    """Where a leaf's frame lies in a .b2z, for a reader that can take a window.

    A zip store writes each external leaf uncompressed, so those bytes are the
    frame the leaf would have been written as on its own -- which is what lets a
    server hand a byte-range reader the window instead of rebuilding the leaf.
    """
    dstore, path = populated_dict_store
    dstore.close()
    reopened = make_dict_store(path, c_api, mode="r")

    if path.endswith(".b2d"):  # a directory store keeps each leaf in a file
        assert all(reopened.member_window(key) is None for key in reopened)
        return

    raw = pathlib.Path(path).read_bytes()
    windows = {key: reopened.member_window(key) for key in reopened}
    assert any(window is not None for window in windows.values())
    for key, window in windows.items():
        if window is None:
            # An embedded leaf lives inside the store's own compressed
            # super-chunk, so it has no window in the file to point at
            assert key in reopened
            continue
        offset, nbytes = window
        frame = raw[offset : offset + nbytes]
        assert frame[2:9] == b"b2frame"  # a whole frame, starting where it says
        assert np.array_equal(blosc2.from_cframe(frame)[:], reopened[key][:])
    # ... and nothing is claimed for what has no window of its own
    assert reopened.member_window("/nope") is None


@pytest.mark.parametrize("backend", ["memory", "b2d", "b2z"])
def test_c_member_window_external_embedded_and_verbatim_keys(tmp_path, backend):
    path = None if backend == "memory" else str(tmp_path / f"windows.{backend}")
    expected = np.arange(100, dtype=np.int32)
    key = "group/á-%26&b"
    with DictStore(path, mode="w", _c_api=True, threshold=32) as store:
        store[key] = expected
        store["small"] = np.arange(1, dtype=np.int8)
        assert store.member_window(key) is None  # Only RDONLY B2Z handles have windows.
    if path is None:
        return
    with DictStore(path, mode="r", _c_api=True) as store:
        assert store.member_window("small") is None
        assert store.member_window("/missing") is None
        window = store.member_window(key)
        assert store.member_window("/" + key) is None
        if backend == "b2d":
            assert window is None
        else:
            offset, length = window
            frame = pathlib.Path(path).read_bytes()[offset : offset + length]
            np.testing.assert_array_equal(blosc2.from_cframe(frame)[:], expected)
        np.testing.assert_array_equal(store["small"][:], [0])


def test_c_member_window_binding_validation():
    store = blosc2.stores_ext.DictStore()
    with pytest.raises(RuntimeError, match="not been initialized"):
        store.member_window("value")
    store.init_new(None, None, None, None, 0)
    assert store.member_window("missing") is None
    with pytest.raises(TypeError):
        store.member_window(1)
    for key in ("", "bad\0key"):
        with pytest.raises(ValueError):
            store.member_window(key)
    with DictStore(_c_api=True) as store:
        with pytest.raises(TypeError):
            store.member_window(1)
        assert store.member_window("/") is None


def _repack(source: str, target: str, deflate: set[str]) -> str:
    """Rewrite a .b2z with the named members compressed, as another tool might."""
    with zipfile.ZipFile(source) as src, zipfile.ZipFile(target, "w") as dst:
        for info in src.infolist():
            kind = zipfile.ZIP_DEFLATED if info.filename in deflate else zipfile.ZIP_STORED
            dst.writestr(info.filename, src.read(info.filename), compress_type=kind)
    return target


def test_a_deflated_member_is_not_read_as_a_frame(tmp_path, c_api):
    """A .b2z is read where its members lie, so a deflated one is no leaf.

    Every read of an external leaf opens the archive at the member's data
    offset, and what lies there for a deflated member is deflate output rather
    than the frame its suffix promises.  A store written here keeps them stored;
    one repacked by another tool need not, and then the leaf is not there to be
    served -- which is what `member_window` answers, and what everything that
    opens a member at its offset has to agree with.
    """
    path = str(tmp_path / "stored.b2z")
    with make_dict_store(path, c_api, mode="w") as store:
        store["/a"] = np.arange(1000, dtype="i4")
        store["/b"] = np.arange(1000, dtype="i4")

    mixed = _repack(path, str(tmp_path / "mixed.b2z"), deflate={"-a.b2nd"})
    store = make_dict_store(mixed, c_api, mode="r")
    assert "/a" not in store  # nothing at that offset for a frame reader
    assert store.member_window("/a") is None
    assert "/b" in store  # ... and the stored leaf beside it is untouched
    assert np.array_equal(store["/b"][:], np.arange(1000, dtype="i4"))


def test_compressed_embed_store_is_rejected(tmp_path, c_api):
    # The store's own super-chunk is read at its offset too, so a repack that
    # compressed it left nothing to open: say that, rather than hand deflate
    # output to a frame reader and fail somewhere inside it
    path = str(tmp_path / "wholestore.b2z")
    with make_dict_store(path, c_api, mode="w") as store:
        store["/a"] = np.arange(1000, dtype="i4")

    deflated = _repack(path, str(tmp_path / "deflated.b2z"), deflate={"-a.b2nd", "embed.b2e"})
    if c_api:
        # The native API rejects this with FILE_OPEN; no compression-specific
        # error code is available for the Cython wrapper to translate.
        with pytest.raises(OSError, match="Could not open DictStore"):
            make_dict_store(deflated, c_api, mode="r")
    else:
        with pytest.raises(ValueError, match=r"compressed embed\.b2e"):
            blosc2.open(deflated)
