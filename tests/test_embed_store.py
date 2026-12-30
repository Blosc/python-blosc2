#######################################################################
# Copyright (c) 2019-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#######################################################################

import os
import weakref

import numpy as np
import pytest

import blosc2


@pytest.fixture
def cleanup_files():
    files = [
        "test_estore.b2e",
        "external_node3.b2nd",
    ]
    yield files
    for f in files:
        if os.path.exists(f):
            os.remove(f)


@pytest.fixture(params=[1, 2, True])
def populate_nodes(cleanup_files, request):
    serialize_version = request.param if request.param in (1, 2) else None
    c_api = request.param is True
    estore = blosc2.EmbedStore(
        urlpath="test_estore.b2e", mode="w", _c_api=c_api, _serialize_version=serialize_version
    )
    estore["/node1"] = np.array([1, 2, 3])
    arr_embedded = blosc2.arange(3, dtype=np.int32)
    arr_embedded.vlmeta["description"] = "This is vlmeta for /node2"
    estore["/node2"] = arr_embedded
    arr_embedded = blosc2.arange(4, dtype=np.int32, urlpath="external_node3.b2nd", mode="w")
    arr_embedded.vlmeta["description"] = "This is vlmeta for /node3"
    estore["/node3"] = arr_embedded
    print(f"Test(c_api='{c_api}', serialize_version='{serialize_version}')")
    return estore, c_api, serialize_version


def test_basic(populate_nodes):
    estore, c_api, serialize_version = populate_nodes

    assert "b2embed" in estore.storage.meta
    assert set(estore.keys()) == {"/node1", "/node2", "/node3"}
    assert np.all(estore["/node1"][:] == np.array([1, 2, 3]))
    assert np.all(estore["/node2"][:] == np.arange(3))
    assert np.all(estore["/node3"][:] == np.arange(4))

    del estore["/node1"]
    assert "/node1" not in estore

    estore_read = blosc2.EmbedStore(
        urlpath="test_estore.b2e",
        mode="r",
        deserialize="full",
        _c_api=c_api,
        _serialize_version=serialize_version,
    )
    assert "b2embed" in estore_read.storage.meta
    assert set(estore_read.keys()) == {"/node2", "/node3"}
    for value in estore_read.values():
        assert hasattr(value, "shape")
        assert hasattr(value, "dtype")


@pytest.mark.network
def test_with_remote(populate_nodes):
    estore, c_api, serialize_version = populate_nodes

    # Re-open the estore to add a remote node
    estore = blosc2.EmbedStore(urlpath="test_estore.b2e", _c_api=c_api, _serialize_version=serialize_version)
    urlpath = blosc2.URLPath("@public/examples/ds-1d.b2nd", "https://cat2.cloud/demo/")
    arr_remote = blosc2.open(urlpath, mode="r")
    estore["/node4"] = arr_remote

    estore_read = blosc2.EmbedStore(
        urlpath="test_estore.b2e",
        mode="r",
        deserialize="full",
        _c_api=c_api,
        _serialize_version=serialize_version,
    )
    assert set(estore_read.keys()) == {"/node1", "/node2", "/node3", "/node4"}
    for key, value in estore_read.items():
        assert hasattr(value, "shape")
        assert hasattr(value, "dtype")
        if key == "/node4":
            assert hasattr(value, "urlbase")
            assert value.urlbase == urlpath.urlbase
            assert value.path == urlpath.path


def test_with_compression(populate_nodes):
    # Create a estore with compressed data
    _, c_api, serialize_version = populate_nodes
    estore = blosc2.EmbedStore(
        cparams=blosc2.CParams(codec=blosc2.Codec.BLOSCLZ),
        _c_api=c_api,
        _serialize_version=serialize_version,
    )
    arr = np.arange(1000, dtype=np.int32)
    estore["/compressed_node"] = arr

    # Read the estore and check the compressed node
    estore_read = blosc2.from_cframe(estore.to_cframe(), _c_api=c_api, _serialize_version=serialize_version)
    assert set(estore_read.keys()) == {"/compressed_node"}
    assert np.all(estore_read["/compressed_node"][:] == arr)
    value = estore_read["/compressed_node"]
    assert value.cparams.codec == blosc2.Codec.BLOSCLZ


def test_from_schunk_preserves_mode(populate_nodes):
    _, c_api, serialize_version = populate_nodes
    schunk = blosc2.blosc2_ext.open("test_estore.b2e", mode="r", offset=0)
    estore = blosc2.EmbedStore(_from_schunk=schunk, _c_api=c_api, _serialize_version=serialize_version)

    assert estore.mode == "r"
    assert estore.storage.mode == "r"
    assert estore._store.mode == "r"
    assert set(estore.keys()) == {"/node1", "/node2", "/node3"}


def test_with_many_nodes(populate_nodes):
    _, c_api, serialize_version = populate_nodes
    # Create a estore with many nodes
    N = 200
    estore = blosc2.EmbedStore(
        urlpath="test_estore.b2e", mode="w", _c_api=c_api, _serialize_version=serialize_version
    )
    for i in range(N):
        estore[f"/node_{i}"] = blosc2.full(
            shape=(10,),
            fill_value=i,
            dtype=np.int32,
        )

    # Read the estore and check the nodes
    estore_read = blosc2.EmbedStore(
        urlpath="test_estore.b2e", mode="r", _c_api=c_api, _serialize_version=serialize_version
    )
    assert len(estore_read) == N
    for i in range(N):
        assert np.all(estore_read[f"/node_{i}"][:] == np.full((10,), i, dtype=np.int32))


def test_vlmeta_get(populate_nodes):
    estore, c_api, serialize_version = populate_nodes
    # Check that vlmeta is present for the nodes
    node2 = estore["/node2"]
    assert "description" in node2.vlmeta
    assert node2.vlmeta["description"] == "This is vlmeta for /node2"
    node3 = estore["/node3"]
    assert "description" in node3.vlmeta
    assert node3.vlmeta["description"] == "This is vlmeta for /node3"
    print(f"node3 type: {type(node3)}")
    print(f"estore['/node3'] type: {type(estore['/node3'])}")
    print(f"Same object? {node3 is estore['/node3']}")
    assert node3.vlmeta["description"] == "This is vlmeta for /node3"
    # The problem comes from the reference count mechanism. When the temporal object estore["/node3"]
    # is created the number of references to it is 0. This makes it a suitable deallocation target
    # for the gc. After that, .vlmeta is called which returns self._vlmeta (where self is the temporal object).
    # When __getitem__ is called it checks for the reference of the parent object, the problem begins here.
    # The gc frees the temporal object because the reference in the vlmeta object is weak (this weak reference comes
    # from the weakref module). Then, the vlmeta object checks if its referent is alive, because it is not, it throws
    # an exception
    # TODO: This problem should be solved by changing the reference type (and checking possible side effects
    #  or documenting this behavior
    # assert estore["/node3"].vlmeta["description"] == "This is vlmeta for /node3"


# TODO
def _test_embedded_value_set_raise(populate_nodes):
    estore, c_api, serialize_version = populate_nodes

    # This should raise an error because value is read-only for embedded nodes
    node2 = estore["/node2"]
    node2[:] = np.arange(5)


# TODO: this should raise an error because vlmeta is read-only for embedded nodes
def _test_vlmeta_set(populate_nodes):
    estore, c_api, serialize_version = populate_nodes

    node2 = estore["/node2"]
    node2.vlmeta["description"] = "This is node 2 modified"
    assert node2.vlmeta["description"] == "This is node 2 modified"


# TODO
def _test_vlmeta_set_raise(populate_nodes):
    estore, c_api, serialize_version = populate_nodes

    # This should raise an error because vlmeta is read-only for embedded nodes
    node2 = estore["/node2"]
    with pytest.raises(AttributeError):
        node2.vlmeta["description"] = "This is node 2 modified"


def test_to_cframe(populate_nodes):
    estore, c_api, serialize_version = populate_nodes

    # Convert estore to a cframe
    cframe_data = estore.to_cframe()

    # Check the type and content of the cframe data
    assert isinstance(cframe_data, bytes)
    assert len(cframe_data) > 0

    # Deserialize back
    deserialized_estore = blosc2.from_cframe(cframe_data, _c_api=c_api, _serialize_version=serialize_version)
    assert np.all(deserialized_estore["/node2"][:] == np.arange(3))


def test_to_cframe_append(populate_nodes):
    estore, c_api, serialize_version = populate_nodes

    # Convert estore to a cframe
    cframe_data = estore.to_cframe()

    # Deserialize back
    new_estore = blosc2.from_cframe(cframe_data, _c_api=c_api, _serialize_version=serialize_version)

    # Add a new node to the deserialized estore
    new_estore["/node4"] = np.arange(3)
    assert np.all(new_estore["/node4"][:] == np.arange(3))
    new_estore["/node5"] = np.arange(4, 7)
    assert np.all(new_estore["/node5"][:] == np.arange(4, 7))


def test_store_and_retrieve_schunk(populate_nodes):
    # Create a small SChunk and store it in an in-memory EmbedStore
    _, c_api, serialize_version = populate_nodes
    data = b"This is a small schunk"
    schunk = blosc2.SChunk(chunksize=None, data=data)
    vlmeta = "This is a small schunk for testing"
    schunk.vlmeta["description"] = vlmeta

    estore = blosc2.EmbedStore(_c_api=c_api, _serialize_version=serialize_version)
    estore["/schunk"] = schunk

    # Retrieve it back and check type and contents
    value = estore["/schunk"]
    assert isinstance(value, blosc2.SChunk)
    assert value.nbytes == len(data)
    assert value[:] == data
    assert value.vlmeta["description"] == vlmeta


def test_open_context_manager(cleanup_files, populate_nodes):
    """Test opening via blosc2.open as a context manager."""
    _, c_api, serialize_version = populate_nodes
    path = "test_embed_open.b2e"
    cleanup_files.append(path)

    # Create an EmbedStore
    estore = blosc2.EmbedStore(path, mode="w", _c_api=c_api, _serialize_version=serialize_version)
    estore["/node1"] = np.arange(10)

    # Test opening via blosc2.open as a context manager
    with blosc2.open(
        path, mode="r", mmap_mode="r", _c_api=c_api, _serialize_version=serialize_version
    ) as estore_read:
        assert isinstance(estore_read, blosc2.EmbedStore)
        assert "b2embed" in estore_read.storage.meta
        assert "/node1" in estore_read
        assert np.array_equal(estore_read["/node1"][:], np.arange(10))


def test_mmap_mode_read_access(cleanup_files, populate_nodes):
    _, c_api, serialize_version = populate_nodes
    path = "test_embed_mmap_read.b2e"
    cleanup_files.append(path)

    estore = blosc2.EmbedStore(path, mode="w", _c_api=c_api, _serialize_version=serialize_version)
    estore["/node1"] = np.arange(20)

    estore_read = blosc2.EmbedStore(
        path, mode="r", mmap_mode="r", _c_api=c_api, _serialize_version=serialize_version
    )
    assert np.array_equal(estore_read["/node1"][5:11], np.arange(5, 11))


def test_python_backends_release_backing_handles(tmp_path):
    """Python stores must not defer closing file handles to cyclic GC.

    Leaving a bound method on self created a reference cycle that kept read
    mmaps open on Windows, making teardown fail with WinError 32.
    """
    embed_path = str(tmp_path / "cycle.b2e")
    store = blosc2.EmbedStore(embed_path, mode="w", _c_api=False)
    store_ref = weakref.ref(store)
    store["/array"] = np.arange(3)
    del store
    assert store_ref() is None

    dict_path = str(tmp_path / "cycle.b2z")
    store = blosc2.DictStore(dict_path, mode="w", _c_api=False)
    store["/array"] = np.arange(3)
    store.close()
    assert store._estore._store is None


def test_mmap_mode_validation(populate_nodes):
    _, c_api, serialize_version = populate_nodes
    with pytest.raises(ValueError, match="mmap_mode must be None or 'r'"):
        blosc2.EmbedStore(
            urlpath="test_invalid.b2e",
            mode="r",
            mmap_mode="r+",
            _c_api=c_api,
            _serialize_version=serialize_version,
        )

    with pytest.raises(ValueError, match="mmap_mode='r' requires mode='r'"):
        blosc2.EmbedStore(
            urlpath="test_invalid.b2e",
            mode="a",
            mmap_mode="r",
            _c_api=c_api,
            _serialize_version=serialize_version,
        )
