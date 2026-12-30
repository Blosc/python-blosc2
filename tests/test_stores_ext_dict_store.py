########################################################################
# Copyright (c) 2026-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
########################################################################

import gc
import weakref

import numpy as np
import pytest
from blosc2.stores_ext import DictStore

import blosc2
from blosc2.dict_store import DictStoreC


@pytest.mark.parametrize("threshold", [None, 0, 24, 25, 1024])
def test_sparse_value_lifetime_matches_storage_ownership(threshold):
    store = DictStoreC(threshold=threshold)
    array = blosc2.asarray(np.arange(3, dtype=np.int64))
    borrowed = threshold is None or array.nbytes >= threshold
    owner = weakref.ref(array)
    store["/value"] = array
    result = store["/value"]
    assert (result is array) == borrowed
    del array
    gc.collect()
    assert (owner() is not None) == borrowed
    del store["/value"]
    del store
    np.testing.assert_array_equal(result[:], np.arange(3))
    del result
    gc.collect()
    assert owner() is None


@pytest.mark.parametrize("threshold", [0, 1024])
def test_sparse_schunk_replacement_and_removal(threshold):
    store = DictStoreC(threshold=threshold)
    expected = b"first snapshot"
    original = blosc2.SChunk(data=expected, chunksize=64, cparams={"typesize": 1})
    store["/value"] = original
    result = store["/value"]
    replacement = blosc2.SChunk(data=b"replacement", chunksize=64, cparams={"typesize": 1})
    store["/value"] = replacement
    del original, replacement
    del store["/value"]
    del store
    gc.collect()
    assert result[:] == expected


@pytest.mark.parametrize(("before", "after"), [(0, 0), (0, 1024), (1024, 0), (1024, 1024)])
def test_sparse_replacement_across_storage_tiers(before, after):
    store = DictStoreC(threshold=before)
    original = blosc2.asarray(np.arange(3))
    original_owner = weakref.ref(original)
    store["/value"] = original
    del original
    gc.collect()
    assert (original_owner() is not None) == (before == 0)

    replacement = blosc2.asarray(np.arange(5))
    replacement_owner = weakref.ref(replacement)
    store.threshold = after
    store["/value"] = replacement
    del replacement
    gc.collect()
    assert original_owner() is None
    assert (replacement_owner() is not None) == (after == 0)
    assert len(store) == 1
    np.testing.assert_array_equal(store["/value"][:], np.arange(5))
    del store["/value"]
    gc.collect()
    assert replacement_owner() is None
    assert len(store) == 0


@pytest.mark.parametrize(("before", "after"), [(0, 0), (0, 1024), (1024, 0), (1024, 1024)])
def test_sparse_same_pointer_replacement(before, after):
    store = DictStoreC(threshold=before)
    array = blosc2.asarray(np.arange(3))
    owner = weakref.ref(array)
    store["/value"] = array
    store.threshold = after
    store["/value"] = array
    del array
    gc.collect()
    assert (owner() is not None) == (after == 0)
    np.testing.assert_array_equal(store["/value"][:], np.arange(3))
    del store["/value"]
    gc.collect()
    assert owner() is None


def test_sparse_aliases_and_embedded_snapshot_have_independent_lifetimes():
    store = DictStoreC(threshold=0)
    array = blosc2.asarray(np.arange(3))
    owner = weakref.ref(array)
    store["/first"] = array
    store["/second"] = array
    store["/first"] = array
    store.threshold = 1024
    store["/snapshot"] = array
    del array
    del store["/first"]
    gc.collect()
    assert owner() is not None
    np.testing.assert_array_equal(store["/second"][:], np.arange(3))
    del store["/second"]
    gc.collect()
    assert owner() is None
    np.testing.assert_array_equal(store["/snapshot"][:], np.arange(3))
    del store["/snapshot"]
    assert len(store) == 0


@pytest.mark.parametrize("threshold", [0, 1024])
def test_failed_sparse_mutations_preserve_previous_value(threshold):
    store = DictStore()
    store.init_new(None, None, None, None, threshold)
    original = blosc2.asarray(np.arange(3))
    owner = weakref.ref(original)
    store.set("/value", original)
    del original
    store.close()
    replacement = blosc2.asarray(np.arange(5))
    replacement_owner = weakref.ref(replacement)
    with pytest.raises(RuntimeError):
        store.set("/value", replacement)
    del replacement
    gc.collect()
    assert replacement_owner() is None
    with pytest.raises(ValueError):
        store.remove("/value")
    assert len(store) == 1
    np.testing.assert_array_equal(store.get("/value")[:], np.arange(3))
    assert (owner() is not None) == (threshold == 0)
    del store
    gc.collect()
    assert owner() is None
