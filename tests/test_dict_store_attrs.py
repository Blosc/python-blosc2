########################################################################
# Copyright (c) 2026-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
########################################################################

import gc

import numpy as np
import pytest

from blosc2.dict_store import DictStoreC


@pytest.mark.parametrize("backend", ["memory", "b2d", "b2z"])
@pytest.mark.parametrize("threshold", [0, 1024])
def test_dict_attrs_roundtrip(tmp_path, backend, threshold):
    path = None if backend == "memory" else tmp_path / f"attrs.{backend}"
    store = DictStoreC(path, mode="w", threshold=threshold)
    attrs = store.attrs
    assert attrs[:] == {}
    assert attrs.get("missing", 42) == 42
    with pytest.raises(KeyError):
        del attrs["missing"]
    attrs[:] = {}
    attrs["name"] = "dict"
    store.vlmeta["empty"] = b""
    attrs["array"] = np.arange(3)
    attrs["name"] = "updated"
    assert len(store) == 0
    del attrs["empty"]
    store["/data"] = np.arange(5)
    if path is None:
        restored = DictStoreC.from_buffer(store.to_buffer())
    else:
        store.close()
        restored = DictStoreC(path, mode="r", mmap_mode="r")
    assert restored.attrs["name"] == "updated"
    np.testing.assert_array_equal(restored.attrs["array"], np.arange(3))
    np.testing.assert_array_equal(restored["/data"][:], np.arange(5))
    with pytest.raises(ValueError, match="read-only"):
        restored.attrs["name"] = "forbidden"
    with pytest.raises(ValueError, match="read-only"):
        restored.attrs[:] = {}
    restored.close()
    store.close()
    with pytest.raises(ValueError, match="closed"):
        attrs[:]


def test_dict_attrs_proxy_retains_owner():
    store = DictStoreC()
    attrs = store.attrs
    del store
    gc.collect()
    attrs["alive"] = True
    assert attrs["alive"] is True
    for name in ("", "bad\0name"):
        with pytest.raises(ValueError):
            attrs[name] = 1
    with pytest.raises(TypeError):
        attrs[1] = "invalid"
