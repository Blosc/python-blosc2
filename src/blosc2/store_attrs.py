########################################################################
# Copyright (c) 2026-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
########################################################################

from collections.abc import MutableMapping

from blosc2.msgpack_utils import msgpack_packb, msgpack_unpackb


class StoreAttrs(MutableMapping):
    """Live MessagePack attribute mapping for a native store handle."""

    def __init__(self, store):
        self._store = store

    @staticmethod
    def _check_slice(key):
        if key.start is not None or key.stop is not None or key.step is not None:
            raise NotImplementedError("Only [:] attribute slicing is supported")

    def __getitem__(self, key):
        self._store._ensure_open()
        if isinstance(key, slice):
            self._check_slice(key)
            return dict(self)
        return msgpack_unpackb(self._store._metadata().get(key), deserialize=self._store.deserialize)

    def __setitem__(self, key, value):
        self._store._ensure_writable()
        if isinstance(key, slice):
            self._check_slice(key)
            self.update(value)
        else:
            self._store._metadata().set(key, msgpack_packb(value))

    def __delitem__(self, key):
        self._store._ensure_writable()
        self._store._metadata().remove(key)

    def __iter__(self):
        self._store._ensure_open()
        return iter(self._store._metadata().keys())

    def __len__(self):
        self._store._ensure_open()
        return len(self._store._metadata().keys())

    def __contains__(self, key):
        self._store._ensure_open()
        return self._store._metadata().exists(key)
