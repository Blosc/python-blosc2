#######################################################################
# Copyright (c) 2026-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#######################################################################

"""Python front-end for the C-backed EmbedStore.

Thin policy layer over ``blosc2_ext.EmbedStore`` (the Cython binding of the C
``blosc2_embed_store`` API).  It keeps the public signature of the previous,
pure-Python EmbedStore and only decides *which* backend constructor to call;
the storage format, the key map and the backing SChunk are owned by the C layer.
"""

from __future__ import annotations

import copy
import os
import struct
from collections import namedtuple
from collections.abc import Callable, Iterator, KeysView, Mapping
from contextlib import contextmanager, nullcontext
from typing import TYPE_CHECKING, Any

import numpy as np

import blosc2
from blosc2 import stores_ext
from blosc2.deserialization import DeserializeMode, get_deserialize, set_deserialize
from blosc2.msgpack_utils import msgpack_packb, msgpack_unpackb

if TYPE_CHECKING:
    from types import TracebackType

_Store = namedtuple("_store", ["mode"])


class EmbedStorePythonBackend:
    def __init__(
        self,
        urlpath: str | None = None,
        mode: str = "a",
        cparams: blosc2.CParams | None = None,
        dparams: blosc2.CParams | None = None,
        storage: blosc2.Storage | None = None,
        chunksize: int | None = 2**13,
        _from_schunk: blosc2.SChunk | None = None,
        *,
        mmap_mode: str | None = None,
        meta: dict | None = None,
        deserialize: str | None = None,
        **kwargs,  # Extra arguments
    ):
        """Initialize EmbedStore."""
        _serialize_version = kwargs.get("_serialize_version", 1)
        del kwargs["_serialize_version"]

        self._with_context = False
        self._embed_map_saver: Callable[[], None]
        self._embed_map_loader: Callable[[], None]
        if _serialize_version == 1:
            self._embed_map_saver = self._embed_map_saver_v1
            self._embed_map_loader = self._embed_map_loader_v1
        else:  # _serialize_version is 2
            self._embed_map_saver = self._embed_map_saver_v2
            self._embed_map_loader = self._embed_map_loader_v2

        # For some reason, the SChunk store cannot achieve the same compression ratio as the NDArray store,
        # although it is more efficient in terms of CPU usage.
        # Let's use the SChunk store by default and continue experimenting.
        self._schunk_store = True  # put this to False to use an NDArray instead of a SChunk
        self.urlpath = urlpath
        if mmap_mode not in (None, "r"):
            raise ValueError("For EmbedStore containers, mmap_mode must be None or 'r'")
        if mmap_mode == "r" and mode != "r":
            raise ValueError("For EmbedStore containers, mmap_mode='r' requires mode='r'")
        self.mmap_mode = mmap_mode

        if _from_schunk is not None:
            if deserialize is not None:
                set_deserialize(_from_schunk, deserialize)
            self.urlpath = _from_schunk.urlpath
            self.cparams = _from_schunk.cparams
            self.dparams = _from_schunk.dparams
            self.mode = _from_schunk.mode
            self.mmap_mode = getattr(_from_schunk, "mmap_mode", None)
            self._store = _from_schunk
            self.storage = blosc2.Storage(
                contiguous=_from_schunk.contiguous,
                urlpath=_from_schunk.urlpath,
                mode=self.mode,
                mmap_mode=self.mmap_mode,
                initial_mapping_size=getattr(_from_schunk, "initial_mapping_size", None),
            )
            self.storage.meta = _from_schunk.meta
            self._set_shared(getattr(_from_schunk, "locking", False))
            self._load_metadata()
            return

        self.mode = mode
        self.cparams = cparams or blosc2.CParams()
        # self.cparams.nthreads = 1  # for debugging purposes, use only one thread
        self.dparams = dparams or blosc2.DParams()
        # self.dparams.nthreads = 1  # for debugging purposes, use only one thread
        if storage is None:
            self.storage = blosc2.Storage(
                contiguous=True,
                urlpath=urlpath,
                mode=mode,
            )
        else:
            self.storage = storage

        if mode in ("r", "a") and urlpath:
            self._store = blosc2.blosc2_ext.open(
                urlpath, mode=mode, offset=0, mmap_mode=mmap_mode, locking=self.storage.locking
            )
            set_deserialize(self._store, DeserializeMode.SAFE if deserialize is None else deserialize)
            self.storage.meta = self._store.meta
            self._set_shared(self.storage.locking)
            self._load_metadata()
            return

        _cparams = copy.deepcopy(self.cparams)
        _cparams.typesize = 1  # ensure typesize is set to 1 for byte storage
        _storage = self.storage
        _storage.meta = meta if meta is not None else {"b2embed": {"version": 1}}
        effective_deserialize = DeserializeMode.FULL if deserialize is None else deserialize
        if self._schunk_store:
            self._store = blosc2.SChunk(
                chunksize=chunksize,
                data=None,
                deserialize=effective_deserialize,
                cparams=_cparams,
                dparams=self.dparams,
                storage=_storage,
                **kwargs,
            )
        else:
            self._store = blosc2.zeros(
                chunksize,
                dtype=np.uint8,
                cparams=_cparams,
                dparams=self.dparams,
                storage=_storage,
            )
        if not self._schunk_store:
            set_deserialize(self._backing_schunk, effective_deserialize)
        self._embed_map: dict[str, dict[str, int | str]] = {}
        self._current_offset = 0
        self._set_shared(self.storage.locking)
        # Flush the (empty) map right away so that another handle opened on
        # this store always finds the metadata to re-sync from
        self._save_metadata()

    @property
    def _backing_schunk(self) -> blosc2.SChunk:
        """The SChunk under the store (the NDArray backing adds one indirection)."""
        return self._store if self._schunk_store else self._store.schunk

    def _set_shared(self, locking: bool) -> None:
        """Decide whether this handle may share the container with other processes.

        True when it is on-disk and file locking is enabled — explicitly or
        through the BLOSC_LOCKING environment variable (which the C library
        honors for any on-disk container opened with the default I/O).
        """
        env = os.environ.get("BLOSC_LOCKING", "")
        env_locking = env not in ("", "0") and self.mmap_mode is None
        self._shared = (bool(locking) or env_locking) and self.urlpath is not None

    def _sync_metadata(self) -> None:
        """Reload the key map if another handle changed the store.

        The raw vlmeta read polls the on-disk frame and re-syncs the C-level
        cached state (including ``change_tick``); the msgpack decode of the map
        is skipped when nothing changed.  A no-op for non-shared stores.
        """
        if not self._shared:
            return
        sc = self._backing_schunk
        try:
            raw = sc.vlmeta.get_vlmeta("estore_metadata")
        except KeyError:
            # Nothing flushed yet (freshly created store)
            return
        tick = sc.change_tick
        if tick == self._meta_tick:
            return
        metadata = msgpack_unpackb(raw, deserialize=get_deserialize(sc))
        self._embed_map = metadata["embed_map"]
        self._current_offset = metadata["current_offset"]
        self._meta_tick = tick

    @contextmanager
    def _write_bracket(self):
        """Make a whole mutation atomic against other processes.

        Holds the exclusive frame lock (a no-op without locking) and re-syncs
        the key map before the mutation, so concurrent writers cannot start
        from the same offset or clobber each other's map entries.
        """
        with self._backing_schunk.holding_lock():
            self._sync_metadata()
            yield

    def _validate_key(self, key: str) -> None:
        """Validate node key."""
        if not isinstance(key, str):
            raise TypeError("Key must be a string.")
        if not key.startswith("/"):
            raise ValueError("Key must start with '/'.")
        if len(key) > 1 and key.endswith("/"):
            raise ValueError("Key cannot end with '/' unless it is the root key '/'.")
        if "//" in key:
            raise ValueError("Key cannot contain consecutive slashes '//'.")
        for char in (":", "\0", "\n", "\r", "\t"):
            if char in key:
                raise ValueError(f"Key cannot contain character: {char!r}")
        if key in self._embed_map:
            raise ValueError(f"Key '{key}' already exists in store.")

    def _ensure_capacity(self, needed_bytes: int) -> None:
        """Ensure backing storage has enough capacity."""
        required_size = self._current_offset + needed_bytes
        if required_size > self._store.shape[0]:
            new_size = max(required_size, int(self._store.shape[0] * 1.5))
            self._store.resize((new_size,))

    def __setitem__(
        self, key: str, value: blosc2.Array | blosc2.SChunk | blosc2.ObjectArray | blosc2.BatchArray
    ) -> None:
        """Add a node to the embed store."""
        from blosc2.b2objects import preflight_persistence

        preflight_persistence(value)
        if self.mode == "r":
            raise ValueError("Cannot set items in read-only mode.")
        with self._write_bracket():
            self._validate_key(key)
            if isinstance(value, blosc2.C2Array):
                self._embed_map[key] = {"urlbase": value.urlbase, "path": value.path}
            else:
                if isinstance(value, np.ndarray):
                    value = blosc2.asarray(value, cparams=self.cparams, dparams=self.dparams)
                serialized_data = value.to_cframe()
                data_len = len(serialized_data)
                if not self._schunk_store:
                    self._ensure_capacity(data_len)
                offset = self._current_offset
                if self._schunk_store:
                    self._store[offset : offset + data_len] = serialized_data
                else:
                    self._store[offset : offset + data_len] = np.frombuffer(serialized_data, dtype=np.uint8)
                self._current_offset += data_len
                self._embed_map[key] = {"offset": offset, "length": data_len}
            if not self._with_context:
                self._save_metadata()

    def __getitem__(
        self, key: str
    ) -> blosc2.NDArray | blosc2.SChunk | blosc2.ObjectArray | blosc2.BatchArray:
        """Retrieve a node from the embed store."""
        # Only a shared store needs the lock: it is the only mode where
        # _sync_metadata() does real work and where the index/data race exists.
        # holding_lock() also refreshes, which costs a filesystem poll, so the
        # non-shared path takes neither.
        with self._backing_schunk.holding_lock() if self._shared else nullcontext():
            self._sync_metadata()
            if key not in self._embed_map:
                raise KeyError(f"Key '{key}' not found in the embed store.")
            node_info = self._embed_map[key]
            urlbase = node_info.get("urlbase", None)
            if not urlbase:
                offset = node_info["offset"]
                length = node_info["length"]
                serialized_data = bytes(self._store[offset : offset + length])

        if urlbase:
            # Outside the lock: opening a C2Array involves an HTTP round trip
            if get_deserialize(self._backing_schunk) is DeserializeMode.SAFE:
                raise blosc2.UnsafeDeserializationError("c2array", location=f"EmbedStore key {key!r}")
            return blosc2.open(
                blosc2.URLPath(node_info["path"], urlbase=urlbase), mode="r", deserialize="full"
            )
        # It is safer to copy data here, as the reference to the SChunk may disappear
        # Use from_cframe so we can deserialize either an NDArray or an SChunk
        return blosc2.from_cframe(
            serialized_data, copy=True, deserialize=get_deserialize(self._backing_schunk)
        )

    def get(
        self, key: str, default: Any = None
    ) -> blosc2.NDArray | blosc2.SChunk | blosc2.ObjectArray | blosc2.BatchArray | Any:
        """Retrieve a node, or default if not found."""
        try:
            return self[key]
        except KeyError:
            return default

    def __delitem__(self, key: str) -> None:
        """Remove a node from the embed store."""
        if self.mode == "r":
            raise ValueError("Cannot delete items in read-only mode.")
        with self._write_bracket():
            if key not in self._embed_map:
                raise KeyError(f"Key '{key}' not found in the embed store.")
            del self._embed_map[key]
            if not self._with_context:
                self._save_metadata()

    def __contains__(self, key: str) -> bool:
        """Check if a key exists."""
        self._sync_metadata()
        return key in self._embed_map

    def __len__(self) -> int:
        """Return number of nodes."""
        self._sync_metadata()
        return len(self._embed_map)

    def __iter__(self) -> Iterator[str]:
        """Iterate over keys."""
        self._sync_metadata()
        return iter(self._embed_map)

    def keys(self) -> KeysView[str]:
        """Return all keys."""
        self._sync_metadata()
        return self._embed_map.keys()

    def values(self) -> Iterator[blosc2.NDArray | blosc2.SChunk | blosc2.ObjectArray | blosc2.BatchArray]:
        """Iterate over all values."""
        self._sync_metadata()
        for key in self._embed_map:
            yield self[key]

    def items(
        self,
    ) -> Iterator[tuple[str, blosc2.NDArray | blosc2.SChunk | blosc2.ObjectArray | blosc2.BatchArray]]:
        """Iterate over (key, value) pairs."""
        self._sync_metadata()
        for key in self._embed_map:
            yield key, self[key]

    def _embed_map_saver_v1(self) -> None:
        metadata = {"embed_map": self._embed_map, "current_offset": self._current_offset}
        self._store.vlmeta["estore_metadata"] = metadata

    def _embed_map_saver_v2(self):
        # The following byte literals correspond to msgpack headers, more specifically
        # b"\x92" refers to a fixarray with len = 2
        # b"\xcf" refers to a uint64
        # b"\xdf" refers to a map32
        buf = (
            b"\x92"
            + b"\xcf"
            + struct.pack(">Q", self._current_offset)
            + b"\xdf"
            + struct.pack(">I", len(self._embed_map))
        )
        for k, v in self._embed_map.items():
            buf += msgpack_packb(k)  # String packing
            if v.get("offset") is not None:
                buf += msgpack_packb((v["offset"], v["length"]))
            else:
                buf += msgpack_packb((v["urlbase"], v["path"]))
        # The following code segment was extracted from schunk.py
        # class vlmeta, method def __setitem__(self, name, content)
        cparams = {"typesize": 1}
        self._store.vlmeta.set_vlmeta("estore_metadata", buf, **cparams)

    def _save_metadata(self) -> None:
        self._embed_map_saver()
        self._meta_tick = self._backing_schunk.change_tick

    def _embed_map_loader_v1(self):
        if "estore_metadata" in self._store.vlmeta:
            metadata = self._store.vlmeta["estore_metadata"]
            self._embed_map = metadata["embed_map"]
            self._current_offset = metadata["current_offset"]
        else:
            self._embed_map = {}
            self._current_offset = 0

    def _embed_map_loader_v2(self):
        if "estore_metadata" in self._store.vlmeta:
            metadata = self._store.vlmeta["estore_metadata"]
            self._current_offset = metadata[0]
            self._embed_map = {}
            iter_map: dict[str, tuple] = metadata[1]
            for k, v in iter_map.items():
                off, len = v
                if isinstance(off, int):
                    self._embed_map[k] = {
                        "offset": off,
                        "length": len,
                    }
                else:
                    self._embed_map[k] = {
                        "urlbase": off,
                        "path": len,
                    }
        else:
            self._embed_map = {}
            self._current_offset = 0

    def _load_metadata(self) -> None:
        """Load embed store map from vlmeta."""
        self._embed_map_loader()
        self._meta_tick = self._backing_schunk.change_tick

    def to_cframe(self) -> bytes:
        """Serialize embed store to CFrame format."""
        return self._store.to_cframe()

    def __enter__(self):
        """Context manager enter."""
        self._with_context = True
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self._with_context = False
        if self.mode != "r":
            self._save_metadata()
        # No need to close anything as SChunk/NDArray handles persistence automatically
        return True


class EmbedStoreLegacy(EmbedStorePythonBackend):
    def __init__(
        self,
        urlpath: str | None = None,
        mode: str = "a",
        cparams: blosc2.CParams | None = None,
        dparams: blosc2.DParams | None = None,
        storage: blosc2.Storage | None = None,
        chunksize: int | None = 2**13,
        _from_schunk: blosc2.SChunk | None = None,
        *,
        mmap_mode: str | None = None,
        meta: dict | None = None,
        deserialize: str | None = None,
        **kwargs,
    ):
        super().__init__(
            urlpath,
            mode,
            cparams,
            dparams,
            storage,
            chunksize,
            _from_schunk,
            mmap_mode=mmap_mode,
            meta=meta,
            deserialize=deserialize,
            _serialize_version=1,
            **kwargs,
        )


class EmbedStorePython(EmbedStorePythonBackend):
    def __init__(
        self,
        urlpath: str | None = None,
        mode: str = "a",
        cparams: blosc2.CParams | None = None,
        dparams: blosc2.DParams | None = None,
        storage: blosc2.Storage | None = None,
        chunksize: int | None = 2**13,
        _from_schunk: blosc2.SChunk | None = None,
        *,
        mmap_mode: str | None = None,
        meta: dict | None = None,
        deserialize: str | None = None,
        **kwargs,
    ):
        super().__init__(
            urlpath,
            mode,
            cparams,
            dparams,
            storage,
            chunksize,
            _from_schunk,
            mmap_mode=mmap_mode,
            meta=meta,
            deserialize=deserialize,
            _serialize_version=2,
            **kwargs,
        )


class CWrapMeta(Mapping):
    def __init__(self, estore):
        self.estore = estore

    def get(self, key: str, default: Any = None):
        if key != "b2embed":
            return default
        version = self.estore.version()
        return {"version": version}

    def __getitem__(self, item):
        if item != "b2embed":
            raise KeyError(f"'{item}' was not found")
        version = self.estore.version()
        return {"version": version}

    def __contains__(self, key) -> bool:
        return key == "b2embed"

    def __delitem__(self):
        return

    def __setitem__(self, key: str, value):
        raise KeyError("Cannot do that m8")


class EmbedStoreC(stores_ext.EmbedStore):
    """This EmbedStore implementation uses the C implementation"""

    def _helper_init_new(
        self,
        storage: blosc2.Storage | None,
        cparams: blosc2.CParams | None,
        dparams: blosc2.DParams | None,
        chunksize: int | None,
    ):
        if storage is None:
            self.init_new(None, None, None, chunksize=chunksize)
            return
        if cparams is None:
            cparams = blosc2.CParams()
        cparams.typesize = 1
        if dparams is None:
            dparams = blosc2.DParams()

        self.init_new(storage, cparams, dparams, chunksize=chunksize)

    def __init__(
        self,
        urlpath: str | None = None,
        mode: str = "a",
        cparams: blosc2.CParams | None = None,
        dparams: blosc2.DParams | None = None,
        storage: blosc2.Storage | None = None,
        chunksize: int | None = 2**13,
        _from_schunk: blosc2.SChunk | None = None,
        *,
        mmap_mode: str | None = None,
        meta: dict | None = None,
        deserialize: str | None = None,
    ):
        self.deserialize = deserialize
        if mmap_mode not in (None, "r"):
            raise ValueError("For EmbedStore containers, mmap_mode must be None or 'r'")
        if mmap_mode == "r" and mode != "r":
            raise ValueError("For EmbedStore containers, mmap_mode='r' requires mode='r'")
        self._with_context = False

        # TODO: For the moment, this will be relegated to Python, even if _c_api is True. This is because there is not (yet)
        # a proper way to ensure that ownership will be respected

        # if _from_schunk is not None:
        #    if deserialize is not None:
        #        set_deserialize(_from_schunk, deserialize)
        #    self._urlpath = _from_schunk.urlpath
        #    self._cparams = _from_schunk.cparams
        #    self._dparams = _from_schunk.dparams
        #    self._mode = _from_schunk.mode
        #    self._mmap_mode = getattr(_from_schunk, "mmap_mode", None)
        #    self._storage = blosc2.Storage(
        #        contiguous=_from_schunk.contiguous,
        #        urlpath=_from_schunk.urlpath,
        #        mode=self._mode,
        #        mmap_mode=self._mmap_mode,
        #        initial_mapping_size=getattr(_from_schunk, "initial_mapping_size", None),
        #    )
        #    self.storage.meta = _from_schunk.meta
        #    self._store = _Store(self._mode)
        #    self.init_from_schunk(_from_schunk)
        #    return

        self._urlpath = urlpath
        self._storage = storage
        self._cparams = cparams
        self._dparams = dparams
        self._mode = mode
        self._mmap_mode = mmap_mode
        self._chunksize = chunksize

        if self._mode == "r":
            if self._urlpath is None:
                raise ValueError('mode cannot be "r" and urlpath be None')
            self._storage = None
            self._cparams = None
            self._dparams = None
            self.init_open(self._urlpath, self._mode, self._mmap_mode)
        elif self._mode == "w":
            if urlpath is None:
                raise ValueError('mode cannot be "w" and urlpath None')
            if os.path.exists(urlpath):
                if not os.path.isfile(urlpath):
                    raise ValueError(f"{urlpath} is not a file")
                blosc2.remove_urlpath(urlpath)
            self.init_open(urlpath, mode)
        elif urlpath is None:
            self._helper_init_new(self._storage, self._cparams, self._dparams, chunksize)
        else:
            self.init_open(self._urlpath, self._mode)

        if self._storage is None:
            self._storage = blosc2.Storage(contiguous=True, urlpath=urlpath, mode=mode)
        self._storage.meta = {"b2embed": {"version": self.version()}}
        self._store = _Store(self._mode)

    def get(self, key: str, default: Any = None):
        return super().get(key, default)

    def __getitem__(self, key: str):
        value = super().get(key)
        if value is None:
            raise KeyError(f"There is no element associated with key {key}")
        return value

    def __setitem__(self, key: str, value: Any):
        super().set(key, value)  # This function checks the mode
        if not self._with_context:
            self.flush()

    def __contains__(self, key: str) -> bool:
        return self.contains_key(key)

    def __delitem__(self, key: str):
        self.remove(key)  # This function checks the mode
        if not self._with_context:
            self.flush()

    @property
    def urlpath(self):
        return self._urlpath

    @property
    def storage(self):
        if self._storage is None:
            self._storage = super().get_storage()
        return self._storage

    @property
    def cparams(self):
        if self._cparams is None:
            self._cparams = super().get_cparams()
        return self._cparams

    @property
    def dparams(self):
        if self._dparams is None:
            self._dparams = super().get_dparams()
        return self._dparams

    @property
    def mode(self):
        if self._mode is None:
            self._mode = super().get_mode()
        return self._mode

    @property
    def mmap_mode(self):
        if self._mmap_mode is None:
            self._mmap_mode = super().get_mmap_mode()
        return self._mmap_mode

    def __enter__(self):
        self._with_context = True
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ):
        self._with_context = False
        if self.mode != "r":
            self.flush()
        return False  # Propagate any exception thrown y self.flush()


class EmbedStore:
    def __init__(
        self,
        urlpath: str | None = None,
        mode: str = "a",
        cparams: blosc2.CParams | None = None,
        dparams: blosc2.DParams | None = None,
        storage: blosc2.Storage | None = None,
        chunksize: int | None = 2**13,
        _from_schunk: blosc2.SChunk | None = None,
        *,
        mmap_mode: str | None = None,
        meta: dict | None = None,
        deserialize: str | None = None,
        **kwargs,
    ):
        _c_api = kwargs.get("_c_api", False)
        _serialize_version = kwargs.get("_serialize_version", 1)
        # This is a workaround to prevemt the C implementation to take ownership of the _from_schunk
        if _from_schunk is not None:
            if _c_api:
                self._backend = EmbedStorePython(
                    urlpath,
                    mode,
                    cparams,
                    dparams,
                    storage,
                    chunksize,
                    _from_schunk,
                    mmap_mode=mmap_mode,
                    meta=meta,
                    deserialize=deserialize,
                )  # This is the like EmbedStoreLegacy, but using serialization V2
            elif _serialize_version == 1:
                self._backend = EmbedStoreLegacy(
                    urlpath,
                    mode,
                    cparams,
                    dparams,
                    storage,
                    chunksize,
                    _from_schunk,
                    mmap_mode=mmap_mode,
                    meta=meta,
                    deserialize=deserialize,
                )  # This conserves the prevous serialization method
            else:
                self._backend = EmbedStorePython(
                    urlpath,
                    mode,
                    cparams,
                    dparams,
                    storage,
                    chunksize,
                    _from_schunk,
                    mmap_mode=mmap_mode,
                    meta=meta,
                    deserialize=deserialize,
                )  # This is the like EmbedStoreLegacy, but using serialization V2
        elif _c_api:
            self._backend = EmbedStoreC(
                urlpath,
                mode,
                cparams,
                dparams,
                storage,
                chunksize,
                _from_schunk,
                mmap_mode=mmap_mode,
                meta=meta,
                deserialize=deserialize,
            )
        elif _serialize_version == 1:
            self._backend = EmbedStoreLegacy(
                urlpath,
                mode,
                cparams,
                dparams,
                storage,
                chunksize,
                _from_schunk,
                mmap_mode=mmap_mode,
                meta=meta,
                deserialize=deserialize,
            )  # This conserves the prevous serialization method
        elif _serialize_version == 2:
            self._backend = EmbedStorePython(
                urlpath,
                mode,
                cparams,
                dparams,
                storage,
                chunksize,
                _from_schunk,
                mmap_mode=mmap_mode,
                meta=meta,
                deserialize=deserialize,
            )  # This is the like EmbedStoreLegacy, but using serialization V2
        else:
            raise ValueError("_serialize_version must be either 1 or 2")

    def __setitem__(self, key: str, value: blosc2.Array | blosc2.SChunk) -> None:
        self._backend.__setitem__(key, value)

    def __getitem__(
        self, key: str
    ) -> blosc2.NDArray | blosc2.SChunk | blosc2.ObjectArray | blosc2.BatchArray:
        return self._backend.__getitem__(key)

    def __delitem__(self, key: str) -> None:
        self._backend.__delitem__(key)

    def __contains__(self, key: str) -> bool:
        return self._backend.__contains__(key)

    def __len__(self) -> int:
        return self._backend.__len__()

    def __iter__(self) -> Iterator[str]:
        return self._backend.__iter__()

    def keys(self) -> KeysView[str]:
        return self._backend.keys()

    def values(self) -> Iterator[blosc2.NDArray | blosc2.SChunk | blosc2.ObjectArray | blosc2.BatchArray]:
        return self._backend.values()

    def items(
        self,
    ) -> Iterator[tuple[str, blosc2.NDArray | blosc2.SChunk | blosc2.ObjectArray | blosc2.BatchArray]]:
        return self._backend.items()

    def to_cframe(self):
        return self._backend.to_cframe()

    def __enter__(self):
        self._backend.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._backend.__exit__(exc_type, exc_val, exc_tb)
        return False

    @property
    def urlpath(self):
        return self._backend.urlpath

    @property
    def storage(self):
        return self._backend.storage

    @property
    def cparams(self):
        return self._backend.cparams

    @property
    def dparams(self):
        return self._backend.dparams

    @property
    def mode(self):
        return self._backend.mode

    @property
    def mmap_mode(self):
        return self._backend.mmap_mode

    @property
    def _store(self):
        return self._backend._store

    @property
    def _backing_schunk(self):
        return self._backend._backing_schunk

    def _write_bracket(self):
        return self._backend._write_bracket()


def estore_from_cframe(cframe: bytes, copy: bool = False, *, deserialize: str = "safe", **kwargs):
    """
    Deserialize a CFrame to an EmbedStore object.

    Parameters
    ----------
    cframe : bytes
        CFrame data to deserialize.
    copy : bool, optional
        If True, copy the data. Default is False.
    deserialize: str
        Deserialize mode
    **kwargs:
        Thought for _c_api and _serialize_version

    Returns
    -------
    estore : EmbedStore
        The deserialized EmbedStore object.
    """
    schunk = blosc2.schunk_from_cframe(cframe, copy=copy, deserialize=deserialize)
    return EmbedStore(_from_schunk=schunk, deserialize=deserialize, **kwargs)


if __name__ == "__main__":
    # Example usage
    persistent = False
    if persistent:
        estore = EmbedStore(urlpath="example_estore.b2e", mode="w")  # , cparams=blosc2.CParams(clevel=0))
    else:
        estore = EmbedStore()  # , cparams=blosc2.CParams(clevel=0))
    # import pdb;  pdb.set_trace()
    estore["/node1"] = np.array([1, 2, 3])
    estore["/node2"] = blosc2.ones(2)
    urlpath = blosc2.URLPath("@public/examples/ds-1d.b2nd", "https://cat2.cloud/demo")
    arr_remote = blosc2.open(urlpath, mode="r")
    estore["/dir1/node3"] = arr_remote

    print("EmbedStore keys:", list(estore.keys()))
    print("Node1 data:", estore["/node1"][:])
    print("Node2 data:", estore["/node2"][:])
    print("Node3 data (remote):", estore["/dir1/node3"][:3])

    del estore["/node1"]
    print("After deletion, keys:", list(estore.keys()))

    # Reading back the estore
    if persistent:
        estore_read = EmbedStore(urlpath="example_estore.b2e", mode="r")
    else:
        estore_read = blosc2.from_cframe(estore.to_cframe())

    print("Read keys:", list(estore_read.keys()))
    for key, value in estore_read.items():
        print(
            f"shape of {key}: {value.shape}, dtype: {value.dtype}, map: {estore_read._embed_map[key]}, "
            f"values: {value[:10] if len(value) > 3 else value[:]}"
        )
