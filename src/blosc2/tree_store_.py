#######################################################################
# Copyright (c) 2026-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#######################################################################

from __future__ import annotations

import abc
import dataclasses
import os
import shutil
import stat
import tempfile

import blosc2
from blosc2.deserialization import normalize_deserialize
from blosc2.info import InfoReporter, format_store_tree
from blosc2.schunk import process_opened_object
from blosc2.store_attrs import StoreAttrs
from blosc2.store_links import REMOTE_STORE_LEAF, remote_store_carrier, remote_store_info


class TreeStoreAttrs(StoreAttrs):
    """Live attribute mapping for the root of a TreeStore handle."""


class TreeStore(blosc2.stores_ext.TreeStore, metaclass=abc.ABCMeta):
    """C-backed TreeStore with public mapping, navigation and persistence APIs.

    Keys include implicit groups; ``len(store)`` counts stored values, as in C.
    This is the default ``blosc2.TreeStore``. Pass ``_c_api=False`` to select
    the Python implementation, including its inline CTable support.

    ``attrs`` (also available as ``vlmeta``) is an independent metadata mapping
    for the root or current subtree. Writes are persisted on close or export.
    """

    def __new__(cls, *args, _c_api=True, **kwargs):
        if cls is TreeStore and not _c_api:
            from blosc2.tree_store import TreeStorePython

            return TreeStorePython(*args, **kwargs)
        return super().__new__(cls)

    def __init__(
        self,
        localpath=None,
        mode="a",
        tmpdir=None,
        cparams=None,
        dparams=None,
        storage=None,
        threshold=0,
        *,
        _c_api=True,
        mmap_mode=None,
        initial_mapping_size=None,
        locking=False,
        deserialize=None,
    ):
        self._closed = True
        self._view_owner = None
        self._replace_mode = None
        if mode not in ("r", "w", "a"):
            raise ValueError("mode must be 'r', 'w', or 'a'")
        if mmap_mode not in (None, "r"):
            raise ValueError("mmap_mode must be None or 'r'")
        if mmap_mode == "r" and mode != "r":
            raise ValueError("mmap_mode='r' requires mode='r'")
        if initial_mapping_size is not None and mmap_mode is None:
            raise ValueError("initial_mapping_size requires mmap_mode")
        if tmpdir is not None:
            raise NotImplementedError("Native TreeStore uses its own temporary directory; use _c_api=False")
        if locking or (storage is not None and storage.locking):
            raise NotImplementedError("Native TreeStore locking is unavailable; use _c_api=False")
        if storage is not None and storage.meta:
            raise NotImplementedError("Native TreeStore does not support storage.meta; use _c_api=False")
        self.localpath = self._normalize_localpath(localpath, mode, mmap_mode)
        if (
            self.localpath is not None
            and mmap_mode is None
            and os.environ.get("BLOSC_LOCKING", "") not in ("", "0")
        ):
            raise NotImplementedError("Native TreeStore locking is unavailable; use _c_api=False")
        self.subtree_path = ""
        existed = self.localpath is not None and os.path.exists(self.localpath)
        default_deserialize = "safe" if mode == "r" or (mode == "a" and existed) else "full"
        self.deserialize = normalize_deserialize(default_deserialize if deserialize is None else deserialize)
        self.mode = mode
        self.mmap_mode = mmap_mode
        if mode == "r" or (mode == "a" and existed):
            super().init_open(
                self.localpath, mode, mmap_mode=mmap_mode, initial_mapping_size=initial_mapping_size
            )
            if mode != "r":
                super().set_threshold(-1 if threshold is None else threshold)
        else:
            if mode == "w" and self.localpath is not None and os.path.lexists(self.localpath):
                if os.path.isfile(self.localpath):
                    self._replace_mode = stat.S_IMODE(os.stat(self.localpath).st_mode)
                self._remove_path(self.localpath)
            super().init_new(self.localpath, storage, cparams, dparams, threshold)
        self.storage = (
            dataclasses.replace(storage)
            if storage is not None
            else blosc2.Storage(urlpath=self.localpath, mode=mode, mmap_mode=mmap_mode)
        )
        self.storage.meta = {"b2tree": {"version": self.version()}}
        self._closed = False

    @staticmethod
    def _normalize_localpath(localpath, mode, mmap_mode):
        if localpath is None:
            if mode == "r" or mmap_mode is not None:
                raise ValueError("Read-only and mmap stores require a localpath")
            return None
        path = os.fsdecode(localpath)
        if "\0" in path:
            raise ValueError("localpath cannot contain NUL")
        if not path.endswith((".b2d", ".b2z")):
            raise ValueError("TreeStore paths must end in '.b2d' or '.b2z'")
        return path

    @staticmethod
    def _remove_path(path):
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path)
        else:
            os.remove(path)

    @staticmethod
    def _validate_key(key):
        if not isinstance(key, str):
            raise TypeError("Keys must be strings")
        if not key:
            raise ValueError("Keys cannot be empty")
        if any(char in key for char in ("\0", "\n", "\r", "\t")):
            raise ValueError("Keys cannot contain control characters")
        if "//" in key or (key != "/" and key.endswith("/")):
            raise ValueError("Keys cannot contain empty path segments")
        if any(part in (".", "..") for part in key.split("/")):
            raise ValueError("Keys cannot contain '.' or '..' segments")
        if REMOTE_STORE_LEAF in key.split("/"):
            raise ValueError(f"{REMOTE_STORE_LEAF!r} is reserved for RemoteStore links")
        return key if key.startswith("/") else "/" + key

    def _ensure_open(self):
        if self._closed:
            raise ValueError("TreeStore is closed")
        if self._view_owner is not None:
            self._view_owner._ensure_open()

    def _ensure_writable(self):
        self._ensure_open()
        if self.mode == "r":
            raise ValueError("TreeStore is in read-only mode")

    def _link_at_or_above(self, key):
        """Find a link boundary, including ancestors of a pre-existing view."""
        root = self
        while root._view_owner is not None:
            root = root._view_owner
        full = self.subtree_path + ("" if key == "/" else key)
        parts = full.strip("/").split("/") if full else []
        for i in range(1, len(parts) + 1):
            path = "/" + "/".join(parts[:i])
            marker = path + "/" + REMOTE_STORE_LEAF
            if not blosc2.stores_ext.TreeStore.contains(root, marker):
                continue
            value = blosc2.stores_ext.TreeStore.get(root, marker)
            info = remote_store_info(value)
            if info is None:
                raise ValueError("Invalid RemoteStore carrier")
            return path, info
        return None

    def _require_local(self, key):
        link = self._link_at_or_above(key)
        if link is not None:
            raise ValueError(f"'{link[0]}' is a RemoteStore link, not a local subtree")

    def _remote_info(self, key):
        link = self._link_at_or_above(key)
        full = self.subtree_path + ("" if key == "/" else key)
        return link[1] if link is not None and link[0] == full else None

    def _set_remote_store_reference(self, key, value):
        self._require_local(key)
        if key == "/" or key in self:
            raise ValueError(f"'{key}' already exists. Delete it before assigning a RemoteStore link.")
        carrier = remote_store_carrier(value)
        threshold = self.threshold
        try:
            # Only this zero-byte value is forced into the EmbedStore.
            super().set_threshold(1)
            super().set(key + "/" + REMOTE_STORE_LEAF, carrier)
        finally:
            super().set_threshold(-1 if threshold is None else threshold)

    def open_remote(
        self, key, *, storage_options=None, cache_policy=None, max_cache_bytes=None, cache_dir=None
    ):
        """Open a deferred link with runtime-only credentials and cache options."""
        self._ensure_open()
        info = self._remote_info(self._validate_key(key))
        if info is None:
            raise KeyError(f"Key '{key}' is not a RemoteStore reference")
        runtime = {"storage_options": storage_options}
        if cache_policy is not None:
            runtime["cache_policy"] = cache_policy
        if max_cache_bytes is not None:
            runtime["max_cache_bytes"] = max_cache_bytes
        if cache_dir is not None:
            runtime["cache_dir"] = cache_dir
        return blosc2.RemoteStore._from_reference(info["source"], **runtime)

    def materialize(self, destination, *, overwrite=False):
        """Copy this subtree and reachable remote links into a local TreeStore."""
        from blosc2.store_materialize import materialize_store

        self._ensure_open()
        self._require_local("/")
        return materialize_store(self, destination, overwrite=overwrite)

    @classmethod
    def from_buffer(cls, buffer, *, copy=True, deserialize="safe"):
        """Open native ZIP bytes read-only, retaining their buffer exporter.

        Mutable input is copied by default. With ``copy=False``, the caller
        must not change its contents while the store or any of its views live.
        """
        policy = normalize_deserialize(deserialize)
        source = memoryview(buffer)
        if copy:
            source = bytes(source)
        result = cls.__new__(cls)
        result._closed = True
        result._view_owner = None
        result._replace_mode = None
        result.init_from_buffer(source)
        result.localpath = None
        result.subtree_path = ""
        result.mode = "r"
        result.mmap_mode = None
        result.deserialize = policy
        result.storage = blosc2.Storage(contiguous=True, mode="r")
        result.storage.meta = {"b2tree": {"version": result.version()}}
        result._closed = False
        return result

    def to_buffer(self):
        """Return native ZIP bytes for a sparse in-memory owner.

        Disk stores, subtree views and buffer-backed stores are rejected by C.
        """
        self._ensure_open()
        if (
            self.localpath is None
            and self._view_owner is None
            and self.mode != "r"
            and self._remote_link_paths()
        ):
            with tempfile.TemporaryDirectory(prefix="tree-links-") as directory:
                path = self._export(os.path.join(directory, "tree.b2z"), ".b2z", False)
                with open(path, "rb") as source:
                    return source.read()
        return super().to_buffer()

    def _is_group(self, key):
        try:
            super().get_children(key)
        except KeyError:
            return False
        return True

    def _metadata(self):
        self._ensure_open()
        self._require_local("/")
        return super()._metadata()

    @property
    def attrs(self):
        """User attributes of this root/subtree; ``[:]`` reads or merges a dict.

        Reading an empty mapping does not create a group or metadata container.
        Updates are saved on close or export; ``[:] = {}`` is a no-op.
        """
        self._ensure_open()
        self._require_local("/")
        return TreeStoreAttrs(self)

    @property
    def vlmeta(self):
        """Alias for :attr:`attrs`."""
        return self.attrs

    @property
    def is_zip_store(self):
        return self.localpath is not None and self.localpath.endswith(".b2z")

    @property
    def threshold(self):
        self._ensure_open()
        value = super().get_threshold()
        return None if value < 0 else value

    @threshold.setter
    def threshold(self, value):
        self._ensure_writable()
        super().set_threshold(-1 if value is None else value)

    def set(self, key, value):
        from blosc2.b2objects import preflight_persistence

        self._ensure_writable()
        key = self._validate_key(key)
        if isinstance(value, blosc2.RemoteStore):
            self._set_remote_store_reference(key, value)
            return
        self._require_local(key)
        if isinstance(value, blosc2.CTable):
            raise NotImplementedError("Native TreeStore does not support inline CTable; use _c_api=False")
        preflight_persistence(value)
        if isinstance(value, blosc2.LazyArray | blosc2.RemoteArray):
            value = blosc2.ndarray_from_cframe(value.to_cframe(), copy=True)
        elif isinstance(value, blosc2.ListArray):
            value.flush()
            value = value.schunk
        elif isinstance(value, blosc2.ObjectArray | blosc2.BatchArray):
            value = value.schunk
        super().set(key, value)

    def __setitem__(self, key, value):
        self.set(key, value)

    def __getitem__(self, key):
        self._ensure_open()
        key = self._validate_key(key)
        link = self._link_at_or_above(key)
        if link is not None:
            if link[0] == self.subtree_path + ("" if key == "/" else key):
                return blosc2.RemoteStore._from_reference(link[1]["source"])
            raise KeyError(f"Key '{key}' is inside a RemoteStore link; open the link first")
        value = super().get(key)
        if value is not None:
            value = process_opened_object(value, deserialize=self.deserialize)
            if self.localpath is not None:
                value._blosc2_ref = blosc2.Ref.dictstore_key(
                    os.path.abspath(self.localpath), self.subtree_path + key
                )
            return value
        if self._is_group(key):
            return self.get_subtree(key)
        raise KeyError(f"Key '{key}' not found")

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def get_children(self, path="/"):
        self._ensure_open()
        path = self._validate_key(path)
        if self._link_at_or_above(path) is not None:
            return []
        try:
            return sorted(super().get_children(path))
        except KeyError:
            return []

    def get_descendants(self, path="/"):
        self._ensure_open()
        path = self._validate_key(path)
        if self._link_at_or_above(path) is not None:
            return []
        try:
            return sorted(
                key
                for key in super().get_descendants(path)
                if key != path and key.rsplit("/", 1)[-1] != REMOTE_STORE_LEAF
            )
        except KeyError:
            return []

    def get_subtree(self, path):
        self._ensure_open()
        path = self._validate_key(path)
        self._require_local(path)
        view = type(self).__new__(type(self))
        view.init_from_store(self, path)
        view._view_owner = self
        view._closed = False
        view.localpath = self.localpath
        view.subtree_path = self.subtree_path + path.rstrip("/")
        view.mode = self.mode
        view.mmap_mode = self.mmap_mode
        view.deserialize = self.deserialize
        view.storage = self.storage
        return view

    def keys(self):
        self._ensure_open()
        self._require_local("/")
        if super().contains("/"):
            return iter(("/",))
        return iter(self.get_descendants("/"))

    def __iter__(self):
        return self.keys()

    def __len__(self):
        self._ensure_open()
        self._require_local("/")
        return super().__len__()

    def items(self):
        for key in self:
            yield key, self[key]

    def values(self):
        for _, value in self.items():
            yield value

    def __contains__(self, key):
        self._ensure_open()
        try:
            key = self._validate_key(key)
            link = self._link_at_or_above(key)
            if link is not None:
                return link[0] == self.subtree_path + ("" if key == "/" else key)
            return super().contains(key) or self._is_group(key)
        except (TypeError, ValueError):
            return False

    def contains(self, key):
        """Return whether a leaf or group exists, using public key validation."""
        return key in self

    def member_window(self, key):
        """Return an external leaf's ZIP window relative to this subtree."""
        self._ensure_open()
        key = self._validate_key(key)
        if self._link_at_or_above(key) is not None:
            return None
        return super().member_window(key)

    def remove(self, key):
        self._ensure_writable()
        key = self._validate_key(key)
        link = self._link_at_or_above(key)
        if link is not None and link[0] != self.subtree_path + ("" if key == "/" else key):
            raise ValueError(f"Cannot delete inside RemoteStore link '{link[0]}'")
        if key not in self:
            raise KeyError(f"Key '{key}' not found")
        super().remove(key)

    def __delitem__(self, key):
        self.remove(key)

    def walk(self, path="/", topdown=True):
        self._ensure_open()
        path = self._validate_key(path)
        if self._link_at_or_above(path) is not None:
            return
        children = self.get_children(path)
        if not children and path not in self and path != "/":
            return
        leaves = [
            child
            for child in children
            if super(TreeStore, self).contains(child) or self._remote_info(child) is not None
        ]
        groups = [child for child in children if child not in leaves]
        result = (
            path,
            [child.rsplit("/", 1)[-1] for child in groups],
            [child.rsplit("/", 1)[-1] for child in leaves],
        )
        if topdown:
            yield result
        for group in groups:
            yield from self.walk(group, topdown=topdown)
        if not topdown:
            yield result

    def _export(self, destination, suffix, overwrite):
        self._ensure_open()
        self._require_local("/")
        destination = os.path.abspath(os.fsdecode(destination))
        if not destination.endswith(suffix):
            raise ValueError(f"Destination must have a {suffix} extension")
        if self.localpath is not None:
            if os.path.abspath(self.localpath) == destination:
                raise ValueError("Cannot export over the source store")
            if self._view_owner is None and self.is_zip_store == (suffix == ".b2z"):
                raise ValueError("The owner is already in that format")
        if os.path.lexists(destination) and not overwrite:
            raise FileExistsError(destination)
        target_mode = (
            stat.S_IMODE(os.stat(destination).st_mode)
            if os.path.isfile(destination) and not os.path.islink(destination)
            else None
        )
        staging = tempfile.mkdtemp(prefix=".tmp-tree-", suffix=suffix, dir=os.path.dirname(destination))
        os.rmdir(staging)
        try:
            if suffix == ".b2z":
                super().to_b2z(staging)
            else:
                super().to_b2d(staging)
            links = self._remote_link_paths()
            if links:
                with type(self)(staging, mode="a") as exported:
                    for key in links:
                        # Native snapshot export may externalize zero-byte SChunks.
                        # Reinsert only link carriers with the Python embedding policy.
                        super(TreeStore, exported).remove(key)
                        with self[key] as linked:
                            exported[key] = linked
            if target_mode is not None:
                os.chmod(staging, target_mode)
            if os.path.lexists(destination) and (suffix == ".b2d" or os.path.isdir(destination)):
                self._remove_path(destination)
            os.replace(staging, destination)
        finally:
            if os.path.lexists(staging):
                self._remove_path(staging)
        return destination

    def _remote_link_paths(self):
        return [
            key.rsplit("/", 1)[0]
            for key in super().get_descendants("/")
            if key.rsplit("/", 1)[-1] == REMOTE_STORE_LEAF
        ]

    def to_b2z(self, overwrite=False, filename=None):
        if isinstance(overwrite, str | bytes | os.PathLike) and filename is None:
            filename, overwrite = overwrite, False
        if filename is None:
            if self.localpath is None:
                raise ValueError("An in-memory store requires an explicit filename")
            filename = os.path.splitext(self.localpath)[0] + ".b2z"
        return self._export(filename, ".b2z", overwrite)

    def to_b2d(self, dirname=None, *, overwrite=False):
        if dirname is None:
            if self.localpath is None:
                raise ValueError("An in-memory store requires an explicit dirname")
            dirname = os.path.splitext(self.localpath)[0] + ".b2d"
        return self._export(dirname, ".b2d", overwrite)

    @property
    def info_items(self):
        self._ensure_open()
        return [
            ("type", type(self).__name__),
            ("urlpath", self.localpath),
            ("mode", self.mode),
            ("format", "memory" if self.localpath is None else "b2z" if self.is_zip_store else "b2d"),
            ("entries", len(self)),
            ("contents", format_store_tree(dict.fromkeys((key.strip("/") for key in self), ""))),
        ]

    @property
    def info(self):
        return InfoReporter(self)

    def close(self):
        if not self._closed:
            super().close()
            if self._view_owner is None:
                self._closed = True
                if (
                    getattr(self, "_replace_mode", None) is not None
                    and self.localpath is not None
                    and os.path.isfile(self.localpath)
                ):
                    os.chmod(self.localpath, self._replace_mode)

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False
