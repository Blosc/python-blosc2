#######################################################################
# Copyright (c) 2026-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#######################################################################

from __future__ import annotations

import dataclasses
import os
import shutil
import tempfile

import blosc2
from blosc2.deserialization import normalize_deserialize
from blosc2.info import InfoReporter, format_store_tree
from blosc2.schunk import process_opened_object
from blosc2.store_attrs import StoreAttrs


class TreeStoreAttrs(StoreAttrs):
    """Live attribute mapping for the root of a TreeStore handle."""


class TreeStore(blosc2.stores_ext.TreeStore):
    """C-backed TreeStore with public mapping, navigation and persistence APIs.

    Keys include implicit groups; ``len(store)`` counts stored values, as in C.
    The existing Python TreeStore remains the default ``blosc2.TreeStore``.

    ``attrs`` (also available as ``vlmeta``) is an independent metadata mapping
    for the root or current subtree. Writes are persisted on close or export.
    """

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
        mmap_mode=None,
        initial_mapping_size=None,
        locking=False,
        deserialize=None,
    ):
        self._closed = True
        self._view_owner = None
        if mode not in ("r", "w", "a"):
            raise ValueError("mode must be 'r', 'w', or 'a'")
        if mmap_mode not in (None, "r"):
            raise ValueError("mmap_mode must be None or 'r'")
        if mmap_mode == "r" and mode != "r":
            raise ValueError("mmap_mode='r' requires mode='r'")
        if initial_mapping_size is not None and mmap_mode is None:
            raise ValueError("initial_mapping_size requires mmap_mode")
        if tmpdir is not None:
            raise NotImplementedError("The C TreeStore does not support a custom tmpdir")
        if locking:
            raise NotImplementedError("The C TreeStore does not support locking")
        if storage is not None and storage.meta:
            raise NotImplementedError("The C TreeStore does not expose custom store metadata")
        self.localpath = self._normalize_localpath(localpath, mode, mmap_mode)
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
        result.init_from_buffer(source)
        result.localpath = None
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
        return super().to_buffer()

    def _is_group(self, key):
        try:
            super().get_children(key)
        except KeyError:
            return False
        return True

    @property
    def attrs(self):
        """User attributes of this root/subtree; ``[:]`` reads or merges a dict.

        Reading an empty mapping does not create a group or metadata container.
        Updates are saved on close or export; ``[:] = {}`` is a no-op.
        """
        self._ensure_open()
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
        value = super().get_threshold()
        return None if value < 0 else value

    @threshold.setter
    def threshold(self, value):
        self._ensure_writable()
        super().set_threshold(-1 if value is None else value)

    def set(self, key, value):
        self._ensure_writable()
        key = self._validate_key(key)
        if isinstance(value, blosc2.ObjectArray | blosc2.BatchArray):
            value = value.schunk
        super().set(key, value)

    def __setitem__(self, key, value):
        self.set(key, value)

    def __getitem__(self, key):
        self._ensure_open()
        key = self._validate_key(key)
        value = super().get(key)
        if value is not None:
            return process_opened_object(value, deserialize=self.deserialize)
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
        try:
            return sorted(super().get_children(self._validate_key(path)))
        except KeyError:
            return []

    def get_descendants(self, path="/"):
        self._ensure_open()
        path = self._validate_key(path)
        try:
            return sorted(key for key in super().get_descendants(path) if key != path)
        except KeyError:
            return []

    def get_subtree(self, path):
        self._ensure_open()
        view = type(self).__new__(type(self))
        view.init_from_store(self, self._validate_key(path))
        view._view_owner = self
        view._closed = False
        view.localpath = self.localpath
        view.mode = self.mode
        view.mmap_mode = self.mmap_mode
        view.deserialize = self.deserialize
        view.storage = self.storage
        return view

    def keys(self):
        self._ensure_open()
        if super().contains("/"):
            return iter(("/",))
        return iter(self.get_descendants("/"))

    def __iter__(self):
        return self.keys()

    def __len__(self):
        self._ensure_open()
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
            return super().contains(key) or self._is_group(key)
        except (TypeError, ValueError):
            return False

    def remove(self, key):
        self._ensure_writable()
        key = self._validate_key(key)
        if key not in self:
            raise KeyError(f"Key '{key}' not found")
        super().remove(key)

    def __delitem__(self, key):
        self.remove(key)

    def walk(self, path="/", topdown=True):
        self._ensure_open()
        path = self._validate_key(path)
        children = self.get_children(path)
        if not children and path not in self and path != "/":
            return
        groups = [child for child in children if not super(TreeStore, self).contains(child)]
        leaves = [child for child in children if super(TreeStore, self).contains(child)]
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
        staging = tempfile.mkdtemp(prefix=".tmp-tree-", suffix=suffix, dir=os.path.dirname(destination))
        os.rmdir(staging)
        try:
            if suffix == ".b2z":
                super().to_b2z(staging)
            else:
                super().to_b2d(staging)
            if os.path.lexists(destination) and (suffix == ".b2d" or os.path.isdir(destination)):
                self._remove_path(destination)
            os.replace(staging, destination)
        finally:
            if os.path.lexists(staging):
                self._remove_path(staging)
        return destination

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

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False
