#######################################################################
# Copyright (c) 2019-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#######################################################################

from __future__ import annotations

import builtins
import os
import pathlib
import warnings
import weakref
import zipfile
from collections import namedtuple
from collections.abc import Iterator, Mapping, MutableMapping
from contextlib import contextmanager
from dataclasses import asdict, replace
from typing import Any, NamedTuple
from urllib.parse import urlsplit

import numpy as np

import blosc2
from blosc2 import SpecialValue, blosc2_ext
from blosc2.core import (
    fsspec_open,
    is_fsspec_url,
    localize_fsspec_url,
    normalize_urlpath,
    parse_container_url,
)
from blosc2.deserialization import DeserializeMode, get_deserialize, normalize_deserialize, set_deserialize
from blosc2.exceptions import UnsafeDeserializationError
from blosc2.info import InfoReporter, format_nbytes_info
from blosc2.msgpack_utils import msgpack_packb, msgpack_unpackb


class vlmeta(MutableMapping, blosc2_ext.vlmeta):
    """
    Class providing access to user metadata on an :ref:`SChunk`.
    It is available via the `.vlmeta` property of an :ref:`SChunk`.

    Values are serialized using the general Blosc2 msgpack extensions; see
    :ref:`MsgpackSerialization`. Besides ordinary
    msgpack-safe Python values, this includes:

    - CFrame-backed Blosc2 objects such as :class:`blosc2.NDArray`,
      :class:`blosc2.SChunk`, :class:`blosc2.ObjectArray`,
      :class:`blosc2.BatchArray`, and :class:`blosc2.EmbedStore`
    - structured references and lazy objects such as :class:`blosc2.Ref`,
      :class:`blosc2.C2Array`, :class:`blosc2.LazyExpr`, and
      lazy Menudet results authored with :func:`blosc2.menudet`

    Lazy expressions and supported lazy UDFs still require durable operand
    references only; purely in-memory operands are intentionally rejected.
    """

    def __init__(self, owner, schunk):
        self._owner_ref = weakref.ref(owner)
        super().__init__(schunk)

    @property
    def _owner(self):
        owner = self._owner_ref()
        if owner is None:
            raise ReferenceError("The parent SChunk for this vlmeta object no longer exists")
        return owner

    @property
    def urlpath(self):
        return self._owner.urlpath

    @urlpath.setter
    def urlpath(self, value):
        self._owner.urlpath = value

    @property
    def mode(self):
        return self._owner.mode

    @mode.setter
    def mode(self, value):
        self._owner.mode = value

    @property
    def mmap_mode(self):
        return self._owner.mmap_mode

    @mmap_mode.setter
    def mmap_mode(self, value):
        self._owner.mmap_mode = value

    @property
    def initial_mapping_size(self):
        return self._owner.initial_mapping_size

    @initial_mapping_size.setter
    def initial_mapping_size(self, value):
        self._owner.initial_mapping_size = value

    @property
    def locking(self):
        return self._owner.locking

    @locking.setter
    def locking(self, value):
        self._owner.locking = value

    def __setitem__(self, name, content):
        blosc2_ext.check_access_mode(self.urlpath, self.mode)
        # If name is a slice, assume that content is a dictionary and copy all the items
        if isinstance(name, slice):
            if name.start is None and name.stop is None:
                for k, v in content.items():
                    self.set_vlmeta(k, v)
                return
            raise NotImplementedError("Slicing is not supported, unless [:]")
        cparams = {"typesize": 1}
        content = msgpack_packb(content)
        super().set_vlmeta(name, content, **cparams)

    def __getitem__(self, name):
        _ = self._owner  # dead-owner check: the raw C schunk pointer below dangles otherwise
        if isinstance(name, slice):
            if name.start is None and name.stop is None and name.step is None:
                # Return all the vlmetalayers
                return self.getall()
            raise NotImplementedError("Slicing is not supported, unless [:]")
        try:
            return msgpack_unpackb(super().get_vlmeta(name), deserialize=get_deserialize(self._owner))
        except UnsafeDeserializationError as exc:
            raise UnsafeDeserializationError(exc.kind, location=f"variable metadata key {name!r}") from exc

    def __delitem__(self, name):
        blosc2_ext.check_access_mode(self.urlpath, self.mode)
        super().del_vlmeta(name)

    def __len__(self):
        _ = self._owner  # dead-owner check (see __getitem__)
        return super().nvlmetalayers()

    def __iter__(self):
        _ = self._owner  # dead-owner check (see __getitem__)
        yield from super().get_names()

    def getall(self):
        """
        Return all the variable length metalayers as a dictionary

        """
        return {name: self[name] for name in self}

    def __repr__(self):
        return repr(self.getall())

    def __str__(self):
        return str(self.getall())


class Meta(Mapping):
    """
    Class providing access to fixed-length metadata on an :ref:`SChunk`.
    It is available via the `.meta` property of an :ref:`SChunk`.
    """

    def get(self, key: str, default: Any = None) -> Any:
        """Return the value for `key` if `key` is in the dictionary, else return `default`.
        If `default` is not given, it defaults to ``None``."""
        try:
            return self[key]
        except KeyError:
            return default

    def __init__(self, schunk):
        self.schunk = schunk

    def __contains__(self, key: str) -> bool:
        """Check if the `key` metalayer exists or not."""
        return blosc2_ext.meta__contains__(self.schunk, key)

    def __delitem__(self, key: str) -> None:
        raise NotImplementedError("Cannot remove a metalayer")

    def __setitem__(self, key: str, value: bytes) -> None:
        """Update the `key` metalayer with `value`.

        Parameters
        ----------
        key: str
            The name of the metalayer to update.
        value: bytes
            The buffer containing the new content for the metalayer.

            ..warning: Note that the *length* of the metalayer cannot change,
            otherwise an exception will be raised.
        """
        value = msgpack_packb(value)
        blosc2_ext.meta__setitem__(self.schunk, key, value)

    def __getitem__(self, item: str | slice) -> bytes | dict[str, bytes]:
        """Return the specified metalayer.

        Parameters
        ----------
        item: str or slice
            The name of the metalayer to return.  If a slice is passed,
            and start and stop are None ([:]), all the metalayers are returned;
            else, a NotImplementedError is raised.

        Returns
        -------
        bytes or dict
            The buffer containing the metalayer information. If a slice is passed,
            a dictionary with all the metalayers is returned.
        """
        if isinstance(item, slice):
            if item.start is None and item.stop is None and item.step is None:
                return self.getall()
            raise NotImplementedError("Slicing is not supported, unless [:]")
        if self.__contains__(item):
            try:
                return msgpack_unpackb(
                    blosc2_ext.meta__getitem__(self.schunk, item),
                    deserialize=get_deserialize(self.schunk),
                )
            except UnsafeDeserializationError as exc:
                raise UnsafeDeserializationError(exc.kind, location=f"fixed metadata key {item!r}") from exc
        else:
            raise KeyError(f"{item} not found")

    def keys(self) -> list[str]:
        """Return the metalayers keys."""
        return blosc2_ext.meta_keys(self.schunk)

    def values(self):
        raise NotImplementedError("Values can not be accessed")

    def items(self):
        raise NotImplementedError("Items can not be accessed")

    def __iter__(self) -> Iterator[str]:
        """Iter over the keys of the metalayers."""
        return iter(self.keys())

    def __len__(self) -> int:
        """Return the number of metalayers."""
        return blosc2_ext.meta__len__(self.schunk)

    def getall(self):
        """
        Return all the variable length metalayers as a dictionary

        """
        return {key: self[key] for key in self.keys()}

    def __repr__(self):
        return repr(self.getall())

    def __str__(self):
        return str(self.getall())


class SChunk(blosc2_ext.SChunk):
    """Compressed super-chunk storing a sequence of compressed chunks."""

    def __init__(  # noqa: C901
        self,
        chunksize: int | None = None,
        data: object = None,
        *,
        deserialize: str | DeserializeMode | None = None,
        **kwargs: dict | blosc2.CParams | blosc2.Storage | blosc2.DParams,
    ) -> None:
        """Create a new super-chunk, or open an existing one.

        Parameters
        ----------
        chunksize: int, optional
            The size, in bytes, of the chunks in the super-chunk. If not provided,
            it is set automatically to a reasonable value.

        data: bytes-like object, optional
            The data to be split into different chunks of size :paramref:`chunksize`.
            If None, the Schunk instance will be empty initially.

        kwargs: dict, optional
            Storage parameters. The default values are in :class:`blosc2.Storage`.
            Supported keyword arguments:

                storage: :class:`blosc2.Storage` or dict
                    All the storage parameters that you want to use as
                    a :class:`blosc2.Storage` or dict instance.
                cparams: :class:`blosc2.CParams` or dict
                    All the compression parameters that you want to use as
                    a :class:`blosc2.CParams` or dict instance.
                dparams: :class:`blosc2.DParams` or dict
                    All the decompression parameters that you want to use as
                    a :class:`blosc2.DParams` or dict instance.
                others: Any
                    If `storage` is not passed, all the parameters of a :class:`blosc2.Storage`
                    can be passed as keyword arguments.

        Examples
        --------
        >>> import blosc2
        >>> import numpy as np
        >>> import os.path
        >>> import shutil
        >>> import tempfile
        >>> cparams = blosc2.CParams()
        >>> dparams = blosc2.DParams()
        >>> storage = blosc2.Storage(contiguous=True)
        >>> schunk = blosc2.SChunk(cparams=cparams, dparams=dparams, storage=storage)

        In the following, we will write and read a super-chunk to and from disk
        via memory-mapped files.

        >>> a = np.arange(3, dtype=np.int64)
        >>> chunksize = a.size * a.itemsize
        >>> n_chunks = 2
        >>> tmpdirname = tempfile.mkdtemp()
        >>> urlpath = os.path.join(tmpdirname, 'schunk.b2frame')

        Optional: we intend to write 2 chunks of 24 bytes each, and we expect
        the compressed size to be smaller than the original size. Therefore, we
        generously set the initial size of the mapping to 48 bytes
        effectively avoiding remappings.

        >>> initial_mapping_size = chunksize * n_chunks
        >>> schunk_mmap = blosc2.SChunk(
        ...     chunksize=chunksize,
        ...     mmap_mode="w+",
        ...     initial_mapping_size=initial_mapping_size,
        ...     urlpath=urlpath,
        ... )
        >>> schunk_mmap.append_data(a)
        1
        >>> schunk_mmap.append_data(a * 2)
        2

        Optional: explicitly close the file and free the mapping.

        >>> del schunk_mmap

        Reading the data back again via memory-mapped files:

        >>> schunk_mmap = blosc2.open(urlpath, mmap_mode="r")
        >>> np.frombuffer(schunk_mmap.decompress_chunk(0), dtype=np.int64).tolist()
        [0, 1, 2]
        >>> np.frombuffer(schunk_mmap.decompress_chunk(1), dtype=np.int64).tolist()
        [0, 2, 4]
        >>> del schunk_mmap
        >>> shutil.rmtree(tmpdirname)
        """
        # How many chunks were replaced by a special one, which is how a reader
        # keeping its own record of this container notices an eviction
        self.nspecialized = 0
        # Check only allowed kwarg are passed
        allowed_kwargs = [
            "urlpath",
            "contiguous",
            "cparams",
            "dparams",
            "_schunk",
            "meta",
            "mode",
            "mmap_mode",
            "initial_mapping_size",
            "locking",
            "_is_view",
            "storage",
        ]
        for kwarg in kwargs:
            if kwarg not in allowed_kwargs:
                raise ValueError(f"{kwarg} is not supported as keyword argument")
        if kwargs.get("storage") is not None:
            if any(key in list(blosc2.Storage.__annotations__) for key in kwargs):
                raise AttributeError(
                    "Cannot pass both `storage` and other kwargs already included in Storage"
                )
            storage = kwargs.get("storage")
            if isinstance(storage, blosc2.Storage):
                kwargs = {**kwargs, **asdict(storage)}
            else:
                kwargs = {**kwargs, **storage}

        if isinstance(kwargs.get("cparams"), blosc2.CParams):
            kwargs["cparams"] = asdict(kwargs.get("cparams"))

        if isinstance(kwargs.get("dparams"), blosc2.DParams):
            kwargs["dparams"] = asdict(kwargs.get("dparams"))

        urlpath = normalize_urlpath(kwargs.get("urlpath"))
        mode = kwargs.get("mode", "a")
        opens_existing = urlpath is not None and mode in ("r", "a") and os.path.exists(urlpath)
        if urlpath is not None:
            kwargs["urlpath"] = urlpath
        if is_fsspec_url(urlpath):
            raise ValueError(
                f"{urlpath} is an fsspec URL, which cannot back a container as it is written; "
                f"build it in memory and write to_cframe() there, or use NDArray.save()"
            )
        if "contiguous" not in kwargs:
            # Make contiguous true for disk, else sparse (for in-memory performance)
            kwargs["contiguous"] = urlpath is not None

        # This a private param to get an SChunk from a blosc2_schunk*
        sc = kwargs.pop("_schunk", None)

        # If not passed, set a sensible typesize
        itemsize = data.itemsize if data is not None and hasattr(data, "itemsize") else 1
        if "cparams" in kwargs:
            if "typesize" not in kwargs["cparams"]:
                cparams = kwargs.pop("cparams").copy()
                cparams["typesize"] = itemsize
                kwargs["cparams"] = cparams
        else:
            kwargs["cparams"] = {"typesize": itemsize}
        if blosc2.IS_WASM:
            # wasm32 runtime is effectively single-threaded for Blosc operations.
            cparams = kwargs.get("cparams")
            if isinstance(cparams, dict) and cparams.get("nthreads", 1) != 1:
                cparams = cparams.copy()
                cparams["nthreads"] = 1
                kwargs["cparams"] = cparams
            dparams = kwargs.get("dparams")
            if isinstance(dparams, dict) and dparams.get("nthreads", 1) != 1:
                dparams = dparams.copy()
                dparams["nthreads"] = 1
                kwargs["dparams"] = dparams

        # chunksize handling
        if chunksize is None:
            chunksize = 2**24
            if data is not None:
                if hasattr(data, "itemsize"):
                    chunksize = data.size * data.itemsize
                    # Make that a multiple of typesize
                    chunksize = chunksize // data.itemsize * data.itemsize
                else:
                    chunksize = len(data)
            # Use a cap of 256 MB (modern boxes should all have this RAM available)
            if chunksize > 2**28:
                chunksize = 2**28

        super().__init__(_schunk=sc, chunksize=chunksize, data=data, **kwargs)
        if deserialize is not None or sc is None:
            default = DeserializeMode.SAFE if opens_existing else DeserializeMode.FULL
            set_deserialize(self, default if deserialize is None else deserialize)
        self._vlmeta = vlmeta(self, super().c_schunk)
        # Built on first use: most handles (e.g. those of NDArrays) never need them
        self._cparams = None
        self._dparams = None

    def __enter__(self) -> SChunk:
        """Enter a context manager and return this super-chunk."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        """Exit a context manager.

        For regular :func:`blosc2.open` handles this is a logical no-op kept for
        API symmetry with higher-level persistent containers.
        """
        return False

    @property
    def cparams(self) -> blosc2.CParams:
        """
        :class:`blosc2.CParams` instance with the compression parameters.
        """
        if self._cparams is None:
            self._cparams = super().get_cparams()
        return self._cparams

    @cparams.setter
    def cparams(self, value: blosc2.CParams) -> None:
        if blosc2.IS_WASM and value.nthreads != 1:
            value = replace(value, nthreads=1)
        super().update_cparams(value)
        self._cparams = None

    @property
    def dparams(self) -> blosc2.DParams:
        """
        :class:`blosc2.DParams` instance with the decompression parameters.
        """
        if self._dparams is None:
            self._dparams = super().get_dparams()
        return self._dparams

    @dparams.setter
    def dparams(self, value: blosc2.DParams) -> None:
        if blosc2.IS_WASM and value.nthreads != 1:
            value = replace(value, nthreads=1)
        super().update_dparams(value)
        self._dparams = None

    @contextmanager
    def holding_lock(self) -> Iterator[SChunk]:
        """Hold the exclusive frame lock across several operations.

        When file locking is enabled on this handle (the `locking` storage
        parameter or the ``BLOSC_LOCKING`` environment variable), every
        operation locks and unlocks the on-disk container individually, so a
        sequence of operations is not atomic as a whole.  Operations performed
        inside this context manager nest on the already-held lock, making the
        whole block atomic against other handles and processes.

        Everything inside the block is serialized exclusively — including
        plain reads through other locked handles — so keep the block short.
        When locking is not enabled on this handle, this is a no-op.

        Examples
        --------
        >>> with schunk.holding_lock():  # doctest: +SKIP
        ...     schunk.update_data(0, data0, copy=True)
        ...     schunk.update_data(1, data1, copy=True)
        """
        super().lock()
        try:
            self.refresh()
            yield self
        finally:
            super().unlock()

    @property
    def meta(self) -> Meta:
        """
        Access to the fixed-length metadata of the `SChunk`.
        """
        return Meta(self)

    @property
    def attrs(self):
        """User attributes; the recommended alias for :attr:`vlmeta`.

        Shares the existing metadata storage and access rules without filtering keys.
        """
        return self.vlmeta

    @property
    def vlmeta(self) -> vlmeta:
        """
        Access to the variable-length metadata of the `SChunk`.
        """
        return self._vlmeta

    @property
    def chunkshape(self) -> int:
        """
        Number of elements per chunk.
        """
        return self.chunksize // self.typesize

    @property
    def chunksize(self) -> int:
        """
        Number of bytes in each chunk.
        """
        return super().chunksize

    @property
    def blocksize(self) -> int:
        """The block size (in bytes)."""
        return super().blocksize

    @property
    def nchunks(self) -> int:
        """The number of chunks."""
        return super().nchunks

    def refresh(self) -> bool:
        """Re-sync the cached counters and metadata of a disk-based super-chunk.

        In a single-writer, multiple-readers (SWMR) workflow, a reader handle
        follows changes made through another handle (e.g. an :meth:`append_data`
        in another process) automatically on data access. Call this to observe
        changes such as :attr:`nchunks`, :attr:`nbytes` or :attr:`cbytes`
        without accessing data, e.g. when polling while waiting for a writer.

        Returns
        -------
        out: bool
            True if the cached state was re-synced with the on-disk state,
            False if it was already current. Always False for in-memory
            super-chunks.
        """
        return super().refresh()

    @property
    def change_tick(self) -> int:
        """Counter bumped whenever this handle re-syncs from a stale on-disk state.

        Useful to detect, without re-reading data, that another handle (in
        this process or another) has mutated the container since the last
        access — e.g. to invalidate a cache keyed off this schunk. Always 0
        for in-memory containers.
        """
        return super().change_tick

    @property
    def cratio(self) -> float:
        """
        Compression ratio.
        """
        if self.cbytes == 0:
            return 0.0
        return self.nbytes / self.cbytes

    @property
    def nbytes(self) -> int:
        """
        Amount of uncompressed data bytes.
        """
        return super().nbytes

    @property
    def cbytes(self) -> int:
        """
        Amount of compressed data bytes (data size + chunk headers size).
        """
        return super().cbytes

    @property
    def typesize(self) -> int:
        """
        Type size of the `SChunk`.
        """
        return super().typesize

    @property
    def urlpath(self) -> str:
        """
        Path where the `SChunk` is stored.
        """
        return super().urlpath

    @property
    def contiguous(self) -> bool:
        """
        Whether the `SChunk` is stored contiguously or sparsely.
        """
        return super().contiguous

    @property
    def info(self) -> InfoReporter:
        """
        Print information about this schunk.

        Examples
        --------
        >>> schunk = blosc2.SChunk(data=b"a large, repeated string" * 1000)
        >>> schunk.info  # doctest: +ELLIPSIS
        type      : SChunk
        chunksize : 24000
        blocksize : 0
        typesize  : 1
        nbytes    : 24000 (23.44 KiB)
        cbytes    : ...
        cratio    : ...
        cparams   : CParams(codec=<Codec.ZSTD: 5>, codec_meta=0, clevel=1, use_dict=False, typesize=1,
                  : nthreads=..., blocksize=0, splitmode=<SplitMode.AUTO_SPLIT: 3>,
                  : filters=[<Filter.NOFILTER: 0>, <Filter.NOFILTER: 0>, <Filter.NOFILTER: 0>,
                  : <Filter.NOFILTER: 0>, <Filter.NOFILTER: 0>, <Filter.SHUFFLE: 1>], filters_meta=[0,
                  : 0, 0, 0, 0, 0], tuner=<Tuner.STUNE: 0>, second_codec=None)
        dparams   : DParams(nthreads=...)
        <BLANKLINE>
        """
        return InfoReporter(self)

    @property
    def info_items(self) -> list:
        """A list of tuples with the information about this schunk.
        Each tuple contains the name of the attribute and its value.
        """
        items = []
        items += [("type", f"{self.__class__.__name__}")]
        items += [("chunksize", self.chunksize)]
        items += [("blocksize", self.blocksize)]
        items += [("typesize", self.typesize)]
        items += [("nbytes", format_nbytes_info(self.nbytes))]
        items += [("cbytes", format_nbytes_info(self.cbytes))]
        items += [("cratio", f"{self.cratio:.2f}x")]
        items += [("cparams", self.cparams)]
        items += [("dparams", self.dparams)]
        return items

    def append_data(self, data: object) -> int:
        """Append a data buffer to the SChunk.

        The data buffer must be of size `chunksize` specified in
        :func:`SChunk.__init__ <blosc2.schunk.SChunk.__init__>`.

        Parameters
        ----------
        data: bytes-like object
            The data to be compressed and added as a chunk.

        Returns
        -------
        out: int
            The number of chunks in the SChunk.

        Raises
        ------
        RunTimeError
            If the :paramref:`data` could not be appended.

        Examples
        --------
        >>> import blosc2
        >>> import numpy as np
        >>> schunk = blosc2.SChunk(chunksize=200*1000*4)
        >>> data = np.arange(200 * 1000, dtype='int32')
        >>> schunk.append_data(data)
        1
        """
        blosc2_ext.check_access_mode(self.urlpath, self.mode)
        return super().append_data(data)

    def fill_special(
        self,
        nitems: int,
        special_value: blosc2.SpecialValue,
        value: bytes | int | float | bool | None = None,
    ) -> int:
        """Fill the SChunk with a special value. The SChunk must be empty.

        Parameters
        ----------
        nitems: int
            The number of items to fill with the special value.
        special_value: SpecialValue
            The special value to be used for filling the SChunk.
        value: bytes, int, float, bool (optional)
            The value to fill the SChunk. This parameter is only supported if
            :paramref:`special_value` is ``blosc2.SpecialValue.VALUE``.

        Returns
        -------
        out: int
            The number of chunks in the SChunk.

        Raises
        ------
        RunTimeError
            If the SChunk could not be filled with the special value.

        Examples
        --------
        >>> import blosc2
        >>> import numpy as np
        >>> nitems = 1000
        >>> dtype = np.dtype(np.float64)
        >>> cparams = blosc2.CParams(typesize=dtype.itemsize)
        >>> schunk = blosc2.SChunk(chunksize=nitems * dtype.itemsize, cparams=cparams)
        >>> schunk.fill_special(nitems, blosc2.SpecialValue.VALUE, np.pi)
        1
        >>> np.testing.assert_array_equal(np.frombuffer(schunk[:], dtype=dtype), np.full(nitems, np.pi))
        """
        if not isinstance(special_value, SpecialValue) or special_value == SpecialValue.NOT_SPECIAL:
            raise TypeError("special_value must be a SpecialValue instance other than NOT_SPECIAL")
        if special_value == SpecialValue.VALUE and value is None:
            raise ValueError("value cannot be None when special_value is VALUE")

        nchunks = super().fill_special(nitems, special_value.value, value)
        if nchunks < 0:
            raise RuntimeError("Unable to fill with special values")
        return nchunks

    def update_special(
        self,
        nchunk: int,
        special_value: blosc2.SpecialValue,
        value: bytes | int | float | bool | None = None,
    ) -> int:
        """Replace the chunk at :paramref:`nchunk` with a special value chunk.

        Useful as a cache-eviction primitive: replacing a chunk with a
        ``SpecialValue.UNINIT`` chunk reclaims its storage (on sparse/disk
        frames) without deleting the chunk slot, so it will be treated as
        unfetched and recomputed/refetched on next access.

        Parameters
        ----------
        nchunk: int
            The index of the chunk to replace.
        special_value: SpecialValue
            The special value to fill the chunk with.
        value: bytes, int, float, bool (optional)
            The value to fill the chunk with. Only supported if
            :paramref:`special_value` is ``blosc2.SpecialValue.VALUE``.

        Returns
        -------
        out: int
            The number of chunks in the SChunk.

        Examples
        --------
        >>> import blosc2
        >>> import numpy as np
        >>> cparams = blosc2.CParams(typesize=4)
        >>> schunk = blosc2.SChunk(chunksize=400, cparams=cparams)
        >>> _ = schunk.append_data(np.arange(100, dtype=np.int32))
        >>> schunk.update_special(0, blosc2.SpecialValue.UNINIT)
        1
        """
        if not isinstance(special_value, SpecialValue) or special_value == SpecialValue.NOT_SPECIAL:
            raise TypeError("special_value must be a SpecialValue instance other than NOT_SPECIAL")
        if special_value == SpecialValue.VALUE and value is None:
            raise ValueError("value cannot be None when special_value is VALUE")
        if nchunk < 0 or nchunk >= self.nchunks:
            raise IndexError(f"nchunk must be in range [0, {self.nchunks}), got {nchunk}")

        chunk_items = self.chunksize // self.typesize
        total_items = self.nbytes // self.typesize
        nitems = min(chunk_items, total_items - nchunk * chunk_items)

        chunk = super()._special_chunk(nitems * self.typesize, special_value.value, value)
        # A special chunk is indistinguishable from one that was never written, so
        # a reader that keeps its own record of what it has (:ref:`Proxy` does)
        # cannot see this happen. Counting it lets such a reader notice for free.
        self.nspecialized += 1
        nchunks = self.update_chunk(nchunk, chunk)
        self._forget_fetched(nchunk)
        return nchunks

    def _forget_fetched(self, nchunk: int) -> None:
        """Drop *nchunk* from a proxy's record of what this container holds.

        That record lives in this container's own ``vlmeta``, so the eviction can
        keep it straight whether or not a :ref:`Proxy` is alive to notice -- which
        matters most when nothing reads the cache again before the process ends,
        where a live proxy's own bookkeeping would never be written down.
        """
        for key, blocks_per_chunk in (
            ("proxy-fetched", 1),
            ("proxy-fetched-blocks", self.vlmeta.get("proxy-fetched-bpc", 0)),
        ):
            stored = self.vlmeta.get(key)
            if not stored or not blocks_per_chunk:
                continue
            bitmap = bytearray(stored)
            first = nchunk * blocks_per_chunk
            for bit in range(first, first + blocks_per_chunk):
                if bit // 8 < len(bitmap):
                    bitmap[bit // 8] &= ~(1 << (bit % 8))
            self.vlmeta[key] = bytes(bitmap)

    def decompress_chunk(self, nchunk: int, dst: object = None) -> str | bytes:
        """Decompress the chunk given by its index :paramref:`nchunk`.

        Parameters
        ----------
        nchunk: int
            The index of the chunk that will be decompressed.
        dst: NumPy object or bytearray
            The destination NumPy object or bytearray to fill, the length
            of which must be greater than 0. It must be writable and
            have enough capacity to host the decompressed
            chunk. Default is None, meaning that a new bytes object
            is created, filled and returned.

        Returns
        -------
        out: str or bytes
            The decompressed chunk as a Python str or bytes object if
            :paramref:`dst` is `None`. Otherwise, it returns `None` because the
            result will already be in :paramref:`dst`.

        Raises
        ------
        BufferError
            If :paramref:`dst` is read-only, like a `bytes` object or a read-only memoryview.
        RunTimeError
            If a problem is detected.
        ValueError
            If the length of :paramref:`dst` is 0, or if it is a read-only NumPy array.

        Examples
        --------
        >>> import blosc2
        >>> cparams = blosc2.CParams(typesize=1)
        >>> schunk = blosc2.SChunk(cparams=cparams)
        >>> buffer = b"wermqeoir23"
        >>> schunk.append_data(buffer)
        1
        >>> schunk.decompress_chunk(0)
        b'wermqeoir23'
        >>> # Construct a mutable bytearray object
        >>> bytes_obj = bytearray(len(buffer))
        >>> schunk.decompress_chunk(0, dst=bytes_obj)
        >>> bytes_obj == buffer
        True
        """
        return super().decompress_chunk(nchunk, dst)

    def get_chunk(self, nchunk: int) -> bytes:
        """Return the compressed chunk that is in the SChunk.

        Parameters
        ----------
        nchunk: int
            The index of the chunk that will be returned.

        Returns
        -------
        out: bytes object
            The compressed chunk.

        Raises
        ------
        RunTimeError
            If a problem is detected.

        Examples
        --------
        >>> import blosc2
        >>> import numpy as np
        >>> # Create an SChunk with 3 chunks
        >>> nchunks = 3
        >>> data = np.arange(200 * 1000 * nchunks, dtype=np.int32)
        >>> cparams = blosc2.CParams(typesize=4)
        >>> schunk = blosc2.SChunk(data=data, cparams=cparams)
        >>> # Retrieve the first chunk (index 0)
        >>> chunk = schunk.get_chunk(0)
        >>> # Check the type and length of the compressed chunk
        >>> type(chunk)
        <class 'bytes'>
        >>> len(chunk) < data.nbytes
        True
        >>> np.testing.assert_array_equal(np.frombuffer(blosc2.decompress2(chunk), dtype=data.dtype), data)
        """
        return super().get_chunk(nchunk)

    def get_vlblock(self, nchunk: int, nblock: int) -> bytes:
        """Return the decompressed payload of one VL block from a chunk."""
        return super().get_vlblock(nchunk, nblock)

    def delete_chunk(self, nchunk: int) -> int:
        """Delete the specified chunk from the SChunk.

        Parameters
        ----------
        nchunk: int
            The index of the chunk that will be removed.

        Returns
        -------
        out: int
            The number of chunks in the SChunk.

        Raises
        ------
        RunTimeError
            If a problem is detected.

        Examples
        --------
        >>> import blosc2
        >>> import numpy as np
        >>> # Create an SChunk with 3 chunks
        >>> nchunks = 3
        >>> data = np.arange(200 * 1000 * nchunks, dtype=np.int32)
        >>> cparams = blosc2.CParams(typesize=4)
        >>> schunk = blosc2.SChunk(chunksize=200 * 1000 * 4, data=data, cparams=cparams)
        >>> # Check the number of chunks before deletion
        >>> schunk.nchunks
        3
        >>>  # Delete the second chunk (index 1)
        >>> schunk.delete_chunk(1)
        2
        >>>  # Check the number of chunks after deletion
        >>> schunk.nchunks
        2
        """
        blosc2_ext.check_access_mode(self.urlpath, self.mode)
        return super().delete_chunk(nchunk)

    def insert_chunk(self, nchunk: int, chunk: bytes) -> int:
        """Insert an already compressed chunk into the SChunk.

        Parameters
        ----------
        nchunk: int
            The index at which the chunk will be inserted.
        chunk: bytes object
            The compressed chunk.

        Returns
        -------
        out: int
            The number of chunks in the SChunk.

        Raises
        ------
        RunTimeError
            If a problem is detected.

        Examples
        --------
        >>> import blosc2
        >>> import numpy as np
        >>> # Create an SChunk with 2 chunks
        >>> data = np.arange(400 * 1000, dtype=np.int32)
        >>> cparams = blosc2.CParams(typesize=4)
        >>> schunk = blosc2.SChunk(chunksize=200*1000*4, data=data, cparams=cparams)
        >>> # Get a compressed chunk from the SChunk
        >>> chunk = schunk.get_chunk(0)
        >>> # Insert a chunk in the second position (index 1)"
        >>> schunk.insert_chunk(1, chunk)
        3
        >>> # Verify the total number of chunks after insertion
        >>> schunk.nchunks
        3
        """
        blosc2_ext.check_access_mode(self.urlpath, self.mode)
        return super().insert_chunk(nchunk, chunk)

    def insert_data(self, nchunk: int, data: object, copy: bool) -> int:
        """Insert the data in the specified position in the SChunk.

        Parameters
        ----------
        nchunk: int
            The index at which the chunk will be inserted.
        data: bytes object
            The data that will be compressed and inserted as a chunk.
        copy: bool
            Kept for backward compatibility; it has no effect. The chunk compressed
            from :paramref:`data` stays internal, so it never needs a copy.

        Returns
        -------
        out: int
            The number of chunks in the SChunk.

        Raises
        ------
        RunTimeError
            If a problem is detected.

        Examples
        --------
        >>> import blosc2
        >>> import numpy as np
        >>> # Create an SChunk with 2 chunks
        >>> data = np.arange(400 * 1000, dtype=np.int32)
        >>> cparams = blosc2.CParams(typesize=4)
        >>> schunk = blosc2.SChunk(chunksize=200*1000*4, data=data, cparams=cparams)
        >>> # Create a new array to insert into the second chunk of the SChunk
        >>> new_data = np.arange(200 * 1000, dtype=np.int32)
        >>> # Insert the new data at position 1, compressing it
        >>> schunk.insert_data(1, new_data, copy=True)
        3
        >>> # Verify the total number of chunks after insertion
        >>> schunk.nchunks
        3
        """
        blosc2_ext.check_access_mode(self.urlpath, self.mode)
        return super().insert_data(nchunk, data, copy)

    def append_chunk(self, chunk: bytes) -> int:
        """Append a compressed chunk to the end of the SChunk.

        Parameters
        ----------
        chunk: bytes object
            The compressed chunk to append.

        Returns
        -------
        out: int
            The number of chunks in the SChunk.

        Raises
        ------
        RuntimeError
            If the chunk could not be appended.
        """
        blosc2_ext.check_access_mode(self.urlpath, self.mode)
        return super().append_chunk(chunk)

    def update_chunk(self, nchunk: int, chunk: bytes) -> int:
        """Update an existing chunk in the SChunk.

        Parameters
        ----------
        nchunk: int
            The index of the chunk to be updated.
        chunk: bytes object
            The new compressed chunk that will replace the old chunk's content.

        Returns
        -------
        out: int
            The number of chunks in the SChunk.

        Raises
        ------
        RunTimeError
            If a problem is detected.

        Examples
        --------
        >>> import blosc2
        >>> import numpy as np
        >>> nchunks = 5
        >>> chunk_size = 200 * 1000 * 4
        >>> data = np.arange(nchunks * chunk_size // 4, dtype=np.int32)
        >>> cparams = blosc2.CParams(typesize=4)
        >>> schunk = blosc2.SChunk(chunksize=chunk_size, data=data, cparams=cparams)
        >>> print(f"Initial number of chunks: {schunk.nchunks}")
        Initial number of chunks: 5
        >>> c_index = 1
        >>> new_data = np.full(chunk_size // 4, fill_value=c_index, dtype=np.int32).tobytes()
        >>> compressed_data = blosc2.compress2(new_data, typesize=4)
        >>> # Update the 2nd chunk (index 1) with new data
        >>> nchunks = schunk.update_chunk(c_index, compressed_data)
        >>> print(f"Number of chunks after update: {nchunks}")
        Number of chunks after update: 5
        """
        blosc2_ext.check_access_mode(self.urlpath, self.mode)
        return super().update_chunk(nchunk, chunk)

    def reorder_offsets(self, order: Any) -> None:
        """Reorder the chunk offsets of the SChunk in place.

        This is a low-level storage operation that changes the physical chunk
        order of the underlying SChunk. Higher-level containers backed by this
        SChunk will observe the reordered chunk traversal afterwards.

        Parameters
        ----------
        order: array-like of int
            A one-dimensional permutation of ``range(self.nchunks)`` describing
            the new chunk order.

        Raises
        ------
        ValueError
            If ``order`` is not one-dimensional or its length does not match
            the number of chunks in the SChunk.
        RuntimeError
            If the underlying reorder operation fails.
        """
        blosc2_ext.check_access_mode(self.urlpath, self.mode)
        order = np.asarray(order, dtype=np.int64)
        if order.ndim != 1:
            raise ValueError("`order` must be a one-dimensional sequence")
        if len(order) != self.nchunks:
            raise ValueError("`order` must have exactly `self.nchunks` elements")
        super().reorder_offsets(order)

    def update_data(self, nchunk: int, data: object, copy: bool) -> int:
        """Update the chunk in the specified position with the given data.

        Parameters
        ----------
        nchunk: int
            The index of the chunk to be updated.
        data: bytes object
            The data to be compressed and will replace the old chunk.
        copy: bool
            Kept for backward compatibility; it has no effect. The chunk compressed
            from :paramref:`data` stays internal, so it never needs a copy.

        Returns
        -------
        out: int
            The number of chunks in the SChunk.

        Raises
        ------
        RunTimeError
            If a problem is detected.

        Examples
        --------
        >>> import blosc2
        >>> import numpy as np
        >>> nchunks = 4
        >>> chunk_size = 200 * 1000 * 4
        >>> data = np.arange(nchunks * chunk_size // 4, dtype=np.int32)
        >>> cparams = blosc2.CParams(typesize=4)
        >>> schunk = blosc2.SChunk(chunksize=chunk_size, data=data, cparams=cparams)
        >>> print(f"Initial number of chunks: {schunk.nchunks}")
        Initial number of chunks: 4
        >>> c_index = 1 # Update the 2nd chunk (index 1)
        >>> new_data = np.full(chunk_size // 4, fill_value=c_index, dtype=np.int32).tobytes()
        >>> nchunks = schunk.update_data(c_index, new_data, copy=True)
        >>> print(f"Number of chunks after update: {schunk.nchunks}")
        Number of chunks after update: 4
        """
        blosc2_ext.check_access_mode(self.urlpath, self.mode)
        nchunks = super().nchunks
        return super().update_data(nchunk, data, copy) if nchunks > 0 else nchunks

    def get_slice(self, start: int = 0, stop: int | None = None, out: object = None) -> str | bytes | None:
        """Get a slice from :paramref:`start` to :paramref:`stop`.

        Parameters
        ----------
        start: int
            The starting index of the slice. Default is 0.
        stop: int
            The ending index of the slice (exclusive).
            Default is until the SChunk ends.
        out: bytes-like object or bytearray
            The target object (supporting the
            `Buffer Protocol <https://docs.python.org/3/c-api/buffer.html>`_) to fill.
            Verify that the buffer has enough space for the decompressed data.
            If `None` is provided, a new bytes object will be created, filled,
            and returned.

        Returns
        -------
        out: str or bytes or None
            The decompressed slice a Python str or bytes object if
            :paramref:`out` is `None`. Otherwise, it returns `None` since the result
            will already be in :paramref:`out`.

        Raises
        ------
        ValueError
            If the size to get is negative.
            If there is not enough space in :paramref:`out`.
            If :paramref:`start` is greater or equal to the number of items in the SChunk.
        RunTimeError
            If a problem is detected.

        See Also
        --------
        :func:`__getitem__`

        Examples
        --------
        >>> import blosc2
        >>> import numpy as np
        >>> nchunks = 4
        >>> chunk_size = 200 * 1000 * 4
        >>> data = np.arange(nchunks * chunk_size // 4, dtype=np.int32)
        >>> cparams = blosc2.CParams(typesize=4)
        >>> schunk = blosc2.SChunk(data=data, cparams=cparams)
        >>> # Define the slice parameters
        >>> start_index = 200 * 1000
        >>> stop_index = 2 * 200 * 1000
        >>> # Prepare an output buffer
        >>> slice_size = stop_index - start_index
        >>> out_buffer = bytearray(slice_size * 4)  # Ensure the buffer is large enough
        >>> result = schunk.get_slice(start=start_index, stop=stop_index, out=out_buffer)
        >>> # Convert bytearray to NumPy array for easier inspection
        >>> slice_array = np.frombuffer(out_buffer, dtype=np.int32)
        >>> print(f"Slice data: {slice_array[:10]} ...")  # Print the first 10 elements
        Slice data: [200000 200001 200002 200003 200004 200005 200006 200007 200008 200009] ...
        """
        return super().get_slice(start, stop, out)

    def __len__(self) -> int:
        """
        Return the number of items in the SChunk.
        """
        return self.nbytes // self.typesize

    def __getitem__(self, item: int | slice) -> str | bytes:
        """Get a slice from the SChunk.

        Parameters
        ----------
        item: int or slice
            The index or slice for the data. Note that the step parameter is not honored.

        Returns
        -------
        out: str or bytes
            The decompressed slice as a Python str or bytes object.

        Raises
        ------
        ValueError
            If the size to get is negative.
            If :paramref:`item`.start is greater than or equal to the number of
            items in the SChunk.
        RunTimeError
            If a problem is detected.
        IndexError
            If `step` is not 1.

        See Also
        --------
        :func:`get_slice`

        Examples
        --------
        >>> import blosc2
        >>> import numpy as np
        >>> nchunks = 4
        >>> chunk_size = 200 * 1000 * 4
        >>> data = np.arange(nchunks * chunk_size // 4, dtype=np.int32)
        >>> cparams = blosc2.CParams(typesize=4)
        >>> schunk = blosc2.SChunk(chunksize=chunk_size, data=data, cparams=cparams)
        >>> # Use __getitem__ to retrieve the same slice of data from the SChunk
        >>> res = schunk[150:155]
        >>> print(f"Slice data: {np.frombuffer(res, dtype=np.int32)}")
        Slice data: [150 151 152 153 154]
        """
        if isinstance(item, int):
            if item == -1:
                return self.get_slice(item)
            return self.get_slice(item, item + 1)
        if item.step is not None and item.step != 1:
            raise IndexError("`step` must be 1")
        return self.get_slice(item.start, item.stop)

    def __setitem__(self, key: int | slice, value: object) -> None:
        """Set slice to :paramref:`value`.

        Parameters
        ----------
        key: int or slice
            The index of the slice to update. Note that step parameter is not honored.
        value: bytes-like object
            An object supporting the
            `Buffer Protocol <https://docs.python.org/3/c-api/buffer.html>`_ used to
            fill the slice.

        Returns
        -------
        out: None

        Raises
        ------
        ValueError
            If the object cannot be modified.
            If the size to get is negative.
            If there is not enough space in :paramref:`value` to update the slice.
            If :paramref:`start` is greater than the number of items in the SChunk.
        RunTimeError
            If a problem is detected.
        IndexError
            If `step` is not 1.

        Notes
        -----
        This method can also be used to append new data if :paramref:`key`.stop
        is greater than the number of items in the SChunk.

        Examples
        --------
        >>> import blosc2
        >>> import numpy as np
        >>> nchunks = 4
        >>> chunk_size = 200 * 1000 * 4
        >>> data = np.arange(nchunks * chunk_size // 4, dtype=np.int32)
        >>> cparams = blosc2.CParams(typesize=4)
        >>> schunk = blosc2.SChunk(data=data, cparams=cparams)
        >>> # Create a new array of values to update the slice (values from 1000 to 1999 multiplied by 2)
        >>> start_ = 1000
        >>> stop = 2000
        >>> new_values = np.arange(start_, stop, dtype=np.int32) * 2
        >>> schunk[start_:stop] = new_values
        >>> # Retrieve the updated slice using the slicing syntax
        >>> retrieved_slice = np.frombuffer(schunk[start_:stop], dtype=np.int32)
        >>> print(f"First 10 values of the updated slice: {retrieved_slice[:10]}")
        First 10 values of the updated slice: [2000 2002 2004 2006 2008 2010 2012 2014 2016 2018]
        >>> print(f"Last 10 values of the updated slice: {retrieved_slice[-10:]}")
        Last 10 values of the updated slice: [3980 3982 3984 3986 3988 3990 3992 3994 3996 3998]
        """
        if key.step is not None and key.step != 1:
            raise IndexError("`step` must be 1")
        blosc2_ext.check_access_mode(self.urlpath, self.mode)
        return super().set_slice(start=key.start, stop=key.stop, value=value)

    def to_cframe(self) -> bytes:
        """Get a bytes object containing the serialized :ref:`SChunk` instance.

        Returns
        -------
        out: bytes
            The buffer containing the serialized :ref:`SChunk` instance.

        See Also
        --------
        :func:`~blosc2.schunk_from_cframe`

        Notes
        -----
        The buffer holds the chunks as they are stored: a postfilter (see
        :meth:`postfilter`) is not applied, and it is not part of the buffer
        either. Set it again on the deserialized :ref:`SChunk` to read the same
        values as from this one.

        Examples
        --------
        >>> import blosc2
        >>> import numpy as np
        >>> nchunks = 4
        >>> chunk_size = 200 * 1000 * 4
        >>> data = np.arange(nchunks * chunk_size // 4, dtype=np.int32)
        >>> cparams = blosc2.CParams(typesize=4)
        >>> schunk = blosc2.SChunk(data=data, cparams=cparams)
        >>> # Serialize the SChunk instance to a bytes object
        >>> serialized_schunk = schunk.to_cframe()
        >>> len(serialized_schunk) < data.nbytes
        True
        >>> # Create a new SChunk from the serialized data
        >>> deserialized_schunk = blosc2.schunk_from_cframe(serialized_schunk)
        >>> np.testing.assert_array_equal(np.frombuffer(deserialized_schunk[:], dtype=data.dtype), data)
        >>> start = 500
        >>> stop = 505
        >>> sl_bytes = deserialized_schunk[start:stop]
        >>> sl = np.frombuffer(sl_bytes, dtype=np.int32)
        >>> res = data[start:stop]
        >>> print(f"Original slice: {res}")
        Original slice: [500 501 502 503 504]
        >>> print(f"Deserialized slice: {sl}")
        Deserialized slice: [500 501 502 503 504]
        """
        return super().to_cframe()

    def iterchunks(self, dtype: np.dtype) -> Iterator[np.ndarray]:
        """
        Iterate over the :paramref:`self` chunks of the SChunk.

        Parameters
        ----------
        dtype: np.dtype
            The data type to use for the decompressed chunks.

        Yields
        ------
        chunk: NumPy ndarray
           The decompressed chunk.

        Examples
        --------
        >>> import blosc2
        >>> import numpy as np
        >>> # Create sample data and an SChunk
        >>> data = np.arange(400 * 1000, dtype=np.int32)
        >>> cparams = blosc2.CParams(typesize=4)
        >>> schunk = blosc2.SChunk(data=data, cparams=cparams)
        >>> # Iterate over chunks using the iterchunks method
        >>> for chunk in schunk.iterchunks(dtype=np.int32):
        ...     print(f"Chunk shape: {chunk.shape}")
        ...     print(f"First 5 elements of chunk: {chunk[:5]}")
        Chunk shape: (400000,)
        First 5 elements of chunk: [0 1 2 3 4]
        """
        out = np.empty(self.chunkshape, dtype)
        for i in range(0, len(self), self.chunkshape):
            self.get_slice(i, i + self.chunkshape, out)
            yield out

    def iterchunks_info(
        self,
    ) -> Iterator[
        NamedTuple(
            "info",
            nchunk=int,
            cratio=float,
            special=blosc2.SpecialValue,
            repeated_value=bytes | None,
            lazychunk=bytes,
        )
    ]:
        """
        Iterate over the chunks of the SChunk, providing info on index and special values.

        Yields
        ------
        info: namedtuple
            A namedtuple with the following fields:

                nchunk: int
                    The index of the chunk.
                cratio: float
                    The compression ratio of the chunk.
                special: :class:`~blosc2.SpecialValue`
                    The special value enum of the chunk; if 0, the chunk is not special.
                repeated_value: bytes or None
                    The repeated value for the chunk; if not SpecialValue.VALUE, it is None.
                lazychunk: bytes
                    A buffer with the complete lazy chunk.

        Examples
        --------
        >>> import blosc2
        >>> import numpy as np
        >>> # Create sample data and an SChunk
        >>> data = np.arange(400 * 1000, dtype=np.int32)
        >>> cparams = blosc2.CParams(typesize=4)
        >>> schunk = blosc2.SChunk(data=data, cparams=cparams)
        >>> # Iterate over chunks and print detailed information
        >>> for chunk_info in schunk.iterchunks_info():  # doctest: +ELLIPSIS
        ...     print(f"Chunk index: {chunk_info.nchunk}")
        ...     print(f"Compression ratio: {chunk_info.cratio:.2f}")
        ...     print(f"Special value: {chunk_info.special.name}")
        ...     print(f"Repeated value: {chunk_info.repeated_value[:10] if chunk_info.repeated_value else None}")
        Chunk index: 0
        Compression ratio: ...
        Special value: NOT_SPECIAL
        Repeated value: None
        """
        ChunkInfo = namedtuple("ChunkInfo", ["nchunk", "cratio", "special", "repeated_value", "lazychunk"])
        for nchunk in range(self.nchunks):
            lazychunk = self.get_lazychunk(nchunk)
            # Blosc2 flags are encoded at the end of the header
            # (see https://github.com/Blosc/c-blosc2/blob/main/README_CHUNK_FORMAT.rst)
            is_special = (lazychunk[31] & 0x70) >> 4
            special = SpecialValue(is_special)
            # The special value is encoded at the end of the header
            repeated_value = lazychunk[32:] if special == SpecialValue.VALUE else None
            # Compression ratio (nbytes and cbytes are little-endian)
            cratio = (
                np.frombuffer(lazychunk[4:8], dtype="<i4")[0]
                / np.frombuffer(lazychunk[12:16], dtype="<i4")[0]
            )
            yield ChunkInfo(nchunk, cratio, special, repeated_value, lazychunk)

    def postfilter(self, input_dtype: np.dtype, output_dtype: np.dtype = None) -> None:
        """Decorator to set a function as a postfilter.

        The postfilter function will be executed each time after decompressing
        blocks of data. It will receive three parameters:

        * the input `ndarray` to be read from
        * the output `ndarray` to be filled out
        * the offset inside the `SChunk` instance where the corresponding block begins (see example below).

        Parameters
        ----------
        input_dtype: np.dtype
            Data type of the input that will receive the postfilter function.
        output_dtype: np.dtype
            Data type of the output that will receive and fill the postfilter function.
            If None (default) it will be set to :paramref:`input_dtype`.

        Returns
        -------
        out: None

        Notes
        -----
        * `nthreads` must be 1 when decompressing.

        * The :paramref:`input_dtype` itemsize must be the same as the
          :paramref:`output_dtype` itemsize, and the typesize of the chunks:
          decompressing a chunk with another typesize fails.

        See Also
        --------
        :meth:`remove_postfilter`
        :meth:`prefilter`

        Examples
        --------
        .. code-block:: python

            # Create SChunk
            input_dtype = np.dtype(np.int64)
            cparams = blosc2.CParams(typesize=input_dtype.itemsize)
            dparams = blosc2.DParams(nthreads=1)
            schunk = blosc2.SChunk(
                chunksize=20_000 * input_dtype.itemsize, cparams=cparams, dparams=dparams
            )


            # Create postfilter and associate it to the schunk
            @schunk.postfilter(input_dtype)
            def postfilter(input, output, offset):
                output[:] = offset + np.arange(input.size)
        """

        def initialize(func):
            super(SChunk, self)._set_postfilter(func, input_dtype, output_dtype)

            def exec_func(*args):
                func(*args)

            return exec_func

        return initialize

    def remove_postfilter(self, func_name: str, _new_ctx: bool = True) -> None:
        """Remove the postfilter from the `SChunk` instance.

        Parameters
        ----------
        func_name: str
            The name of the postfilter function to remove.

        Returns
        -------
        out: None

        Examples
        --------
        >>> import blosc2
        >>> import numpy as np
        >>> dtype = np.dtype(np.int32)
        >>> cparams = blosc2.CParams(typesize=dtype.itemsize)
        >>> dparams = blosc2.DParams(nthreads=1)
        >>> data = np.arange(500, dtype=np.int32)
        >>> schunk = blosc2.SChunk(data=data, cparams=cparams, dparams=dparams)
        >>> # Define the postfilter function
        >>> @schunk.postfilter(dtype)
        ... def postfilter(input, output, offset):
        ...     output[:] = input + offset + np.arange(input.size)
        >>> out = np.empty(data.size, dtype=dtype)
        >>> schunk.get_slice(out=out)
        >>> print(f"Data slice with postfilter applied (first 8 elements): {out[:8]}")
        Data slice with postfilter applied (first 8 elements): [ 0  2  4  6  8 10 12 14]
        >>> schunk.remove_postfilter('postfilter')
        >>> retrieved_data = np.empty(data.size, dtype=dtype)
        >>> schunk.get_slice(out=retrieved_data)
        >>> print(f"Original data (first 8 elements): {retrieved_data[:8]}")
        Original data (first 8 elements): [0 1 2 3 4 5 6 7]
        """
        return super().remove_postfilter(func_name)

    def filler(self, inputs_tuple: tuple[tuple], schunk_dtype: np.dtype, nelem: int | None = None) -> None:
        """Decorator to set a filler function.

        This function will fill :paramref:`self` according to :paramref:`nelem`.
        It will receive three parameters: a tuple with the inputs as `ndarrays`
        from which to read, the `ndarray` to fill :paramref:`self` and the
        offset inside the `SChunk` instance where the corresponding block
        begins (see example below).

        Parameters
        ----------
        inputs_tuple: tuple of tuples
            Tuple containing a tuple for each argument that the function will receive, along with their
            corresponding np.dtype.
            Supported operand types are :ref:`SChunk`, `ndarray` and
            Python scalars.
        schunk_dtype: np.dtype
            The data type to use to fill :paramref:`self`.
        nelem: int
            Number of elements to append to :paramref:`self`. If None (default) it
            will be the number of elements from the operands.

        Returns
        -------
        out: None

        Notes
        -----
        * Compression `nthreads` must be 1 when using this.
        * The :paramref:`schunk_dtype` itemsize must be the typesize of the SChunk.
        * This does not need to be removed from the created `SChunk` instance.

        See Also
        --------
        :meth:`prefilter`

        Examples
        --------
        .. code-block:: python

            # Set the compression and decompression parameters
            schunk_dtype = np.dtype(np.float64)
            cparams = blosc2.CParams(typesize=schunk_dtype.itemsize, nthreads=1)
            # Create empty SChunk
            schunk = blosc2.SChunk(chunksize=20_000 * schunk_dtype.itemsize, cparams=cparams)

            # Create operands
            op_dtype = np.dtype(np.int32)
            data = np.full(20_000 * 3, 12, dtype=op_dtype)
            schunk_op = blosc2.SChunk(chunksize=20_000 * op_dtype.itemsize, data=data)


            # Create filler
            @schunk.filler(((schunk_op, op_dtype), (np.e, np.float32)), schunk_dtype)
            def filler(inputs_tuple, output, offset):
                output[:] = inputs_tuple[0] - inputs_tuple[1]

        """

        def initialize(func):
            if self.nbytes != 0:
                raise ValueError("Cannot apply a filler to a non empty SChunk")
            nelem_ = blosc2_ext.nelem_from_inputs(inputs_tuple, nelem)
            super(SChunk, self)._set_filler(func, id(inputs_tuple), schunk_dtype)
            try:
                chunksize = self.chunksize
                written_nbytes = 0
                nbytes = nelem_ * self.typesize
                while written_nbytes < nbytes:
                    chunk = np.zeros(chunksize // self.typesize, dtype=schunk_dtype)
                    self.append_data(chunk)
                    written_nbytes += chunksize
                    if (nbytes - written_nbytes) < self.chunksize:
                        chunksize = nbytes - written_nbytes
            finally:
                # Also after a failed append: the filler only keeps the id of inputs_tuple
                self.remove_prefilter(func.__name__)

            def exec_func(*args):
                func(*args)

            return exec_func

        return initialize

    def prefilter(self, input_dtype: np.dtype, output_dtype: np.dtype = None) -> None:
        """Decorator to set a function as a prefilter.

        This function will be executed each time before compressing the data.
        It will receive three parameters:

        * The actual data as a `ndarray` from which to read,
        * The `ndarray` to be filled,
        * The offset inside the `SChunk` instance where the corresponding block begins (see example below).

        Parameters
        ----------
        input_dtype: np.dtype
            Data type of the input that will be processed the prefilter function.
        output_dtype: np.dtype, optional
            Data type of the output that will be filled by the prefilter function.
            If None (default), it will be the same as :paramref:`input_dtype`.

        Returns
        -------
        out: None

        Notes
        -----
        * `nthreads` must be 1 when compressing.

        * The :paramref:`input_dtype` itemsize must be the same as the
          :paramref:`output_dtype` itemsize, and the typesize of the SChunk:
          compressing with another typesize fails.

        See Also
        --------
        :meth:`remove_prefilter`
        :meth:`postfilter`
        :meth:`filler`

        Examples
        --------
        .. code-block:: python

            # Set the compression and decompression parameters
            input_dtype = np.dtype(np.int32)
            output_dtype = np.dtype(np.float32)
            cparams = blosc2.CParams(typesize=output_dtype.itemsize, nthreads=1)
            # Create schunk
            schunk = blosc2.SChunk(chunksize=200 * 1000 * input_dtype.itemsize, cparams=cparams)


            # Set prefilter with decorator
            @schunk.prefilter(input_dtype, output_dtype)
            def prefilter(input, output, offset):
                output[:] = input - np.pi
        """

        def initialize(func):
            super(SChunk, self)._set_prefilter(func, input_dtype, output_dtype)

            def exec_func(*args):
                func(*args)

            return exec_func

        return initialize

    def remove_prefilter(self, func_name: str, _new_ctx: bool = True) -> None:
        """Remove the prefilter from the `SChunk` instance.

        Parameters
        ----------
        func_name: str
            Name of the prefilter function.

        Returns
        -------
        out: None

        Examples
        --------
        >>> import blosc2
        >>> import numpy as np
        >>> dtype = np.dtype(np.int32)
        >>> cparams = blosc2.CParams(typesize=dtype.itemsize, nthreads=1)
        >>> data = np.arange(1000, dtype=np.int32)
        >>> output_dtype = np.float32
        >>> schunk = blosc2.SChunk(cparams=cparams)
        >>> # Define the prefilter function
        >>> @schunk.prefilter(dtype, output_dtype)
        ... def prefilter(input, output, offset):
        ...     output[:] = input - np.pi
        >>> schunk[:1000] = data
        >>> # Retrieve and convert compressed data with the prefilter to a NumPy array.
        >>> compressed_array_with_filter = np.frombuffer(schunk.get_slice(), dtype=output_dtype)
        >>> print(f"Compressed data with prefilter applied (first 8 elements): {compressed_array_with_filter[:8]}")
        Compressed data with prefilter applied (first 8 elements): [-3.1415927  -2.1415927  -1.1415926  -0.14159265  0.8584073   1.8584074
          2.8584073   3.8584073 ]
        >>> schunk.remove_prefilter('prefilter')
        >>> schunk[:1000] = data
        >>> compressed_array_without_filter = np.frombuffer(schunk.get_slice(), dtype=dtype)
        >>> print(f"Compressed data without prefilter (first 8 elements): {compressed_array_without_filter[:8]}")
        Compressed data without prefilter (first 8 elements): [0 1 2 3 4 5 6 7]
        """
        return super().remove_prefilter(func_name)

    def __dealloc__(self):
        super().__dealloc__()


def _meta_from_store(urlpath, offset):
    """Try to read the SChunk meta from a store path (b2e, b2d, or b2z)."""

    def _open_meta(path, off=0):
        try:
            return blosc2.blosc2_ext.open(path, mode="r", offset=off).meta
        except Exception:
            return None

    if urlpath.endswith(".b2e") and offset == 0:
        return _open_meta(urlpath)
    if os.path.isdir(urlpath):
        embed_path = os.path.join(urlpath, "embed.b2e")
        if os.path.exists(embed_path):
            return _open_meta(embed_path)
    if os.path.isfile(urlpath) and not urlpath.endswith(".b2e"):
        try:
            # NB: io.open is the *builtin* open — the module-level blosc2.open
            # shadows the builtin here, and calling it would recurse.
            with builtins.open(urlpath, "rb") as f, zipfile.ZipFile(f) as zf:
                for info in zf.infolist():
                    if info.filename == "embed.b2e":
                        f.seek(info.header_offset)
                        local_header = f.read(30)
                        filename_len = int.from_bytes(local_header[26:28], "little")
                        extra_len = int.from_bytes(local_header[28:30], "little")
                        data_offset = info.header_offset + 30 + filename_len + extra_len
                        return _open_meta(urlpath, data_offset)
        except Exception:
            pass
    return None


def _open_local_treestore(urlpath, mode, deserialize, **kwargs):
    from blosc2.tree_store import TreeStore, TreeStorePython

    if not urlpath.endswith((".b2d", ".b2z")) and kwargs.get("_c_api", True):
        # Legacy CTable containers may use .b2t or extensionless directories.
        # Inspect them read-only before selecting their Python-only storage backend.
        with TreeStorePython(urlpath, mode="r", deserialize=deserialize) as probe:
            manifest = _read_treestore_root_manifest(probe)
        if manifest is not None and manifest["kind"] == "ctable":
            kwargs["_c_api"] = False
    return TreeStore(urlpath, mode=mode, deserialize=deserialize, **kwargs)


def _store_from_extension(urlpath, mode, offset, *, deserialize=DeserializeMode.SAFE, **kwargs):
    """Dispatch to the right store constructor based on file extension."""
    if urlpath.endswith(".b2d"):
        if offset != 0:
            raise ValueError("Offset must be 0 for DictStore")
        from blosc2.dict_store import DictStore

        return DictStore(urlpath, mode=mode, deserialize=deserialize, **kwargs)
    if urlpath.endswith(".b2z"):
        if offset != 0:
            raise ValueError("Offset must be 0 for TreeStore")
        return _open_local_treestore(urlpath, mode, deserialize, **kwargs)
    if urlpath.endswith(".b2e"):
        if offset != 0:
            raise ValueError("Offset must be 0 for EmbedStore")
        from blosc2.embed_store import EmbedStore

        return EmbedStore(urlpath, mode=mode, deserialize=deserialize, **kwargs)
    return None


def _resolve_store_alias(urlpath):
    if os.path.exists(urlpath) or urlpath.endswith((".b2d", ".b2z", ".b2e")):
        return urlpath
    for suffix in (".b2d", ".b2z", ".b2e"):
        candidate = urlpath + suffix
        if os.path.exists(candidate):
            return candidate
    return urlpath


def _open_special_store(urlpath, mode, offset, *, deserialize=DeserializeMode.SAFE, **kwargs):
    # Meta-based detection has priority over extension
    schunk_meta = _meta_from_store(urlpath, offset)
    if schunk_meta is not None:
        if "b2remote_store" in schunk_meta:
            if offset != 0:
                raise ValueError("Offset must be 0 for RemoteStore")
            from blosc2.remote_store import RemoteStore

            return RemoteStore._open_artifact(urlpath, mode=mode, **kwargs)
        # No "b2embed" check: the embed.b2e of a .b2d/.b2z written by python-blosc2
        # <= 4.0.0 carries that marker too (b2dict and b2tree came in 4.1.0), so it
        # does not tell the store type.  Those stores and .b2e files go by extension.
        if "b2dict" in schunk_meta:
            if offset != 0:
                raise ValueError("Offset must be 0 for DictStore")
            from blosc2.dict_store import DictStore

            return DictStore(urlpath, mode=mode, deserialize=deserialize, **kwargs)
        if "b2tree" in schunk_meta:
            if offset != 0:
                raise ValueError("Offset must be 0 for TreeStore")
            return _open_local_treestore(urlpath, mode, deserialize, **kwargs)
        if urlpath.endswith((".b2d", ".b2z")) and kwargs.get("_c_api", True):
            # Legacy stores predate the b2dict/b2tree markers and still require
            # the Python index implementation to open read/write safely.
            kwargs["_c_api"] = False

    return _store_from_extension(urlpath, mode, offset, deserialize=deserialize, **kwargs)


def _set_default_dparams(kwargs):
    dparams = kwargs.get("dparams")
    if dparams is None:
        # Use multiple threads for decompression by default, unless we are in WASM
        # (does not support threads).  The only drawback for using multiple threads
        # is that access time will be slower because of the overhead of spawning threads
        # (but could be fixed in the future with more intelligent thread pools).
        dparams = (
            blosc2.DParams(nthreads=blosc2.nthreads) if not blosc2.IS_WASM else blosc2.DParams(nthreads=1)
        )
        kwargs["dparams"] = dparams
    if blosc2.IS_WASM:
        dparams = kwargs.get("dparams")
        if isinstance(dparams, blosc2.DParams) and dparams.nthreads != 1:
            dparams = asdict(dparams)
            dparams["nthreads"] = 1
            kwargs["dparams"] = dparams
        elif isinstance(dparams, dict) and dparams.get("nthreads", 1) != 1:
            dparams = dparams.copy()
            dparams["nthreads"] = 1
            kwargs["dparams"] = dparams


def _reconstruct_legacy_proxy(proxy_cache, proxy_src):
    source_kind = proxy_src.get("source_kind")
    if source_kind == "b2z":
        src = blosc2.B2ZNDSource(proxy_src["urlpath"], proxy_src["dataset"])
        return blosc2.Proxy(src, _cache=proxy_cache, _refresh_source=False)
    if source_kind == "fsspec":
        src = blosc2.FsspecNDSource(proxy_src["urlpath"])
        return blosc2.Proxy(src, _cache=proxy_cache, _refresh_source=False)
    if source_kind == "zarr":
        src = blosc2.ZarrNDSource(
            proxy_src["urlpath"], blocks=proxy_cache.blocks, cparams=proxy_cache.cparams
        )
        return blosc2.Proxy(src, _cache=proxy_cache, _refresh_source=False)
    if source_kind == "hdf5":
        hdf5_index = None
        raw_index = getattr(proxy_cache, "schunk", proxy_cache).vlmeta.get("hdf5-index")
        if raw_index is not None:
            try:
                import ujson as json_mod
            except ImportError:
                import json as json_mod
            hdf5_index = json_mod.loads(blosc2.decompress(raw_index).decode("utf-8"))
        src = blosc2.HDF5NDSource(
            proxy_src["urlpath"],
            proxy_src["dataset"],
            hdf5_index=hdf5_index,
            blocks=proxy_cache.blocks,
            cparams=proxy_cache.cparams,
        )
        return blosc2.Proxy(src, _cache=proxy_cache, _refresh_source=False)
    if source_kind == "caterva2":
        src = blosc2.C2Array(proxy_src["urlpath"][0], proxy_src["urlpath"][1], proxy_src["urlpath"][2])
        return blosc2.Proxy(src, _cache=proxy_cache, _refresh_source=False)
    if proxy_src["local_abspath"] is not None:
        source_path = proxy_src["local_abspath"]
        # Older FsspecNDSource caches recorded their URL in the field that
        # otherwise names a local source. Preserve those caches while
        # restoring their lazy byte-range behavior.
        if source_kind is None and is_fsspec_url(source_path):
            src = blosc2.FsspecNDSource(source_path)
        else:
            src = blosc2.open(source_path, mode="r")
        return blosc2.Proxy(src, _cache=proxy_cache, _refresh_source=False)
    elif proxy_src["urlpath"] is not None:
        src = blosc2.C2Array(proxy_src["urlpath"][0], proxy_src["urlpath"][1], proxy_src["urlpath"][2])
        return blosc2.Proxy(src, _cache=proxy_cache)
    elif not proxy_src["caterva2_env"]:
        raise RuntimeError("Could not find the source when opening a Proxy")
    return None


def process_opened_object(res, *, deserialize=DeserializeMode.SAFE):
    deserialize = normalize_deserialize(deserialize)
    set_deserialize(res, deserialize)
    meta = getattr(res, "schunk", res).meta
    # All the metalayer names at once, instead of one locked call per check below.  Names that are not
    # UTF-8 (the C API allows them) cannot be listed: then the checks go one by one.
    try:
        names = meta.keys()
    except UnicodeDecodeError:
        names = meta
    if "proxy-source" in names:
        if deserialize is DeserializeMode.SAFE:
            raise UnsafeDeserializationError("proxy")
        proxy = _reconstruct_legacy_proxy(res, meta["proxy-source"])
        if proxy is not None:
            return proxy

    if "b2o" in names:
        if isinstance(meta["b2o"], dict) and meta["b2o"].get("kind") == "lazyudf":
            raise blosc2.UnsupportedLegacyRecipeError()
        if deserialize is DeserializeMode.SAFE and (
            not isinstance(meta["b2o"], dict) or meta["b2o"].get("kind") not in {"menudet", "lazyexpr"}
        ):
            marker = meta["b2o"]
            kind = marker.get("kind", "b2o") if isinstance(marker, dict) else "b2o"
            raise UnsafeDeserializationError(str(kind))
        return blosc2.open_b2object(res)

    if "listarray" in names:
        from blosc2.list_array import ListArray

        return ListArray(_from_schunk=getattr(res, "schunk", res))

    if "vlarray" in names:
        from blosc2.objectarray import ObjectArray

        return ObjectArray(_from_schunk=getattr(res, "schunk", res))

    if "batcharray" in names:
        from blosc2.batch_array import BatchArray

        return BatchArray(_from_schunk=getattr(res, "schunk", res))

    if isinstance(res, blosc2.NDArray) and "LazyArray" in names:
        if meta["LazyArray"] == 1:
            raise blosc2.UnsupportedLegacyRecipeError()
        if deserialize is DeserializeMode.SAFE:
            raise UnsafeDeserializationError("LazyArray")
        return blosc2.open_lazyarray(res)
    else:
        return res


def _read_treestore_root_manifest(store):
    try:
        meta_obj = store["/_meta"]
    except KeyError:
        return None

    if not isinstance(meta_obj, blosc2.SChunk):
        raise ValueError("TreeStore root manifest '/_meta' must be an SChunk.")

    vlmeta = meta_obj.vlmeta
    try:
        kind = vlmeta["kind"]
    except KeyError as exc:
        raise ValueError("TreeStore root manifest is missing required field 'kind'.") from exc
    try:
        version = vlmeta["version"]
    except KeyError as exc:
        raise ValueError("TreeStore root manifest is missing required field 'version'.") from exc

    if isinstance(kind, bytes):
        kind = kind.decode()
    if not isinstance(kind, str):
        raise ValueError("TreeStore root manifest field 'kind' must be a string.")
    if not isinstance(version, int):
        raise ValueError("TreeStore root manifest field 'version' must be an integer.")

    return {"kind": kind, "version": version, "meta": meta_obj}


def _open_treestore_root_object(store, urlpath, mode):
    manifest = _read_treestore_root_manifest(store)
    if manifest is None:
        return store

    if manifest["kind"] == "ctable":
        if mode not in {"r", "a"}:
            return store
        from blosc2.tree_store import TreeStorePython

        if not isinstance(store, TreeStorePython):
            # CTable still depends on the Python TreeStore's storage internals.
            deserialize, mmap_mode = store.deserialize, store.mmap_mode
            store.close()
            store = blosc2.TreeStore(
                urlpath, mode=mode, deserialize=deserialize, mmap_mode=mmap_mode, _c_api=False
            )
        return blosc2.CTable._open_from_existing_filestore(urlpath, mode=mode, store=store)

    return store


def _finalize_special_open(special, urlpath, mode):
    if special is None:
        return None
    if isinstance(special, blosc2.TreeStore):
        return _open_treestore_root_object(special, urlpath, mode)
    return special


def _remote_cache_options(kwargs: dict) -> tuple[str | pathlib.Path | None, str | pathlib.Path | None]:
    """Pop the public remote-cache options, including the deprecated alias."""
    legacy_present = "cache_storage" in kwargs
    cache_storage = kwargs.pop("cache_storage", None)
    cache_dir = kwargs.pop("cache_dir", None)
    cache_path = kwargs.pop("cache_path", None)

    if legacy_present:
        warnings.warn(
            "cache_storage is deprecated; use cache_dir instead",
            DeprecationWarning,
            stacklevel=4,
        )

    selected = [value for value in (cache_storage, cache_dir, cache_path) if value is not None]
    if len(selected) > 1:
        raise ValueError("cache_storage, cache_dir, and cache_path are mutually exclusive")
    return (cache_dir if cache_dir is not None else cache_storage), cache_path


def _validate_fsspec_source_format(source_format, lazy):
    if source_format not in {None, "blosc2", "zarr", "hdf5", "b2z"}:
        raise ValueError("source_format must be None, 'blosc2', 'zarr', 'hdf5', or 'b2z'")
    if source_format == "zarr" and not lazy:
        raise NotImplementedError("Zarr sources require lazy=True")
    if source_format == "hdf5" and not lazy:
        raise ValueError("HDF5 sources require lazy=True")


def _remote_array_options(
    kwargs,
    cache_dir,
    cache_path,
    max_concurrency,
    *,
    lazy=False,
    storage_options=None,
    source_format=None,
    assume_immutable=True,
    dataset=None,
    hdf5_index=None,
    local_source=False,
):
    """Return the explicit RemoteArray options, or None when remote access was not requested."""
    policy_present = "cache_policy" in kwargs
    limit_present = "max_cache_bytes" in kwargs
    if not lazy and not policy_present and not limit_present:
        return None
    policy = kwargs.pop("cache_policy", None)
    limit = kwargs.pop("max_cache_bytes", None)
    if not policy_present:
        if cache_dir is not None or cache_path is not None:
            policy = blosc2.CachePolicy.DISK
        elif lazy:
            policy = blosc2.CachePolicy.MEMORY
        else:
            policy = blosc2.CachePolicy.NONE
    options = {
        "cache_policy": policy,
        "cache_dir": cache_dir,
        "cache_path": cache_path,
        "max_concurrency": max_concurrency,
        "assume_immutable": assume_immutable,
    }
    if limit_present:
        options["max_cache_bytes"] = limit
    if storage_options is not None:
        options["storage_options"] = storage_options
    if source_format is not None:
        options["source_format"] = source_format
    if dataset is not None:
        options["dataset"] = dataset
    if hdf5_index is not None:
        options["hdf5_index"] = hdf5_index
    if local_source:
        options["_local_source"] = True
    return options


def _validate_c2_urlpath_options(kwargs: dict):
    if kwargs.pop("dataset", None) is not None:
        raise ValueError("dataset is not supported for Caterva2 inputs")
    if kwargs.pop("hdf5_index", None) is not None:
        raise ValueError("hdf5_index is not supported for Caterva2 inputs")
    source_format = kwargs.pop("source_format", None)
    if source_format not in {None, "blosc2", "zarr", "hdf5"}:
        raise ValueError("source_format must be None, 'blosc2', 'zarr', or 'hdf5'")
    if source_format is not None:
        raise ValueError("source_format is not supported for Caterva2 URLPath inputs")


def _open_non_lazy_c2(
    urlpath, immutable_present, remote_array_options, cache_dir, cache_path, max_concurrency
):
    if immutable_present:
        raise NotImplementedError("assume_immutable requires lazy=True")
    if remote_array_options is not None:
        raise NotImplementedError("cache_policy and max_cache_bytes require lazy=True")
    if cache_dir is not None or cache_path is not None:
        raise NotImplementedError("cache_dir and cache_path for a Caterva2 array require lazy=True")
    if max_concurrency is not None:
        raise NotImplementedError("max_concurrency is only supported with lazy=True")
    metadata = blosc2.c2array.info(urlpath.path, urlpath.urlbase, auth_token=urlpath.auth_token)
    if "shape" not in metadata or "dtype" not in metadata:
        raise NotImplementedError("Caterva2 group/table access requires lazy=True")
    return blosc2.C2Array(
        urlpath.path, urlbase=urlpath.urlbase, auth_token=urlpath.auth_token, _meta=metadata
    )


def _open_c2_urlpath(urlpath: blosc2.URLPath, mode: str, offset: int, kwargs: dict):  # noqa: C901
    """Discover and open a Caterva2 array, group, or CTable."""
    if mode != "r":
        raise NotImplementedError(f"Caterva2 arrays can only be opened with mode='r', not {mode!r}")
    if offset != 0:
        raise NotImplementedError("offset is not supported for Caterva2 arrays")

    cache_dir, cache_path = _remote_cache_options(kwargs)
    shared_cache = kwargs.pop("shared_cache", False)
    max_concurrency = kwargs.pop("max_concurrency", None)
    immutable_present = "assume_immutable" in kwargs
    assume_immutable = kwargs.pop("assume_immutable", True)
    _validate_c2_urlpath_options(kwargs)
    lazy = kwargs.pop("lazy", None)
    lazy = _resolve_lazy(lazy, None, None, "")
    remote_array_options = _remote_array_options(
        kwargs, cache_dir, cache_path, max_concurrency, lazy=lazy, assume_immutable=assume_immutable
    )
    requested = [key for key, value in kwargs.items() if value is not None]
    if requested:
        raise NotImplementedError(f"{', '.join(requested)} is not supported for Caterva2 arrays")

    if not lazy:
        return _open_non_lazy_c2(
            urlpath, immutable_present, remote_array_options, cache_dir, cache_path, max_concurrency
        )

    if shared_cache:
        if cache_dir is None:
            raise ValueError("shared_cache=True requires cache_dir")
        if remote_array_options["cache_policy"] is not blosc2.CachePolicy.DISK:
            raise ValueError("shared_cache=True requires cache_policy=CachePolicy.DISK")
        if remote_array_options["assume_immutable"] is not True:
            raise ValueError("shared_cache=True requires assume_immutable=True")
    metadata = blosc2.c2array.info(urlpath.path, urlpath.urlbase, auth_token=urlpath.auth_token)
    from blosc2.remote_store import RemoteDiscovery

    kind = RemoteDiscovery._caterva2_kind(metadata)
    if kind == "file":
        if remote_array_options.get("assume_immutable") is not True:
            raise ValueError("RemoteFile requires assume_immutable=True")
        if cache_path is not None or shared_cache or max_concurrency is not None:
            raise NotImplementedError(
                "RemoteFile uses cache_dir; shared_cache and max_concurrency are unsupported"
            )
        options = {
            key: remote_array_options[key]
            for key in ("cache_policy", "max_cache_bytes")
            if key in remote_array_options
        }
        with blosc2.RemoteStore(
            urlpath, cache_dir=cache_dir, _allow_array_root=True, _root_info=metadata, **options
        ) as store:
            return store[""]
    if kind == "group":
        if cache_path is not None:
            raise ValueError("Caterva2 groups use cache_dir, not cache_path")
        store_options = {"cache_policy": remote_array_options["cache_policy"]}
        if "max_cache_bytes" in remote_array_options:
            store_options["max_cache_bytes"] = remote_array_options["max_cache_bytes"]
        if shared_cache:
            if cache_dir is None:
                raise ValueError("shared_cache=True requires cache_dir")
            return blosc2.RemoteStore.with_sparse_cache(
                urlpath, cache_dir, **{k: v for k, v in store_options.items() if k != "cache_policy"}
            )
        return blosc2.RemoteStore(
            urlpath,
            cache_dir=cache_dir,
            _root_info=metadata,
            **store_options,
        )
    if kind == "ctable":
        if cache_path is not None:
            raise ValueError("Caterva2 tables use cache_dir, not cache_path")
        table_options = {}
        if "max_cache_bytes" in remote_array_options:
            table_options["max_cache_bytes"] = remote_array_options["max_cache_bytes"]
        if shared_cache:
            if cache_dir is None:
                raise ValueError("shared_cache=True requires cache_dir")
            return blosc2.RemoteCTable.with_sparse_cache(
                urlpath,
                cache_dir,
                **table_options,
                max_concurrency=max_concurrency or 8,
            )
        return blosc2.RemoteCTable(
            urlpath,
            cache_policy=remote_array_options["cache_policy"],
            cache_dir=cache_dir,
            max_concurrency=max_concurrency or 8,
            **table_options,
        )
    source = blosc2.C2Array(
        urlpath.path,
        urlbase=urlpath.urlbase,
        auth_token=urlpath.auth_token,
        _meta=metadata,
    )
    return blosc2.RemoteArray(source, _shared_cache=shared_cache, **remote_array_options)


def _validate_fsspec_lazy_options(urlpath: str, source_format, dataset, lazy: bool):
    if dataset is not None and not lazy:
        raise NotImplementedError("dataset access currently requires lazy=True")
    _validate_fsspec_source_format(source_format, lazy)
    if dataset is not None and source_format not in {None, "hdf5", "zarr", "b2z"}:
        raise ValueError("dataset is only supported for HDF5 and Zarr sources or B2Z archives")
    parsed = urlsplit(urlpath)
    url_path_str = f"{parsed.netloc}/{parsed.path}" if parsed.netloc else parsed.path
    if not lazy and any(part.endswith((".h5", ".hdf5")) for part in url_path_str.split("/")):
        raise ValueError("HDF5 sources require lazy=True")


def _validate_non_lazy_fsspec_options(immutable_present, remote_array_options, cache_path, max_concurrency):
    if immutable_present:
        raise NotImplementedError("assume_immutable requires lazy=True")
    if remote_array_options is not None:
        raise NotImplementedError("cache_policy and max_cache_bytes require lazy=True")
    if cache_path is not None:
        raise NotImplementedError("cache_path is only supported with lazy=True")
    if max_concurrency is not None:
        # Nothing is fetched chunk by chunk here, so there is nothing to overlap
        raise NotImplementedError("max_concurrency is only supported with lazy=True")


def _open_localized_fsspec(localized, mode, offset, kwargs, source_format, dataset, hdf5_index, deserialize):
    """Dispatch an already-localized fsspec container with its original selection."""
    if source_format == "b2z":
        # The localized archive is a plain local TreeStore now, and an
        # explicit B2Z selection must not be guessed back from its name.
        from blosc2.tree_store import TreeStore

        return _open_treestore_root_object(
            TreeStore(localized, mode=mode, deserialize=deserialize, _c_api=kwargs.pop("_c_api", True)),
            localized,
            mode,
        )
    if dataset is not None or hdf5_index is not None:
        raise NotImplementedError("dataset and hdf5_index are only supported with lazy=True")
    return open(localized, mode, offset, deserialize=deserialize, **kwargs)


def _infer_lazy(lazy: bool, dataset, source_format, urlpath: str) -> bool:
    """Return True when the request inherently requires lazy mode."""
    if lazy:
        return True
    if dataset is not None or source_format in {"blosc2", "hdf5", "zarr"}:
        return True
    parsed = urlsplit(urlpath)
    url_path_str = f"{parsed.netloc}/{parsed.path}" if parsed.netloc else parsed.path
    return any(part.lower().endswith((".b2nd", ".h5", ".hdf5")) for part in url_path_str.split("/"))


def _resolve_lazy(lazy, dataset, source_format, urlpath):
    if lazy is not None and not isinstance(lazy, bool):
        raise TypeError("lazy must be None or a bool")
    if lazy is False and (dataset is not None or source_format in {"hdf5", "zarr"}):
        raise NotImplementedError("dataset access currently requires lazy=True")
    return _infer_lazy(False, dataset, source_format, urlpath) if lazy is None else lazy


def _resolve_fsspec_format(urlpath, dataset, source_format, hdf5_index):
    """Infer the container format; an explicit HDF5 index forces HDF5."""
    urlpath, parsed_dataset, detected_format = parse_container_url(urlpath, dataset)
    if dataset is None:
        dataset = parsed_dataset
    if source_format is None:
        source_format = detected_format
    if hdf5_index is not None:
        if source_format not in {None, "hdf5"}:
            raise ValueError("hdf5_index is only supported for HDF5 sources")
        source_format = "hdf5"
    return urlpath, dataset, source_format


def _open_shared_remote(urlpath, source_format, options):
    """Open remote arrays or containers through a process-shared sparse cache."""
    if options["cache_dir"] is None:
        raise ValueError("shared_cache=True requires cache_dir")
    if options["cache_policy"] is not blosc2.CachePolicy.DISK:
        raise ValueError("shared_cache=True requires cache_policy=CachePolicy.DISK")
    if options["assume_immutable"] is not True:
        raise ValueError("shared_cache=True requires assume_immutable=True")
    if source_format not in {"b2z", "hdf5", "zarr"}:
        return blosc2.RemoteArray(urlpath, _shared_cache=True, **options)
    store_options = {
        key: value
        for key, value in options.items()
        if key in {"dataset", "storage_options", "max_cache_bytes"}
    }
    with blosc2.RemoteStore.with_sparse_cache(
        urlpath,
        options["cache_dir"],
        _source_format=source_format,
        _hdf5_index=options.get("hdf5_index"),
        **store_options,
    ) as store:
        result = store[""]
        concurrency = options["max_concurrency"]
        if concurrency is not None:
            if isinstance(result, blosc2.RemoteCTable):
                result.max_concurrency = concurrency
            elif isinstance(result, blosc2.RemoteArray):
                result.src.max_concurrency = concurrency
            else:
                result.close()
                raise NotImplementedError("max_concurrency is only supported for remote arrays and tables")
        return result


def _open_lazy_remote(urlpath, source_format, options, shared_cache=False):
    if shared_cache:
        return _open_shared_remote(urlpath, source_format, options)
    if source_format == "b2z":
        return _open_remote_b2z(urlpath, options)
    if source_format == "hdf5":
        return _open_remote_hdf5(urlpath, options)
    if source_format == "zarr":
        try:
            return blosc2.RemoteArray(urlpath, **options)
        except ValueError as exc:
            if "is a Zarr group" not in str(exc):
                raise
            if options["cache_path"] is not None:
                raise NotImplementedError("Zarr groups use cache_dir, not cache_path") from exc
        store_options = {
            key: value
            for key, value in options.items()
            if key in {"dataset", "storage_options", "cache_dir", "cache_policy", "max_cache_bytes"}
        }
        with blosc2.RemoteStore(
            urlpath,
            _allow_array_root=True,
            _allow_local_source=options.get("_local_source", False),
            _source_format="zarr",
            **store_options,
        ) as store:
            result = store[""]
            if options["max_concurrency"] is not None:
                if not isinstance(result, blosc2.RemoteArray):
                    result.close()
                    raise NotImplementedError(
                        "max_concurrency is only supported for remote arrays and tables"
                    )
                result.src.max_concurrency = options["max_concurrency"]
            return result
    return blosc2.RemoteArray(urlpath, **options)


def _normalize_open_source_path(urlpath):
    parsed = urlsplit(os.fspath(urlpath)) if isinstance(urlpath, os.PathLike) else urlsplit(urlpath)
    local_source = not is_fsspec_url(urlpath) or parsed.scheme == "file"
    if parsed.scheme == "file":
        from urllib.parse import unquote

        urlpath = os.path.abspath(unquote(parsed.path))
    if local_source and os.path.isdir(urlpath) and urlpath.endswith((".b2nd", ".b2frame", ".b2d")):
        raise NotImplementedError(
            "local source caching requires a contiguous native frame, not a sparse directory"
        )
    return urlpath, local_source


def _resolve_local_cache_lazy(local_source, cache_dir, cache_path, lazy, assume_immutable):
    if not (local_source and (cache_dir is not None or cache_path is not None)):
        return lazy
    if lazy is False:
        raise NotImplementedError("local source caches require on-demand access; omit lazy=False")
    if assume_immutable is not True:
        raise NotImplementedError("local source caches require assume_immutable=True")
    return True if lazy is None else lazy


def _open_fsspec_url(urlpath: str, mode: str, offset: int, kwargs: dict, deserialize=DeserializeMode.SAFE):
    """Open a container living behind an fsspec URL.

    Without lazy access, the whole object is fetched in one go and rebuilt in
    memory.  Combining `lazy=False` with `cache_dir` instead materializes it as
    an ordinary local path, so every format, `mmap_mode` and `offset` work.  With
    lazy access, nothing is fetched up front and each slice pulls just the chunks
    it needs, retaining them under `cache_dir` when supplied.
    """
    urlpath, local_source = _normalize_open_source_path(urlpath)
    if mode != "r":
        opener = "local cached sources" if local_source else "fsspec URLs"
        raise NotImplementedError(f"{opener} can only be opened with mode='r', not {mode!r}")

    cache_dir, cache_path = _remote_cache_options(kwargs)
    shared_cache = kwargs.pop("shared_cache", False)
    storage_options = kwargs.pop("storage_options", None)
    if local_source and storage_options is not None:
        raise ValueError("storage_options is only supported for fsspec URLs")
    source_format = kwargs.pop("source_format", None)
    dataset = kwargs.pop("dataset", None)
    hdf5_index = kwargs.pop("hdf5_index", None)
    max_concurrency = kwargs.pop("max_concurrency", None)
    immutable_present = "assume_immutable" in kwargs
    assume_immutable = kwargs.pop("assume_immutable", True)
    lazy = kwargs.pop("lazy", None)

    urlpath, dataset, source_format = _resolve_fsspec_format(urlpath, dataset, source_format, hdf5_index)

    # Local-file options require a complete local copy; cache placement alone
    # does not choose between lazy access and eager localization.
    if lazy is None and (offset != 0 or kwargs.get("mmap_mode") is not None):
        lazy = False
    if lazy is False and hdf5_index is not None:
        raise NotImplementedError("hdf5_index is only supported with lazy=True")
    if lazy is None and source_format == "b2z":
        lazy = True
    lazy = _resolve_local_cache_lazy(local_source, cache_dir, cache_path, lazy, assume_immutable)
    # Auto-infer lazy=True only when the caller left the choice unspecified.
    lazy = _resolve_lazy(lazy, dataset, source_format, urlpath)

    _validate_fsspec_lazy_options(urlpath, source_format, dataset, lazy)
    remote_array_options = _remote_array_options(
        kwargs,
        cache_dir,
        cache_path,
        max_concurrency,
        lazy=lazy,
        storage_options=storage_options,
        source_format=source_format,
        assume_immutable=assume_immutable,
        dataset=dataset,
        hdf5_index=hdf5_index,
        local_source=local_source,
    )
    if lazy:
        if offset != 0:
            raise NotImplementedError("offset is not supported with lazy=True")
        requested = [k for k, v in kwargs.items() if v is not None]
        if requested:
            raise NotImplementedError(f"{', '.join(requested)} is not supported with lazy=True")
        return _open_lazy_remote(urlpath, source_format, remote_array_options, shared_cache)

    _validate_non_lazy_fsspec_options(immutable_present, remote_array_options, cache_path, max_concurrency)

    if cache_dir is not None:
        localized = localize_fsspec_url(
            urlpath,
            cache_dir,
            storage_options=storage_options,
            suffix=".b2z" if source_format == "b2z" else "",
        )
        return _open_localized_fsspec(
            localized, mode, offset, kwargs, source_format, dataset, hdf5_index, deserialize
        )

    if source_format == "b2z":
        raise NotImplementedError(
            "Remote B2Z containers require lazy=True for on-demand access, "
            "or cache_dir= with lazy=False for explicit localization"
        )

    if offset != 0:
        raise NotImplementedError("offset on an fsspec URL requires passing cache_dir=")
    # Unset options (dparams=None and friends) are not a request for anything
    requested = [k for k, v in kwargs.items() if v is not None]
    if requested:
        raise NotImplementedError(f"{', '.join(requested)} on an fsspec URL requires passing cache_dir=")
    if urlpath.split("?", 1)[0].split("#", 1)[0].endswith(".b2d"):
        raise NotImplementedError(
            "directory containers (.b2d, sparse frames) on an fsspec URL require "
            "passing cache_dir= to fetch them locally first"
        )
    with fsspec_open(urlpath, "rb", storage_options=storage_options) as f:
        return blosc2.from_cframe(f.read(), deserialize=deserialize)


def _open_remote_b2z(urlpath, options):
    """Keep the array fast path and discover table/group nodes through RemoteStore."""
    from blosc2.b2z_source import B2ZArrayNotFoundError

    dataset = options.get("dataset")
    array_error = None
    if dataset and dataset.strip("/"):
        try:
            return blosc2.RemoteArray(urlpath, **options)
        except B2ZArrayNotFoundError as exc:
            # Tables and groups have no corresponding .b2nd member.
            array_error = exc
    if options["cache_path"] is not None:
        raise NotImplementedError("Remote tables and stores use cache_dir, not cache_path")
    if options["assume_immutable"] is not True:
        raise NotImplementedError("Remote tables and stores require assume_immutable=True")
    store_options = {
        key: value
        for key, value in options.items()
        if key in {"dataset", "storage_options", "cache_dir", "cache_policy", "max_cache_bytes"}
    }
    try:
        with blosc2.RemoteStore(
            urlpath,
            _allow_array_root=True,
            _allow_local_source=options.get("_local_source", False),
            _source_format="b2z",
            _b2z_blob=array_error.blob if array_error is not None else None,
            **store_options,
        ) as store:
            if array_error is not None:
                # Include the initial array lookup in shared transfer accounting.
                store.traffic.nbytes += array_error.traffic.nbytes
                store.traffic.requests += array_error.traffic.requests
            if options["max_concurrency"] is not None:
                _, full = store._resolve("")
                if store._owner.nodes[full][0] != "ctable":
                    raise NotImplementedError(
                        "max_concurrency is only supported for remote arrays and tables"
                    )
                return blosc2.RemoteCTable._from_owner(
                    store._owner,
                    full,
                    max_concurrency=options["max_concurrency"],
                )
            return store[""]
    except KeyError:
        if array_error is not None:
            raise array_error from None
        raise


def _open_local_hdf5(urlpath, options):
    """Use table discovery only for PyTables nodes; keep ordinary datasets on h5py."""
    import h5py

    dataset = (options.get("dataset") or "").strip("/")
    is_table = False
    is_group = False
    if dataset:
        with h5py.File(urlpath, "r") as h5file:
            node = h5file.get(dataset.strip("/"))
            is_group = isinstance(node, h5py.Group)
            is_table = isinstance(node, h5py.Dataset) and node.attrs.get("CLASS") in {"TABLE", b"TABLE"}
    if is_table or is_group or not dataset:
        if not is_table and options["max_concurrency"] is not None:
            raise NotImplementedError("max_concurrency is only supported for remote arrays and tables")
        if options["cache_path"] is not None:
            raise NotImplementedError("HDF5 tables and groups use cache_dir, not cache_path")
        if options["assume_immutable"] is not True:
            raise NotImplementedError("Local HDF5 caches require assume_immutable=True")
        store_options = {
            key: value
            for key, value in options.items()
            if key in {"dataset", "cache_dir", "cache_policy", "max_cache_bytes", "hdf5_index"}
        }
        with blosc2.RemoteStore(
            urlpath,
            _allow_array_root=True,
            _allow_local_source=options.get("_local_source", False),
            _source_format="hdf5",
            **store_options,
        ) as store:
            if is_table:
                return blosc2.RemoteCTable._from_owner(
                    store._owner,
                    dataset.strip("/"),
                    **(
                        {}
                        if options["max_concurrency"] is None
                        else {"max_concurrency": options["max_concurrency"]}
                    ),
                )
            return store[""]
    return blosc2.RemoteArray(urlpath, **options)


def _open_remote_hdf5(urlpath, options):
    """Discover HDF5 groups and PyTables tables while retaining array-only options."""
    from blosc2.hdf5_source import HDF5GroupError

    if not is_fsspec_url(urlpath):
        return _open_local_hdf5(urlpath, options)
    if options["cache_path"] is not None or options["assume_immutable"] is not True:
        return blosc2.RemoteArray(urlpath, **options)
    dataset = (options.get("dataset") or "").strip("/")
    hdf5_index = options.get("hdf5_index")
    hdf5_blob = None
    traffic = None
    cached_store = False
    if dataset and options["cache_dir"] is not None and hdf5_index is None:
        from blosc2.remote_store_cache import StoreDiskCache

        source = blosc2.RemoteStore._cache_source(urlpath, dataset, "hdf5", options.get("storage_options"))
        cached_store = (
            StoreDiskCache.path_for(options["cache_dir"], source) / "active_generation.json"
        ).exists()
    if dataset and not cached_store:
        try:
            array = blosc2.RemoteArray(urlpath, _defer_cache=True, **options)
        except HDF5GroupError as exc:
            hdf5_index, hdf5_blob, traffic = exc.index, exc.blob, exc.traffic
        else:
            metadata = array.src._hdf5_index["datasets"][array.dataset]
            if metadata.get("kind") != "ctable":
                array._complete_deferred_cache()
                return array
            hdf5_index = array.src._hdf5_index
            hdf5_blob = array.src._blob
            traffic = array.traffic
            array.close()
    store_options = {
        key: value
        for key, value in options.items()
        if key in {"dataset", "storage_options", "cache_dir", "cache_policy", "max_cache_bytes"}
    }
    with blosc2.RemoteStore(
        urlpath,
        _allow_array_root=True,
        _source_format="hdf5",
        _hdf5_index=hdf5_index,
        _hdf5_blob=hdf5_blob,
        _traffic=traffic,
        **store_options,
    ) as store:
        _, full = store._resolve("")
        kind = store._owner.nodes[full][0]
        max_concurrency = options["max_concurrency"]
        if kind == "ctable":
            return blosc2.RemoteCTable._from_owner(
                store._owner,
                full,
                **({} if max_concurrency is None else {"max_concurrency": max_concurrency}),
            )
        if cached_store and kind == "ndarray":
            return blosc2.RemoteArray(urlpath, **options)
        result = store[""]
        if max_concurrency is not None:
            if not isinstance(result, blosc2.RemoteArray):
                result.close()
                raise NotImplementedError("max_concurrency is only supported for remote arrays and tables")
            result.src.max_concurrency = max_concurrency
        return result


def _is_hdf5_open_request(urlpath: str, kwargs: dict) -> bool:
    if kwargs.get("source_format") == "hdf5" or "hdf5_index" in kwargs:
        return True
    if not isinstance(urlpath, str):
        return False
    _, _, hint = parse_container_url(urlpath, kwargs.get("dataset"))
    return hint == "hdf5"


def _is_container_open_request(urlpath: str, kwargs: dict) -> bool:
    if os.path.isfile(urlpath) and urlpath.endswith((".b2nd", ".b2frame")) and "dataset" not in kwargs:
        return False
    if kwargs.get("source_format") in {"hdf5", "zarr"} or "hdf5_index" in kwargs:
        return True
    if not isinstance(urlpath, str):
        return False
    _, parsed_dataset, hint = parse_container_url(urlpath, kwargs.get("dataset"))
    if hint == "hdf5":
        return True
    if hint == "b2z" and os.path.exists(urlpath):
        meta = _meta_from_store(urlpath, 0)
        if meta is not None and "b2remote_store" in meta:
            return False
    return (hint in {"zarr", "b2z"} or kwargs.get("source_format") == "b2z") and (
        kwargs.get("lazy") or parsed_dataset is not None or "dataset" in kwargs
    )


def _should_use_fsspec_opener(urlpath, kwargs):
    local_cache_requested = any(
        kwargs.get(key) is not None for key in ("cache_dir", "cache_path", "cache_storage")
    )
    return is_fsspec_url(urlpath) or _is_container_open_request(urlpath, kwargs) or local_cache_requested


def _try_open_special_store(
    urlpath: str, mode: str, offset: int, kwargs: dict, deserialize=DeserializeMode.SAFE
):
    if urlpath.endswith((".b2d", ".b2z", ".b2e")):
        special = _open_special_store(urlpath, mode, offset, deserialize=deserialize, **kwargs)
        special = _finalize_special_open(special, urlpath, mode)
        if special is not None:
            return special
    return None


def _try_open_aliased_store(
    urlpath: str, mode: str, offset: int, kwargs: dict, deserialize=DeserializeMode.SAFE
):
    resolved_urlpath = _resolve_store_alias(urlpath)
    special_path = (
        resolved_urlpath if resolved_urlpath != urlpath or not os.path.exists(urlpath) else urlpath
    )
    special = _open_special_store(special_path, mode, offset, deserialize=deserialize, **kwargs)
    special = _finalize_special_open(special, special_path, mode)
    return special, special_path


def _normalize_open_target(urlpath, kwargs, dataset, hdf5_index):
    if dataset is not None:
        kwargs["dataset"] = dataset
    if hdf5_index is not None:
        kwargs["hdf5_index"] = hdf5_index
    if isinstance(urlpath, pathlib.PurePath):
        urlpath = str(urlpath)
    urlpath = normalize_urlpath(urlpath)
    if isinstance(urlpath, str) and os.path.isfile(urlpath) and urlpath.endswith((".b2nd", ".b2frame")):
        return urlpath
    if isinstance(urlpath, str):
        urlpath, parsed_dataset, detected_format = parse_container_url(urlpath, kwargs.get("dataset"))
        if parsed_dataset is not None:
            kwargs["dataset"] = parsed_dataset
        if (
            detected_format is not None
            and kwargs.get("source_format") is None
            and (detected_format != "b2z" or kwargs.get("lazy") or parsed_dataset is not None)
        ):
            kwargs["source_format"] = detected_format
    return urlpath


def _reject_table_buffer_options(kwargs):
    table_options = kwargs.keys() & {"metadata_buffer_bytes", "row_buffer_bytes"}
    if table_options:
        raise TypeError(
            f"{', '.join(sorted(table_options))} are RemoteCTable options; use RemoteCTable directly"
        )


def _validate_shared_cache_request(urlpath, shared_cache, kwargs):
    if not isinstance(shared_cache, bool):
        raise TypeError("shared_cache must be a bool")
    if shared_cache:
        if not isinstance(urlpath, blosc2.URLPath) and (
            not isinstance(urlpath, str) or not is_fsspec_url(urlpath)
        ):
            raise ValueError("shared_cache=True requires a remote URL or Caterva2 URLPath")
        kwargs["shared_cache"] = True
        if kwargs.get("lazy") is False:
            raise ValueError("shared_cache=True requires lazy=True")
        if kwargs.get("lazy") is None:
            kwargs["lazy"] = True


def _open_service_base(urlpath, roots, mode, offset, shared_cache, kwargs, auth_token=None):
    """Open one visible root or a lazy repository facade, without a second probe."""
    if mode != "r" or offset != 0:
        raise ValueError("Caterva2 services require mode='r' and offset=0")
    if kwargs.get("lazy") is False:
        raise NotImplementedError(
            "Repository/group access requires lazy=True; select an array for lazy=False"
        )
    if len(roots) == 1:
        target = blosc2.URLPath(next(iter(roots)), urlbase=urlpath.rstrip("/"), auth_token=auth_token)
        kwargs.setdefault("lazy", True)
        _validate_shared_cache_request(target, shared_cache, kwargs)
        return _open_c2_urlpath(target, mode, offset, kwargs)
    if shared_cache:
        raise NotImplementedError("shared_cache requires a specific repository root")
    cache_dir, cache_path = _remote_cache_options(kwargs)
    if cache_path is not None:
        raise ValueError("Repositories use cache_dir, not cache_path")
    _validate_c2_urlpath_options(kwargs)
    lazy = kwargs.pop("lazy", None)
    if lazy is not None and not isinstance(lazy, bool):
        raise TypeError("lazy must be a bool")
    if kwargs.pop("assume_immutable", True) is not True:
        raise ValueError("Repositories currently require assume_immutable=True")
    from blosc2.remote_array import CACHE_POLICY_DEFAULT

    policy, limit = blosc2.RemoteStore._validate_cache_config(
        kwargs.pop("cache_policy", CACHE_POLICY_DEFAULT),
        kwargs.pop("max_cache_bytes", CACHE_POLICY_DEFAULT),
        cache_dir,
    )
    if kwargs:
        raise NotImplementedError(f"{', '.join(sorted(kwargs))} is unsupported for repositories")
    return blosc2.RemoteRepository(
        urlpath,
        roots,
        auth_token=auth_token,
        cache_dir=cache_dir,
        cache_policy=policy,
        max_cache_bytes=limit,
    )


def open(  # noqa: C901
    urlpath: str | pathlib.Path | blosc2.URLPath,
    mode: str = "r",
    offset: int = 0,
    dataset: str | None = None,
    hdf5_index: dict | str | os.PathLike | None = None,
    *,
    path: str | None = None,
    shared_cache: bool = False,
    deserialize: str = "safe",
    remote_service: str = "auto",
    **kwargs: dict,
) -> (
    blosc2.SChunk
    | blosc2.NDArray
    | blosc2.BatchArray
    | blosc2.ObjectArray
    | blosc2.C2Array
    | blosc2.RemoteArray
    | blosc2.CTable
    | blosc2.RemoteCTable
    | blosc2.RemoteStore
    | blosc2.RemoteFile
    | blosc2.LazyArray
    | blosc2.Proxy
    | blosc2.DictStore
    | blosc2.TreeStore
    | blosc2.EmbedStore
):
    """Open a persistent :ref:`SChunk`, :ref:`NDArray`, a remote :ref:`C2Array`,
    :ref:`RemoteArray`, :ref:`Proxy`, a :ref:`DictStore`, :ref:`EmbedStore`, or
    :ref:`TreeStore`, :class:`CTable`, :class:`RemoteCTable`, or :class:`RemoteStore`.

    See the `Notes` section for more info on opening `Proxy` objects.

    Parameters
    ----------
    urlpath: str | pathlib.Path | :ref:`URLPath`
        The path where the :ref:`SChunk` (or :ref:`NDArray`)
        is stored. :ref:`URLPath` is exclusively a Caterva2 dataset reference,
        including when its ``urlbase`` is omitted and inherited from
        :func:`c2context`; a server names its datasets by root and path rather
        than by URL.
        Any URL with a scheme (``s3://``, ``gs://``, ``https://``, ``zip://``,
        ``memory://``...) is opened through fsspec; see the `Notes` section for
        the limits.
    mode: str, optional
        Persistence mode: 'r' means read only (must exist);
        'a' means read/write (create if it doesn't exist);
        'w' means create (overwrite if it exists). Defaults to 'r' (
        read-only).

        Open modes also define the allowed persistence side effects:

        - ``'r'`` never writes to the persistent object. It writes a local cache
          only when ``cache_dir`` or ``cache_path`` explicitly requests one; query acceleration
          and other implicit execution caches remain process-local only.
        - ``'a'`` and ``'w'`` may persist explicit user-visible changes such as data,
          metadata, and index maintenance, but execution caches and query memoization
          still remain process-local only.
    offset: int, optional
        An offset in the file where super-chunk or array data is located
        (e.g. in a file containing several such objects).
        A nonzero offset in a local file opens the embedded Blosc2 frame
        directly, bypassing filename-based container format detection.
    shared_cache: bool, optional
        Share an on-demand disk cache between processes. Defaults to False.
        Requires ``cache_dir`` and a remote source: a standalone ``.b2nd`` URL,
        a B2Z, HDF5, or Zarr container, or a Caterva2 :ref:`URLPath`.
        Requires lazy access, ``CachePolicy.DISK``, and ``assume_immutable=True``.
        Enables lazy access for every remote source when ``lazy`` is omitted or None;
        explicit ``lazy=False`` is rejected.
        Returns the selected table, group, or array using sparse cache storage
        and operation-scoped locks. Operations on the same cache serialize.
        All processes using this cache must enable sharing; use a separate
        directory from ordinary exclusive caches. The aggregate retained
        compressed-payload budget defaults to 256 MiB per standalone array or
        table/store owner; ``max_cache_bytes=None`` disables eviction.
        This does not bound total disk usage or peak RAM. Authenticated Caterva2
        users must use separate cache directories; tokens are not persisted.
    deserialize: {"safe", "full"}, optional
        Policy for values discovered inside persisted input. The default,
        ``"safe"``, allows passive values but rejects references, embedded
        objects, proxies, and lazy recipes before reconstruction. Use ``"full"``
        only for trusted data that intentionally contains these values.
    kwargs: dict, optional
        lazy: bool or None, optional
            ``None`` (the default) automatically selects the access mode. ``True``
            returns a lazy remote object; ``False`` requests eager access.
            Known remote `.b2nd` arrays and `.b2z` archives default to lazy access, including when
            ``cache_dir=`` is supplied. Pass ``lazy=False`` to download the whole
            container under ``cache_dir`` instead. ``mmap_mode=`` or a nonzero
            ``offset=`` forces the eager path. Dataset paths currently require
            ``lazy=True`` and reject explicit ``False``.
            For an fsspec URL or a Caterva2 :ref:`URLPath`, return a :ref:`RemoteArray` over
            the remote array dataset and read the byte ranges a slice touches.
            B2Z and HDF5 table and group nodes return :class:`RemoteCTable` and
            :class:`RemoteStore` instead. Selected local PyTables/HDF5 tables also
            return :class:`RemoteCTable`; local ordinary datasets remain :class:`RemoteArray`.
            A slice landing in a small part of a large
            chunk costs only the *blocks* it touches when ranges are available;
            chunks small enough to be one cheap request are still fetched whole.
            What arrives is kept in memory (defaulting to :attr:`CachePolicy.MEMORY`),
            under ``cache_dir``, or at the exact ``cache_path`` (as :attr:`CachePolicy.DISK`).
        max_concurrency: int, optional
            For lazy remote arrays and RemoteCTable: how many fetches to run at once, in a thread
            pool. A slice against an object store is almost entirely round-trip
            latency, so overlapping the requests is what makes a wide slice
            bearable. Defaults to 8; pass 1 for a protocol with no latency to
            hide, where the pool costs about 10 microseconds per chunk and saves
            nothing.
            Remote tables overlap independent requests across selected columns;
            their table-specific temporary buffer settings are available through
            ``RemoteCTable``, not through this general opener.
        cache_dir: str | pathlib.Path, optional
            Parent directory for a persistent :ref:`RemoteArray`, :class:`RemoteCTable`, or
            :class:`RemoteStore` cache. For remote inputs it stores fetched chunks and metadata;
            for local Blosc2, HDF5, and Zarr inputs it stores accessed chunks and converted data.
            Supplying it selects on-demand, read-only access for local inputs. Local caches assume
            the source is immutable: call ``refresh()`` on the cached handle after replacing it at
            the same path. No cache is created unless you name one.
        cache_path: str | pathlib.Path, optional
            Exact file for a persistent array cache (:attr:`CachePolicy.DISK`), for local or remote
            standalone arrays and array leaves. Tables and groups require ``cache_dir``. Mutually
            exclusive with ``cache_dir``.
        cache_storage: str | pathlib.Path, optional
            Deprecated alias for ``cache_dir``. Mutually exclusive with
            ``cache_dir`` and ``cache_path``.
        cache_policy: CachePolicy, optional
            With ``lazy=True`` on a remote source, return a :ref:`RemoteArray`
            using the requested retention policy (``NONE``, ``MEMORY``, or ``DISK``).
            When omitted, passing ``cache_dir`` or ``cache_path`` defaults to
            ``CachePolicy.DISK``, while omitting them defaults to ``CachePolicy.MEMORY``.
        max_cache_bytes: int or None, optional
            With ``lazy=True``, bound retained compressed cache payload for a
            :ref:`RemoteArray` after each operation. Defaults to 256 MiB for both
            ``DISK`` and ``MEMORY``. Passing ``None`` with ``DISK`` disables cache
            eviction (unbounded cache). This does not bound the current operation's
            working set or result.
        mmap_mode: str, optional
            If set, the file will be memory-mapped instead of using the default
            I/O functions and the `mode` argument will be ignored.
            For more info, see :class:`blosc2.Storage`. Please note that the `w+` mode, which
            can be used to create new files, is not supported here since only existing files
            can be opened. You can use :func:`SChunk.__init__ <blosc2.schunk.SChunk.__init__>`
            to create new files.
        initial_mapping_size: int, optional
            The initial size of the memory mapping. For more info, see :class:`blosc2.Storage`.
        locking: bool, optional
            Serialize accesses against other handles and other processes via a
            sidecar lock file. Enable it when several processes operate on the
            same container. The locking is advisory (every handle on the
            container must enable it) and cannot be combined with `mmap_mode`.
            The ``BLOSC_LOCKING`` environment variable enables it globally.
            For more info, see :class:`blosc2.Storage`.
        cparams: dict
            A dictionary with the compression parameters, which are the same that can be
            used in the :func:`~blosc2.compress2` function.
            Typesize and blocksize cannot be changed.
        dparams: dict
            A dictionary with the decompression parameters, which are the same that can
            be used in the :func:`~blosc2.decompress2` function.
        storage_options: dict, optional
            Parameters passed to the underlying ``fsspec`` filesystem when opening
            an fsspec URL (for instance credentials, endpoint URL, token, client_kwargs, etc.).
        path: str, optional
            Node path within HDF5, Zarr, or B2Z containers (e.g. ``path="d0/d1/a2"``).
            B2Z and HDF5 also support table and group paths in immutable containers.
            Requires ``lazy=True``.
            None leaves selection unspecified; ``""`` and ``"/"`` select the root.
            Do not combine with a selector embedded in the URL.
        dataset: str, optional
            Supported alias of ``path``. Both may be supplied if they agree after
            stripping leading/trailing slashes; conflicting values raise ValueError.
        hdf5_index: dict | str | PathLike, optional
            Pre-computed native HDF5 index, or a local path or remote fsspec URL
            to its JSON encoding. It must match the source HDF5 URL and dataset
            scope. Arrays, PyTables tables, and hierarchy stores are supported.
        source_format: {None, "blosc2", "zarr", "hdf5", "b2z", "parquet"}, optional
            Format of a lazy remote source. A ``.zarr`` URL path component selects
            Zarr automatically; a ``.h5`` or ``.hdf5`` path selects HDF5 automatically;
            a ``.b2z`` path selects B2Z automatically. An explicit value supports
            suffix-free paths. Zarr, HDF5, B2Z and Parquet sources automatically enable
            ``lazy=True``.
        remote_service: {"auto", "caterva2", "fsspec"}, optional
            Select remote access independently of the source format. In auto mode,
            HTTP(S) URLs with an @-prefixed root component are Caterva2 dataset
            references and default to lazy access. Use ``"fsspec"`` to open an
            ordinary remote source containing such a component without service
            recognition. Explicit :ref:`URLPath` inputs retain their lazy defaults.
            Ambiguous HTTP(S) base URLs are probed through ``api/roots`` with a
            short timeout. One root opens directly; zero or multiple roots return
            :class:`RemoteRepository`. ``"caterva2"`` requires service access and
            disables ordinary-file fallback. Client cache budgets on a repository
            are per root, independent of the server's shared cache.
            Regular fixed-chunk Caterva2 SChunk leaves return :class:`RemoteFile`
            with lazy access. ``read_bytes`` reads bounded original-byte ranges;
            ``download`` streams the original file without exporting its Blosc
            carrier. Irregular streams and oversized chunks are refused explicitly.
        parquet_options: dict, optional
            PyArrow ``ParquetFile`` reader options for a Parquet source. Conversion
            options such as ``columns`` and ``max_rows`` are passed separately.
        assume_immutable: bool, optional
            With ``lazy=True``, skip remote identity checks before reads. Defaults
            to ``True``. Local disk caches always assume immutable sources; set to a new path or
            explicitly rebuild the cache after changing a local source.

    Returns
    -------
    out: :ref:`SChunk`, :ref:`NDArray`, :ref:`C2Array`, :ref:`RemoteArray`,
        :ref:`Proxy`, :ref:`DictStore`, :ref:`EmbedStore`, :ref:`TreeStore`,
        :class:`CTable`, :class:`RemoteCTable`, or :class:`RemoteStore`
        The object found in the path.

    Notes
    -----
    * Returned objects can be used as context managers for API consistency.
      For objects with an explicit ``close()`` implementation, exiting the
      context will close/flush them. Standalone HDF5 :class:`RemoteArray`
      handles close their HDF5 source, so the handle rejects further reads.
      Other logical handles such as regular :class:`SChunk`, :class:`NDArray`,
      :class:`C2Array`, standalone non-HDF5 :class:`RemoteArray`,
      :class:`Proxy`, and :class:`LazyArray` currently treat context exit as a
      no-op.
      Store-derived :class:`RemoteArray` handles release their shared source
      ownership when closed; other handles from that store remain usable.

    * If :paramref:`urlpath` is a :ref:`URLPath` instance, :paramref:`mode`
      must be 'r' and :paramref:`offset` must be 0. By default it returns a
      :ref:`C2Array`. With ``lazy=True`` or ``shared_cache=True``, it returns a :ref:`RemoteArray`
      (defaulting to ``CachePolicy.DISK`` when ``cache_dir`` or ``cache_path`` is
      provided, and ``CachePolicy.MEMORY`` otherwise).
      Authenticated users sharing a machine must use separate caches.

    * fsspec URLs need the ``fsspec`` extra (``pip install "blosc2[fsspec]"``) and
      the driver for the protocol (``s3fs``, ``gcsfs``...), which fsspec asks for
      by name when it is missing. Driver and protocol parameters (credentials,
      endpoint URL, region, etc.) can be passed directly via ``storage_options``.
      ``mode != 'r'`` always raises, as object stores have no rename and no locks.
      A plain URL read rebuilds the object from a cframe held in memory, so it
      covers ``.b2nd``, ``.b2f`` and ``.b2e`` only. Remote ``.b2z`` archives
      default to lazy discovery: table nodes return :class:`RemoteCTable`,
      groups return :class:`RemoteStore`, and external array leaves return
      :ref:`RemoteArray`. Select a nested node with ``path=`` or ``::path``.
      Tables and groups use ``cache_dir`` for DISK caching and default to MEMORY
      otherwise; array leaves additionally support ``cache_path``.
      Use ``lazy=False, cache_dir=...`` to download a complete archive and open
      its root locally. Local table archives return :class:`CTable`.

    * Persistent data handling follows a no-hidden-writes rule except for an
      explicitly self-caching :ref:`RemoteArray`:

      - ``mode='r'`` is observational only and never mutates the opened object.
      - ``mode='a'`` permits a ``DISK`` RemoteArray to retain remote chunks in
        its own carrier. Other execution caches are not serialized implicitly.
      - ``mode='w'`` persists explicit mutations requested by the caller.

    * If the original object saved in :paramref:`urlpath` is a :ref:`Proxy`
      or a :ref:`RemoteArray`, this function reconstructs sources backed by a
      persistent local :ref:`SChunk` or :ref:`NDArray`, an fsspec URL, or a remote
      :ref:`C2Array`. Custom proxy sources must be recreated explicitly because
      their Python class and runtime state are not stored in the cache.

    * When opening a :ref:`LazyExpr` keep in mind the note above regarding operands.

    * Files on network storage (NFS, SMB, ...): turn on read-ahead with
      :func:`blosc2.set_prefetch` (or the ``BLOSC_PREFETCH`` environment variable), so that
      slices fetch the chunks they need in parallel instead of one block after the other.

    Examples
    --------
    >>> import blosc2
    >>> import numpy as np
    >>> import os
    >>> import tempfile
    >>> tmpdirname = tempfile.mkdtemp()
    >>> urlpath = os.path.join(tmpdirname, 'b2frame')
    >>> storage = blosc2.Storage(contiguous=True, urlpath=urlpath, mode="w")
    >>> nelem = 20 * 1000
    >>> nchunks = 5
    >>> chunksize = nelem * 4 // nchunks
    >>> data = np.arange(nelem, dtype="int32")
    >>> # Create SChunk and append data
    >>> schunk = blosc2.SChunk(chunksize=chunksize, data=data.tobytes(), storage=storage)
    >>> # Open SChunk
    >>> sc_open = blosc2.open(urlpath=urlpath, mode="r")
    >>> for i in range(nchunks):
    ...     dest = np.empty(nelem // nchunks, dtype=data.dtype)
    ...     schunk.decompress_chunk(i, dest)
    ...     dest1 = np.empty(nelem // nchunks, dtype=data.dtype)
    ...     sc_open.decompress_chunk(i, dest1)
    ...     np.array_equal(dest, dest1)
    True
    True
    True
    True
    True

    To open the same schunk memory-mapped, we simply need to pass the `mmap_mode` parameter:

    >>> sc_open_mmap = blosc2.open(urlpath=urlpath, mmap_mode="r")
    >>> sc_open.nchunks == sc_open_mmap.nchunks
    True
    >>> all(sc_open.decompress_chunk(i, dest1) == sc_open_mmap.decompress_chunk(i, dest1) for i in range(nchunks))
    True
    """
    deserialize = normalize_deserialize(deserialize)
    dataset = blosc2.core.resolve_dataset_path(dataset, path)
    if remote_service not in {"auto", "caterva2", "fsspec"}:
        raise ValueError("remote_service must be 'auto', 'caterva2', or 'fsspec'")
    if isinstance(urlpath, blosc2.URLPath):
        if remote_service == "fsspec":
            raise ValueError("remote_service='fsspec' conflicts with URLPath")
    else:
        from blosc2.caterva2_url import caterva2_urlpath, discover_service, service_probe_candidate

        service_path = None if remote_service == "fsspec" else caterva2_urlpath(urlpath)
        if service_path is not None:
            urlpath = service_path
            kwargs.setdefault("lazy", True)
        elif remote_service == "caterva2" or (
            remote_service == "auto"
            and service_probe_candidate(urlpath)
            and dataset is None
            and hdf5_index is None
            and kwargs.get("source_format") is None
            and kwargs.get("storage_options") is None
        ):
            if mode != "r" or offset:
                raise ValueError("Remote service discovery requires mode='r' and offset=0")
            if dataset is not None or hdf5_index is not None:
                raise ValueError("dataset/path and hdf5_index are unsupported for Caterva2 services")
            from blosc2.caterva2_url import discovery_auth_token

            auth_token = discovery_auth_token(urlpath, required=remote_service == "caterva2")
            roots = discover_service(urlpath, required=remote_service == "caterva2", auth_token=auth_token)
            if roots is not None:
                return _open_service_base(urlpath, roots, mode, offset, shared_cache, kwargs, auth_token)
        elif remote_service == "fsspec" and not is_fsspec_url(urlpath):
            raise ValueError("remote_service='fsspec' requires a remote URL")
    if isinstance(urlpath, blosc2.URLPath):
        if dataset is not None or hdf5_index is not None:
            raise ValueError("dataset/path and hdf5_index are unsupported for Caterva2 sources")
        _reject_table_buffer_options(kwargs)
        _validate_shared_cache_request(urlpath, shared_cache, kwargs)
        return _open_c2_urlpath(urlpath, mode, offset, kwargs)
    if kwargs.get("source_format") == "parquet" or (
        isinstance(urlpath, (str, pathlib.Path))
        and str(urlpath).split("?", 1)[0].lower().endswith(".parquet")
    ):
        if kwargs.get("source_format") not in (None, "parquet"):
            raise ValueError("source_format conflicts with the .parquet suffix")
        if mode != "r" or offset or (dataset is not None and dataset.strip("/")):
            raise ValueError("Parquet sources require mode='r', offset=0, and the root table")

        kwargs.pop("source_format", None)
        lazy = kwargs.pop("lazy", True)
        if shared_cache and lazy is False:
            raise TypeError("shared_cache requires lazy Parquet access")
        if shared_cache:
            if kwargs.get("cache_dir") is None:
                raise ValueError("shared_cache=True requires cache_dir")
            kwargs["shared_cache"] = True
        if lazy is False:
            from blosc2.core import fsspec_open

            cache_keys = kwargs.keys() & {
                "cache_dir",
                "cache_policy",
                "max_cache_bytes",
                "max_concurrency",
                "metadata_buffer_bytes",
                "row_buffer_bytes",
            }
            if cache_keys:
                raise TypeError(f"{', '.join(sorted(cache_keys))} require lazy Parquet access")
            options = kwargs.pop("storage_options", None)
            reader = kwargs.pop("parquet_options", None) or {}
            with fsspec_open(str(urlpath), "rb", options) as handle:
                return blosc2.CTable.from_parquet(handle, **kwargs, **reader)
        return blosc2.RemoteCTable(str(urlpath), dataset=dataset, source_format="parquet", **kwargs)
    _reject_table_buffer_options(kwargs)
    _validate_shared_cache_request(urlpath, shared_cache, kwargs)
    if isinstance(urlpath, blosc2.URLPath):
        return _open_c2_urlpath(urlpath, mode, offset, kwargs)

    if (
        offset != 0
        and not is_fsspec_url(urlpath)
        and not any(kwargs.get(key) is not None for key in ("cache_dir", "cache_path", "cache_storage"))
    ):
        local_path = normalize_urlpath(os.fspath(urlpath))
        if os.path.isfile(local_path):
            if dataset is not None or hdf5_index is not None:
                raise ValueError("dataset and hdf5_index cannot be combined with an embedded frame offset")
            _set_default_dparams(kwargs)
            return process_opened_object(
                blosc2_ext.open(local_path, mode, offset, **kwargs), deserialize=deserialize
            )

    urlpath = _normalize_open_target(urlpath, kwargs, dataset, hdf5_index)

    if _should_use_fsspec_opener(urlpath, kwargs):
        return _open_fsspec_url(urlpath, mode, offset, kwargs, deserialize)

    # The native local opener does not consume the public lazy option.
    kwargs.pop("lazy", None)
    if "storage_options" in kwargs and kwargs["storage_options"] is not None:
        raise ValueError("storage_options is only supported for fsspec URLs")
    kwargs.pop("storage_options", None)

    # Keep explicit store paths on the direct dispatch path.  For regular
    # Blosc containers, try the standard open first and only fall back to the
    # more expensive store probing when that fails.
    special = _try_open_special_store(urlpath, mode, offset, kwargs, deserialize)
    if special is not None:
        return special

    regular_exc = None
    if os.path.exists(urlpath):
        _set_default_dparams(kwargs)
        try:
            res = blosc2_ext.open(urlpath, mode, offset, **kwargs)
        except Exception as exc:
            regular_exc = exc
        else:
            return process_opened_object(res, deserialize=deserialize)

    special, special_path = _try_open_aliased_store(urlpath, mode, offset, kwargs, deserialize)
    if special is not None:
        return special

    if regular_exc is not None:
        raise regular_exc
    if not os.path.exists(special_path):
        raise FileNotFoundError(f"No such file or directory: {special_path}")

    _set_default_dparams(kwargs)
    res = blosc2_ext.open(special_path, mode, offset, **kwargs)

    return process_opened_object(res, deserialize=deserialize)


def load(
    urlpath: str | pathlib.Path,
    offset: int = 0,
    *,
    deserialize: str = "safe",
    **kwargs: dict,
):
    """Load a persistent Blosc2 object into memory.

    This is the in-memory counterpart to :func:`open`.  It opens *urlpath* in
    read-only mode and returns a standalone object that is not backed by the
    original file.  For :class:`CTable`, this dispatches to
    :meth:`CTable.load`; for array-like containers it returns an in-memory copy.

    Parameters
    ----------
    urlpath: str | pathlib.Path
        Path to the persistent Blosc2 object.
    offset: int, optional
        Offset in the file where the object is located.  This is mainly useful
        for SChunk/NDArray objects embedded in a larger file.
    deserialize: {"safe", "full"}, optional
        Deserialization policy for the persisted object. Defaults to ``"safe"``.
    kwargs: dict, optional
        Additional read-time keyword arguments passed to :func:`open`, such as
        ``dparams``.

    Returns
    -------
    out
        A standalone in-memory Blosc2 object.

    Raises
    ------
    TypeError
        If the opened object cannot be loaded as a standalone in-memory object.

    Examples
    --------
    >>> import blosc2
    >>> import numpy as np
    >>> arr = blosc2.asarray(np.arange(10), urlpath="example.b2nd", mode="w")
    >>> loaded = blosc2.load("example.b2nd")
    >>> loaded.urlpath is None
    True
    >>> np.array_equal(loaded[:], arr[:])
    True
    >>> blosc2.remove_urlpath("example.b2nd")
    """
    deserialize = normalize_deserialize(deserialize)
    opened = open(urlpath, mode="r", offset=offset, deserialize=deserialize, **kwargs)

    if isinstance(opened, blosc2.CTable):
        storage = getattr(opened, "_storage", None)
        root = getattr(storage, "_root", urlpath)
        close = getattr(opened, "close", None)
        if close is not None:
            close()
        return blosc2.CTable.load(str(root), deserialize=deserialize)

    if isinstance(opened, blosc2.NDArray):
        result = opened.copy()
        set_deserialize(result, deserialize)
        return result

    if isinstance(opened, blosc2.SChunk):
        return blosc2.schunk_from_cframe(opened.to_cframe(), deserialize=deserialize)

    if isinstance(opened, blosc2.ListArray | blosc2.BatchArray | blosc2.ObjectArray):
        return opened.copy()

    if isinstance(opened, blosc2.C2Array):
        return blosc2.asarray(opened[:])

    raise TypeError(f"Cannot load object of type {type(opened).__name__!r} into memory")
