#######################################################################
# Copyright (c) 2026-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#######################################################################

#cython: language_level=3
import cython
from .blosc2_ext cimport (
    SChunk,
    NDArray,
    b2nd_array_t,
    BLOSC2_STORAGE_DEFAULTS,
    create_cparams_from_kwargs,
    create_dparams_from_kwargs,
    blosc2_dparams,
    blosc2_cparams,
    blosc2_meta_exists,
    blosc2_meta_get,
    blosc2_meta_add,
    blosc2_meta_update,
    blosc2_schunk_copy,
    blosc2_schunk_from_buffer,
    blosc2_schunk_free,
    b2nd_from_schunk,
    blosc2_io,
    BLOSC2_IO_DEFAULTS,
    blosc2_stdio_mmap,
    BLOSC2_STDIO_MMAP_DEFAULTS,
    BLOSC2_IO_FILESYSTEM_MMAP,
    BLOSC2_MAX_FILTERS,
)
from .blosc2_ext cimport (
    BLOSC2_ERROR_SUCCESS,
    BLOSC2_ERROR_FAILURE,
    BLOSC2_ERROR_SCHUNK_COPY,
    BLOSC2_ERROR_MEMORY_ALLOC,
    BLOSC2_ERROR_NULL_POINTER,
    BLOSC2_ERROR_FILE_OPEN,
    BLOSC2_ERROR_INVALID_PARAM,
    BLOSC2_ERROR_NOT_FOUND,
)

from cpython.pycapsule cimport PyCapsule_New, PyCapsule_GetPointer
from libc.stdint cimport uintptr_t
from libc.stdlib cimport malloc, free
from libc.string cimport memcpy

import blosc2
import os
from collections.abc import Iterator
from typing import Any, NamedTuple
cimport numpy as np

cdef class StoreOwnershipManager:
    cdef dict _items

    def __cinit__(self):
        self._items = {}

    cdef void retain(self, blosc2_schunk* ptr, object owner) except *:
        if ptr == NULL or owner is None:
            raise ValueError("A valid SChunk pointer and owner are required")
        cdef uintptr_t address = <uintptr_t>ptr
        cdef object entry = self._items.get(address)
        if entry is None:
            self._items[address] = (owner, 1)
        else:
            self._items[address] = (entry[0], entry[1] + 1)

    cdef void release(self, blosc2_schunk* ptr) except *:
        cdef uintptr_t address = <uintptr_t>ptr
        cdef object entry = self._items[address]
        if entry[1] == 1:
            del self._items[address]
        else:
            self._items[address] = (entry[0], entry[1] - 1)

    cdef object get_owner(self, blosc2_schunk* ptr):
        return self._items[<uintptr_t>ptr][0]

class RemoteValue(NamedTuple):
    urlbase: str
    path: str

cdef int to_open_mode(mode) except -1:  # The return type here is a b2_es_open_mode, but int is used to handle exceptions properly
    if mode == "r":
        return BLOSC2_STORE_OPEN_MODE_RDONLY
    if mode == "w":
        return BLOSC2_STORE_OPEN_MODE_WRONLY
    if mode == "a":
        return BLOSC2_STORE_OPEN_MODE_RDWR
    raise ValueError(f"The supplied mode is incorrect, it was '{mode}' when it should had been 'r', 'w', 'a'")

cdef str to_py_open_mode(blosc2_store_open_mode mode):
    if mode == BLOSC2_STORE_OPEN_MODE_RDONLY:
        return "r"
    if mode == BLOSC2_STORE_OPEN_MODE_WRONLY:
        return "w"
    if mode == BLOSC2_STORE_OPEN_MODE_RDWR:
        return "a"
    raise ValueError("Could not get a valid open mode from the blosc2_embed_store inner struct")

cdef c_bool schunk_is_ndarray(blosc2_schunk* schunk):
    meta = "b2nd".encode("utf-8")
    return blosc2_meta_exists(schunk, meta) >= 0

cdef schunk_from_blosc2_schunk(blosc2_schunk* schunk, mode: str, c_bool is_view=False):
    cdef b2nd_array_t* array = NULL
    if schunk_is_ndarray(schunk):
        check_no_error( b2nd_from_schunk(schunk, &array), "Could not obtain NDArray from SChunk" )
        return blosc2.NDArray( _schunk=PyCapsule_New(<void*>schunk, "blosc2_schunk*", NULL), _array=PyCapsule_New(<void*>array, "b2nd_array_t*", NULL), mode=mode, _is_view=is_view )

    return blosc2.SChunk(_schunk=PyCapsule_New(<void*>schunk, "blosc2_schunk*", NULL), mode=mode, _is_view=is_view)

cdef object reconstruct_store_schunk(object item, object deserialize=None):
    """Keep the Python SChunk owner and reconstruct containers from native tags."""
    if not isinstance(item, SChunk):
        return item
    if deserialize is not None:
        from blosc2.deserialization import set_deserialize
        set_deserialize(item, deserialize)
    cdef blosc2_schunk* schunk = (<SChunk>item).schunk
    if blosc2_meta_exists(schunk, "vlarray") >= 0:
        return blosc2.ObjectArray(_from_schunk=item)
    if blosc2_meta_exists(schunk, "batcharray") >= 0:
        return blosc2.BatchArray(_from_schunk=item)
    return item

cdef object python_object_from_blosc2_store_value(blosc2_store_value* value, blosc2_store_open_mode mode, object deserialize=None):
    py_mode = to_py_open_mode(mode)
    cdef str decoded_urlbase
    cdef str decoded_path
    if value.tag == BLOSC2_STORE_VALUE_SCHUNK:
        item = schunk_from_blosc2_schunk(value.schunk, py_mode, is_view=not value.needs_free)
        return reconstruct_store_schunk(item, deserialize)
    if value.tag == BLOSC2_STORE_VALUE_REMOTE:
        decoded_urlbase = value.remote.urlbase.decode("utf-8")
        decoded_path = value.remote.path.decode("utf-8")
        # If value.needs_free is True, free the strings obtained from the value
        if value.needs_free:
            free(value.remote.urlbase)
            free(value.remote.path)
        return RemoteValue( urlbase=decoded_urlbase, path=decoded_path )
    raise ValueError(f"Found invalid tag in item. Tag number: {value.tag}")

cdef int check_no_error(int rc, error_msg: str | None = None) except -1:
    msg = f"<BloscError: '{rc}' -> {error_msg}"
    if rc == BLOSC2_ERROR_FAILURE or rc == BLOSC2_ERROR_SCHUNK_COPY:
        raise RuntimeError(msg)
    if rc == BLOSC2_ERROR_MEMORY_ALLOC:
        raise MemoryError(msg)
    if rc == BLOSC2_ERROR_INVALID_PARAM or rc == BLOSC2_ERROR_NULL_POINTER:
        raise ValueError(msg)
    if rc == BLOSC2_ERROR_FILE_OPEN:
        raise IOError(msg)
    if rc < BLOSC2_ERROR_SUCCESS:
        raise RuntimeError(msg)

    return BLOSC2_ERROR_SUCCESS

cdef object prepare_store_value(object value):
    if isinstance(value, np.ndarray):
        return blosc2.asarray(value)
    if isinstance(value, (blosc2.ObjectArray, blosc2.BatchArray)):
        return value.schunk
    if isinstance(value, (SChunk, NDArray, blosc2.C2Array)):
        return value
    raise TypeError(f"Unsupported type detected: {type(value)}")

cdef blosc2_schunk* store_value_schunk(object value) except NULL:
    if isinstance(value, NDArray):
        return (<NDArray>value).array.sc
    if isinstance(value, SChunk):
        return (<SChunk>value).schunk
    raise TypeError(f"Expected an SChunk or NDArray, got {type(value)}")

cdef dict store_params_dict(object params):
    if params is None:
        return {}
    if isinstance(params, dict):
        return params.copy()
    return vars(params).copy()

cdef blosc2_embed_store* create_store_embed(object storage, object cparams, object dparams) except? NULL:
    if storage is None and cparams is None and dparams is None:
        return NULL
    cdef dict cparams_dict = store_params_dict(cparams)
    cdef dict dparams_dict = store_params_dict(dparams)
    cparams_dict["typesize"] = 1
    cdef blosc2_cparams c_cparams
    cdef blosc2_dparams c_dparams
    cdef blosc2_storage c_storage = BLOSC2_STORAGE_DEFAULTS
    cdef blosc2_embed_store* estore = NULL
    create_cparams_from_kwargs(&c_cparams, cparams_dict)
    create_dparams_from_kwargs(&c_dparams, dparams_dict)
    c_storage.cparams = &c_cparams
    c_storage.dparams = &c_dparams
    c_storage.io = NULL
    c_storage.contiguous = True
    if storage is not None and storage.contiguous is not None:
        c_storage.contiguous = storage.contiguous
    check_no_error(
        blosc2_embed_store_new(
            &estore, &c_storage,
            BLOSC2_EMBED_STORE_DEFAULT_CHUNKSIZE, BLOSC2_EMBED_STORE_DEFAULT_BLOCKSIZE,
        ),
        "Could not create the inner EmbedStore",
    )
    return estore

cdef class EmbedStore_Iterator:
    cdef blosc2_embed_store_iter* iterator
    cdef EmbedStore _owner
    cdef size_t generation
    cdef c_bool exhausted

    def __cinit__(self, EmbedStore store not None):
        store._require_initialized()
        self._owner = store
        self.generation = store.generation
        self.iterator = blosc2_embed_store_iter_new(self._owner.estore)
        if self.iterator == NULL:
            self._owner = None
            raise RuntimeError("Could not allocate memory for the EmbedStore iterator")

    def __dealloc__(self):
        if self.iterator != NULL:
            blosc2_embed_store_iter_free(self.iterator)
            self.iterator = NULL
            self._owner = None

    cdef int _do_next(self) except -1:
        if self.exhausted:
            raise StopIteration
        if self.generation != self._owner.generation:
            raise RuntimeError("EmbedStore changed during iteration")
        cdef c_bool do_next = blosc2_embed_store_iter_next(self.iterator)
        if not do_next:
            self.exhausted = True
            raise StopIteration

    cdef str _get_key(self):
        cdef const char* key = <const char*> blosc2_embed_store_iter_get_key(self.iterator)
        cdef str decoded = key.decode("utf-8")
        return decoded

    cdef object _get_container(self):
        cdef blosc2_store_value value
        check_no_error( blosc2_embed_store_iter_get_container(self.iterator, &value), f"Could not get value from iterator" )

        return self._owner._value_to_python(&value)

    def __iter__(self):
        return self

cdef class EmbedStore_KeyIterator(EmbedStore_Iterator):

    def __next__(self):
        self._do_next()
        return self._get_key()

cdef class EmbedStore_ValueIterator(EmbedStore_Iterator):

    def __next__(self):
        self._do_next()
        return self._get_container()

cdef class EmbedStore_ItemsIterator(EmbedStore_Iterator):

    def __next__(self):
        self._do_next()
        return self._get_key(), self._get_container()

# This class provides the interface to use the metalayers of the EmbedStore
cdef class EmbedStoreMeta:
    cdef EmbedStore owner

    def __cinit__(self, EmbedStore store not None):
        store._require_initialized()
        self.owner = store

    def exists(self, key):
        cdef bytes name = key.encode("utf-8") if isinstance(key, str) else key
        if b"\0" in name:
            raise ValueError("Metalayer names cannot contain NUL")
        self.owner._require_initialized()
        cdef int rc = blosc2_meta_exists(self.owner.estore.schunk, name)
        return <bint> rc >= 0

    def get(self, key):
        cdef bytes name = key.encode("utf-8") if isinstance(key, str) else key
        if b"\0" in name:
            raise ValueError("Metalayer names cannot contain NUL")
        self.owner._require_initialized()
        if blosc2_meta_exists(self.owner.estore.schunk, name) < 0:
            raise KeyError(key)
        cdef uint8_t* content = NULL
        cdef int32_t content_len = 0
        check_no_error( blosc2_meta_get(self.owner.estore.schunk, name, &content, &content_len), f"There was an error while attempting to get a metalayer with name {key}")
        try:
            # meta_get() hands back a malloc'ed copy (NULL for an empty metalayer), so it is
            # the caller's to release.
            if content == NULL:
                return b""
            return content[:content_len]
        finally:
            free(content)

    def set(self, key, content):
        self.owner._require_writable()
        cdef bytes name = key.encode("utf-8") if isinstance(key, str) else key
        if b"\0" in name:
            raise ValueError("Metalayer names cannot contain NUL")
        if name == b"b2embed":
            raise ValueError("The b2embed metalayer is reserved")
        cdef bytes encoded_content = content.encode("utf-8") if isinstance(content, str) else bytes(content)
        # Add the metalayer when it does not exist yet, update it otherwise.
        if blosc2_meta_exists(self.owner.estore.schunk, name) >= 0:
            check_no_error( blosc2_meta_update(self.owner.estore.schunk, name, encoded_content, len(encoded_content)), f"Could not update the metalayer {key}" )
        else:
            check_no_error( blosc2_meta_add(self.owner.estore.schunk, name, encoded_content, len(encoded_content)), f"Could not add the metalayer {key}" )

    def __len__(self):
        self.owner._require_initialized()
        return self.owner.estore.schunk.nmetalayers

    def keys(self):
        self.owner._require_initialized()
        cdef blosc2_schunk* schunk = self.owner.estore.schunk
        return [schunk.metalayers[i].name.decode("utf-8") for i in range(schunk.nmetalayers)]

cdef class EmbedStore:
    cdef blosc2_embed_store* estore
    cdef blosc2_stdio_mmap* mmap_file
    cdef c_bool read_only
    cdef size_t generation
    cdef object frame_owner
    cdef object frame_snapshot

    def __cinit__(self):
        self.estore = NULL
        self.mmap_file = NULL

    def __dealloc__(self):
        if self.estore != NULL:
            blosc2_embed_store_free(self.estore)
            self.estore = NULL
        free(self.mmap_file)
        self.mmap_file = NULL
        self.frame_owner = None
        self.frame_snapshot = None

    def __init__(self):
        pass

    cdef void _require_initialized(self) except *:
        if self.estore == NULL:
            raise RuntimeError("EmbedStore has not been initialized")

    cdef void _require_uninitialized(self) except *:
        if self.estore != NULL:
            raise RuntimeError("EmbedStore has already been initialized")

    cdef void _require_writable(self) except *:
        self._require_initialized()
        if self.read_only:
            raise ValueError("EmbedStore is in read-only mode")
        if self.frame_owner is not None:
            self._detach_frame()

    cdef void _detach_frame(self) except *:
        """Native writes require a reallocatable frame, not a borrowed Python buffer."""
        cdef blosc2_storage storage = BLOSC2_STORAGE_DEFAULTS
        storage.contiguous = True
        cdef blosc2_schunk* copied = blosc2_schunk_copy(self.estore.schunk, &storage)
        if copied == NULL:
            raise MemoryError("Could not copy the borrowed EmbedStore frame")
        cdef blosc2_embed_store* writable = NULL
        cdef int rc = blosc2_embed_store_from_schunk(&writable, copied, False)
        if rc < 0:
            blosc2_schunk_free(copied)
            check_no_error(rc, "Could not detach the borrowed EmbedStore frame")

        # Existing backing-SChunk views keep this store alive. Keep their original
        # native allocation and its Python buffer alive alongside the writable copy.
        cdef EmbedStore snapshot
        try:
            snapshot = EmbedStore()
        except:
            blosc2_embed_store_free(writable)
            raise
        snapshot.estore = self.estore
        snapshot.frame_owner = self.frame_owner
        snapshot.read_only = True
        self.frame_snapshot = snapshot
        self.estore = writable
        self.frame_owner = None
        self.generation += 1

    cdef bytes _encode_key(self, object key):
        if not isinstance(key, str):
            raise TypeError("Keys must be strings")
        if "\0" in key:
            raise ValueError("Keys cannot contain NUL")
        return key.encode("utf-8")

    def init_new(self, storage=None, cparams=None, dparams=None, *, chunksize: int | None = None, blocksize: int | None = None):
        self._require_uninitialized()
        cdef int32_t c_chunksize = BLOSC2_EMBED_STORE_DEFAULT_CHUNKSIZE if chunksize is None else <int32_t>chunksize
        cdef int32_t c_blocksize = BLOSC2_EMBED_STORE_DEFAULT_BLOCKSIZE if blocksize is None else <int32_t>blocksize
        if c_chunksize <= 0 or c_blocksize <= 0:
            raise ValueError("chunksize and blocksize must be positive")
        if storage is None and cparams is None and dparams is None:
            check_no_error( blosc2_embed_store_new(&self.estore, NULL, c_chunksize, c_blocksize), "Could not create EmbedStore" )
            return

        cdef blosc2_cparams ccparams
        cdef blosc2_dparams cdparams
        cdef blosc2_storage cstorage = BLOSC2_STORAGE_DEFAULTS
        cdef dict cparams_dict = store_params_dict(cparams)
        cparams_dict["typesize"] = 1
        cdef dict dparams_dict = store_params_dict(dparams)
        cdef bytes encoded_urlpath
        cstorage.contiguous = True
        if storage is not None:
            cstorage.contiguous = storage.contiguous
            if storage.urlpath is not None:
                encoded_urlpath = os.fsencode(storage.urlpath)
                if not encoded_urlpath or b"\0" in encoded_urlpath:
                    raise ValueError("urlpath must be nonempty and cannot contain NUL")
                cstorage.urlpath = encoded_urlpath
        cstorage.cparams = &ccparams
        cstorage.dparams = &cdparams
        cstorage.io = NULL
        create_cparams_from_kwargs(&ccparams, cparams_dict)
        create_dparams_from_kwargs(&cdparams, dparams_dict)

        check_no_error( blosc2_embed_store_new(&self.estore, &cstorage, c_chunksize, c_blocksize), "Could not create EmbedStore with storage different from NULL" )


    def init_open(self, urlpath, mode, mmap_mode = None, *, initial_mapping_size = None, offset=0):
        self._require_uninitialized()
        if urlpath is None or mode is None:
            raise ValueError("Arguments cannot be None")

        if mmap_mode is not None and mmap_mode != "r":
            raise ValueError("If mmap_mode is not None, then it must be equal to 'r'")

        if mmap_mode is not None and mode != "r":
            raise ValueError("mmap_mode='r' requires mode='r'")
        if initial_mapping_size is not None and mmap_mode is None:
            raise ValueError("initial_mapping_size requires mmap_mode")
        cdef int64_t c_offset = offset
        if c_offset < 0:
            raise ValueError("offset must be nonnegative")
        cdef blosc2_store_open_mode open_mode = <blosc2_store_open_mode> to_open_mode(mode)
        cdef bytes encoded_urlpath = os.fsencode(urlpath)
        if not encoded_urlpath or b"\0" in encoded_urlpath:
            raise ValueError("urlpath must be nonempty and cannot contain NUL")
        cdef blosc2_io io = BLOSC2_IO_DEFAULTS
        cdef blosc2_stdio_mmap* mmap_file = NULL
        cdef int rc
        if mmap_mode is not None:
            mmap_file = <blosc2_stdio_mmap*>malloc(sizeof(blosc2_stdio_mmap))
            if mmap_file == NULL:
                raise MemoryError("Could not allocate memory for blosc2_stdio_mmap")
            memcpy(mmap_file, &BLOSC2_STDIO_MMAP_DEFAULTS, sizeof(BLOSC2_STDIO_MMAP_DEFAULTS))

            mmap_file.needs_free = False
            mmap_file.mode = "r"

            io.id = BLOSC2_IO_FILESYSTEM_MMAP
            io.params = mmap_file
        try:
            if initial_mapping_size is not None:
                mmap_file.initial_mapping_size = initial_mapping_size
            rc = blosc2_embed_store_open_offset_udio(
                &self.estore, encoded_urlpath, open_mode, c_offset, &io
            )
        except:
            free(mmap_file)
            raise
        if rc < 0:
            free(mmap_file)
            check_no_error(rc, f"Could not open EmbedStore at {urlpath!r}")
        self.mmap_file = mmap_file
        self.read_only = mode == "r"

    def init_from_schunk(self, SChunk schunk not None):
        """Create an independent, in-memory snapshot without stealing the caller's SChunk."""
        self._require_uninitialized()
        cdef blosc2_storage storage = BLOSC2_STORAGE_DEFAULTS
        storage.contiguous = True
        cdef blosc2_schunk* copied = blosc2_schunk_copy(schunk.schunk, &storage)
        if copied == NULL:
            raise MemoryError("Could not copy the backing SChunk")
        cdef int rc = blosc2_embed_store_from_schunk(&self.estore, copied, False)
        if rc < 0:
            blosc2_schunk_free(copied)
            check_no_error(rc, "Could not create EmbedStore from SChunk")
        self.read_only = schunk.mode == "r"

    def init_from_cframe(self, const uint8_t[::1] cframe, c_bool copy=True):
        self._require_uninitialized()
        if cframe.shape[0] == 0:
            raise ValueError("cframe cannot be empty")
        cdef blosc2_schunk* schunk = blosc2_schunk_from_buffer(
            <uint8_t*>&cframe[0], cframe.shape[0], copy
        )
        if schunk == NULL:
            raise ValueError("Could not read the cframe")
        cdef int rc = blosc2_embed_store_from_schunk(&self.estore, schunk, False)
        if rc < 0:
            blosc2_schunk_free(schunk)
            check_no_error(rc, "Could not create EmbedStore from cframe")
        if not copy:
            self.frame_owner = cframe

    def get_schunk(self):
        self._require_initialized()
        result = blosc2.SChunk(
            _schunk=PyCapsule_New(<void*>self.estore.schunk, "blosc2_schunk*", NULL),
            mode=self.get_mode(), _is_view=True,
        )
        result._store_owner = self
        return result

    def version(self):
        self._require_initialized()
        cdef int rc = blosc2_embed_store_get_version(self.estore)
        check_no_error( rc, "Could not retrieve EmbedStore's verison" )
        return rc

    def get(self, key, default=None):
        self._require_initialized()
        cdef bytes encoded_key = self._encode_key(key)
        cdef blosc2_store_value value
        cdef int rc = blosc2_embed_store_get(self.estore, encoded_key, &value)
        if rc == BLOSC2_ERROR_NOT_FOUND:
            return default
        check_no_error(rc, f"Could not get element with key {key!r}")
        return self._value_to_python(&value)

    cdef object _value_to_python(self, blosc2_store_value* value):
        item = python_object_from_blosc2_store_value(
            value, <blosc2_store_open_mode>to_open_mode(self.get_mode()),
            getattr(self, "deserialize", None),
        )
        if isinstance(item, RemoteValue):
            # Obtain a C2Array
            policy = getattr(self, "deserialize", blosc2.DeserializeMode.SAFE)
            if blosc2.DeserializeMode(policy) is blosc2.DeserializeMode.SAFE:
                raise blosc2.UnsafeDeserializationError("c2array", location=f"EmbedStore")
            return blosc2.open(
                blosc2.URLPath(item.path, urlbase=item.urlbase,), mode="r", deserialize="full"
            )

        return item

    cdef _set_schunk(self, key, blosc2_schunk* schunk):
        cdef bytes encoded_key = self._encode_key(key)
        cdef blosc2_store_value value
        blosc2_store_value_set_schunk(&value, schunk, False)
        check_no_error( blosc2_embed_store_set(self.estore, encoded_key, &value), f"Could not set element with key {key}" )
        self.generation += 1

    cdef _set_ndarray(self, key, b2nd_array_t* arr):
        cdef blosc2_schunk* schunk = arr.sc
        self._set_schunk(key, schunk)

    cdef _set_remote(self, key, urlbase: str, path: str):
        cdef bytes encoded_key = self._encode_key(key)
        cdef bytes encoded_urlbase = urlbase.encode("utf-8")
        cdef bytes encoded_path = path.encode("utf-8")
        cdef blosc2_store_value value
        blosc2_store_value_set_remote(&value, encoded_urlbase, encoded_path, False)
        check_no_error( blosc2_embed_store_set(self.estore, encoded_key, &value), "Could not set C2Array in EmbedStore" )
        self.generation += 1

    def set(self, key, value):
        self._require_writable()
        if isinstance(value, (blosc2.ObjectArray, blosc2.BatchArray)):
            value = value.schunk
        if isinstance(value, np.ndarray):
            converted_arr = <NDArray> blosc2.asarray(value, cparams=self.get_cparams(), dparams=self.get_dparams())
            self._set_ndarray(key, converted_arr.array)
        elif isinstance(value, SChunk):
            sc = <SChunk> value
            self._set_schunk(key, sc.schunk)
        elif isinstance(value, NDArray):
            nd = <NDArray> value
            self._set_ndarray(key, nd.array)
        elif isinstance(value, blosc2.C2Array):
            self._set_remote(key, value.urlbase, value.path)
        else:
            raise TypeError(f"Unsupported type detected: {type(value)}")

    def remove(self, key):
        self._require_writable()
        cdef bytes encoded_key = self._encode_key(key)
        cdef bint found = blosc2_embed_store_contains_key(self.estore, encoded_key)
        check_no_error( blosc2_embed_store_remove(self.estore, encoded_key), f"Could not remove element with key {key}" )
        if found:
            self.generation += 1

    def contains_key(self, key):
        self._require_initialized()
        cdef bytes encoded_key = self._encode_key(key)
        cdef c_bool contains = blosc2_embed_store_contains_key(self.estore, encoded_key)
        return <bint>contains

    def flush(self):
        self._require_writable()
        check_no_error( blosc2_embed_store_flush(self.estore), f"Could not serialize metadata in EmbedStore" )
        # Native flush writes the current index format even when opening a legacy store.
        # Keep the fixed version metalayer consistent so both backends can reopen it.
        if self.version() != BLOSC2_EMBED_STORE_DEFAULT_VERSION:
            from blosc2.msgpack_utils import msgpack_packb
            metadata = msgpack_packb({"version": BLOSC2_EMBED_STORE_DEFAULT_VERSION})
            check_no_error(
                blosc2_meta_update(self.estore.schunk, "b2embed", metadata, len(metadata)),
                "Could not update the EmbedStore serialization version",
            )

    def get_storage(self):
        backing = self.get_schunk()
        return blosc2.Storage(
            contiguous=backing.contiguous, urlpath=backing.urlpath,
            mode=self.get_mode(), mmap_mode=self.get_mmap_mode(),
        )

    def get_cparams(self):
        return self.get_schunk().cparams

    def get_dparams(self):
        return self.get_schunk().dparams

    def get_mode(self):
        self._require_initialized()
        if self.read_only:
            return "r"
        return to_py_open_mode( blosc2_embed_store_get_open_mode(self.estore) )

    def get_mmap_mode(self):
        self._require_initialized()
        if self.mmap_file != NULL:
            # The mmap backend clears the input mode pointer after opening.
            return "r"
        cdef blosc2_storage* storage = self.estore.schunk.storage
        if storage == NULL or storage.io == NULL or storage.io.id != BLOSC2_IO_FILESYSTEM_MMAP:
            return None
        cdef blosc2_stdio_mmap* mmap_file = <blosc2_stdio_mmap*>storage.io.params
        if mmap_file == NULL or mmap_file.mode == NULL:
            return None
        return mmap_file.mode.decode("utf-8")

    def __len__(self):
        self._require_initialized()
        return blosc2_embed_store_get_length(self.estore)

    def __iter__(self):
        return EmbedStore_KeyIterator(self)

    def keys(self):
        return EmbedStore_KeyIterator(self)

    def values(self):
        return EmbedStore_ValueIterator(self)

    def items(self):
        return EmbedStore_ItemsIterator(self)

    def to_cframe(self):
        self._require_initialized()
        if not self.read_only:
            self.flush()
        cdef uint8_t* buffer = NULL
        cdef size_t buffer_size = 0
        check_no_error( blosc2_embed_store_to_buffer(self.estore, &buffer, &buffer_size), "Could not convert EmbedStore to cframe" )
        try:
            return (<char*>buffer)[:buffer_size]
        finally:
            free(buffer)


cdef class DictStore_Iterator:
    cdef blosc2_dict_store_iter* iterator
    cdef DictStore _owner

    def __cinit__(self, DictStore store not None):
        self._owner = store
        self.iterator = blosc2_dict_store_iter_new(self._owner.dstore)
        if self.iterator == NULL:
            self._owner = None
            raise RuntimeError("Could not allocate memory for the DictStore iterator")

    cdef _do_next(self):
        cdef c_bool do_next = blosc2_dict_store_iter_next(self.iterator)
        if not do_next:
            raise StopIteration

    cdef str _get_key(self):
        cdef const char* key = <const char*> blosc2_dict_store_iter_get_key(self.iterator)
        cdef str decoded = key.decode("utf-8")
        return decoded

    cdef object _get_container(self):
        cdef blosc2_store_value value
        check_no_error( blosc2_dict_store_iter_get_container(self.iterator, &value), f"Could not get value from iterator" )

        return self._owner._value_to_python(&value)

    def __iter__(self):
        return self

cdef class DictStore_KeyIterator(DictStore_Iterator):

    def __next__(self):
        self._do_next()
        return self._get_key()

cdef class DictStore_ValueIterator(DictStore_Iterator):

    def __next__(self):
        self._do_next()
        return self._get_container()

cdef class DictStore_ItemsIterator(DictStore_Iterator):

    def __next__(self):
        self._do_next()
        return self._get_key(), self._get_container()

cdef class DictStore:
    cdef blosc2_dict_store* dstore
    cdef blosc2_stdio_mmap* mmap_file
    cdef object buffer_owner
    cdef StoreOwnershipManager value_owners

    def __cinit__(self):
        self.dstore = NULL
        self.mmap_file = NULL

    def __dealloc__(self):
        if self.dstore != NULL:
            blosc2_dict_store_free(self.dstore)
            self.dstore = NULL
        free(self.mmap_file)
        self.mmap_file = NULL
        self.value_owners = None

    cdef void _require_initialized(self) except *:
        if self.dstore == NULL:
            raise RuntimeError("DictStore has not been initialized")

    cdef void _require_uninitialized(self) except *:
        if self.dstore != NULL:
            raise RuntimeError("DictStore has already been initialized")

    def init_new(self, urlpath, storage, cparams, dparams, threshold, mmap_mode: str | None = None, *, initial_mapping_size: int | None = None):
        self._require_uninitialized()
        # Thin wrapper over blosc2_dict_store_new(): the only decision here is whether an inner
        # EmbedStore must be built (from storage/cparams/dparams) or left to the C layer (NULL
        # estore, created when threshold >= 0).  An int64 threshold < 0 means "no inner store".
        cdef int64_t c_threshold = threshold if threshold is not None else -1
        if urlpath is None:
            self.value_owners = StoreOwnershipManager()

        cdef bytes encoded_urlpath
        cdef const uint8_t* c_urlpath = NULL
        if urlpath is not None:
            encoded_urlpath = os.fsencode(urlpath)
            c_urlpath = encoded_urlpath

        if storage is None and cparams is None and dparams is None:
            check_no_error( blosc2_dict_store_new(&self.dstore, c_urlpath, NULL, c_threshold), f"Could not create DictStore" )
            return

        if cparams is None:
            cparams = blosc2.CParams()
        if dparams is None:
            dparams = blosc2.DParams()

        cdef blosc2_stdio_mmap* mmap_file = NULL
        cdef blosc2_cparams c_cparams
        cdef blosc2_dparams c_dparams
        cdef blosc2_io c_io = BLOSC2_IO_DEFAULTS
        cdef blosc2_storage c_storage = BLOSC2_STORAGE_DEFAULTS
        # The inner EmbedStore must be contiguous, independently of the outer backend.
        c_storage.contiguous = True
        c_storage.cparams = &c_cparams
        c_storage.dparams = &c_dparams
        create_cparams_from_kwargs(&c_cparams, cparams.__dict__)
        create_dparams_from_kwargs(&c_dparams, dparams.__dict__)

        if mmap_mode is None:
            c_storage.io = NULL
        else:
            mmap_file = <blosc2_stdio_mmap*>malloc(sizeof(blosc2_stdio_mmap))
            if mmap_file == NULL:
                raise MemoryError(f"Could not allocate memory for blosc2_stdio_mmap")
            memcpy(mmap_file, &BLOSC2_STDIO_MMAP_DEFAULTS, sizeof(BLOSC2_STDIO_MMAP_DEFAULTS))

            mmap_file.needs_free = True
            mmap_mode_ = mmap_mode.encode("utf-8")
            mmap_file.mode = mmap_mode_
            if initial_mapping_size is not None:
                mmap_file.initial_mapping_size = initial_mapping_size
            c_io.id = BLOSC2_IO_FILESYSTEM_MMAP
            c_io.params = mmap_file
            c_storage.io = &c_io

        cdef blosc2_embed_store* estore = NULL
        try:
            check_no_error( blosc2_embed_store_new(&estore, &c_storage, BLOSC2_EMBED_STORE_DEFAULT_CHUNKSIZE, BLOSC2_EMBED_STORE_DEFAULT_BLOCKSIZE), f"Could not create the inner EmbedStore for DictStore" )
        except:
            if mmap_file != NULL:
                free(mmap_file)
            raise

        try:
            check_no_error( blosc2_dict_store_new(&self.dstore, c_urlpath, estore, c_threshold),  f"Could not create DictStore" )
        except:
            blosc2_embed_store_free(estore) # This also frees mmap_file
            raise

    def init_open(self, urlpath, mode, mmap_mode = None, *, initial_mapping_size = None):
        self._require_uninitialized()
        if urlpath is None or mode is None:
            raise ValueError("Arguments can't be None")

        if mmap_mode is not None and mmap_mode != 'r':
            raise ValueError("If mmap_mode is not None, then it must be equal to 'r'")
        if mmap_mode is not None and mode != "r":
            raise ValueError("mmap_mode='r' requires mode='r'")
        if initial_mapping_size is not None and mmap_mode is None:
            raise ValueError("initial_mapping_size requires mmap_mode")

        cdef blosc2_store_open_mode open_mode = <blosc2_store_open_mode> to_open_mode(mode)
        cdef bytes encoded_urlpath = os.fsencode(urlpath)
        cdef blosc2_io io = BLOSC2_IO_DEFAULTS
        cdef blosc2_stdio_mmap* mmap_file = NULL
        cdef int rc
        if mmap_mode is not None:
            mmap_file = <blosc2_stdio_mmap*>malloc(sizeof(blosc2_stdio_mmap))
            if mmap_file == NULL:
                raise MemoryError("Could not allocate mmap parameters")
            memcpy(mmap_file, &BLOSC2_STDIO_MMAP_DEFAULTS, sizeof(blosc2_stdio_mmap))
            mmap_file.needs_free = False
            mmap_file.mode = "r"
            io.id = BLOSC2_IO_FILESYSTEM_MMAP
            io.params = mmap_file
        try:
            if initial_mapping_size is not None:
                mmap_file.initial_mapping_size = initial_mapping_size
            rc = blosc2_dict_store_open_udio(&self.dstore, encoded_urlpath, open_mode, &io)
        except:
            free(mmap_file)
            raise
        if rc < 0:
            free(mmap_file)
            check_no_error(rc, f"Could not open DictStore with urlpath '{urlpath}' and mode '{mode}'")
        self.mmap_file = mmap_file

    def init_from_buffer(self, const uint8_t[::1] buffer):
        """Borrow a serialized ZIP buffer, retaining its exporter until free()."""
        self._require_uninitialized()
        if buffer.shape[0] == 0:
            raise ValueError("buffer cannot be empty")
        check_no_error(
            blosc2_dict_store_from_buffer(&self.dstore, <void*>&buffer[0], buffer.shape[0]),
            "Could not open DictStore from buffer",
        )
        self.buffer_owner = buffer

    def to_buffer(self):
        """Serialize an in-memory DictStore to independently owned ZIP bytes."""
        self._require_initialized()
        cdef void* buffer = NULL
        cdef size_t size = 0
        try:
            check_no_error(
                blosc2_dict_store_to_buffer(self.dstore, &buffer, &size),
                "Could not serialize DictStore to buffer",
            )
            return (<char*>buffer)[:size]
        finally:
            free(buffer)

    def get_threshold(self):
        self._require_initialized()
        return blosc2_dict_store_get_threshold(self.dstore)

    def set_threshold(self, threshold):
        self._require_initialized()
        check_no_error(
            blosc2_dict_store_set_threshold(self.dstore, threshold),
            "Could not set the embedding threshold",
        )

    def get_mode(self):
        self._require_initialized()
        return to_py_open_mode(blosc2_dict_store_get_open_mode(self.dstore))

    cdef _set_schunk(self, key, blosc2_schunk* schunk):
        cdef bytes encoded_key = key.encode("utf-8")
        cdef blosc2_store_value value
        blosc2_store_value_set_schunk(&value, schunk, False)
        check_no_error( blosc2_dict_store_set(self.dstore, encoded_key, &value), f"Could not set element with key {key}" )

    cdef _set_ndarray(self, key, b2nd_array_t* arr):
        cdef blosc2_schunk* schunk = arr.sc
        self._set_schunk(key, schunk)

    cdef _set_remote(self, key, urlbase: str, path: str):
        cdef bytes encoded_key = key.encode("utf-8")
        cdef bytes encoded_urlbase = urlbase.encode("utf-8")
        cdef bytes encoded_path = path.encode("utf-8")
        cdef blosc2_store_value value
        blosc2_store_value_set_remote(&value, encoded_urlbase, encoded_path, False)
        check_no_error( blosc2_dict_store_set(self.dstore, encoded_key, &value), "Could not set C2Array in EmbedStore" )

    def set(self, key, value):
        self._require_initialized()
        if isinstance(value, np.ndarray):
            value = blosc2.asarray(value, cparams=self.get_cparams(), dparams=self.get_dparams())
        else:
            value = prepare_store_value(value)
        cdef bytes encoded_key = key.encode("utf-8")
        cdef blosc2_schunk* schunk = NULL
        cdef blosc2_store_value previous
        cdef int previous_rc = BLOSC2_ERROR_NOT_FOUND
        cdef bint retain = False
        try:
            if self.value_owners is not None:
                previous_rc = blosc2_dict_store_get(self.dstore, encoded_key, &previous)
                if previous_rc != BLOSC2_ERROR_NOT_FOUND:
                    check_no_error(previous_rc, "Could not get the previous DictStore value")
            if isinstance(value, blosc2.C2Array):
                self._set_remote(key, value.urlbase, value.path)
            else:
                schunk = store_value_schunk(value)
                # C borrows sparse values only when they are not embedded.
                # Match its strict nbytes < threshold test; retain before I/O
                # so an allocation failure cannot leave a dangling C pointer.
                retain = (self.value_owners is not None and
                          schunk.nbytes >= blosc2_dict_store_get_threshold(self.dstore))
                if retain:
                    self.value_owners.retain(schunk, value)
                try:
                    self._set_schunk(key, schunk)
                except:
                    if retain:
                        self.value_owners.release(schunk)
                    raise
            if (self.value_owners is not None and previous_rc == BLOSC2_ERROR_SUCCESS and
                    previous.tag == BLOSC2_STORE_VALUE_SCHUNK and not previous.needs_free):
                self.value_owners.release(previous.schunk)
        finally:
            if previous_rc == BLOSC2_ERROR_SUCCESS:
                blosc2_store_value_free(&previous)

    def get(self, key, default=None):
        self._require_initialized()
        cdef bytes encoded_key = key.encode("utf-8")
        cdef blosc2_store_value value
        cdef int rc = blosc2_dict_store_get(self.dstore, encoded_key, &value)
        if rc == BLOSC2_ERROR_NOT_FOUND:
            return default
        elif rc < 0:
            check_no_error(rc, f"An error occurred while attempting to get a value")

        return self._value_to_python(&value)

    cdef object _value_to_python(self, blosc2_store_value* value):
        if (self.value_owners is not None and value.tag == BLOSC2_STORE_VALUE_SCHUNK
                and not value.needs_free):
            return reconstruct_store_schunk(
                self.value_owners.get_owner(value.schunk), getattr(self, "deserialize", None)
            )
        item = python_object_from_blosc2_store_value(
            value, blosc2_dict_store_get_open_mode(self.dstore), getattr(self, "deserialize", None)
        )
        if isinstance(item, RemoteValue):
            # Obtain a C2Array
            if self.deserialize is blosc2.DeserializeMode.SAFE:
                raise blosc2.UnsafeDeserializationError("c2array", location=f"EmbedStore")
            return blosc2.open(
                blosc2.URLPath(item.path, urlbase=item.urlbase,), mode="r", deserialize="full"
            )

        policy = getattr(self, "deserialize", None)
        if policy is not None:
            from blosc2.deserialization import set_deserialize
            set_deserialize(item, policy)
        return item

    def contains(self, key: str) -> bool:
        cdef bytes encoded_key = key.encode("utf-8")
        return <bint> blosc2_dict_store_contains_key(self.dstore, encoded_key)

    def member_window(self, key: str) -> tuple[int, int] | None:
        """Return ``(offset, length)`` for an external member of a read-only B2Z.

        Return None for missing keys, embedded values and unsupported
        modes/backends. The window is valid only while the archive is unchanged.
        """
        if self.dstore == NULL:
            raise RuntimeError("DictStore has not been initialized")
        if not isinstance(key, str):
            raise TypeError("Keys must be strings")
        if not key or "\0" in key:
            raise ValueError("Keys must be nonempty and cannot contain NUL")
        cdef bytes encoded_key = key.encode("utf-8")
        cdef int64_t offset = 0
        cdef size_t length = 0
        cdef int rc = blosc2_dict_store_member_window(self.dstore, encoded_key, &offset, &length)
        if rc == BLOSC2_ERROR_NOT_FOUND or rc == BLOSC2_ERROR_INVALID_PARAM:
            return None
        check_no_error(rc, "Could not obtain the DictStore member window")
        return offset, length

    def remove(self, key):
        self._require_initialized()
        cdef bytes encoded_key = key.encode("utf-8")
        cdef blosc2_store_value previous
        cdef int rc = BLOSC2_ERROR_NOT_FOUND
        try:
            if self.value_owners is not None:
                rc = blosc2_dict_store_get(self.dstore, encoded_key, &previous)
                if rc != BLOSC2_ERROR_NOT_FOUND:
                    check_no_error(rc, "Could not get the DictStore value to remove")
            check_no_error( blosc2_dict_store_remove(self.dstore, encoded_key), f"Could not remove pair with key {key}" )
            if (self.value_owners is not None and rc == BLOSC2_ERROR_SUCCESS and
                    previous.tag == BLOSC2_STORE_VALUE_SCHUNK and not previous.needs_free):
                self.value_owners.release(previous.schunk)
        finally:
            if rc == BLOSC2_ERROR_SUCCESS:
                blosc2_store_value_free(&previous)

    def _metadata(self):
        self._require_initialized()
        return StoreVLMeta(self)

    def close(self):
        check_no_error( blosc2_dict_store_close(self.dstore), f"Could not close DictStore" )

    def discard(self) -> None:
        # Not really needed
        # If the DictStore is opened in read mode, then a simple free is enough
        # The only thing to remember here is that the DictStore should be opened in RDONLY mode
        return None

    def __len__(self):
        return blosc2_dict_store_get_length(self.dstore)

    def __iter__(self):
        return DictStore_KeyIterator(self)

    def keys(self):
        return DictStore_KeyIterator(self)

    def values(self):
        return DictStore_ValueIterator(self)

    def items(self):
        return DictStore_ItemsIterator(self)

    def to_b2d(self, urlpath: str) -> str:
        cdef bytes encoded_urlpath = urlpath.encode("utf-8")
        check_no_error( blosc2_dict_store_to_b2d(self.dstore, encoded_urlpath) )

    def to_b2z(self, urlpath: str) -> str:
        cdef bytes encoded_urlpath = urlpath.encode("utf-8")
        check_no_error( blosc2_dict_store_to_b2z(self.dstore, encoded_urlpath) )

    def estore(self):
        raise NotImplementedError

cdef class TreeStore_Walker:
    cdef blosc2_tree_store_walker* walker
    cdef TreeStore owner
    cdef object iterator
    cdef c_bool exhausted

    def __cinit__(self, TreeStore owner not None, root: str | None = None, topdown: bool = True):
        owner._require_initialized()
        self.walker = NULL
        cdef bytes encoded_root
        cdef const uint8_t* c_root = NULL
        if root is not None:
            encoded_root = root.encode("utf-8")
            c_root = encoded_root
        self.walker = blosc2_tree_store_walker_new(owner.tstore, c_root, <c_bool>topdown)
        if self.walker == NULL:
            check_no_error(BLOSC2_ERROR_FAILURE, f"Could not create blosc2_tree_store_walker with root '{root}' and topdown {topdown}")
        self.owner = owner

    def __dealloc__(self):
        if self.walker != NULL:
            blosc2_tree_store_walker_free(self.walker)
            self.walker = NULL
            self.owner = None

    cdef c_bool _advance(self):
        if self.exhausted:
            return False
        self.exhausted = not blosc2_tree_store_walker_next(self.walker)
        return not self.exhausted

    cdef int _do_next(self) except -1:
        if not self._advance():
            raise StopIteration

    cdef str _get_current_path(self):
        cdef const uint8_t* full_path = blosc2_tree_store_walker_get_current_path(self.walker)
        # This cannot fail, but just in case...
        if full_path == NULL:
            check_no_error(BLOSC2_ERROR_NULL_POINTER, "Could not obtain full path from walker")
        return (<const char*>full_path).decode("utf-8")

    cdef list _get_current_groups(self):
        cdef size_t groups_size = 0
        cdef const uint8_t* const* groups = blosc2_tree_store_walker_get_group_nodes(self.walker, &groups_size)
        if groups == NULL and groups_size != 0:
            check_no_error(BLOSC2_ERROR_NULL_POINTER, "Could not obtain groups from walker")
        return [(<const char*>groups[i]).decode("utf-8") for i in range(groups_size)]

    cdef list _get_current_leaves(self):
        cdef size_t leaves_size = 0
        cdef const uint8_t* const* leaves = blosc2_tree_store_walker_get_leaf_nodes(self.walker, &leaves_size)
        if leaves == NULL and leaves_size != 0:
            check_no_error(BLOSC2_ERROR_NULL_POINTER, "Could not obtain leaves from walker")
        return [(<const char*>leaves[i]).decode("utf-8") for i in range(leaves_size)]

    # This is mainly used in .walk()
    cpdef _get_all_paths(self):
        return self._get_current_path(), self._get_current_groups(), self._get_current_leaves()

    def iter_keys_from_current_node(self):
        cdef const uint8_t* current_path = blosc2_tree_store_walker_get_current_path(self.walker)
        cdef size_t leaves_size = 0
        cdef const uint8_t* const* leaves = blosc2_tree_store_walker_get_leaf_nodes(self.walker, &leaves_size)

        # Leaves is ordered
        # Both current_path and leaves are borrowed
        cdef str e_current_path = (<const char*>current_path).decode("utf-8")
        cdef str e_leaf
        for i in range(leaves_size):
            e_leaf = (<const char*>leaves[i]).decode("utf-8")
            yield f"{e_current_path.rstrip('/')}/{e_leaf}"

    def iter_values_from_current_node(self):
        cdef size_t leaves_size = 0
        cdef const uint8_t* const* leaves = blosc2_tree_store_walker_get_leaf_nodes(self.walker, &leaves_size)
        cdef blosc2_store_value value
        for i in range(leaves_size):
            check_no_error( blosc2_tree_store_walker_get_container(self.walker, leaves[i], &value), f"Could not get value from TreeStore walker" )
            yield self.owner._value_to_python(&value)

    def iter_items_from_current_node(self):
        cdef const uint8_t* current_path = blosc2_tree_store_walker_get_current_path(self.walker)
        cdef size_t leaves_size = 0
        cdef const uint8_t* const* leaves = blosc2_tree_store_walker_get_leaf_nodes(self.walker, &leaves_size)

        cdef str e_current_path = (<const char*>current_path).decode("utf-8")
        cdef str e_leaf
        cdef blosc2_store_value value
        for i in range(leaves_size):
            e_leaf = (<const char*>leaves[i]).decode("utf-8")
            key = f"{e_current_path.rstrip('/')}/{e_leaf}"
            check_no_error( blosc2_tree_store_walker_get_container(self.walker, leaves[i], &value), f"Could not get value from TreeStore walker" )
            yield key, self.owner._value_to_python(&value)

    def _iterate(self, kind):
        cdef c_bool first = True
        while self._advance():
            if first:
                first = False
                path = self._get_current_path()
                if self.owner.contains(path):
                    if kind == "keys":
                        yield path
                    elif kind == "values":
                        yield self.owner.get(path)
                    else:
                        yield path, self.owner.get(path)
            if kind == "keys":
                yield from self.iter_keys_from_current_node()
            elif kind == "values":
                yield from self.iter_values_from_current_node()
            else:
                yield from self.iter_items_from_current_node()

    def __iter__(self):
        return self

cdef class TreeStore_WalkerWalk(TreeStore_Walker):

    def __next__(self):
        self._do_next()
        return self._get_all_paths()

cdef class TreeStore_WalkerKeys(TreeStore_Walker):

    def __next__(self):
        if self.iterator is None:
            self.iterator = self._iterate("keys")
        return next(self.iterator)

cdef class TreeStore_WalkerValues(TreeStore_Walker):

    def __next__(self):
        if self.iterator is None:
            self.iterator = self._iterate("values")
        return next(self.iterator)

cdef class TreeStore_WalkerItems(TreeStore_Walker):

    def __next__(self):
        if self.iterator is None:
            self.iterator = self._iterate("items")
        return next(self.iterator)

cdef class TreeStore:
    cdef blosc2_tree_store* tstore
    # If not None, then it is a view
    cdef TreeStore owner
    cdef c_bool is_sparse
    cdef StoreOwnershipManager value_owners
    cdef blosc2_stdio_mmap* mmap_file
    cdef object buffer_owner

    def __cinit__(self):
        self.tstore = NULL
        self.owner = None
        self.is_sparse = False
        self.mmap_file = NULL

    def __dealloc__(self):
        if self.tstore != NULL:
            # This works even with views, which are managed internally by the C API
            blosc2_tree_store_free(self.tstore)
            self.tstore = NULL
        free(self.mmap_file)
        self.mmap_file = NULL
        self.value_owners = None
        self.owner = None

    def __init__(self):
        pass

    cdef void _require_initialized(self) except *:
        if self.tstore == NULL:
            raise RuntimeError("TreeStore has not been initialized")

    cdef void _require_uninitialized(self) except *:
        if self.tstore != NULL:
            raise RuntimeError("TreeStore has already been initialized")

    def init_from_buffer(self, const uint8_t[::1] buffer):
        """Open a read-only ZIP buffer, retaining its exporter until free()."""
        self._require_uninitialized()
        if buffer.shape[0] == 0:
            raise ValueError("buffer cannot be empty")
        check_no_error(
            blosc2_tree_store_from_buffer(&self.tstore, <void*>&buffer[0], buffer.shape[0]),
            "Could not open TreeStore from buffer",
        )
        self.buffer_owner = buffer
        self.is_sparse = False

    def to_buffer(self):
        """Serialize a sparse memory owner to independently owned ZIP bytes."""
        self._require_initialized()
        cdef void* buffer = NULL
        cdef size_t size = 0
        try:
            check_no_error(
                blosc2_tree_store_to_buffer(self.tstore, &buffer, &size),
                "Could not serialize TreeStore to buffer",
            )
            return (<char*>buffer)[:size]
        finally:
            free(buffer)

    def init_new(self, urlpath=None, storage=None, cparams=None, dparams=None, threshold=None):
        self._require_uninitialized()
        cdef bytes encoded_urlpath
        cdef const uint8_t* c_urlpath = NULL
        cdef int64_t c_threshold = -1 if threshold is None else threshold
        cdef StoreOwnershipManager owners = StoreOwnershipManager() if urlpath is None else None
        if urlpath is not None:
            encoded_urlpath = os.fsencode(urlpath)
            c_urlpath = encoded_urlpath
        cdef blosc2_embed_store* estore = create_store_embed(storage, cparams, dparams)
        cdef blosc2_tree_store* created = NULL
        cdef int rc = blosc2_tree_store_new(&created, NULL, estore, c_threshold)
        if rc < 0:
            if estore != NULL:
                blosc2_embed_store_free(estore)
            check_no_error(rc, "Could not create TreeStore")
        if c_urlpath == NULL:
            self.tstore = created
        else:
            try:
                if encoded_urlpath.endswith(b".b2z"):
                    rc = blosc2_tree_store_to_b2z(created, c_urlpath)
                elif encoded_urlpath.endswith(b".b2d"):
                    rc = blosc2_tree_store_to_b2d(created, c_urlpath)
                else:
                    raise ValueError("TreeStore paths must end in '.b2d' or '.b2z'")
                check_no_error(rc, "Could not create the persistent TreeStore")
            finally:
                blosc2_tree_store_free(created)
            check_no_error(
                blosc2_tree_store_open(&self.tstore, c_urlpath, BLOSC2_STORE_OPEN_MODE_RDWR),
                "Could not open the newly created TreeStore",
            )
            check_no_error(
                blosc2_tree_store_set_threshold(self.tstore, c_threshold),
                "Could not set the embedding threshold",
            )
        self.is_sparse = urlpath is None
        self.value_owners = owners

    def init_open(self, urlpath, mode="r", mmap_mode=None, *, initial_mapping_size=None):
        self._require_uninitialized()
        if urlpath is None:
            raise ValueError("urlpath cannot be None")
        if mmap_mode not in (None, "r"):
            raise ValueError("mmap_mode must be None or 'r'")
        if mmap_mode is not None and mode != "r":
            raise ValueError("mmap_mode='r' requires mode='r'")
        if initial_mapping_size is not None and mmap_mode is None:
            raise ValueError("initial_mapping_size requires mmap_mode")
        cdef blosc2_store_open_mode open_mode = <blosc2_store_open_mode>to_open_mode(mode)
        cdef bytes encoded_urlpath = os.fsencode(urlpath)
        cdef blosc2_io io = BLOSC2_IO_DEFAULTS
        cdef blosc2_stdio_mmap* mmap_file = NULL
        cdef int rc
        if mmap_mode is None:
            rc = blosc2_tree_store_open(&self.tstore, encoded_urlpath, open_mode)
        else:
            mmap_file = <blosc2_stdio_mmap*>malloc(sizeof(blosc2_stdio_mmap))
            if mmap_file == NULL:
                raise MemoryError("Could not allocate memory for blosc2_stdio_mmap")
            memcpy(mmap_file, &BLOSC2_STDIO_MMAP_DEFAULTS, sizeof(blosc2_stdio_mmap))
            mmap_file.needs_free = False
            mmap_file.mode = "r"
            try:
                if initial_mapping_size is not None:
                    mmap_file.initial_mapping_size = initial_mapping_size
                io.id = BLOSC2_IO_FILESYSTEM_MMAP
                io.params = mmap_file
                rc = blosc2_tree_store_open_udio(&self.tstore, encoded_urlpath, open_mode, &io)
            except:
                free(mmap_file)
                raise
        if rc < 0:
            free(mmap_file)
            if (rc == BLOSC2_ERROR_FILE_OPEN and
                    open_mode != BLOSC2_STORE_OPEN_MODE_WRONLY and
                    encoded_urlpath.endswith(b".b2z")):
                # C uses FILE_OPEN for this format error too. Inspect only the ZIP
                # directory on failure; do not read/decompress members or maintain
                # a second index on the normal opening path.
                import zipfile
                compressed_embed = False
                try:
                    with zipfile.ZipFile(os.fsdecode(encoded_urlpath)) as archive:
                        compressed_embed = archive.getinfo("embed.b2e").compress_type != zipfile.ZIP_STORED
                except (OSError, zipfile.BadZipFile, KeyError):
                    pass  # Preserve the native error for missing/invalid archives.
                if compressed_embed:
                    raise ValueError("Cannot open TreeStore with compressed embed.b2e")
            check_no_error(rc, "Could not open TreeStore")
        self.mmap_file = mmap_file
        self.is_sparse = False

    def init_from_store(self, TreeStore owner not None, path: str = "/"):
        self._require_uninitialized()
        owner._require_initialized()
        cdef bytes encoded_path = path.encode("utf-8")
        check_no_error(
            blosc2_tree_store_get_subtree(owner.tstore, encoded_path, &self.tstore),
            f"Could not obtain subtree with path {path}",
        )
        self.owner = owner if owner.owner is None else owner.owner
        self.is_sparse = owner.is_sparse
        self.value_owners = owner.value_owners

    cdef bint _get_value(self, bytes key, blosc2_store_value* value) except -1:
        self._require_initialized()
        cdef int rc = blosc2_tree_store_get(self.tstore, key, value)
        if rc == BLOSC2_ERROR_NOT_FOUND:
            return False
        check_no_error(rc, f"Could not get element with key {key!r}")
        return True

    cdef void _set_value(self, bytes key, blosc2_store_value* value) except *:
        self._require_initialized()
        check_no_error(
            blosc2_tree_store_set(self.tstore, key, value),
            f"Could not set element with key {key!r}",
        )

    cdef void _remove_value(self, bytes key) except *:
        self._require_initialized()
        check_no_error(
            blosc2_tree_store_remove(self.tstore, key),
            f"Could not remove element with key {key!r}",
        )

    cdef void _set_schunk(self, bytes key, blosc2_schunk* schunk) except *:
        cdef blosc2_store_value value
        blosc2_store_value_set_schunk(&value, schunk, False)
        self._set_value(key, &value)

    cdef void _set_remote(self, bytes key, object remote) except *:
        cdef bytes urlbase = remote.urlbase.encode("utf-8")
        cdef bytes path = remote.path.encode("utf-8")
        cdef blosc2_store_value value
        blosc2_store_value_set_remote(&value, urlbase, path, False)
        self._set_value(key, &value)

    cdef void _set_owned_schunk(self, bytes key, blosc2_schunk* schunk, object owner) except *:
        cdef blosc2_store_value previous
        cdef bint found = self._get_value(key, &previous)
        self.value_owners.retain(schunk, owner)
        try:
            self._set_schunk(key, schunk)
        except:
            self.value_owners.release(schunk)
            raise
        if found:
            self.value_owners.release(previous.schunk)

    cdef void _remove_owned_value(self, bytes key) except *:
        cdef blosc2_store_value previous
        cdef bint found = self._get_value(key, &previous)
        if found:
            try:
                self._remove_value(key)
                if previous.tag == BLOSC2_STORE_VALUE_SCHUNK and not previous.needs_free:
                    self.value_owners.release(previous.schunk)
            finally:
                blosc2_store_value_free(&previous)
            return

        cdef uint8_t** names = NULL
        cdef size_t count = 0
        cdef bytes path
        cdef uintptr_t address
        cdef list references = []
        cdef int rc = blosc2_tree_store_get_descendants(self.tstore, key, &names, &count)
        check_no_error(rc, f"Could not get descendants of key {key!r}")
        # Snapshot one entry per leaf, not per pointer: aliases each contribute
        # one retention. Paths are relative to this handle, including views.
        for name in self.owned_array_to_list(names, count):
            path = name.encode("utf-8")
            if self._get_value(path, &previous):
                try:
                    if previous.tag == BLOSC2_STORE_VALUE_SCHUNK and not previous.needs_free:
                        references.append((path, <uintptr_t>previous.schunk))
                finally:
                    blosc2_store_value_free(&previous)

        rc = blosc2_tree_store_remove(self.tstore, key)
        # Native removal can fail after deleting some leaves. Reconcile only
        # those that disappeared, and preserve the original error afterwards.
        for path, address in references:
            if rc >= 0 or not blosc2_tree_store_contains_key(self.tstore, path):
                self.value_owners.release(<blosc2_schunk*>address)
        check_no_error(rc, f"Could not remove element with key {key!r}")

    cdef object _value_to_python(self, blosc2_store_value* value):
        if self.is_sparse and value.tag == BLOSC2_STORE_VALUE_SCHUNK and not value.needs_free:
            return reconstruct_store_schunk(
                self.value_owners.get_owner(value.schunk), getattr(self, "deserialize", None)
            )
        return python_object_from_blosc2_store_value(
            value, blosc2_tree_store_get_open_mode(self.tstore), getattr(self, "deserialize", None)
        )

    def set(self, key, value):
        self._require_initialized()
        cdef bytes encoded_key = key.encode("utf-8")
        cdef blosc2_schunk* schunk
        value = prepare_store_value(value)
        if isinstance(value, blosc2.C2Array):
            self._set_remote(encoded_key, value)
            return
        schunk = store_value_schunk(value)
        if self.is_sparse:
            self._set_owned_schunk(encoded_key, schunk, value)
        else:
            self._set_schunk(encoded_key, schunk)

    def get(self, key, default = None):
        cdef bytes encoded_key = key.encode("utf-8")
        cdef blosc2_store_value value
        if not self._get_value(encoded_key, &value):
            return default
        return self._value_to_python(&value)

    cdef list owned_array_to_list(self, uint8_t** node_names, size_t node_names_size):
        cdef list nodes
        cdef size_t i = 0
        cdef size_t j
        cdef str decoded_str
        try:
            nodes = []
            while i < node_names_size:
                decoded_str = (<char*>node_names[i]).decode("utf-8")
                free(node_names[i]) # Free nodes at each iteration to reduce memory consumption
                i += 1
                nodes.append(decoded_str)
        finally:
            for j in range(i, node_names_size):
                free(node_names[j])
            free(node_names)
        return nodes

    def get_children(self, path: str) -> list[str]:
        self._require_initialized()
        cdef bytes encoded_path = path.encode("utf-8")
        cdef uint8_t** node_names = NULL
        cdef size_t node_names_size = 0
        cdef int rc = blosc2_tree_store_get_children(
            self.tstore, encoded_path, &node_names, &node_names_size
        )
        if rc == BLOSC2_ERROR_NOT_FOUND:
            raise KeyError(path)
        check_no_error(rc, "Could not get children")

        return self.owned_array_to_list(node_names, node_names_size)

    def get_descendants(self, path: str) -> list[str]:
        self._require_initialized()
        cdef bytes encoded_path = path.encode("utf-8")
        cdef uint8_t** node_names = NULL
        cdef size_t node_names_size = 0
        cdef int rc = blosc2_tree_store_get_descendants(
            self.tstore, encoded_path, &node_names, &node_names_size
        )
        if rc == BLOSC2_ERROR_NOT_FOUND:
            raise KeyError(path)
        check_no_error(rc, "Could not get descendants")

        return self.owned_array_to_list(node_names, node_names_size)

    # This method also works when self.tstore is a view
    # Recall that views are managed internally by the C API
    def get_subtree(self, path: str) -> TreeStore:
        cdef TreeStore py_view = TreeStore()
        py_view.init_from_store(self, path) # Mandatory to keep self alive if the view is still alive
        return py_view

    def contains(self, key) -> bool:
        self._require_initialized()
        cdef bytes encoded_key = key.encode("utf-8")
        return <bint>blosc2_tree_store_contains_key(self.tstore, encoded_key)

    cdef bytes _encode_attr_string(self, object value):
        if not isinstance(value, str):
            raise TypeError("Attribute paths and names must be strings")
        if not value or "\0" in value:
            raise ValueError("Attribute paths and names must be nonempty and cannot contain NUL")
        return value.encode("utf-8")

    def attr_set(self, path, name, const uint8_t[::1] content):
        """Store opaque attribute bytes; path is relative to this handle."""
        self._require_initialized()
        cdef bytes encoded_path = self._encode_attr_string(path)
        StoreVLMeta(self, encoded_path).set(name, content)

    def attr_get(self, path, name):
        """Return a Python-owned copy of the attribute's opaque bytes."""
        self._require_initialized()
        cdef bytes encoded_path = self._encode_attr_string(path)
        return StoreVLMeta(self, encoded_path).get(name)

    def attr_remove(self, path, name):
        self._require_initialized()
        cdef bytes encoded_path = self._encode_attr_string(path)
        StoreVLMeta(self, encoded_path).remove(name)

    def attr_exists(self, path, name):
        self._require_initialized()
        cdef bytes encoded_path = self._encode_attr_string(path)
        return StoreVLMeta(self, encoded_path).exists(name)

    def attr_get_names(self, path):
        self._require_initialized()
        cdef bytes encoded_path = self._encode_attr_string(path)
        return StoreVLMeta(self, encoded_path).keys()

    def _metadata(self):
        self._require_initialized()
        return StoreVLMeta(self, b"/")

    def member_window(self, key: str) -> tuple[int, int] | None:
        """Return ``(offset, length)`` for an external leaf in a read-only B2Z.

        Keys are relative to the handle's root, including for subtree views.
        Return None for missing keys, groups, embedded values and unsupported
        modes/backends. The window is valid only while the archive is unchanged.
        """
        self._require_initialized()
        if not isinstance(key, str):
            raise TypeError("Keys must be strings")
        if not key or "\0" in key:
            raise ValueError("Keys must be nonempty and cannot contain NUL")
        cdef bytes encoded_key = key.encode("utf-8")
        cdef int64_t offset = 0
        cdef size_t length = 0
        cdef int rc = blosc2_tree_store_member_window(self.tstore, encoded_key, &offset, &length)
        if rc == BLOSC2_ERROR_NOT_FOUND or rc == BLOSC2_ERROR_INVALID_PARAM:
            return None
        check_no_error(rc, "Could not obtain the TreeStore member window")
        return offset, length

    def remove(self, key):
        self._require_initialized()
        cdef bytes encoded_key = key.encode("utf-8")
        if self.is_sparse:
            self._remove_owned_value(encoded_key)
        else:
            self._remove_value(encoded_key)

    def close(self):
        self._require_initialized()
        check_no_error( blosc2_tree_store_close(self.tstore), f"Could not close TreeStore" )

    def get_mode(self):
        self._require_initialized()
        return to_py_open_mode(blosc2_tree_store_get_open_mode(self.tstore))

    def version(self):
        self._require_initialized()
        cdef int rc = blosc2_tree_store_get_version(self.tstore)
        check_no_error(rc, "Could not obtain the TreeStore version")
        return rc

    def get_threshold(self):
        self._require_initialized()
        return blosc2_tree_store_get_threshold(self.tstore)

    def set_threshold(self, threshold):
        self._require_initialized()
        check_no_error(
            blosc2_tree_store_set_threshold(self.tstore, threshold),
            "Could not set the embedding threshold",
        )

    def to_b2z(self, urlpath):
        self._require_initialized()
        cdef bytes destination = os.fsencode(urlpath)
        check_no_error(
            blosc2_tree_store_to_b2z(self.tstore, destination),
            "Could not export TreeStore to B2Z",
        )

    def to_b2d(self, urlpath):
        self._require_initialized()
        cdef bytes destination = os.fsencode(urlpath)
        check_no_error(
            blosc2_tree_store_to_b2d(self.tstore, destination),
            "Could not export TreeStore to B2D",
        )

    def __len__(self):
        self._require_initialized()
        return blosc2_tree_store_get_length(self.tstore)

    def __iter__(self):
        return TreeStore_WalkerKeys(self)

    def keys(self):
        return TreeStore_WalkerKeys(self)

    def values(self):
        return TreeStore_WalkerValues(self)

    def items(self):
        return TreeStore_WalkerItems(self)

    def walk(self, path: str = '/', topdown: bool = True):
        return TreeStore_WalkerWalk(self, path, topdown)


cdef class StoreVLMeta:
    """Live opaque-byte metadata proxy. Never cache a borrowed C handle."""
    cdef object owner
    cdef bytes path

    def __cinit__(self, owner, bytes path=None):
        if not isinstance(owner, (TreeStore, DictStore)):
            raise TypeError("Metadata requires a native store owner")
        if path is not None and (not path or b"\0" in path):
            raise ValueError("Attribute paths must be nonempty and cannot contain NUL")
        self.owner = owner
        self.path = path

    cdef bytes _name(self, object name):
        if not isinstance(name, str):
            raise TypeError("Attribute names must be strings")
        if not name or "\0" in name:
            raise ValueError("Attribute names must be nonempty and cannot contain NUL")
        return name.encode("utf-8")

    cdef blosc2_store_vlmeta* _get(self) except? NULL:
        cdef blosc2_store_vlmeta* meta = NULL
        cdef int rc
        if isinstance(self.owner, TreeStore):
            (<TreeStore>self.owner)._require_initialized()
            rc = blosc2_tree_store_get_vlmeta((<TreeStore>self.owner).tstore, self.path, &meta)
            if rc == BLOSC2_ERROR_NOT_FOUND:
                return NULL
        else:
            (<DictStore>self.owner)._require_initialized()
            rc = blosc2_dict_store_get_vlmeta((<DictStore>self.owner).dstore, &meta)
        check_no_error(rc, "Could not load store metadata")
        return meta

    cdef void _writable(self) except *:
        cdef blosc2_store_open_mode mode
        if isinstance(self.owner, TreeStore):
            (<TreeStore>self.owner)._require_initialized()
            mode = blosc2_tree_store_get_open_mode((<TreeStore>self.owner).tstore)
        else:
            (<DictStore>self.owner)._require_initialized()
            mode = blosc2_dict_store_get_open_mode((<DictStore>self.owner).dstore)
        if mode == BLOSC2_STORE_OPEN_MODE_RDONLY:
            raise ValueError("Store metadata is read-only")

    def set(self, name, const uint8_t[::1] content):
        cdef bytes encoded = self._name(name)
        if content.shape[0] <= 0 or content.shape[0] > 2147483647:
            raise ValueError("Opaque attribute contents must have length 1..INT32_MAX")
        self._writable()
        cdef blosc2_store_vlmeta* meta = self._get()
        cdef bint created = meta == NULL
        cdef int rc
        if created:
            meta = blosc2_store_vlmeta_new()
            if meta == NULL:
                raise MemoryError("Could not allocate store metadata")
        try:
            rc = blosc2_store_vlmeta_exists(meta, encoded)
            if rc == BLOSC2_ERROR_NOT_FOUND:
                rc = blosc2_store_vlmeta_add(meta, encoded, <uint8_t*>&content[0], content.shape[0], NULL)
            elif rc >= 0:
                rc = blosc2_store_vlmeta_update(meta, encoded, <uint8_t*>&content[0], content.shape[0], NULL)
            check_no_error(rc, "Could not set store attribute")
            if created:
                if isinstance(self.owner, TreeStore):
                    rc = blosc2_tree_store_set_vlmeta((<TreeStore>self.owner).tstore, self.path, meta)
                else:
                    rc = blosc2_dict_store_set_vlmeta((<DictStore>self.owner).dstore, meta)
                check_no_error(rc, "Could not attach store metadata")
                created = False
        finally:
            if created:
                blosc2_store_vlmeta_free(meta)

    def get(self, name):
        cdef bytes encoded = self._name(name)
        cdef blosc2_store_vlmeta* meta = self._get()
        if meta == NULL:
            raise KeyError(name)
        cdef uint8_t* content = NULL
        cdef int32_t length = 0
        cdef int rc = blosc2_store_vlmeta_get(meta, encoded, &content, &length)
        try:
            if rc == BLOSC2_ERROR_NOT_FOUND:
                raise KeyError(name)
            check_no_error(rc, "Could not get store attribute")
            return (<char*>content)[:length]
        finally:
            free(content)

    def remove(self, name):
        cdef bytes encoded = self._name(name)
        self._writable()
        cdef blosc2_store_vlmeta* meta = self._get()
        if meta == NULL:
            raise KeyError(name)
        cdef int rc = blosc2_store_vlmeta_delete(meta, encoded)
        if rc == BLOSC2_ERROR_NOT_FOUND:
            raise KeyError(name)
        check_no_error(rc, "Could not remove store attribute")

    def exists(self, name):
        cdef bytes encoded = self._name(name)
        cdef blosc2_store_vlmeta* meta = self._get()
        if meta == NULL:
            return False
        cdef int rc = blosc2_store_vlmeta_exists(meta, encoded)
        if rc == BLOSC2_ERROR_NOT_FOUND:
            return False
        check_no_error(rc, "Could not check store attribute")
        return True

    def keys(self):
        cdef blosc2_store_vlmeta* meta = self._get()
        if meta == NULL:
            return []
        cdef size_t count = blosc2_store_vlmeta_get_length(meta)
        if count == 0:
            return []
        cdef char** names = <char**>malloc(count * sizeof(char*))
        if names == NULL:
            raise MemoryError("Could not allocate metadata names")
        try:
            check_no_error(blosc2_store_vlmeta_get_names(meta, names), "Could not list store attributes")
            return [names[i].decode("utf-8") for i in range(count)]
        finally:
            # Names are borrowed; only this array belongs to the proxy.
            free(names)
