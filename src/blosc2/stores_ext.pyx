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
from libc.stdlib cimport malloc, free
from libc.string cimport memcpy

import blosc2
from typing import NamedTuple
cimport numpy as np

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

cdef object python_object_from_blosc2_store_value(blosc2_store_value* value, blosc2_store_open_mode mode):
    py_mode = to_py_open_mode(mode)
    cdef str decoded_urlbase
    cdef str decoded_path
    if value.tag == BLOSC2_STORE_VALUE_SCHUNK:
        return schunk_from_blosc2_schunk(value.schunk, py_mode, is_view=not value.needs_free)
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

cdef class EmbedStore_Iterator:
    cdef blosc2_embed_store_iter* iterator
    cdef EmbedStore _owner

    def __cinit__(self, EmbedStore store not None):
        self._owner = store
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
        cdef c_bool do_next = blosc2_embed_store_iter_next(self.iterator)
        if not do_next:
            raise StopIteration

    cdef str _get_key(self):
        cdef const char* key = <const char*> blosc2_embed_store_iter_get_key(self.iterator)
        cdef str decoded = key.decode("utf-8")
        return decoded

    cdef object _get_container(self):
        cdef blosc2_store_value value
        check_no_error( blosc2_embed_store_iter_get_container(self.iterator, &value), f"Could not get value from iterator" )

        item = python_object_from_blosc2_store_value(&value, blosc2_embed_store_get_open_mode(self._owner.estore))
        if value.tag == BLOSC2_STORE_VALUE_REMOTE:
            # Obtain a C2Array
            if self._owner.deserialize is blosc2.DeserializeMode.SAFE:
                raise blosc2.UnsafeDeserializationError("c2array", location=f"EmbedStore")
            return blosc2.open(
                blosc2.URLPath(item.path, urlbase=item.urlbase), mode="r", deserialize="full"
            )
        return item # This is either a SChunk or a NDArray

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
    cdef blosc2_embed_store* estore

    def __cinit__(self, EmbedStore store):
        self.estore = store.estore

    def __dealloc__(self):
        ... # Does nothing

    def exists(self, key):
        cdef bytes name = key.encode("utf-8") if isinstance(key, str) else key
        cdef int rc = blosc2_embed_store_meta_exists(self.estore, name)
        return <bint> rc >= 0

    def get(self, key):
        cdef bytes name = key.encode("utf-8") if isinstance(key, str) else key
        if blosc2_embed_store_meta_exists(self.estore, name) < 0:
            raise KeyError(key)
        cdef uint8_t* content = NULL
        cdef int32_t content_len = 0
        check_no_error( blosc2_embed_store_meta_get(self.estore, name, &content, &content_len), f"There was an error while attempting to get a metalayer with name {key}")
        try:
            # meta_get() hands back a malloc'ed copy (NULL for an empty metalayer), so it is
            # the caller's to release.
            if content == NULL:
                return b""
            return content[:content_len]
        finally:
            free(content)

    def set(self, key, content):
        cdef bytes name = key.encode("utf-8") if isinstance(key, str) else key
        cdef bytes encoded_content = content.encode("utf-8") if isinstance(content, str) else bytes(content)
        # Add the metalayer when it does not exist yet, update it otherwise.
        if blosc2_embed_store_meta_exists(self.estore, name) >= 0:
            check_no_error( blosc2_embed_store_meta_update(self.estore, name, encoded_content, len(encoded_content)), f"Could not update the metalayer {key}" )
        else:
            check_no_error( blosc2_embed_store_meta_add(self.estore, name, encoded_content, len(encoded_content)), f"Could not add the metalayer {key}" )

    def __len__(self):
        return blosc2_embed_store_meta_get_length(self.estore)

    def keys(self):
        cdef int n = blosc2_embed_store_meta_get_length(self.estore)
        if n < 0:
            check_no_error(n, "Could not get the number of metalayers")
        if n == 0:
            return []
        cdef char** names = <char**> malloc(n * sizeof(char*))
        if names == NULL:
            raise MemoryError("Could not allocate memory for the metalayer names")
        try:
            # get_names() fills `names` with borrowed pointers to the schunk's own names, so
            # only the array that we allocated is released.
            check_no_error(blosc2_embed_store_meta_get_names(self.estore, names), "Could not get the metalayer names")
            return [names[i].decode("utf-8") for i in range(n)]
        finally:
            free(<void*> names)

cdef class EmbedStore:
    cdef blosc2_embed_store* estore

    def __cinit__(self):
        self.estore = NULL

    def __dealloc__(self):
        if self.estore != NULL:
            blosc2_embed_store_free(self.estore)
            self.estore = NULL

    def __init__(self):
        pass

    def init_new(self, storage, cparams, dparams, *, chunksize: int | None = None, blocksize: int | None = None):
        cdef int32_t c_chunksize = BLOSC2_EMBED_STORE_DEFAULT_CHUNKSIZE if chunksize is None else <int32_t>chunksize
        cdef int32_t c_blocksize = BLOSC2_EMBED_STORE_DEFAULT_BLOCKSIZE if blocksize is None else <int32_t>blocksize
        print(f"EmbedStore.init_new(storage='{storage}', cparams='{cparams}', c_chunksize='{c_chunksize}')")
        if storage is None and cparams is None and dparams is None:
            check_no_error( blosc2_embed_store_new(&self.estore, NULL, c_chunksize, c_blocksize), "Could not create EmbedStore" )
            return

        cdef blosc2_cparams ccparams
        cdef blosc2_dparams cdparams
        cdef blosc2_storage cstorage = BLOSC2_STORAGE_DEFAULTS
        cstorage.cparams = &ccparams
        cstorage.dparams = &cdparams
        cstorage.io = NULL
        create_cparams_from_kwargs(&ccparams, cparams.__dict__)
        create_dparams_from_kwargs(&cdparams, dparams.__dict__)

        check_no_error( blosc2_embed_store_new(&self.estore, &cstorage, c_chunksize, c_blocksize), "Could not create EmbedStore with storage different from NULL" )


    def init_open(self, urlpath, mode, mmap_mode = None, *, initial_mapping_size = None):
        if urlpath is None or mode is None:
            raise ValueError("Arguments cannot be None")

        if mmap_mode is not None and mmap_mode != "r":
            raise ValueError("If mmap_mode is not None, then it must be equal to 'r'")

        cdef blosc2_store_open_mode open_mode = <blosc2_store_open_mode> to_open_mode(mode)
        cdef bytes encoded_urlpath = urlpath.encode("utf-8")
        cdef blosc2_io io
        cdef blosc2_stdio_mmap* mmap_file = NULL
        if mmap_mode is None:
            check_no_error( blosc2_embed_store_open(&self.estore, encoded_urlpath, open_mode), f"Could not open EmbedStore with urlpath: '{urlpath}'" )
        else:
            io = BLOSC2_IO_DEFAULTS
            mmap_file = <blosc2_stdio_mmap*>malloc(sizeof(blosc2_stdio_mmap))
            if mmap_file == NULL:
                raise MemoryError("Could not allocate memory for blosc2_stdio_mmap")
            memcpy(mmap_file, &BLOSC2_STDIO_MMAP_DEFAULTS, sizeof(BLOSC2_STDIO_MMAP_DEFAULTS))

            mmap_file.needs_free = True
            mmap_mode_ = mmap_mode.encode("utf-8")
            mmap_file.mode = mmap_mode_
            if initial_mapping_size is not None:
                mmap_file.initial_mapping_size = initial_mapping_size

            io.id = BLOSC2_IO_FILESYSTEM_MMAP
            io.params = mmap_file
            #print("EmbedStore.init_open(MMAP ACTIVATED)")
            try:
                check_no_error( blosc2_embed_store_open_udio(&self.estore, encoded_urlpath, open_mode, &io), "Could not open EmbedStore with mmap_mode = 'r'" )
                #print("EmbedStore.init_open(MMAP ACTIVATED) -- PASSED")
            except:
                #print("EmbedStore.init_open(MMAP_ACTIVATED) -- Exception raised !! 0o0")
                if io.params != NULL:
                    free(io.params)
                raise # Propagate the exception

    def version(self):
        cdef int rc = blosc2_embed_store_get_version(self.estore)
        check_no_error( rc, "Could not retrieve EmbedStore's verison" )
        return rc

    def get(self, key, default=None):
        cdef bytes encoded_key = key.encode("utf-8")
        cdef blosc2_store_value value
        cdef int rc = blosc2_embed_store_get(self.estore, encoded_key, &value)
        if rc < 0: # This also includes BLOSC2_ERROR_NOT_FOUND
            return default
        item = python_object_from_blosc2_store_value(&value, blosc2_embed_store_get_open_mode(self.estore))

        if isinstance(item, RemoteValue):
            # Obtain a C2Array
            if self.deserialize is blosc2.DeserializeMode.SAFE:
                raise blosc2.UnsafeDeserializationError("c2array", location=f"EmbedStore")
            return blosc2.open(
                blosc2.URLPath(item.path, urlbase=item.urlbase,), mode="r", deserialize="full"
            )

        return item

    cdef _set_schunk(self, key, blosc2_schunk* schunk):
        cdef bytes encoded_key = key.encode("utf-8")
        cdef blosc2_store_value value
        value.tag = BLOSC2_STORE_VALUE_SCHUNK
        value.schunk = schunk
        check_no_error( blosc2_embed_store_set(self.estore, encoded_key, &value), f"Could not set element with key {key}" )

    cdef _set_ndarray(self, key, b2nd_array_t* arr):
        cdef blosc2_schunk* schunk = arr.sc
        self._set_schunk(key, schunk)

    cdef _set_remote(self, key, urlbase: str, path: str):
        cdef bytes encoded_key = key.encode("utf-8")
        cdef bytes encoded_urlbase = urlbase.encode("utf-8")
        cdef bytes encoded_path = path.encode("utf-8")
        cdef blosc2_store_value value
        value.tag = BLOSC2_STORE_VALUE_REMOTE
        value.remote.urlbase = encoded_urlbase
        value.remote.path = encoded_path
        check_no_error( blosc2_embed_store_set(self.estore, encoded_key, &value), "Could not set C2Array in EmbedStore" )

    def set(self, key, value):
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
        cdef bytes encoded_key = key.encode("utf-8")
        check_no_error( blosc2_embed_store_remove(self.estore, encoded_key), f"Could not remove element with key {key}" )

    def contains_key(self, key):
        cdef bytes encoded_key = key.encode("utf-8")
        cdef c_bool contains = blosc2_embed_store_contains_key(self.estore, encoded_key)
        return <bint>contains

    def flush(self):
        check_no_error( blosc2_embed_store_flush(self.estore), f"Could not serialize metadata in EmbedStore" )

    def get_storage(self):
        raise NotImplementedError

    def get_cparams(self):
        cdef blosc2_cparams* c_cparams = NULL
        check_no_error( blosc2_embed_store_get_cparams(self.estore, &c_cparams), "Could not get cparams" )

        if c_cparams.compcode in blosc2.Codec._value2member_map_:
            codec = blosc2.Codec(c_cparams.compcode)
        else:
            # User codec
            codec = c_cparams.compcode

        filters = [0] * BLOSC2_MAX_FILTERS
        filters_meta = [0] * BLOSC2_MAX_FILTERS
        for i in range(BLOSC2_MAX_FILTERS):
            if c_cparams.filters[i] in blosc2.Filter._value2member_map_:
                filters[i] = blosc2.Filter(c_cparams.filters[i])
            else:
                # User filter
                filters[i] = c_cparams.filters[i]
            filters_meta[i] = c_cparams.filters_meta[i]

        cparams = blosc2.CParams(
            codec=codec,
            codec_meta=c_cparams.compcode_meta,
            clevel=c_cparams.clevel,
            use_dict=bool(c_cparams.use_dict),
            typesize=c_cparams.typesize,
            nthreads=c_cparams.nthreads,
            blocksize=c_cparams.blocksize,
            splitmode=blosc2.SplitMode(c_cparams.splitmode),
            tuner=blosc2.Tuner(c_cparams.tuner_id),
            filters=filters,
            filters_meta=filters_meta,
        )

        free(c_cparams)
        return cparams

    def get_dparams(self):
        cdef blosc2_dparams* c_dparams = NULL
        check_no_error( blosc2_embed_store_get_dparams(self.estore, &c_dparams), "Could not get dparams" )
        dparams = blosc2.DParams(nthreads=c_dparams.nthreads)
        free(c_dparams)
        return dparams

    def get_mode(self):
        return to_py_open_mode( blosc2_embed_store_get_open_mode(self.estore) )

    def get_mmap_mode(self):
        cdef char* c_mode = NULL
        check_no_error( blosc2_embed_store_get_mmap_mode(self.estore, &c_mode), "Could not get c_mode" )
        mode = c_mode.decode("utf-8")
        free(c_mode)
        return mode

    def __len__(self):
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
        check_no_error( blosc2_embed_store_flush(self.estore), "Could not serialize EmbedStore's metadata when converting to cframe" )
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

        item = python_object_from_blosc2_store_value(&value, blosc2_dict_store_get_open_mode(self._owner.dstore))
        if value.tag == BLOSC2_STORE_VALUE_REMOTE:
            # Obtain a C2Array
            if self._owner.deserialize is blosc2.DeserializeMode.SAFE:
                raise blosc2.UnsafeDeserializationError("c2array", location=f"EmbedStore")
            return blosc2.open(
                blosc2.URLPath(item.path, urlbase=item.urlbase,), mode="r", deserialize="full"
            )
        return item # This is either a SChunk or a NDArray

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

    def __cinit__(self):
        self.dstore = NULL

    def __dealloc__(self):
        if self.dstore != NULL:
            blosc2_dict_store_free(self.dstore)
            self.dstore = NULL

    def init_new(self, urlpath, storage, cparams, dparams, threshold, mmap_mode: str | None = None, *, initial_mapping_size: int | None = None):
        # Thin wrapper over blosc2_dict_store_new(): the only decision here is whether an inner
        # EmbedStore must be built (from storage/cparams/dparams) or left to the C layer (NULL
        # estore, created when threshold >= 0).  An int64 threshold < 0 means "no inner store".
        cdef int64_t c_threshold = threshold if threshold is not None else -1

        cdef bytes encoded_urlpath
        cdef const uint8_t* c_urlpath = NULL
        if urlpath is not None:
            encoded_urlpath = urlpath.encode("utf-8")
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
        if urlpath is None or mode is None:
            raise ValueError("Arguments can't be None")

        if mmap_mode is not None and mmap_mode != 'r':
            raise ValueError("If mmap_mode is not None, then it must be equal to 'r'")

        cdef blosc2_store_open_mode open_mode = <blosc2_store_open_mode> to_open_mode(mode)
        cdef bytes encoded_urlpath = urlpath.encode("utf-8")
        # NOTE: blosc2_dict_store_open() has no mmap/io variant yet, so mmap_mode (and
        # initial_mapping_size) can only be validated here, not forwarded to the C layer.
        check_no_error( blosc2_dict_store_open(&self.dstore, encoded_urlpath, open_mode), f"Could not open DictStore with urlpath '{urlpath}' and mode '{mode}'" )

    cdef _set_schunk(self, key, blosc2_schunk* schunk):
        cdef bytes encoded_key = key.encode("utf-8")
        cdef blosc2_store_value value
        value.tag = BLOSC2_STORE_VALUE_SCHUNK
        value.schunk = schunk
        check_no_error( blosc2_dict_store_set(self.dstore, encoded_key, &value), f"Could not set element with key {key}" )

    cdef _set_ndarray(self, key, b2nd_array_t* arr):
        cdef blosc2_schunk* schunk = arr.sc
        self._set_schunk(key, schunk)

    cdef _set_remote(self, key, urlbase: str, path: str):
        cdef bytes encoded_key = key.encode("utf-8")
        cdef bytes encoded_urlbase = urlbase.encode("utf-8")
        cdef bytes encoded_path = path.encode("utf-8")
        cdef blosc2_store_value value
        value.tag = BLOSC2_STORE_VALUE_REMOTE
        value.remote.urlbase = encoded_urlbase
        value.remote.path = encoded_path
        check_no_error( blosc2_dict_store_set(self.dstore, encoded_key, &value), "Could not set C2Array in EmbedStore" )

    def set(self, key, value):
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

    def get(self, key, default=None):
        cdef bytes encoded_key = key.encode("utf-8")
        cdef blosc2_store_value value
        cdef int rc = blosc2_dict_store_get(self.dstore, encoded_key, &value)
        cdef object item = None
        if rc == BLOSC2_ERROR_NOT_FOUND:
            print(f"DictStore.get(key='{key}'): BLOSC2_ERROR_NOT_FOUND")
            return default
        elif rc < 0:
            check_no_error(rc, f"An error occurred while attempting to get a value")

        item = python_object_from_blosc2_store_value(&value, blosc2_dict_store_get_open_mode(self.dstore))
        if isinstance(item, RemoteValue):
            # Obtain a C2Array
            if self.deserialize is blosc2.DeserializeMode.SAFE:
                raise blosc2.UnsafeDeserializationError("c2array", location=f"EmbedStore")
            return blosc2.open(
                blosc2.URLPath(item.path, urlbase=item.urlbase,), mode="r", deserialize="full"
            )

        return item

    def contains(self, key: str) -> bool:
        cdef bytes encoded_key = key.encode("utf-8")
        return <bint> blosc2_dict_store_contains_key(self.dstore, encoded_key)

    def remove(self, key):
        cdef bytes encoded_key = key.encode("utf-8")
        check_no_error( blosc2_dict_store_remove(self.dstore, encoded_key), f"Could not remove pair with key {key}" )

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
