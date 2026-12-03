#######################################################################
# Copyright (c) 2026-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#######################################################################

#cython: language_level=3
import cython
from .blosc2_ext cimport (
    c_bool,
    uint8_t,
    int64_t,
    int32_t,
    blosc2_io,
    blosc2_cparams,
    blosc2_storage,
    blosc2_dparams,
    blosc2_schunk,
)
from libc.stddef cimport size_t

cdef extern from "stores.h":
    ctypedef enum blosc2_store_value_tag:
        BLOSC2_STORE_VALUE_SCHUNK
        BLOSC2_STORE_VALUE_REMOTE

    ctypedef enum blosc2_store_open_mode:
        BLOSC2_STORE_OPEN_MODE_RDONLY
        BLOSC2_STORE_OPEN_MODE_WRONLY
        BLOSC2_STORE_OPEN_MODE_RDWR

    # This struct is not defined in stores.h
    ctypedef struct b2_store_remote:
        uint8_t* urlbase
        uint8_t* path

    ctypedef struct blosc2_store_value:
        blosc2_store_value_tag tag
        blosc2_schunk* schunk
        b2_store_remote remote
        c_bool needs_free

    # Opaque type
    ctypedef struct blosc2_embed_store:
        pass

    # Opaque type
    ctypedef struct blosc2_embed_store_iter:
        pass

    cdef int BLOSC2_EMBED_STORE_DEFAULT_CHUNKSIZE
    cdef int BLOSC2_EMBED_STORE_DEFAULT_BLOCKSIZE

    int blosc2_embed_store_new(blosc2_embed_store** estore, blosc2_storage* storage, int32_t chunksize, int32_t bloscksize)
    void blosc2_embed_store_free(blosc2_embed_store* estore)
    int blosc2_embed_store_open(blosc2_embed_store** estore, const uint8_t* urlpath, blosc2_store_open_mode mode)
    int blosc2_embed_store_open_udio(blosc2_embed_store** estore, const uint8_t* urlpath, blosc2_store_open_mode mode, blosc2_io* io)
    int blosc2_embed_store_flush(blosc2_embed_store* estore)
    c_bool blosc2_embed_store_contains_key(blosc2_embed_store* estore, const uint8_t* key)
    int blosc2_embed_store_get(blosc2_embed_store* estore, const uint8_t* key, blosc2_store_value* value)
    int blosc2_embed_store_set(blosc2_embed_store* estore, const uint8_t* key, blosc2_store_value* value)
    int blosc2_embed_store_remove(blosc2_embed_store* estore, const uint8_t* key)
    size_t blosc2_embed_store_get_length(blosc2_embed_store* estore)
    blosc2_store_open_mode blosc2_embed_store_get_open_mode(blosc2_embed_store* estore)
    int blosc2_embed_store_get_version(blosc2_embed_store* estore)
    int blosc2_embed_store_from_schunk(blosc2_embed_store** estore, blosc2_schunk* schunk, c_bool copy)
    int blosc2_embed_store_to_buffer(blosc2_embed_store* estore, uint8_t** pbuf, size_t* pbuf_size)
    blosc2_embed_store_iter* blosc2_embed_store_iter_new(blosc2_embed_store* estore)
    c_bool blosc2_embed_store_iter_next( blosc2_embed_store_iter* iter )
    const uint8_t* blosc2_embed_store_iter_get_key( blosc2_embed_store_iter* iter )
    int blosc2_embed_store_iter_get_container( blosc2_embed_store_iter* iter, blosc2_store_value* value )
    void blosc2_embed_store_iter_free( blosc2_embed_store_iter* iter )

    int blosc2_embed_store_get_cparams(blosc2_embed_store* estore, blosc2_cparams** cparams)
    int blosc2_embed_store_get_dparams(blosc2_embed_store* estore, blosc2_dparams** dparams)
    int blosc2_embed_store_get_mmap_mode(blosc2_embed_store* estore, char** mode)

    int blosc2_embed_store_meta_exists(blosc2_embed_store* estore, const char* name)
    int blosc2_embed_store_meta_add(blosc2_embed_store* estore, const char* name, uint8_t* content, int32_t content_len)
    int blosc2_embed_store_meta_update(blosc2_embed_store* estore, const char* name, uint8_t* content, int32_t content_len)
    int blosc2_embed_store_meta_get(blosc2_embed_store* estore, const char* name, uint8_t** content, int32_t* content_len)
    int blosc2_embed_store_meta_get_length(blosc2_embed_store* estore)
    int blosc2_embed_store_meta_get_names(blosc2_embed_store* estore, char** names)

    # Opaque type
    ctypedef struct blosc2_dict_store:
        pass

    # Opaque type
    ctypedef struct blosc2_dict_store_iter:
        pass

    int blosc2_dict_store_new(blosc2_dict_store** dstore, const uint8_t* urlpath, blosc2_embed_store* estore, int64_t threshold)
    int blosc2_dict_store_open(blosc2_dict_store** dstore, const uint8_t* urlpath, blosc2_store_open_mode mode)
    int blosc2_dict_store_close(blosc2_dict_store* dstore)
    void blosc2_dict_store_free(blosc2_dict_store* dstore)
    int blosc2_dict_store_to_b2z(blosc2_dict_store* dstore, const uint8_t* destination_urlpath)
    int blosc2_dict_store_to_b2d(blosc2_dict_store* dstore, const uint8_t* urlpath)
    int blosc2_dict_store_to_buffer(blosc2_dict_store* dstore, void** pbuffer, size_t* psize)
    int blosc2_dict_store_from_buffer(blosc2_dict_store** dstore, void* buffer, size_t size)
    size_t blosc2_dict_store_get_length(blosc2_dict_store* dstore)
    size_t blosc2_dict_store_get_capacity(blosc2_dict_store* dstore)
    blosc2_store_open_mode blosc2_dict_store_get_open_mode(blosc2_dict_store* dstore)
    c_bool blosc2_dict_store_contains_key(blosc2_dict_store* dstore, const uint8_t* key)
    int blosc2_dict_store_get(blosc2_dict_store* dstore, const uint8_t* key, blosc2_store_value* item)
    int blosc2_dict_store_set(blosc2_dict_store* dstore, const uint8_t* key, blosc2_store_value* value)
    int64_t blosc2_dict_store_get_threshold(blosc2_dict_store* dstore)
    int blosc2_dict_store_set_threshold(blosc2_dict_store* dstore, int64_t threshold)
    int blosc2_dict_store_remove(blosc2_dict_store* dstore, const uint8_t* key)
    blosc2_dict_store_iter* blosc2_dict_store_iter_new( blosc2_dict_store* dstore )
    void blosc2_dict_store_iter_free( blosc2_dict_store_iter* iter )
    c_bool blosc2_dict_store_iter_next( blosc2_dict_store_iter *iter )
    const uint8_t* blosc2_dict_store_iter_get_key( blosc2_dict_store_iter *iter )
    int blosc2_dict_store_iter_get_container( blosc2_dict_store_iter *iter, blosc2_store_value* item )
