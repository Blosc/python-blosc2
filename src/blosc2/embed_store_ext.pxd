#######################################################################
# Copyright (c) 2019-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#######################################################################

#cython: language_level=3
import cython
from .blosc2_ext cimport (
    c_bool,
    blosc2_storage,
    blosc2_io,
    blosc2_schunk,
    blosc2_cparams,
    blosc2_dparams,
    uint8_t,
    int32_t,
)

cdef extern from "blosc2/embed-store.h":
    ctypedef struct blosc2_embed_store:
        pass

    ctypedef struct blosc2_embed_store_iter:
        pass

    ctypedef enum b2_es_open_mode:
        B2_ES_RDONLY
        B2_ES_WRONLY
        B2_ES_RDWR

    ctypedef enum b2_es_value_tag:
        B2_ES_VALUE_LOCAL
        B2_ES_VALUE_REMOTE

    cdef struct Remote:
        const uint8_t* urlbase
        const uint8_t* path

    ctypedef struct b2_es_item:
        b2_es_value_tag tag
        blosc2_schunk* schunk
        Remote remote

    int blosc2_embed_store_new(blosc2_embed_store** estore, blosc2_storage* storage, int32_t chunksize)
    void blosc2_embed_store_free(blosc2_embed_store* estore)
    int blosc2_embed_store_open(blosc2_embed_store** estore, const uint8_t* urlpath, b2_es_open_mode open_mode)
    int blosc2_embed_store_open_udio(blosc2_embed_store** estore, const uint8_t* urlpath, b2_es_open_mode open_mode, blosc2_io* io)
    int blosc2_embed_store_close(blosc2_embed_store* estore)
    c_bool blosc2_embed_store_contains_key(blosc2_embed_store* estore, const uint8_t* key)
    int blosc2_embed_store_get(blosc2_embed_store* estore, const uint8_t* key, b2_es_item* item)
    int blosc2_embed_store_set(blosc2_embed_store* estore, const uint8_t* key, blosc2_schunk* schunk)
    int blosc2_embed_store_set_remote(blosc2_embed_store* estore, const uint8_t* key, const uint8_t* urlbase, const uint8_t* path)
    int blosc2_embed_store_remove(blosc2_embed_store* estore, const uint8_t* key)
    size_t blosc2_embed_store_get_length(blosc2_embed_store* estore)
    b2_es_open_mode blosc2_embed_store_get_open_mode(blosc2_embed_store* estore)
    int blosc2_embed_store_get_version(blosc2_embed_store* estore)
    int blosc2_embed_store_from_schunk(blosc2_embed_store** estore, blosc2_schunk* schunk, c_bool copy)
    int blosc2_embed_store_to_buffer(blosc2_embed_store* estore, uint8_t** pbuf, size_t* pbuf_size)
    blosc2_embed_store_iter* blosc2_embed_store_iter_new(blosc2_embed_store* estore)
    c_bool blosc2_embed_store_iter_next( blosc2_embed_store_iter* iter )
    const uint8_t* blosc2_embed_store_iter_get_key( blosc2_embed_store_iter* iter )
    int blosc2_embed_store_iter_get_container( blosc2_embed_store_iter* iter, b2_es_item* item )
    void blosc2_embed_store_iter_free( blosc2_embed_store_iter* iter )

    int blosc2_embed_store_get_cparams(blosc2_embed_store* estore, blosc2_cparams** cparams)
    int blosc2_embed_store_get_dparams(blosc2_embed_store* estore, blosc2_dparams** dparams)
    int blosc2_embed_store_get_mmap_mode(blosc2_embed_store* estore, char** mode)
