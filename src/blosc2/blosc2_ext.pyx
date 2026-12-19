#######################################################################
# Copyright (c) 2019-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#######################################################################

#cython: language_level=3

import glob
import os
import dataclasses
import ast
import atexit
import pathlib
import sys
import functools
import time
import warnings
import weakref
from threading import RLock

import _ctypes

import cython
from cpython cimport (
    Py_buffer,
    PyBUF_SIMPLE,
    PyBUF_WRITABLE,
    PyBuffer_Release,
    PyBytes_AsString,
    PyBytes_FromStringAndSize,
    PyObject_GetBuffer,
)
from cpython.bool cimport PyBool_Check
from cpython.exc cimport PyErr_Occurred
from cpython.long cimport PyLong_Check
from cpython.number cimport PyIndex_Check
from cpython.pyport cimport PY_SSIZE_T_MAX, PY_SSIZE_T_MIN
from cpython.ref cimport PyObject, Py_INCREF, Py_DECREF, Py_XDECREF
from cpython.pycapsule cimport PyCapsule_GetPointer, PyCapsule_New
from cpython.slice cimport PySlice_AdjustIndices, PySlice_Check, PySlice_Unpack
from cython.operator cimport dereference
from libc.stdint cimport uintptr_t
from libc.stdlib cimport free, malloc, realloc, calloc
from libc.stdlib cimport abs as c_abs
from libc.string cimport memcpy, memset, strcpy, strdup, strlen
from libcpp cimport bool as c_bool

from enum import Enum

import numpy as np
from msgpack import packb, unpackb

import blosc2

cimport numpy as np

np.import_array()

cdef extern from "<stdint.h>":
    ctypedef   signed char  int8_t
    ctypedef   signed short int16_t
    ctypedef   signed int   int32_t
    ctypedef   signed long  int64_t
    ctypedef unsigned char  uint8_t
    ctypedef unsigned short uint16_t
    ctypedef unsigned int   uint32_t
    ctypedef unsigned long long uint64_t

cdef extern from "<stdio.h>":
    int printf(const char *format, ...) nogil

cdef extern from "b2nd_matmul.h":
    ctypedef enum b2nd_matmul_backend:
        B2_MATMUL_BACKEND_AUTO
        B2_MATMUL_BACKEND_NAIVE
        B2_MATMUL_BACKEND_ACCELERATE
        B2_MATMUL_BACKEND_CBLAS

    int b2nd_has_accelerate() nogil
    int b2nd_has_cblas() nogil
    void b2nd_clear_cblas_candidates()
    int b2nd_add_cblas_candidate(const char *path)
    int b2nd_init_cblas()
    void b2nd_set_matmul_backend(int backend) nogil
    int b2nd_get_matmul_backend() nogil
    int b2nd_get_selected_matmul_backend() nogil
    const char *b2nd_get_matmul_backend_name() nogil
    const char *b2nd_get_selected_matmul_backend_name() nogil
    const char *b2nd_get_loaded_cblas_path() nogil


def _discover_matmul_cblas_candidates():
    if sys.platform == "darwin":
        return []

    prefix = pathlib.Path(sys.prefix)
    if sys.platform.startswith("win"):
        libdirs = [prefix / "Library" / "bin", prefix / "Library" / "lib", prefix / "DLLs"]
        patterns = [
            "mkl_rt.dll",
            "libopenblas*.dll",
            "openblas*.dll",
            "cblas.dll",
            "blas.dll",
        ]
    else:
        libdirs = [prefix / "lib", prefix / "lib64"]
        patterns = [
            "libcblas.so",
            "libcblas.so.*",
            "libopenblas.so",
            "libopenblas.so.*",
            "libflexiblas.so",
            "libflexiblas.so.*",
            "libblis.so",
            "libblis.so.*",
            "libmkl_rt.so",
            "libmkl_rt.so.*",
            "libblas.so",
            "libblas.so.*",
        ]

    try:
        config = np.show_config(mode="dicts")
        blas_cfg = config.get("Build Dependencies", {}).get("blas", {})
        libdir = blas_cfg.get("lib directory")
        if libdir:
            libdirs.insert(0, pathlib.Path(libdir))
    except Exception:
        pass

    candidates = []
    seen = set()
    for libdir in libdirs:
        if not libdir.exists():
            continue
        for pattern in patterns:
            for match in sorted(glob.glob(str(libdir / pattern))):
                resolved = pathlib.Path(match).resolve()
                path = str(resolved)
                if path not in seen and resolved.exists():
                    seen.add(path)
                    candidates.append(path)
    return candidates


def _configure_matmul_cblas_backend():
    cdef bytes path_bytes

    b2nd_clear_cblas_candidates()
    for path in _discover_matmul_cblas_candidates():
        path_bytes = os.fsencode(path)
        b2nd_add_cblas_candidate(path_bytes)
    b2nd_init_cblas()


_configure_matmul_cblas_backend()

cdef extern from "blosc2.h":

    ctypedef enum:
        BLOSC2_MAX_FILTERS
        BLOSC2_DEFINED_FILTERS_START
        BLOSC2_DEFINED_FILTERS_STOP
        BLOSC2_GLOBAL_REGISTERED_FILTERS_START
        BLOSC2_GLOBAL_REGISTERED_FILTERS_STOP
        BLOSC2_GLOBAL_REGISTERED_FILTERS
        BLOSC2_USER_REGISTERED_FILTERS_START
        BLOSC2_USER_REGISTERED_FILTERS_STOP
        BLOSC2_MAX_UDFILTERS
        BLOSC2_MAX_METALAYERS
        BLOSC2_MAX_VLMETALAYERS
        BLOSC2_PREFILTER_INPUTS_MAX
        BLOSC_MAX_CODECS
        BLOSC_MIN_HEADER_LENGTH
        BLOSC_EXTENDED_HEADER_LENGTH
        BLOSC2_MAX_OVERHEAD
        BLOSC2_MAX_BUFFERSIZE
        BLOSC2_MAXBLOCKSIZE
        BLOSC2_MAXTYPESIZE
        BLOSC_MAX_TYPESIZE
        BLOSC_MIN_BUFFERSIZE

    ctypedef enum:
        BLOSC2_SPECIAL_ZERO
        BLOSC2_SPECIAL_NAN
        BLOSC2_SPECIAL_VALUE
        BLOSC2_SPECIAL_UNINIT

    ctypedef enum:
        BLOSC_DOSHUFFLE
        BLOSC_DOBITSHUFFLE
        BLOSC_UDCODEC_FORMAT
        BLOSC2_CHUNK_FLAGS
        BLOSC2_CHUNK_FILTER_CODES

    ctypedef enum:
        BLOSC2_VERSION_STRING
        BLOSC2_VERSION_REVISION
        BLOSC2_VERSION_DATE

    ctypedef enum:
        BLOSC2_ERROR_SUCCESS
        BLOSC2_ERROR_FAILURE
        BLOSC2_ERROR_STREAM
        BLOSC2_ERROR_DATA
        BLOSC2_ERROR_MEMORY_ALLOC
        BLOSC2_ERROR_READ_BUFFER
        BLOSC2_ERROR_WRITE_BUFFER
        BLOSC2_ERROR_CODEC_SUPPORT
        BLOSC2_ERROR_CODEC_PARAM
        BLOSC2_ERROR_CODEC_DICT
        BLOSC2_ERROR_VERSION_SUPPORT
        BLOSC2_ERROR_INVALID_HEADER
        BLOSC2_ERROR_INVALID_PARAM
        BLOSC2_ERROR_FILE_READ
        BLOSC2_ERROR_FILE_WRITE
        BLOSC2_ERROR_FILE_OPEN
        BLOSC2_ERROR_NOT_FOUND
        BLOSC2_ERROR_RUN_LENGTH
        BLOSC2_ERROR_FILTER_PIPELINE
        BLOSC2_ERROR_CHUNK_INSERT
        BLOSC2_ERROR_CHUNK_APPEND
        BLOSC2_ERROR_CHUNK_UPDATE
        BLOSC2_ERROR_2GB_LIMIT
        BLOSC2_ERROR_SCHUNK_COPY
        BLOSC2_ERROR_FRAME_TYPE
        BLOSC2_ERROR_FILE_TRUNCATE
        BLOSC2_ERROR_THREAD_CREATE
        BLOSC2_ERROR_POSTFILTER
        BLOSC2_ERROR_FRAME_SPECIAL
        BLOSC2_ERROR_SCHUNK_SPECIAL
        BLOSC2_ERROR_PLUGIN_IO
        BLOSC2_ERROR_FILE_REMOVE
        BLOSC2_ERROR_NULL_POINTER

    ctypedef enum:
        BLOSC2_DEFINED_CODECS_START
        BLOSC2_DEFINED_CODECS_STOP
        BLOSC2_GLOBAL_REGISTERED_CODECS_START
        BLOSC2_GLOBAL_REGISTERED_CODECS_STOP
        BLOSC2_GLOBAL_REGISTERED_CODECS
        BLOSC2_USER_REGISTERED_CODECS_START
        BLOSC2_USER_REGISTERED_CODECS_STOP

    ctypedef enum:
        BLOSC2_IO_FILESYSTEM
        BLOSC2_IO_FILESYSTEM_MMAP
        BLOSC_IO_LAST_BLOSC_DEFINED
        BLOSC_IO_LAST_REGISTERED

    cdef int INT_MAX

    void blosc2_init()
    void blosc2_destroy()

    int blosc1_compress(int clevel, int doshuffle, size_t typesize,
                       size_t nbytes, const void* src, void* dest,
                       size_t destsize)

    int blosc1_decompress(const void* src, void* dest, size_t destsize)

    int blosc1_getitem(const void* src, int start, int nitems, void* dest)

    int blosc2_getitem(const void* src, int32_t srcsize, int start, int nitems,
                       void* dest, int32_t destsize)

    ctypedef void(*blosc2_threads_callback)(void *callback_data, void (*dojob)(void *), int numjobs,
                                            size_t jobdata_elsize, void *jobdata)

    void blosc2_set_threads_callback(blosc2_threads_callback callback, void *callback_data)

    int16_t blosc2_set_nthreads(int16_t nthreads)
    int BLOSC2_PREFETCH_MAX_NTHREADS
    int BLOSC2_PREFETCH_MIN_PIECE_SIZE
    int blosc2_set_prefetch(int nthreads, int64_t max_ahead, int64_t piece_size)

    const char* blosc1_get_compressor()

    int blosc1_set_compressor(const char* compname)

    void blosc2_set_delta(int dodelta)

    int blosc2_compname_to_compcode(const char* compname)

    const char* blosc2_list_compressors()

    int blosc2_get_complib_info(const char* compname, char** complib,
                               char** version)

    int blosc2_free_resources()

    int blosc2_cbuffer_sizes(const void* cbuffer, int32_t* nbytes,
                             int32_t* cbytes, int32_t* blocksize) nogil

    int blosc1_cbuffer_validate(const void* cbuffer, size_t cbytes, size_t* nbytes)

    void blosc1_cbuffer_metainfo(const void* cbuffer, size_t* typesize, int* flags) nogil

    void blosc1_cbuffer_versions(const void* cbuffer, int* version, int* versionlz)

    const char* blosc2_cbuffer_complib(const void* cbuffer)


    ctypedef struct blosc2_context:
        pass

    ctypedef struct blosc2_prefilter_params:
        void* user_data
        const uint8_t* input
        uint8_t* output
        int32_t output_size
        int32_t output_typesize
        int32_t output_offset
        int64_t nchunk
        int32_t nblock
        int32_t tid
        uint8_t* ttmp
        size_t ttmp_nbytes
        blosc2_context* ctx
        c_bool output_is_disposable

    ctypedef struct blosc2_postfilter_params:
        void *user_data
        const uint8_t *input
        uint8_t *output
        int32_t size
        int32_t typesize
        int32_t offset
        int64_t nchunk
        int32_t nblock
        int32_t tid
        uint8_t *ttmp
        size_t ttmp_nbytes
        blosc2_context *ctx

    ctypedef int(*blosc2_prefilter_fn)(blosc2_prefilter_params* params)

    ctypedef int(*blosc2_postfilter_fn)(blosc2_postfilter_params *params)

    ctypedef enum blosc2_second_codec:
        BLOSC2_SECOND_CODEC_NONE
        BLOSC2_SECOND_CODEC_BLOSCLZ
        BLOSC2_SECOND_CODEC_LZ4
        BLOSC2_SECOND_CODEC_LZ4HC
        BLOSC2_SECOND_CODEC_ZLIB
        BLOSC2_SECOND_CODEC_ZSTD

    ctypedef struct blosc2_cparams:
        uint8_t compcode
        uint8_t compcode_meta
        uint8_t clevel
        int use_dict
        int32_t typesize
        int16_t nthreads
        int32_t blocksize
        int32_t splitmode
        void *schunk
        uint8_t filters[BLOSC2_MAX_FILTERS]
        uint8_t filters_meta[BLOSC2_MAX_FILTERS]
        blosc2_prefilter_fn prefilter
        blosc2_prefilter_params* preparams
        int tuner_id
        void* tuner_params
        c_bool instr_codec
        void* codec_params
        void* filter_params[BLOSC2_MAX_FILTERS]
        blosc2_second_codec second_codec

    cdef const blosc2_cparams BLOSC2_CPARAMS_DEFAULTS

    ctypedef struct blosc2_dparams:
        int16_t nthreads
        void* schunk
        blosc2_postfilter_fn postfilter
        blosc2_postfilter_params *postparams
        int32_t typesize

    cdef const blosc2_dparams BLOSC2_DPARAMS_DEFAULTS

    blosc2_context* blosc2_create_cctx(blosc2_cparams cparams) nogil

    blosc2_context* blosc2_create_dctx(blosc2_dparams dparams) nogil

    int blosc2_ctx_get_cparams(blosc2_context *ctx, blosc2_cparams *cparams)

    int blosc2_ctx_get_dparams(blosc2_context *ctx, blosc2_dparams *dparams)

    void blosc2_free_ctx(blosc2_context * context) nogil

    int blosc2_set_maskout(blosc2_context *ctx, c_bool *maskout, int nblocks)
    int blosc2_set_prefilter_full_write(blosc2_context *ctx, c_bool enabled) noexcept nogil


    int blosc2_compress(int clevel, int doshuffle, int32_t typesize,
                        const void * src, int32_t srcsize, void * dest,
                        int32_t destsize) nogil

    int blosc2_decompress(const void * src, int32_t srcsize,
                          void * dest, int32_t destsize)

    int blosc2_compress_ctx(
            blosc2_context * context, const void * src, int32_t srcsize, void * dest,
            int32_t destsize) nogil

    int blosc2_vlcompress_ctx(
            blosc2_context * context, const void * const * srcs, const int32_t * srcsizes,
            int32_t nblocks, void * dest, int32_t destsize) nogil

    int blosc2_decompress_ctx(blosc2_context * context, const void * src,
                              int32_t srcsize, void * dest, int32_t destsize) nogil

    int blosc2_vldecompress_ctx(blosc2_context* context, const void* src,
                                int32_t srcsize, void** dests,
                                int32_t* destsizes, int32_t maxblocks)

    int blosc2_getitem_ctx(blosc2_context* context, const void* src,
                           int32_t srcsize, int start, int nitems, void* dest,
                           int32_t destsize) nogil

    int blosc2_getitem_bytes_ctx(blosc2_context* context, const void* src,
                                 int32_t srcsize, int32_t start, int32_t nbytes,
                                 void* dest, int32_t destsize) nogil



    ctypedef struct blosc2_storage:
        c_bool contiguous
        char* urlpath
        blosc2_cparams* cparams
        blosc2_dparams* dparams
        blosc2_io *io

    cdef const blosc2_storage BLOSC2_STORAGE_DEFAULTS

    ctypedef struct blosc2_frame:
        pass

    ctypedef struct blosc2_metalayer:
        char* name
        uint8_t* content
        int32_t content_len


    ctypedef struct blosc2_tuner:
        void(*init)(void *config, blosc2_context*cctx, blosc2_context*dctx)
        void (*next_blocksize)(blosc2_context *context)
        void(*next_cparams)(blosc2_context *context)
        void(*update)(blosc2_context *context, double ctime)
        void (*free)(blosc2_context *context)
        int id
        char *name

    ctypedef struct blosc2_io:
        uint8_t id
        const char *name
        void* params

    ctypedef struct blosc2_stdio_mmap:
        const char* mode
        int64_t initial_mapping_size
        c_bool needs_free

    cdef const blosc2_stdio_mmap BLOSC2_STDIO_MMAP_DEFAULTS

    ctypedef struct blosc2_stdio_params:
        c_bool locking

    ctypedef struct blosc2_schunk:
        uint8_t version
        uint8_t compcode
        uint8_t compcode_meta
        uint8_t clevel
        uint8_t splitmode
        int32_t typesize
        int32_t blocksize
        int32_t chunksize
        uint8_t filters[BLOSC2_MAX_FILTERS]
        uint8_t filters_meta[BLOSC2_MAX_FILTERS]
        int64_t nchunks
        int64_t current_nchunk
        int64_t nbytes
        int64_t cbytes
        uint8_t** data
        size_t data_len
        blosc2_storage* storage
        blosc2_frame* frame
        blosc2_context* cctx
        blosc2_context* dctx
        blosc2_metalayer *metalayers[BLOSC2_MAX_METALAYERS]
        uint16_t nmetalayers
        blosc2_metalayer *vlmetalayers[BLOSC2_MAX_VLMETALAYERS]
        int16_t nvlmetalayers
        int tuner_id
        void *tuner_params
        int8_t ndim
        int64_t *blockshape
        int64_t change_tick

    blosc2_schunk *blosc2_schunk_new(blosc2_storage *storage)
    blosc2_schunk *blosc2_schunk_copy(blosc2_schunk *schunk, blosc2_storage *storage)
    blosc2_schunk *blosc2_schunk_from_buffer(uint8_t *cframe, int64_t len, c_bool copy)
    blosc2_schunk *blosc2_schunk_open_offset(const char* urlpath, int64_t offset) nogil
    blosc2_schunk* blosc2_schunk_open_offset_udio(const char* urlpath, int64_t offset, const blosc2_io *udio) nogil

    int64_t blosc2_schunk_to_buffer_alloc(blosc2_schunk* schunk,
                                          uint8_t* (*alloc)(int64_t length, void* user_data) noexcept nogil,
                                          void* user_data) nogil
    void blosc2_schunk_avoid_cframe_free(blosc2_schunk *schunk, c_bool avoid_cframe_free)
    int blosc2_schunk_lock(blosc2_schunk *schunk) nogil
    int blosc2_schunk_unlock(blosc2_schunk *schunk) nogil
    int blosc2_schunk_refresh(blosc2_schunk *schunk) nogil
    int64_t blosc2_schunk_to_file(blosc2_schunk* schunk, const char* urlpath)
    int64_t blosc2_schunk_free(blosc2_schunk *schunk) nogil
    int64_t blosc2_schunk_append_chunk(blosc2_schunk *schunk, uint8_t *chunk, c_bool copy)
    int64_t blosc2_schunk_update_chunk(blosc2_schunk *schunk, int64_t nchunk, uint8_t *chunk, c_bool copy)
    int64_t blosc2_schunk_insert_chunk(blosc2_schunk *schunk, int64_t nchunk, uint8_t *chunk, c_bool copy)
    int64_t blosc2_schunk_delete_chunk(blosc2_schunk *schunk, int64_t nchunk)
    int64_t blosc2_schunk_fill_special(blosc2_schunk *schunk, int64_t nitems, int special_value,
                                       int32_t chunksize);

    int64_t blosc2_schunk_append_buffer(blosc2_schunk *schunk, const void *src, int32_t nbytes) nogil
    int64_t blosc2_schunk_insert_buffer(blosc2_schunk *schunk, int64_t nchunk, const void *src,
                                        int32_t nbytes) nogil
    int64_t blosc2_schunk_update_buffer(blosc2_schunk *schunk, int64_t nchunk, const void *src,
                                        int32_t nbytes) nogil
    int blosc2_schunk_decompress_chunk(blosc2_schunk *schunk, int64_t nchunk, void *dest, int32_t nbytes)

    int blosc2_schunk_get_chunk(blosc2_schunk *schunk, int64_t nchunk, uint8_t ** chunk,
                                c_bool *needs_free) nogil
    int blosc2_schunk_get_chunk_range(blosc2_schunk *schunk, int64_t nchunk, int64_t *offset,
                                      int64_t *nbytes)
    int blosc2_schunk_get_lazychunk(blosc2_schunk *schunk, int64_t nchunk, uint8_t ** chunk,
                                    c_bool *needs_free) nogil
    int blosc2_schunk_get_vlblock(blosc2_schunk *schunk, int64_t nchunk, int32_t nblock,
                                  uint8_t **dest, int32_t *destsize)
    int blosc2_schunk_get_slice_buffer(blosc2_schunk *schunk, int64_t start, int64_t stop, void *buffer)
    int blosc2_schunk_set_slice_buffer(blosc2_schunk *schunk, int64_t start, int64_t stop, void *buffer)
    int blosc2_schunk_get_cparams(blosc2_schunk *schunk, blosc2_cparams** cparams)
    int blosc2_schunk_get_dparams(blosc2_schunk *schunk, blosc2_dparams** dparams)
    int blosc2_schunk_reorder_offsets(blosc2_schunk *schunk, int64_t *offsets_order)
    int64_t blosc2_schunk_frame_len(blosc2_schunk* schunk)

    int blosc2_chunk_zeros(blosc2_cparams cparams, const int32_t nbytes, void *dest, int32_t destsize)
    int blosc2_chunk_nans(blosc2_cparams cparams, const int32_t nbytes, void *dest, int32_t destsize)
    int blosc2_chunk_uninit(blosc2_cparams cparams, const int32_t nbytes, void *dest, int32_t destsize)
    int blosc2_chunk_repeatval(blosc2_cparams cparams, const int32_t nbytes,
                               void *dest, int32_t destsize, const void *repeatval)

    int blosc2_meta_exists(blosc2_schunk *schunk, const char *name)
    int blosc2_meta_add(blosc2_schunk *schunk, const char *name, uint8_t *content,
                        int32_t content_len)
    int blosc2_meta_update(blosc2_schunk *schunk, const char *name, uint8_t *content,
                           int32_t content_len)
    int blosc2_meta_get(blosc2_schunk *schunk, const char *name, uint8_t **content,
                        int32_t *content_len)
    int blosc2_vlmeta_exists(blosc2_schunk *schunk, const char *name)
    int blosc2_vlmeta_add(blosc2_schunk *schunk, const char *name,
                          uint8_t *content, int32_t content_len, blosc2_cparams *cparams)
    int blosc2_vlmeta_update(blosc2_schunk *schunk, const char *name,
                             uint8_t *content, int32_t content_len, blosc2_cparams *cparams)
    int blosc2_vlmeta_get(blosc2_schunk *schunk, const char *name,
                          uint8_t **content, int32_t *content_len)
    int blosc2_vlmeta_delete(blosc2_schunk *schunk, const char *name)
    int blosc2_vlmeta_get_names(blosc2_schunk *schunk, char **names)
    int blosc2_vldecompress_block_ctx(blosc2_context* context, const void* src,
                                      int32_t srcsize, int32_t nblock, uint8_t** dest,
                                      int32_t* destsize)


    int blosc1_get_blocksize()
    void blosc1_set_blocksize(size_t blocksize)
    void blosc1_set_schunk(blosc2_schunk *schunk)

    int blosc2_remove_dir(const char *path)
    int blosc2_remove_urlpath(const char *path)

    ctypedef int(*blosc2_codec_encoder_cb)(const uint8_t *input, int32_t input_len, uint8_t *output, int32_t output_len,
                                          uint8_t meta, blosc2_cparams *cparams, const void *chunk)
    ctypedef int(*blosc2_codec_decoder_cb)(const uint8_t *input, int32_t input_len, uint8_t *output, int32_t output_len,
                                          uint8_t meta, blosc2_dparams *dparams, const void *chunk)

    ctypedef struct blosc2_codec:
        uint8_t compcode
        char* compname
        uint8_t complib
        uint8_t version
        blosc2_codec_encoder_cb encoder
        blosc2_codec_decoder_cb decoder

    int blosc2_register_codec(blosc2_codec *codec)

    ctypedef int(*blosc2_filter_forward_cb)(const uint8_t *, uint8_t *, int32_t, uint8_t, blosc2_cparams *, uint8_t)
    ctypedef int(*blosc2_filter_backward_cb)(const uint8_t *, uint8_t *, int32_t, uint8_t, blosc2_dparams *, uint8_t)

    ctypedef struct blosc2_filter:
        uint8_t id
        char* name
        blosc2_filter_forward_cb forward
        blosc2_filter_backward_cb backward

    int blosc2_register_filter(blosc2_filter *filter)

    int blosc2_get_slice_nchunks(blosc2_schunk * schunk, int64_t *start, int64_t *stop, int64_t ** chunks_idx)


cdef extern from "b2nd.h":
    ctypedef enum:
        B2ND_MAX_DIM
        B2ND_MAX_METALAYERS
        B2ND_DEFAULT_DTYPE_FORMAT

    cdef struct chunk_cache_s:
        uint8_t *data
        int64_t nchunk

    ctypedef struct b2nd_array_t:
        blosc2_schunk* sc
        int64_t shape[B2ND_MAX_DIM]
        int32_t chunkshape[B2ND_MAX_DIM]
        int64_t extshape[B2ND_MAX_DIM]
        int32_t blockshape[B2ND_MAX_DIM]
        int64_t extchunkshape[B2ND_MAX_DIM]
        int64_t nitems
        int32_t chunknitems
        int64_t extnitems
        int32_t blocknitems
        int64_t extchunknitems
        int8_t ndim
        chunk_cache_s chunk_cache
        int64_t item_array_strides[B2ND_MAX_DIM]
        int64_t item_chunk_strides[B2ND_MAX_DIM]
        int64_t item_extchunk_strides[B2ND_MAX_DIM]
        int64_t item_block_strides[B2ND_MAX_DIM]
        int64_t block_chunk_strides[B2ND_MAX_DIM]
        int64_t chunk_array_strides[B2ND_MAX_DIM]
        char *dtype
        int8_t dtype_format
        int64_t last_tick

    ctypedef struct b2nd_context_t:
        pass
    b2nd_context_t *b2nd_create_ctx(blosc2_storage *b2_storage, int8_t ndim, int64_t *shape,
                                    int32_t *chunkshape, int32_t *blockshape, char *dtype,
                                    int8_t dtype_format, blosc2_metalayer *metalayers, int32_t nmetalayers)
    int b2nd_free_ctx(b2nd_context_t *ctx)

    int b2nd_uninit(b2nd_context_t *ctx, b2nd_array_t ** array)

    int b2nd_nans(b2nd_context_t * ctx, b2nd_array_t ** array)

    int b2nd_empty(b2nd_context_t *ctx, b2nd_array_t **array)
    int b2nd_zeros(b2nd_context_t *ctx, b2nd_array_t **array)
    int b2nd_full(b2nd_context_t *ctx, b2nd_array_t ** array, void *fill_value)

    int b2nd_free(b2nd_array_t *array)
    int b2nd_get_slice_cbuffer(b2nd_array_t *array,
                               int64_t *start, int64_t *stop,
                               void *buffer, int64_t *buffershape, int64_t buffersize) nogil
    int b2nd_get_slice_cbuffer_into(b2nd_array_t *array,
                                    int64_t *start, int64_t *stop,
                                    void *buffer, int64_t *buffershape, int64_t buffersize) nogil
    int b2nd_set_slice_cbuffer(void *buffer, int64_t *buffershape, int64_t buffersize,
                               int64_t *start, int64_t *stop, b2nd_array_t *array)
    int b2nd_get_slice(b2nd_context_t *ctx, b2nd_array_t **array, b2nd_array_t *src, const int64_t *start,
                       const int64_t *stop)
    int b2nd_from_cbuffer(b2nd_context_t *ctx, b2nd_array_t **array, void *buffer, int64_t buffersize)
    int b2nd_to_cbuffer(b2nd_array_t *array, void *buffer, int64_t buffersize)
    int b2nd_get_sparse_cbuffer(b2nd_array_t *array, int64_t ncoords, const int64_t *coords,
                                void *buffer, int64_t buffersize)
    int b2nd_from_cframe(uint8_t *cframe, int64_t cframe_len, c_bool copy, b2nd_array_t ** array);

    int b2nd_squeeze(b2nd_array_t *array, b2nd_array_t **view)
    int b2nd_squeeze_index(b2nd_array_t *array, b2nd_array_t **view, const c_bool *index)
    int b2nd_resize(b2nd_array_t *array, const int64_t *new_shape, const int64_t *start)
    int b2nd_refresh(b2nd_array_t *array)
    int b2nd_copy(b2nd_context_t *ctx, b2nd_array_t *src, b2nd_array_t **array)
    int b2nd_concatenate(b2nd_context_t *ctx, b2nd_array_t *src1, b2nd_array_t *src2,
                         int8_t axis, c_bool copy, b2nd_array_t **array)
    int b2nd_expand_dims(const b2nd_array_t *array, b2nd_array_t ** view, const c_bool *axis, const uint8_t final_dims)
    int b2nd_get_orthogonal_selection(const b2nd_array_t *array, int64_t ** selection,
                                      int64_t *selection_size, void *buffer,
                                      int64_t *buffershape, int64_t buffersize)
    int b2nd_set_orthogonal_selection(const b2nd_array_t *array, int64_t ** selection,
                                      int64_t *selection_size, void *buffer,
                                      int64_t *buffershape, int64_t buffersize)
    int b2nd_from_schunk(blosc2_schunk *schunk, b2nd_array_t **array)

    void blosc2_unidim_to_multidim(uint8_t ndim, int64_t *shape, int64_t i, int64_t *index) nogil
    int b2nd_copy_buffer2(int8_t ndim,
                          int32_t itemsize,
                          const void *src, const int64_t *src_pad_shape,
                          const int64_t *src_start, const int64_t *src_stop,
                          void *dst, const int64_t *dst_pad_shape,
                          const int64_t *dst_start)


# miniexpr C API declarations
cdef extern from "miniexpr.h":
    const char* ME_VERSION_STRING

    ctypedef enum me_dtype:
        ME_AUTO,
        ME_BOOL
        ME_INT8
        ME_INT16
        ME_INT32
        ME_INT64
        ME_UINT8
        ME_UINT16
        ME_UINT32
        ME_UINT64
        ME_FLOAT32
        ME_FLOAT64
        ME_COMPLEX64
        ME_COMPLEX128
        ME_STRING
        ME_BYTES

    # typedef struct me_variable
    ctypedef struct me_variable:
        const char *name
        me_dtype dtype
        const void *address
        int type
        void *context
        size_t itemsize

    ctypedef struct me_jit_options:
        const char *compiler
        const char *cflags
        const char *cache_dir
        int trace
        int compiler_output
        const char *math_backend

    ctypedef int (*me_wasm_jit_instantiate_helper)(
        const unsigned char *wasm_bytes,
        int wasm_len,
        int bridge_lookup_fn_idx
    )
    ctypedef void (*me_wasm_jit_free_helper)(int fn_idx)
    void me_register_wasm_jit_helpers(me_wasm_jit_instantiate_helper instantiate_helper,
                                      me_wasm_jit_free_helper free_helper)


cdef extern from "miniexpr_numpy.h":
    me_dtype me_dtype_from_numpy(int numpy_type_num)

ctypedef struct user_filters_udata:
    char* py_func
    int input_cdtype
    int output_cdtype
    int32_t chunkshape
    int32_t itemsize  # of both dtypes

ctypedef struct filler_udata:
    char* py_func
    uintptr_t inputs_id
    int output_cdtype
    int32_t chunkshape
    int32_t itemsize  # of the output dtype

ctypedef struct udf_udata:
    char* py_func
    uintptr_t inputs_id
    int output_cdtype
    b2nd_array_t *array
    int64_t chunks_in_array[B2ND_MAX_DIM]
    int64_t blocks_in_chunk[B2ND_MAX_DIM]

MAX_TYPESIZE = BLOSC2_MAXTYPESIZE
MAX_BUFFERSIZE = BLOSC2_MAX_BUFFERSIZE
MAX_BLOCKSIZE = BLOSC2_MAXBLOCKSIZE
MAX_OVERHEAD = BLOSC2_MAX_OVERHEAD
MAX_DIM = B2ND_MAX_DIM
VERSION_STRING = (<char*>BLOSC2_VERSION_STRING).decode("utf-8")
VERSION_DATE = (<char*>BLOSC2_VERSION_DATE).decode("utf-8")
MINIEXPR_VERSION_STRING = ME_VERSION_STRING.decode("utf-8")
MIN_HEADER_LENGTH = BLOSC_MIN_HEADER_LENGTH
EXTENDED_HEADER_LENGTH = BLOSC_EXTENDED_HEADER_LENGTH
DEFINED_CODECS_STOP = BLOSC2_DEFINED_CODECS_STOP
GLOBAL_REGISTERED_CODECS_STOP = BLOSC2_GLOBAL_REGISTERED_CODECS_STOP
USER_REGISTERED_CODECS_STOP = BLOSC2_USER_REGISTERED_CODECS_STOP
DEFAULT_DTYPE_FORMAT = B2ND_DEFAULT_DTYPE_FORMAT

cdef _check_comp_length(comp_name, comp_len):
    if comp_len < BLOSC_MIN_HEADER_LENGTH:
        raise ValueError(f"{comp_name} cannot be less than {BLOSC_MIN_HEADER_LENGTH} bytes")


blosc2_init()
BUILTIN_CODECS = blosc2_list_compressors().decode("ascii").upper().split(",")

@atexit.register
def destroy():
    # Daemon threads can still be inside a C call without the GIL (see _nogil_enter()), and
    # blosc2_destroy() frees the global context and the thread pools such a call may be using.
    # If they do not finish soon, leave the cleanup to the OS.
    global _nogil_calls_blocked
    _nogil_calls_blocked += 1
    if _wait_for_nogil_calls(timeout=1.0):
        blosc2_destroy()


def register_wasm_jit_helpers(uintptr_t instantiate_ptr, uintptr_t free_ptr):
    cdef me_wasm_jit_instantiate_helper instantiate_helper = (
        <me_wasm_jit_instantiate_helper>instantiate_ptr
    )
    cdef me_wasm_jit_free_helper free_helper = <me_wasm_jit_free_helper>free_ptr
    me_register_wasm_jit_helpers(instantiate_helper, free_helper)


cdef inline me_dtype _me_dtype_from_numpy_dtype(dtype_obj):
    dtype = np.dtype(dtype_obj)
    cdef int itemsize = <int>dtype.itemsize
    kind = dtype.kind
    if kind == "b":
        return ME_BOOL
    if kind == "i":
        if itemsize == 1:
            return ME_INT8
        if itemsize == 2:
            return ME_INT16
        if itemsize == 4:
            return ME_INT32
        if itemsize == 8:
            return ME_INT64
    elif kind == "u":
        if itemsize == 1:
            return ME_UINT8
        if itemsize == 2:
            return ME_UINT16
        if itemsize == 4:
            return ME_UINT32
        if itemsize == 8:
            return ME_UINT64
    elif kind == "f":
        if itemsize == 4:
            return ME_FLOAT32
        if itemsize == 8:
            return ME_FLOAT64
    elif kind == "c":
        if itemsize == 8:
            return ME_COMPLEX64
        if itemsize == 16:
            return ME_COMPLEX128
    elif kind == "U":
        # miniexpr string variables use fixed-size UCS4 (numpy unicode) storage.
        if itemsize <= 0 or itemsize % 4 != 0:
            raise TypeError(
                f"miniexpr string operands require unicode dtype with UCS4 itemsize; got '{dtype}'"
            )
        return ME_STRING
    elif kind == "S":
        if itemsize <= 0:
            raise TypeError(f"miniexpr bytes operands require a non-empty itemsize; got '{dtype}'")
        return ME_BYTES
    return <me_dtype>-1


cdef inline object _numpy_dtype_from_me_dtype(me_dtype dt):
    if dt == ME_BOOL:
        return np.dtype(np.bool_)
    if dt == ME_INT8:
        return np.dtype(np.int8)
    if dt == ME_INT16:
        return np.dtype(np.int16)
    if dt == ME_INT32:
        return np.dtype(np.int32)
    if dt == ME_INT64:
        return np.dtype(np.int64)
    if dt == ME_UINT8:
        return np.dtype(np.uint8)
    if dt == ME_UINT16:
        return np.dtype(np.uint16)
    if dt == ME_UINT32:
        return np.dtype(np.uint32)
    if dt == ME_UINT64:
        return np.dtype(np.uint64)
    if dt == ME_FLOAT32:
        return np.dtype(np.float32)
    if dt == ME_FLOAT64:
        return np.dtype(np.float64)
    if dt == ME_COMPLEX64:
        return np.dtype(np.complex64)
    if dt == ME_COMPLEX128:
        return np.dtype(np.complex128)
    return None


cdef extern from *:
    """
    #include "miniexpr.h"
    #include <stdio.h>
    #include <string.h>
    static int b2_validate_menudet(const char *source, const char *version,
        const me_variable *inputs, int ninputs, me_dtype output_dtype,
        size_t output_itemsize, int ndim, int cardinality,
        int *line, int *column, char *message, size_t capacity) {
    #ifdef ME_MENUDET_DSL_VALIDATION_DESCRIPTOR_VERSION
        if (strcmp(ME_MENUDET_DSL_VERSION, "0.1")) {
            *line = *column = 0;
            snprintf(message, capacity, "installed miniexpr lacks Menudet 0.1 beta source validation");
            return -100;
        }
        me_menudet_error error = {0};
        int rc;
        me_menudet_validation_descriptor descriptor = {
            .struct_size = sizeof(descriptor),
            .version = ME_MENUDET_DSL_VALIDATION_DESCRIPTOR_VERSION,
            .output_itemsize = output_itemsize, .ndim = ndim,
            .cardinality = (me_menudet_cardinality)cardinality};
        rc = me_validate_menudet_ex(source, version, inputs, ninputs,
                                        output_dtype, &descriptor, &error);
        *line = error.line;
        *column = error.column;
        snprintf(message, capacity, "%s", error.message);
        return rc;
    #else
        *line = *column = 0;
        snprintf(message, capacity, "miniexpr was built without Menudet 0.1 beta source validation support");
        return -100;
    #endif
    }
    """
    int b2_validate_menudet(const char *source, const char *version,
        const me_variable *inputs, int ninputs, me_dtype output_dtype,
        size_t output_itemsize, int ndim, int cardinality,
        int *line, int *column, char *message, size_t capacity)


def validate_menudet_source(source, input_dtypes, output_dtype, version, int ndim=0, int cardinality=0):
    """Native-only versioned source validation; no arrays, JIT or Python execution."""
    cdef Py_ssize_t n = len(input_dtypes)
    if n > 128:
        raise ValueError("Too many Menudet DSL inputs (maximum 128)")
    cdef me_variable *variables = NULL
    cdef list names = [name.encode("utf-8") for name in input_dtypes]
    cdef bytes source_bytes = source.encode("utf-8")
    cdef bytes version_bytes = version.encode("utf-8")
    cdef bytes name_bytes
    cdef np.dtype dtype
    cdef me_dtype result_dtype
    cdef size_t output_itemsize = 0
    cdef int rc, line = 0, column = 0
    cdef char message[256]
    cdef Py_ssize_t i
    if n:
        variables = <me_variable *> calloc(n, sizeof(me_variable))
        if variables == NULL:
            raise MemoryError()
    try:
        for i, value in enumerate(input_dtypes.values()):
            name_bytes = names[i]
            variables[i].name = name_bytes
            dtype = np.dtype(value)
            try:
                variables[i].dtype = _me_dtype_from_numpy_dtype(dtype)
            except TypeError:
                variables[i].dtype = ME_AUTO
            if version == "0.1" and variables[i].dtype in (ME_STRING, ME_BYTES):
                variables[i].itemsize = dtype.itemsize
        dtype = np.dtype(output_dtype)
        try:
            result_dtype = _me_dtype_from_numpy_dtype(dtype)
        except TypeError:
            result_dtype = ME_AUTO
        if version == "0.1" and result_dtype in (ME_STRING, ME_BYTES):
            output_itemsize = dtype.itemsize
        rc = b2_validate_menudet(source_bytes, version_bytes, variables, <int>n,
                                      result_dtype, output_itemsize, ndim, cardinality,
                                      &line, &column, message, sizeof(message))
        statuses = {
            0: "success", -1: "unsupported_version", -2: "invalid_signature",
            -3: "invalid_source", -4: "unsupported_feature", -5: "out_of_memory",
            -100: "runtime_unsupported",
        }
        return {"valid": rc == 0, "status": statuses.get(rc, "native_error"),
                "line": line, "column": column,
                "error": None if rc == 0 else (<bytes>message).decode("utf-8", "replace")}
    finally:
        free(variables)


cdef extern from "miniexpr_kernel.h":
    ctypedef struct me_input_spec:
        const char *name
        me_dtype dtype
        size_t itemsize
    ctypedef enum me_capture_category:
        ME_CAPTURE_TYPED
        ME_CAPTURE_WEAK
    ctypedef struct me_capture:
        me_input_spec spec
        const void *value
        me_capture_category category
    ctypedef enum me_cardinality:
        ME_CARDINALITY_INFER
        ME_ELEMENTWISE
        ME_BLOCK_SCALAR
    ctypedef enum me_casting:
        ME_CAST_UNSAFE
        ME_CAST_SAME_KIND
        ME_CAST_SAFE
    ctypedef struct me_signature:
        size_t struct_size
        const me_input_spec *inputs
        size_t ninputs
        const me_capture *captures
        size_t ncaptures
        me_dtype output_dtype
        size_t output_itemsize
        me_cardinality cardinality
        int context_ndim
        me_casting casting
        bint integer_powers

cdef extern from "dsl_artifact_bridge.h":
    ctypedef struct b2_artifact_input:
        const char *name
        me_dtype dtype
        const void *data
        size_t nitems
    ctypedef struct b2_artifact_error:
        int native_status
        int line
        int column
        char message[256]
    int b2_formula_describe(const char *, const me_input_spec *, size_t, me_dtype *, size_t *)
    ctypedef struct b2_artifact_fp_status:
        unsigned flags
        unsigned supported
    ctypedef struct b2_artifact_buffer:
        const char *name
        me_dtype dtype
        size_t itemsize
        const void *data
        size_t capacity
    ctypedef struct b2_artifact_descriptor:
        size_t struct_size
        unsigned int version
        size_t nitems
        size_t output_capacity
        const uint8_t *valid_mask
        size_t valid_mask_capacity
        int ndim
        const int64_t *logical_shape
        const int64_t *block_origin
        const int64_t *block_extent
    void b2_core_kernel_free(void *) noexcept nogil
    int b2_core_kernel_prepare(const char *, const char *, const char *, const me_signature *,
                               int, unsigned, const me_jit_options *, int, void **, b2_artifact_error *) nogil
    const char *b2_core_kernel_source(const void *)
    const char *b2_core_kernel_entry(const void *)
    int b2_core_kernel_ninputs(const void *)
    const char *b2_core_kernel_name(const void *, int)
    me_dtype b2_core_kernel_dtype(const void *, int)
    me_dtype b2_core_kernel_output(const void *) noexcept nogil
    me_dtype b2_core_kernel_inferred(const void *)
    size_t b2_core_kernel_width(const void *, int)
    int b2_core_kernel_cardinality(const void *)
    int b2_core_kernel_rank(const void *)
    int b2_core_kernel_jit(const void *)
    int b2_core_kernel_partitionable(const void *)
    const char *b2_core_kernel_version(const void *)
    const char *b2_core_kernel_execution_kind(const void *)
    const char *b2_core_kernel_math(const void *)
    const char *b2_core_kernel_math_ulp(const void *)
    const char *b2_core_kernel_fp(const void *)
    int b2_core_kernel_eval_status(const void *, const b2_artifact_buffer *, int, void *,
                                   const b2_artifact_descriptor *, unsigned, b2_artifact_fp_status *,
                                   b2_artifact_error *) nogil
    int b2_core_kernel_eval(const void *, const b2_artifact_input *, int, void *, size_t,
                            b2_artifact_error *) nogil


def menudet_resident_available():
    return bool(b2nd_exec_available())


def native_array_sources_available():
    return bool(b2nd_exec_available())


def native_graph_output_available():
    return bool(b2nd_exec_available())


def native_graph_executor_available():
    return bool(b2nd_exec_available())


def native_graph_sources_available():
    return bool(b2nd_exec_available())


include "b2nd_exec.pxi"


def _graph_jit(int mode):
    if mode not in (0, 1, 2, 3):
        raise ValueError("Invalid graph JIT mode")
    return None if mode in (0, 3) else mode == 1


class NativeGraphHandle:
    """Compatibility constructors for callers passing the numeric JIT mode."""

    def __new__(cls, graph, int jit_mode=2, bint require_jit=False):
        from blosc2.typed_graph import TypedGraphHandle
        return TypedGraphHandle.from_json(graph, jit=_graph_jit(jit_mode), require_jit=require_jit)

    @staticmethod
    def from_expression(bytes expression, input_dtypes, int jit_mode=2, bint require_jit=False):
        from blosc2.typed_graph import TypedGraphHandle
        return TypedGraphHandle(expression.decode("utf-8"), input_dtypes,
                                jit=_graph_jit(jit_mode), require_jit=require_jit)


def menudet_core_available():
    return bool(b2nd_exec_available())


def menudet_artifact_available():
    return bool(b2nd_exec_available())


def menudet_auto_jit_mode():
    return 3


def menudet_descriptor_available():
    return bool(b2nd_exec_available())


cdef void raise_artifact_error(int rc, b2_artifact_error *error) except *:
    from blosc2.menudet_kernel import MenudetError

    if rc == -100:
        raise NotImplementedError("Build with miniexpr Menudet artifact support")
    if rc == -6:
        raise MemoryError((<bytes>error.message).decode("utf-8", "replace"))
    statuses = {-1: "invalid_artifact", -2: "unsupported_requirement", -3: "invalid_source",
                -4: "binding_error", -5: "evaluation_error"}
    raise MenudetError(
        (<bytes>error.message).decode("utf-8", "replace"),
        status=statuses.get(rc, "native_error"), native_status=error.native_status,
        line=error.line, column=error.column)


cdef class MenudetArtifactHandle:
    """Prepared kernel with an optional owner for borrowed plans."""
    cdef void *_handle
    cdef object _owner
    cdef bytes _recipe_document

    def __cinit__(self, bytes artifact=None, int jit_mode=0, bint infer_output=False):
        cdef b2_artifact_error error
        cdef int rc
        cdef const char *display_ptr
        cdef const char *compile_ptr
        cdef size_t n, nc, i
        cdef me_jit_options native_options
        cdef me_input_spec slots[128]
        cdef me_capture constants[128]
        cdef me_signature signature
        cdef np.ndarray array
        cdef bytes name
        cdef list names, constant_names, owned
        cdef unsigned forbidden_features
        cdef int prepended_lines
        options = blosc2.jit_config.execution_options()
        cdef bytes math_bytes = (options["math_backend"] or "").encode("utf-8")
        cdef bytes compiler = (options["compiler"] or "").encode()
        cdef bytes flags = (options["cflags"] or "").encode()
        cdef bytes cache = (options["cache_dir"] or "").encode()
        native_options.compiler = <const char *>compiler if compiler else NULL
        native_options.cflags = <const char *>flags if flags else NULL
        native_options.cache_dir = <const char *>cache if cache else NULL
        native_options.math_backend = <const char *>math_bytes if math_bytes else NULL
        native_options.trace = int(options["trace"])
        native_options.compiler_output = int(options["compiler_output"])
        self._handle = NULL
        if artifact is None:
            return
        from .menudet_v1 import parse_v1_manifest

        (
            display_src,
            compile_src,
            input_dtypes,
            captures,
            out_dtype,
            contract,
            ndim,
            casting,
            integer_powers,
            forbidden_features,
            prepended_lines,
        ) = parse_v1_manifest(artifact, infer_output=infer_output)
        n = len(input_dtypes)
        nc = len(captures)
        if n + nc > 128:
            raise ValueError("Too many Menudet parameters")
        names = [key.encode("utf-8") for key in input_dtypes]
        constant_names = [item[0].encode("utf-8") for item in captures]
        owned = [item[1] for item in captures]
        for i in range(n):
            name = names[i]
            dtype = np.dtype(list(input_dtypes.values())[i])
            slots[i].name = name
            slots[i].dtype = _me_dtype_from_numpy_dtype(dtype)
            slots[i].itemsize = dtype.itemsize
        for i in range(nc):
            name = constant_names[i]
            array = owned[i]
            constants[i].spec.name = name
            constants[i].spec.dtype = _me_dtype_from_numpy_dtype(array.dtype)
            constants[i].spec.itemsize = array.dtype.itemsize
            constants[i].value = np.PyArray_DATA(array)
            constants[i].category = ME_CAPTURE_WEAK if captures[i][2] else ME_CAPTURE_TYPED
        memset(&signature, 0, sizeof(signature))
        signature.struct_size = sizeof(signature)
        signature.inputs = slots
        signature.ninputs = n
        signature.captures = constants
        signature.ncaptures = nc
        signature.output_dtype = ME_AUTO if out_dtype is None else _me_dtype_from_numpy_dtype(out_dtype)
        signature.output_itemsize = 0 if out_dtype is None else out_dtype.itemsize
        signature.cardinality = ME_BLOCK_SCALAR if contract == "block_scalar" else ME_ELEMENTWISE
        signature.context_ndim = ndim
        signature.casting = {"unsafe": ME_CAST_UNSAFE, "safe": ME_CAST_SAFE, "same_kind": ME_CAST_SAME_KIND}[casting]
        signature.integer_powers = integer_powers
        display_ptr = display_src
        compile_ptr = compile_src
        with nogil:
            rc = b2_core_kernel_prepare(b"0.1", display_ptr, compile_ptr, &signature, jit_mode,
                                         forbidden_features, &native_options, 1, &self._handle, &error)
        if rc:
            if error.line > prepended_lines:
                error.line -= prepended_lines
            elif error.line > 0:
                error.line = 0
            raise_artifact_error(rc, &error)
    def __dealloc__(self):
            b2_core_kernel_free(self._handle)

    @staticmethod
    def prepare_source(bytes version, bytes source, inputs, captures, output_dtype=None,
                       cardinality="elementwise", int ndim=0, casting="unsafe", int jit_mode=0,
                       recipe=None, bint integer_powers=False):
        """Specialize binary captures and typed slots without a JSON round trip."""
        if b'\x00' in source or b'\x00' in version or len(source) > 1024 * 1024:
            raise ValueError("Invalid Menudet source length or embedded NUL")
        import msgpack
        from .menudet_recipe import strip_header_pragmas, validate_menudet_recipe

        if recipe is not None:
            recipe = validate_menudet_recipe(recipe)
            if strip_header_pragmas(source) != strip_header_pragmas(recipe["source"]):
                raise ValueError("Authored recipe does not match the prepared source")
        cdef size_t n = len(inputs), nc = len(captures), i
        if n + nc > 128:
            raise ValueError("Too many Menudet parameters")
        cdef me_input_spec slots[128]
        cdef me_capture constants[128]
        cdef me_signature signature
        cdef me_jit_options native_options
        cdef b2_artifact_error error
        cdef int rc
        cdef np.ndarray array
        cdef bytes name
        cdef list names = [key.encode("utf-8") for key in inputs]
        cdef list constant_names = [item[0].encode("utf-8") for item in captures]
        cdef list owned = [item[1] for item in captures]
        cdef bytes compiler, flags, cache, math_backend
        cdef MenudetArtifactHandle handle = MenudetArtifactHandle()
        for i in range(n):
            name = names[i]
            if b'\x00' in name:
                raise ValueError("Input names must not contain NUL")
            dtype = np.dtype(list(inputs.values())[i])
            slots[i].name = name
            slots[i].dtype = _me_dtype_from_numpy_dtype(dtype)
            slots[i].itemsize = dtype.itemsize
        for i in range(nc):
            name = constant_names[i]
            if b'\x00' in name:
                raise ValueError("Capture names must not contain NUL")
            array = owned[i]
            if (array.ndim != 0 or not array.flags.c_contiguous or not array.flags.aligned
                    or not array.dtype.isnative):
                raise ValueError("Capture must be one aligned native scalar")
            constants[i].spec.name = name
            constants[i].spec.dtype = _me_dtype_from_numpy_dtype(array.dtype)
            constants[i].spec.itemsize = array.dtype.itemsize
            constants[i].value = np.PyArray_DATA(array)
            constants[i].category = ME_CAPTURE_WEAK if captures[i][2] else ME_CAPTURE_TYPED
        memset(&signature, 0, sizeof(signature))
        signature.struct_size = sizeof(signature)
        signature.inputs = slots
        signature.ninputs = n
        signature.captures = constants
        signature.ncaptures = nc
        signature.output_dtype = ME_AUTO if output_dtype is None else _me_dtype_from_numpy_dtype(np.dtype(output_dtype))
        signature.output_itemsize = 0 if output_dtype is None else np.dtype(output_dtype).itemsize
        signature.cardinality = {"elementwise": ME_ELEMENTWISE, "block_scalar": ME_BLOCK_SCALAR}[cardinality]
        signature.context_ndim = ndim
        signature.casting = {"unsafe": ME_CAST_UNSAFE, "safe": ME_CAST_SAFE, "same_kind": ME_CAST_SAME_KIND}[casting]
        signature.integer_powers = integer_powers or (
            recipe is not None and recipe.get("semantics", {}).get("integer_powers") == "multiply"
        )
        options = blosc2.jit_config.execution_options()
        compiler = (options["compiler"] or "").encode()
        flags = (options["cflags"] or "").encode()
        cache = (options["cache_dir"] or "").encode()
        math_backend = (options["math_backend"] or "").encode()
        native_options.compiler = <const char *>compiler if compiler else NULL
        native_options.cflags = <const char *>flags if flags else NULL
        native_options.cache_dir = <const char *>cache if cache else NULL
        native_options.math_backend = <const char *>math_backend if math_backend else NULL
        native_options.trace = int(options["trace"])
        native_options.compiler_output = int(options["compiler_output"])
        cdef const char *version_ptr = version
        cdef const char *source_ptr = source
        with nogil:
            rc = b2_core_kernel_prepare(version_ptr, source_ptr, source_ptr, &signature, jit_mode,
                                        0, &native_options, 1, &handle._handle, &error)
        if rc:
            raise_artifact_error(rc, &error)
        if recipe is not None:
            handle._recipe_document = msgpack.packb(recipe, use_bin_type=True, strict_types=True)
        return handle

    def retain_author_recipe(self, recipe):
        """Attach author provenance once to a graph-specialized handle."""
        import msgpack
        from .menudet_recipe import validate_menudet_recipe

        if self._recipe_document is not None:
            raise ValueError("Menudet handle already retains an author recipe")
        recipe = validate_menudet_recipe(recipe)
        self._recipe_document = msgpack.packb(recipe, use_bin_type=True, strict_types=True)

    def recipe_matches(self, recipe):
        """Compare a passive recipe to the native handle's immutable snapshot."""
        import msgpack
        from .menudet_recipe import passive_recipe_value

        return (self._recipe_document is not None and passive_recipe_value(recipe)
                and msgpack.packb(recipe, use_bin_type=True, strict_types=True) == self._recipe_document)

    def info(self):
        cdef int i
        return {
            "source": (<bytes>b2_core_kernel_source(self._handle)).decode("utf-8"),
            "entry_point": (<bytes>b2_core_kernel_entry(self._handle)).decode("utf-8"),
            "inputs": {(<bytes>b2_core_kernel_name(self._handle, i)).decode("utf-8"):
                       _numpy_dtype_from_me_dtype(b2_core_kernel_dtype(self._handle, i))
                       for i in range(b2_core_kernel_ninputs(self._handle))},
            "output_dtype": _numpy_dtype_from_me_dtype(b2_core_kernel_output(self._handle)),
            "jit": bool(b2_core_kernel_jit(self._handle)),
            "execution_kind": (<bytes>b2_core_kernel_execution_kind(self._handle)).decode("ascii"),
            "math_backend": (<bytes>b2_core_kernel_math(self._handle)).decode("ascii"),
            "sleef_accuracy": (<bytes>b2_core_kernel_math_ulp(self._handle)).decode("ascii"),
            "fp_mode": (<bytes>b2_core_kernel_fp(self._handle)).decode("ascii"),
        }

    cdef object signature_dtype(self, int index):
        cdef me_dtype dtype = (
            b2_core_kernel_output(self._handle) if index < 0 else b2_core_kernel_dtype(self._handle, index)
        )
        cdef size_t width = b2_core_kernel_width(self._handle, index)
        if dtype == ME_STRING:
            return np.dtype(f"U{width // 4}")
        if dtype == ME_BYTES:
            return np.dtype(f"S{width}")
        return _numpy_dtype_from_me_dtype(dtype)

    def _has_core_kernel(self):
        return self._handle != NULL

    def descriptor_info(self):
        """Return the signature inferred by the prepared kernel."""
        partitionable = b2_core_kernel_partitionable(self._handle)
        return {
            "schema_version": (<bytes>b2_core_kernel_version(self._handle)).decode("ascii"),
            "inputs": {(<bytes>b2_core_kernel_name(self._handle, i)).decode("utf-8"):
                       self.signature_dtype(i) for i in range(b2_core_kernel_ninputs(self._handle))},
            "output_dtype": self.signature_dtype(-1),
            "inferred_dtype": (None if b2_core_kernel_inferred(self._handle) == ME_AUTO else
                               _numpy_dtype_from_me_dtype(b2_core_kernel_inferred(self._handle))),
            "cardinality": "block_scalar" if b2_core_kernel_cardinality(self._handle) == 1 else "elementwise",
            "ndim": b2_core_kernel_rank(self._handle),
            "native_partitionable": None if partitionable < 0 else bool(partitionable),
            "math_backend": (<bytes>b2_core_kernel_math(self._handle)).decode("ascii"),
            "sleef_accuracy": (<bytes>b2_core_kernel_math_ulp(self._handle)).decode("ascii"),
            "fp_mode": (<bytes>b2_core_kernel_fp(self._handle)).decode("ascii"),
        }

    def evaluate_block(self, inputs, block_shape, *, logical_shape=None, block_origin=None, valid_mask=None,
                       bint return_status=False, unsigned fp_raise=0, _output=None):
        """Evaluate one explicit logical block; never infer ND coordinates from a physical tile."""
        cdef b2_artifact_fp_status fp_status
        from math import prod

        cdef Py_ssize_t n = len(inputs), i
        if n > 128:
            raise ValueError("Too many Menudet artifact inputs")
        block_shape = tuple(block_shape)
        if any(type(size) is not int or size < 0 for size in block_shape):
            raise ValueError("Block shape must contain nonnegative Python integers")
        count = prod(block_shape)
        if count > 2147483647:
            raise ValueError("Native block exceeds the supported lane count")
        cdef b2_artifact_buffer *bindings = NULL
        cdef b2_artifact_descriptor descriptor
        cdef b2_artifact_error error
        cdef np.ndarray array, output, mask, shape_array, origin_array, extent_array
        cdef list names = [key.encode("utf-8") for key in inputs]
        cdef list arrays = list(inputs.values())
        cdef bytes name
        cdef int rc
        memset(&descriptor, 0, sizeof(descriptor))
        descriptor.struct_size = sizeof(descriptor)
        descriptor.version = 1
        descriptor.nitems = count
        descriptor.ndim = b2_core_kernel_rank(self._handle)
        if descriptor.ndim:
            if logical_shape is None or block_origin is None or len(block_shape) != descriptor.ndim:
                raise ValueError("Explicit logical shape, block origin and matching block rank are required")
            shape_array = np.ascontiguousarray(logical_shape, dtype=np.int64)
            origin_array = np.ascontiguousarray(block_origin, dtype=np.int64)
            extent_array = np.ascontiguousarray(block_shape, dtype=np.int64)
            if shape_array.ndim != 1 or origin_array.ndim != 1 or shape_array.shape[0] != descriptor.ndim or origin_array.shape[0] != descriptor.ndim:
                raise ValueError("Logical context rank mismatch")
            descriptor.logical_shape = <const int64_t *>np.PyArray_DATA(shape_array)
            descriptor.block_origin = <const int64_t *>np.PyArray_DATA(origin_array)
            descriptor.block_extent = <const int64_t *>np.PyArray_DATA(extent_array)
        elif logical_shape is not None or block_origin is not None:
            raise ValueError("This artifact does not declare ND context")
        if valid_mask is not None:
            mask = np.asarray(valid_mask)
            if mask.dtype not in (np.dtype(np.bool_), np.dtype(np.uint8)) or mask.size != count:
                raise ValueError("Valid mask must have one Boolean/uint8 slot per block lane")
            mask = np.ascontiguousarray(mask, dtype=np.uint8)
            descriptor.valid_mask = <const uint8_t *>np.PyArray_DATA(mask)
            descriptor.valid_mask_capacity = mask.nbytes
        output_shape = () if b2_core_kernel_cardinality(self._handle) == 1 else block_shape
        output = (np.empty(output_shape, dtype=self.signature_dtype(-1))
                  if _output is None else _output)
        if ((<object>output).shape != output_shape or output.dtype != self.signature_dtype(-1)
                or not output.flags.c_contiguous or not output.flags.aligned
                or not output.flags.writeable):
            raise ValueError("Output must be writable, aligned, contiguous and match the result signature")
        if _output is not None and any(np.shares_memory(output, value) for value in arrays):
            raise ValueError("Menudet block output must not alias inputs")
        descriptor.output_capacity = output.nbytes
        if n:
            bindings = <b2_artifact_buffer *>calloc(n, sizeof(b2_artifact_buffer))
            if bindings == NULL:
                raise MemoryError()
        try:
            for i in range(n):
                array = arrays[i]
                if not array.flags.c_contiguous or not array.flags.aligned or not array.dtype.isnative or array.size != count:
                    raise ValueError("Block inputs must be aligned, contiguous, host-endian and match the block extent")
                name = names[i]
                if b'\x00' in name:
                    raise ValueError("Input names must not contain NUL")
                bindings[i].name = name
                bindings[i].dtype = _me_dtype_from_numpy_dtype(array.dtype)
                bindings[i].itemsize = array.dtype.itemsize
                bindings[i].data = np.PyArray_DATA(array)
                bindings[i].capacity = array.nbytes
            with nogil:
                rc = b2_core_kernel_eval_status(
                    self._handle, bindings, <int>n, np.PyArray_DATA(output),
                    &descriptor, fp_raise, &fp_status if (return_status or fp_raise) else NULL, &error)
            if rc:
                try:
                    raise_artifact_error(rc, &error)
                except Exception as exc:
                    if return_status or fp_raise:
                        exc.fp_status = {"flags": fp_status.flags, "supported": bool(fp_status.supported)}
                    raise
            return (output, {"flags": fp_status.flags, "supported": bool(fp_status.supported)}) if return_status else output
        finally:
            free(bindings)

    cdef object _cblosc2_eval_array(self, inputs, shape, reduction, axes, bint keepdims,
                                  initial, where, accumulator, size_t tile_items):
        cdef void *plan = NULL
        cdef void *schedule = NULL
        cdef b2_exec_reduce_opts opts
        cdef b2_exec_meta metadata[128]
        cdef b2_exec_info info
        cdef b2_exec_view views[128]
        cdef b2_exec_output_view out_view
        cdef b2_exec_report report
        cdef me_error error
        cdef np.ndarray array, bound, output, initial_array
        cdef size_t n = len(inputs), i, j, normalization_bytes = 0
        cdef int rank = len(shape), rc, red_code
        if n == 0 or rank > 16 or n > 128 or tile_items == 0:
            return None
        sig_names = [
            (<bytes>b2_core_kernel_name(self._handle, k)).decode("utf-8")
            for k in range(b2_core_kernel_ninputs(self._handle))
        ]
        if set(inputs) != set(sig_names):
            return None
        arrays = [np.asarray(inputs[name]) for name in sig_names]
        if any(a.dtype.kind not in "biuf" or a.dtype.itemsize > 8 for a in arrays):
            return None
        try:
            broadcast = np.broadcast_shapes(*(a.shape for a in arrays))
        except ValueError:
            return None
        if tuple(shape) != broadcast:
            return None
        red_code = {None: 0, "sum": 1, "prod": 2, "min": 3, "max": 4, "any": 5, "all": 6}[reduction]
        if where is not None:
            if not red_code:
                raise ValueError("Mask requires a reduction")
            if n == 128:
                return None
            mask = np.asarray(where)
            if mask.dtype != np.dtype("bool"):
                raise TypeError("Participating mask must have bool dtype")
            arrays.append(mask)
            n += 1
        memset(&opts, 0, sizeof(opts))
        memset(&info, 0, sizeof(info))
        memset(&error, 0, sizeof(error))
        if red_code:
            opts.has_where = where is not None
            opts.accumulator = ME_AUTO if accumulator is None else _me_dtype_from_numpy_dtype(np.dtype(accumulator))
            opts.has_axes = 0 if axes is None else 1
            opts.naxes = 0 if axes is None else len(axes)
            if opts.naxes > 16:
                raise ValueError("Too many reduction axes")
            if axes is not None:
                for i in range(opts.naxes):
                    opts.axes[i] = axes[i]
            opts.keepdims = keepdims
            if initial is not None:
                sig_out = self.signature_dtype(-1)
                if accumulator is not None:
                    acc_dtype = np.dtype(accumulator)
                elif reduction in ("sum", "prod") and sig_out.kind in "bi":
                    acc_dtype = np.dtype("int64")
                elif reduction in ("sum", "prod") and sig_out.kind == "u":
                    acc_dtype = np.dtype("uint64")
                else:
                    acc_dtype = sig_out
                initial_array = np.asarray(initial, dtype=acc_dtype)
                if initial_array.ndim != 0:
                    raise ValueError("initial must be a scalar")
                opts.has_initial = 1
                opts.initial_dtype = _me_dtype_from_numpy_dtype(initial_array.dtype)
                opts.initial_size = initial_array.dtype.itemsize
                opts.initial_weak = 1 if isinstance(initial, (bool, int, float, np.number)) else 0
                memcpy(opts.initial_scalar, np.PyArray_DATA(initial_array), opts.initial_size)
        with nogil:
            rc = b2_exec_prepare_core_kernel(
                self._handle, red_code, &opts if red_code else NULL, &plan, &error)
        if rc == -2:
            return None
        if rc:
            raise_exec_error(rc, &error)
        try:
            if b2_exec_describe(plan, &info):
                return None
            if info.ninputs != n:
                return None
            memset(metadata, 0, sizeof(metadata))
            for i, array in enumerate(arrays):
                dt = array.dtype.newbyteorder("=")
                metadata[i].dtype = _me_dtype_from_numpy_dtype(dt)
                metadata[i].itemsize = dt.itemsize
                metadata[i].ndim = array.ndim
                for j in range(array.ndim):
                    metadata[i].shape[j] = array.shape[j]
            with nogil:
                rc = b2_exec_specialize(plan, metadata, n, tile_items, 64 * 1024 * 1024,
                                          0, 0, &schedule, &error)
            if rc == -2:
                return None
            if rc:
                msg = (<bytes>error.message).decode("utf-8", "replace")
                if "Extremum of an empty" in msg:
                    msg = f"{msg} (requires initial value)"
                elif "axis" in msg and "axes" not in msg:
                    msg = f"{msg} (invalid reduction axes)"
                raise _typed_exec_error(rc, msg, 0, False, 0, 0)
            if b2_exec_schedule_describe(schedule, &info):
                raise ValueError("Cannot describe typed schedule")
            out_shape = tuple(info.output_shape[i] for i in range(info.output_ndim))
            out_dtype = _numpy_dtype_from_me_dtype(<me_dtype>info.dtype)
            output = np.empty(out_shape, dtype=out_dtype)
            memset(views, 0, sizeof(views))
            owned = []
            for i, array in enumerate(arrays):
                try:
                    bound = typed_view_binding(array, &views[i])
                except ValueError as exc:
                    from blosc2.menudet_kernel import MenudetError
                    raise MenudetError(f"{exc} (allocation bounds check)", status="binding_error") from None
                owned.append(bound)
            out_owner = typed_output_view_binding(output, &out_view)
            memset(&report, 0, sizeof(report))
            memset(&error, 0, sizeof(error))
            with nogil:
                rc = b2_exec_execute_into(schedule, views, n, &out_view, 0,
                                          64 * 1024 * 1024, 1, 0, 0, &report, &error)
            if rc == -2:
                return None
            if rc:
                msg = (<bytes>error.message).decode("utf-8", "replace")
                if "extent" in msg and "bounds" not in msg:
                    msg = f"{msg} (allocation bounds check)"
                raise _typed_exec_error(rc, msg, report.fp.flags, report.fp.supported, 0, 0)
            return output, {
                "temporary_bytes": report.mapped_bytes,
                "gathered_bytes": report.gathered_bytes,
                "normalization_bytes": normalization_bytes,
                "zero_copy_tiles": report.tiles if report.gathered_bytes == 0 else 0,
                "evaluated_tiles": report.tiles,
                "fp_flags": report.fp.flags,
                "fp_supported": bool(report.fp.supported),
            }
        finally:
            if schedule != NULL:
                b2_exec_schedule_free(schedule)
            if plan != NULL:
                b2_exec_free(plan)

    def evaluate_array(self, inputs, shape, reduction=None, axes=None, bint keepdims=False,
                       accumulator=None, initial=None, where=None, size_t tile_items=1024):
        if len(shape) > 16 or len(inputs) > 128:
            raise ValueError("Native array rank/input limit exceeded")
        typed_res = self._cblosc2_eval_array(
            inputs, shape, reduction, axes, keepdims, initial, where, accumulator, tile_items)
        if typed_res is not None:
            return typed_res
        from blosc2.menudet_kernel import MenudetError

        raise MenudetError("Native runtime does not support logical arrays", status="unsupported_requirement")

    cdef object _cblosc2_eval_sources(self, inputs, readers, shape, size_t tile_items):
        cdef void *plan = NULL
        cdef void *schedule = NULL
        cdef b2_exec_meta metadata[128]
        cdef b2_exec_info info
        cdef b2_exec_source sources[128]
        cdef b2_exec_view views[128]
        cdef b2_exec_callback_report report
        cdef me_error error
        cdef np.ndarray array, output
        cdef _TypedSourceState cb_state
        cdef size_t n = len(inputs), i, j
        cdef int rank = len(shape), rc, has_views = 0
        if n == 0 or rank > 16 or n > 128 or tile_items == 0:
            return None
        sig_names = [
            (<bytes>b2_core_kernel_name(self._handle, k)).decode("utf-8")
            for k in range(b2_core_kernel_ninputs(self._handle))
        ]
        if set(inputs) != set(sig_names):
            return None
        in_metas = []
        for name in sig_names:
            value = inputs[name]
            if name in readers:
                rstate = readers[name]
                dt = np.dtype(rstate.dtype).newbyteorder("=")
                sp = tuple(rstate.reader.shape)
            else:
                rstate = None
                array = np.asarray(value)
                dt = array.dtype.newbyteorder("=")
                sp = tuple(array.shape[k] for k in range(array.ndim))
            if dt.kind not in "biuf" or dt.itemsize > 8 or len(sp) > 16:
                return None
            in_metas.append((name, value, rstate, dt, sp))
        try:
            broadcast = np.broadcast_shapes(*(item[4] for item in in_metas))
        except ValueError:
            return None
        if tuple(shape) != broadcast:
            return None
        memset(&info, 0, sizeof(info))
        memset(&report, 0, sizeof(report))
        memset(&error, 0, sizeof(error))
        with nogil:
            rc = b2_exec_prepare_core_kernel(self._handle, 0, NULL, &plan, &error)
        if rc == -2:
            return None
        if rc:
            raise_exec_error(rc, &error)
        try:
            if b2_exec_describe(plan, &info) or info.ninputs != n:
                return None
            memset(metadata, 0, sizeof(metadata))
            for i, (_, _, _, dt, sp) in enumerate(in_metas):
                metadata[i].dtype = _me_dtype_from_numpy_dtype(dt)
                metadata[i].itemsize = dt.itemsize
                metadata[i].ndim = len(sp)
                for j, ext in enumerate(sp):
                    metadata[i].shape[j] = ext
            with nogil:
                rc = b2_exec_specialize(plan, metadata, n, tile_items, 64 * 1024 * 1024,
                                          0, 0, &schedule, &error)
            if rc == -2:
                return None
            if rc:
                raise_exec_error(rc, &error)
            if b2_exec_schedule_describe(schedule, &info):
                raise ValueError("Cannot describe typed source schedule")
            out_shape = tuple(info.output_shape[i] for i in range(info.output_ndim))
            out_dtype = _numpy_dtype_from_me_dtype(<me_dtype>info.dtype)
            output = np.empty(out_shape, dtype=out_dtype)
            memset(sources, 0, sizeof(sources))
            memset(views, 0, sizeof(views))
            owners = []
            cb_states = []
            for i, (name, value, rstate, dt, sp) in enumerate(in_metas):
                sources[i].dtype = metadata[i].dtype
                sources[i].itemsize = dt.itemsize
                sources[i].ndim = len(sp)
                for j, ext in enumerate(sp):
                    sources[i].shape[j] = ext
                if rstate is not None:
                    cb_state = _TypedSourceState(rstate.reader, dt, rstate)
                    cb_states.append(cb_state)
                    sources[i].read = _typed_source_read_cb
                    sources[i].context = <void *>cb_state
                else:
                    array = np.asarray(value)
                    owners.append(typed_view_binding(array, &views[i]))
                    has_views = 1
            out_bytes = <size_t>output.nbytes
            out_ptr = <void *>np.PyArray_DATA(output) if out_bytes else NULL
            with nogil:
                rc = b2_exec_execute_sources(
                    schedule, sources, views if has_views else NULL, n,
                    out_ptr, out_bytes, NULL, 0, 64 * 1024 * 1024, 64 * 1024 * 1024,
                    &report, &error)
            for cb_state in cb_states:
                if cb_state.error is not None:
                    raise cb_state.error
            if rc == -2:
                return None
            if rc:
                raise _typed_exec_error(
                    rc, (<bytes>error.message).decode("utf-8", "replace"),
                    report.execution.fp.flags, report.execution.fp.supported, 0, 0)
            return output, {
                "temporary_bytes": report.execution.mapped_bytes,
                "gathered_bytes": report.execution.gathered_bytes,
                "evaluated_tiles": report.execution.tiles,
                "zero_copy_tiles": report.execution.tiles if report.execution.gathered_bytes == 0 else 0,
                "fp_flags": report.execution.fp.flags,
                "fp_supported": bool(report.execution.fp.supported),
                "tile_items": tile_items,
                "maximum_reader_items": report.max_read_items,
                "reader_bytes": report.read_bytes,
            }
        finally:
            if schedule != NULL:
                b2_exec_schedule_free(schedule)
            if plan != NULL:
                b2_exec_free(plan)

    def evaluate_sources(self, inputs, readers, shape, size_t tile_items=65536):
        if len(shape) > 16 or len(inputs) > 128 or tile_items == 0 or tile_items > 2147483647:
            raise ValueError("Invalid storage-reader rank, input count or tile size")
        typed_res = self._cblosc2_eval_sources(inputs, readers, shape, tile_items)
        if typed_res is not None:
            return typed_res
        raise NotImplementedError("Native runtime does not support storage readers")

    def typed_plan(self):
        """Borrow the prepared kernel and its immutable compiler/FP policy."""
        cdef _TypedExecPlan result = _TypedExecPlan()
        cdef me_error error
        cdef int rc
        memset(&error, 0, sizeof(error))
        with nogil:
            rc = b2_exec_prepare_core_kernel(self._handle, 0, NULL, &result._plan, &error)
        if rc:
            raise_exec_error(rc, &error)
        result._borrowed_owners = (self,)
        if b2_exec_describe(result._plan, &result._info):
            raise ValueError("Cannot describe borrowed kernel plan")
        return result

    def evaluate_partitions(self, inputs, domain, partitions, selection=None,
                            unsigned raise_mask=0, size_t max_decode_bytes=67108864,
                            size_t max_gather_bytes=67108864, bint _allow_unsupported=False, _output=None,
                            _chunk_shape=None, _TypedFieldSource _source=None, bint _independent_rows=False):
        """Evaluate an authored Menudet kernel across immutable logical partitions."""
        cdef b2nd_source_t *reader = NULL
        cdef void *plan = NULL
        cdef void *schedule = NULL
        cdef b2_exec_meta metadata[128]
        cdef b2_exec_partition_spec spec
        cdef b2_exec_info info
        cdef const void *arrays[128]
        cdef b2_exec_view views[128]
        cdef b2_exec_source sources[128]
        cdef b2_exec_storage_report report
        cdef me_error error
        cdef np.ndarray output, np_value
        cdef b2nd_array_t *target = NULL
        cdef void *out_ptr = NULL
        cdef size_t out_bytes = 0
        cdef _TypedSourceState cb_state
        cdef size_t ndim = len(domain), n = len(inputs), i, j
        cdef int rc, admitted = 0, has_arrays = 0, has_views = 0, has_sources = 0
        if ndim > 16 or len(partitions) != ndim or n > 128:
            raise ValueError("Invalid partition rank or input limit")
        memset(&spec, 0, sizeof(spec))
        memset(&info, 0, sizeof(info))
        memset(&report, 0, sizeof(report))
        memset(&error, 0, sizeof(error))
        with nogil:
            rc = b2_exec_prepare_core_kernel(self._handle, 0, NULL, &plan, &error)
        if rc:
            raise_exec_error(rc, &error)
        try:
            if b2_exec_describe(plan, &info):
                raise ValueError("Cannot describe partition plan")
            if n != info.ninputs:
                raise ValueError("Partition input count mismatch")
            sig_names = [
                (<bytes>b2_core_kernel_name(self._handle, k)).decode("utf-8")
                for k in range(b2_core_kernel_ninputs(self._handle))
            ]
            if set(inputs) != set(sig_names):
                raise ValueError("Partition input names disagree with signature")
            ordered = [inputs[name] for name in sig_names]
            with HandleLocks([*ordered, _output]):
                memset(metadata, 0, sizeof(metadata))
                memset(arrays, 0, sizeof(arrays))
                memset(views, 0, sizeof(views))
                memset(sources, 0, sizeof(sources))
                owners = []
                cb_states = []
                for i, value in enumerate(ordered):
                    if isinstance(value, NDArray):
                        arrays[i] = <const void *>(<NDArray>value).array
                        has_arrays = 1
                        src_dtype = np.dtype(value.dtype).newbyteorder("=")
                        src_shape = value.shape
                    elif type(value) is np.ndarray:
                        np_value = value
                        src_dtype = np_value.dtype.newbyteorder("=")
                        src_shape = tuple(np_value.shape[k] for k in range(np_value.ndim))
                        owners.append(typed_view_binding(np_value, &views[i]))
                        has_views = 1
                    elif type(value) is _TypedFieldSource or (
                        hasattr(value, "dtype") and hasattr(value, "shape") and callable(getattr(value, "read", None))
                    ):
                        src_dtype = np.dtype(value.dtype).newbyteorder("=")
                        src_shape = tuple(value.shape)
                        if len(src_shape) > 16:
                            raise ValueError("Partition input rank exceeded")
                        if type(value) is _TypedFieldSource:
                            _bind_field_source(value, src_dtype, src_shape, &sources[i])
                        else:
                            cb_state = _TypedSourceState(value, src_dtype, None)
                            cb_states.append(cb_state)
                            sources[i].read = _typed_source_read_cb
                            sources[i].context = <void *>cb_state
                        sources[i].dtype = _me_dtype_from_numpy_dtype(src_dtype)
                        sources[i].itemsize = src_dtype.itemsize
                        sources[i].ndim = len(src_shape)
                        for j, ext in enumerate(src_shape):
                            sources[i].shape[j] = ext
                        has_sources = 1
                    else:
                        raise TypeError("Partition execution requires Blosc2, NumPy, or source adapter inputs")
                    if len(src_shape) > 16:
                        raise ValueError("Partition input rank exceeded")
                    metadata[i].dtype = _me_dtype_from_numpy_dtype(src_dtype)
                    metadata[i].itemsize = src_dtype.itemsize
                    metadata[i].ndim = len(src_shape)
                    for j, ext in enumerate(src_shape):
                        metadata[i].shape[j] = ext
                spec.ndim = ndim
                spec.independent_rows = _independent_rows
                if _chunk_shape is not None and len(_chunk_shape) != ndim:
                    raise ValueError("Invalid partition grid rank")
                for i in range(ndim):
                    spec.domain[i] = domain[i]
                    spec.partitions[i] = partitions[i]
                    if _chunk_shape is not None:
                        spec.chunk_shape[i] = _chunk_shape[i]
                if selection is not None:
                    sel_start, sel_stop = selection[:2]
                    sel_step = selection[2] if len(selection) == 3 else (1,) * ndim
                    if len(selection) not in (2, 3) or len(sel_start) != ndim or len(sel_stop) != ndim or len(sel_step) != ndim:
                        raise ValueError("Invalid partition selection rank")
                    spec.has_selection = 1
                    for i in range(ndim):
                        spec.sel_start[i] = sel_start[i]
                        spec.sel_stop[i] = sel_stop[i]
                        spec.sel_step[i] = sel_step[i]
                with nogil:
                    rc = b2_exec_specialize_partitions(
                        plan, metadata if n else NULL, n, &spec, 64 * 1024 * 1024, &schedule, &error)
                if rc:
                    raise_exec_error(rc, &error)
                if b2_exec_schedule_describe(schedule, &info):
                    raise ValueError("Cannot describe partition schedule")
                if _source is not None:
                    if _source.reader == NULL or has_sources:
                        return False
                    reader = _source.reader
                    _source.owners = (self, ordered, owners)
                    _source.dtype = self.signature_dtype(-1)
                    _source.shape = tuple(info.output_shape[i] for i in range(info.output_ndim))
                # Only this metadata/header-only admission result may select an old
                # wrapper route. Never catch execution exceptions to infer admission.
                with nogil:
                    rc = b2_exec_admit_partitions(
                        schedule, arrays if has_arrays else NULL, views if has_views else NULL,
                        sources if has_sources else NULL, n, &admitted, reader, &error)
                if rc:
                    raise_exec_error(rc, &error)
                if _source is not None:
                    return bool(admitted)
                if not admitted:
                    if _allow_unsupported:
                        return None
                    raise NotImplementedError("Partition storage binding is not admitted")
                out_shape = tuple(info.output_shape[i] for i in range(info.output_ndim))
                out_dtype = self.signature_dtype(-1)
                if _output is None:
                    output = np.empty(out_shape, dtype=out_dtype)
                    out_bytes = <size_t>output.nbytes
                    out_ptr = <void *>np.PyArray_DATA(output) if out_bytes else NULL
                elif isinstance(_output, NDArray) and _output.dtype == out_dtype:
                    target = (<NDArray>_output).array
                    out_bytes = _output.schunk.chunksize
                else:
                    raise ValueError("Invalid partition destination")
                if _nogil_enter(RELEASEGIL and not blosc2.IS_WASM and target == NULL):
                    try:
                        with nogil:
                            rc = b2_exec_execute_partitions(
                                schedule, arrays if has_arrays else NULL, views if has_views else NULL,
                                sources if has_sources else NULL, n, out_ptr, out_bytes, target, raise_mask,
                                max_decode_bytes, max_gather_bytes, &report, &error)
                    finally:
                        _nogil_exit()
                else:
                    rc = b2_exec_execute_partitions(
                        schedule, arrays if has_arrays else NULL, views if has_views else NULL,
                        sources if has_sources else NULL, n, out_ptr, out_bytes, target, raise_mask,
                        max_decode_bytes, max_gather_bytes, &report, &error)
            for cb_state in cb_states:
                if cb_state.error is not None:
                    raise cb_state.error
            if rc:
                raise _typed_exec_error(
                    rc, (<bytes>error.message).decode("utf-8", "replace"),
                    report.execution.fp.flags, report.execution.fp.supported, 0, 0)
            return (output if _output is None else _output), {
                "route": "c-blosc2-logical-partitions",
                "tasks": report.execution.tasks,
                "output_buffer_bytes": report.output_buffer_bytes,
                "write_calls": report.write_calls,
                "written_bytes": report.written_bytes,
                "logical_partitions": tuple(partitions),
                "evaluated_groups": report.evaluated_groups,
                "max_group_items": report.max_group_items,
                "tiles": report.execution.tiles,
                "map_calls": report.execution.map_calls,
                "temporary_bytes": report.execution.mapped_bytes,
                "gather_bytes": report.execution.gather_bytes,
                "gathered_bytes": report.execution.gathered_bytes,
                "decode_bytes": report.decode_bytes,
                "decodes": report.decodes,
                "decoded_bytes": report.decoded_bytes,
                "decode_cache_hits": report.cache_hits,
                "read_spans": report.read_spans,
                "input_materialization_bytes": 0,
                "output_copy_bytes": 0,
                "jit_calls": report.execution.jit_calls,
                "interpreter_calls": report.execution.interpreter_calls,
                "has_jit": bool(report.execution.jit_calls),
                "fp_flags": report.execution.fp.flags,
                "fp_supported": bool(report.execution.fp.supported),
            }
        finally:
            if schedule != NULL:
                b2_exec_schedule_free(schedule)
            if plan != NULL:
                b2_exec_free(plan)

    def evaluate(self, inputs, shape):
        cdef Py_ssize_t n = len(inputs)
        if n > 128:
            raise ValueError("Too many Menudet artifact inputs")
        cdef b2_artifact_input *bindings = NULL
        cdef b2_artifact_error error
        cdef np.ndarray array, output
        cdef list names = [key.encode("utf-8") for key in inputs]
        cdef list arrays = list(inputs.values())
        cdef bytes name
        cdef int rc
        cdef Py_ssize_t i
        cdef size_t count
        output = np.empty(shape, dtype=_numpy_dtype_from_me_dtype(b2_core_kernel_output(self._handle)))
        count = output.size
        if n:
            bindings = <b2_artifact_input *> calloc(n, sizeof(b2_artifact_input))
            if bindings == NULL:
                raise MemoryError()
        try:
            for i in range(n):
                array = arrays[i]
                if not array.flags.c_contiguous or not array.flags.aligned or not array.dtype.isnative:
                    raise ValueError("Native artifact inputs must be aligned, contiguous, and host-endian")
                name = names[i]
                if b'\x00' in name:
                    raise ValueError("Input names must not contain NUL")
                bindings[i].name = name
                bindings[i].dtype = _me_dtype_from_numpy_dtype(array.dtype)
                bindings[i].data = np.PyArray_DATA(array)
                bindings[i].nitems = array.size
            with nogil:
                rc = b2_core_kernel_eval(self._handle, bindings, <int>n, np.PyArray_DATA(output), count, &error)
            if rc:
                raise_artifact_error(rc, &error)
            return output
        finally:
            free(bindings)


def me_output_dtype(expression, operands):
    """Ask miniexpr what dtype *expression* would produce over *operands*.

    ``operands`` maps operand name -> numpy dtype.  Compiles with ME_AUTO, reads
    the inferred result back, and throws the program away.  python-blosc2 needs
    this before evaluating, because the output container must be allocated with a
    fixed itemsize and string widths are known only to miniexpr's own inference
    (e.g. `<U20` + `<U15` -> `<U34`).

    Returns a NumPy dtype, or None when MiniExpr cannot infer the expression.
    """
    cdef Py_ssize_t n = len(operands)
    cdef me_input_spec* variables = NULL
    cdef me_input_spec *var
    cdef bytes var_name
    cdef bytes expression_bytes
    cdef np.dtype operand_dtype
    cdef Py_ssize_t built = 0
    cdef int error = 0
    cdef int rc = 0
    cdef me_dtype out_dt
    cdef size_t itemsize = 0
    cdef Py_ssize_t i

    if n > 0:
        variables = <me_input_spec *> calloc(n, sizeof(me_input_spec))
        if variables == NULL:
            raise MemoryError()

    try:
        for k, v in operands.items():
            var = &variables[built]
            operand_dtype = np.dtype(v)
            try:
                var.dtype = _me_dtype_from_numpy_dtype(operand_dtype)
            except TypeError:
                return None
            if <int>var.dtype < 0:
                return None
            var_name = k.encode("utf-8") if isinstance(k, str) else k
            var.name = <char *> malloc(strlen(var_name) + 1)
            if var.name == NULL:
                raise MemoryError()
            strcpy(<char *>var.name, var_name)
            var.itemsize = operand_dtype.itemsize if operand_dtype.num in (18, 19) else 0
            built += 1

        from blosc2.utils import canonicalize_miniexpr_functions
        expression = canonicalize_miniexpr_functions(expression)
        expression_bytes = (
            (<str>expression).encode("utf-8") if isinstance(expression, str) else expression
        )
        if any(line.lstrip().startswith("def ") for line in expression_bytes.decode("utf-8").splitlines()):
            # Source-authored UDFs are explicitly portable kernels, not formulas.
            import re
            from blosc2.menudet_kernel import MenudetKernel
            try:
                entry = re.search(r"(?m)^def ([A-Za-z_]\w*)\(", expression_bytes.decode("utf-8"))
                if entry is None:
                    return None
                kernel = MenudetKernel.from_recipe({
                    "version": 1, "language_version": "0.2",
                    "source": expression_bytes.decode("utf-8"), "entry_point": entry.group(1),
                    "inputs": list(operands), "constants": [], "output": None,
                    "cardinality": "elementwise", "ndim": 0, "casting": "unsafe",
                }, operands)
            except (TypeError, ValueError, NotImplementedError):
                return None
            return kernel.output_dtype
        rc = b2_formula_describe(expression_bytes, variables, <size_t>n, &out_dt, &itemsize)
        if rc != 0:
            return None

        if out_dt == ME_STRING:
            if itemsize == 0 or itemsize % 4 != 0:
                return None
            return np.dtype("<U%d" % (itemsize // 4))
        if out_dt == ME_BYTES:
            if itemsize == 0:
                return None
            return np.dtype("S%d" % itemsize)
        return _numpy_dtype_from_me_dtype(out_dt)
    finally:
        for i in range(built):
            free(<void *>variables[i].name)
        free(variables)


@cython.cdivision(True)
cpdef int64_t divisor_at_most(int64_t a, int64_t b):
    """Return the largest divisor of positive ``a`` not exceeding ``b``.

    Return 1 when ``b < 1``, preserving the partitioning fallback.  Probe
    nearby candidates first, then enumerate divisor pairs in constant memory
    and O(min(b, sqrt(a))) worst-case time.
    """
    cdef int64_t i = 1, q, best = 1
    cdef int probe

    if a <= 0:
        raise ValueError("a must be positive")
    if b >= a:
        return a

    for probe in range(8):
        if b <= 0:
            return 1
        if a % b == 0:
            return b
        b -= 1

    # The complementary divisors decrease as i increases, so the first one
    # below the remaining bound is optimal.  Division avoids i*i overflow.
    while i <= b and i <= a // i:
        if a % i == 0:
            q = a // i
            if q <= b:
                return q
            best = i
        i += 1

    return best


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
def nearest_divisor(int64_t a, int64_t b, bint strict=False):
    """Find the divisor of `a` that is closest to `b`.

    Parameters
    ----------
    a : int
        The number for which to find divisors.
    b : int
        The reference value to compare divisors against.
    strict : bool, optional
        If True, return the largest divisor not exceeding `b`.  This is also
        the behavior for `a > 100_000`.

    Returns
    -------
    int
        The divisor of `a` that is closest to `b`.

    Notes
    -----
    This is a *much* faster version than its Python counterpart.
    """
    cdef:
        int64_t i, closest, min_diff, diff
        bint found

    if a > 100_000 or strict:
        return divisor_at_most(a, b)

    # For smaller numbers, find the closest divisor
    closest = 1
    min_diff = a  # Initialize to a large value
    found = False

    # Search for divisors up to sqrt(a)
    i = 1
    while i * i <= a:
        if a % i == 0:
            # Check i as a divisor
            diff = c_abs(i - b)
            if diff < min_diff:
                min_diff = diff
                closest = i
                found = True

            # Check a/i as a divisor
            diff = c_abs(a // i - b)
            if diff < min_diff:
                min_diff = diff
                closest = a // i
                found = True
        i += 1

    return closest if found else 1


def cbuffer_sizes(src):
    cdef const uint8_t[:] typed_view_src
    mem_view_src = memoryview(src)
    typed_view_src = mem_view_src.cast('B')
    _check_comp_length('src', typed_view_src.nbytes)
    cdef int32_t nbytes
    cdef int32_t cbytes
    cdef int32_t blocksize
    blosc2_cbuffer_sizes(<void*>&typed_view_src[0], &nbytes, &cbytes, &blocksize)
    return nbytes, cbytes, blocksize


cpdef compress(src, int32_t typesize=8, int clevel=9, filter=blosc2.Filter.SHUFFLE, codec=blosc2.Codec.BLOSCLZ):
    set_compressor(codec)
    cdef int32_t len_src = <int32_t> len(src)
    cdef Py_buffer buf
    PyObject_GetBuffer(src, &buf, PyBUF_SIMPLE)
    dest = bytes(buf.len + BLOSC2_MAX_OVERHEAD)
    cdef int32_t len_dest =  <int32_t> len(dest)
    cdef int size
    cdef int filter_ = filter.value if isinstance(filter, Enum) else 0
    if codec == blosc2.Codec.BLIZZ and filter == blosc2.Filter.SHUFFLE:
        filter_ = 0
    _dest = <void*> <char *> dest
    if _nogil_enter(RELEASEGIL):
        with nogil:
            size = blosc2_compress(clevel, filter_, <int32_t> typesize, buf.buf, <int32_t> buf.len, _dest, len_dest)
        _nogil_exit()
    else:
        size = blosc2_compress(clevel, filter_, <int32_t> typesize, buf.buf, <int32_t> buf.len, _dest, len_dest)
    PyBuffer_Release(&buf)
    if size > 0:
        return dest[:size]
    else:
        raise ValueError("Cannot compress")


cdef int32_t _checked_dst_size(Py_ssize_t dst_len, int32_t nbytes) except -1:
    """The destsize for decompressing into a dst of `dst_len` bytes: its length, up to the INT_MAX that
    C-Blosc2 takes.  C-Blosc2 refuses a chunk larger than destsize; this raises the documented errors first,
    for an empty dst or one smaller than `nbytes` (the header's size of the decompressed data)."""
    if dst_len == 0:
        raise ValueError("The dst length must be greater than 0")
    if dst_len < nbytes:
        raise RuntimeError(f"The dst length ({dst_len} bytes) is smaller than the decompressed size of src "
                           f"({nbytes} bytes)")
    return <int32_t>min(dst_len, INT_MAX)


cdef int _blosc_decompress(const uint8_t *src, int32_t srcsize, void *dest, int32_t destsize) noexcept:
    """blosc2_decompress(), which uses the global context and its number of threads, except for chunks that
    can run Python code (see _chunk_runs_python()): those get a context of one thread of their own."""
    cdef blosc2_context *dctx
    cdef int rc
    if not _chunk_runs_python(src, srcsize):
        return blosc2_decompress(src, srcsize, dest, destsize)
    dctx = blosc2_create_dctx(BLOSC2_DPARAMS_DEFAULTS)  # one thread
    if dctx == NULL:
        return BLOSC2_ERROR_MEMORY_ALLOC
    rc = blosc2_decompress_ctx(dctx, src, srcsize, dest, destsize)
    blosc2_free_ctx(dctx)
    return rc


def decompress(src, dst=None, as_bytearray=False):
    cdef int32_t nbytes
    cdef int32_t cbytes
    cdef int32_t blocksize
    cdef const uint8_t[:] typed_view_src

    mem_view_src = memoryview(src)
    typed_view_src = mem_view_src.cast('B')
    _check_comp_length('src', len(typed_view_src))
    blosc2_cbuffer_sizes(<void*>&typed_view_src[0], &nbytes, &cbytes, &blocksize)
    cdef int32_t srcsize = <int32_t>min(len(typed_view_src), INT_MAX)
    cdef Py_buffer buf
    if dst is not None:
        PyObject_GetBuffer(dst, &buf, PyBUF_SIMPLE | PyBUF_WRITABLE)
        try:
            size = _blosc_decompress(&typed_view_src[0], srcsize, buf.buf,
                                     _checked_dst_size(buf.len, nbytes))
        finally:
            PyBuffer_Release(&buf)
    else:
        dst = PyBytes_FromStringAndSize(NULL, nbytes)
        if dst is None:
            raise RuntimeError("Could not get a bytes object")
        size = _blosc_decompress(&typed_view_src[0], srcsize, <void*> <char *> dst, nbytes)
        if size >= 0:
            return bytearray(dst) if as_bytearray else dst
    if size < 0:
        _raise_callback_error()
        raise RuntimeError("Cannot decompress")


def set_compressor(codec):
    codec = codec.name.lower().encode("utf-8")
    size = blosc1_set_compressor(codec)
    if size == -1:
        raise ValueError("The code is not available")
    else:
        return size

def free_resources():
    rc = blosc2_free_resources()
    if rc < 0:
        raise ValueError("Could not free the resources")

def set_prefetch(int nthreads, int64_t max_ahead, int64_t piece_size):
    rc = blosc2_set_prefetch(nthreads, max_ahead, piece_size)
    if rc < 0:
        raise ValueError(f"nthreads must be in [0, {BLOSC2_PREFETCH_MAX_NTHREADS}], max_ahead must not be "
                         f"negative and piece_size must be 0 or at least {BLOSC2_PREFETCH_MIN_PIECE_SIZE}.")
    return rc

def set_nthreads(nthreads):
    if nthreads > INT_MAX:
        raise ValueError("nthreads must be less or equal than 2^31 - 1.")
    rc = blosc2_set_nthreads(nthreads)
    if rc < 0:
        raise ValueError("nthreads must be a positive integer.")
    else:
        return rc

def context_nthreads(int16_t nthreads):
    """The number of threads that C-Blosc2 gives a compression context asking for `nthreads`: the
    BLOSC_NTHREADS environment variable instead, when that is set to a number it accepts."""
    cdef blosc2_cparams cparams = BLOSC2_CPARAMS_DEFAULTS
    cparams.nthreads = nthreads
    cdef blosc2_context *cctx = blosc2_create_cctx(cparams)
    if cctx == NULL:
        raise MemoryError()
    blosc2_ctx_get_cparams(cctx, &cparams)
    blosc2_free_ctx(cctx)
    return cparams.nthreads

def set_blocksize(size_t blocksize=0):
    blosc1_set_blocksize(blocksize)

def clib_info(codec):
    cdef char* clib
    cdef char* version
    codec = codec.name.lower().encode("utf-8")
    if blosc2_compname_to_compcode(codec) < 0:
        raise ValueError("The compression library is not supported.")
    rc = blosc2_get_complib_info(codec, &clib, &version)
    if rc < 0:
        raise ValueError("The compression library is not supported.")
    try:
        return clib, version
    finally:
        free(clib)
        free(version)

def get_clib(bytesobj):
    rc = blosc2_cbuffer_complib(<void *> <char*> bytesobj)
    if rc == NULL:
        raise ValueError("Cannot get the info for the compressor")
    else:
        return rc

def get_compressor():
    return blosc1_get_compressor()


cdef c_bool RELEASEGIL = False  # never set on wasm32 (see blosc2.set_releasegil)

def set_releasegil(c_bool gilstate):
    global RELEASEGIL
    oldstate = RELEASEGIL
    RELEASEGIL = gilstate
    return oldstate

# Ids of the codecs and filters registered from Python (register_codec(), register_filter()), whose
# callbacks need the GIL.  C-Blosc2 cannot unregister them, so these are never cleared.  They let the GIL
# checks of compressions and chunk headers run without Python lookups; slice reads (_can_release_gil())
# still look at blosc2.ucodecs_registry and blosc2.ufilters_registry, which tests replace to force reads
# without the GIL.
cdef c_bool _python_codec_ids[256]
cdef c_bool _python_filter_ids[256]
cdef c_bool _python_ids_registered = False

cdef inline c_bool _uses_python_filter(const blosc2_cparams *cparams) noexcept:
    cdef int i
    for i in range(BLOSC2_MAX_FILTERS):
        if _python_filter_ids[cparams.filters[i]]:
            return True
    return False

cdef c_bool _cctx_can_release_gil(blosc2_context *cctx) noexcept:
    """Whether compressing with `cctx` can run without the GIL: only if no Python callback can run,
    i.e. its prefilter, codec and filters are not Python ones, and never on wasm32."""
    cdef blosc2_cparams cparams
    if blosc2.IS_WASM or cctx == NULL or blosc2_ctx_get_cparams(cctx, &cparams) < 0:
        return False
    return not (cparams.prefilter != NULL or _python_codec_ids[cparams.compcode]
                or _uses_python_filter(&cparams))

cdef c_bool _can_compress_without_gil(blosc2_context *cctx) noexcept:
    """Whether compressing with `cctx` may release the GIL as set_releasegil() asks: only if no Python
    callback can run, i.e. its prefilter, codec and filters are not Python ones."""
    return RELEASEGIL and _cctx_can_release_gil(cctx)

cdef int _compress_ctx(blosc2_context *cctx, const void *src, int32_t srcsize, void *dest,
                       int32_t destsize) noexcept:
    """blosc2_compress_ctx(), without the GIL if _can_compress_without_gil(cctx)."""
    cdef int rc
    if _nogil_enter(_can_compress_without_gil(cctx)):
        with nogil:
            rc = blosc2_compress_ctx(cctx, src, srcsize, dest, destsize)
        _nogil_exit()
    else:
        rc = blosc2_compress_ctx(cctx, src, srcsize, dest, destsize)
    return rc

cdef int _decompress_ctx(blosc2_context *dctx, const void *src, int32_t srcsize, void *dest,
                         int32_t destsize) noexcept:
    """blosc2_decompress_ctx() with a context without postfilter, without the GIL if set_releasegil() asks
    and the chunk uses no codec or filter registered from Python."""
    cdef int rc
    if _nogil_enter(RELEASEGIL and not _chunk_runs_python(<const uint8_t*>src, srcsize)):
        with nogil:
            rc = blosc2_decompress_ctx(dctx, src, srcsize, dest, destsize)
        _nogil_exit()
    else:
        rc = blosc2_decompress_ctx(dctx, src, srcsize, dest, destsize)
    return rc

cdef int _raise_callback_error() except -1:
    """Raise the pending exception of a Python callback that failed in the C call that just returned, if
    any.  Call it right after that call: running Python code with the exception pending ends in a
    SystemError."""
    return -1 if PyErr_Occurred() != NULL else 0


cdef enum _write_op:
    _WRITE_APPEND
    _WRITE_INSERT
    _WRITE_UPDATE


cdef inline int64_t _store_buffer_nogil(blosc2_schunk *schunk, _write_op op, int64_t nchunk,
                                        const void *src, int32_t nbytes) noexcept nogil:
    if op == _WRITE_APPEND:
        return blosc2_schunk_append_buffer(schunk, src, nbytes)
    if op == _WRITE_INSERT:
        return blosc2_schunk_insert_buffer(schunk, nchunk, src, nbytes)
    return blosc2_schunk_update_buffer(schunk, nchunk, src, nbytes)


cdef int64_t _store_buffer(blosc2_schunk *schunk, _write_op op, int64_t nchunk,
                           const void *src, Py_ssize_t nbytes) except? -1:
    """Compress `nbytes` at `src` with the super-chunk's context and append it (`nchunk` is
    ignored then), insert it at `nchunk` or replace chunk `nchunk` with it; c-blosc2 reuses its
    compression buffer for frames.  Returns the number of chunks, or a negative c-blosc2 error
    code."""
    cdef int64_t rc
    if nbytes > BLOSC2_MAX_BUFFERSIZE:
        raise ValueError(f"Cannot compress more than {BLOSC2_MAX_BUFFERSIZE} bytes into one chunk")
    if _nogil_enter(_can_compress_without_gil(schunk.cctx)):
        with nogil:
            rc = _store_buffer_nogil(schunk, op, nchunk, src, <int32_t> nbytes)
        _nogil_exit()
    else:
        rc = _store_buffer_nogil(schunk, op, nchunk, src, <int32_t> nbytes)
    return rc


cdef int64_t _store_data(blosc2_schunk *schunk, _write_op op, int64_t nchunk, data,
                         str error) except -1:
    """_store_buffer() for an object exposing the buffer protocol; raises RuntimeError(error)
    if c-blosc2 fails."""
    cdef Py_buffer buf
    cdef int64_t rc
    PyObject_GetBuffer(data, &buf, PyBUF_SIMPLE)
    try:
        rc = _store_buffer(schunk, op, nchunk, buf.buf, buf.len)
    finally:
        PyBuffer_Release(&buf)
    if rc < 0:
        _raise_callback_error()
        raise RuntimeError(error)
    return rc

def get_blocksize():
    return blosc1_get_blocksize()

cdef inline c_bool _runs_python_callbacks(const blosc2_cparams *cparams) noexcept:
    """Whether `cparams` name a codec or filter registered from Python."""
    return _python_codec_ids[cparams.compcode] or _uses_python_filter(cparams)


cdef _check_blosc_nthreads():
    """Codecs and filters registered from Python need one-thread contexts, but C-Blosc2 gives every
    context BLOSC_NTHREADS threads when that is set (also the ones asking for one), and their callbacks
    would then run on C-Blosc2's worker threads, without the GIL: raise instead.  Checked where they are
    registered and where contexts for their data are set up, since the variable can change at run time."""
    nthreads = context_nthreads(1)
    if nthreads > 1:
        raise ValueError(f"BLOSC_NTHREADS={nthreads} is not supported with codecs or filters registered "
                         f"from Python: C-Blosc2 would run them on {nthreads} threads, but they need one "
                         "(unset BLOSC_NTHREADS or set it to 1)")


cdef _check_cparams(blosc2_cparams *cparams):
    if _runs_python_callbacks(cparams):
        _check_blosc_nthreads()
    if cparams.nthreads > 1:
        if _python_codec_ids[cparams.compcode]:
            raise ValueError("Cannot use multi-threading with user defined Python codecs")
        if _uses_python_filter(cparams):
            raise ValueError("Cannot use multi-threading with user defined Python filters")
        if cparams.prefilter != NULL:
            raise ValueError("`nthreads` must be 1 when a prefilter is set")

cdef _check_dparams(blosc2_dparams* dparams, blosc2_cparams* cparams=NULL):
    if cparams == NULL:
        return
    if _runs_python_callbacks(cparams):
        _check_blosc_nthreads()
    if dparams.nthreads > 1:
        if _python_codec_ids[cparams.compcode]:
            raise ValueError("Cannot use multi-threading with user defined Python codecs")
        if _uses_python_filter(cparams):
            raise ValueError("Cannot use multi-threading with user defined Python filters")
        if dparams.postfilter != NULL:
            raise ValueError("`nthreads` must be 1 when a postfilter is set")


cdef _one_thread_for_python_callbacks(blosc2_schunk *sc):
    """Give `sc` one-thread contexts if its codec or a filter is registered from Python, the rule that
    _check_cparams() and _check_dparams() enforce for new containers.  Super-chunks made from frames or
    opened from files start with C-Blosc2's global number of threads, which would run the Python
    callbacks on C-Blosc2's worker threads, without the GIL.  Raises if BLOSC_NTHREADS is above one."""
    cdef blosc2_context *ctx
    if not _runs_python_callbacks(sc.storage.cparams):
        return
    _check_blosc_nthreads()
    if sc.storage.cparams.nthreads != 1:
        sc.storage.cparams.nthreads = 1
        ctx = blosc2_create_cctx(dereference(sc.storage.cparams))
        if ctx == NULL:
            raise RuntimeError("Could not create compression context")
        blosc2_free_ctx(sc.cctx)
        sc.cctx = ctx
    if sc.storage.dparams.nthreads != 1:
        sc.storage.dparams.nthreads = 1
        ctx = blosc2_create_dctx(dereference(sc.storage.dparams))
        if ctx == NULL:
            raise RuntimeError("Could not create decompression context")
        blosc2_free_ctx(sc.dctx)
        sc.dctx = ctx


cdef dict _second_codec_options = {
    None: BLOSC2_SECOND_CODEC_NONE,
    blosc2.Codec.BLOSCLZ: BLOSC2_SECOND_CODEC_BLOSCLZ,
    blosc2.Codec.LZ4: BLOSC2_SECOND_CODEC_LZ4,
    blosc2.Codec.LZ4HC: BLOSC2_SECOND_CODEC_LZ4HC,
    blosc2.Codec.ZLIB: BLOSC2_SECOND_CODEC_ZLIB,
    blosc2.Codec.ZSTD: BLOSC2_SECOND_CODEC_ZSTD,
}
cdef dict _second_codec_by_option = {v: k for k, v in _second_codec_options.items()}


cdef blosc2_second_codec _second_codec_option(codec) except? BLOSC2_SECOND_CODEC_NONE:
    if codec is None:
        return BLOSC2_SECOND_CODEC_NONE
    try:
        return _second_codec_options[blosc2.Codec(codec)]
    except (ValueError, KeyError):
        raise ValueError(f"Unsupported second codec: {codec!r}") from None


cdef create_cparams_from_kwargs(blosc2_cparams *cparams, kwargs):
    memcpy(cparams, &BLOSC2_CPARAMS_DEFAULTS, sizeof(BLOSC2_CPARAMS_DEFAULTS))
    if "compcode" in kwargs:
        raise NameError("`compcode` has been renamed to `codec`. Please go update your code.")
    if "shuffle" in kwargs:
        raise NameError("`shuffle` has been substituted by `filters`. Please go update your code.")
    codec = kwargs.get('codec', blosc2.cparams_dflts['codec'])
    cparams.compcode = codec if not isinstance(codec, blosc2.Codec) else codec.value
    second_codec = kwargs.get('second_codec', blosc2.cparams_dflts['second_codec'])
    cparams.second_codec = _second_codec_option(second_codec)
    cparams.compcode_meta = kwargs.get('codec_meta', blosc2.cparams_dflts['codec_meta'])
    cparams.clevel = kwargs.get('clevel', blosc2.cparams_dflts['clevel'])
    cparams.use_dict = kwargs.get('use_dict', blosc2.cparams_dflts['use_dict'])
    cparams.typesize = typesize = kwargs.get('typesize', blosc2.cparams_dflts['typesize'])
    cparams.nthreads = kwargs.get('nthreads', 1 if blosc2.IS_WASM else blosc2.nthreads)
    if blosc2.IS_WASM:
        cparams.nthreads = 1
    cparams.blocksize = kwargs.get('blocksize', blosc2.cparams_dflts['blocksize'])
    splitmode = kwargs.get('splitmode', blosc2.cparams_dflts['splitmode'])
    cdef bint blizz = cparams.compcode == blosc2.Codec.BLIZZ.value
    if blizz and splitmode in (blosc2.SplitMode.AUTO_SPLIT, blosc2.SplitMode.FORWARD_COMPAT_SPLIT):
        splitmode = blosc2.SplitMode.NEVER_SPLIT
    cparams.splitmode = splitmode.value
    # TODO: support the commented ones in the future
    #schunk_c = kwargs.get('schunk', blosc2.cparams_dflts['schunk'])
    #cparams.schunk = <void *> schunk_c
    cparams.schunk = NULL
    for i in range(BLOSC2_MAX_FILTERS):
        cparams.filters[i] = 0
        cparams.filters_meta[i] = 0

    filters = kwargs.get('filters', blosc2.cparams_dflts['filters'])
    if blizz and 'filters' not in kwargs:
        filters = [blosc2.Filter.NOFILTER] * BLOSC2_MAX_FILTERS
    if len(filters) > BLOSC2_MAX_FILTERS:
        raise ValueError(f"filters list cannot exceed {BLOSC2_MAX_FILTERS}")
    # Looked up once: an enum's value is a slow descriptor
    cdef int bytedelta = blosc2.Filter.BYTEDELTA.value
    for i, filter in enumerate(filters):
        cparams.filters[i] = filter.value if isinstance(filter, Enum) else filter
        # Bytedelta does not work on typesize 1
        if cparams.filters[i] == bytedelta and typesize == 1:
            cparams.filters[i] = 0

    if "filters_meta" not in kwargs:
        # If not specified, we can still assign a 0 list to it
        filters_meta = [0] * len(filters)
    else:
        filters_meta = kwargs['filters_meta']
        if len(filters) != len(filters_meta):
            raise ValueError("filters and filters_meta lists must have same length")
    cdef int8_t meta_value
    for i, meta in enumerate(filters_meta):
        # We still may want to encode negative values
        meta_value = <int8_t>meta if meta < 0 else meta
        if meta_value == 0 and cparams.filters[i] == bytedelta:
            # bytedelta typesize cannot be zero when using compress2
            cparams.filters_meta[i] = <uint8_t>typesize
        else:
            cparams.filters_meta[i] = <uint8_t>meta_value

    cparams.prefilter = NULL
    cparams.preparams = NULL
    tuner = kwargs.get('tuner', blosc2.cparams_dflts['tuner'])
    cparams.tuner_id = tuner.value
    cparams.tuner_params = NULL
    cparams.instr_codec = False
    cparams.codec_params = NULL
    for i in range(len(filters)):
        cparams.filter_params[i] = NULL

    _check_cparams(cparams)


def compress2(src, **kwargs):
    cdef blosc2_cparams cparams
    create_cparams_from_kwargs(&cparams, kwargs)

    cdef blosc2_context *cctx
    cdef Py_buffer buf
    PyObject_GetBuffer(src, &buf, PyBUF_SIMPLE)
    cdef int size
    cdef int32_t len_dest = <int32_t> (buf.len + BLOSC2_MAX_OVERHEAD)
    dest = bytes(len_dest)
    _dest = <void*> <char *> dest
    cctx = blosc2_create_cctx(cparams)
    if cctx == NULL:
        PyBuffer_Release(&buf)
        raise RuntimeError("Could not create the compression context")
    size = _compress_ctx(cctx, buf.buf, <int32_t> buf.len, _dest, len_dest)
    blosc2_free_ctx(cctx)
    PyBuffer_Release(&buf)
    _check_rc(size, "Could not compress the data")
    if size == 0:
        del dest
        raise RuntimeError("The result could not fit ")
    return dest[:size]

cdef create_dparams_from_kwargs(blosc2_dparams *dparams, kwargs, blosc2_cparams* cparams=NULL):
    memcpy(dparams, &BLOSC2_DPARAMS_DEFAULTS, sizeof(BLOSC2_DPARAMS_DEFAULTS))
    dparams.nthreads = kwargs.get('nthreads', 1 if blosc2.IS_WASM else blosc2.nthreads)
    if blosc2.IS_WASM:
        dparams.nthreads = 1
    dparams.schunk = NULL
    dparams.postfilter = NULL
    dparams.postparams = NULL
    # TODO: support the next ones in the future
    #dparams.schunk = kwargs.get('schunk', blosc2.dparams_dflts['schunk'])
    #dparams.typesize = typesize = kwargs.get('typesize', blosc2.dparams_dflts['typesize'])
    _check_dparams(dparams, cparams)

# The offset in the extended header of a chunk of the id of its codec when the codec bits of its flags say
# BLOSC_UDCODEC_FORMAT (README_CHUNK_FORMAT.rst in C-Blosc2; blosc2.h has no name for it)
cdef enum:
    _CHUNK_UDCODEC = 0x16

cdef c_bool _chunk_runs_python(const uint8_t *chunk, int32_t chunksize) noexcept:
    """Whether decompressing `chunk` can run a codec or filter registered from Python, as its header tells.
    Their callbacks need the GIL, so they must run on the calling thread, holding it: C-Blosc2's worker
    threads never hold it."""
    cdef uint8_t flags
    cdef uint8_t codec
    cdef int i
    if not _python_ids_registered or chunksize < BLOSC_EXTENDED_HEADER_LENGTH:
        return False
    flags = chunk[BLOSC2_CHUNK_FLAGS]
    # Only an extended header (both shuffle flags set) can name user codecs and filters
    if not (flags & BLOSC_DOSHUFFLE and flags & BLOSC_DOBITSHUFFLE):
        return False
    codec = flags >> 5  # the codec bits of the flags (5-7)
    if codec == BLOSC_UDCODEC_FORMAT:
        codec = chunk[_CHUNK_UDCODEC]
    if _python_codec_ids[codec]:
        return True
    for i in range(BLOSC2_MAX_FILTERS):
        if _python_filter_ids[chunk[BLOSC2_CHUNK_FILTER_CODES + i]]:
            return True
    return False

def decompress2(src, dst=None, **kwargs):
    cdef blosc2_dparams dparams
    cdef char *dst_buf
    cdef void *view
    create_dparams_from_kwargs(&dparams, kwargs)

    cdef const uint8_t[:] typed_view_src
    mem_view_src = memoryview(src)
    typed_view_src = mem_view_src.cast('B')
    _check_comp_length('src', typed_view_src.nbytes)
    cdef int32_t nbytes
    cdef int32_t cbytes
    cdef int32_t blocksize
    cdef int32_t srcsize = <int32_t>min(len(typed_view_src), INT_MAX)
    blosc2_cbuffer_sizes(<void*>&typed_view_src[0], &nbytes, &cbytes, &blocksize)
    if dparams.nthreads > 1 and _chunk_runs_python(&typed_view_src[0], srcsize):
        dparams.nthreads = 1
    cdef blosc2_context *dctx = blosc2_create_dctx(dparams)
    if dctx == NULL:
        raise RuntimeError("Could not create decompression context")
    cdef Py_buffer buf
    if dst is not None:
        view = <void*>&typed_view_src[0]
        # For lazy chunks, blosc2_cbuffer_sizes() only reports the header cbytes.
        # The decode context needs the full source buffer length.
        try:
            PyObject_GetBuffer(dst, &buf, PyBUF_SIMPLE | PyBUF_WRITABLE)
            try:
                size = _decompress_ctx(dctx, view, srcsize, buf.buf, _checked_dst_size(buf.len, nbytes))
            finally:
                PyBuffer_Release(&buf)
        finally:
            blosc2_free_ctx(dctx)
    else:
        dst = PyBytes_FromStringAndSize(NULL, nbytes)
        if dst is None:
            blosc2_free_ctx(dctx)
            raise RuntimeError("Could not get a bytes object")
        dst_buf = <char*>dst
        view = <void*>&typed_view_src[0]
        # For lazy chunks, blosc2_cbuffer_sizes() only reports the header cbytes.
        # The decode context needs the full source buffer length.
        size = _decompress_ctx(dctx, view, srcsize, <void*>dst_buf, nbytes)
        blosc2_free_ctx(dctx)
        if size >= 0:
            return dst
    if size < 0:
        _raise_callback_error()
        raise ValueError("Error while decompressing, check the src data and/or the dparams")


def vlcompress(srcs, **kwargs):
    cdef blosc2_cparams cparams
    create_cparams_from_kwargs(&cparams, kwargs)

    cdef Py_ssize_t nblocks = len(srcs)
    if nblocks <= 0:
        raise ValueError("At least one block is required")

    cdef blosc2_context *cctx = NULL
    cdef Py_buffer *buffers = <Py_buffer*>calloc(nblocks, sizeof(Py_buffer))
    cdef const void **src_ptrs = <const void **>malloc(nblocks * sizeof(void *))
    cdef int32_t *srcsizes = <int32_t*>malloc(nblocks * sizeof(int32_t))
    cdef Py_ssize_t acquired = 0
    cdef Py_ssize_t i
    cdef int64_t total_nbytes = 0
    cdef int32_t len_dest
    cdef int size
    cdef Py_ssize_t release_i
    cdef void *_dest
    if buffers == NULL or src_ptrs == NULL or srcsizes == NULL:
        free(buffers)
        free(src_ptrs)
        free(srcsizes)
        raise MemoryError()

    try:
        for i in range(nblocks):
            PyObject_GetBuffer(srcs[i], &buffers[i], PyBUF_SIMPLE)
            acquired += 1
            if buffers[i].len <= 0:
                raise ValueError("Each VL block must have at least one byte")
            src_ptrs[i] = buffers[i].buf
            srcsizes[i] = <int32_t>buffers[i].len
            total_nbytes += buffers[i].len

        # VL blocks can carry enough per-block framing that the simple
        # total_nbytes + global_overhead estimate is too small for many tiny
        # buffers.  Budget one max-overhead chunk per block as a conservative
        # upper bound for the temporary destination.
        len_dest = <int32_t>(total_nbytes + BLOSC2_MAX_OVERHEAD * (nblocks + 1) + 64)
        dest = PyBytes_FromStringAndSize(NULL, len_dest)
        if dest is None:
            raise MemoryError()
        _dest = <void*><char *>dest
        cctx = blosc2_create_cctx(cparams)
        if cctx == NULL:
            raise RuntimeError("Could not create the compression context")
        if _nogil_enter(_can_compress_without_gil(cctx)):
            with nogil:
                size = blosc2_vlcompress_ctx(cctx, src_ptrs, srcsizes, <int32_t>nblocks, _dest, len_dest)
            _nogil_exit()
        else:
            size = blosc2_vlcompress_ctx(cctx, src_ptrs, srcsizes, <int32_t>nblocks, _dest, len_dest)
    finally:
        if cctx != NULL:
            blosc2_free_ctx(cctx)
        for release_i in range(acquired):
            PyBuffer_Release(&buffers[release_i])
        free(buffers)
        free(src_ptrs)
        free(srcsizes)

    _check_rc(size, "Could not compress the data")
    if size == 0:
        del dest
        raise RuntimeError("The result could not fit ")
    return dest[:size]


def vldecompress(src, **kwargs):
    cdef blosc2_dparams dparams
    create_dparams_from_kwargs(&dparams, kwargs)

    cdef const uint8_t[:] typed_view_src
    mem_view_src = memoryview(src)
    typed_view_src = mem_view_src.cast('B')
    _check_comp_length('src', typed_view_src.nbytes)
    cdef int32_t nbytes
    cdef int32_t cbytes
    cdef int32_t nblocks
    cdef int32_t srcsize = <int32_t>typed_view_src.nbytes
    blosc2_cbuffer_sizes(<void*>&typed_view_src[0], &nbytes, &cbytes, &nblocks)
    if dparams.nthreads > 1 and _chunk_runs_python(&typed_view_src[0], srcsize):
        dparams.nthreads = 1
    cdef blosc2_context *dctx = blosc2_create_dctx(dparams)
    if dctx == NULL:
        raise RuntimeError("Could not create decompression context")
    if nblocks <= 0:
        blosc2_free_ctx(dctx)
        raise ValueError("Chunk does not contain VL blocks")

    cdef void **dests = <void**>calloc(nblocks, sizeof(void *))
    cdef int32_t *destsizes = <int32_t*>malloc(nblocks * sizeof(int32_t))
    cdef int32_t rc
    cdef int32_t i
    cdef list out = []
    if dests == NULL or destsizes == NULL:
        blosc2_free_ctx(dctx)
        free(dests)
        free(destsizes)
        raise MemoryError()

    try:
        # For lazy chunks, blosc2_cbuffer_sizes() only reports the header cbytes.
        # The decode context needs the full source buffer length.
        rc = blosc2_vldecompress_ctx(dctx, <void*>&typed_view_src[0], srcsize, dests, destsizes, nblocks)
        _check_rc(rc, "Could not decompress the data")
        for i in range(rc):
            out.append(PyBytes_FromStringAndSize(<char*>dests[i], destsizes[i]))
            free(dests[i])
            dests[i] = NULL
        return out
    finally:
        for i in range(nblocks):
            if dests[i] != NULL:
                free(dests[i])
        free(dests)
        free(destsizes)
        blosc2_free_ctx(dctx)


def vldecompress_block(src, int32_t nblock, **kwargs):
    cdef blosc2_dparams dparams
    create_dparams_from_kwargs(&dparams, kwargs)

    cdef const uint8_t[:] typed_view_src
    mem_view_src = memoryview(src)
    typed_view_src = mem_view_src.cast('B')
    _check_comp_length('src', typed_view_src.nbytes)

    cdef blosc2_context *dctx = blosc2_create_dctx(dparams)
    if dctx == NULL:
        raise RuntimeError("Could not create decompression context")

    cdef uint8_t *dest = NULL
    cdef int32_t destsize = 0
    cdef int32_t rc
    try:
        rc = blosc2_vldecompress_block_ctx(
            dctx,
            <void*>&typed_view_src[0],
            <int32_t>typed_view_src.nbytes,
            nblock,
            &dest,
            &destsize,
        )
        _check_rc(rc, "Could not decompress the block")
        return PyBytes_FromStringAndSize(<char*>dest, destsize)
    finally:
        if dest != NULL:
            free(dest)
        blosc2_free_ctx(dctx)


# Immortal io object for the opt-in frame locking (default filesystem backend
# with blosc2_stdio_params.locking set).  The C side only reads the flag, so a
# single, module-lifetime instance can serve every locked schunk (and trivially
# satisfies the "params must outlive the schunk" contract).
cdef blosc2_stdio_params _locking_params
_locking_params.locking = True
cdef blosc2_io _locking_io
_locking_io.id = BLOSC2_IO_FILESYSTEM
_locking_io.name = "filesystem"
_locking_io.params = &_locking_params


cdef create_storage(blosc2_storage *storage, kwargs):
    contiguous = kwargs.get('contiguous', blosc2.storage_dflts['contiguous'])
    storage.contiguous = contiguous
    urlpath = kwargs.get('urlpath', blosc2.storage_dflts['urlpath'])
    if urlpath is None:
        storage.urlpath = NULL
    else:
        storage.urlpath = urlpath

    create_cparams_from_kwargs(storage.cparams, kwargs.get('cparams', {}))
    create_dparams_from_kwargs(storage.dparams, kwargs.get('dparams', {}), storage.cparams)

    cdef blosc2_io* io
    cdef blosc2_stdio_mmap* mmap_file
    mmap_mode = kwargs.get("mmap_mode")
    initial_mapping_size = kwargs.get("initial_mapping_size")
    locking = kwargs.get("locking")
    if mmap_mode is not None:
        if urlpath is None:
            raise ValueError("urlpath must be set when using mmap_mode")
        if not contiguous:
            raise ValueError("Only contiguous storage is supported for memory-mapped files")
        if locking:
            raise ValueError("locking is not supported together with mmap_mode")

        # sizeof(BLOSC2_STDIO_MMAP_DEFAULTS) yields the size of the full struct as defined in the C header
        mmap_file = <blosc2_stdio_mmap *>malloc(sizeof(BLOSC2_STDIO_MMAP_DEFAULTS))
        memcpy(mmap_file, &BLOSC2_STDIO_MMAP_DEFAULTS, sizeof(BLOSC2_STDIO_MMAP_DEFAULTS))

        # The storage for the bytes for the mmap_mode parameter need to be available even after this function
        kwargs["_mmap_mode_bytes"] = kwargs["mmap_mode"].encode("utf-8")
        mmap_file.mode = kwargs["_mmap_mode_bytes"]
        mmap_file.needs_free = True
        if initial_mapping_size is not None:
            mmap_file.initial_mapping_size = initial_mapping_size

        io = <blosc2_io *>malloc(sizeof(blosc2_io))
        io.id = BLOSC2_IO_FILESYSTEM_MMAP
        io.params = mmap_file
        storage.io = io
    elif locking:
        if urlpath is None:
            raise ValueError("urlpath must be set when using locking")
        storage.io = &_locking_io
    else:
        storage.io = NULL


cdef _repeatval_array(value, int32_t typesize):
    """`value` as an array of one item of `typesize` bytes, for repeated-value chunks."""
    array = np.array([value])
    if array.dtype.itemsize != typesize:
        if isinstance(value, int):
            dtype = np.dtype('i'+ str(typesize))
        elif isinstance(value, float):
            dtype = np.dtype('f' + str(typesize))
        else:
            raise ValueError("value size in bytes must match with typesize")
        array = np.array([value], dtype=dtype)
    return array


cdef get_chunk_repeatval(blosc2_cparams cparams, const int32_t nbytes,
                        void *dest, int32_t destsize, Py_buffer *repeatval):
    if blosc2_chunk_repeatval(cparams, nbytes, dest, destsize, repeatval.buf) < 0:
        free(dest)
        PyBuffer_Release(repeatval)
        raise RuntimeError("Problems when creating the repeated values chunk")


def _handle_locked(method):
    """Run `method` holding the handle lock of its first argument (an SChunk, NDArray or vlmeta).

    There is one such lock per C super-chunk, shared by the SChunk wrapper, the NDArray built on it
    and that array's views.  NDArray.get_slice_numpy() decompresses without the GIL, so every other
    operation that uses the super-chunk's C state (its contexts, frame, metalayers) must hold this
    lock instead of relying on the GIL.  It is reentrant because Python callbacks (prefilters,
    postfilters, UDFs) can call back into the same array.
    """
    @functools.wraps(method)
    def locked(self, *args, **kwargs):
        with self._handle_lock:
            return method(self, *args, **kwargs)
    return locked


# Every handle lock, so that a forked child can free those that other threads held at the fork
_all_handle_locks = weakref.WeakSet()


def _new_handle_lock():
    lock = RLock()
    _all_handle_locks.add(lock)
    return lock


cdef class HandleLocks:
    """Reusable context manager that holds the handle locks of `arrays` (objects without one are
    skipped), always in the same order, so that threads locking overlapping sets cannot deadlock.
    For C code that reads other arrays' super-chunks outside their methods: concat() and the
    miniexpr prefilter of lazy expressions.
    """
    cdef list locks

    def __init__(self, arrays):
        locks = {id(lock): lock for lock in (getattr(a, "_handle_lock", None) for a in arrays)
                 if lock is not None}
        self.locks = [locks[key] for key in sorted(locks)]

    def __enter__(self):
        cdef Py_ssize_t n = 0
        try:
            for lock in self.locks:
                lock.acquire()
                n += 1
        except BaseException:
            for lock in reversed(self.locks[:n]):
                lock.release()
            raise
        return self

    def __exit__(self, *exc_info):
        for lock in reversed(self.locks):
            lock.release()


# C calls running without the GIL (see _nogil_enter()), and whether new ones must keep it (> 0).
# Both only change with the GIL held.
cdef int _nogil_calls = 0
cdef int _nogil_calls_blocked = 0


cdef inline c_bool _nogil_enter(c_bool release) noexcept:
    """Whether a C call may run without the GIL: if `release` (the caller's own conditions) and no
    _wait_for_nogil_calls() caller needs such calls to stop.  If so, the call counts as running until
    the caller, holding the GIL again, calls _nogil_exit().  Every C-Blosc2 call in this module that
    releases the GIL goes through here, except opening a frame and lock(): nothing needs to wait for
    them, as they run no codec or filter from Python and use neither the global context nor (unless
    BLOSC_NTHREADS asks for it) a thread pool, and most of them can wait for another thread's frame
    lock. Typed resident and storage executors can use C worker pools and are counted too.
    Serial callbacks acquire the GIL and their Blosc2 operations count their own calls."""
    global _nogil_calls
    if release and not _nogil_calls_blocked:
        _nogil_calls += 1
        return True
    return False


cdef inline void _nogil_exit() noexcept:
    """End a call that _nogil_enter() let run without the GIL; the caller holds the GIL again."""
    global _nogil_calls
    _nogil_calls -= 1


def _wait_for_nogil_calls(timeout=None):
    """Wait until no C call runs without the GIL; return False if `timeout` (s) ran out.

    For changes to C state that such calls use (registering a Python codec or filter, exit).
    The caller increments `_nogil_calls_blocked` first, so that no new ones start meanwhile.
    """
    deadline = None if timeout is None else time.monotonic() + timeout
    while _nogil_calls:
        if deadline is not None and time.monotonic() > deadline:
            return False
        time.sleep(0.0005)  # releases the GIL, so the calls can finish
    return True


def _reset_after_fork():
    # The threads that held handle locks or ran C calls without the GIL at the fork do not exist
    # in the child, so nothing would ever release those locks there
    global _nogil_calls, _nogil_calls_blocked
    _nogil_calls = 0
    _nogil_calls_blocked = 0
    for lock in list(_all_handle_locks):
        if not lock._is_owned():
            lock._at_fork_reinit()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork)


cdef class SChunk:
    cdef blosc2_schunk *schunk
    cdef c_bool _is_view
    cdef readonly object _handle_lock
    cdef object _view_owner  # owns a view's memory: an NDArray's _ArrayOwner (see NDArray.__init__)

    def __init__(self, _schunk=None, chunksize=2 ** 24, data=None, **kwargs):
        # Replaced by the NDArray's lock when this is an NDArray's SChunk (see NDArray.__init__)
        self._handle_lock = _new_handle_lock()
        # hold on to a bytestring of urlpath for the lifetime of the instance
        # because its value is referenced via a C-pointer
        urlpath = kwargs.get("urlpath", None)
        if urlpath is not None:
            if isinstance(urlpath, pathlib.PurePath):
                urlpath = str(urlpath)
            self._urlpath = urlpath.encode() if isinstance(urlpath, str) else urlpath
            kwargs["urlpath"] = self._urlpath

        self.mode = blosc2.Storage().mode if kwargs.get("mode", None) is None else kwargs.get("mode")
        self.mmap_mode = kwargs.get("mmap_mode")
        self.initial_mapping_size = kwargs.get("initial_mapping_size")
        self.locking = bool(kwargs.get("locking", False))
        if self.locking and self.mmap_mode is not None:
            raise ValueError("locking is not supported together with mmap_mode")
        if self.mmap_mode is not None:
            self.mode = mode_from_mmap_mode(self.mmap_mode)
        if self.initial_mapping_size is not None:
            if self.mmap_mode is None:
                raise ValueError("initial_mapping_size can only be used with mmap_mode")

            if self.mmap_mode == "r":
                raise ValueError("initial_mapping_size can only be used with writing modes (r+, w+, c)")

        # `_is_view` indicates if a free should be done on this instance
        self._is_view = kwargs.get("_is_view", False)

        if _schunk is not None:
            self.schunk = <blosc2_schunk *> PyCapsule_GetPointer(_schunk, <char *> "blosc2_schunk*")
            if self.mode == "w" and urlpath is not None:
                blosc2.remove_urlpath(urlpath)
                self.schunk = blosc2_schunk_new(self.schunk.storage)
            return

        if kwargs is not None:
            if self.mode == "w":
                blosc2.remove_urlpath(urlpath)
            elif self.mode == "r":
                if urlpath is None:
                    raise ValueError("Cannot open the SChunk in reading mode (mode or mmap_mode is 'r') because you "
                                     "did not specify a urlpath pointing to an existing file on-disk")
                if not os.path.exists(urlpath):
                    raise ValueError("Cannot open the SChunk in reading mode (mode or mmap_mode is 'r') because the "
                                     f"file {urlpath} does not exist. Please use a writing mode if you want to create "
                                     "a new SChunk")

        cdef blosc2_storage storage
        # Create space for cparams and dparams in the stack
        cdef blosc2_cparams cparams
        cdef blosc2_dparams dparams
        storage.cparams = &cparams
        storage.dparams = &dparams
        if kwargs is None:
            storage = BLOSC2_STORAGE_DEFAULTS
        else:
            create_storage(&storage, kwargs)

        if self.mode == "r":
            # A lock holder in another thread must be able to resume; not counted (see _nogil_enter())
            with nogil:
                if storage.io != NULL:
                    # mmap or locking: open through the user-defined io
                    self.schunk = blosc2_schunk_open_offset_udio(storage.urlpath, 0, storage.io)
                else:
                    self.schunk = blosc2_schunk_open_offset(storage.urlpath, 0)

            if kwargs is not None:
                check_schunk_params(self.schunk, kwargs)
            if schunk_is_ndarray(self.schunk):
                raise ValueError("Cannot open an NDArray as a SChunk. Please use blosc2.open instead")
            _one_thread_for_python_callbacks(self.schunk)
        else:
            self.schunk = blosc2_schunk_new(&storage)

        if self.schunk == NULL:
            if self.mmap_mode is not None:
                free(storage.io)
            raise RuntimeError("Could not create the Schunk")

        # Add metalayers
        meta = kwargs.get("meta")
        if meta is not None:
            for (name, content) in meta.items():
                name = name.encode("utf-8") if isinstance(name, str) else name
                content = packb(content, default=encode_tuple, strict_types=True, use_bin_type=True)
                _check_rc(blosc2_meta_add(self.schunk, name, content, len(content)),
                          "Error while adding the metalayers")

        if chunksize > INT_MAX:
            raise ValueError("Maximum chunksize allowed is 2^31 - 1")
        self.schunk.chunksize = chunksize
        cdef int64_t index
        cdef Py_buffer buf
        cdef uint8_t *buf_ptr
        cdef int64_t len_chunk
        if data is not None:
            PyObject_GetBuffer(data, &buf, PyBUF_SIMPLE)
            buf_ptr = <uint8_t *> buf.buf
            len_data = buf.len
            nchunks = (len_data + chunksize - 1) // chunksize if len_data > 0 else 0
            len_chunk = chunksize
            try:
                for i in range(nchunks):
                    if i == (nchunks - 1):
                        len_chunk = len_data - i * chunksize
                    index = i * chunksize
                    rc = _store_buffer(self.schunk, _WRITE_APPEND, i, buf_ptr + index, len_chunk)
                    if rc < 0:
                        _raise_callback_error()
                        raise RuntimeError("Could not compress and append the chunk")
            finally:
                PyBuffer_Release(&buf)

    @property
    def c_schunk(self):
        return <uintptr_t> self.schunk

    @property
    def _has_prefilter(self):
        """Whether writes through this handle run a prefilter."""
        with self._handle_lock:
            return self.schunk.storage.cparams.prefilter != NULL

    @property
    def _has_postfilter(self):
        """Whether reads through this handle run a postfilter."""
        with self._handle_lock:
            return self.schunk.storage.dparams.postfilter != NULL

    @property
    def chunksize(self):
        return self.schunk.chunksize

    @property
    def blocksize(self):
        return self.schunk.blocksize

    @property
    def nchunks(self):
        return self.schunk.nchunks

    @property
    def nbytes(self):
        return self.schunk.nbytes

    @property
    def cbytes(self):
        return self.schunk.cbytes

    @property
    def typesize(self):
        return self.schunk.typesize

    @property
    def urlpath(self):
        urlpath = self.schunk.storage.urlpath
        return urlpath.decode() if urlpath != NULL else None

    @property
    def contiguous(self):
        return self.schunk.storage.contiguous

    @_handle_locked
    def get_cparams(self):
        if self.schunk.storage.cparams.compcode in blosc2.Codec._value2member_map_:
            codec = blosc2.Codec(self.schunk.storage.cparams.compcode)
        else:
            # User codec
            codec = self.schunk.storage.cparams.compcode

        filters = [0] * BLOSC2_MAX_FILTERS
        filters_meta = [0] * BLOSC2_MAX_FILTERS
        for i in range(BLOSC2_MAX_FILTERS):
            if self.schunk.filters[i] in blosc2.Filter._value2member_map_:
                filters[i] = blosc2.Filter(self.schunk.filters[i])
            else:
                # User filter
                filters[i] = self.schunk.filters[i]
            filters_meta[i] = self.schunk.filters_meta[i]

        cparams = blosc2.CParams(
            codec=codec,
            second_codec=_second_codec_by_option[self.schunk.storage.cparams.second_codec],
            codec_meta=self.schunk.storage.cparams.compcode_meta,
            clevel=self.schunk.storage.cparams.clevel,
            use_dict=bool(self.schunk.storage.cparams.use_dict),
            typesize=self.schunk.storage.cparams.typesize,
            nthreads=self.schunk.storage.cparams.nthreads,
            blocksize=self.schunk.storage.cparams.blocksize,
            splitmode=blosc2.SplitMode(self.schunk.storage.cparams.splitmode),
            tuner=blosc2.Tuner(self.schunk.storage.cparams.tuner_id),
            filters=filters,
            filters_meta=filters_meta,
        )

        return cparams

    @_handle_locked
    def update_cparams(self, new_cparams):
        cdef blosc2_cparams candidate = dereference(self.schunk.storage.cparams)
        cdef blosc2_cparams* cparams = &candidate
        cdef blosc2_context* ctx
        codec = new_cparams.codec
        cparams.compcode = codec if not isinstance(codec, blosc2.Codec) else codec.value
        cparams.second_codec = _second_codec_option(new_cparams.second_codec)
        cparams.compcode_meta = new_cparams.codec_meta
        cparams.clevel = new_cparams.clevel
        cparams.use_dict = new_cparams.use_dict
        cparams.typesize = new_cparams.typesize
        cparams.nthreads = new_cparams.nthreads
        cparams.blocksize = new_cparams.blocksize
        cparams.splitmode = new_cparams.splitmode.value
        cparams.tuner_id = new_cparams.tuner.value

        filters = new_cparams.filters
        for i, filter in enumerate(filters):
            cparams.filters[i] = filter.value if isinstance(filter, Enum) else filter
        for i in range(len(filters), BLOSC2_MAX_FILTERS):
            cparams.filters[i] = 0

        filters_meta = new_cparams.filters_meta
        cdef int8_t meta_value
        for i, meta in enumerate(filters_meta):
            # We still may want to encode negative values
            meta_value = <int8_t> meta if meta < 0 else meta
            cparams.filters_meta[i] = <uint8_t> meta_value
        for i in range(len(filters_meta), BLOSC2_MAX_FILTERS):
            cparams.filters_meta[i] = 0

        _check_cparams(cparams)

        ctx = blosc2_create_cctx(candidate)
        if ctx == NULL:
            raise RuntimeError("Could not create compression context")
        blosc2_free_ctx(self.schunk.cctx)
        self.schunk.cctx = ctx
        self.schunk.storage.cparams[0] = candidate
        self.schunk.compcode = self.schunk.storage.cparams.compcode
        self.schunk.compcode_meta = self.schunk.storage.cparams.compcode_meta
        self.schunk.clevel = self.schunk.storage.cparams.clevel
        self.schunk.splitmode = self.schunk.storage.cparams.splitmode
        self.schunk.typesize = self.schunk.storage.cparams.typesize
        self.schunk.blocksize = self.schunk.storage.cparams.blocksize
        self.schunk.filters = self.schunk.storage.cparams.filters
        self.schunk.filters_meta = self.schunk.storage.cparams.filters_meta

    @_handle_locked
    def get_dparams(self):
        return blosc2.DParams(nthreads=self.schunk.storage.dparams.nthreads)

    @_handle_locked
    def update_dparams(self, new_dparams):
        cdef blosc2_dparams* dparams = self.schunk.storage.dparams
        dparams.nthreads = new_dparams.nthreads

        _check_dparams(dparams, self.schunk.storage.cparams)

        blosc2_free_ctx(self.schunk.dctx)
        self.schunk.dctx = blosc2_create_dctx(dereference(self.schunk.storage.dparams))
        if self.schunk.dctx == NULL:
            raise RuntimeError("Could not create decompression context")

    @_handle_locked
    def append_data(self, data):
        return _store_data(self.schunk, _WRITE_APPEND, self.schunk.nchunks, data,
                           "Could not compress and append the chunk")

    @_handle_locked
    def fill_special(self, nitems, special_value, value):
        if value is None:
            return blosc2_schunk_fill_special(self.schunk, nitems, special_value, self.chunksize)

        if nitems == 0:
            return 0
        if nitems * self.typesize / self.chunksize > INT_MAX:
            raise RuntimeError("nitems is too large.  Try increasing the chunksize")
        if self.nbytes > 0 or self.cbytes > 0:
            raise RuntimeError("Filling with special values only works on empty SChunks")
        # Get a void pointer to the value
        array = _repeatval_array(value, self.typesize)
        cdef Py_buffer buf
        PyObject_GetBuffer(array, &buf, PyBUF_SIMPLE)
        # Create chunk with repeated values
        nchunks = nitems // self.chunkshape
        cdef blosc2_schunk *c_schunk = <blosc2_schunk *> self.c_schunk
        cdef blosc2_cparams *cparams = self.schunk.storage.cparams
        chunksize = BLOSC_EXTENDED_HEADER_LENGTH + self.typesize
        cdef void *chunk = malloc(chunksize)
        get_chunk_repeatval(dereference(cparams), self.chunksize, chunk, chunksize, &buf)

        for i in range(nchunks):
            if blosc2_schunk_append_chunk(self.schunk, <uint8_t *>chunk, True) < 0:
                free(chunk)
                PyBuffer_Release(&buf)
                raise RuntimeError("Error while appending the chunk")
        # Create and append last chunk if it is smaller than chunkshape
        remainder = nitems % self.chunkshape
        rc = 0
        if remainder != 0:
            get_chunk_repeatval(dereference(cparams), remainder * self.typesize, chunk, chunksize, &buf)
            rc = blosc2_schunk_append_chunk(self.schunk, <uint8_t *>chunk, True)
        free(chunk)
        PyBuffer_Release(&buf)
        if rc < 0:
            raise RuntimeError("Error while appending the chunk")

        return self.nchunks

    @_handle_locked
    def _special_chunk(self, int32_t nbytes, int special_value, value=None):
        """Return a special chunk of `nbytes` bytes (`special_value` is a SpecialValue value; VALUE
        repeats `value`, as in fill_special()).  It is made with the cparams of this super-chunk,
        so that its header has the same block size as the other chunks: b2nd reads blocks
        selectively and checks the number of blocks per chunk."""
        cdef blosc2_cparams *cparams = self.schunk.storage.cparams
        cdef int32_t destsize = BLOSC_EXTENDED_HEADER_LENGTH + cparams.typesize
        cdef uint8_t *dest = <uint8_t *> malloc(destsize)
        cdef Py_buffer buf
        cdef int rc
        try:
            if special_value == BLOSC2_SPECIAL_ZERO:
                rc = blosc2_chunk_zeros(cparams[0], nbytes, dest, destsize)
            elif special_value == BLOSC2_SPECIAL_NAN:
                rc = blosc2_chunk_nans(cparams[0], nbytes, dest, destsize)
            elif special_value == BLOSC2_SPECIAL_UNINIT:
                rc = blosc2_chunk_uninit(cparams[0], nbytes, dest, destsize)
            elif special_value == BLOSC2_SPECIAL_VALUE:
                array = _repeatval_array(value, self.typesize)
                PyObject_GetBuffer(array, &buf, PyBUF_SIMPLE)
                rc = blosc2_chunk_repeatval(cparams[0], nbytes, dest, destsize, buf.buf)
                PyBuffer_Release(&buf)
            else:
                raise ValueError(f"Not a special value: {special_value}")
            if rc < 0:
                raise RuntimeError("Could not create the special chunk")
            return PyBytes_FromStringAndSize(<char *> dest, rc)
        finally:
            free(dest)

    @_handle_locked
    def decompress_chunk(self, nchunk, dst=None):
        cdef uint8_t *chunk
        cdef c_bool needs_free
        cdef int32_t nbytes
        cdef int32_t cbytes
        cdef int32_t blocksize
        cdef Py_buffer buf
        # Registration can happen after this container was opened.  Recheck before using its contexts.
        _one_thread_for_python_callbacks(self.schunk)
        if dst is not None:
            PyObject_GetBuffer(dst, &buf, PyBUF_SIMPLE | PyBUF_WRITABLE)
            if buf.len == 0:
                PyBuffer_Release(&buf)
                raise ValueError("The dst length must be greater than 0")
            size = blosc2_schunk_decompress_chunk(self.schunk, nchunk, buf.buf, <int32_t>buf.len)
            PyBuffer_Release(&buf)
        else:
            # Only the header is needed: a lazy chunk does not read the whole chunk from a frame twice
            rc = blosc2_schunk_get_lazychunk(self.schunk, nchunk, &chunk, &needs_free)
            if rc < 0:
                raise RuntimeError("Error while getting the chunk")
            blosc2_cbuffer_sizes(chunk, &nbytes, &cbytes, &blocksize)
            if needs_free:
                free(chunk)
            dst = PyBytes_FromStringAndSize(NULL, nbytes)
            if dst is None:
                raise RuntimeError("Could not get a bytes object")
            size = blosc2_schunk_decompress_chunk(self.schunk, nchunk, <void*><char *>dst, nbytes)
            if size >= 0:
                return dst

        if size < 0:
            _raise_callback_error()
            raise RuntimeError(f"Error while decompressing the specified chunk, error code: {size}")

    @_handle_locked
    def get_chunk(self, nchunk):
        cdef uint8_t *chunk
        cdef c_bool needs_free
        cbytes = blosc2_schunk_get_chunk(self.schunk, nchunk, &chunk, &needs_free)
        if cbytes < 0:
           raise RuntimeError("Error while getting the chunk")
        ret_chunk = PyBytes_FromStringAndSize(<char*>chunk, cbytes)
        if needs_free:
            free(chunk)
        return ret_chunk

    @_handle_locked
    def get_chunk_range(self, nchunk):
        """Where chunk `nchunk` is in the file of a super-chunk stored as a contiguous frame on disk.

        Returns
        -------
        out: tuple of two ints
            The position of the chunk's first byte in the file and its size there: the distance to the next
            chunk, which is the compressed size for chunks written in order and otherwise at most the largest
            possible chunk size.  The size is 0 for chunks stored as special values (zeros, NaNs,
            uninitialized), which have no bytes in the file.  No chunk is read to find this: it comes from
            the frame header and the chunk index, which opening the frame has read already.

        Raises
        ------
        RuntimeError
            If the super-chunk is not a contiguous frame on disk, or `nchunk` is out of range.
        """
        cdef int64_t offset
        cdef int64_t nbytes
        rc = blosc2_schunk_get_chunk_range(self.schunk, nchunk, &offset, &nbytes)
        if rc < 0:
            raise RuntimeError(f"Could not get the file range of chunk {nchunk}")
        return offset, nbytes

    @_handle_locked
    def get_lazychunk(self, nchunk):
        cdef uint8_t *chunk
        cdef c_bool needs_free
        cbytes = blosc2_schunk_get_lazychunk(self.schunk, nchunk, &chunk, &needs_free)
        if cbytes < 0:
           raise RuntimeError("Error while getting the lazychunk")
        if chunk == NULL:
            raise RuntimeError(f"Chunk {nchunk} holds no data")
        # Two kinds of chunk carry something past the header that the caller needs:
        # a lazy one (0x08), whose bstarts and trailer say where its blocks are on
        # disk, and a special one (0x70), whose repeated value follows the header.
        # Anything else is a whole chunk sitting in memory, and copying it here
        # would defeat the point of asking for a lazy one: cap it at the header.
        # Testing only 0x70, as this did for a while, capped every lazy chunk of a
        # file-backed frame down to its header and threw the block offsets away.
        cdef uint8_t blosc2_flags = chunk[BLOSC2_MAX_OVERHEAD - 1]
        if not (blosc2_flags & (0x08 | 0x70)):
            cbytes = MAX_OVERHEAD
        ret_chunk = PyBytes_FromStringAndSize(<char*>chunk, cbytes)
        if needs_free:
            free(chunk)
        return ret_chunk

    @_handle_locked
    def get_vlblock(self, nchunk, nblock):
        cdef uint8_t *block
        cdef int32_t destsize
        cbytes = blosc2_schunk_get_vlblock(self.schunk, nchunk, nblock, &block, &destsize)
        _check_rc(cbytes, "Error while getting the vlblock")
        ret_block = PyBytes_FromStringAndSize(<char*>block, destsize)
        free(block)
        return ret_block

    @_handle_locked
    def delete_chunk(self, nchunk):
        rc = blosc2_schunk_delete_chunk(self.schunk, nchunk)
        if rc < 0:
            raise RuntimeError("Could not delete the desired chunk")
        return rc

    @_handle_locked
    def append_chunk(self, chunk):
        cdef const uint8_t[:] typed_view_chunk
        mem_view_chunk = memoryview(chunk)
        typed_view_chunk = mem_view_chunk.cast('B')
        _check_comp_length('chunk', len(typed_view_chunk))
        rc = blosc2_schunk_append_chunk(self.schunk, &typed_view_chunk[0], True)
        if rc < 0:
            raise RuntimeError("Could not append the desired chunk")
        return rc

    @_handle_locked
    def insert_chunk(self, nchunk, chunk):
        cdef const uint8_t[:] typed_view_chunk
        mem_view_chunk = memoryview(chunk)
        typed_view_chunk = mem_view_chunk.cast('B')
        _check_comp_length('chunk', len(typed_view_chunk))
        rc = blosc2_schunk_insert_chunk(self.schunk, nchunk, &typed_view_chunk[0], True)
        if rc < 0:
            raise RuntimeError("Could not insert the desired chunk")
        return rc

    @_handle_locked
    def insert_data(self, int64_t nchunk, data, copy=False):
        return _store_data(self.schunk, _WRITE_INSERT, nchunk, data,
                           "Could not compress and insert the chunk")

    @_handle_locked
    def update_chunk(self, nchunk, chunk):
        cdef const uint8_t[:] typed_view_chunk
        mem_view_chunk = memoryview(chunk)
        typed_view_chunk = mem_view_chunk.cast('B')
        _check_comp_length('chunk', len(typed_view_chunk))
        rc = blosc2_schunk_update_chunk(self.schunk, nchunk, &typed_view_chunk[0], True)
        if rc < 0:
            raise RuntimeError("Could not update the desired chunk")
        return rc

    @_handle_locked
    def reorder_offsets(self, order):
        cdef np.ndarray[np.int64_t, ndim=1] offsets_order = np.ascontiguousarray(order, dtype=np.int64)
        rc = blosc2_schunk_reorder_offsets(self.schunk, <int64_t*> offsets_order.data)
        if rc < 0:
            raise RuntimeError("Could not reorder the chunk offsets")
        return None

    @_handle_locked
    def update_data(self, int64_t nchunk, data, copy=False):
        return _store_data(self.schunk, _WRITE_UPDATE, nchunk, data,
                           "Could not compress and update the chunk")

    @_handle_locked
    def get_slice(self, start=0, stop=None, out=None):
        _one_thread_for_python_callbacks(self.schunk)
        cdef int64_t nitems = self.schunk.nbytes // self.schunk.typesize
        start, stop, _ = slice(start, stop, 1).indices(nitems)
        if start >= stop:
            return b''

        cdef Py_ssize_t nbytes = (stop - start) * self.schunk.typesize
        cdef Py_buffer buf
        if out is not None:
            PyObject_GetBuffer(out, &buf, PyBUF_SIMPLE)
            if buf.len < nbytes:
                PyBuffer_Release(&buf)
                raise ValueError("Not enough space for writing the slice in out")
            rc = blosc2_schunk_get_slice_buffer(self.schunk, start, stop, buf.buf)
            PyBuffer_Release(&buf)
        else:
            out = PyBytes_FromStringAndSize(NULL, nbytes)
            if out is None:
                raise RuntimeError("Could not get a bytes object")
            rc = blosc2_schunk_get_slice_buffer(self.schunk, start, stop, <void*><char *> out)
            if rc >= 0:
                return out
        _check_rc(rc, "Error while getting the slice")

    @_handle_locked
    def set_slice(self, value, start=0, stop=None):
        cdef int64_t nitems = self.schunk.nbytes // self.schunk.typesize
        start, stop = self._massage_key(start, stop, nitems)
        if start > nitems:
            raise ValueError("`start` cannot be greater than the SChunk nitems")

        cdef int64_t nbytes = (stop - start) * self.schunk.typesize

        cdef Py_buffer buf
        PyObject_GetBuffer(value, &buf, PyBUF_SIMPLE)
        cdef uint8_t *buf_ptr = <uint8_t *> buf.buf
        cdef int64_t buf_pos = 0
        cdef int64_t nbytes_copy = min(nbytes, buf.len - buf_pos)
        cdef int64_t data_start
        cdef uint8_t *data
        cdef int32_t chunk_nbytes
        cdef int32_t chunksize
        cdef int64_t rc
        try:
            if buf.len < nbytes:
                raise ValueError("Not enough data for writing the slice")

            if stop > nitems:
                # Increase SChunk's size
                if start < nitems:
                    rc = blosc2_schunk_set_slice_buffer(self.schunk, start, nitems, buf.buf)
                    if rc < 0:
                        _raise_callback_error()
                        raise RuntimeError("Error while setting the slice")
                    buf_pos = (nitems - start) * self.schunk.typesize
                if self.schunk.nbytes % self.schunk.chunksize != 0:
                    # Update last chunk before appending any other
                    if stop * self.schunk.typesize >= self.schunk.chunksize * self.schunk.nchunks:
                        chunk_nbytes = self.schunk.chunksize
                        nbytes_copy = min(nbytes_copy, self.schunk.chunksize * self.schunk.nchunks - nitems * self.schunk.typesize)
                    else:
                        chunk_nbytes = (stop * self.schunk.typesize) % self.schunk.chunksize
                    data  = <uint8_t *> malloc(chunk_nbytes)
                    rc = blosc2_schunk_decompress_chunk(self.schunk, self.schunk.nchunks - 1, data, chunk_nbytes)
                    if rc < 0:
                        free(data)
                        _raise_callback_error()
                        raise RuntimeError("Error while decompressing the chunk")
                    data_start = self.schunk.nbytes - (self.schunk.nchunks - 1) * self.schunk.chunksize
                    memcpy(data + data_start, buf_ptr + buf_pos, nbytes_copy)
                    try:
                        rc = _store_buffer(self.schunk, _WRITE_UPDATE, self.schunk.nchunks - 1, data, chunk_nbytes)
                    finally:
                        free(data)
                    if rc < 0:
                        _raise_callback_error()
                        raise RuntimeError("Error while compressing and updating the chunk")
                    buf_pos += nbytes_copy
                # Append data if needed
                if buf_pos < buf.len:
                    nappends = int(stop * self.schunk.typesize / self.schunk.chunksize - self.schunk.nchunks)
                    if (stop * self.schunk.typesize) % self.schunk.chunksize != 0:
                        nappends += 1
                    for i in range(nappends):
                        if (self.schunk.nchunks + 1) * self.schunk.chunksize <= stop * self.schunk.typesize:
                            chunksize = self.schunk.chunksize
                        else:
                            chunksize = (stop * self.schunk.typesize) % self.schunk.chunksize
                        rc = _store_buffer(self.schunk, _WRITE_APPEND, self.schunk.nchunks, buf_ptr + buf_pos,
                                           chunksize)
                        if rc < 0:
                            _raise_callback_error()
                            raise RuntimeError("Error while compressing and appending the chunk")
                        buf_pos += chunksize
            else:
                rc = blosc2_schunk_set_slice_buffer(self.schunk, start, stop, buf.buf)
        finally:
            PyBuffer_Release(&buf)
        _check_rc(rc, "Error while setting the slice")

    @_handle_locked
    def to_cframe(self):
        return schunk_to_cframe(self.schunk, _can_serialize_without_gil(self.schunk))

    @_handle_locked
    def _avoid_cframe_free(self, avoid_cframe_free):
        blosc2_schunk_avoid_cframe_free(self.schunk, avoid_cframe_free)

    @_handle_locked
    def lock(self):
        """Take the exclusive frame lock and hold it across several operations.

        A no-op when file locking is not enabled on this handle.  Use the
        `holding_lock()` context manager instead of calling this directly.
        """
        cdef int rc
        with nogil:  # may block waiting for other processes; not counted (see _nogil_enter())
            rc = blosc2_schunk_lock(self.schunk)
        if rc < 0:
            raise RuntimeError("Could not lock the super-chunk frame")

    @_handle_locked
    def unlock(self):
        """Release the frame lock taken with `lock()`."""
        cdef int rc = blosc2_schunk_unlock(self.schunk)
        if rc < 0:
            raise RuntimeError("Could not unlock the super-chunk frame")

    @property
    def _locks_frame(self):
        """Whether operations take the cross-process frame lock: on disk with the default I/O, and
        `locking` or the BLOSC_LOCKING environment variable set (what C-Blosc2 checks when it
        opens the frame)."""
        cdef blosc2_storage *storage = self.schunk.storage
        if storage.urlpath == NULL or storage.io == NULL or storage.io.id != BLOSC2_IO_FILESYSTEM:
            return False
        if storage.io.params != NULL and (<blosc2_stdio_params *> storage.io.params).locking:
            return True
        return os.environ.get("BLOSC_LOCKING", "") not in ("", "0")

    @_handle_locked
    def refresh(self):
        cdef int rc = blosc2_schunk_refresh(self.schunk)
        _check_rc(rc, "Error while refreshing the schunk")
        return rc == 1

    @property
    def change_tick(self):
        """Counter bumped whenever the (vl)metalayers change, locally or via a
        re-sync after a mutation made through another handle."""
        return self.schunk.change_tick

    def _massage_key(self, start, stop, nitems):
        if stop is None:
            stop = nitems
        elif stop < 0:
            stop += nitems
        if start is None:
            start = 0
        elif start < 0:
            start += nitems
        if stop - start <= 0:
            raise ValueError("`stop` mut be greater than `start`")

        return start, stop

    @_handle_locked
    def _set_postfilter(self, func, dtype_input, dtype_output=None):
        # Get user data
        func_id = func.__name__
        blosc2.postfilter_funcs[func_id] = func
        func_id = func_id.encode("utf-8") if isinstance(func_id, str) else func_id

        dtype_output = dtype_input if dtype_output is None else dtype_output
        dtype_input = np.dtype(dtype_input)
        dtype_output = np.dtype(dtype_output)
        if dtype_output.itemsize != dtype_input.itemsize:
            del blosc2.postfilter_funcs[func_id]
            raise ValueError("`dtype_input` and `dtype_output` must have the same size")

        # Set postfilter
        cdef blosc2_dparams* dparams = self.schunk.storage.dparams
        dparams.postfilter = <blosc2_postfilter_fn> general_postfilter
        # Fill postparams
        cdef blosc2_postfilter_params* postparams = <blosc2_postfilter_params *> malloc(sizeof(blosc2_postfilter_params))
        cdef user_filters_udata* postf_udata = <user_filters_udata * > malloc(sizeof(user_filters_udata))
        postf_udata.py_func = <char * > malloc(strlen(func_id) + 1)
        strcpy(postf_udata.py_func, func_id)
        postf_udata.input_cdtype = dtype_input.num
        postf_udata.output_cdtype = dtype_output.num
        postf_udata.chunkshape = self.schunk.chunksize // self.schunk.typesize
        postf_udata.itemsize = dtype_input.itemsize

        postparams.user_data = postf_udata
        dparams.postparams = postparams
        _check_dparams(dparams, self.schunk.storage.cparams)

        blosc2_free_ctx(self.schunk.dctx)
        self.schunk.dctx = blosc2_create_dctx(dereference(dparams))
        if self.schunk.dctx == NULL:
            raise RuntimeError("Could not create decompression context")

    @_handle_locked
    def remove_postfilter(self, func_name, _new_ctx=True):
        self._remove_postfilter(func_name, _new_ctx)

    cdef _remove_postfilter(self, func_name, _new_ctx):
        if func_name is not None:
            del blosc2.postfilter_funcs[func_name]

        cdef user_filters_udata* udata = <user_filters_udata * > self.schunk.storage.dparams.postparams.user_data
        free(udata.py_func)
        free(self.schunk.storage.dparams.postparams.user_data)
        free(self.schunk.storage.dparams.postparams)
        self.schunk.storage.dparams.postparams = NULL
        self.schunk.storage.dparams.postfilter = NULL

        blosc2_free_ctx(self.schunk.dctx)
        if _new_ctx:
            self.schunk.dctx = blosc2_create_dctx(dereference(self.schunk.storage.dparams))
            if self.schunk.dctx == NULL:
                raise RuntimeError("Could not create decompression context")
        else:
            # Avoid creating new dctx when calling this from the __dealloc__
            self.schunk.dctx = NULL

    @_handle_locked
    def _set_filler(self, func, inputs_id, dtype_output):
        if self.schunk.storage.cparams.nthreads > 1:
            raise AttributeError("compress `nthreads` must be 1 when assigning a prefilter")

        func_id = func.__name__
        blosc2.prefilter_funcs[func_id] = func
        func_id = func_id.encode("utf-8") if isinstance(func_id, str) else func_id

        # Set prefilter
        cdef blosc2_cparams* cparams = self.schunk.storage.cparams
        cparams.prefilter = <blosc2_prefilter_fn> general_filler

        cdef blosc2_prefilter_params* preparams = <blosc2_prefilter_params *> calloc(1, sizeof(blosc2_prefilter_params))
        cdef filler_udata* fill_udata = <filler_udata *> malloc(sizeof(filler_udata))
        fill_udata.py_func = <char *> malloc(strlen(func_id) + 1)
        strcpy(fill_udata.py_func, func_id)
        fill_udata.inputs_id = inputs_id
        fill_udata.output_cdtype = np.dtype(dtype_output).num
        fill_udata.chunkshape = self.schunk.chunksize // self.schunk.typesize
        fill_udata.itemsize = np.dtype(dtype_output).itemsize

        preparams.user_data = fill_udata
        cparams.preparams = preparams
        _check_cparams(cparams)

        blosc2_free_ctx(self.schunk.cctx)
        self.schunk.cctx = blosc2_create_cctx(dereference(cparams))
        if self.schunk.cctx == NULL:
            raise RuntimeError("Could not create compression context")

    @_handle_locked
    def _set_prefilter(self, func, dtype_input, dtype_output=None):
        if self.schunk.storage.cparams.nthreads > 1:
            raise AttributeError("compress `nthreads` must be 1 when assigning a prefilter")
        func_id = func.__name__
        blosc2.prefilter_funcs[func_id] = func
        func_id = func_id.encode("utf-8") if isinstance(func_id, str) else func_id

        dtype_output = dtype_input if dtype_output is None else dtype_output
        dtype_input = np.dtype(dtype_input)
        dtype_output = np.dtype(dtype_output)
        if dtype_output.itemsize != dtype_input.itemsize:
            del blosc2.prefilter_funcs[func_id]
            raise ValueError("`dtype_input` and `dtype_output` must have the same size")

        cdef blosc2_cparams* cparams = self.schunk.storage.cparams
        cparams.prefilter = <blosc2_prefilter_fn> general_prefilter
        cdef blosc2_prefilter_params* preparams = <blosc2_prefilter_params *> calloc(1, sizeof(blosc2_prefilter_params))
        cdef user_filters_udata* pref_udata = <user_filters_udata*> malloc(sizeof(user_filters_udata))
        pref_udata.py_func = <char *> malloc(strlen(func_id) + 1)
        strcpy(pref_udata.py_func, func_id)
        pref_udata.input_cdtype = dtype_input.num
        pref_udata.output_cdtype = dtype_output.num
        pref_udata.chunkshape = self.schunk.chunksize // self.schunk.typesize
        pref_udata.itemsize = dtype_input.itemsize

        preparams.user_data = pref_udata
        cparams.preparams = preparams
        _check_cparams(cparams)

        if self.schunk.cctx != NULL:
            # Freeing NULL context can lead to segmentation fault
            blosc2_free_ctx(self.schunk.cctx)
        self.schunk.cctx = blosc2_create_cctx(dereference(cparams))
        if self.schunk.cctx == NULL:
            raise RuntimeError("Could not create compression context")

    @_handle_locked
    def remove_prefilter(self, func_name, _new_ctx=True):
        self._remove_prefilter(func_name, _new_ctx)

    cdef _remove_prefilter(self, func_name, _new_ctx):
        cdef user_filters_udata* udata
        if func_name is not None and func_name in blosc2.prefilter_funcs:
            del blosc2.prefilter_funcs[func_name]

        if self.schunk.storage.cparams.prefilter != NULL:
            # From Python the preparams->udata with always have the field py_func
            if self.schunk.storage.cparams.preparams != NULL:
                udata = <user_filters_udata*>self.schunk.storage.cparams.preparams.user_data
                if udata != NULL:
                    if udata.py_func != NULL:
                        free(udata.py_func)
                    free(udata)

        if self.schunk.storage.cparams.preparams != NULL:
            free(self.schunk.storage.cparams.preparams)
        self.schunk.storage.cparams.preparams = NULL
        self.schunk.storage.cparams.prefilter = NULL

        if self.schunk.cctx != NULL:
            # Freeing NULL context can lead to segmentation fault
            blosc2_free_ctx(self.schunk.cctx)
        if _new_ctx:
            self.schunk.cctx = blosc2_create_cctx(dereference(self.schunk.storage.cparams))
            if self.schunk.cctx == NULL:
                raise RuntimeError("Could not create compression context")
        else:
            # Avoid creating new cctx when calling this from the __dealloc__
            self.schunk.cctx = NULL

    def __dealloc__(self):
        cdef blosc2_schunk *schunk_ptr
        if self.schunk != NULL and not self._is_view:
            # Free prefilters and postfilters params
            if self.schunk.storage.cparams.prefilter != NULL:
                self._remove_prefilter(None, False)
            if self.schunk.storage.dparams.postfilter != NULL:
                self._remove_postfilter(None, False)

            # Free the C-Blosc2 super-chunk with the GIL held so threadpool
            # teardown cannot race with active miniexpr workers.
            schunk_ptr = self.schunk
            self.schunk = NULL
            blosc2_schunk_free(schunk_ptr)


# The arrays that general_postfilter, general_filler and general_prefilter hand to Python have
# size // typesize items of the callback's dtype, so they only fit buffers whose typesize is the
# dtype's itemsize.  Other buffers (C-Blosc2 before Blosc/c-blosc2#857 passes vlmetalayer content
# to the postfilter, and a chunk can have another typesize than its SChunk) get a ValueError, raised
# before anything is written and re-raised by the caller after the C call (_raise_callback_error()).

# postfilter
cdef int general_postfilter(blosc2_postfilter_params *params) with gil:
    cdef user_filters_udata *udata = <user_filters_udata *> params.user_data
    if params.typesize != udata.itemsize:
        raise ValueError(f"postfilter: data typesize {params.typesize} does not match "
                         f"dtype itemsize {udata.itemsize}")
    cdef int nd = 1
    cdef np.npy_intp dims = params.size // params.typesize
    input = np.PyArray_SimpleNewFromData(nd, &dims, udata.input_cdtype, <void*>params.input)
    output = np.PyArray_SimpleNewFromData(nd, &dims, udata.output_cdtype, <void*>params.output)
    offset = params.nchunk * udata.chunkshape + params.offset // params.typesize
    func_id = udata.py_func.decode("utf-8")
    blosc2.postfilter_funcs[func_id](input, output, offset)
    return 0


# filler
cdef int general_filler(blosc2_prefilter_params *params):
    cdef filler_udata *udata = <filler_udata *> params.user_data
    if params.output_typesize != udata.itemsize:
        raise ValueError(f"filler: data typesize {params.output_typesize} does not match "
                         f"dtype itemsize {udata.itemsize}")
    cdef int nd = 1
    cdef np.npy_intp dims = params.output_size // params.output_typesize

    inputs_tuple = _ctypes.PyObj_FromPtr(udata.inputs_id)

    output = np.PyArray_SimpleNewFromData(nd, &dims, udata.output_cdtype, <void*>params.output)
    offset = params.nchunk * udata.chunkshape + params.output_offset // params.output_typesize

    inputs = []
    for obj, dtype in inputs_tuple:
        if isinstance(obj, blosc2.SChunk):
            out = np.empty(dims, dtype=dtype)
            obj.get_slice(start=offset, stop=offset + dims, out=out)
            inputs.append(out)
        elif isinstance(obj, np.ndarray):
            inputs.append(obj[offset : offset + dims])
        elif isinstance(obj, (int, float, bool, complex)):
            inputs.append(np.full(dims, obj, dtype=dtype))
        else:
            raise ValueError("Unsupported operand")

    func_id = udata.py_func.decode("utf-8")
    blosc2.prefilter_funcs[func_id](tuple(inputs), output, offset)

    return 0


cdef inline c_bool _reads_need_python(blosc2_schunk *sc) noexcept:
    """Check the array configuration before admitting reads on native workers."""
    return _python_codec_ids[sc.storage.cparams.compcode] or _uses_python_filter(sc.storage.cparams)

def reads_need_python(NDArray array):
    """_reads_need_python() for the routing gates in Python (matmul, native graphs)."""
    return _reads_need_python(array.array.sc)


cdef extern from "b2nd_matmul.h":
    enum:
        B2ND_MATMUL_MAX_DIM
    ctypedef struct b2nd_matmul_view:
        b2nd_array_t *array
        void *data
        size_t nbytes, offset
        int32_t typesize
        int8_t ndim
        int64_t shape[B2ND_MATMUL_MAX_DIM]
        int64_t strides[B2ND_MATMUL_MAX_DIM]
    ctypedef struct b2nd_matmul_options:
        size_t max_scratch_bytes
        int16_t nthreads
    ctypedef struct b2nd_matmul_report:
        size_t tasks, workers, kernel_calls, decodes, decoded_bytes
        size_t scratch_bytes, cache_bytes, gathered_bytes
        int backend
        c_bool gemv
    ctypedef struct b2nd_matmul_view_report:
        b2nd_matmul_report execution
        int blas_threads
        c_bool isolated_blas
    ctypedef int (*b2nd_gather_fn)(void *, const size_t *, size_t, void *, size_t) noexcept nogil
    ctypedef struct b2nd_contract_spec:
        char kind[3]
        c_bool swap[2]
        c_bool conjugate
        int naxes
        const int *axes[2]
        b2nd_gather_fn read[2]
    int b2nd_contract(const b2nd_matmul_view *, const b2nd_matmul_view *, const b2nd_matmul_view *,
                      const b2nd_contract_spec *, const b2nd_matmul_options *, b2nd_matmul_view_report *) nogil
    int b2nd_matmul_float_views(const b2nd_matmul_view *, const b2nd_matmul_view *,
                               const b2nd_matmul_view *, const b2nd_matmul_options *,
                               b2nd_matmul_view_report *) nogil


cdef extern from *:
    """
    #include "b2nd_matmul.h"
    static int py_bf16_product(const b2nd_matmul_view *a, const b2nd_matmul_view *x,
        const b2nd_matmul_view *y, const b2nd_matmul_options *options, int mode, int naxes, const int *la, const int *ra,
        b2nd_matmul_view_report *execution, size_t *counts) {
      b2nd_bf16_report r = {0};
      int rc = naxes >= 0 ? b2nd_tensordot_bf16(a, x, naxes, la, ra, y, options, &r) :
          b2nd_matmul_bf16_views(a, x, y, options, (b2nd_bf16_mode)mode, &r);
      *execution = r.matmul;
      counts[0] = r.fused_blocks;
      counts[1] = r.raw_blocks;
      counts[2] = r.buffered_blocks;
      counts[3] = r.special_blocks;
      counts[4] = r.encoded_bytes;
      return rc;
    }
    """
    int b2nd_has_bfdot() noexcept nogil
    int py_bf16_product(const b2nd_matmul_view *, const b2nd_matmul_view *, const b2nd_matmul_view *,
                     const b2nd_matmul_options *, int, int, const int *, const int *,
                     b2nd_matmul_view_report *, size_t *) noexcept nogil


cdef int _view_read(void *context, const size_t *indices, size_t count,
                        void *dst, size_t capacity) noexcept nogil:
    return _typed_source_read_cb(context, indices, count, dst, capacity, NULL)


cdef extern from "b2nd_exec.h":
    int b2nd_store_view(const b2nd_view_t *, b2nd_array_t *, b2nd_gather_fn,
                        c_bool, b2nd_array_t *, size_t, size_t *, unsigned *) noexcept nogil
    int b2nd_cast_view(const b2nd_view_t *, b2nd_exec_dtype_t, size_t,
                       void *, size_t, unsigned *) noexcept nogil


def _cast_view(source, dtype, result=None):
    cdef b2nd_view_t src, dst
    cdef b2nd_array_t *array = NULL
    cdef unsigned flags = 0
    cdef int rc
    roots = []
    if type(source) is not np.ndarray or not np.dtype(dtype).isnative:
        raise ValueError("Invalid resident cast")
    if result is None:
        result = np.empty(source.shape, dtype=dtype)
    elif (type(result) is not np.ndarray or result.shape != source.shape or result.dtype != dtype
          or not result.flags.c_contiguous or not result.flags.writeable or np.may_share_memory(source, result)):
        raise ValueError("Invalid cast output")
    _bind_source_view(source, None, False, roots, &array, &src)
    _bind_source_view(result, None, False, roots, &array, &dst)
    with nogil:
        rc = b2nd_cast_view(&src, dst.dtype, dst.itemsize, <void *>dst.base, dst.capacity, &flags)
    _check_rc(rc, "Could not cast array")
    if flags:
        from .native_graph import translate_statistical_fp_flags
        translate_statistical_fp_flags(flags, "cast")
    return result, flags


def _store_view(source, NDArray out, *, axes=None, diagonal=None, reshape=None):
    """Bind the requested layout. The C writer owns all reads and chunk writes."""
    from math import prod
    cdef b2nd_view_t view
    cdef b2nd_array_t *array = NULL
    cdef b2nd_gather_fn read = NULL
    cdef _TypedSourceState state = None
    cdef size_t decodes
    cdef int d, rc
    cdef c_bool flat = reshape is not None and not reshape
    cdef size_t cache_bytes = 64 << 20
    cdef unsigned flags = 0
    cdef bint raw = source.dtype == out.dtype
    op = source.src if type(source) is blosc2.SimpleProxy else source
    if isinstance(op, np.ndarray):
        op = np.asarray(op)
    owner = op.ndarr if type(op) is blosc2.NDField else op
    if source.dtype.hasobject or out.dtype.hasobject or source.ndim > B2ND_MAX_DIM:
        raise ValueError("Incompatible source for a stored view")
    roots = []
    with HandleLocks((owner, out) if isinstance(owner, NDArray) else (out,)):
        if isinstance(owner, (np.ndarray, NDArray)):
            try:
                _bind_source_view(op, None, raw, roots, &array, &view)
            except ValueError as exc:
                if str(exc) != "Typed buffer allocation extent is unknown":
                    raise
                op = None
        else:
            op = None
        if op is None:
            from .storage_readers import StorageReader
            state = _TypedSourceState(StorageReader(source, source.shape), source.dtype)
            read = _view_read
            memset(&view, 0, sizeof(view))
            view.base = <void *>state
            _bind_view_dtype(source.dtype, raw, &view)
            stride = source.dtype.itemsize
            for d in reversed(range(source.ndim)):
                view.strides[d] = stride
                stride *= source.shape[d]
            view.capacity = stride
        shape = out.shape
        strides = tuple(view.strides[d] for d in range(source.ndim))
        if axes is not None:
            strides = tuple(strides[i] for i in axes)
        elif diagonal is not None:
            row, col = strides[source.ndim-2], strides[source.ndim-1]
            if shape[len(shape)-1]:
                view.offset = int(view.offset) + max(0, -diagonal) * row + max(0, diagonal) * col
            strides = (*strides[:source.ndim-2], row + col)
        elif reshape is not None:
            if source.ndim != 1 or prod(shape) != source.shape[0]:
                raise ValueError("Invalid reshape source")
            strides = tuple(strides[0] * prod(shape[d+1:]) for d in range(len(shape)))
        else:
            if np.broadcast_shapes(source.shape, shape) != shape:
                raise ValueError("Invalid broadcast shape")
            strides = (0,) * (len(shape) - source.ndim) + tuple(
                0 if size == 1 else stride for size, stride in zip(source.shape, strides))
        if len(shape) != len(strides) or len(shape) > B2ND_MAX_DIM:
            raise ValueError("Invalid target rank")
        view.ndim = len(shape)
        for d in range(len(shape)):
            view.shape[d], view.strides[d] = shape[d], strides[d]
        if array != NULL and array.sc.chunksize > <int64_t>cache_bytes:
            cache_bytes = array.sc.chunksize
        if _nogil_enter(read == NULL and _can_release_gil(out.array.sc)
                        and (array == NULL or _can_release_gil(array.sc))):
            with nogil:
                rc = b2nd_store_view(&view, array, read, flat, out.array, cache_bytes, &decodes, &flags)
            _nogil_exit()
        else:
            rc = b2nd_store_view(&view, array, read, flat, out.array, cache_bytes, &decodes, &flags)
        if state is not None and state.error is not None:
            raise state.error
        _check_rc(rc, "Could not store array view")
        if flags:
            from .native_graph import translate_statistical_fp_flags
            translate_statistical_fp_flags(flags, "cast")
        out._native_execution_report = {"route": "native-view" if raw else "native-cast",
                                        "source_chunk_decodes": decodes, "cast_flags": flags}
    return out


cdef object matmul_view_binding(object op, b2nd_matmul_view *view, object axes=None, object reader=None):
    cdef NDArray array
    cdef np.ndarray resident
    cdef b2_exec_view bound
    cdef int d
    cdef object owner = op
    memset(view, 0, sizeof(b2nd_matmul_view))
    if isinstance(op, NDArray) or reader is not None:
        shape = tuple(op.shape)
        if reader is not None:
            from math import prod
            view.data = <void *>reader
            view.nbytes = prod(shape) * op.dtype.itemsize
            owner = reader
        else:
            array = op
            view.array = array.array
        strides = [op.dtype.itemsize] * len(shape)
        for d in range(len(shape)-2, -1, -1):
            strides[d] = strides[d+1] * shape[d+1]
    else:
        resident = op
        owner = typed_view_binding(resident, &bound)
        view.data = <void *>bound.base
        view.nbytes = bound.capacity
        view.offset = bound.offset
        shape = tuple(op.shape)
        strides = op.strides
    order = range(len(shape)) if axes is None else tuple(int(a) % len(shape) for a in axes)
    if sorted(order) != list(range(len(shape))):
        raise ValueError("Invalid matrix view permutation")
    view.ndim = len(shape)
    view.typesize = op.dtype.itemsize
    for d, axis in enumerate(order):
        view.shape[d] = shape[axis]
        view.strides[d] = strides[axis]
    return owner


def _contract_views(left, right, out, *, axes=None, vector_axis=None, output_shape=None, bf16_fused=None, contract_axes=None):
    """One native request; None is a metadata-only admission decline."""
    cdef b2nd_matmul_view sources[2]
    cdef b2nd_matmul_view target
    cdef b2nd_matmul_view_report report
    cdef b2nd_matmul_options options
    cdef b2nd_contract_spec spec
    cdef NDArray array
    cdef int i, d, rc, axis, rank
    cdef int64_t length, stride
    memset(&options, 0, sizeof(options))
    operands = tuple(op.src if type(op) is blosc2.SimpleProxy else op for op in (left, right))
    arrays = tuple(op for op in (*operands, out) if isinstance(op, NDArray))
    cdef int fusion_mode, naxes = -1
    cdef int la[B2ND_MAX_DIM]
    cdef int ra[B2ND_MAX_DIM]
    cdef size_t counts[5]
    cdef c_bool bf16 = (left.dtype.name == "bfloat16" and left.dtype == right.dtype and left.dtype.isnative
                        and (out.dtype == left.dtype or out.dtype == np.dtype("float32")))
    cdef c_bool typed = not bf16 and (contract_axes is not None or left.dtype != right.dtype
        or left.dtype != out.dtype or out.dtype not in (np.dtype("float32"), np.dtype("float64")))
    if typed and not bf16 and left.dtype == right.dtype and left.dtype.isnative and left.dtype != out.dtype:
        return None
    if contract_axes is not None:
        naxes = len(contract_axes[0])
        if naxes > B2ND_MAX_DIM or naxes != len(contract_axes[1]):
            raise ValueError("Invalid tensor contraction axes")
        for d in range(naxes):
            la[d], ra[d] = contract_axes[0][d], contract_axes[1][d]
    owners = []
    cdef c_bool synchronous = False
    cdef _TypedSourceState state
    memset(&spec, 0, sizeof(spec))
    with HandleLocks(arrays):
        if isinstance(out, NDArray):
            array = out
            if array.array.sc.storage.cparams.prefilter != NULL:
                return None
            synchronous = _reads_need_python(array.array.sc)
        elif not isinstance(out, np.ndarray) or not out.flags.c_contiguous or not out.flags.writeable:
            return None
        if (out.ndim > B2ND_MAX_DIM or
                out.ndim + (2 if vector_axis is not None else 0) > B2ND_MATMUL_MAX_DIM):
            return None
        for i, op in enumerate(operands):
            rank = len(op.shape)
            if ((not rank and naxes < 0) or rank > B2ND_MAX_DIM
                    or rank + (1 if vector_axis is not None else 0) > B2ND_MATMUL_MAX_DIM
                    or (naxes < 0 and vector_axis is None and output_shape is None and rank < 2)):
                return None
            if isinstance(op, NDArray):
                array = op
                if _reads_need_python(array.array.sc) or array.schunk._has_postfilter:
                    synchronous = True
            order = None if axes is None else axes[i]
            owner = None
            if isinstance(op, (NDArray, np.ndarray)):
                try:
                    owner = matmul_view_binding(op, &sources[i], order)
                except ValueError as exc:
                    if str(exc) != "Typed buffer allocation extent is unknown":
                        raise
            if owner is None:
                from .storage_readers import StorageReader
                source = (left, right)[i] if not isinstance(op, np.ndarray) else op
                state = _TypedSourceState(StorageReader(source, source.shape), source.dtype)
                spec.read[i] = _view_read
                owner = matmul_view_binding(source, &sources[i], order, state)
                synchronous = True
            owners.append(owner)
            if vector_axis is not None:
                rank = sources[i].ndim
                axis = vector_axis + rank if vector_axis < 0 else vector_axis
                if axis < 0 or axis >= rank:
                    raise ValueError("Invalid vector axis")
                length = sources[i].shape[axis]
                stride = sources[i].strides[axis]
                for d in range(axis, rank-1):
                    sources[i].shape[d] = sources[i].shape[d+1]
                    sources[i].strides[d] = sources[i].strides[d+1]
                sources[i].ndim = rank+1
                sources[i].shape[rank-1] = 1 if i == 0 else length
                sources[i].shape[rank] = length if i == 0 else 1
                sources[i].strides[rank-1] = 0 if i == 0 else stride
                sources[i].strides[rank] = stride if i == 0 else 0
            elif naxes < 0 and rank == 1:
                length = sources[i].shape[0]
                stride = sources[i].strides[0]
                sources[i].ndim = 2
                sources[i].shape[0] = 1 if i == 0 else length
                sources[i].shape[1] = length if i == 0 else 1
                sources[i].strides[0] = 0 if i == 0 else stride
                sources[i].strides[1] = stride if i == 0 else 0
        owners.append(matmul_view_binding(out, &target))
        if output_shape is not None:
            if len(output_shape) > B2ND_MATMUL_MAX_DIM:
                return None
            target.ndim = len(output_shape)
            stride = target.typesize
            for d in range(target.ndim-1, -1, -1):
                target.shape[d] = output_shape[d]
                target.strides[d] = stride
                stride *= output_shape[d]
        if vector_axis is not None:
            target.shape[target.ndim] = 1
            target.shape[target.ndim+1] = 1
            target.strides[target.ndim] = target.typesize
            target.strides[target.ndim+1] = target.typesize
            target.ndim += 2
        if synchronous:
            typed, bf16 = True, False
        if typed:
            spec.naxes = naxes
            spec.axes[0], spec.axes[1] = la, ra
            spec.conjugate = vector_axis is not None
            for i, op in enumerate((left, right, out)):
                if op.dtype.kind not in "biufc" and op.dtype.name != "bfloat16":
                    return None
                spec.kind[i] = ord("B" if op.dtype.name == "bfloat16" else op.dtype.kind)
                if i < 2:
                    spec.swap[i] = not op.dtype.isnative
                elif not op.dtype.isnative:
                    return None
        if bf16:
            fusion_mode = -1 if bf16_fused is None else int(bool(bf16_fused))
            if _nogil_enter(RELEASEGIL and not blosc2.IS_WASM):
                with nogil:
                    rc = py_bf16_product(&sources[0], &sources[1], &target, &options, fusion_mode, naxes, la, ra, &report, counts)
                _nogil_exit()
            else:
                rc = py_bf16_product(&sources[0], &sources[1], &target, &options, fusion_mode, naxes, la, ra, &report, counts)
        elif typed:
            if _nogil_enter(RELEASEGIL and not blosc2.IS_WASM and not synchronous):
                with nogil:
                    rc = b2nd_contract(&sources[0], &sources[1], &target, &spec, &options, &report)
                _nogil_exit()
            else:
                rc = b2nd_contract(&sources[0], &sources[1], &target, &spec, &options, &report)
        elif _nogil_enter(RELEASEGIL and not blosc2.IS_WASM):
            with nogil:
                rc = b2nd_matmul_float_views(&sources[0], &sources[1], &target, &options, &report)
            _nogil_exit()
        else:
            rc = b2nd_matmul_float_views(&sources[0], &sources[1], &target, &options, &report)
        if rc == 1:
            return None
        if rc < 0 and synchronous:
            for owner in owners:
                if isinstance(owner, _TypedSourceState) and (<_TypedSourceState>owner).error is not None:
                    raise (<_TypedSourceState>owner).error
        _check_rc(rc, "Could not compute matrix product" if typed else "Could not compute floating matrix product")
        info = {"route": "native-vecdot" if vector_axis is not None else
                "native-tensordot" if naxes >= 0 else
                "native-gemv" if report.execution.gemv else "native-gemm",
                "tasks": report.execution.tasks, "workers": report.execution.workers,
                "kernel_calls": report.execution.kernel_calls, "decodes": report.execution.decodes,
                "decoded_bytes": report.execution.decoded_bytes,
                "scratch_bytes": report.execution.scratch_bytes,
                "cache_bytes": report.execution.cache_bytes,
                "gathered_bytes": report.execution.gathered_bytes,
                "blas_threads": report.blas_threads, "isolated_blas": bool(report.isolated_blas),
                "backend": ("auto", "naive", "accelerate", "cblas")[report.execution.backend]}
        if bf16:
            info.update(route=("native-bf16-tensordot" if naxes >= 0 else
                               "native-bf16-vecdot" if vector_axis is not None else
                               "native-bf16-gemv" if report.execution.gemv else "native-bf16-gemm"),
                        bfdot_available=bool(b2nd_has_bfdot()),
                        fused_blocks=counts[0], raw_blocks=counts[1],
                        buffered_blocks=counts[2], special_blocks=counts[3], encoded_bytes=counts[4])
        return info


cdef extern from "b2nd.h":
    ctypedef enum b2nd_random_kind:
        B2ND_RANDOM_UNIT_UNIFORM
        B2ND_RANDOM_UNIFORM
        B2ND_RANDOM_INTEGERS
        B2ND_RANDOM_NORMAL
        B2ND_RANDOM_STANDARD_NORMAL
        B2ND_RANDOM_BETA
        B2ND_RANDOM_BINOMIAL
        B2ND_RANDOM_CHISQUARE
        B2ND_RANDOM_EXPONENTIAL
        B2ND_RANDOM_F
        B2ND_RANDOM_GAMMA
        B2ND_RANDOM_GEOMETRIC
        B2ND_RANDOM_GUMBEL
        B2ND_RANDOM_HYPERGEOMETRIC
        B2ND_RANDOM_LAPLACE
        B2ND_RANDOM_LOGISTIC
        B2ND_RANDOM_LOGNORMAL
        B2ND_RANDOM_LOGSERIES
        B2ND_RANDOM_NEGATIVE_BINOMIAL
        B2ND_RANDOM_NONCENTRAL_CHISQUARE
        B2ND_RANDOM_NONCENTRAL_F
        B2ND_RANDOM_PARETO
        B2ND_RANDOM_POISSON
        B2ND_RANDOM_POWER
        B2ND_RANDOM_RAYLEIGH
        B2ND_RANDOM_STANDARD_CAUCHY
        B2ND_RANDOM_STANDARD_EXPONENTIAL
        B2ND_RANDOM_STANDARD_EXPONENTIAL_INV
        B2ND_RANDOM_STANDARD_GAMMA
        B2ND_RANDOM_STANDARD_T
        B2ND_RANDOM_TRIANGULAR
        B2ND_RANDOM_VONMISES
        B2ND_RANDOM_WALD
        B2ND_RANDOM_WEIBULL
        B2ND_RANDOM_ZIPF
        B2ND_RANDOM_CHOICE
        B2ND_RANDOM_DIRICHLET
        B2ND_RANDOM_MULTINOMIAL
        B2ND_RANDOM_MULTIVARIATE_HYPERGEOMETRIC
        B2ND_RANDOM_MULTIVARIATE_NORMAL
    ctypedef struct b2nd_random_options:
        size_t struct_size
        b2nd_random_kind kind
        double location, scale
        uint64_t offset, range
        c_bool fused
    ctypedef struct b2nd_distribution:
        b2nd_random_options options
        double third
        int64_t counts[3]
        size_t k
        const double *weights
        const void *data
        size_t data_bytes
        c_bool *invalid_covariance
    ctypedef struct b2nd_random_seed:
        const uint32_t *words
        size_t nwords, pool_size
        uint64_t next_call
    int b2nd_sample_rows(const b2nd_random_seed *, const b2nd_span_input *, size_t, size_t, b2nd_array_t *) except? -1 nogil
    int b2nd_random_check(const b2nd_distribution *, char, size_t) noexcept nogil
    int b2nd_random_generate(b2nd_array_t *, b2nd_random_seed *, const b2nd_distribution *) noexcept nogil
    int b2nd_random_permute(b2nd_random_seed *, const b2nd_array_t *, const void *, size_t,
                             int, c_bool, b2nd_array_t *) noexcept nogil


cdef dict _distribution_ids = {
    "random": B2ND_RANDOM_UNIT_UNIFORM,
    "uniform": B2ND_RANDOM_UNIFORM,
    "integers": B2ND_RANDOM_INTEGERS,
    "normal": B2ND_RANDOM_NORMAL,
    "standard_normal": B2ND_RANDOM_STANDARD_NORMAL,
    "beta": B2ND_RANDOM_BETA,
    "binomial": B2ND_RANDOM_BINOMIAL,
    "chisquare": B2ND_RANDOM_CHISQUARE,
    "exponential": B2ND_RANDOM_EXPONENTIAL,
    "f": B2ND_RANDOM_F,
    "gamma": B2ND_RANDOM_GAMMA,
    "geometric": B2ND_RANDOM_GEOMETRIC,
    "gumbel": B2ND_RANDOM_GUMBEL,
    "hypergeometric": B2ND_RANDOM_HYPERGEOMETRIC,
    "laplace": B2ND_RANDOM_LAPLACE,
    "logistic": B2ND_RANDOM_LOGISTIC,
    "lognormal": B2ND_RANDOM_LOGNORMAL,
    "logseries": B2ND_RANDOM_LOGSERIES,
    "negative_binomial": B2ND_RANDOM_NEGATIVE_BINOMIAL,
    "noncentral_chisquare": B2ND_RANDOM_NONCENTRAL_CHISQUARE,
    "noncentral_f": B2ND_RANDOM_NONCENTRAL_F,
    "pareto": B2ND_RANDOM_PARETO,
    "poisson": B2ND_RANDOM_POISSON,
    "power": B2ND_RANDOM_POWER,
    "rayleigh": B2ND_RANDOM_RAYLEIGH,
    "standard_cauchy": B2ND_RANDOM_STANDARD_CAUCHY,
    "standard_exponential": B2ND_RANDOM_STANDARD_EXPONENTIAL,
    "standard_exponential_inv": B2ND_RANDOM_STANDARD_EXPONENTIAL_INV,
    "standard_gamma": B2ND_RANDOM_STANDARD_GAMMA,
    "standard_t": B2ND_RANDOM_STANDARD_T,
    "triangular": B2ND_RANDOM_TRIANGULAR,
    "vonmises": B2ND_RANDOM_VONMISES,
    "wald": B2ND_RANDOM_WALD,
    "weibull": B2ND_RANDOM_WEIBULL,
    "zipf": B2ND_RANDOM_ZIPF,
    "choice": B2ND_RANDOM_CHOICE,
    "dirichlet": B2ND_RANDOM_DIRICHLET,
    "multinomial": B2ND_RANDOM_MULTINOMIAL,
    "multivariate_hypergeometric": B2ND_RANDOM_MULTIVARIATE_HYPERGEOMETRIC,
    "multivariate_normal": B2ND_RANDOM_MULTIVARIATE_NORMAL,
}


cdef void _bind_seed(b2nd_random_seed *seed, root, np.ndarray words, bint advance=True) except *:
    if words.dtype != np.dtype("uint32") or words.ndim != 1 or not np.PyArray_ISCARRAY_RO(words):
        raise ValueError("Invalid seed words")
    seed.words = <const uint32_t *>np.PyArray_DATA(words)
    seed.nwords = words.size
    seed.pool_size = root.pool_size
    # Reserve one call on the caller's SeedSequence. C derives every chunk stream.
    seed.next_call = root.spawn(1)[0].spawn_key[len(root.spawn_key)] if advance else 0


def _random_generate(root, words, method, shape, dtype, params, counts, bounds, size_t k,
                     np.ndarray weights, np.ndarray data, c_bool fused, kwargs):
    cdef b2nd_distribution dist
    cdef b2nd_random_seed seed
    cdef c_bool invalid_covariance = False
    cdef int rc, i
    cdef NDArray out
    memset(&dist, 0, sizeof(dist))
    dtype = np.dtype(dtype)
    if dtype.hasobject or not dtype.isnative and method != "choice":
        raise TypeError("Expected a native-endian, fixed-width sample type")
    dist.options.struct_size = sizeof(dist.options)
    dist.options.kind = _distribution_ids[method]
    dist.options.location, dist.options.scale, dist.third = params
    dist.options.offset, dist.options.range = bounds
    dist.options.fused = fused
    for i in range(3):
        dist.counts[i] = counts[i]
    dist.k = k
    dist.invalid_covariance = &invalid_covariance
    if weights is not None:
        if weights.dtype != np.dtype("float64") or weights.ndim != 1 or not np.PyArray_ISCARRAY_RO(weights) or weights.size != k:
            raise ValueError("Invalid distribution parameter vector")
        dist.weights = <const double *>np.PyArray_DATA(weights)
    if data is not None:
        if not np.PyArray_ISCARRAY_RO(data) or data.dtype.hasobject:
            raise ValueError("Invalid distribution data")
        dist.data = np.PyArray_DATA(data)
        dist.data_bytes = np.PyArray_NBYTES(data)
    if b2nd_random_check(&dist, ord(dtype.kind), dtype.itemsize) < 0:
        raise ValueError(f"Invalid parameters for {method}")
    out = blosc2.empty(shape, dtype=dtype, **kwargs)
    with HandleLocks((out,)):
        _bind_seed(&seed, root, words)
        if _nogil_enter(_can_release_gil(out.array.sc)):
            with nogil:
                rc = b2nd_random_generate(out.array, &seed, &dist)
            _nogil_exit()
        else:
            rc = b2nd_random_generate(out.array, &seed, &dist)
        _check_rc(rc, "Could not generate random samples")
    if invalid_covariance:
        import warnings
        warnings.warn("covariance is not symmetric positive-semidefinite.", RuntimeWarning, stacklevel=3)
    return out


def _random_permute(root, words, source, NDArray out, int axis, c_bool independent):
    cdef b2nd_random_seed seed
    cdef b2nd_array_t *array = NULL
    cdef const void *resident = NULL
    cdef size_t capacity = 0
    cdef int rc
    cdef np.ndarray values
    if out.dtype.hasobject or not -1 <= axis < out.ndim:
        raise ValueError("Invalid permutation dtype or axis")
    if source is not None and (source.shape != out.shape or source.dtype != out.dtype):
        raise ValueError("Invalid permutation destination")
    check_access_mode(out.schunk.urlpath, out.schunk.mode)
    with HandleLocks((source, out) if isinstance(source, NDArray) else (out,)):
        if isinstance(source, NDArray):
            array = (<NDArray>source).array
        elif source is not None:
            values = np.ascontiguousarray(source)
            resident = np.PyArray_DATA(values)
            capacity = np.PyArray_NBYTES(values)
        _bind_seed(&seed, root, words)
        try:
            if _nogil_enter(_can_release_gil(out.array.sc) and (array == NULL or _can_release_gil(array.sc))):
                with nogil:
                    rc = b2nd_random_permute(&seed, array, resident, capacity, axis, independent, out.array)
                _nogil_exit()
            else:
                rc = b2nd_random_permute(&seed, array, resident, capacity, axis, independent, out.array)
            _check_rc(rc, "Could not permute array")
        finally:
            if source is out:
                out._mark_indexes_stale(None)
    return out


cdef int _read_input_span(void *ctx, size_t start, size_t count, void *dst, size_t nbytes) except -1:
    source = <object>ctx
    if type(source) is tuple:
        source, dtype = source
    else:
        dtype = source.dtype
    cdef np.ndarray data = np.ascontiguousarray(source[start:start + count], dtype=dtype)
    if data.ndim != 1 or data.dtype.hasobject or data.nbytes != nbytes:
        raise ValueError("Invalid input span")
    memcpy(dst, data.data, nbytes)
    return 0


cdef int _group_object_key(const void *left, const void *right, c_bool order,
                            uint64_t *key_hash, int *cmp) except -1:
    # Only resident object arrays require the host's hash / comparison protocol.
    a = <object>(<PyObject **>left)[0]
    nan = isinstance(a, float) and a != a
    if right == NULL:
        key_hash[0] = 0 if nan else <uint64_t>hash(a)
        cmp[0] = nan
        return 0
    b = <object>(<PyObject **>right)[0]
    other_nan = isinstance(b, float) and b != b
    if nan or other_nan:
        cmp[0] = int(nan) - int(other_nan)
    elif a is None or b is None:
        cmp[0] = (b is None) - (a is None)
    elif a is b or a == b:
        cmp[0] = 0
    else:
        cmp[0] = -1 if order and a < b else 1
    return 0


cdef bint _bind_span_input(b2nd_span_input *dest, source, dtype, keep) except *:
    cdef np.ndarray raw
    cdef NDArray arr
    if source is None:
        return True
    if source.ndim != 1 or source.dtype != dtype:
        raise ValueError("Invalid input shape or dtype")
    dest.count = source.shape[0]
    if type(source) is blosc2.NDField:
        dest.offset = source.offset
        source = source.ndarr
    if isinstance(source, NDArray):
        arr = source
        if dtype.hasobject:
            raise TypeError("Object columns must be resident")
        dest.array = arr.array
        return not _reads_need_python(arr.array.sc) and not arr.schunk._has_postfilter
    if isinstance(source, np.ndarray):
        raw = np.require(source, requirements=["C", "A"])
        keep.append(raw)
        dest.data = raw.data
        return not dtype.hasobject
    if dtype.hasobject:
        raise TypeError("Cannot stream an object column")
    dest.ctx = <void *>source
    dest.read = _read_input_span
    return False


def _sample_rows(root, words, valid, size_t population, size_t take):
    cdef b2nd_random_seed seed
    cdef b2nd_span_input live
    cdef NDArray out
    cdef int rc
    keep = []
    memset(&live, 0, sizeof(live))
    _bind_seed(&seed, root, words, False)
    out = blosc2.empty(len(valid), dtype=bool)
    with HandleLocks((valid,)):
        release = _bind_span_input(&live, valid, np.dtype(bool), keep)
        if _nogil_enter(release and _can_release_gil(out.array.sc) and _cctx_can_release_gil(out.array.sc.cctx)):
            try:
                with nogil:
                    rc = b2nd_sample_rows(&seed, &live, population, take, out.array)
            finally:
                _nogil_exit()
        else:
            rc = b2nd_sample_rows(&seed, &live, population, take, out.array)
        _check_rc(rc, "Could not sample live rows")
    return out


cdef bint _bind_group_column(b2nd_group_column *dest, desc, keep) except *:
    cdef np.ndarray raw
    values, valid, sentinel, skip_nan, offsets, labels = desc
    dtype = np.dtype(values.dtype)
    if offsets is not None and dtype != np.dtype("u1"):
        raise ValueError("UTF8 grouping requires bytes")
    if dtype.hasobject and dtype != np.dtype("O"):
        raise TypeError("Unsupported grouped object layout")
    dest.kind = ord("T" if offsets is not None else dtype.kind)
    dest.width = dtype.itemsize
    dest.swap = not dtype.isnative
    dest.skip_nan = skip_nan
    if dtype.kind == "O":
        dest.compare = _group_object_key
    if labels is not None:
        raw = np.ascontiguousarray(labels, dtype="U")
        if raw.ndim != 1:
            raise ValueError("Invalid dictionary labels")
        keep.append(raw)
        dest.labels = raw.data
        dest.label_width = raw.itemsize
        dest.nlabels = len(raw)
    if sentinel is not None:
        if offsets is not None:
            raw = np.frombuffer(sentinel.encode("utf-8"), dtype=np.uint8)
        else:
            raw = np.asarray(sentinel, dtype=dtype).reshape(1)
        keep.append(raw)
        dest.sentinel = raw.data
        dest.sentinel_size = raw.nbytes
    release = _bind_span_input(&dest.values, values, dtype, keep)
    release &= _bind_span_input(&dest.valid, valid, np.dtype("bool"), keep)
    release &= _bind_span_input(&dest.offsets, offsets, np.dtype("int64"), keep)
    return release


cdef extern from "b2nd_exec.h":
    int b2nd_compare_utf8(const b2nd_group_column *, size_t, size_t, b2nd_text_op_t, uint8_t *, size_t) except? -1 nogil


    ctypedef struct b2nd_utf8_eval_t:
        const char *expression
        const char **names
        const b2nd_group_column *columns
        size_t rows, ninputs, tile_rows, scratch_bytes
        b2nd_exec_dtype_t dtype
        void *output
        size_t output_bytes
        b2nd_array_t *offsets
        b2nd_array_t *data
    int b2nd_eval_utf8(const b2nd_utf8_eval_t *, size_t *) except? -1 nogil


def _eval_utf8(expr, columns, size_t rows, size_t tile_rows, size_t budget,
               np.ndarray output=None, NDArray offsets=None, NDArray data=None):
    cdef b2nd_utf8_eval_t q
    cdef const char *names[128]
    cdef b2nd_group_column *inputs
    cdef size_t i, tiles = 0
    cdef bytes formula = expr.encode("utf-8")
    cdef int rc
    cdef bint release = RELEASEGIL and not blosc2.IS_WASM
    if not 0 < len(columns) <= 128 or b"\0" in formula:
        raise ValueError("Invalid UTF8 expression or operand count")
    keep = [name.encode("utf-8") for name in columns]
    arrays = [a.ndarr if type(a) is blosc2.NDField else a
              for d in columns.values() for a in (d[0], d[1], d[4]) if a is not None]
    memset(&q, 0, sizeof(q))
    q.expression = formula
    q.ninputs = len(columns)
    q.names = names
    q.rows = rows
    q.tile_rows = tile_rows
    q.scratch_bytes = budget
    if output is None:
        if offsets is None or data is None:
            raise ValueError("Missing UTF8 destination")
        q.dtype = B2ND_DTYPE_STRING
        q.offsets = offsets.array
        q.data = data.array
        arrays.extend((offsets, data))
        release &= _can_release_gil(q.offsets.sc) and _cctx_can_release_gil(q.offsets.sc.cctx)
        release &= _can_release_gil(q.data.sc) and _cctx_can_release_gil(q.data.sc.cctx)
    else:
        if not output.flags.carray or not output.dtype.isnative or output.dtype.hasobject:
            raise ValueError("Invalid UTF8 formula result buffer")
        q.dtype = <b2nd_exec_dtype_t>_me_dtype_from_numpy_dtype(output.dtype)
        q.output = output.data
        q.output_bytes = output.nbytes
    inputs = <b2nd_group_column *>calloc(q.ninputs, sizeof(b2nd_group_column))
    if inputs == NULL:
        raise MemoryError()
    try:
        q.columns = inputs
        with HandleLocks(arrays):
            for i, desc in enumerate(columns.values()):
                names[i] = keep[i]
                release &= _bind_group_column(inputs + i, desc, keep)
            if _nogil_enter(release):
                try:
                    with nogil:
                        rc = b2nd_eval_utf8(&q, &tiles)
                finally:
                    _nogil_exit()
            else:
                rc = b2nd_eval_utf8(&q, &tiles)
            _check_rc(rc, "Could not evaluate UTF8 expression")
    finally:
        free(inputs)
    return tiles


cdef extern from "b2nd.h":
    int b2nd_isin(const b2nd_group_column *, bint, const int64_t *, uint8_t *, size_t) except? -1 nogil


def _column_isin(left, right, bint match_null, size_t count, rows=None):
    cdef b2nd_group_column inputs[2]
    cdef np.ndarray positions
    cdef const int64_t *ids = NULL
    if rows is not None:
        positions = np.require(rows, dtype=np.int64, requirements=["C", "A"])
        if positions.ndim != 1 or positions.size != count:
            raise ValueError("Invalid column membership selection")
        ids = <const int64_t *>positions.data
    cdef np.ndarray out = np.empty(count, dtype=bool)
    cdef int rc
    keep = []
    memset(inputs, 0, sizeof(inputs))
    with HandleLocks((left[0], left[1], left[4], right[0], right[1], right[4])):
        release = _bind_group_column(inputs, left, keep) and RELEASEGIL and not blosc2.IS_WASM
        release &= _bind_group_column(inputs + 1, right, keep)
        if _nogil_enter(release):
            try:
                with nogil:
                    rc = b2nd_isin(inputs, match_null, ids, <uint8_t *>out.data, count)
            finally:
                _nogil_exit()
        else:
            rc = b2nd_isin(inputs, match_null, ids, <uint8_t *>out.data, count)
    _check_rc(rc, "Could not test column membership")
    return out


def _compare_utf8(left, right, op, size_t start, size_t count, size_t size):
    cdef b2nd_group_column inputs[2]
    cdef b2nd_text_op_t code = _text_ops[op]
    cdef np.ndarray out
    cdef int rc
    keep = []
    memset(inputs, 0, sizeof(inputs))
    if count > size:
        raise ValueError("Invalid UTF8 comparison length")
    out = np.zeros(size, dtype=bool)
    with HandleLocks((left[0], left[1], left[4], right[0], right[1], right[4])):
        release = _bind_group_column(inputs, left, keep) and RELEASEGIL and not blosc2.IS_WASM
        release &= _bind_group_column(inputs + 1, right, keep)
        if _nogil_enter(release):
            try:
                with nogil:
                    rc = b2nd_compare_utf8(inputs, start, count, code, <uint8_t *>out.data, size)
            finally:
                _nogil_exit()
        else:
            rc = b2nd_compare_utf8(inputs, start, count, code, <uint8_t *>out.data, size)
        _check_rc(rc, "Could not compare UTF8 columns")
    return out


cdef extern from "b2nd.h":
    int b2nd_unpack_utf8(const b2nd_group_column *, size_t, uint32_t *, size_t, size_t *, c_bool) except? -1 nogil


def _unpack_utf8(values, offsets, size_t tile_rows, np.ndarray out=None):
    cdef b2nd_group_column column
    cdef size_t width = 0, size = 0
    cdef uint32_t *dst = NULL
    cdef bint swap = False
    cdef int rc
    keep = []
    memset(&column, 0, sizeof(column))
    if out is not None:
        if not out.flags.carray or out.dtype.kind != "U" or out.ndim != 1 or out.size + 1 != len(offsets):
            raise ValueError("Invalid UTF-32 destination")
        width = out.itemsize // 4
        size = out.nbytes
        dst = <uint32_t *>out.data
        swap = not out.dtype.isnative
    with HandleLocks((values, offsets)):
        release = _bind_group_column(&column, (values, None, None, False, offsets, None), keep)
        if _nogil_enter(release and RELEASEGIL and not blosc2.IS_WASM):
            try:
                with nogil:
                    rc = b2nd_unpack_utf8(&column, tile_rows, dst, size, &width, swap)
            finally:
                _nogil_exit()
        else:
            rc = b2nd_unpack_utf8(&column, tile_rows, dst, size, &width, swap)
    _check_rc(rc, "Could not unpack UTF8")
    return width


cdef class _UTF8History:
    cdef b2nd_utf8_dict *ptr
    cdef bint busy, failed

    def __dealloc__(self):
        b2nd_utf8_dict_free(self.ptr)


def _factorize_utf8(values, offsets, size_t start, size_t count, valid=None, sentinel=None,
                    _UTF8History history=None):
    cdef b2nd_group_column col
    cdef b2nd_group_result result
    cdef b2nd_utf8_dict **state = NULL
    cdef np.ndarray codes
    cdef int rc
    memset(&col, 0, sizeof(col))
    memset(&result, 0, sizeof(result))
    if start + count > len(offsets) - 1 or start + count < start:
        raise ValueError("Invalid UTF8 span")
    codes = np.empty(count, dtype=np.int64)
    keep = []
    if history is not None:
        if history.busy or history.failed:
            raise RuntimeError("UTF8 dictionary unavailable")
        history.busy = True
        state = &history.ptr
    try:
        with HandleLocks((values, offsets, valid)):
            release = _bind_group_column(&col, (values, valid, sentinel, False, offsets, None), keep)
            release = release and RELEASEGIL and not blosc2.IS_WASM
            if _nogil_enter(release):
                try:
                    with nogil:
                        rc = b2nd_factorize_utf8(&col, start, count, <int64_t *>codes.data, count,
                                                  &result, state)
                finally:
                    _nogil_exit()
            else:
                rc = b2nd_factorize_utf8(&col, start, count, <int64_t *>codes.data, count, &result, state)
            _check_rc(rc, "Could not factorize UTF8 rows")
        strings, _ = _group_result_column(result.columns, result.ngroups, None, None, True)
        return codes, strings
    except BaseException:
        if history is not None:
            history.failed = True
        raise
    finally:
        if history is not None:
            history.busy = False
        b2nd_group_free(&result)


cdef _group_result_column(b2nd_group_output *col, size_t n, dtype, op, bint utf8):
    cdef np.ndarray data
    cdef np.ndarray valid
    cdef np.ndarray offsets
    cdef size_t i
    valid = None
    if col.valid != NULL:
        valid = np.empty(n, dtype=bool)
        memcpy(valid.data, col.valid, n)
    if utf8:
        strings = [PyBytes_FromStringAndSize(<char *>col.data + col.offsets[i],
                       col.offsets[i+1] - col.offsets[i]).decode("utf-8") if col.offsets[i+1] != col.offsets[i]
                       else "" for i in range(n)]
        return strings, valid
    if col.offsets != NULL:
        offsets = np.empty(n + 1, dtype=np.uintp)
        memcpy(offsets.data, col.offsets, (n + 1) * sizeof(size_t))
    if op in ("count", "size", "argmin", "argmax"):
        dtype = np.dtype("i8")
    elif op == "sum":
        dtype = np.dtype("c16" if dtype.kind == "c" else "f8" if dtype.kind == "f" else "i8")
    elif op == "mean":
        dtype = np.dtype("f8")
    if dtype.itemsize != col.width:
        raise RuntimeError("Unexpected group result width")
    size = col.offsets[n] if col.offsets != NULL else n
    data = np.empty(size, dtype=dtype)
    if dtype.hasobject:
        for i in range(size):
            if (<PyObject **>col.data)[i] != NULL:
                data[i] = <object>(<PyObject **>col.data)[i]
    elif size:
        memcpy(data.data, col.data, data.nbytes)
    if col.offsets != NULL:
        return data, offsets
    return data, valid


_GROUP_OPS = {"size": B2ND_GROUP_SIZE, "count": B2ND_GROUP_COUNT, "sum": B2ND_GROUP_SUM,
              "mean": B2ND_GROUP_MEAN, "min": B2ND_GROUP_MIN, "max": B2ND_GROUP_MAX,
              "argmin": B2ND_GROUP_ARGMIN, "argmax": B2ND_GROUP_ARGMAX, "udf": B2ND_GROUP_COLLECT}


def _group_reduce_native(columns, size_t nkeys, aggregates, live, sort, dropna, size_t tile_rows):
    """Bind all keys, value columns and masks to one synchronous C request."""
    cdef b2nd_group_request q
    cdef b2nd_group_result result
    cdef b2nd_group_column *inputs
    cdef b2nd_group_agg *aggs
    cdef int rc
    cdef size_t i
    cdef bint release = RELEASEGIL and not blosc2.IS_WASM
    memset(&q, 0, sizeof(q))
    memset(&result, 0, sizeof(result))
    q.nkeys = nkeys
    q.ncolumns = len(columns)
    q.naggs = len(aggregates)
    q.sort = B2ND_GROUP_SIZE_DESC if sort == "size_desc" else -1 if sort is None else int(bool(sort))
    q.dropna = dropna
    q.tile_rows = tile_rows
    keep = []
    arrays = [a.ndarr if type(a) is blosc2.NDField else a
              for d in columns for a in (d[0], d[1], d[4]) if a is not None]
    arrays.append(live)
    inputs = <b2nd_group_column *>calloc(q.ncolumns, sizeof(b2nd_group_column))
    aggs = <b2nd_group_agg *>calloc(q.naggs, sizeof(b2nd_group_agg))
    try:
        if inputs == NULL or aggs == NULL:
            raise MemoryError()
        q.columns = inputs
        q.aggs = aggs
        with HandleLocks(arrays):
            for i, desc in enumerate(columns):
                release &= _bind_group_column(&inputs[i], desc, keep)
            for i, (op, index) in enumerate(aggregates):
                aggs[i].op = <b2nd_group_op>_GROUP_OPS[op]
                aggs[i].column = index
            release &= _bind_span_input(&q.live, live, np.dtype("bool"), keep)
            if _nogil_enter(release):
                try:
                    with nogil:
                        rc = b2nd_group_reduce(&q, &result)
                finally:
                    _nogil_exit()
            else:
                rc = b2nd_group_reduce(&q, &result)
            _check_rc(rc, "Could not compute grouped reduction")
        outputs = []
        for i in range(result.ncolumns):
            if i < nkeys:
                op, index = None, i
            else:
                op, index = aggregates[i - nkeys]
            desc = columns[index]
            outputs.append(_group_result_column(&result.columns[i], result.ngroups, np.dtype(desc[0].dtype),
                                                 op, desc[4] is not None and i < nkeys))
        return outputs
    finally:
        b2nd_group_free(&result)
        free(aggs)
        free(inputs)


cdef int aux_udf(udf_udata *udata, int64_t nchunk, int32_t nblock,
                 c_bool is_postfilter, uint8_t *params_output, int32_t typesize):
    cdef int64_t chunk_ndim[B2ND_MAX_DIM]
    blosc2_unidim_to_multidim(udata.array.ndim, udata.chunks_in_array, nchunk, chunk_ndim)
    cdef int64_t block_ndim[B2ND_MAX_DIM]
    blosc2_unidim_to_multidim(udata.array.ndim, udata.blocks_in_chunk, nblock, block_ndim)
    cdef int64_t start_ndim[B2ND_MAX_DIM]
    for i in range(udata.array.ndim):
        start_ndim[i] = chunk_ndim[i] * udata.array.chunkshape[i] + block_ndim[i] * udata.array.blockshape[i]

    padding = False
    blockshape = []
    for i in range(udata.array.ndim):
        if start_ndim[i] + udata.array.blockshape[i] > udata.array.shape[i]:
            padding = True
            blockshape.append(udata.array.shape[i] - start_ndim[i])
            if blockshape[i] <= 0:
                # This block contains only padding, skip it
                return 0
        else:
            blockshape.append(udata.array.blockshape[i])
    cdef np.npy_intp dims[B2ND_MAX_DIM]
    for i in range(udata.array.ndim):
        dims[i] = blockshape[i]

    if padding:
        output = np.empty(blockshape, udata.array.dtype)
    else:
        output = np.PyArray_SimpleNewFromData(udata.array.ndim, dims, udata.output_cdtype, <void*>params_output)

    inputs_tuple = _ctypes.PyObj_FromPtr(udata.inputs_id)
    inputs_slice = []
    # Get slice of each operand
    l = []
    for i in range(udata.array.ndim):
        l.append(slice(start_ndim[i], start_ndim[i] + blockshape[i]))
    slices = tuple(l)
    for obj in inputs_tuple:
        if isinstance(obj, blosc2.NDArray | np.ndarray | blosc2.C2Array):
            inputs_slice.append(obj[slices])
        elif np.isscalar(obj):
            inputs_slice.append(obj)
        else:
            raise ValueError("Unsupported operand")

    # Call udf function
    func_id = udata.py_func.decode("utf-8")
    offset = tuple(start_ndim[i] for i in range(udata.array.ndim))
    if is_postfilter:
        blosc2.postfilter_funcs[func_id](tuple(inputs_slice), output, offset)
    else:
        blosc2.prefilter_funcs[func_id](tuple(inputs_slice), output, offset)

    cdef int64_t start[B2ND_MAX_DIM]
    cdef int64_t slice_shape[B2ND_MAX_DIM]
    cdef int64_t blockshape_int64[B2ND_MAX_DIM]
    cdef Py_buffer buf
    if padding:
        for i in range(udata.array.ndim):
            start[i] = 0
            slice_shape[i] = blockshape[i]
            blockshape_int64[i] = udata.array.blockshape[i]
        PyObject_GetBuffer(output, &buf, PyBUF_SIMPLE)
        rc = b2nd_copy_buffer2(udata.array.ndim, typesize,
                               buf.buf, slice_shape, start, slice_shape,
                               params_output, blockshape_int64, start)
        PyBuffer_Release(&buf)
        _check_rc(rc, "Could not copy the result into the buffer")

    return 0


# C-Blosc2 calls these two from its threads, which do not hold the GIL (_check_cparams() allows
# nthreads > 1 for them), so they and their helpers must not touch Python objects: they are
# noexcept nogil (Cython rejects Python code in them, except `raise`, which it would wrap in an
# implicit `with gil`, so there is none) and return -1 on errors.  The operands they decompress
# must not use Python codecs or filters either (_reads_need_python()).
cdef int general_udf_prefilter(blosc2_prefilter_params *params):
    cdef udf_udata *udata = <udf_udata *> params.user_data
    return aux_udf(udata, params.nchunk, params.nblock, False, params.output, params.output_typesize)


cdef int general_udf_postfilter(blosc2_postfilter_params *params) with gil:
    cdef udf_udata *udata = <udf_udata *> params.user_data
    return aux_udf(udata, params.nchunk, params.nblock, True, params.output, params.typesize)


def nelem_from_inputs(inputs_tuple, nelem=None):
    for obj, dtype in inputs_tuple:
        if isinstance(obj, blosc2.SChunk):
            if nelem is not None and nelem != (obj.nbytes / obj.typesize):
                raise ValueError("operands must have same nelems")
            nelem = obj.nbytes / obj.typesize
        elif isinstance(obj, np.ndarray):
            if nelem is not None and nelem != obj.size:
                raise ValueError("operands must have same nelems")
            nelem = obj.size
    if nelem is None:
        raise ValueError("`nelem` must be set if none of the operands is a SChunk or a np.ndarray")
    return nelem

# prefilter
cdef int general_prefilter(blosc2_prefilter_params *params):
    cdef user_filters_udata *udata = <user_filters_udata *> params.user_data
    # Typesize check: see general_postfilter
    if params.output_typesize != udata.itemsize:
        raise ValueError(f"prefilter: data typesize {params.output_typesize} does not match "
                         f"dtype itemsize {udata.itemsize}")
    cdef int nd = 1
    cdef np.npy_intp dims = params.output_size // params.output_typesize


    input = np.PyArray_SimpleNewFromData(nd, &dims, udata.input_cdtype, <void*>params.input)
    output = np.PyArray_SimpleNewFromData(nd, &dims, udata.output_cdtype, <void*>params.output)
    offset = params.nchunk * udata.chunkshape + params.output_offset // params.output_typesize

    func_id = udata.py_func.decode("utf-8")
    blosc2.prefilter_funcs[func_id](input, output, offset)

    return 0


def remove_urlpath(path):
    blosc2_remove_urlpath(path)


# See https://github.com/dask/distributed/issues/3716#issuecomment-632913789
def encode_tuple(obj):
    if isinstance(obj, tuple):
        obj = ["__tuple__", *obj]
    return obj


def decode_tuple(obj):
    if obj[0] == "__tuple__":
        obj = tuple(obj[1:])
    return obj


cdef class vlmeta:
    cdef blosc2_schunk* schunk
    def __init__(self, schunk):
        self.schunk = <blosc2_schunk*> <uintptr_t>schunk

    @property
    def _handle_lock(self):
        # Looked up on every call: an NDArray swaps its own lock into the owning SChunk after
        # that SChunk (and this object) were created
        return self._owner._handle_lock

    @_handle_locked
    def set_vlmeta(self, name, content, **cparams):
        cdef blosc2_cparams ccparams
        create_cparams_from_kwargs(&ccparams, cparams)
        name = name.encode("utf-8") if isinstance(name, str) else name
        content = content.encode("utf-8") if isinstance(content, str) else content
        cdef uint32_t len_content = <uint32_t> len(content)
        rc = blosc2_vlmeta_exists(self.schunk, name)
        if rc >= 0:
            rc = blosc2_vlmeta_update(self.schunk, name, <uint8_t*> content, len_content, &ccparams)
        else:
            rc = blosc2_vlmeta_add(self.schunk, name,  <uint8_t*> content, len_content, &ccparams)

        if rc < 0:
            _raise_callback_error()
            raise RuntimeError

    @_handle_locked
    def get_vlmeta(self, name):
        name = name.encode("utf-8") if isinstance(name, str) else name
        cdef uint8_t* content
        cdef int32_t content_len
        # One lookup (for a file-backed frame, each lookup reads the frame header).  These four errors
        # come from reading the content; the others are lookup errors (not found, name too long, frame
        # re-sync or lock), which were a KeyError from a blosc2_vlmeta_exists() call before and still are.
        cdef int rc = blosc2_vlmeta_get(self.schunk, name, &content, &content_len)
        if rc < 0 and rc not in (BLOSC2_ERROR_DATA, BLOSC2_ERROR_MEMORY_ALLOC, BLOSC2_ERROR_NULL_POINTER,
                                 BLOSC2_ERROR_READ_BUFFER):
            raise KeyError
        # On errors, blosc2_vlmeta_get() leaves nothing to free
        if rc < 0:
            _raise_callback_error()
            raise RuntimeError
        try:
            return content[:content_len]
        finally:
            free(content)

    @_handle_locked
    def del_vlmeta(self, name):
        name = name.encode("utf-8") if isinstance(name, str) else name
        rc = blosc2_vlmeta_delete(self.schunk, name)
        if rc < 0:
            raise RuntimeError("Could not delete the vlmeta")

    @_handle_locked
    def nvlmetalayers(self):
        return self.schunk.nvlmetalayers

    @_handle_locked
    def get_names(self):
        cdef char** names = <char **> malloc(self.schunk.nvlmetalayers * sizeof (char *))
        try:
            rc = blosc2_vlmeta_get_names(self.schunk, names)
            if rc != self.schunk.nvlmetalayers:
                raise RuntimeError
            return [names[i].decode("utf-8") for i in range(rc)]
        finally:
            free(names)

    @_handle_locked
    def to_dict(self):
        cdef char** names = <char **> malloc(self.schunk.nvlmetalayers * sizeof (char*))
        try:
            rc = blosc2_vlmeta_get_names(self.schunk, names)
            if rc != self.schunk.nvlmetalayers:
                raise RuntimeError
            # Copies (as bytes keys): the names point into the vlmetalayers, which get_vlmeta() may re-sync
            keys = [names[i] for i in range(rc)]
        finally:
            free(names)
        return {key: unpackb(self.get_vlmeta(key), list_hook=decode_tuple) for key in keys}


@_handle_locked
def meta__contains__(self, name):
    cdef blosc2_schunk *schunk = <blosc2_schunk *><uintptr_t> self.c_schunk
    name = name.encode("utf-8") if isinstance(name, str) else name
    n = blosc2_meta_exists(schunk, name)
    return False if n < 0 else True

@_handle_locked
def meta__getitem__(self, name):
    cdef blosc2_schunk *schunk = <blosc2_schunk *><uintptr_t> self.c_schunk
    name_ = name.encode("utf-8") if isinstance(name, str) else name
    cdef uint8_t *content
    cdef int32_t content_len
    cdef int n = blosc2_meta_get(schunk, name_, &content, &content_len)
    # On errors, blosc2_meta_get() leaves nothing to free (content may be uninitialized)
    if n == BLOSC2_ERROR_NOT_FOUND:
        raise KeyError(f"{name} not found")
    if n < 0:
        raise RuntimeError("Could not get the metalayer")
    try:
        return PyBytes_FromStringAndSize(<char *> content, content_len)
    finally:
        free(content)

@_handle_locked
def meta__setitem__(self, name, content):
    cdef blosc2_schunk *schunk = <blosc2_schunk *><uintptr_t> self.c_schunk
    old_content = meta__getitem__(self, name)
    name = name.encode("utf-8") if isinstance(name, str) else name
    if len(old_content) != len(content):
        raise ValueError("The length of the content in a metalayer cannot change.")
    blosc2_meta_update(schunk, name, content, len(content))

@_handle_locked
def meta__len__(self):
    cdef blosc2_schunk *schunk = <blosc2_schunk *><uintptr_t> self.c_schunk
    return schunk.nmetalayers

@_handle_locked
def meta_keys(self):
    cdef blosc2_schunk *schunk = <blosc2_schunk *><uintptr_t> self.c_schunk
    keys = []
    for i in range(schunk.nmetalayers):  # not meta__len__(), which would take the handle lock again
        name = schunk.metalayers[i].name.decode("utf-8")
        keys.append(name)
    return keys


def open(urlpath, mode, offset, **kwargs):
    urlpath_ = urlpath.encode("utf-8") if isinstance(urlpath, str) else urlpath
    cdef const char* path = urlpath_
    cdef int64_t frame_offset = offset
    cdef blosc2_schunk* schunk
    cdef blosc2_stdio_mmap* mmap_file
    cdef blosc2_io* io

    mmap_mode = kwargs.get("mmap_mode")
    locking = kwargs.get("locking")
    if locking and mmap_mode is not None:
        raise ValueError("locking is not supported together with mmap_mode")
    if mmap_mode is not None:
        if mmap_mode == "w+":
            raise ValueError("w+ mmap_mode cannot be used to open an existing file")
        else:
            mode = mode_from_mmap_mode(mmap_mode)

    initial_mapping_size = kwargs.get("initial_mapping_size")
    if initial_mapping_size is not None:
        if mmap_mode is None:
            raise ValueError("initial_mapping_size can only be used with mmap_mode")

        if mmap_mode == "r":
            raise ValueError("initial_mapping_size can only be used with writing modes (r+, c)")

    if mmap_mode is None:
        io = &_locking_io if locking else NULL
        # Opening can wait for another Python thread's frame lock; not counted (see _nogil_enter())
        with nogil:
            if io != NULL:
                schunk = blosc2_schunk_open_offset_udio(path, frame_offset, io)
            else:
                schunk = blosc2_schunk_open_offset(path, frame_offset)
    else:
        mmap_file = <blosc2_stdio_mmap *>malloc(sizeof(BLOSC2_STDIO_MMAP_DEFAULTS))
        memcpy(mmap_file, &BLOSC2_STDIO_MMAP_DEFAULTS, sizeof(BLOSC2_STDIO_MMAP_DEFAULTS))

        mmap_mode_ = mmap_mode.encode("utf-8")
        mmap_file.mode = mmap_mode_
        mmap_file.needs_free = True
        if initial_mapping_size is not None:
            mmap_file.initial_mapping_size = initial_mapping_size

        io = <blosc2_io *>malloc(sizeof(blosc2_io))
        io.id = BLOSC2_IO_FILESYSTEM_MMAP
        io.params = mmap_file
        with nogil:  # not counted (see _nogil_enter())
            schunk = blosc2_schunk_open_offset_udio(path, frame_offset, io)

    if schunk == NULL:
        if mmap_mode is not None:
            free(io)
        raise RuntimeError(f'blosc2_schunk_open_offset({urlpath!r}, {offset!r}) returned NULL')

    is_ndarray = schunk_is_ndarray(schunk)

    cdef b2nd_array_t *array = NULL
    cdef int rc
    try:
        if is_ndarray:
            rc = b2nd_from_schunk(schunk, &array)
            if rc < 0:
                array = NULL  # the schunk is still ours
            _check_rc(rc, "Could not create array from schunk")

        kwargs["urlpath"] = urlpath
        kwargs["contiguous"] = schunk.storage.contiguous
        if mode != "w" and kwargs is not None:
            check_schunk_params(schunk, kwargs)
    except BaseException:
        # Nothing owns the schunk (or the array made from it) yet: free it, which also closes the file
        if array != NULL:
            b2nd_free(array)
        else:
            blosc2_schunk_free(schunk)
        raise
    cparams = kwargs.get("cparams")
    dparams = kwargs.get("dparams", blosc2.DParams())
    # As _one_thread_for_python_callbacks(), for the parameters set below: they default to blosc2.nthreads
    python_callbacks = _runs_python_callbacks(schunk.storage.cparams)

    if is_ndarray:
        res = blosc2.NDArray(_schunk=PyCapsule_New(array.sc, <char *> "blosc2_schunk*", NULL),
                             _array=PyCapsule_New(array, <char *> "b2nd_array_t*", NULL), mode=mode)
        schunk_obj = res._schunk
        schunk_obj.mode = mode
    else:
        res = blosc2.SChunk(_schunk=PyCapsule_New(schunk, <char *> "blosc2_schunk*", NULL),
                            mode=mode, **kwargs)
        schunk_obj = res
    if cparams is not None and mode == "w" and not is_ndarray:
        # A super-chunk opened in mode "w" starts empty (an NDArray keeps its chunks, so its layout)
        schunk_obj.cparams = cparams if isinstance(cparams, blosc2.CParams) else blosc2.CParams(**cparams)
    else:
        opened_cparams = _opened_cparams(schunk_obj.cparams, cparams)
        if python_callbacks:
            opened_cparams = dataclasses.replace(opened_cparams, nthreads=1)
        schunk_obj.cparams = opened_cparams
    if dparams is not None:
        dparams = dparams if isinstance(dparams, blosc2.DParams) else blosc2.DParams(**dparams)
        schunk_obj.dparams = dataclasses.replace(dparams, nthreads=1) if python_callbacks else dparams
    _one_thread_for_python_callbacks((<SChunk> schunk_obj).schunk)  # also for dparams=None

    return res


def _opened_cparams(stored, cparams):
    """`stored`, the compression parameters of an opened container, updated with `cparams`: a dict
    changes only its keys, a CParams every field; nthreads, which is not stored, defaults to the current
    one.  Typesize and blocksize fix the layout of the stored data: other values raise ValueError (a
    CParams' default typesize and blocksize count as not given).
    """
    if cparams is None:
        changes = {}
    elif isinstance(cparams, blosc2.CParams):
        changes = dataclasses.asdict(cparams)
        default_typesize = blosc2.cparams_dflts["typesize"]
        if changes["typesize"] == default_typesize:
            del changes["typesize"]
            # BYTEDELTA's meta was derived from the default typesize: derive it from the stored one
            changes["filters_meta"] = [
                0 if f == blosc2.Filter.BYTEDELTA and m == default_typesize else m
                for f, m in zip(changes["filters"], changes["filters_meta"], strict=False)
            ]
    else:
        changes = dict(cparams)
        if "filters" in changes and "filters_meta" not in changes:
            # As in CParams(**cparams): the stored metas belong to the stored filters
            changes["filters_meta"] = [0] * len(changes["filters"])
    if changes.pop("typesize", stored.typesize) != stored.typesize:
        raise ValueError(f"Cannot change the typesize ({stored.typesize}) of an existing container")
    if changes.pop("blocksize", 0) not in (0, stored.blocksize):
        raise ValueError(f"Cannot change the blocksize ({stored.blocksize}) of an existing container")
    return dataclasses.replace(stored, **{"nthreads": blosc2.storage.default_nthreads(), **changes})


def check_access_mode(urlpath, mode):
    if urlpath is not None and mode == "r":
        raise ValueError("Cannot do this action with reading mode")


def mode_from_mmap_mode(mmap_mode):
    # We ignore the user-supplied mode with mmap files and use a fixed mapping instead
    if mmap_mode == "r":
        mode = "r"
    elif mmap_mode == "r+":
        mode = "a"
    elif mmap_mode == "w+":
        mode = "w"
    elif mmap_mode == "c":
        # In terms of (internal) blosc, it is allowed to modify the file contents
        # The actual file is opened in read-only mode
        mode = "a"
    else:
        raise ValueError(f"Invalid mmap_mode: {mmap_mode}")

    return mode


cdef check_schunk_params(blosc2_schunk* schunk, kwargs):
    cparams = kwargs.get("cparams", None)
    if cparams is not None:
        blocksize = kwargs.get("blocksize", schunk.blocksize)
        if blocksize not in [0, schunk.blocksize]:
            raise ValueError("Cannot change blocksize with this mode")
        typesize = kwargs.get("typesize", schunk.typesize)
        if typesize != schunk.typesize:
            raise ValueError("Cannot change typesize with this mode")


cdef schunk_is_ndarray(blosc2_schunk* schunk):
    meta = "b2nd"
    meta = meta.encode("utf-8") if isinstance(meta, str) else meta
    return blosc2_meta_exists(schunk, meta) >= 0


cdef c_bool _can_serialize_without_gil(blosc2_schunk *sc) except? False:
    """Whether to_cframe() may release the GIL as set_releasegil() asks: only if serializing `sc` cannot run
    a Python callback.  In memory (see blosc2_schunk_to_buffer_alloc()), a contiguous frame is only copied,
    and a sparse super-chunk without prefilter and postfilter gets its chunks copied as they are and its
    vlmetalayers decompressed and recompressed with the default cparams, so only their codecs and filters
    matter.  Anything else keeps the check of compressions and slice reads: a prefilter or postfilter makes
    C-Blosc2 decompress and recompress every chunk, and a frame on disk can get its vlmetalayers reloaded
    during the call."""
    cdef blosc2_cparams cparams
    cdef blosc2_dparams dparams
    cdef int i
    if RELEASEGIL and sc.storage.urlpath == NULL:
        if sc.frame != NULL and sc.storage.contiguous:
            return True
        blosc2_ctx_get_cparams(sc.cctx, &cparams)
        blosc2_ctx_get_dparams(sc.dctx, &dparams)
        if (sc.frame == NULL and cparams.prefilter == NULL and dparams.postfilter == NULL
                and sc.storage.dparams.postfilter == NULL):
            for i in range(sc.nvlmetalayers):
                if _chunk_runs_python(sc.vlmetalayers[i].content, sc.vlmetalayers[i].content_len):
                    return False
            return True
    return _can_compress_without_gil(sc.cctx) and _can_release_gil(sc)


cdef struct cframe_dest:
    PyObject* out
    c_bool alloc_failed


cdef uint8_t* cframe_alloc(int64_t length, void* user_data) noexcept with gil:
    # The bytes object that to_cframe() returns, for the frame to be written into
    cdef cframe_dest* dest = <cframe_dest*> user_data
    try:
        out = PyBytes_FromStringAndSize(NULL, length)
    except MemoryError:
        dest.alloc_failed = True
        return NULL
    Py_INCREF(out)
    dest.out = <PyObject*> out
    return <uint8_t*> PyBytes_AsString(out)


cdef schunk_to_cframe(blosc2_schunk* schunk, c_bool release_gil):
    """Serialize `schunk` straight into a new bytes object (a cframe)."""
    cdef cframe_dest dest
    dest.out = NULL
    dest.alloc_failed = False
    cdef int64_t cframe_len
    if _nogil_enter(release_gil):
        with nogil:
            cframe_len = blosc2_schunk_to_buffer_alloc(schunk, cframe_alloc, &dest)
        _nogil_exit()
    else:
        cframe_len = blosc2_schunk_to_buffer_alloc(schunk, cframe_alloc, &dest)
    out = <object> dest.out if dest.out != NULL else None
    Py_XDECREF(dest.out)
    if dest.alloc_failed:
        raise MemoryError()
    _check_rc(cframe_len, "Error while getting the cframe")
    return out


def schunk_from_cframe(cframe, copy=False):
    cdef Py_buffer buf
    PyObject_GetBuffer(cframe, &buf, PyBUF_SIMPLE)
    cdef blosc2_schunk *schunk_ = blosc2_schunk_from_buffer(<uint8_t *>buf.buf, buf.len, copy)
    if schunk_ == NULL:
        PyBuffer_Release(&buf)
        raise RuntimeError("Could not get the schunk from the cframe")
    schunk = blosc2.SChunk(_schunk=PyCapsule_New(schunk_, <char *> "blosc2_schunk*", NULL))
    PyBuffer_Release(&buf)
    if not copy:
        schunk._avoid_cframe_free(True)
    _one_thread_for_python_callbacks(schunk_)
    return schunk


cdef int general_encoder(const uint8_t* input_buffer, int32_t input_len,
                        uint8_t* output_buffer, int32_t output_len,
                        uint8_t meta,
                        blosc2_cparams* cparams, const void* chunk):
    cdef int nd = 1
    cdef np.npy_intp input_dims = input_len
    cdef np.npy_intp output_dims = output_len
    input = np.PyArray_SimpleNewFromData(nd, &input_dims, np.NPY_UINT8, <void*>input_buffer)
    output = np.PyArray_SimpleNewFromData(nd, &output_dims, np.NPY_UINT8, <void*>output_buffer)

    cdef blosc2_schunk *sc = <blosc2_schunk *> cparams.schunk
    if sc != NULL:
        schunk = blosc2.SChunk(_schunk=PyCapsule_New(sc, <char *> "blosc2_schunk*", NULL), _is_view=True)
    else:
        raise RuntimeError("Cannot apply user codec without an SChunk")
    rc = blosc2.ucodecs_registry[cparams.compcode][1](input, output, meta, schunk)
    if rc is None:
        raise RuntimeError("encoder must return the number of compressed bytes")

    return rc


cdef int general_decoder(const uint8_t* input_buffer, int32_t input_len,
                        uint8_t* output_buffer, int32_t output_len,
                        uint8_t meta,
                        blosc2_dparams *dparams, const void* chunk):
    cdef int nd = 1
    cdef np.npy_intp input_dims = input_len
    cdef np.npy_intp output_dims = output_len
    input = np.PyArray_SimpleNewFromData(nd, &input_dims, np.NPY_UINT8, <void*>input_buffer)
    output = np.PyArray_SimpleNewFromData(nd, &output_dims, np.NPY_UINT8, <void*>output_buffer)

    cdef blosc2_schunk *sc = <blosc2_schunk *> dparams.schunk
    if sc != NULL:
        schunk = blosc2.SChunk(_schunk=PyCapsule_New(sc, <char *> "blosc2_schunk*", NULL), _is_view=True)
    else:
        raise RuntimeError("Cannot apply user codec without an SChunk")

    rc = blosc2.ucodecs_registry[sc.compcode][2](input, output, meta, schunk)
    if rc is None:
        raise RuntimeError("decoder must return the number of decompressed bytes")

    return rc


def register_codec(codec_name, id, encoder=None, decoder=None, version=1):
    if id < BLOSC2_USER_REGISTERED_CODECS_START or id > BLOSC2_USER_REGISTERED_CODECS_STOP:
        raise ValueError("`id` must be between ", BLOSC2_USER_REGISTERED_CODECS_START,
                         " and ", BLOSC2_USER_REGISTERED_CODECS_STOP)

    if (encoder is None and decoder is not None) or (encoder is not None and decoder is None):
        raise ValueError("both encoder and decoder must be given, or none")
    if encoder is not None:
        _check_blosc_nthreads()

    cdef blosc2_codec codec
    memset(&codec, 0, sizeof(codec))
    codec.compcode = id
    codec.version = version
    codec.complib = id
    codec_name_ = codec_name.encode() if isinstance(codec_name, str) else codec_name
    codec.compname = <char *> malloc(strlen(codec_name_) + 1)
    strcpy(codec.compname, codec_name_)
    if encoder is None:
        codec.encoder = NULL
    else:
        codec.encoder = <blosc2_codec_encoder_cb> general_encoder
    if decoder is None:
        codec.decoder = NULL
    else:
        codec.decoder = <blosc2_codec_decoder_cb> general_decoder

    # A C call that found no Python codec could otherwise meet `decoder` without the GIL: keep new
    # calls from releasing it and wait for those that did.  Nothing below releases the GIL before
    # the registry is updated.
    global _nogil_calls_blocked, _python_ids_registered
    _nogil_calls_blocked += 1
    try:
        _wait_for_nogil_calls()
        rc = blosc2_register_codec(&codec)
        if rc < 0:
            raise RuntimeError("Error while registering codec")

        if encoder and decoder:
            blosc2.ucodecs_registry[id] = (codec_name, encoder, decoder)
            _python_codec_ids[id] = _python_ids_registered = True
    finally:
        _nogil_calls_blocked -= 1


cdef int general_forward(const uint8_t* input_buffer, uint8_t* output_buffer, int32_t size,
                        uint8_t meta, blosc2_cparams* cparams, uint8_t id):
    cdef int nd = 1
    cdef np.npy_intp dims = size
    input = np.PyArray_SimpleNewFromData(nd, &dims, np.NPY_UINT8, <void*>input_buffer)
    output = np.PyArray_SimpleNewFromData(nd, &dims, np.NPY_UINT8, <void*>output_buffer)

    cdef blosc2_schunk *sc = <blosc2_schunk *> cparams.schunk
    if sc != NULL:
        schunk = blosc2.SChunk(_schunk=PyCapsule_New(sc, <char *> "blosc2_schunk*", NULL), _is_view=True)
    else:
        raise RuntimeError("Cannot apply user codec without an SChunk")
    blosc2.ufilters_registry[id][0](input, output, meta, schunk)

    return BLOSC2_ERROR_SUCCESS


cdef int general_backward(const uint8_t* input_buffer, uint8_t* output_buffer, int32_t size,
                            uint8_t meta, blosc2_dparams* dparams, uint8_t id):
    cdef int nd = 1
    cdef np.npy_intp dims = size
    input = np.PyArray_SimpleNewFromData(nd, &dims, np.NPY_UINT8, <void*>input_buffer)
    output = np.PyArray_SimpleNewFromData(nd, &dims, np.NPY_UINT8, <void*>output_buffer)

    cdef blosc2_schunk *sc = <blosc2_schunk *> dparams.schunk
    if sc != NULL:
        schunk = blosc2.SChunk(_schunk=PyCapsule_New(sc, <char *> "blosc2_schunk*", NULL), _is_view=True)
    else:
        raise RuntimeError("Cannot apply user filter without an SChunk")

    blosc2.ufilters_registry[id][1](input, output, meta, schunk)

    return BLOSC2_ERROR_SUCCESS


def register_filter(id, forward, backward, filter_name):
    if id < BLOSC2_USER_REGISTERED_FILTERS_START or id > BLOSC2_USER_REGISTERED_FILTERS_STOP:
        raise ValueError("`id` must be between ", BLOSC2_USER_REGISTERED_FILTERS_START,
                         " and ", BLOSC2_USER_REGISTERED_FILTERS_STOP)
    if (forward is None and backward is not None) or (forward is not None and backward is None):
        raise ValueError("both encoder and decoder must be given, or none")
    if forward is not None:
        _check_blosc_nthreads()

    cdef blosc2_filter filter
    memset(&filter, 0, sizeof(filter))
    filter.id = id
    if forward is None:
        filter.forward = NULL
    else:
        filter.forward = <blosc2_filter_forward_cb> general_forward
    if backward is None:
        filter.backward = NULL
    else:
        filter.backward = <blosc2_filter_backward_cb> general_backward
    if filter_name is None and not forward and not backward:
        raise ValueError("You need to pass the filter name or the forward and backward functions")
    if filter_name:
        filter_name_ = filter_name.encode() if isinstance(filter_name, str) else filter_name
        filter.name = <char *> malloc(strlen(filter_name_) + 1)
        strcpy(filter.name, filter_name_)

    # As in register_codec()
    global _nogil_calls_blocked, _python_ids_registered
    _nogil_calls_blocked += 1
    try:
        _wait_for_nogil_calls()
        rc = blosc2_register_filter(&filter)
        if rc < 0:
            raise RuntimeError("Error while registering filter")
        if forward and backward:
            blosc2.ufilters_registry[id] = (forward, backward)
            _python_filter_ids[id] = _python_ids_registered = True
    finally:
        _nogil_calls_blocked -= 1

cdef _check_rc(rc, message):
    # Before anything else: a Python callback may have failed in the C call that gave rc
    _raise_callback_error()
    if rc < 0:
        raise RuntimeError(message)


cdef c_bool _can_release_gil(blosc2_schunk *sc) except? False:
    """Whether decompressing from `sc` may run without the GIL, i.e. no Python callback can run on
    the way: no postfilter on its decompression context and no codec or filter registered from
    Python (any chunk could use one, whatever the super-chunk's own cparams say).  Never on wasm32,
    where releasing the GIL is known to give wrong results (see blosc2.set_releasegil)."""
    if blosc2.IS_WASM or blosc2.ucodecs_registry or blosc2.ufilters_registry:
        return False
    cdef blosc2_dparams dparams
    if sc.dctx == NULL or blosc2_ctx_get_dparams(sc.dctx, &dparams) < 0:
        return False
    return dparams.postfilter == NULL


# Kinds of key items in NDArray.get_basic_numpy() and get_basic_start_stop()
cdef enum:
    _KEY_INT
    _KEY_SLICE
    _KEY_NEWAXIS
    _KEY_ELLIPSIS
    _MAX_BASIC_KEY = 64  # longer keys (only possible with many None) take the general path
    _BASIC_READ_ATTEMPTS = 3

cdef object _np_integer = np.integer


@cython.no_gc_clear  # `source` must outlive the array: released only after __dealloc__
cdef class _ArrayOwner:
    """Frees an NDArray's b2nd array once both the NDArray and its SChunk view (NDArray.schunk) are
    gone.  The view holds this rather than the NDArray, which holds the view: that cycle would defer
    the free (and closing the file) to the cyclic GC."""
    cdef b2nd_array_t *array
    # What the array's memory points into: the base's owner for an expand_dims/squeeze view, the
    # buffer for ndarray_from_cframe(copy=False)
    cdef object source

    def __dealloc__(self):
        if self.array != NULL:
            _check_rc(b2nd_free(self.array), "Error while freeing the array")


cdef list _drop_masked(seq, mask):
    """The items of `seq` where `mask` is False."""
    return [x for x, m in zip(seq, mask) if not m]


cdef _full_rank_chunkshape(chunkshape, mask):
    """Chunks or blocks given for the result of a slice, which has no dims for those in `mask`, with
    1 inserted in those dims.  Other lengths go to compute_chunks_blocks() unchanged."""
    if chunkshape is None:
        return None
    chunkshape = list(chunkshape) if isinstance(chunkshape, (tuple, list)) else [chunkshape]
    if len(chunkshape) != len(mask) - sum(mask):
        return chunkshape
    kept = iter(chunkshape)
    return [1 if m else next(kept) for m in mask]


cdef class NDArray:
    cdef b2nd_array_t* array
    cdef readonly object _handle_lock
    cdef _ArrayOwner _owner

    def __init__(self, array, base=None):
        self._dtype = None
        self.array = <b2nd_array_t *> PyCapsule_GetPointer(array, <char *> "b2nd_array_t*")
        self._owner = _ArrayOwner()
        self._owner.array = self.array
        self.base = base # add reference to base if NDArray is a view
        # One handle lock per C super-chunk (see _handle_locked): expand_dims/squeeze views share
        # their base's, and the SChunk wrapper over the same super-chunk (blosc2.NDArray._schunk,
        # created before this runs) is switched to it.  The wrapper also keeps the C memory alive.
        schunk = getattr(self, "_schunk", None)
        if base is not None:
            self._handle_lock = (<NDArray?>base)._handle_lock
            self._owner.source = (<NDArray>base)._owner
        elif schunk is not None:
            self._handle_lock = (<SChunk?>schunk)._handle_lock
        else:
            self._handle_lock = _new_handle_lock()
        if schunk is not None:
            (<SChunk?>schunk)._handle_lock = self._handle_lock
            (<SChunk>schunk)._view_owner = self._owner

    @property
    def c_array(self):
        return <uintptr_t> self.array

    @property
    def shape(self) -> tuple[int]:
        return tuple([self.array.shape[i] for i in range(self.array.ndim)])

    @property
    def ext_shape(self):
        return tuple([self.array.extshape[i] for i in range(self.array.ndim)])

    @property
    def chunks(self):
        return tuple([self.array.chunkshape[i] for i in range(self.array.ndim)])

    @property
    def ext_chunks(self):
        return tuple([self.array.extchunkshape[i] for i in range(self.array.ndim)])

    @property
    def blocks(self):
        return tuple([self.array.blockshape[i] for i in range(self.array.ndim)])

    @property
    def ndim(self):
        return self.array.ndim

    @property
    def size(self):
        return self.array.nitems

    @property
    def chunksize(self):
        return self.array.chunknitems * self.array.sc.typesize

    @property
    def dtype(self):
        if self._dtype is not None:
            return self._dtype

        # Not in cache yet
        if self.array.dtype == NULL:
            return np.dtype(f"S{self.array.sc.typesize}")
        if self.array.dtype_format != B2ND_DEFAULT_DTYPE_FORMAT:
            raise ValueError("Only NumPy dtypes are supported")
        cdef char *bytes_dtype = self.array.dtype
        str_dtype = bytes_dtype.decode("utf-8")
        if str_dtype in ("<bfloat16", ">bfloat16"):
            if self.array.sc.typesize != 2:
                raise ValueError("Invalid BF16 element width")
            try:
                dtype = np.dtype(np.bfloat16)
            except AttributeError:
                from ml_dtypes import bfloat16
                dtype = np.dtype(bfloat16)
            self._dtype = dtype.newbyteorder(str_dtype[0])
            return self._dtype
        try:
            dtype = np.dtype(str_dtype)
        except (ValueError, TypeError):
            dtype = np.dtype(ast.literal_eval(str_dtype))
        self._dtype = dtype
        return dtype

    def get_slice_numpy(self, arr, key):
        start, stop = key

        cdef int64_t[B2ND_MAX_DIM] start_, stop_
        cdef int rc
        for i in range(self.ndim):
            start_[i] = start[i]
            stop_[i] = stop[i]
        # Waiting for the lock releases the GIL (RLock does that), so a holder that needs the
        # GIL back, e.g. for a Python postfilter, can finish.
        with self._handle_lock:
            rc = self._get_slice_cbuffer(arr, start_, stop_)
        _check_rc(rc, "Error while getting the buffer")

        return arr

    cdef Py_ssize_t _classify_basic_key(self, tuple items, char *kinds, int64_t *ints, Py_ssize_t *starts,
                                        Py_ssize_t *stops, c_bool setitem=False) except -2:
        """First pass of get_basic_numpy() and get_basic_start_stop() (`setitem`): classify the
        key items without looking at the shape.

        Fill kinds, ints, starts and stops (_MAX_BASIC_KEY entries) and return the number of
        items that index a dimension, or -1 if the key is not a basic one (or has too many).
        """
        cdef Py_ssize_t nkey = len(items)
        if nkey > _MAX_BASIC_KEY:
            return -1
        cdef Py_ssize_t i, step, nidx = 0
        cdef c_bool ellipsis = False
        for i in range(nkey):
            k = items[i]
            if k is None:
                if setitem:
                    return -1
                kinds[i] = _KEY_NEWAXIS
            elif PySlice_Check(k):
                try:
                    PySlice_Unpack(k, &starts[i], &stops[i], &step)
                except Exception:
                    return -1
                if step != 1:
                    return -1
                # __setitem__'s general path rejects some bool steps and bounds clamped by
                # PySlice_Unpack (beyond the index range): leave them all to it
                if setitem and (
                    PyBool_Check(k.step)
                    or starts[i] in (PY_SSIZE_T_MIN, PY_SSIZE_T_MAX)
                    or stops[i] == PY_SSIZE_T_MIN
                    or (stops[i] == PY_SSIZE_T_MAX and k.stop is not None)
                ):
                    return -1
                kinds[i] = _KEY_SLICE
                nidx += 1
            elif k is Ellipsis:
                if ellipsis:
                    return -1
                ellipsis = True
                kinds[i] = _KEY_ELLIPSIS
            # NumPy integers without __index__ (timedelta64) are no index for NumPy either
            elif (PyLong_Check(k) and not PyBool_Check(k)) or (
                isinstance(k, _np_integer) and PyIndex_Check(k)
            ):
                try:
                    ints[i] = k
                except Exception:  # e.g. beyond int64
                    return -1
                kinds[i] = _KEY_INT
                nidx += 1
            else:
                return -1
        return nidx if nidx <= self.array.ndim else -1

    def get_basic_start_stop(self, key):
        """Resolve a basic index key without None for __setitem__, else return None.

        For keys made of integers (Python or NumPy, not bools), slices with unit
        step and Ellipsis, follow shape changes made by another handle (SWMR) and
        return ``(start, stop, int_mask, shape)``: the region as lists, which
        dimensions are indexed with an integer, and NumPy's shape of the selection
        (a tuple without those dimensions).  Any other key, or one that does not fit
        the shape, gives None (the general path then raises the appropriate exception).
        """
        cdef tuple items = key if type(key) is tuple else (key,)
        cdef Py_ssize_t nkey = len(items)
        cdef char[_MAX_BASIC_KEY] kinds
        cdef int64_t[_MAX_BASIC_KEY] ints
        cdef Py_ssize_t[_MAX_BASIC_KEY] starts, stops
        cdef Py_ssize_t nidx = self._classify_basic_key(items, kinds, ints, starts, stops, True)
        if nidx < 0:
            return None
        cdef int64_t[B2ND_MAX_DIM] start_, stop_
        cdef c_bool[B2ND_MAX_DIM] int_dims
        with self._handle_lock:
            _check_rc(b2nd_refresh(self.array), "Error while refreshing the array")
            out_shape = self._resolve_basic_key(nkey, kinds, ints, starts, stops, nidx, start_, stop_,
                                                int_dims)
            if out_shape is None:
                return None
        cdef int ndim = self.array.ndim, j
        return ([start_[j] for j in range(ndim)], [stop_[j] for j in range(ndim)],
                tuple([int_dims[j] for j in range(ndim)]), tuple(out_shape))

    def get_basic_numpy(self, key):
        """Return ``self[key]`` as a NumPy array if *key* is a basic index, else None.

        Only keys made of integers (Python or NumPy, not bools), slices with unit
        step, Ellipsis and None are handled here, after following shape changes
        made by another handle (SWMR).  Any other key, and any key that is out of
        range or otherwise invalid, gives None, so that the caller can use the
        general indexing path, which also raises the appropriate exception.
        """
        cdef tuple items = key if type(key) is tuple else (key,)
        cdef Py_ssize_t nkey = len(items)
        cdef char[_MAX_BASIC_KEY] kinds
        cdef int64_t[_MAX_BASIC_KEY] ints
        cdef Py_ssize_t[_MAX_BASIC_KEY] starts, stops
        cdef Py_ssize_t nidx = self._classify_basic_key(items, kinds, ints, starts, stops)
        if nidx < 0:
            return None

        cdef int64_t[B2ND_MAX_DIM] start_, stop_
        cdef int64_t tick
        cdef int rc, attempt
        with self._handle_lock:
            # The read itself follows shape changes made by another handle (SWMR) before reading,
            # so a key resolved against the cached shape is right if the read did not find any.
            # This saves a second check of the file per read.  Otherwise (or if the key does not
            # fit the cached shape, or the read failed) follow the changes first and try again;
            # another handle can change the shape once more meanwhile, hence a few attempts.
            for attempt in range(_BASIC_READ_ATTEMPTS):
                if attempt > 0:
                    _check_rc(b2nd_refresh(self.array), "Error while refreshing the array")
                tick = self.array.last_tick
                out_shape = self._resolve_basic_key(nkey, kinds, ints, starts, stops, nidx, start_, stop_)
                if out_shape is None:
                    if attempt > 0:
                        return None
                    continue
                arr = np.empty(out_shape, dtype=self.dtype)
                rc = self._get_slice_cbuffer(arr, start_, stop_)
                if rc >= 0 and self.array.last_tick == tick:
                    return arr
        # Out of attempts: as the general path, return what the last read gave
        _check_rc(rc, "Error while getting the buffer")
        return arr

    def get_basic_into(self, np.ndarray out, key):
        """NDArray.read_into() for a basic index: decompress ``self[key]`` into the NumPy array
        `out` and return it, or return None if *key* is not a basic index.

        The data goes straight into `out` if it has the array's dtype and is a box of a C-order
        buffer (see _box_layout()); otherwise into a new C-contiguous array, which is returned
        instead for the caller to copy into `out`.  Keys are as in get_basic_numpy(), but without
        None; any other key, and any key that is out of range, gives None, so that the caller can
        use the general indexing path, which also raises the appropriate exception.  A selection
        of another shape than `out` raises ValueError.
        """
        cdef tuple items = key if type(key) is tuple else (key,)
        cdef Py_ssize_t nkey = len(items), i
        cdef char[_MAX_BASIC_KEY] kinds
        cdef int64_t[_MAX_BASIC_KEY] ints
        cdef Py_ssize_t[_MAX_BASIC_KEY] starts, stops
        cdef Py_ssize_t nidx = self._classify_basic_key(items, kinds, ints, starts, stops)
        if nidx < 0:
            return None
        for i in range(nkey):
            if kinds[i] == _KEY_NEWAXIS:
                return None

        cdef int64_t[B2ND_MAX_DIM] start_, stop_, buffershape_
        cdef c_bool[B2ND_MAX_DIM] int_dims
        cdef int64_t tick, buffersize = 0
        cdef int rc = 0, attempt
        cdef c_bool direct = False
        target = None
        with self._handle_lock:
            # As in get_basic_numpy(): a key resolved against the cached shape is right if the read
            # does not find shape changes made by another handle (SWMR); otherwise follow them and
            # try again.  Also follow them first if the selection does not have out's shape (they
            # may be why) or is empty (there is no read then).
            for attempt in range(_BASIC_READ_ATTEMPTS):
                if attempt > 0:
                    _check_rc(b2nd_refresh(self.array), "Error while refreshing the array")
                tick = self.array.last_tick
                out_shape = self._resolve_basic_key(nkey, kinds, ints, starts, stops, nidx, start_, stop_,
                                                    int_dims)
                if out_shape is None:
                    if attempt > 0:
                        return None
                    continue
                if tuple(out_shape) != (<object> out).shape:
                    if attempt > 0:
                        raise ValueError(f"out has shape {(<object> out).shape}, but the selection has "
                                         f"shape {tuple(out_shape)}")
                    continue
                if np.PyArray_SIZE(out) == 0:
                    if attempt > 0:
                        return out
                    continue
                if target is None:
                    direct = out.dtype == self.dtype and self._box_layout(out, int_dims, buffershape_,
                                                                          &buffersize)
                    target = out if direct else np.empty(out_shape, dtype=self.dtype)
                if direct:
                    rc = self._read_slice(start_, stop_, np.PyArray_DATA(out), buffershape_, buffersize, True)
                else:
                    rc = self._get_slice_cbuffer(target, start_, stop_)
                if rc >= 0 and self.array.last_tick == tick:
                    return target
        # Out of attempts: as the general path, return what the last read gave
        _check_rc(rc, "Error while getting the slice")
        return target

    cdef _resolve_basic_key(self, Py_ssize_t nkey, const char *kinds, const int64_t *ints,
                            const Py_ssize_t *starts, const Py_ssize_t *stops, Py_ssize_t nidx,
                            int64_t *start_, int64_t *stop_, c_bool *int_dims=NULL):
        """Resolve a key classified by _classify_basic_key() against the cached shape.

        Fill start_ and stop_ (and int_dims, which dimensions are indexed with an integer, if
        given) and return the shape of the result, or None if the key does not fit the shape.
        """
        cdef int64_t n, idx
        cdef Py_ssize_t i, start, stop
        cdef int dim = 0
        out_shape = []
        for i in range(nkey):
            if kinds[i] == _KEY_NEWAXIS:
                out_shape.append(1)
                continue
            if kinds[i] == _KEY_ELLIPSIS:
                dim = self._whole_dims(dim, self.array.ndim - nidx, start_, stop_, int_dims, out_shape)
                continue
            n = self.array.shape[dim]
            if kinds[i] == _KEY_INT:
                idx = ints[i]
                if idx < 0:
                    idx += n
                if idx < 0 or idx >= n:
                    return None
                start_[dim] = idx
                stop_[dim] = idx + 1
            else:
                if n > PY_SSIZE_T_MAX:
                    return None
                start = starts[i]
                stop = stops[i]
                PySlice_AdjustIndices(<Py_ssize_t> n, &start, &stop, 1)
                if start >= stop:
                    start = stop = 0
                start_[dim] = start
                stop_[dim] = stop
                out_shape.append(stop - start)
            if int_dims != NULL:
                int_dims[dim] = kinds[i] == _KEY_INT
            dim += 1
        # The dimensions after the key (none if it has an ellipsis)
        self._whole_dims(dim, self.array.ndim - dim, start_, stop_, int_dims, out_shape)
        return out_shape

    cdef int _whole_dims(self, int dim, int count, int64_t *start_, int64_t *stop_, c_bool *int_dims,
                         list out_shape):
        """Select `count` whole dimensions from `dim` on for _resolve_basic_key(); return the next."""
        cdef int64_t n
        cdef int j
        for j in range(count):
            n = self.array.shape[dim]
            start_[dim] = 0
            stop_[dim] = n
            if int_dims != NULL:
                int_dims[dim] = False
            out_shape.append(n)
            dim += 1
        return dim

    cdef int _get_slice_cbuffer(self, arr, int64_t *start_, int64_t *stop_) except? -9999:
        # The caller holds self._handle_lock; returns the rc of b2nd_get_slice_cbuffer()
        cdef int64_t[B2ND_MAX_DIM] buffershape_
        cdef int i
        for i in range(self.array.ndim):
            buffershape_[i] = stop_[i] - start_[i]

        cdef Py_buffer view
        cdef int rc = 0
        PyObject_GetBuffer(arr, &view, PyBUF_SIMPLE)
        try:
            rc = self._read_slice(start_, stop_, view.buf, buffershape_, view.len, False)
        finally:
            PyBuffer_Release(&view)
        return rc

    cdef int _read_slice(self, int64_t *start_, int64_t *stop_, void *buf, int64_t *buffershape_,
                         int64_t buffersize, c_bool into) except? -9999:
        """b2nd_get_slice_cbuffer(), or b2nd_get_slice_cbuffer_into() if `into`; returns its rc.
        The caller holds self._handle_lock. The decompression runs without the GIL when no Python
        callback can run on the way, so that threads reading other arrays (or other handles of the
        same file) run in parallel; everything else that uses this super-chunk holds the lock
        meanwhile."""
        cdef int rc
        if _nogil_enter(_can_release_gil(self.array.sc)):
            with nogil:
                if into:
                    rc = b2nd_get_slice_cbuffer_into(self.array, start_, stop_, buf, buffershape_, buffersize)
                else:
                    rc = b2nd_get_slice_cbuffer(self.array, start_, stop_, buf, buffershape_, buffersize)
            _nogil_exit()
        elif into:
            rc = b2nd_get_slice_cbuffer_into(self.array, start_, stop_, buf, buffershape_, buffersize)
        else:
            rc = b2nd_get_slice_cbuffer(self.array, start_, stop_, buf, buffershape_, buffersize)
        if rc < 0:
            # The callers retry failed reads, which must not run with a callback's exception set
            _raise_callback_error()
        return rc

    cdef c_bool _box_layout(self, np.ndarray out, const c_bool *int_dims, int64_t *buffershape_,
                            int64_t *buffersize):
        """Whether `out`, of the shape of a selection whose integer-indexed dimensions are
        `int_dims`, is a box of a C-order buffer that starts at out's first item; if so, fill that
        buffer's shape and its size in bytes from there (for b2nd_get_slice_cbuffer_into()).
        Integer-indexed dimensions and the others of length 1 are size-1 axes of the box, whose
        strides do not matter. Of the longer ones, the innermost must be contiguous, and every
        other one's stride a whole multiple of the next one's that spans at least that one's
        length."""
        cdef np.npy_intp *shape = np.PyArray_DIMS(out)
        cdef np.npy_intp *strides = np.PyArray_STRIDES(out)
        cdef int64_t itemsize = np.PyArray_ITEMSIZE(out)
        cdef int64_t[B2ND_MAX_DIM] lens, steps
        cdef int64_t size = itemsize
        cdef int ndim = self.array.ndim, d, j = 0, inner = -1
        for d in range(ndim):
            if int_dims[d]:
                lens[d] = 1
                steps[d] = 0
            else:
                lens[d] = shape[j]
                steps[d] = strides[j]
                j += 1
            buffershape_[d] = lens[d]
        for d in range(ndim - 1, -1, -1):  # the long dimensions, innermost first
            if lens[d] <= 1:
                continue
            if inner < 0:
                if steps[d] != itemsize or itemsize <= 0:
                    return False
            elif steps[d] % steps[inner] != 0 or steps[d] // steps[inner] < lens[inner]:
                return False
            else:
                buffershape_[inner] = steps[d] // steps[inner]
            size += (lens[d] - 1) * steps[d]
            inner = d
        buffersize[0] = size
        return True

    @_handle_locked
    def get_1d_span_numpy(self, arr, int64_t nchunk, int32_t start, int32_t nitems, int nthreads=0):
        if self.ndim != 1:
            raise ValueError("get_1d_span_numpy is only supported for 1-D arrays")
        if nchunk < 0 or nchunk >= self.array.sc.nchunks:
            raise IndexError("chunk index out of range")
        if start < 0 or nitems < 0:
            raise ValueError("start and nitems must be >= 0")
        if nthreads < 0 or nthreads > 32767:
            raise ValueError("span nthreads must be between 0 and 32767")
        if start + nitems > self.array.chunknitems:
            raise ValueError("requested span exceeds chunk size")

        cdef uint8_t *chunk = NULL
        cdef c_bool needs_free
        cdef int32_t chunk_nbytes
        cdef int32_t chunk_cbytes
        cdef int32_t block_nbytes
        cdef blosc2_context *dctx
        cdef Py_buffer view
        cdef int rc
        cdef int32_t lazychunk_cbytes
        cdef int32_t want_nbytes
        # Postfilters need the GIL too, even when no Python codec/filter IDs are registered.
        cdef c_bool can_release_gil = _can_release_gil(self.array.sc)

        lazychunk_cbytes = blosc2_schunk_get_lazychunk(self.array.sc, nchunk, &chunk, &needs_free)
        if lazychunk_cbytes < 0:
            raise RuntimeError("Error while getting the lazy chunk")

        rc = blosc2_cbuffer_sizes(chunk, &chunk_nbytes, &chunk_cbytes, &block_nbytes)
        if rc < 0:
            if needs_free:
                free(chunk)
            raise RuntimeError("Error while getting compressed buffer sizes")
        if start + nitems > chunk_nbytes // self.array.sc.typesize:
            if needs_free:
                free(chunk)
            raise ValueError("requested span exceeds decoded chunk size")

        PyObject_GetBuffer(arr, &view, PyBUF_SIMPLE)
        if view.len < nitems * self.array.sc.typesize:
            PyBuffer_Release(&view)
            if needs_free:
                free(chunk)
            raise ValueError("destination buffer is smaller than the requested decoded span")

        # A Blosc2 decompression context is mutable.  This method is used by
        # the indexing planner from several Python workers, so it must not
        # borrow the SChunk's shared context.  It still needs to be
        # associated with the SChunk (not just BLOSC2_DPARAMS_DEFAULTS),
        # since some codecs/filters resolve per-schunk state (e.g.
        # dictionaries) through dparams.schunk during decompression.
        cdef blosc2_dparams dparams = dereference(self.array.sc.storage.dparams)
        # Small bounded-reader spans should not repeatedly start large worker
        # teams. Zero preserves the existing caller/storage decompression policy.
        if nthreads:
            dparams.nthreads = nthreads
        # Python codecs, filters and postfilters need the GIL, on this thread.
        if not can_release_gil:
            dparams.nthreads = 1
        dparams.schunk = self.array.sc
        dparams.typesize = self.array.sc.typesize
        dctx = blosc2_create_dctx(dparams)
        if dctx == NULL:
            PyBuffer_Release(&view)
            if needs_free:
                free(chunk)
            raise RuntimeError("Could not create decompression context")
        # Read in bytes. An index summary over a
        # <U32 column is a 257-byte record, so in element units every such sidecar
        # decoded to garbage and the index pruned away every candidate.
        # For lazy chunks, blosc2_cbuffer_sizes() only reports the header cbytes.
        # The getitem entry points need the full lazy chunk size returned by
        # blosc2_schunk_get_lazychunk().
        want_nbytes = nitems * self.array.sc.typesize
        # This invocation owns its context, chunk reference and destination;
        # release the GIL so independent bounded graph readers can decompress
        # concurrently instead of serializing all native source callbacks
        # (unless a Python callback can run, see above).
        if _nogil_enter(can_release_gil):
            with nogil:
                rc = blosc2_getitem_bytes_ctx(dctx, chunk, lazychunk_cbytes,
                                              start * self.array.sc.typesize, want_nbytes,
                                              view.buf, view.len)
            _nogil_exit()
        else:
            rc = blosc2_getitem_bytes_ctx(dctx, chunk, lazychunk_cbytes,
                                          start * self.array.sc.typesize, want_nbytes,
                                          view.buf, view.len)
        blosc2_free_ctx(dctx)
        PyBuffer_Release(&view)
        if needs_free:
            free(chunk)
        _check_rc(rc, "Error while decoding the requested span")
        if rc != want_nbytes:
            # A short read used to pass silently and leave the tail of the
            # destination uninitialised.
            raise RuntimeError(
                f"decoded {rc} bytes for the requested span, expected {want_nbytes}"
            )

        return arr

    @_handle_locked
    def get_sparse_numpy(self, arr, coords):
        cdef np.ndarray[np.int64_t, ndim=1, mode="c"] coords_ = np.ascontiguousarray(coords, dtype=np.int64)
        cdef Py_buffer view
        cdef int64_t ncoords = coords_.shape[0]
        cdef int rc

        PyObject_GetBuffer(arr, &view, PyBUF_SIMPLE)
        if view.len < ncoords * self.array.sc.typesize:
            PyBuffer_Release(&view)
            raise ValueError("destination buffer is smaller than the requested sparse selection")

        rc = b2nd_get_sparse_cbuffer(self.array, ncoords, <const int64_t *> coords_.data,
                                     <void *> view.buf, view.len)
        PyBuffer_Release(&view)
        _check_rc(rc, "Error while getting the sparse selection")
        return arr

    cdef _check_oindex_buffer(self, arr, key, str role):
        """Raise ValueError if the buffer of `arr` (the `role` "destination" or "source" in the
        message) cannot hold the orthogonal selection `key`.

        The C copy moves typesize bytes per item, but an array's dtype can have smaller items:
        arrays that c-blosc2 2.7-2.16 wrote without a dtype store "|u1" whatever the typesize,
        or the dtype string is damaged.  A buffer allocated for the dtype is too small then.
        """
        cdef int64_t typesize = self.array.sc.typesize
        nbytes = typesize  # a Python int: it cannot wrap around for huge selections
        for k in key:
            nbytes *= len(k)
        cdef Py_buffer view
        PyObject_GetBuffer(arr, &view, PyBUF_SIMPLE)
        cdef Py_ssize_t buflen = view.len
        PyBuffer_Release(&view)
        if buflen < nbytes:
            msg = (f"{role} buffer is smaller than the requested orthogonal selection "
                   f"({buflen} < {nbytes} bytes)")
            itemsize = getattr(arr, "itemsize", typesize)
            if itemsize != typesize:
                msg += f": its itemsize is {itemsize}, but the array's typesize is {typesize}"
            raise ValueError(msg)

    @_handle_locked
    def get_oindex_numpy(self, arr, key):
        """
        Orthogonal indexing. Key is a tuple of lists of integer indices.
        """
        if len(key) != self.array.ndim:
            raise ValueError(f"Key must have {self.array.ndim} dimensions, got {len(key)}.")
        self._check_oindex_buffer(arr, key, "destination")
        cdef int64_t[B2ND_MAX_DIM] buffershape_
        cdef int64_t** key_
        cdef int64_t buffersize_ = self.array.sc.typesize
        cdef int64_t[B2ND_MAX_DIM] sel_size

        cdef Py_buffer buf
        cdef int rc
        # calloc: the finally frees every entry, also the ones not allocated yet
        key_ = <int64_t**> calloc(len(key), sizeof(int64_t *))
        try:
            for i in range(self.array.ndim):
                buffershape_[i] = len(key[i])
                buffersize_ *= buffershape_[i]
                sel_size[i] = len(key[i])
                key_[i] = <int64_t *> malloc(sel_size[i] * sizeof(int64_t))
                for j in range(len(key[i])):
                    key_[i][j] = key[i][j]

            PyObject_GetBuffer(arr, &buf, PyBUF_SIMPLE)
            rc = b2nd_get_orthogonal_selection(self.array, key_, sel_size, buf.buf,
                                               buffershape_, buffersize_)
            PyBuffer_Release(&buf)
            _check_rc(rc, "Error while getting orthogonal selection")
        finally:
            for i in range(len(key)):
                free(key_[i])  # Free the allocated memory for each key
            free(key_)
        return arr

    @_handle_locked
    def set_oindex_numpy(self, key, arr):
        """
        Orthogonal indexing. Set elements of self with arr using key.
        """
        if len(key) != self.array.ndim:
            raise ValueError(f"Key must have {self.array.ndim} dimensions, got {len(key)}.")
        self._check_oindex_buffer(arr, key, "source")
        cdef int64_t[B2ND_MAX_DIM] buffershape_
        cdef int64_t** key_
        cdef int64_t buffersize_ = self.array.sc.typesize
        cdef int64_t[B2ND_MAX_DIM] sel_size

        cdef Py_buffer buf
        cdef int rc
        # calloc: the finally frees every entry, also the ones not allocated yet
        key_ = <int64_t**> calloc(len(key), sizeof(int64_t *))
        try:
            for i in range(self.array.ndim):
                buffershape_[i] = len(key[i])
                buffersize_ *= buffershape_[i]
                sel_size[i] = len(key[i])
                key_[i] = <int64_t *> malloc(sel_size[i] * sizeof(int64_t))
                for j in range(len(key[i])):
                    key_[i][j] = key[i][j]

            PyObject_GetBuffer(arr, &buf, PyBUF_SIMPLE)
            rc = b2nd_set_orthogonal_selection(self.array, key_, sel_size, buf.buf,
                                               buffershape_, buffersize_)
            PyBuffer_Release(&buf)
            _check_rc(rc, "Error while getting orthogonal selection")
        finally:
            for i in range(len(key)):
                free(key_[i])  # Free the allocated memory for each key
            free(key_)
        return arr


    @_handle_locked
    def get_slice(self, key, mask, **kwargs):
        """The slice from `key` (start, stop) as a new array without the dims in `mask` (those
        indexed by an int, which have length 1)."""
        start, stop = key
        shape = tuple(sp - st for sp, st in zip(stop, start))
        chunks, blocks = blosc2.compute_chunks_blocks(
            shape, _full_rank_chunkshape(kwargs.pop("chunks", None), mask),
            _full_rank_chunkshape(kwargs.pop("blocks", None), mask), self.dtype)
        drop_dims = any(mask)
        if drop_dims:
            # Chunk and block 1 in the dropped dims: then the chunks of the slice are chunks of the result
            chunks = [1 if m else c for c, m in zip(chunks, mask)]
            blocks = [1 if m else b for b, m in zip(blocks, mask)]
        cdef int64_t[B2ND_MAX_DIM] start_, stop_
        for i in range(self.ndim):
            start_[i] = start[i]
            stop_[i] = stop[i]

        # Without dims to drop, the slice is the result.  Else the slice is built in memory and its
        # chunks are moved into the result (b2nd_squeeze_index() would give a view that needs the
        # slice to be kept alive).
        slice_kwargs = kwargs
        if drop_dims:
            slice_kwargs = {k: kwargs[k] for k in ("cparams", "dparams") if k in kwargs}
            slice_kwargs["contiguous"] = False  # not a frame: the chunks are in sc.data
        # shape will be overwritten by get_slice
        cdef _B2ndContext ctx = create_b2nd_context(shape, chunks, blocks, self.dtype, slice_kwargs)
        if ctx.ptr == NULL:
            raise RuntimeError("Error while creating the context")
        cdef b2nd_array_t *sliced = NULL
        _check_rc(b2nd_get_slice(ctx.ptr, &sliced, self.array, start_, stop_), "Error while getting the slice")
        if not drop_dims:
            return blosc2.NDArray(_schunk=PyCapsule_New(sliced.sc, <char *> "blosc2_schunk*", NULL),
                                  _array=PyCapsule_New(sliced, <char *> "b2nd_array_t*", NULL))

        cdef NDArray result
        cdef int64_t nchunk
        try:
            result = empty(_drop_masked(shape, mask), _drop_masked(chunks, mask),
                           _drop_masked(blocks, mask), self.dtype, **kwargs)
            # The result owns each chunk after a successful update (in memory: no copy, no allocation)
            for nchunk in range(sliced.sc.nchunks):
                _check_rc(blosc2_schunk_update_chunk(result.array.sc, nchunk, sliced.sc.data[nchunk], False),
                          "Error while moving the sliced array")
                sliced.sc.data[nchunk] = NULL
        finally:
            b2nd_free(sliced)  # cannot fail; must not raise here
        return result

    @_handle_locked
    def set_slice(self, key, ndarray):
        ndim = self.ndim
        start, stop = key
        cdef int64_t[B2ND_MAX_DIM] buffershape_, start_, stop_
        for i in range(ndim):
            start_[i] = start[i]
            stop_[i] = stop[i]
            buffershape_[i] = stop[i] - start[i]

        cdef Py_buffer buf
        PyObject_GetBuffer(ndarray, &buf, PyBUF_SIMPLE)
        cdef int rc = b2nd_set_slice_cbuffer(buf.buf, buffershape_, buf.len, start_, stop_, self.array)
        PyBuffer_Release(&buf)
        _check_rc(rc, "Error while setting the slice")

        return self

    @_handle_locked
    def tobytes(self):
        buffersize = self.size * self.array.sc.typesize
        buffer = bytes(buffersize)
        _check_rc(b2nd_to_cbuffer(self.array, <void *> <char *> buffer, buffersize),
                  "Error while filling the buffer")

        return buffer

    @_handle_locked
    def to_cframe(self):
        return schunk_to_cframe(self.array.sc, False)

    @_handle_locked
    def copy(self, dtype, **kwargs):
        chunks = kwargs.pop("chunks", self.chunks)
        blocks = kwargs.pop("blocks", self.blocks)
        kwargs["contiguous"] =  kwargs.get("contiguous", self.array.sc.storage.contiguous)

        chunks, blocks = blosc2.compute_chunks_blocks(self.shape, chunks, blocks, dtype, **kwargs)
        cdef _B2ndContext ctx = create_b2nd_context(self.shape, chunks, blocks, dtype, kwargs)
        if ctx.ptr == NULL:
            raise RuntimeError("Error while creating the context")

        cdef b2nd_array_t *array
        _check_rc(b2nd_copy(ctx.ptr, self.array, &array),
                  "Error while copying the array")

        ndarray = blosc2.NDArray(_schunk=PyCapsule_New(array.sc, <char *> "blosc2_schunk*", NULL),
                                 _array=PyCapsule_New(array, <char *> "b2nd_array_t*", NULL))

        return ndarray

    @_handle_locked
    def resize(self, new_shape):
        cdef int64_t new_shape_[B2ND_MAX_DIM]
        for i, s in enumerate(new_shape):
            new_shape_[i] = s
        _check_rc(b2nd_resize(self.array, new_shape_, NULL),
                  "Error while resizing the array")

    @_handle_locked
    def refresh(self):
        cdef int rc = b2nd_refresh(self.array)
        _check_rc(rc, "Error while refreshing the array")
        return rc == 1

    def as_ffi_ptr(self):
        return PyCapsule_New(self.array, <char *> "b2nd_array_t*", NULL)

    cdef udf_udata *_fill_udf_udata(self, func_id, inputs):
        cdef udf_udata *udata = <udf_udata *> malloc(sizeof(udf_udata))
        udata.py_func = <char *> malloc(strlen(func_id) + 1)
        strcpy(udata.py_func, func_id)
        udata.inputs_id = id(inputs)
        udata.output_cdtype = np.dtype(self.dtype).num
        udata.array = self.array
        # Save these in udf_udata to avoid computing them for each block
        for i in range(self.array.ndim):
            udata.chunks_in_array[i] = udata.array.extshape[i] // udata.array.chunkshape[i]
            udata.blocks_in_chunk[i] = udata.array.extchunkshape[i] // udata.array.blockshape[i]

        return udata

    @_handle_locked
    def _set_pref_udf(self, func, inputs_id):
        if self.array.sc.storage.cparams.nthreads > 1:
            raise AttributeError("compress `nthreads` must be 1 when assigning a prefilter")

        func_id = func.__name__
        blosc2.prefilter_funcs[func_id] = func
        func_id = func_id.encode("utf-8") if isinstance(func_id, str) else func_id

        # Set prefilter
        cdef blosc2_cparams* cparams = self.array.sc.storage.cparams
        cparams.prefilter = <blosc2_prefilter_fn> general_udf_prefilter

        cdef blosc2_prefilter_params* preparams = <blosc2_prefilter_params *> calloc(1, sizeof(blosc2_prefilter_params))
        preparams.user_data = self._fill_udf_udata(func_id, inputs_id)
        cparams.preparams = preparams
        _check_cparams(cparams)

        blosc2_free_ctx(self.array.sc.cctx)
        self.array.sc.cctx = blosc2_create_cctx(dereference(cparams))
        if self.array.sc.cctx == NULL:
            raise RuntimeError("Could not create compression context")

    @_handle_locked
    def _set_postf_udf(self, func, inputs_id):
        if self.array.sc.storage.dparams.nthreads > 1:
            raise AttributeError("decompress `nthreads` must be 1 when assigning a postfilter")

        func_id = func.__name__
        blosc2.postfilter_funcs[func_id] = func
        func_id = func_id.encode("utf-8") if isinstance(func_id, str) else func_id

        # Set postfilter
        cdef blosc2_dparams *dparams = self.array.sc.storage.dparams
        dparams.postfilter = <blosc2_postfilter_fn> general_udf_postfilter
        # Fill postparams
        cdef blosc2_postfilter_params *postparams = <blosc2_postfilter_params *> malloc(
            sizeof(blosc2_postfilter_params))
        postparams.user_data = self._fill_udf_udata(func_id,inputs_id)
        dparams.postparams = postparams
        _check_dparams(dparams, self.array.sc.storage.cparams)

        if self.array.sc.dctx != NULL:
            # Freeing NULL context can lead to segmentation fault
            blosc2_free_ctx(self.array.sc.dctx)
        self.array.sc.dctx = blosc2_create_dctx(dereference(dparams))
        if self.array.sc.dctx == NULL:
            raise RuntimeError("Could not create decompression context")


cdef class _B2ndContext:
    """A b2nd context, freed with this object, and what it points to: the dparams and the metalayer
    names and contents (b2nd_create_ctx() copies the storage struct and the cparams only)."""
    cdef b2nd_context_t *ptr
    cdef blosc2_dparams dparams
    cdef blosc2_metalayer metalayers[B2ND_MAX_METALAYERS]
    cdef int nmetalayers

    def __dealloc__(self):
        cdef int i
        if self.ptr != NULL:
            b2nd_free_ctx(self.ptr)
        for i in range(self.nmetalayers):
            free(self.metalayers[i].name)
            free(self.metalayers[i].content)


cdef _B2ndContext create_b2nd_context(shape, chunks, blocks, dtype, kwargs):
    if isinstance(dtype, list) and len(dtype) > 0 and isinstance(dtype[0], tuple):
        # Extract just the field names and basic dtype info
        fields = []
        for field in dtype:
            name = field[0]
            field_dtype = field[1]

            # Handle different field formats:
            # 1. ('name', ('|S10', {'h5py_encoding': 'ascii'})) - h5py style
            # 2. ('name', '<i4') - standard NumPy style
            # 3. ('name', '<i4', (shape,)) - NumPy with shape info

            if isinstance(field_dtype, tuple) and len(field_dtype) > 0:
                # h5py nested representation with metadata dict
                field_dtype = field_dtype[0]

            # Check if we have shape information as third element
            if len(field) > 2 and field[2] is not None:
                # Include the shape information
                fields.append((name, field_dtype, field[2]))
            else:
                fields.append((name, field_dtype))

        dtype = np.dtype(fields)
    else:
        dtype = np.dtype(dtype)

    typesize = dtype.itemsize
    if 'cparams' in kwargs:
        kwargs['cparams']['typesize'] = typesize
    else:
        kwargs['cparams'] = {'typesize': typesize} # last filter is shuffle
        if isinstance(dtype, np.dtypes.StrDType) or dtype == np.str_:
            kwargs['cparams']['filters'] = [blosc2.Filter.NOFILTER] * 5 + [blosc2.Filter.SHUFFLE]
            kwargs['cparams']['filters_meta'] = [0] * 5 + [4] # unicode char bytesize
    if dtype.name == "bfloat16":
        little = np.little_endian if dtype.byteorder in ("=", "|") else dtype.byteorder == "<"
        str_dtype = "<bfloat16" if little else ">bfloat16"
    elif dtype.kind == 'V':
        str_dtype = str(dtype)
    else:
        str_dtype = dtype.str
    str_dtype = str_dtype.encode("utf-8") if isinstance(str_dtype, str) else str_dtype

    urlpath = kwargs.get("urlpath")
    if 'contiguous' not in kwargs:
        # Make contiguous true for disk, else sparse (for in-memory performance)
        kwargs['contiguous'] = False if urlpath is None else True

    if urlpath is not None:
        if isinstance(urlpath, pathlib.PurePath):
            urlpath = str(urlpath)
        _urlpath = urlpath.encode() if isinstance(urlpath, str) else urlpath
        kwargs["urlpath"] = _urlpath

    if kwargs.get("mmap_mode") is not None:
        kwargs["mode"] = mode_from_mmap_mode(kwargs["mmap_mode"])

    mode = kwargs.get("mode", "a")
    if kwargs is not None:
        if mode == "w":
            blosc2.remove_urlpath(urlpath)
        elif mode == "r" and urlpath is not None:
            raise ValueError("NDArray must already exist")

    # Create storage
    cdef _B2ndContext ctx = _B2ndContext.__new__(_B2ndContext)
    cdef blosc2_storage storage
    cdef blosc2_cparams cparams = BLOSC2_CPARAMS_DEFAULTS  # create_cparams_from_kwargs() leaves some fields alone
    storage.cparams = &cparams
    storage.dparams = &ctx.dparams
    create_storage(&storage, kwargs)

    # Shapes
    ndim = len(shape)
    cdef int64_t[B2ND_MAX_DIM] shape_
    cdef int32_t[B2ND_MAX_DIM] chunkshape
    cdef int32_t[B2ND_MAX_DIM] blockshape
    for i in range(ndim):
        chunkshape[i] = chunks[i]
        blockshape[i] = blocks[i]
        shape_[i] = shape[i]

    # Metalayers
    meta = kwargs.get('meta', None)

    if meta is None:
        ctx.ptr = b2nd_create_ctx(&storage, len(shape), shape_, chunkshape, blockshape, str_dtype,
                                  B2ND_DEFAULT_DTYPE_FORMAT, NULL, 0)
    else:
        nmetalayers = len(meta)
        if nmetalayers > B2ND_MAX_METALAYERS:
            raise ValueError(f"An NDArray can have at most {B2ND_MAX_METALAYERS} metalayers, got {nmetalayers}")
        for i, (name, content) in enumerate(meta.items()):
            name2 = name.encode("utf-8") if isinstance(name, str) else name # do a copy
            ctx.metalayers[i].name = strdup(name2)
            ctx.metalayers[i].content = NULL
            ctx.nmetalayers = i + 1  # freed with ctx from here on
            content = packb(content, default=encode_tuple, strict_types=True, use_bin_type=True)
            ctx.metalayers[i].content = <uint8_t *> malloc(len(content))
            memcpy(ctx.metalayers[i].content, <uint8_t *> content, len(content))
            ctx.metalayers[i].content_len = len(content)

        ctx.ptr = b2nd_create_ctx(&storage, len(shape), shape_, chunkshape, blockshape, str_dtype,
                                  B2ND_DEFAULT_DTYPE_FORMAT, ctx.metalayers, nmetalayers)
    return ctx


def uninit(shape, chunks, blocks, dtype, **kwargs):
    cdef _B2ndContext ctx = create_b2nd_context(shape, chunks, blocks, dtype, kwargs)
    if ctx.ptr == NULL:
        raise RuntimeError("Error while creating the context")

    cdef b2nd_array_t *array
    _check_rc(b2nd_uninit(ctx.ptr, &array), "Could not build uninit array")
    ndarray = blosc2.NDArray(_schunk=PyCapsule_New(array.sc, <char *> "blosc2_schunk*", NULL),
                             _array=PyCapsule_New(array, <char *> "b2nd_array_t*", NULL))
    ndarray._schunk.mode = kwargs.get("mode", "a")

    return ndarray


def nans(shape, chunks, blocks, dtype, **kwargs):
    cdef _B2ndContext ctx = create_b2nd_context(shape, chunks, blocks, dtype, kwargs)
    if ctx.ptr == NULL:
        raise RuntimeError("Error while creating the context")

    cdef b2nd_array_t *array
    _check_rc(b2nd_nans(ctx.ptr, &array), "Could not build nans array")
    ndarray = blosc2.NDArray(_schunk=PyCapsule_New(array.sc, <char *> "blosc2_schunk*", NULL),
                             _array=PyCapsule_New(array, <char *> "b2nd_array_t*", NULL))
    ndarray._schunk.mode = kwargs.get("mode", "a")

    return ndarray


def empty(shape, chunks, blocks, dtype, **kwargs):
    cdef _B2ndContext ctx = create_b2nd_context(shape, chunks, blocks, dtype, kwargs)
    if ctx.ptr == NULL:
        raise RuntimeError("Error while creating the context")

    cdef b2nd_array_t *array
    _check_rc(b2nd_empty(ctx.ptr, &array), "Could not build empty array")
    ndarray = blosc2.NDArray(_schunk=PyCapsule_New(array.sc, <char *> "blosc2_schunk*", NULL),
                             _array=PyCapsule_New(array, <char *> "b2nd_array_t*", NULL))
    ndarray._schunk.mode = kwargs.get("mode", "a")

    return ndarray


def _repeat_bytes(shape, chunks, blocks, bytes pattern):
    cdef _B2ndContext ctx = create_b2nd_context(shape, chunks, blocks, np.dtype("uint8"), {})
    cdef b2nd_array_t *array
    _check_rc(b2nd_repeat_bytes(ctx.ptr, &array, pattern, len(pattern)), "Could not repeat byte pattern")
    return blosc2.NDArray(_schunk=PyCapsule_New(array.sc, <char *> "blosc2_schunk*", NULL),
                          _array=PyCapsule_New(array, <char *> "b2nd_array_t*", NULL))


def _generate(shape, chunks, blocks, dtype, MenudetArtifactHandle handle, diagonal, bint flat=False, **kwargs):
    cdef _B2ndContext ctx = create_b2nd_context(shape, chunks, blocks, dtype, kwargs)
    cdef b2nd_array_t *array = NULL
    cdef int64_t k
    cdef const int64_t *offset = NULL
    cdef int rc
    if diagonal is not None:
        k = diagonal
        offset = &k
    if _nogil_enter(not blosc2.IS_WASM and not blosc2.ucodecs_registry and not blosc2.ufilters_registry):
        with nogil:
            rc = b2_generate(ctx.ptr, &array, handle._handle, offset, flat)
        _nogil_exit()
    else:
        rc = b2_generate(ctx.ptr, &array, handle._handle, offset, flat)
    _check_rc(rc, "Could not materialize generator")
    result = blosc2.NDArray(_schunk=PyCapsule_New(array.sc, <char *> "blosc2_schunk*", NULL),
                            _array=PyCapsule_New(array, <char *> "b2nd_array_t*", NULL))
    result._schunk.mode = kwargs.get("mode", "a")
    return result


def _affine(shape, chunks, blocks, dtype, start, step, *, diagonal=False, bytes value=None, **kwargs):
    cdef _B2ndContext ctx = create_b2nd_context(shape, chunks, blocks, dtype, kwargs)
    if ctx.ptr == NULL:
        raise RuntimeError("Error while creating the context")
    cdef b2nd_array_t *array
    if value is not None:
        _check_rc(b2nd_diagonal(ctx.ptr, &array, start, <const char *>value, len(value)), "Could not create diagonal")
    elif diagonal:
        _check_rc(b2nd_eye(ctx.ptr, &array, start), "Could not create diagonal")
    elif dtype.kind in "biu":
        _check_rc(b2nd_integer_affine(ctx.ptr, &array, start, step), "Could not create integer ramp")
    else:
        _check_rc(b2nd_affine(ctx.ptr, &array, start, step), "Could not create ramp")
    result = blosc2.NDArray(_schunk=PyCapsule_New(array.sc, <char *> "blosc2_schunk*", NULL),
                            _array=PyCapsule_New(array, <char *> "b2nd_array_t*", NULL))
    result._schunk.mode = kwargs.get("mode", "a")
    return result


def zeros(shape, chunks, blocks, dtype, **kwargs):
    cdef _B2ndContext ctx = create_b2nd_context(shape, chunks, blocks, dtype, kwargs)
    if ctx.ptr == NULL:
        raise RuntimeError("Error while creating the context")

    cdef b2nd_array_t *array
    _check_rc(b2nd_zeros(ctx.ptr, &array), "Could not build zeros array")
    ndarray = blosc2.NDArray(_schunk=PyCapsule_New(array.sc, <char *> "blosc2_schunk*", NULL),
                             _array=PyCapsule_New(array, <char *> "b2nd_array_t*", NULL))
    ndarray._schunk.mode = kwargs.get("mode", "a")

    return ndarray


def full(shape, chunks, blocks, fill_value, dtype, **kwargs):
    cdef _B2ndContext ctx = create_b2nd_context(shape, chunks, blocks, dtype, kwargs)
    if ctx.ptr == NULL:
        raise RuntimeError("Error while creating the context")

    dtype = np.dtype(dtype)
    nparr = np.array([fill_value], dtype=dtype)
    cdef Py_buffer val
    PyObject_GetBuffer(nparr, &val, PyBUF_SIMPLE)

    cdef b2nd_array_t *array
    cdef int rc = b2nd_full(ctx.ptr, &array, val.buf)
    PyBuffer_Release(&val)
    _check_rc(rc, "Could not create full array")

    ndarray = blosc2.NDArray(_schunk=PyCapsule_New(array.sc, <char *> "blosc2_schunk*", NULL),
                             _array=PyCapsule_New(array, <char *> "b2nd_array_t*", NULL))
    ndarray._schunk.mode = kwargs.get("mode", "a")

    return ndarray


def from_buffer(buf, shape, chunks, blocks, dtype, **kwargs):
    cdef _B2ndContext ctx = create_b2nd_context(shape, chunks, blocks, dtype, kwargs)
    if ctx.ptr == NULL:
        raise RuntimeError("Error while creating the context")

    cdef b2nd_array_t *array
    _check_rc(b2nd_from_cbuffer(ctx.ptr, &array,  <void*> <char *> buf, len(buf)),
              "Error while creating the NDArray")
    ndarray = blosc2.NDArray(_schunk=PyCapsule_New(array.sc, <char *> "blosc2_schunk*", NULL),
                             _array=PyCapsule_New(array, <char *> "b2nd_array_t*", NULL))
    ndarray._schunk.mode = kwargs.get("mode", "a")

    return ndarray


def asarray(ndarray, chunks, blocks, **kwargs):
    interface = ndarray.__array_interface__
    shape = interface["shape"]
    dtype = interface["typestr"]
    if isinstance(ndarray, np.ndarray) and ndarray.dtype.name == "bfloat16":
        dtype = ndarray.dtype
    elif dtype.startswith("|V") and "descr" in interface:
        # Structured dtype
        dtype = interface["descr"]
    cdef _B2ndContext ctx = create_b2nd_context(shape, chunks, blocks, dtype, kwargs)
    if ctx.ptr == NULL:
        raise RuntimeError("Error while creating the context")

    cdef Py_buffer buf
    PyObject_GetBuffer(ndarray, &buf, PyBUF_SIMPLE)
    cdef b2nd_array_t *array
    cdef int rc = b2nd_from_cbuffer(ctx.ptr, &array, <void *> <char *> buf.buf, buf.len)
    PyBuffer_Release(&buf)
    _check_rc(rc, "Error while creating the NDArray")
    ndarray = blosc2.NDArray(_schunk=PyCapsule_New(array.sc, <char *> "blosc2_schunk*", NULL),
                             _array=PyCapsule_New(array, <char *> "b2nd_array_t*", NULL))
    ndarray._schunk.mode = kwargs.get("mode", "a")

    return ndarray

def array_from_ffi_ptr(array_ptr):
    array = <b2nd_array_t *> PyCapsule_GetPointer(array_ptr, <char *> "b2nd_array_t*")
    return blosc2.NDArray(_schunk=PyCapsule_New(array.sc, <char *> "blosc2_schunk*", NULL),
                             _array=array_ptr)

def ndarray_from_cframe(cframe, copy=False):
    cdef Py_buffer buf
    PyObject_GetBuffer(cframe, &buf, PyBUF_SIMPLE)
    cdef b2nd_array_t *array
    cdef int rc
    rc = b2nd_from_cframe(<uint8_t *>buf.buf, buf.len, copy, &array)
    if rc < 0:
        PyBuffer_Release(&buf)
        raise RuntimeError("Could not get the NDArray from the cframe")
    ndarray = blosc2.NDArray(_schunk=PyCapsule_New(array.sc, <char *> "blosc2_schunk*", NULL),
                             _array=PyCapsule_New(array, <char *> "b2nd_array_t*", NULL))

    PyBuffer_Release(&buf)
    if not copy:
        ndarray._schunk._avoid_cframe_free(True)
        (<NDArray>ndarray)._owner.source = cframe  # the frame points into its buffer
    _one_thread_for_python_callbacks(array.sc)
    return ndarray


@_handle_locked
def array_get_slice_nchunks(array: NDArray, key):
    start, stop = key
    cdef int64_t[B2ND_MAX_DIM] start_, stop_
    for i in range(array.ndim):
        start_[i] = start[i]
        stop_[i] = stop[i]
    cdef int64_t *chunks_idx
    rc = blosc2_get_slice_nchunks(array.array.sc, start_, stop_, &chunks_idx)
    _check_rc(rc, "Error while getting the chunk indexes")
    res = np.empty(rc, dtype=np.int64)
    for i in range(rc):
        res[i] = chunks_idx[i]
    free(chunks_idx)
    return res


@_handle_locked
def schunk_get_slice_nchunks(schunk: SChunk, key):
    start, stop = key
    nitems = schunk.nbytes // schunk.typesize
    start, stop, _ = slice(start, stop, 1).indices(nitems)

    cdef int64_t start_, stop_
    start_ = start
    stop_ = stop
    cdef int64_t *chunks_idx
    rc = blosc2_get_slice_nchunks(schunk.schunk, &start_, &stop_, &chunks_idx)
    _check_rc(rc, "Error while getting the chunk indexes")

    res = np.empty(rc, dtype=np.int64)
    for i in range(rc):
        res[i] = chunks_idx[i]
    free(chunks_idx)
    return res


def concat(arr1: NDArray, arr2: NDArray, axis: int, **kwargs):
    """
    Concatenate two NDArray objects along a specified axis.
    """
    cdef c_bool copy = kwargs.pop("copy", True)
    cdef _B2ndContext ctx = create_b2nd_context(arr1.shape, arr1.chunks, arr1.blocks, arr1.dtype, kwargs)
    if ctx.ptr == NULL:
        raise RuntimeError("Error while creating the context for concatenation")

    cdef b2nd_array_t *array
    cdef int rc = 0
    with HandleLocks((arr1, arr2)):
        rc = b2nd_concatenate(ctx.ptr, arr1.array, arr2.array, axis, copy, &array)
        _check_rc(rc, "Error while concatenating the arrays")  # before the locks' release() runs

    if copy:
        # We have copied the concatenated data into a new array
        return blosc2.NDArray(_schunk=PyCapsule_New(array.sc, <char *> "blosc2_schunk*", NULL),
                              _array=PyCapsule_New(array, <char *> "b2nd_array_t*", NULL))
    else:
        # Return the first array, which now contains the concatenated data
        return arr1

@_handle_locked
def expand_dims(arr1: NDArray, axis_mask: list[bool], final_dims: int) -> blosc2.NDArray:
    """
    Add new dummy axis to NDArray object at specified dimension.
    """
    cdef b2nd_array_t *view
    cdef c_bool mask_[B2ND_MAX_DIM]
    if final_dims > B2ND_MAX_DIM:
        raise ValueError(f"Cannot expand dimensions beyond {B2ND_MAX_DIM} dimensions")
    for i in range(final_dims):
        mask_[i] = axis_mask[i]
    _check_rc(b2nd_expand_dims(arr1.array, &view, mask_, final_dims),"Error while expanding the arrays")

    # create view with reference to arr1 to hold onto
    new_base = arr1 if arr1.base is None else arr1.base
    return blosc2.NDArray(_schunk=PyCapsule_New(view.sc, <char *> "blosc2_schunk*", NULL),
                          _array=PyCapsule_New(view, <char *> "b2nd_array_t*", NULL), _base=new_base)

@_handle_locked
def squeeze(arr1: NDArray, axis_mask: list[bool]) -> blosc2.NDArray:
    """
    Remove axis from NDArray object at specified dimensions.
    """
    cdef b2nd_array_t *view
    cdef c_bool mask_[B2ND_MAX_DIM]
    for i in range(arr1.ndim):
        mask_[i] = axis_mask[i]
    _check_rc(b2nd_squeeze_index(arr1.array, &view, mask_), "Error while squeezing array")

    # this squeezes even if not asked for by mask - may have to use in future though
    # if arr1.array.shape[0] == 1 and arr1.ndim == 1:
    #     arr1.array.ndim = 0

    # create view with reference to self to hold onto
    new_base = arr1 if arr1.base is None else arr1.base
    return blosc2.NDArray(_schunk=PyCapsule_New(view.sc, <char *> "blosc2_schunk*", NULL),
                        _array=PyCapsule_New(view, <char *> "b2nd_array_t*", NULL), _base=new_base)


def set_matmul_block_backend(mode):
    if mode == "auto":
        b2nd_set_matmul_backend(B2_MATMUL_BACKEND_AUTO)
    elif mode == "naive":
        b2nd_set_matmul_backend(B2_MATMUL_BACKEND_NAIVE)
    elif mode == "accelerate":
        b2nd_set_matmul_backend(B2_MATMUL_BACKEND_ACCELERATE)
    elif mode == "cblas":
        b2nd_set_matmul_backend(B2_MATMUL_BACKEND_CBLAS)
    else:
        raise ValueError("mode must be 'auto', 'naive', 'accelerate', or 'cblas'")


def get_matmul_block_backend():
    return b2nd_get_matmul_backend_name().decode("utf-8")


def get_selected_matmul_block_backend():
    return b2nd_get_selected_matmul_backend_name().decode("utf-8")


def get_loaded_matmul_cblas_library():
    cdef const char *path = b2nd_get_loaded_cblas_path()
    if path == NULL:
        return None
    return path.decode("utf-8")


def menudet_artifact_options_available():
    return bool(b2nd_exec_available())
