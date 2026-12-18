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

ctypedef fused T:
    float
    double
    int32_t
    int64_t


cdef extern from "<stdio.h>":
    int printf(const char *format, ...) nogil

cdef extern from "matmul_kernels.h":
    ctypedef enum b2_matmul_backend:
        B2_MATMUL_BACKEND_AUTO
        B2_MATMUL_BACKEND_NAIVE
        B2_MATMUL_BACKEND_ACCELERATE
        B2_MATMUL_BACKEND_CBLAS

    int b2_has_accelerate() nogil
    int b2_has_cblas() nogil
    void b2_clear_cblas_candidates()
    int b2_add_cblas_candidate(const char *path)
    int b2_init_cblas()
    void b2_set_matmul_backend(int backend) nogil
    int b2_get_matmul_backend() nogil
    int b2_get_selected_matmul_backend() nogil
    const char *b2_get_matmul_backend_name() nogil
    const char *b2_get_selected_matmul_backend_name() nogil
    const char *b2_get_loaded_cblas_path() nogil
    int b2_gemm_accelerate_f32(const float *a, const float *b, float *c, int m, int k, int n) nogil
    int b2_gemm_accelerate_f64(const double *a, const double *b, double *c, int m, int k, int n) nogil
    int b2_gemm_cblas_f32(const float *a, const float *b, float *c, int m, int k, int n) nogil
    int b2_gemm_cblas_f64(const double *a, const double *b, double *c, int m, int k, int n) nogil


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

    b2_clear_cblas_candidates()
    for path in _discover_matmul_cblas_candidates():
        path_bytes = os.fsencode(path)
        b2_add_cblas_candidate(path_bytes)
    b2_init_cblas()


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

    ctypedef struct me_expr:
        int type
        double value
        const double *bound
        const void *function
        void *output
        int nitems
        me_dtype dtype
        me_dtype input_dtype
        void *bytecode
        int ncode
        void *parameters[1]

    int me_compile(const char *expression, const me_variable *variables,
                   int var_count, me_dtype dtype, int *error, me_expr **out)

    ctypedef struct me_jit_options:
        const char *compiler
        const char *cflags
        const char *cache_dir
        int trace
        int compiler_output
        const char *math_backend

    int me_compile_nd_jit_options(const char *expression, const me_variable *variables,
        int var_count, me_dtype dtype, int ndims, const int64_t *shape,
        const int32_t *chunkshape, const int32_t *blockshape, int jit_mode,
        const me_jit_options *options, int *error, me_expr **out)

    int me_compile_nd_jit(const char *expression, const me_variable *variables,
                          int var_count, me_dtype dtype, int ndims,
                          const int64_t *shape, const int32_t *chunkshape,
                          const int32_t *blockshape, int jit_mode,
                          int *error, me_expr **out)

    ctypedef enum me_compile_status:
        ME_COMPILE_SUCCESS
        ME_COMPILE_ERR_OOM
        ME_COMPILE_ERR_PARSE
        ME_COMPILE_ERR_INVALID_ARG
        ME_COMPILE_ERR_REDUCTION_INVALID
        ME_COMPILE_ERR_VAR_MIXED
        ME_COMPILE_ERR_VAR_UNSPECIFIED
        ME_COMPILE_ERR_INVALID_ARG_TYPE
        ME_COMPILE_ERR_MIXED_TYPE_NESTED

    ctypedef enum me_simd_ulp_mode:
        ME_SIMD_ULP_DEFAULT
        ME_SIMD_ULP_1
        ME_SIMD_ULP_3_5

    ctypedef enum me_jit_mode:
        ME_JIT_DEFAULT
        ME_JIT_ON
        ME_JIT_OFF

    ctypedef struct me_eval_params:
        c_bool disable_simd
        me_simd_ulp_mode simd_ulp_mode
        me_jit_mode jit_mode

    int me_eval(const me_expr *expr, const void **vars_block,
                int n_vars, void *output_block, int chunk_nitems,
                const me_eval_params *params) nogil

    int me_eval_nd(const me_expr *expr, const void **vars_block,
                   int n_vars, void *output_block, int block_nitems,
                   int64_t nchunk, int64_t nblock, const me_eval_params *params) nogil

    int me_nd_valid_nitems(const me_expr *expr, int64_t nchunk, int64_t nblock, int64_t *valid_nitems) nogil

    me_dtype me_get_dtype(const me_expr *expr) nogil
    size_t me_get_itemsize(const me_expr *expr) nogil

    void me_print(const me_expr *n) nogil
    void me_free(me_expr *n) nogil

    bint me_expr_has_jit_kernel(const me_expr *expr) nogil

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

cdef extern from "pythread.h":
    ctypedef void* PyThread_type_lock
    PyThread_type_lock PyThread_allocate_lock() nogil
    int PyThread_acquire_lock(PyThread_type_lock lock, int waitflag) nogil
    void PyThread_release_lock(PyThread_type_lock lock) nogil
    void PyThread_free_lock(PyThread_type_lock lock) nogil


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

ctypedef enum:
    ME_CACHE_EMPTY
    ME_CACHE_LOADING
    ME_CACHE_READY
    ME_CACHE_ERROR

ctypedef struct me_input_cache_s:
    uint8_t* data
    int64_t nchunk
    int state
    PyThread_type_lock state_lock
    PyThread_type_lock ready_lock

ctypedef struct me_worker_s:
    void** input_buffers
    void** owned_buffers
    int32_t* owned_capacities
    blosc2_context** decoders
    const char* error  # first error of aux_miniexpr() in this worker, see _raise_miniexpr_error()

ctypedef struct me_udata:
    b2nd_array_t** inputs
    uint8_t** np_data          # per-input raw base pointer; NULL entry = b2nd input
    int32_t* np_typesizes      # per-input itemsize; valid where np_data[i] != NULL
    me_input_cache_s* input_chunk_caches
    int ninputs
    me_eval_params* eval_params
    b2nd_array_t* array
    void* aux_reduc_ptr
    int64_t chunks_in_array[B2ND_MAX_DIM]
    int64_t blocks_in_chunk[B2ND_MAX_DIM]
    me_expr* miniexpr_handle
    void* formula_grid_handle
    # Optional candidate-block bitmap (1-D arrays only).  When non-NULL, blocks
    # whose byte is 0 are skipped: the prefilter writes a zero (false) output
    # and returns without decompressing inputs or running miniexpr.  Indexed by
    # the global block number ``nchunk * blocks_in_chunk[0] + nblock``.  NULL
    # means "evaluate every block" (the default, fully inert).
    const uint8_t* candidate_blocks
    int64_t candidate_blocks_len
    me_worker_s workers[256]

ctypedef struct mm_udata:
    b2nd_array_t** inputs
    b2nd_array_t* array
    int64_t chunks_strides[3][B2ND_MAX_DIM]
    int64_t blocks_strides[3][B2ND_MAX_DIM]
    int64_t el_strides[3][B2ND_MAX_DIM]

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
    int b2_artifact_available()
    int b2_core_prepare_available()
    int b2_formula_describe(const char *, const me_input_spec *, size_t, me_dtype *, size_t *)
    int b2_formula_grid_prepare(const char *, const me_variable *, int, me_dtype, size_t,
                               int, const int64_t *, const int32_t *, const int32_t *, void **)
    void b2_formula_grid_free(void *) noexcept nogil
    int b2_formula_grid_valid(const void *, int64_t, int64_t, int64_t *) noexcept nogil
    int b2_formula_grid_eval(const void *, const void **, size_t, int64_t, int64_t, void *) noexcept nogil
    int b2_artifact_prepare_source(const char *, const char *, const me_signature *,
                                  int, const me_jit_options *, void **, b2_artifact_error *) nogil
    int b2_artifact_load(const char *, size_t, int, void **, b2_artifact_error *) nogil
    int b2_artifact_load_options(const char *, size_t, int, const me_jit_options *, void **, b2_artifact_error *) nogil
    int b2_artifact_load_inferred(const char *, size_t, int, const me_jit_options *, void **, b2_artifact_error *) nogil
    int b2_artifact_load_inferred_available()
    int b2_artifact_options_available()
    int b2_artifact_eval(const void *, const b2_artifact_input *, int, void *, size_t,
                        b2_artifact_error *) nogil
    void b2_artifact_free(void *) noexcept nogil
    const char *b2_artifact_source(const void *)
    const char *b2_artifact_entry(const void *)
    int b2_artifact_ninputs(const void *)
    const char *b2_artifact_name(const void *, int)
    me_dtype b2_artifact_dtype(const void *, int)
    me_dtype b2_artifact_output(const void *) noexcept nogil
    me_dtype b2_artifact_inferred(const void *)
    ctypedef struct b2_artifact_fp_status:
        unsigned flags
        unsigned supported
    int b2_artifact_eval_status(const void *, const b2_artifact_buffer *, int, void *,
                               const b2_artifact_descriptor *, unsigned, b2_artifact_fp_status *, b2_artifact_error *) nogil
    int b2_artifact_jit(const void *)
    int b2_artifact_auto_jit_mode()
    const char *b2_artifact_execution_kind(const void *)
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
    int b2_artifact_descriptor_available()
    int b2_artifact_cardinality(const void *)
    size_t b2_artifact_width(const void *, int)
    int b2_artifact_rank(const void *)
    int b2_artifact_partitionable(const void *)
    const char *b2_artifact_version(const void *)
    const char *b2_artifact_math(const void *)
    const char *b2_artifact_math_ulp(const void *)
    const char *b2_artifact_fp(const void *)
    int b2_artifact_eval_ex(const void *, const b2_artifact_buffer *, int, void *,
                          const b2_artifact_descriptor *, b2_artifact_error *) nogil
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

cdef extern from "dsl_array_bridge.h":
    ctypedef struct b2_array_view:
        const char *name
        me_dtype dtype
        const void *base
        size_t capacity
        size_t offset
        int rank
        int64_t shape[16]
        int64_t strides[16]
        unsigned byte_order
    ctypedef struct b2_array_options:
        unsigned version
        int reduction
        int naxes
        int axes[16]
        bint keepdims
        me_dtype accumulator
        const void *initial
        size_t tile_items
        const b2_array_view *where
    ctypedef struct b2_array_report:
        size_t temporary_bytes
        size_t gathered_bytes
        size_t zero_copy_tiles
        size_t evaluated_tiles
        unsigned fp_flags
        unsigned fp_supported
    int b2_array_shape(const void *, int, const int64_t *, const b2_array_options *, int *, int64_t *, me_dtype *, b2_artifact_error *) nogil
    int b2_array_eval(const void *, const b2_array_view *, int, int, const int64_t *, const b2_array_options *, void *, size_t, b2_array_report *, b2_artifact_error *) nogil
    ctypedef int (*b2_array_reader)(void *, const size_t *, size_t, void *, size_t) noexcept nogil
    ctypedef struct b2_array_source:
        b2_array_view view
        b2_array_reader read
        void *owner
    int b2_array_sources_available()
    int b2_array_eval_sources(const void *, const b2_array_source *, int, int, const int64_t *, const b2_array_options *, void *, size_t, b2_array_report *, b2_artifact_error *) nogil


cdef extern from "block_reductions.h":
    enum:
        B2_REDUCE_NONE
        B2_REDUCE_SUM
        B2_REDUCE_PROD
        B2_REDUCE_MIN
        B2_REDUCE_MAX
        B2_REDUCE_ANY
        B2_REDUCE_ALL
        B2_REDUCE_NATIVE_MIN
        B2_REDUCE_NATIVE_MAX
        B2_REDUCE_MOMENTS
        B2_RT_BOOL
        B2_RT_I8
        B2_RT_I16
        B2_RT_I32
        B2_RT_I64
        B2_RT_U8
        B2_RT_U16
        B2_RT_U32
        B2_RT_U64
        B2_RT_F32
        B2_RT_F64
    int b2_block_reduce(int op, int src, int acc, const void *data, int64_t n, void *slot) noexcept nogil
    int b2_block_reduce_supported(int op, int src, int acc) noexcept nogil
    int b2_shared_reduction_rules_available() noexcept nogil
    int b2_moments_available() noexcept nogil
    int b2_moments_combine(const double *, int64_t, double, int, double *) noexcept nogil
    int b2_moments_merge_chunk(double *, const double *, int64_t) noexcept nogil
    int b2_argextrema(int, const void *, int64_t, int64_t, int, void *, int64_t *) noexcept nogil
    int b2_argextrema_combine(int, const void *, const int64_t *, int64_t, int, int64_t *) noexcept nogil


cdef int _menudet_reduce_type_code(dtype_obj) noexcept:
    dtype = np.dtype(dtype_obj)
    if not dtype.isnative:
        return -1
    if dtype == np.bool_:
        return B2_RT_BOOL
    if dtype == np.int8:
        return B2_RT_I8
    if dtype == np.int16:
        return B2_RT_I16
    if dtype == np.int32:
        return B2_RT_I32
    if dtype == np.int64:
        return B2_RT_I64
    if dtype == np.uint8:
        return B2_RT_U8
    if dtype == np.uint16:
        return B2_RT_U16
    if dtype == np.uint32:
        return B2_RT_U32
    if dtype == np.uint64:
        return B2_RT_U64
    if dtype == np.float32:
        return B2_RT_F32
    if dtype == np.float64:
        return B2_RT_F64
    return -1


cdef int _menudet_reduce_op_code(op) noexcept:
    if op == "moments":
        return B2_REDUCE_MOMENTS
    if op == "native_min":
        return B2_REDUCE_NATIVE_MIN
    if op == "native_max":
        return B2_REDUCE_NATIVE_MAX
    if op == "sum":
        return B2_REDUCE_SUM
    if op == "prod":
        return B2_REDUCE_PROD
    if op == "min":
        return B2_REDUCE_MIN
    if op == "max":
        return B2_REDUCE_MAX
    if op == "any":
        return B2_REDUCE_ANY
    if op == "all":
        return B2_REDUCE_ALL
    return B2_REDUCE_NONE


cdef struct menudet_prefilter_worker:
    void *edge_output
    b2_artifact_buffer *bindings
    blosc2_context **decoders
    int status
    int64_t error_block
    b2_artifact_error error
    unsigned fp_flags
    unsigned fp_supported
    size_t evaluated_blocks
    size_t output_zero_fill_bytes


cdef extern from "pairwise_sum_bridge.h":
    ctypedef struct b2_fp_env:
        pass
    int b2_fp_hold(b2_fp_env *) noexcept nogil
    int b2_fp_restore(const b2_fp_env *) noexcept nogil
    int b2_pairwise_available() noexcept nogil
    unsigned b2_pairwise_flags() noexcept nogil
    void b2_pairwise_clear_flags() noexcept nogil


def menudet_pairwise_sum_available():
    return bool(b2_pairwise_available())


cdef struct menudet_prefilter_state:
    const void *artifact
    bint is_core
    int ndim
    int grid_ndim
    bint diagonal_enabled
    int64_t diagonal
    int64_t shape[16]
    int64_t chunkshape[16]
    int64_t blockshape[16]
    int64_t chunkgrid[16]
    int64_t blockgrid[16]
    uint8_t *numpy_output
    uint8_t *reduction_output
    int reduction_op
    int reduction_src_type
    int reduction_acc_type
    int reduction_acc_itemsize
    bint identity_map
    int64_t *arg_indices
    const uint8_t *candidate_blocks
    int64_t candidate_blocks_len
    const uint8_t *numpy_inputs[128]
    b2nd_array_t *inputs[128]
    b2_artifact_buffer signature[128]
    uint8_t *chunks[128]
    int chunk_bytes[128]
    c_bool chunk_owned[128]
    int ninputs
    int nworkers
    menudet_prefilter_worker *workers
    int64_t size
    int64_t chunk_items
    int64_t block_items
    bint resident
    int64_t resident_origin
    int64_t resident_chunk_items
    int status
    int64_t error_block
    b2_artifact_error error
    unsigned fp_flags
    unsigned fp_supported
    size_t evaluated_blocks
    size_t output_zero_fill_bytes


cdef void menudet_prefilter_merge(menudet_prefilter_state *state) noexcept:
    """Merge worker-local status only after synchronous compression has joined."""
    cdef menudet_prefilter_worker *worker
    cdef int tid
    state.fp_flags = 0
    state.fp_supported = 1
    state.evaluated_blocks = 0
    state.output_zero_fill_bytes = 0
    for tid in range(state.nworkers):
        worker = &state.workers[tid]
        if worker.status and (not state.status or worker.error_block < state.error_block):
            state.status = worker.status
            state.error = worker.error
            state.error_block = worker.error_block
        state.fp_flags |= worker.fp_flags
        state.fp_supported &= worker.fp_supported
        state.evaluated_blocks += worker.evaluated_blocks
        state.output_zero_fill_bytes += worker.output_zero_fill_bytes


cdef extern from "fenv.h":
    ctypedef struct fenv_t:
        pass
    int feholdexcept(fenv_t *) noexcept nogil
    int fesetenv(const fenv_t *) noexcept nogil


@cython.cdivision(True)  # see aux_miniexpr()
cdef int menudet_menudet_prefilter(blosc2_prefilter_params *params) noexcept nogil:
    cdef menudet_prefilter_state *state = <menudet_prefilter_state *>params.user_data
    cdef menudet_prefilter_worker *worker = &state.workers[params.tid]
    cdef b2_artifact_descriptor descriptor
    cdef b2_artifact_error error
    cdef b2_artifact_fp_status fp
    cdef blosc2_dparams dparams
    cdef int i, rc = 0, read_status
    cdef int32_t block_bytes
    cdef int64_t origin = ((state.resident_origin if state.resident else params.nchunk * state.chunk_items)
                           + params.nblock * state.block_items)
    cdef int64_t count = min(state.block_items, state.size - origin)
    cdef int64_t block_id = origin // state.block_items
    cdef int64_t logical_shape = state.size
    cdef int64_t block_origin = origin
    cdef int64_t block_extent = count
    cdef size_t written_bytes = max(count, 0) * params.output_typesize
    cdef void *destination = params.output
    cdef b2_fp_env environment
    cdef int d
    cdef int64_t chunk_index, block_index, lane, offset, physical, stride, relative
    cdef int64_t origins[16]
    cdef int64_t extents[16]
    cdef bint edge = False
    if state.resident:
        # Disposable chunks carry no numerical payload, so physical scheduling
        # blocks may visit logical spans in striped order. Spread first-touch
        # writes across the allocation instead of faulting adjacent VM pages
        # concurrently on every worker (particularly expensive on macOS).
        physical = params.nblock
        block_index = (state.resident_chunk_items + state.block_items - 1) // state.block_items
        stride = physical % state.nworkers
        relative = physical // state.nworkers
        offset = (stride * (block_index // state.nworkers)
                  + min(stride, block_index % state.nworkers) + relative)
        origin = state.resident_origin + offset * state.block_items
        count = min(state.block_items, state.resident_chunk_items - offset * state.block_items,
                    state.size - origin)
        block_id = origin // state.block_items
        block_origin = origin
        block_extent = count
        written_bytes = max(count, 0) * params.output_typesize
    if state.grid_ndim > 1:
        chunk_index = params.nchunk
        block_index = params.nblock
        count = 1
        block_id = params.nchunk * (state.chunk_items // state.block_items) + params.nblock
        for d in range(state.grid_ndim - 1, -1, -1):
            origins[d] = (chunk_index % state.chunkgrid[d]) * state.chunkshape[d]
            chunk_index //= state.chunkgrid[d]
            relative = (block_index % state.blockgrid[d]) * state.blockshape[d]
            origins[d] += relative
            block_index //= state.blockgrid[d]
            extents[d] = max(0, min(state.blockshape[d], state.shape[d] - origins[d],
                                    state.chunkshape[d] - relative))
            count *= extents[d]
            edge |= extents[d] != state.blockshape[d]
        if edge:
            memset(params.output, 0, params.output_size)
            worker.output_zero_fill_bytes += params.output_size
        if not count:
            return 0
        # An eye constructor owns this scheduling hint: blocks outside its
        # diagonal contain only zeros and need no artifact evaluation.
        if state.diagonal_enabled and (state.diagonal < origins[1] - origins[0] - extents[0] + 1
                or state.diagonal > origins[1] + extents[1] - 1 - origins[0]):
            if not edge:
                memset(params.output, 0, params.output_size)
                worker.output_zero_fill_bytes += params.output_size
            return 0
        destination = params.output
        if edge:
            if worker.edge_output == NULL:
                worker.edge_output = malloc(state.block_items * params.output_typesize)
            if worker.edge_output == NULL:
                worker.status = -6
                worker.error_block = block_id
                strcpy(worker.error.message, "Cannot allocate Menudet prefilter edge output")
                return -1
            destination = worker.edge_output
        memset(&descriptor, 0, sizeof(descriptor))
        memset(&error, 0, sizeof(error))
        memset(&fp, 0, sizeof(fp))
        descriptor.struct_size = sizeof(descriptor)
        descriptor.version = 1
        descriptor.nitems = count
        descriptor.output_capacity = count * params.output_typesize
        descriptor.ndim = state.ndim
        if state.ndim:
            descriptor.logical_shape = state.shape
            descriptor.block_origin = origins
            descriptor.block_extent = extents
        if b2_fp_hold(&environment):
            worker.status = -5
            strcpy(worker.error.message, "Cannot isolate Menudet prefilter floating environment")
            return -1
        if state.is_core:
            rc = b2_core_kernel_eval_status(state.artifact, NULL, 0, destination, &descriptor, 0, &fp, &error)
        else:
            rc = b2_artifact_eval_status(state.artifact, NULL, 0, destination, &descriptor, 0, &fp, &error)
        if b2_fp_restore(&environment):
            rc = -5
            strcpy(error.message, "Cannot restore Menudet prefilter floating environment")
        if rc:
            worker.status = rc
            worker.error = error
            worker.error_block = block_id
            memset(params.output, 0, params.output_size)
            return -1
        if edge:
            for lane in range(count):
                offset = lane
                physical = 0
                stride = 1
                for d in range(state.grid_ndim - 1, -1, -1):
                    relative = offset % extents[d]
                    offset //= extents[d]
                    physical += relative * stride
                    stride *= state.blockshape[d]
                memcpy(params.output + physical * params.output_typesize,
                       <uint8_t *>destination + lane * params.output_typesize, params.output_typesize)
        worker.fp_flags |= fp.flags
        worker.fp_supported &= fp.supported
        worker.evaluated_blocks += 1
        return 0
    memset(&error, 0, sizeof(error))
    memset(&fp, 0, sizeof(fp))
    if (state.numpy_output != NULL or state.reduction_output != NULL) and count <= 0:
        return 1
    # Elementwise evaluation overwrites all live lanes. Only padded lanes in
    # the final physical chunk must be cleared before storing/compressing them.
    if state.numpy_output != NULL:
        destination = state.numpy_output + origin * params.output_typesize
    elif state.reduction_output != NULL:
        destination = params.output
    elif written_bytes < <size_t>params.output_size:
        memset(params.output + written_bytes, 0, params.output_size - written_bytes)
        worker.output_zero_fill_bytes += params.output_size - written_bytes
    if count <= 0:
        return 0
    if (state.candidate_blocks != NULL and block_id < state.candidate_blocks_len
            and state.candidate_blocks[block_id] == 0):
        if state.numpy_output != NULL:
            memset(destination, 0, written_bytes)
            worker.output_zero_fill_bytes += written_bytes
            return 1
        # The padding tail was already cleared above; only live lanes remain.
        memset(params.output, 0, written_bytes)
        worker.output_zero_fill_bytes += written_bytes
        return 0
    if b2_fp_hold(&environment):
        if params.output_size:
            memset(params.output, 0, params.output_size)
        if worker.status == 0 or block_id < worker.error_block:
            worker.status = -5
            worker.error_block = block_id
            strcpy(worker.error.message, "Cannot isolate Menudet prefilter floating environment")
        return -1
    for i in range(state.ninputs):
        if state.numpy_inputs[i] != NULL:
            worker.bindings[i].data = state.numpy_inputs[i] + origin * worker.bindings[i].itemsize
            worker.bindings[i].capacity = count * worker.bindings[i].itemsize
            continue
        block_bytes = state.block_items * worker.bindings[i].itemsize
        # Allocate lazily: small chunks may use only a subset of the configured
        # compression workers. Each active worker reuses these across chunks.
        if worker.bindings[i].data == NULL:
            worker.bindings[i].data = malloc(block_bytes)
            if worker.bindings[i].data == NULL:
                rc = -6
                strcpy(error.message, "Cannot allocate Menudet prefilter input block")
                break
        if worker.decoders[i] == NULL:
            dparams = state.inputs[i].sc.storage.dparams[0]
            dparams.nthreads = 1
            dparams.schunk = state.inputs[i].sc
            dparams.typesize = state.inputs[i].sc.typesize
            worker.decoders[i] = blosc2_create_dctx(dparams)
            if worker.decoders[i] == NULL:
                rc = -6
                strcpy(error.message, "Cannot allocate Menudet prefilter decoder")
                break
        worker.bindings[i].capacity = count * worker.bindings[i].itemsize
        read_status = blosc2_getitem_bytes_ctx(worker.decoders[i], state.chunks[i], state.chunk_bytes[i],
            params.nblock * block_bytes, block_bytes, <void *>worker.bindings[i].data, block_bytes)
        if read_status != block_bytes:
            rc = -5
            error.native_status = read_status
            strcpy(error.message, "Menudet prefilter input decompression failed")
            break
    if not rc:
        memset(&descriptor, 0, sizeof(descriptor))
        descriptor.struct_size = sizeof(descriptor)
        descriptor.version = 1
        descriptor.nitems = count
        descriptor.output_capacity = count * params.output_typesize
        if state.ndim:
            descriptor.ndim = 1
            descriptor.logical_shape = &logical_shape
            descriptor.block_origin = &block_origin
            descriptor.block_extent = &block_extent
        # Decoder/postfilter work must not contribute to numerical FP flags.
        if state.reduction_output != NULL:
            b2_pairwise_clear_flags()
        if state.identity_map:
            destination = <void *>worker.bindings[0].data
            fp.supported = 1
        else:
            if state.is_core:
                rc = b2_core_kernel_eval_status(state.artifact, worker.bindings, state.ninputs,
                                                destination, &descriptor, 0, &fp, &error)
            else:
                rc = b2_artifact_eval_status(state.artifact, worker.bindings, state.ninputs,
                                            destination, &descriptor, 0, &fp, &error)
        if not rc and state.reduction_output != NULL:
            if state.arg_indices != NULL:
                rc = b2_argextrema(state.reduction_src_type, destination, count, origin,
                                  state.reduction_op == B2_REDUCE_NATIVE_MIN,
                                  state.reduction_output + block_id * state.reduction_acc_itemsize,
                                  state.arg_indices + block_id)
                if rc:
                    strcpy(error.message, "Menudet prefilter index reduction failed")
            elif b2_block_reduce(state.reduction_op, state.reduction_src_type, state.reduction_acc_type,
                                destination, count,
                                state.reduction_output + (
                                    params.nblock if state.reduction_op == B2_REDUCE_MOMENTS else block_id
                                ) * state.reduction_acc_itemsize):
                rc = -4
                strcpy(error.message, "Menudet prefilter block reduction failed")
    if state.reduction_output != NULL:
        fp.flags |= b2_pairwise_flags()
    if b2_fp_restore(&environment):
        rc = -5
        strcpy(error.message, "Cannot restore Menudet prefilter floating environment")
    if rc and (worker.status == 0 or block_id < worker.error_block):
        worker.status = rc
        worker.error = error
        worker.error_block = block_id
    if rc:
        # Disposable prefilters do not propagate failures through C-Blosc2;
        # return deterministic bytes until the caller raises worker status.
        if params.output_size:
            memset(params.output, 0, params.output_size)
    if not rc:
        worker.fp_flags |= fp.flags
        worker.fp_supported &= fp.supported
        worker.evaluated_blocks += 1
    # External destinations need no filter/compressor work. With disposable
    # output this return value skips filters; Blosc2 emits a tiny zero-run chunk.
    return -1 if rc else (1 if (state.numpy_output != NULL or state.reduction_output != NULL) else 0)


def menudet_prefilter_available():
    return bool(b2_artifact_descriptor_available())


def menudet_prefilter_row_slabs_available():
    return bool(b2_artifact_descriptor_available())


def menudet_prefilter_flat_chunks_available():
    """Flat C-order block/chunk geometry has been qualified for typed prefilters."""
    return bool(b2_artifact_descriptor_available())


def menudet_prefilter_reductions_available():
    """Per-block scalar reductions and candidate-block pruning in Menudet prefilters."""
    return bool(b2_artifact_descriptor_available())


def menudet_shared_reduction_rules_available():
    """Extrema rules come from miniexpr's shared direct-input reducer."""
    return bool(b2_shared_reduction_rules_available())


def menudet_moments_available():
    return bool(b2_moments_available())


def menudet_combine_moments(np.ndarray partials, double ddof=0, bint stddev=False, dtype="float64"):
    """Finalize native count/origin/offset/M2 slots without leaking floating flags."""
    cdef double result
    cdef int rc
    cdef unsigned flags = 0
    cdef fenv_t environment
    cdef int output_type = _menudet_reduce_type_code(dtype)
    cdef np.ndarray output
    if (not b2_moments_available() or partials.ndim != 1 or not partials.size
            or partials.size % 4 or partials.dtype != np.dtype("float64")
            or output_type not in (B2_RT_F32, B2_RT_F64)
            or not partials.flags.c_contiguous or not partials.flags.aligned):
        raise ValueError("Invalid native moments partials")
    output = np.empty((), dtype=dtype)
    with nogil:
        rc = feholdexcept(&environment)
        if rc == 0:
            rc = b2_moments_combine(<const double *>partials.data, partials.size // 4,
                                    ddof, stddev, &result)
            if rc == 0:
                # Capture narrowing overflow in the report, not a Python
                # astype warning outside the isolated floating environment.
                if output_type == B2_RT_F32:
                    (<float *>output.data)[0] = <float>result
                else:
                    (<double *>output.data)[0] = result
            flags = b2_pairwise_flags()
            if fesetenv(&environment):
                rc = -1
    if rc:
        raise RuntimeError("Cannot merge native moments partials")
    return output, flags


def menudet_combine_argextrema(np.ndarray values, np.ndarray indices, bint minimum):
    """Merge value/index partials through the native first-occurrence rule."""
    cdef int src = _menudet_reduce_type_code(values.dtype)
    cdef int64_t index = -1
    cdef int rc
    cdef unsigned flags = 0
    cdef fenv_t environment
    if (not b2_shared_reduction_rules_available() or src < 0 or values.ndim != 1
            or not values.size or indices.ndim != 1 or indices.shape[0] != values.size
            or indices.dtype != np.dtype("int64")
            or not values.flags.c_contiguous or not indices.flags.c_contiguous
            or not values.flags.aligned or not indices.flags.aligned):
        raise ValueError("Invalid native index reduction partials")
    with nogil:
        rc = feholdexcept(&environment)
        if rc == 0:
            rc = b2_argextrema_combine(src, values.data, <const int64_t *>indices.data,
                                      values.size, minimum, &index)
            flags = b2_pairwise_flags()
            if fesetenv(&environment):
                rc = -1
    if rc:
        raise RuntimeError("Cannot merge native index reduction partials")
    return np.asarray(index, dtype=np.int64), flags


def menudet_resident_available():
    return bool(b2_artifact_descriptor_available())


def menudet_resident_prefilter_available():
    return bool(b2_artifact_descriptor_available()) and not blosc2.IS_WASM


def native_array_sources_available():
    return bool(b2_array_sources_available() or b2_exec_available())


cdef int storage_reader_callback(void *opaque, const size_t *indices, size_t count,
                                void *destination, size_t capacity) noexcept with gil:
    cdef object state = <object>opaque
    cdef np.npy_intp dimensions[1]
    cdef np.ndarray requested, values
    try:
        dimensions[0] = count
        requested = np.PyArray_SimpleNewFromData(1, dimensions, np.NPY_UINTP, <void *>indices)
        # Exceptions/tracebacks may outlive the native invocation scratch.
        requested = requested.copy()
        requested.flags.writeable = False
        values = np.ascontiguousarray(state.reader.read(requested), dtype=state.dtype)
        if values.size != count or <size_t>values.nbytes != capacity:
            raise ValueError("Storage reader returned an invalid value count")
        memcpy(destination, np.PyArray_DATA(values), capacity)
        state.max_items = max(state.max_items, count)
        state.read_bytes += capacity
        return 0
    except BaseException as error:
        state.error = error
        return 1


cdef struct graph_span_reader_state:
    b2nd_array_t *array
    blosc2_context *dctx
    int64_t origin
    int64_t extent
    int64_t chunk_id
    uint8_t *chunk
    int chunk_bytes
    c_bool needs_free
    size_t maximum_items
    size_t read_bytes


cdef int graph_span_reader_callback(void *opaque, const size_t *indices, size_t count,
                                     void *destination, size_t capacity) noexcept nogil:
    """Invocation-owned decoder/chunk cache; no Python or full-array buffers."""
    cdef graph_span_reader_state *state = <graph_span_reader_state *>opaque
    cdef size_t i, done = 0, take
    cdef int64_t first, chunk_id, offset
    cdef int rc
    cdef int32_t decoded, encoded, block_bytes, wanted
    cdef int typesize = state.array.sc.typesize
    if not count:
        return 0
    if typesize <= 0 or count > 2147483647 or count > capacity // typesize or capacity != count * typesize:
        return 1
    if indices[0] >= <size_t>state.extent or count > <size_t>state.extent - indices[0]:
        return 1
    for i in range(1, count):
        if indices[i] != indices[0] + i:
            return 1
    first = state.origin + indices[0]
    while done < count:
        chunk_id = (first + done) // state.array.chunknitems
        offset = (first + done) % state.array.chunknitems
        take = min(count - done, <size_t>(state.array.chunknitems - offset))
        if state.chunk == NULL or state.chunk_id != chunk_id:
            if state.needs_free:
                free(state.chunk)
            state.chunk = NULL
            state.needs_free = False
            state.chunk_bytes = blosc2_schunk_get_lazychunk(state.array.sc, chunk_id,
                                                         &state.chunk, &state.needs_free)
            state.chunk_id = chunk_id
            if state.chunk_bytes < 0 or state.chunk == NULL:
                return 1
        rc = blosc2_cbuffer_sizes(state.chunk, &decoded, &encoded, &block_bytes)
        if rc < 0 or decoded < 0 or block_bytes <= 0 or block_bytes % typesize or offset + take > <size_t>(decoded // typesize):
            return 1
        # Keep each request inside one physical block. Besides avoiding the
        # decoder's multi-block copy, this prevents an unaligned block-sized
        # request from taking C-Blosc2's single-block destination shortcut on
        # its second block and overwriting already-decoded leading values.
        take = min(take, <size_t>(block_bytes // typesize - offset % (block_bytes // typesize)))
        wanted = take * typesize
        rc = blosc2_getitem_bytes_ctx(state.dctx, state.chunk, state.chunk_bytes,
                                      offset * typesize, wanted,
                                      <uint8_t *>destination + done * typesize, wanted)
        if rc != wanted:
            return 1
        done += take
    state.maximum_items = max(state.maximum_items, count)
    state.read_bytes += capacity
    return 0

cdef object array_view_binding(np.ndarray array, b2_array_view *view):
    cdef np.ndarray root
    cdef object owner = array
    cdef object base
    cdef int i
    # Follow ndarray/DummyArray owners; bounds are the allocation, never an
    # as_strided view's possibly fictitious logical byte extent.
    while getattr(owner, "base", None) is not None:
        owner = owner.base
    if not isinstance(owner, np.ndarray):
        try:
            owner = np.frombuffer(owner, dtype=np.uint8)
        except (TypeError, ValueError, BufferError):
            array = np.array(array, copy=True, order="K")
            owner = array
    elif not owner.flags.owndata:
        array = np.array(array, copy=True, order="K")
        owner = array
    root = owner
    if array.ndim > 16:
        raise ValueError("Native logical arrays support at most 16 axes")
    view.dtype = _me_dtype_from_numpy_dtype(array.dtype.newbyteorder('='))
    view.base = np.PyArray_DATA(root)
    view.capacity = root.nbytes
    if <uintptr_t>np.PyArray_DATA(array) < <uintptr_t>view.base:
        raise ValueError("Array offset precedes owning allocation")
    view.offset = <uintptr_t>np.PyArray_DATA(array) - <uintptr_t>view.base
    view.rank = array.ndim
    for i in range(view.rank):
        view.shape[i] = array.shape[i]
        view.strides[i] = array.strides[i]
    view.byte_order = 1 if array.dtype.byteorder == '<' else 2 if array.dtype.byteorder == '>' else 0
    return array


cdef extern from "dsl_graph_bridge.h":
    ctypedef void (*b2_graph_task_fn)(void *, size_t) noexcept nogil
    ctypedef int (*b2_graph_fork_join_fn)(void *, size_t, b2_graph_task_fn, void *) noexcept nogil
    int b2_graph_native_executor_available()
    int b2_graph_native_fork_join(void *, size_t, b2_graph_task_fn, void *) noexcept nogil
    unsigned b2_graph_execution_capabilities(const void *) nogil
    int b2_graph_execute_parallel_into(const void *, const b2_array_view *, int,
        const b2_array_view *, unsigned, size_t, b2_graph_fork_join_fn, void *,
        b2_graph_report *, b2_graph_error *) nogil
    int b2_graph_output_available() nogil
    int b2_graph_execute_into(const void *, const b2_array_view *, const b2_array_source *, int,
                             const b2_array_view *, unsigned, b2_graph_report *, b2_graph_error *) nogil
    ctypedef struct b2_graph_metadata:
        const char *name
        me_dtype dtype
        int rank
        int64_t shape[16]
    ctypedef struct b2_graph_error:
        int node
        int stage
        b2_artifact_error native
    ctypedef struct b2_graph_report:
        b2_array_report array
        size_t stages
        size_t jit_stages
        size_t interpreter_stages
        size_t tasks
    int b2_graph_prepare(const char *, size_t, int, int, const char *, void **, b2_graph_error *) nogil
    int b2_graph_prepare_text(const char *, size_t, const b2_graph_metadata *, int, int, int, const char *, void **, b2_graph_error *) nogil
    int b2_graph_specialize(const void *, const b2_graph_metadata *, int, size_t, size_t, void **, b2_graph_error *) nogil
    int b2_graph_execute(const void *, const b2_array_view *, int, void *, size_t, unsigned, b2_graph_report *, b2_graph_error *) nogil
    int b2_graph_sources_available()
    int b2_graph_execute_sources(const void *, const b2_array_source *, int, void *, size_t, unsigned, b2_graph_report *, b2_graph_error *) nogil
    void b2_graph_free(void *)
    void b2_graph_schedule_free(void *)
    int b2_graph_ninputs(const void *)
    const char *b2_graph_name(const void *, int)
    me_dtype b2_graph_dtype(const void *, int)
    me_dtype b2_graph_inferred(const void *)
    int b2_graph_jit(const void *)
    const char *b2_graph_reduction_op(const void *)
    int b2_graph_reduction_axis_count(const void *)
    int b2_graph_reduction_axis(const void *, int)
    int b2_graph_reduction_keepdims(const void *)
    int b2_graph_reduction_has_initial(const void *)
    int b2_graph_reduction_has_where(const void *)
    const char *b2_graph_json(const void *)
    const char *b2_graph_map_json(const void *)
    const void *b2_graph_map_artifact(const void *)
    size_t b2_graph_stages(const void *)
    size_t b2_graph_intermediate(const void *)
    size_t b2_graph_plan_bytes(const void *)
    size_t b2_graph_schedule_bytes(const void *)
    size_t b2_graph_scratch(const void *)
    int b2_graph_stage_info(const void *, int, int64_t *, me_dtype *, size_t *, int *)
    int b2_graph_shape(const void *, int64_t *, me_dtype *)
    int b2_graph_map_shape(const void *, int64_t *)


cdef void raise_graph_error(int rc, b2_graph_error *error, b2_array_report *report=NULL) except *:
    if rc == -100:
        raise NotImplementedError("Build with miniexpr native graph preparation support")
    if rc == -7:
        raise MemoryError((<bytes>error.native.message).decode("utf-8", "replace"))
    from blosc2.menudet_kernel import MenudetError
    statuses = {-1: "invalid_graph", -2: "unsupported_requirement", -3: "invalid_signature",
                -4: "shape_error", -5: "binding_error", -6: "evaluation_error", -8: "unavailable_capability"}
    exception = MenudetError(
        f"{(<bytes>error.native.message).decode('utf-8', 'replace')} (node={error.node}, stage={error.stage})",
        status=statuses.get(rc, "native_error"), native_status=error.native.native_status,
        line=error.native.line, column=error.native.column)
    exception.node = error.node
    exception.stage = error.stage
    if report != NULL:
        exception.fp_status = {"flags": report.fp_flags, "supported": bool(report.fp_supported)}
    raise exception


cdef class _GraphHostInvocation:
    cdef bint closed
    cdef size_t active
    cdef object waiter


def _execute_graph_host_task(uintptr_t callback, uintptr_t invocation, size_t index,
                             _GraphHostInvocation state):
    cdef b2_graph_task_fn task = <b2_graph_task_fn>callback
    if state.closed:
        return
    state.active += 1
    try:
        with nogil:
            task(<void *>invocation,index)
    finally:
        state.active -= 1
        if not state.active and state.closed:
            state.waiter.set()


cdef int graph_host_fork_join(void *host, size_t count, b2_graph_task_fn task, void *invocation) noexcept with gil:
    cdef _GraphHostInvocation state = None
    futures = []
    try:
        from threading import Event
        state = _GraphHostInvocation()
        state.waiter = Event()  # Allocate join state before any job can be enqueued.
        from .resident_execution import resident_pool
        for index in range(count - 1):
            futures.append(resident_pool().submit(_execute_graph_host_task,
                <uintptr_t>task,<uintptr_t>invocation,index,state))
        # The synchronous caller is a worker too. This removes one pool
        # submission and avoids idling it while short native tasks run.
        with nogil:
            task(invocation,count - 1)
    except BaseException as error:
        if state is not None:
            state.closed = True
        (<object>host).append(error)
    finally:
        # result() is an inexpensive join when caller work let the future finish.
        # Join every started task even after submission/worker failures or an
        # interrupted wait: native invocation pointers must not outlive this call.
        for future in futures:
            while True:
                try:
                    future.result()
                    break
                except BaseException as error:
                    state.closed = True
                    (<object>host).append(error)
                    if future.done():
                        break
        # submit() can enqueue work and THEN fail while starting a thread. Such
        # a task has no returned Future. Close its gate before freeing native
        # state; join any native calls already entered, and let late jobs skip.
        if state is not None:
            state.closed = True
            while state.active:
                try:
                    state.waiter.wait()
                except BaseException as error:
                    (<object>host).append(error)
    return 1 if <object>host else 0


def native_graph_output_available():
    return bool(b2_graph_output_available() or b2_exec_available())


def native_graph_executor_available():
    return bool(b2_graph_native_executor_available() or b2_exec_available())


def native_graph_sources_available():
    return bool(b2_graph_sources_available() or b2_exec_available())


def menudet_legacy_adapter_available():
    return bool(b2_graph_sources_available())


include "b2nd_exec.pxi"


cdef class NativeGraphHandle:
    cdef void *_handle
    cdef object _typed

    def __cinit__(self, graph=None, int jit_mode=2, bint require_jit=False):
        cdef b2_graph_error error
        cdef bytes encoded
        cdef const char *json
        cdef size_t size
        cdef int rc
        cdef bytes math_bytes = (blosc2.jit_config.execution_options()["math_backend"] or "").encode("ascii")
        cdef const char *math_backend = <const char *>math_bytes if math_bytes else NULL
        self._handle = NULL
        self._typed = None
        if graph is None:
            return
        if jit_mode not in (0, 1, 2, 3):
            raise ValueError("Invalid graph JIT mode")
        if b2_exec_available() and not b2_graph_sources_available():
            from blosc2.typed_graph import TypedGraphHandle
            self._typed = TypedGraphHandle.from_json(
                graph, jit=None if jit_mode in (0, 3) else jit_mode == 1, require_jit=require_jit)
            return
        encoded = graph
        json = encoded
        size = len(encoded)
        with nogil:
            rc = b2_graph_prepare(json, size, jit_mode, require_jit, math_backend, &self._handle, &error)
        if rc:
            raise_graph_error(rc, &error)

    def __dealloc__(self):
        b2_graph_free(self._handle)

    def info(self):
        cdef int i
        if self._typed is not None:
            return self._typed.info()
        if self._handle == NULL:
            raise ValueError("Uninitialized graph handle")
        return {"inputs": {(<bytes>b2_graph_name(self._handle, i)).decode('utf-8'):
                           _numpy_dtype_from_me_dtype(b2_graph_dtype(self._handle, i))
                           for i in range(b2_graph_ninputs(self._handle))},
                "inferred_dtype": _numpy_dtype_from_me_dtype(b2_graph_inferred(self._handle)),
                "has_jit": bool(b2_graph_jit(self._handle)), "stages": b2_graph_stages(self._handle),
                "plan_metadata_bytes": b2_graph_plan_bytes(self._handle),
                "partitionable": bool(b2_graph_execution_capabilities(self._handle) & 1)}

    def reduction_info(self):
        """Borrowed root-reduction metadata; None for non-reduction graphs."""
        cdef const char *op
        cdef int count, i
        if self._typed is not None:
            return self._typed.reduction_info()
        if self._handle == NULL:
            raise ValueError("Uninitialized graph handle")
        op = b2_graph_reduction_op(self._handle)
        if op == NULL:
            return None
        count = b2_graph_reduction_axis_count(self._handle)
        axes = None if count < 0 else tuple(
            b2_graph_reduction_axis(self._handle, i) for i in range(count)
        )
        return {
            "op": (<bytes>op).decode("ascii"),
            "axes": axes,
            "keepdims": bool(b2_graph_reduction_keepdims(self._handle)),
            "initial": bool(b2_graph_reduction_has_initial(self._handle)),
            "where": bool(b2_graph_reduction_has_where(self._handle)),
        }

    def to_json(self):
        if self._typed is not None:
            return self._typed.to_json()
        if self._handle == NULL:
            raise ValueError("Uninitialized graph handle")
        return (<bytes>b2_graph_json(self._handle)).decode('utf-8')

    def map_json(self):
        if self._typed is not None:
            return self._typed.map_json()
        cdef const char *json = b2_graph_map_json(self._handle)
        if json == NULL:
            raise ValueError("Root reductions/final conversions cannot be exported as elementwise artifacts")
        return (<bytes>json).decode('utf-8')

    def resident_artifact(self):
        """Borrow the prepared map artifact, retaining this native plan owner."""
        if self._typed is not None:
            if self._typed.reduction_info() is not None:
                return None
            return self._typed._prefilter_artifact()
        if self._handle == NULL or b2_graph_map_json(self._handle) == NULL:
            return None
        cdef const void *artifact = b2_graph_map_artifact(self._handle)
        if artifact == NULL:
            return None
        cdef MenudetArtifactHandle result = MenudetArtifactHandle()
        result._borrowed = True
        result._handle = <void *>artifact
        result._owner = self
        result._artifact_document = <bytes>b2_graph_map_json(self._handle)
        return result

    def reduction_artifact(self):
        """Borrow a single-region reduction's elementwise map for block scheduling."""
        if self._typed is not None:
            return self._typed._prefilter_artifact()
        if self._handle == NULL or b2_graph_stages(self._handle) != 1:
            return None
        cdef const void *artifact = b2_graph_map_artifact(self._handle)
        if artifact == NULL:
            return None
        cdef MenudetArtifactHandle result = MenudetArtifactHandle()
        result._borrowed = True
        result._handle = <void *>artifact
        result._owner = self
        # The native-validated graph is immutable. Record a proof of an exact
        # input-only map once, rather than guessing from an expression string.
        import json
        document = json.loads(self.to_json())
        nodes = {node["id"]: node for node in document["nodes"]}
        root = nodes[document["root"]]
        if root["op"] == "input":
            result._identity_input = root["name"]
        if root["op"] in ("sum", "min", "max", "any", "all"):
            source = nodes[root["args"][0]]
            if source["op"] == "input":
                result._identity_input = source["name"]
        return result

    @staticmethod
    def from_expression(bytes expression, input_dtypes, int jit_mode=2, bint require_jit=False):
        cdef b2_graph_metadata metadata[128]
        cdef b2_graph_error error
        cdef int n = len(input_dtypes), i, rc
        cdef bytes name
        cdef list names = [key.encode('utf-8') for key in input_dtypes]
        cdef const char *text = expression
        cdef size_t length = len(expression)
        cdef NativeGraphHandle result = NativeGraphHandle()
        cdef bytes math_bytes = (blosc2.jit_config.execution_options()["math_backend"] or "").encode("ascii")
        cdef const char *math_backend = <const char *>math_bytes if math_bytes else NULL
        if jit_mode not in (0, 1, 2, 3):
            raise ValueError("Invalid graph JIT mode")
        if b2_exec_available() and not b2_graph_sources_available():
            from blosc2.typed_graph import TypedGraphHandle
            result._typed = TypedGraphHandle(
                expression.decode("utf-8"), input_dtypes,
                jit=None if jit_mode in (0, 3) else jit_mode == 1, require_jit=require_jit)
            return result
        if n > 128:
            raise ValueError("Native graph binding limit exceeded")
        memset(metadata, 0, sizeof(metadata))
        for i, dtype in enumerate(input_dtypes.values()):
            name = names[i]
            if b'\x00' in name:
                raise ValueError("Input names cannot contain NUL")
            metadata[i].name = name
            metadata[i].dtype = _me_dtype_from_numpy_dtype(np.dtype(dtype).newbyteorder('='))
        with nogil:
            rc = b2_graph_prepare_text(text, length, metadata, n, jit_mode, require_jit, math_backend, &result._handle, &error)
        if rc:
            raise_graph_error(rc, &error)
        return result

    def specialize(self, inputs, size_t tile_items=1024, size_t intermediate_budget=0):
        """inputs maps names to (dtype, shape); no buffers or array reads."""
        cdef b2_graph_metadata metadata[128]
        cdef b2_graph_error error
        cdef int n = len(inputs), i, j, rc
        cdef list names = [key.encode('utf-8') for key in inputs]
        cdef bytes name
        cdef NativeGraphSchedule result = NativeGraphSchedule()
        if self._typed is not None:
            return self._typed.specialize(inputs, tile_items, intermediate_budget)
        if self._handle == NULL:
            raise ValueError("Uninitialized graph handle")
        memset(metadata, 0, sizeof(metadata))
        if n > 128:
            raise ValueError("Native graph binding limit exceeded")
        for i, (dtype, shape) in enumerate(inputs.values()):
            name = names[i]
            if b'\x00' in name:
                raise ValueError("Input names cannot contain NUL")
            metadata[i].name = name
            metadata[i].dtype = _me_dtype_from_numpy_dtype(np.dtype(dtype).newbyteorder('='))
            metadata[i].rank = len(shape)
            if len(shape) > 16:
                raise ValueError("Native graph rank limit exceeded")
            for j in range(len(shape)):
                metadata[i].shape[j] = shape[j]
        with nogil:
            rc = b2_graph_specialize(self._handle, metadata, n, tile_items, intermediate_budget, &result._handle, &error)
        if rc:
            raise_graph_error(rc, &error)
        return result


cdef inline int _graph_execute_sources(const void *handle, const b2_array_source *sources, int n,
                                       const b2_array_view *destination, void *output, size_t capacity,
                                       unsigned raise_mask, b2_graph_report *report,
                                       b2_graph_error *error) noexcept nogil:
    if b2_graph_output_available():
        return b2_graph_execute_into(handle, NULL, sources, n, destination, raise_mask, report, error)
    return b2_graph_execute_sources(handle, sources, n, output, capacity, raise_mask, report, error)


cdef class NativeGraphSchedule:
    cdef void *_handle

    def __cinit__(self):
        self._handle = NULL

    def __dealloc__(self):
        b2_graph_schedule_free(self._handle)

    def info(self):
        cdef int64_t shape[16], domain[16]
        cdef me_dtype dtype
        cdef int rank = b2_graph_shape(self._handle, shape, &dtype)
        cdef int domain_rank = b2_graph_map_shape(self._handle, domain)
        if rank < 0:
            raise ValueError("Uninitialized graph schedule")
        return {"shape": tuple(shape[i] for i in range(rank)),
                "map_shape": tuple(domain[i] for i in range(domain_rank)),
                "dtype": _numpy_dtype_from_me_dtype(dtype),
                "intermediate_bytes": b2_graph_intermediate(self._handle),
                "schedule_metadata_bytes": b2_graph_schedule_bytes(self._handle),
                "iterator_scratch_bound": b2_graph_scratch(self._handle)}

    def stage_info(self, int stage):
        cdef int64_t shape[16]
        cdef me_dtype dtype
        cdef size_t capacity
        cdef int last
        cdef int rank = b2_graph_stage_info(self._handle, stage, shape, &dtype, &capacity, &last)
        if rank < 0:
            raise ValueError("Invalid stage or unavailable stage descriptions")
        return {"shape": tuple(shape[i] for i in range(rank)), "dtype": _numpy_dtype_from_me_dtype(dtype),
                "bytes": capacity, "last_consumer": last}

    def execute(self, inputs, unsigned raise_mask=0, *, out=None, size_t workers=1):
        cdef b2_array_view views[128]
        cdef b2_array_view destination
        cdef b2_graph_report report
        cdef b2_graph_error error
        cdef int n = len(inputs), i, rc
        cdef list names = [key.encode('utf-8') for key in inputs]
        cdef list owned = []
        cdef list executor_errors = []
        cdef bytes name
        cdef np.ndarray array, bound, output
        cdef size_t normalized = 0, capacity
        cdef b2_graph_fork_join_fn executor = graph_host_fork_join
        if workers > 1 and native_graph_executor_available():
            executor = b2_graph_native_fork_join
        if n > 128:
            raise ValueError("Native graph binding limit exceeded")
        memset(views, 0, sizeof(views))
        memset(&report,0,sizeof(report))
        info = self.info()
        output = np.empty(info['shape'], dtype=info['dtype']) if out is None else out
        if (<object>output).shape != info['shape'] or output.dtype != info['dtype']:
            raise ValueError("Graph output shape/dtype disagree with schedule")
        if not output.flags.writeable or not output.flags.aligned or not output.dtype.isnative:
            raise ValueError("Graph output must be writable, aligned and native-endian")
        if out is not None or workers > 1:
            if not b2_graph_output_available():
                raise NotImplementedError("Build with native destination descriptor support")
            memset(&destination,0,sizeof(destination))
            if array_view_binding(output,&destination) is not output:
                raise ValueError("Cannot establish output allocation bounds")
        capacity = output.nbytes
        for i, value in enumerate(inputs.values()):
            if not isinstance(value, np.ndarray):
                raise TypeError("Graph execution requires explicit NumPy buffers")
            array = value
            bound = array_view_binding(array, &views[i])
            if bound is not array:
                normalized += bound.nbytes
            owned.append(bound)
            name = names[i]
            if b'\x00' in name:
                raise ValueError("Input names cannot contain NUL")
            views[i].name = name
        with nogil:
            if workers > 1:
                rc = b2_graph_execute_parallel_into(self._handle,views,n,&destination,raise_mask,workers,
                    executor,<void *>executor_errors,&report,&error)
            elif out is None:
                rc = b2_graph_execute(self._handle, views, n, np.PyArray_DATA(output), capacity,
                                      raise_mask, &report, &error)
            else:
                rc = b2_graph_execute_into(self._handle,views,NULL,n,&destination,raise_mask,&report,&error)
        if executor_errors:
            raise executor_errors[0]
        if rc:
            raise_graph_error(rc, &error, &report.array)
        return output, {"temporary_bytes": report.array.temporary_bytes, "gathered_bytes": report.array.gathered_bytes,
                        "normalization_bytes": normalized, "zero_copy_tiles": report.array.zero_copy_tiles,
                        "evaluated_tiles": report.array.evaluated_tiles, "fp_flags": report.array.fp_flags,
                        "fp_supported": bool(report.array.fp_supported), "stages": report.stages,
                        "jit_stages": report.jit_stages, "interpreter_stages": report.interpreter_stages,
                        "intermediate_bytes": b2_graph_intermediate(self._handle),
                        "tasks": report.tasks or 1}

    def execute_sources(self, inputs, readers, unsigned raise_mask=0, *, bint native_spans=False, out=None):
        """Bind invocation-local metadata readers; native traversal owns all requests."""
        cdef b2_array_source sources[128]
        cdef graph_span_reader_state spans[128]
        cdef int n = len(inputs), i
        cdef list names = [key.encode('utf-8') for key in inputs]
        cdef list owned = [], states = []
        cdef np.ndarray output
        if not b2_graph_sources_available():
            raise NotImplementedError("Native runtime does not support graph storage readers")
        if n > 128 or set(readers) - set(inputs):
            raise ValueError("Invalid graph storage-reader bindings")
        memset(sources, 0, sizeof(sources))
        memset(spans, 0, sizeof(spans))
        info = self.info()
        if out is None:
            output = np.empty(info['shape'], dtype=info['dtype'])
        else:
            if not isinstance(out, np.ndarray):
                raise TypeError("Graph output requires a NumPy array")
            output = out
            if out.shape != info['shape'] or out.dtype != info['dtype']:
                raise ValueError("Graph output shape/dtype disagree with schedule")
            if (not output.flags.aligned or not output.flags.writeable or not output.dtype.isnative
                    or (not output.flags.c_contiguous and not b2_graph_output_available())):
                raise ValueError("Graph output must be writable, aligned and supported by the runtime")
            if any(isinstance(value, np.ndarray) and np.shares_memory(output, value) for value in inputs.values()):
                raise ValueError("Graph output must not overlap resident inputs")
        try:
            return self._execute_sources_bound(inputs, readers, raise_mask, native_spans,
                                               sources, spans, names, owned, states, output)
        finally:
            for i in range(n):
                if spans[i].dctx != NULL:
                    blosc2_free_ctx(spans[i].dctx)
                if spans[i].needs_free:
                    free(spans[i].chunk)

    cdef object _execute_sources_bound(self, object inputs, object readers, unsigned raise_mask,
                                      bint native_spans, b2_array_source *sources,
                                      graph_span_reader_state *spans, list names, list owned,
                                      list states, np.ndarray output):
        cdef b2_graph_report report
        cdef b2_graph_error error
        cdef int n = len(inputs), i, j, rc
        cdef b2_array_view destination
        cdef bytes name
        cdef object state, value
        cdef np.ndarray array, bound
        cdef size_t normalized = 0, capacity = output.nbytes
        cdef blosc2_dparams dparams
        cdef NDArray compressed
        memset(&destination,0,sizeof(destination))
        if b2_graph_output_available() and array_view_binding(output,&destination) is not output:
            raise ValueError("Cannot establish output allocation bounds")
        for i, (key, value) in enumerate(inputs.items()):
            name = names[i]
            if b'\x00' in name:
                raise ValueError("Input names cannot contain NUL")
            if key in readers:
                state = readers[key]
                states.append(state)
                sources[i].view.dtype = _me_dtype_from_numpy_dtype(state.dtype)
                sources[i].view.rank = len(state.reader.shape)
                if sources[i].view.rank > 16:
                    raise ValueError("Storage reader rank limit exceeded")
                for j in range(sources[i].view.rank):
                    sources[i].view.shape[j] = state.reader.shape[j]
                sources[i].read = storage_reader_callback
                sources[i].owner = <void *>state
                if native_spans:
                    if not isinstance(value, NDArray) or sources[i].view.rank != 1:
                        raise ValueError("Native span readers require 1-D compressed arrays")
                    compressed = value
                    if compressed.ndim != 1:
                        raise ValueError("Native span readers require 1-D compressed arrays")
                    spans[i].array = compressed.array
                    spans[i].origin = state.reader.start
                    spans[i].extent = state.reader.shape[0]
                    if spans[i].origin < 0 or spans[i].extent < 0 or spans[i].origin + spans[i].extent > compressed.array.shape[0]:
                        raise ValueError("Native span reader extent exceeds input shape")
                    dparams = compressed.array.sc.storage.dparams[0]
                    dparams.nthreads = 1
                    dparams.schunk = compressed.array.sc
                    dparams.typesize = compressed.array.sc.typesize
                    spans[i].dctx = blosc2_create_dctx(dparams)
                    if spans[i].dctx == NULL:
                        raise MemoryError("Cannot allocate native graph decoder")
                    sources[i].read = graph_span_reader_callback
                    sources[i].owner = &spans[i]
            else:
                if not isinstance(value, np.ndarray):
                    raise TypeError("Resident graph inputs require NumPy buffers")
                array = value
                bound = array_view_binding(array, &sources[i].view)
                if bound is not array:
                    normalized += bound.nbytes
                owned.append(bound)
            sources[i].view.name = name
        cdef void *output_data = np.PyArray_DATA(output)
        # Native span readers decompress with C-Blosc2 from the graph's callbacks, which must hold the GIL
        # for chunks of a codec or filter registered from Python (any chunk could use one)
        if _nogil_enter(not (native_spans and _python_ids_registered)):
            with nogil:
                rc = _graph_execute_sources(self._handle, sources, n, &destination, output_data, capacity,
                                            raise_mask, &report, &error)
            _nogil_exit()
        else:
            rc = _graph_execute_sources(self._handle, sources, n, &destination, output_data, capacity,
                                        raise_mask, &report, &error)
        for state in states:
            if state.error is not None:
                raise state.error
        if rc:
            raise_graph_error(rc, &error, &report.array)
        return output, {"temporary_bytes": report.array.temporary_bytes,
                        "gathered_bytes": report.array.gathered_bytes, "normalization_bytes": normalized,
                        "zero_copy_tiles": report.array.zero_copy_tiles, "evaluated_tiles": report.array.evaluated_tiles,
                        "fp_flags": report.array.fp_flags, "fp_supported": bool(report.array.fp_supported),
                        "stages": report.stages, "jit_stages": report.jit_stages,
                        "interpreter_stages": report.interpreter_stages,
                        "intermediate_bytes": b2_graph_intermediate(self._handle),
                        "maximum_reader_items": max(max((state.max_items for state in states), default=0),
                                                     max((spans[i].maximum_items for i in range(n)), default=0)),
                         "reader_bytes": sum(state.read_bytes for state in states) + sum(spans[i].read_bytes for i in range(n)),
                         "native_decoder_contexts": sum(spans[i].dctx != NULL for i in range(n)),
                         "input_materialization_bytes": 0}


def menudet_core_available():
    return bool(b2_core_prepare_available())


def menudet_artifact_available():
    return bool(b2_artifact_available())


def menudet_auto_jit_mode():
    return b2_artifact_auto_jit_mode()


def menudet_descriptor_available():
    return bool(b2_artifact_descriptor_available())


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
    """Owned immutable native handle; no Python artifact decoding or source execution."""
    cdef void *_handle
    cdef object _owner
    cdef bint _borrowed
    cdef bint _is_core
    cdef int _jit_mode
    cdef bint _infer_output
    cdef bytes _artifact_document
    cdef bytes _recipe_document
    cdef object _attested_graph
    cdef object _resident_meta
    cdef public object _identity_input

    cdef inline const char *_native_source(self):
        return b2_core_kernel_source(self._handle) if self._is_core else b2_artifact_source(self._handle)

    cdef inline const char *_native_entry(self):
        return b2_core_kernel_entry(self._handle) if self._is_core else b2_artifact_entry(self._handle)

    cdef inline int _native_ninputs(self):
        return b2_core_kernel_ninputs(self._handle) if self._is_core else b2_artifact_ninputs(self._handle)

    cdef inline const char *_native_name(self, int i):
        return b2_core_kernel_name(self._handle, i) if self._is_core else b2_artifact_name(self._handle, i)

    cdef inline me_dtype _native_dtype(self, int i):
        return b2_core_kernel_dtype(self._handle, i) if self._is_core else b2_artifact_dtype(self._handle, i)

    cdef inline me_dtype _native_output(self) noexcept nogil:
        return b2_core_kernel_output(self._handle) if self._is_core else b2_artifact_output(self._handle)

    cdef inline me_dtype _native_inferred(self):
        return b2_core_kernel_inferred(self._handle) if self._is_core else b2_artifact_inferred(self._handle)

    cdef inline size_t _native_width(self, int i):
        return b2_core_kernel_width(self._handle, i) if self._is_core else b2_artifact_width(self._handle, i)

    cdef inline int _native_cardinality(self):
        return b2_core_kernel_cardinality(self._handle) if self._is_core else b2_artifact_cardinality(self._handle)

    cdef inline int _native_rank(self):
        return b2_core_kernel_rank(self._handle) if self._is_core else b2_artifact_rank(self._handle)

    cdef inline int _native_jit(self):
        return b2_core_kernel_jit(self._handle) if self._is_core else b2_artifact_jit(self._handle)

    cdef inline int _native_partitionable(self):
        return b2_core_kernel_partitionable(self._handle) if self._is_core else b2_artifact_partitionable(self._handle)

    cdef inline const char *_native_version(self):
        return b2_core_kernel_version(self._handle) if self._is_core else b2_artifact_version(self._handle)

    cdef inline const char *_native_execution_kind(self):
        return (b2_core_kernel_execution_kind(self._handle) if self._is_core
                else b2_artifact_execution_kind(self._handle))

    cdef inline const char *_native_math(self):
        return b2_core_kernel_math(self._handle) if self._is_core else b2_artifact_math(self._handle)

    cdef inline const char *_native_math_ulp(self):
        return b2_core_kernel_math_ulp(self._handle) if self._is_core else b2_artifact_math_ulp(self._handle)

    cdef inline const char *_native_fp(self):
        return b2_core_kernel_fp(self._handle) if self._is_core else b2_artifact_fp(self._handle)

    cdef void *_load_legacy_handle(self, b2_artifact_error *error) except *:
        cdef void *legacy = NULL
        cdef int rc
        cdef const char *json = self._artifact_document
        cdef size_t size = len(self._artifact_document)
        cdef me_jit_options native_options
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
        with nogil:
            if self._infer_output:
                rc = b2_artifact_load_inferred(json, size, self._jit_mode, &native_options, &legacy, error)
            else:
                rc = b2_artifact_load_options(json, size, self._jit_mode, &native_options, &legacy, error)
        if rc:
            raise_artifact_error(rc, error)
        return legacy

    def __cinit__(self, bytes artifact=None, int jit_mode=0, bint infer_output=False):
        cdef b2_artifact_error error
        cdef int rc
        cdef const char *json
        cdef const char *display_ptr
        cdef const char *compile_ptr
        cdef size_t size, n, nc, i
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
        self._is_core = False
        self._jit_mode = jit_mode
        self._infer_output = infer_output
        if artifact is None:
            return
        self._artifact_document = artifact
        if b2_exec_available():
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
            self._is_core = True
            return
        json = artifact
        size = len(artifact)
        if infer_output and not b2_artifact_load_inferred_available():
            raise NotImplementedError(
                "Build with miniexpr inferred-output artifact support"
            )
        with nogil:
            if infer_output:
                rc = b2_artifact_load_inferred(json, size, jit_mode, &native_options, &self._handle, &error)
            else:
                rc = b2_artifact_load_options(json, size, jit_mode, &native_options, &self._handle, &error)
        if rc:
            raise_artifact_error(rc, &error)

    def __dealloc__(self):
        # Cyclic GC may clear _owner before __dealloc__. Native ownership must
        # not depend on a Python reference which tp_clear can replace with None.
        if not self._borrowed:
            if self._is_core:
                b2_core_kernel_free(self._handle)
            else:
                b2_artifact_free(self._handle)

    @staticmethod
    def prepare_source(bytes version, bytes source, inputs, captures, output_dtype=None,
                       cardinality="elementwise", int ndim=0, casting="unsafe", int jit_mode=0,
                       recipe=None, bint integer_powers=False):
        """Specialize binary captures and typed slots without a JSON round trip."""
        if not b2_core_prepare_available():
            raise NotImplementedError("Build with direct miniexpr preparation support")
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
        if b2_exec_available():
            with nogil:
                rc = b2_core_kernel_prepare(version_ptr, source_ptr, source_ptr, &signature, jit_mode,
                                            0, &native_options, 1, &handle._handle, &error)
            if rc:
                raise_artifact_error(rc, &error)
            handle._is_core = True
        else:
            with nogil:
                rc = b2_artifact_prepare_source(version_ptr, source_ptr, &signature, jit_mode,
                                               &native_options, &handle._handle, &error)
            if rc:
                raise_artifact_error(rc, &error)
        handle._jit_mode = jit_mode
        handle._artifact_document = b""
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
            "source": (<bytes>self._native_source()).decode("utf-8"),
            "entry_point": (<bytes>self._native_entry()).decode("utf-8"),
            "inputs": {(<bytes>self._native_name(i)).decode("utf-8"):
                       _numpy_dtype_from_me_dtype(self._native_dtype(i))
                       for i in range(self._native_ninputs())},
            "output_dtype": _numpy_dtype_from_me_dtype(self._native_output()),
            "jit": bool(self._native_jit()),
            "execution_kind": (<bytes>self._native_execution_kind()).decode("ascii"),
            "math_backend": (<bytes>self._native_math()).decode("ascii"),
            "sleef_accuracy": (<bytes>self._native_math_ulp()).decode("ascii"),
            "fp_mode": (<bytes>self._native_fp()).decode("ascii"),
        }

    cdef object signature_dtype(self, int index):
        cdef me_dtype dtype = self._native_output() if index < 0 else self._native_dtype(index)
        cdef size_t width = self._native_width(index)
        if dtype == ME_STRING:
            return np.dtype(f"U{width // 4}")
        if dtype == ME_BYTES:
            return np.dtype(f"S{width}")
        return _numpy_dtype_from_me_dtype(dtype)

    def _has_core_kernel(self):
        return True if self._is_core else bool(b2_exec_artifact_has_core(self._handle))

    def descriptor_info(self):
        """Authoritative draft native signature; unavailable on older pinned builds."""
        if not b2_artifact_descriptor_available():
            raise NotImplementedError("Build with draft miniexpr descriptor support")
        partitionable = self._native_partitionable()
        return {
            "schema_version": (<bytes>self._native_version()).decode("ascii"),
            "inputs": {(<bytes>self._native_name(i)).decode("utf-8"):
                       self.signature_dtype(i) for i in range(self._native_ninputs())},
            "output_dtype": self.signature_dtype(-1),
            "inferred_dtype": (None if self._native_inferred() == ME_AUTO else
                               _numpy_dtype_from_me_dtype(self._native_inferred())),
            "cardinality": "block_scalar" if self._native_cardinality() == 1 else "elementwise",
            "ndim": self._native_rank(),
            "native_partitionable": None if partitionable < 0 else bool(partitionable),
            "math_backend": (<bytes>self._native_math()).decode("ascii"),
            "sleef_accuracy": (<bytes>self._native_math_ulp()).decode("ascii"),
            "fp_mode": (<bytes>self._native_fp()).decode("ascii"),
        }

    def evaluate_block(self, inputs, block_shape, *, logical_shape=None, block_origin=None, valid_mask=None,
                       bint return_status=False, unsigned fp_raise=0, _output=None):
        """Evaluate one explicit logical block; never infer ND coordinates from a physical tile."""
        cdef b2_artifact_fp_status fp_status
        from math import prod

        if not b2_artifact_descriptor_available():
            raise NotImplementedError("Build with draft miniexpr descriptor support")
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
        descriptor.ndim = self._native_rank()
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
        output_shape = () if self._native_cardinality() == 1 else block_shape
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
                if self._is_core:
                    rc = b2_core_kernel_eval_status(
                        self._handle, bindings, <int>n, np.PyArray_DATA(output),
                        &descriptor, fp_raise, &fp_status if (return_status or fp_raise) else NULL, &error)
                elif return_status or fp_raise:
                    rc = b2_artifact_eval_status(self._handle, bindings, <int>n, np.PyArray_DATA(output), &descriptor, fp_raise, &fp_status, &error)
                else:
                    rc = b2_artifact_eval_ex(self._handle, bindings, <int>n, np.PyArray_DATA(output), &descriptor, &error)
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
        if not b2_exec_available() or n == 0 or rank > 16 or n > 128 or tile_items == 0:
            return None
        sig_names = [
            (<bytes>self._native_name(k)).decode("utf-8")
            for k in range(self._native_ninputs())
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
            if self._is_core:
                rc = b2_exec_prepare_core_kernel(
                    self._handle, red_code, &opts if red_code else NULL, &plan, &error)
            else:
                rc = b2_exec_prepare_artifact_kernel(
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
        cdef b2_array_view *views = NULL
        cdef b2_array_view mask_view
        cdef b2_array_options options
        cdef b2_array_report report
        cdef b2_artifact_error error
        cdef int64_t domain[16]
        cdef int64_t result_shape[16]
        cdef int rank = len(shape), result_rank, rc, n = len(inputs), i, j
        cdef me_dtype result_dtype
        cdef size_t output_bytes
        cdef np.ndarray array, output, initial_array
        cdef bytes name
        cdef list names = [value.encode('utf-8') for value in inputs]
        cdef list owned = []
        cdef size_t normalization_bytes = 0
        cdef np.ndarray bound
        memset(&options, 0, sizeof(options))
        memset(&error, 0, sizeof(error))
        if rank > 16 or n > 128:
            raise ValueError("Native array rank/input limit exceeded")
        typed_res = self._cblosc2_eval_array(
            inputs, shape, reduction, axes, keepdims, initial, where, accumulator, tile_items)
        if typed_res is not None:
            return typed_res
        cdef void *eval_handle = self._handle
        cdef void *legacy_handle = NULL
        for i in range(rank):
            domain[i] = shape[i]
        options.version = 1
        options.reduction = {None: 0, 'sum': 1, 'prod': 2, 'min': 3, 'max': 4, 'any': 5, 'all': 6}[reduction]
        options.naxes = 0 if reduction is None else -1 if axes is None else len(axes)
        if options.naxes > 16:
            if legacy_handle != NULL:
                b2_artifact_free(legacy_handle)
            raise ValueError("Too many reduction axes")
        if axes is not None:
            for i in range(options.naxes):
                options.axes[i] = axes[i]
        options.keepdims = keepdims
        options.accumulator = ME_AUTO if accumulator is None else _me_dtype_from_numpy_dtype(np.dtype(accumulator))
        options.tile_items = tile_items
        try:
            if self._is_core:
                if not b2_array_sources_available() or not self._artifact_document:
                    from blosc2.menudet_kernel import MenudetError
                    raise MenudetError("Native runtime does not support logical arrays",
                                       status="unsupported_requirement")
                legacy_handle = self._load_legacy_handle(&error)
                eval_handle = legacy_handle
            with nogil:
                rc = b2_array_shape(eval_handle, rank, domain, &options, &result_rank, result_shape, &result_dtype, &error)
            if rc:
                raise_artifact_error(rc, &error)
            output = np.empty(tuple(result_shape[i] for i in range(result_rank)), dtype=_numpy_dtype_from_me_dtype(result_dtype))
            output_bytes = output.nbytes
            if initial is not None:
                initial_array = np.asarray(initial, dtype=output.dtype)
                if initial_array.ndim != 0:
                    raise ValueError("initial must be a scalar")
                options.initial = np.PyArray_DATA(initial_array)
            if where is not None:
                array = np.asarray(where)
                if array.dtype != np.dtype('bool'):
                    raise TypeError("Participating mask must have bool dtype")
                bound = array_view_binding(array, &mask_view)
                if bound is not array:
                    normalization_bytes += bound.nbytes
                owned.append(bound)
                options.where = &mask_view
            if n:
                views = <b2_array_view *>calloc(n, sizeof(b2_array_view))
                if views == NULL:
                    raise MemoryError()
            for i, value in enumerate(inputs.values()):
                array = np.asarray(value)
                bound = array_view_binding(array, &views[i])
                if bound is not array:
                    normalization_bytes += bound.nbytes
                owned.append(bound)
                name = names[i]
                if b'\x00' in name:
                    raise ValueError("Input names cannot contain NUL")
                views[i].name = name
            with nogil:
                rc = b2_array_eval(eval_handle, views, n, rank, domain, &options,
                                   np.PyArray_DATA(output), output_bytes, &report, &error)
            if rc:
                raise_artifact_error(rc, &error)
            return output, {"temporary_bytes": report.temporary_bytes, "gathered_bytes": report.gathered_bytes,
                            "normalization_bytes": normalization_bytes,
                            "zero_copy_tiles": report.zero_copy_tiles, "evaluated_tiles": report.evaluated_tiles,
                            "fp_flags": report.fp_flags, "fp_supported": bool(report.fp_supported)}
        finally:
            free(views)
            if legacy_handle != NULL:
                b2_artifact_free(legacy_handle)

    def resident_prefilter(self, shape, workers=1, block_items=32768, chunk_items=0, graph=None):
        """Private reusable native scheduler for proven contiguous resident maps."""
        return MenudetResidentPrefilter(self, shape, workers, block_items, chunk_items, graph)

    def rebind_resident_prefilter(self, context, shape, int workers=1, int block_items=32768,
                                  int64_t chunk_items=0, NativeGraphHandle graph=None):
        """Rebind an idle resident prefilter context when worker/itemsize geometry matches."""
        cdef MenudetResidentPrefilter prefilter
        if isinstance(context, MenudetResidentPrefilter):
            prefilter = <MenudetResidentPrefilter>context
            if not prefilter.running and prefilter._rebind(
                    self, shape, workers, block_items, chunk_items, graph):
                return prefilter
        return MenudetResidentPrefilter(self, shape, workers, block_items, chunk_items, graph)

    def evaluate_prefilter(self, inputs, out=None, numpy_out=None, _chunk_range=None,
                           _driver_input=None, _nthreads=None, _block_items=None, _diagonal=None,
                           _chunk_indices=None, _reduction_op=None, _reduction_out=None,
                           _candidate_blocks=None, _prune_chunks=False,
                           _skip_identity=True, _arg_indices=None):
        """Run an artifact through C-Blosc2 scheduling into Blosc2 or NumPy."""
        if not menudet_prefilter_inputs_eligible(
                inputs, allow_numpy=numpy_out is not None or out is not None or _reduction_out is not None,
                output=out, output_dtype=self.signature_dtype(-1)):
            raise NotImplementedError("Inputs are not eligible for Menudet prefilter execution")
        signature = self.descriptor_info()
        if set(inputs) != set(signature["inputs"]):
            raise ValueError("Menudet prefilter input names disagree with signature")
        if (signature["cardinality"] != "elementwise"
                or signature["ndim"] not in (0, (out.ndim if not inputs and out is not None else 1))):
            raise ValueError("Menudet prefilters require matching-rank elementwise kernels")
        if any(value.dtype != signature["inputs"][name] for name, value in inputs.items()):
            raise TypeError("Menudet prefilter input dtype disagrees with signature")
        first = next((value for value in inputs.values() if isinstance(value, NDArray)), out)
        if first is None:
            raise ValueError("An output NDArray is required to schedule an input-free prefilter")
        if inputs and first.ndim > 1 and signature["ndim"]:
            raise ValueError("N-D Menudet prefilters require context-free kernels")
        if _diagonal is not None and (inputs or first.ndim != 2 or out is None):
            raise ValueError("Diagonal scheduling requires input-free 2-D NDArray output")
        block_items = int(np.prod(first.blocks))
        chunk_items = int(np.prod(first.chunks))
        reduction_op = B2_REDUCE_NONE
        reduction_src_type = -1
        reduction_acc_type = -1
        if _reduction_op is not None or _reduction_out is not None:
            if (not inputs or out is not None or numpy_out is not None or _chunk_range is not None
                    or _chunk_indices is not None or _block_items is not None
                    or _candidate_blocks is not None or _prune_chunks):
                raise ValueError("Prefilter reductions require direct full-domain compressed inputs")
            reduction_op = _menudet_reduce_op_code(_reduction_op)
            reduction_src_type = _menudet_reduce_type_code(self.signature_dtype(-1))
            if (type(_reduction_out) is not np.ndarray
                    or _reduction_out.ndim != 1
                    or _reduction_out.size != (4 if reduction_op == B2_REDUCE_MOMENTS
                                               else (first.size + block_items - 1) // block_items)
                    or not _reduction_out.flags.c_contiguous or not _reduction_out.flags.aligned
                    or not _reduction_out.flags.writeable):
                raise ValueError("Prefilter reduction output must be a 1-D writable aligned C-contiguous array")
            reduction_acc_type = _menudet_reduce_type_code(_reduction_out.dtype)
            if reduction_op == B2_REDUCE_MOMENTS and (
                    first.ndim != 1 or first.chunks[0] % first.blocks[0]):
                raise ValueError("Moments prefilters require aligned 1-D chunks")
            if reduction_op == B2_REDUCE_MOMENTS and any(
                    type(value) is np.ndarray and np.shares_memory(_reduction_out, value)
                    for value in inputs.values()):
                raise ValueError("Moments partials must not overlap an input")
            if (reduction_op == B2_REDUCE_NONE or reduction_src_type < 0 or reduction_acc_type < 0
                    or (_arg_indices is None and not b2_block_reduce_supported(
                        reduction_op, reduction_src_type, reduction_acc_type))):
                raise ValueError("Unsupported Menudet prefilter reduction signature")
        if _arg_indices is not None:
            if (not b2_shared_reduction_rules_available()
                    or _reduction_op not in ("native_min", "native_max") or _reduction_out is None
                    or first.ndim != 1 or first.chunks[0] % first.blocks[0]
                    or type(_arg_indices) is not np.ndarray or _arg_indices.ndim != 1
                    or _arg_indices.size != _reduction_out.size or _arg_indices.dtype != np.dtype("int64")
                    or not _arg_indices.flags.c_contiguous or not _arg_indices.flags.aligned
                    or not _arg_indices.flags.writeable or _reduction_out.dtype != self.signature_dtype(-1)
                    or np.shares_memory(_arg_indices, _reduction_out)):
                raise ValueError("Invalid native index reduction buffers")
        identity_map = (
            bool(_skip_identity) and _reduction_out is not None and len(inputs) == 1
            and self._identity_input in inputs and first.dtype == self.signature_dtype(-1)
        )
        if _candidate_blocks is not None or _prune_chunks:
            if (_candidate_blocks is None or not inputs or first.ndim != 1 or _reduction_out is not None
                    or _chunk_range is not None or _chunk_indices is not None or _block_items is not None):
                raise ValueError("Candidate-block prefilters require 1-D full-domain inputs")
            if _prune_chunks and out is None:
                raise ValueError("Pruned prefilter chunks require a Blosc2 NDArray output")
            _candidate_blocks = np.ascontiguousarray(_candidate_blocks, dtype=np.uint8)
            if (_candidate_blocks.ndim != 1
                    or _candidate_blocks.size < first.schunk.nchunks * (chunk_items // block_items)):
                raise ValueError("Candidate-block bitmap is shorter than the chunk/block grid")
        if _block_items is not None:
            if (numpy_out is None or out is not None or _block_items <= 0
                    or chunk_items % _block_items or _block_items % block_items):
                raise ValueError("Invalid NumPy prefilter batch layout")
            block_items = _block_items
        block_bytes = sum(block_items * value.dtype.itemsize for value in inputs.values()
                          if isinstance(value, NDArray))
        threads = (max(1, min(blosc2.nthreads, (32 * 1024**2) // block_bytes))
                   if block_bytes else blosc2.nthreads)
        if _nthreads is not None:
            if (numpy_out is None and _reduction_out is None) or not 1 <= _nthreads <= threads:
                raise ValueError("Invalid NumPy prefilter thread count")
            threads = _nthreads
        if _chunk_range is not None:
            if numpy_out is None or out is not None:
                raise ValueError("Prefilter chunk ranges require a direct NumPy output")
            begin, end = _chunk_range
            if not 0 <= begin < end <= first.schunk.nchunks:
                raise ValueError("Invalid prefilter chunk range")
            threads = 1
        if _chunk_indices is not None:
            if (numpy_out is None and out is None) or _chunk_range is not None:
                raise ValueError("Selected prefilter chunks require Blosc2 or NumPy output and no chunk range")
            if out is None:
                # NumPy callers can claim chunks from a shared queue across
                # coarse workers. Compressed output retains block threading.
                threads = 1
        if out is None and numpy_out is None and _reduction_out is None:
            numpy_out = np.empty(first.shape, dtype=self.signature_dtype(-1))
        if numpy_out is not None:
            if out is not None:
                raise ValueError("Cannot specify both Blosc2 and NumPy prefilter outputs")
            if (type(numpy_out) is not np.ndarray or numpy_out.shape != first.shape
                    or numpy_out.dtype != self.signature_dtype(-1)):
                raise ValueError("NumPy prefilter output must match the input shape and result dtype")
            if (not numpy_out.flags.c_contiguous or not numpy_out.flags.aligned
                    or not numpy_out.flags.writeable):
                raise ValueError("NumPy prefilter output must be writable, aligned and C-contiguous")
            if any(type(value) is np.ndarray and np.shares_memory(numpy_out, value)
                   for value in inputs.values()):
                raise ValueError("NumPy prefilter output must not overlap an input")
        if _driver_input is not None:
            if ((numpy_out is None and _reduction_out is None) or type(_driver_input) is not np.ndarray
                    or _driver_input.dtype != np.dtype("uint8")
                    or not _driver_input.flags.c_contiguous
                    or _driver_input.nbytes != chunk_items * self.signature_dtype(-1).itemsize):
                raise ValueError("Invalid shared prefilter driver buffer")
        if out is None:
            # Only a scheduling context is needed: no full-domain placeholder
            # container and no result chunks are stored for a NumPy sink.
            output = blosc2.uninit((chunk_items,), dtype=self.signature_dtype(-1),
                                  chunks=(chunk_items,), blocks=(block_items,),
                                  cparams=blosc2.CParams(clevel=1, nthreads=threads))
            if _chunk_range is None:
                _chunk_range = (0, first.schunk.nchunks)
        else:
            if (type(out) is not blosc2.NDArray or out.shape != first.shape
                    or out.dtype != self.signature_dtype(-1)
                    or out.chunks != first.chunks or out.blocks != first.blocks):
                raise ValueError("Menudet prefilter output must match the input grid and result dtype")
            if any(out is source for source in inputs.values()):
                raise ValueError("Menudet prefilter output must not alias an input")
            output = out
        return output._execute_menudet_prefilter(
            self, inputs, numpy_out=numpy_out, chunk_range=_chunk_range,
            driver_input=_driver_input, diagonal=_diagonal, chunk_indices=_chunk_indices,
            reduction_out=_reduction_out, reduction_op=reduction_op,
            reduction_src_type=reduction_src_type, reduction_acc_type=reduction_acc_type,
            candidate_blocks=_candidate_blocks, prune_chunks=bool(_prune_chunks),
            identity_map=identity_map, arg_indices=_arg_indices)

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
        if not b2_exec_available() or n == 0 or rank > 16 or n > 128 or tile_items == 0:
            return None
        sig_names = [
            (<bytes>self._native_name(k)).decode("utf-8")
            for k in range(self._native_ninputs())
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
            if self._is_core:
                rc = b2_exec_prepare_core_kernel(self._handle, 0, NULL, &plan, &error)
            else:
                rc = b2_exec_prepare_artifact_kernel(self._handle, 0, NULL, &plan, &error)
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
        cdef b2_array_source *sources = NULL
        cdef b2_array_options options
        cdef b2_array_report report
        cdef b2_artifact_error error
        cdef int64_t domain[16]
        cdef int64_t result_shape[16]
        cdef int rank = len(shape), result_rank, rc, n = len(inputs), i, j
        cdef me_dtype result_dtype
        cdef size_t output_bytes
        cdef np.ndarray array, bound, output
        cdef bytes name
        cdef object state, value
        cdef list names = [key.encode('utf-8') for key in inputs]
        cdef list owned = []
        cdef list states = []
        if not b2_array_sources_available() and not b2_exec_available():
            raise NotImplementedError("Native runtime does not support storage readers")
        if rank > 16 or n > 128 or tile_items == 0 or tile_items > 2147483647:
            raise ValueError("Invalid storage-reader rank, input count or tile size")
        typed_res = self._cblosc2_eval_sources(inputs, readers, shape, tile_items)
        if typed_res is not None:
            return typed_res
        if not b2_array_sources_available():
            raise NotImplementedError("Native runtime does not support storage readers")
        cdef void *eval_handle = self._handle
        cdef void *legacy_handle = NULL
        if self._is_core:
            if not self._artifact_document:
                raise NotImplementedError("Native runtime does not support storage readers")
            legacy_handle = self._load_legacy_handle(&error)
            eval_handle = legacy_handle
        memset(&options, 0, sizeof(options))
        options.version = 1
        options.tile_items = tile_items
        for i in range(rank):
            domain[i] = shape[i]
        try:
            with nogil:
                rc = b2_array_shape(eval_handle, rank, domain, &options, &result_rank, result_shape, &result_dtype, &error)
            if rc:
                raise_artifact_error(rc, &error)
            output = np.empty(tuple(result_shape[i] for i in range(result_rank)), dtype=_numpy_dtype_from_me_dtype(result_dtype))
            output_bytes = output.nbytes
            if n:
                sources = <b2_array_source *>calloc(n, sizeof(b2_array_source))
                if sources == NULL:
                    raise MemoryError()
            for i, (key, value) in enumerate(inputs.items()):
                name = names[i]
                if b'\x00' in name:
                    raise ValueError("Input names cannot contain NUL")
                if key in readers:
                    state = readers[key]
                    states.append(state)
                    sources[i].view.dtype = _me_dtype_from_numpy_dtype(state.dtype)
                    sources[i].view.rank = len(state.reader.shape)
                    if sources[i].view.rank > 16:
                        raise ValueError("Storage reader rank limit exceeded")
                    for j in range(sources[i].view.rank):
                        sources[i].view.shape[j] = state.reader.shape[j]
                    sources[i].read = storage_reader_callback
                    sources[i].owner = <void *>state
                else:
                    array = np.asarray(value)
                    bound = array_view_binding(array, &sources[i].view)
                    owned.append(bound)
                sources[i].view.name = name
            with nogil:
                rc = b2_array_eval_sources(eval_handle, sources, n, rank, domain, &options,
                    np.PyArray_DATA(output), output_bytes, &report, &error)
            for state in states:
                if state.error is not None:
                    raise state.error
            if rc:
                raise_artifact_error(rc, &error)
            return output, {"temporary_bytes": report.temporary_bytes,
                "gathered_bytes": report.gathered_bytes, "evaluated_tiles": report.evaluated_tiles,
                "zero_copy_tiles": report.zero_copy_tiles, "fp_flags": report.fp_flags,
                "fp_supported": bool(report.fp_supported), "tile_items": tile_items,
                "maximum_reader_items": max((state.max_items for state in states), default=0),
                "reader_bytes": sum(state.read_bytes for state in states)}
        finally:
            free(sources)
            if legacy_handle != NULL:
                b2_artifact_free(legacy_handle)

    def typed_plan(self):
        """Borrow the prepared kernel and its immutable compiler/FP policy."""
        cdef _TypedExecPlan result = _TypedExecPlan()
        cdef me_error error
        cdef int rc
        memset(&error, 0, sizeof(error))
        with nogil:
            if self._is_core:
                rc = b2_exec_prepare_core_kernel(self._handle, 0, NULL, &result._plan, &error)
            else:
                rc = b2_exec_prepare_artifact_kernel(self._handle, 0, NULL, &result._plan, &error)
        if rc:
            raise_exec_error(rc, &error)
        result._borrowed_owners = (self,)
        if b2_exec_describe(result._plan, &result._info):
            raise ValueError("Cannot describe borrowed kernel plan")
        return result

    def evaluate_partitions(self, inputs, domain, partitions, selection=None,
                            unsigned raise_mask=0, size_t max_decode_bytes=67108864,
                            size_t max_gather_bytes=67108864, bint _allow_unsupported=False):
        """Evaluate an authored Menudet kernel across immutable logical partitions."""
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
        cdef _TypedSourceState cb_state
        cdef size_t ndim = len(domain), n = len(inputs), i, j
        cdef int rc, admitted = 0, has_arrays = 0, has_views = 0, has_sources = 0
        if not b2_exec_available():
            raise NotImplementedError("Build with the C-Blosc2 typed executor")
        if ndim > 16 or len(partitions) != ndim or n > 128:
            raise ValueError("Invalid partition rank or input limit")
        memset(&spec, 0, sizeof(spec))
        memset(&info, 0, sizeof(info))
        memset(&report, 0, sizeof(report))
        memset(&error, 0, sizeof(error))
        with nogil:
            if self._is_core:
                rc = b2_exec_prepare_core_kernel(self._handle, 0, NULL, &plan, &error)
            else:
                rc = b2_exec_prepare_artifact_kernel(self._handle, 0, NULL, &plan, &error)
        if rc:
            raise_exec_error(rc, &error)
        try:
            if b2_exec_describe(plan, &info):
                raise ValueError("Cannot describe partition plan")
            if n != info.ninputs:
                raise ValueError("Partition input count mismatch")
            sig_names = [
                (<bytes>self._native_name(k)).decode("utf-8")
                for k in range(self._native_ninputs())
            ]
            if set(inputs) != set(sig_names):
                raise ValueError("Partition input names disagree with signature")
            ordered = [inputs[name] for name in sig_names]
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
                elif hasattr(value, "dtype") and hasattr(value, "shape") and callable(getattr(value, "read", None)):
                    src_dtype = np.dtype(value.dtype).newbyteorder("=")
                    src_shape = tuple(value.shape)
                    if len(src_shape) > 16:
                        raise ValueError("Partition input rank exceeded")
                    cb_state = _TypedSourceState(value, src_dtype, None)
                    cb_states.append(cb_state)
                    sources[i].dtype = _me_dtype_from_numpy_dtype(src_dtype)
                    sources[i].itemsize = src_dtype.itemsize
                    sources[i].ndim = len(src_shape)
                    for j, ext in enumerate(src_shape):
                        sources[i].shape[j] = ext
                    sources[i].read = _typed_source_read_cb
                    sources[i].context = <void *>cb_state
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
            for i in range(ndim):
                spec.domain[i] = domain[i]
                spec.partitions[i] = partitions[i]
            if selection is not None:
                sel_start, sel_stop = selection
                if len(sel_start) != ndim or len(sel_stop) != ndim:
                    raise ValueError("Invalid partition selection rank")
                spec.has_selection = 1
                for i in range(ndim):
                    spec.sel_start[i] = sel_start[i]
                    spec.sel_stop[i] = sel_stop[i]
            with nogil:
                rc = b2_exec_specialize_partitions(
                    plan, metadata if n else NULL, n, &spec, 64 * 1024 * 1024, &schedule, &error)
            if rc:
                raise_exec_error(rc, &error)
            if b2_exec_schedule_describe(schedule, &info):
                raise ValueError("Cannot describe partition schedule")
            # Only this metadata/header-only admission result may select an old
            # wrapper route. Never catch execution exceptions to infer admission.
            with nogil:
                rc = b2_exec_admit_partitions(
                    schedule, arrays if has_arrays else NULL, views if has_views else NULL,
                    sources if has_sources else NULL, n, &admitted, &error)
            if rc:
                raise_exec_error(rc, &error)
            if not admitted:
                if _allow_unsupported:
                    return None
                raise NotImplementedError("Partition storage binding is not admitted")
            out_shape = tuple(info.output_shape[i] for i in range(info.output_ndim))
            out_dtype = self.signature_dtype(-1)
            output = np.empty(out_shape, dtype=out_dtype)
            out_bytes = <size_t>output.nbytes
            out_ptr = <void *>np.PyArray_DATA(output) if out_bytes else NULL
            with nogil:
                rc = b2_exec_execute_partitions(
                    schedule, arrays if has_arrays else NULL, views if has_views else NULL,
                    sources if has_sources else NULL, n, out_ptr, out_bytes, raise_mask,
                    max_decode_bytes, max_gather_bytes, &report, &error)
            for cb_state in cb_states:
                if cb_state.error is not None:
                    raise cb_state.error
            if rc:
                raise _typed_exec_error(
                    rc, (<bytes>error.message).decode("utf-8", "replace"),
                    report.execution.fp.flags, report.execution.fp.supported, 0, 0)
            return output, {
                "route": "c-blosc2-logical-partitions",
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
        output = np.empty(shape, dtype=_numpy_dtype_from_me_dtype(self._native_output()))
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
                if self._is_core:
                    rc = b2_core_kernel_eval(self._handle, bindings, <int>n, np.PyArray_DATA(output), count, &error)
                else:
                    rc = b2_artifact_eval(self._handle, bindings, <int>n, np.PyArray_DATA(output), count, &error)
            if rc:
                raise_artifact_error(rc, &error)
            return output
        finally:
            free(bindings)


cdef class MenudetResidentPrefilter:
    """Own native worker resources, never numerical inputs or result arrays.

    Each instance is exclusively leased to one invocation at a time. The Python
    configured schedule keeps one instance per calling thread, not one global
    mutable context. All callbacks and chunk traversal run without the GIL.
    """
    cdef MenudetArtifactHandle owner
    cdef NativeGraphHandle graph
    cdef blosc2_context *context
    cdef menudet_prefilter_state state
    cdef blosc2_prefilter_params parameters
    cdef uint8_t *placeholder
    cdef int32_t placeholder_capacity
    cdef int workers_capacity
    cdef object shape, output_dtype, input_dtypes, names
    cdef int itemsize, nworkers, block_items
    cdef int64_t count, chunk_items
    cdef bint running
    cdef size_t invocations

    def __cinit__(self):
        self.context = NULL
        self.placeholder = NULL
        self.workers_capacity = 0
        memset(&self.state, 0, sizeof(self.state))
        memset(&self.parameters, 0, sizeof(self.parameters))

    def __init__(self, MenudetArtifactHandle owner, shape, int workers=1, int block_items=32768,
                 int64_t chunk_items=0, NativeGraphHandle graph=None):
        cdef blosc2_cparams cparams = BLOSC2_CPARAMS_DEFAULTS
        if self.owner is not None:
            raise RuntimeError("Resident prefilter context is already initialized")
        self._rebind(owner, shape, workers, block_items, chunk_items, graph)
        self.parameters.user_data = &self.state
        self.parameters.output_is_disposable = True
        self.parameters.output_typesize = self.itemsize
        cparams.clevel = 1
        cparams.typesize = self.itemsize
        cparams.nthreads = self.nworkers
        cparams.blocksize = block_items * self.itemsize
        cparams.splitmode = blosc2.SplitMode.NEVER_SPLIT.value
        memset(cparams.filters, 0, sizeof(cparams.filters))
        memset(cparams.filters_meta, 0, sizeof(cparams.filters_meta))
        cparams.prefilter = menudet_menudet_prefilter
        cparams.preparams = &self.parameters
        self.context = blosc2_create_cctx(cparams)
        if self.context == NULL:
            raise MemoryError("Cannot create resident prefilter context")

    cdef bint _rebind(self, MenudetArtifactHandle owner, object shape, int workers, int block_items,
                      int64_t chunk_items, NativeGraphHandle graph) except -1:
        cdef int i, tid, ninputs, nworkers, itemsize
        cdef int32_t needed_placeholder
        cdef int64_t count = 1, dim, maximum_chunk_items, resolved_chunk_items, maximum_blocks
        cdef uint8_t *new_placeholder
        cdef menudet_prefilter_worker *new_workers
        if owner is None or owner._handle == NULL:
            raise ValueError("Resident prefilters require an initialized artifact")
        if blosc2.IS_WASM or not b2_artifact_descriptor_available():
            raise NotImplementedError("Resident prefilters require the host descriptor runtime")
        if not 1 <= workers <= 32 or not 128 <= block_items <= 1048576 or block_items % 128:
            raise ValueError("Invalid resident prefilter worker count or block geometry")
        if owner._resident_meta is None:
            if owner._native_rank():
                raise NotImplementedError("Resident prefilters require a proven context-free artifact")
            info = owner.descriptor_info()
            if info["cardinality"] != "elementwise" or not 1 <= len(info["inputs"]) <= 128:
                raise NotImplementedError("Resident prefilters require an elementwise numeric signature")
            output_dtype = owner.signature_dtype(-1)
            input_dtypes = info["inputs"]
            if any(dtype.kind not in "biuf" or dtype.itemsize > 8
                   for dtype in (*input_dtypes.values(), output_dtype)):
                raise NotImplementedError("Resident prefilters require native numeric dtypes")
            owner._resident_meta = (output_dtype, input_dtypes, tuple(input_dtypes))
        else:
            output_dtype, input_dtypes, _ = owner._resident_meta
        if graph is None:
            if owner._native_partitionable() <= 0:
                raise NotImplementedError("Resident prefilters require an authoritative partitioning proof")
        elif owner._attested_graph is not graph:
            # Configured kernels are imported from this very graph's map JSON.
            # A conservative artifact rejection of checked weak captures does
            # not replace the graph's stronger whole-expression proof.
            graph_info = graph.info()
            if not graph_info["partitionable"] or graph_info["stages"] != 1:
                raise NotImplementedError("The native graph rejected partitioned execution")
            if graph_info["inputs"] != input_dtypes or graph_info["inferred_dtype"] != output_dtype:
                raise ValueError("Graph proof and resident artifact signatures disagree")
            map_doc = <bytes>b2_graph_map_json(graph._handle)
            if owner._artifact_document != map_doc:
                import json
                expected = json.loads(map_doc)
                actual = json.loads(owner._artifact_document)
                expected_source = expected.pop("source")
                actual_source = actual.pop("source")
                expected_source = "\n".join(
                    line for line in expected_source.splitlines()
                    if not line.lstrip().startswith("# me:compiler=")).strip()
                actual_source = "\n".join(
                    line for line in actual_source.splitlines()
                    if not line.lstrip().startswith("# me:compiler=")).strip()
                # Only compiler selection may differ from the proven recipe. In
                # particular, equal source text alone would not attest captures.
                if expected != actual or expected_source != actual_source:
                    raise ValueError("Graph proof and resident artifact documents disagree")
            owner._attested_graph = graph
        normalized_shape = tuple(d.__index__() for d in shape)
        for dim in normalized_shape:
            if dim <= 0:
                raise ValueError("Resident prefilters require a nonempty domain")
            count *= dim
        if count > 2**63 - 1:
            raise ValueError("Resident prefilter domain is too large")
        itemsize = output_dtype.itemsize
        nworkers = min(workers, (count + block_items - 1) // block_items)
        # There is no full-chunk driver allocation: only bounded per-block
        # worker scratch and a small placeholder/index table. Use the valid
        # NumPy sink's address range up to the ordinary Blosc2 chunk-size limit.
        maximum_chunk_items = (((INT_MAX - BLOSC2_MAX_OVERHEAD) // itemsize)
                               // block_items) * block_items
        if (chunk_items < 0 or chunk_items > (INT_MAX - BLOSC2_MAX_OVERHEAD) // itemsize
                or (0 < chunk_items < count and chunk_items % block_items)):
            raise ValueError("Invalid resident prefilter chunk geometry")
        resolved_chunk_items = min(count, chunk_items if chunk_items else maximum_chunk_items)
        if self.context != NULL and (self.itemsize != itemsize or self.nworkers != nworkers
                                     or self.block_items != block_items):
            return False
        maximum_blocks = (resolved_chunk_items + block_items - 1) // block_items
        needed_placeholder = BLOSC2_MAX_OVERHEAD + max(128, maximum_blocks * (4 + 4 * itemsize))
        if needed_placeholder > self.placeholder_capacity or self.placeholder == NULL:
            new_placeholder = <uint8_t *>malloc(needed_placeholder)
            if new_placeholder == NULL:
                raise MemoryError()
            free(self.placeholder)
            self.placeholder = new_placeholder
            self.placeholder_capacity = needed_placeholder
        names = owner._resident_meta[2]
        ninputs = len(names)
        if ninputs > self.workers_capacity or self.state.workers == NULL:
            new_workers = <menudet_prefilter_worker *>calloc(nworkers,
                sizeof(menudet_prefilter_worker) + ninputs * sizeof(b2_artifact_buffer))
            if new_workers == NULL:
                raise MemoryError()
            free(self.state.workers)
            self.state.workers = new_workers
            self.workers_capacity = ninputs
        self.owner = owner
        self.graph = graph
        self.shape = normalized_shape
        self.output_dtype = output_dtype
        self.input_dtypes = input_dtypes
        self.names = names
        self.count = count
        self.itemsize = itemsize
        self.nworkers = nworkers
        self.block_items = block_items
        self.chunk_items = resolved_chunk_items
        self.state.artifact = owner._handle
        self.state.is_core = owner._is_core
        self.state.resident = True
        self.state.grid_ndim = 1
        self.state.size = count
        self.state.chunk_items = resolved_chunk_items
        self.state.block_items = block_items
        self.state.ninputs = ninputs
        self.state.nworkers = nworkers
        for i in range(ninputs):
            self.state.signature[i].name = owner._native_name(i)
            self.state.signature[i].dtype = owner._native_dtype(i)
            self.state.signature[i].itemsize = owner._native_width(i)
        for tid in range(nworkers):
            self.state.workers[tid].bindings = (
                <b2_artifact_buffer *>(self.state.workers + nworkers) + tid * self.workers_capacity)
            for i in range(ninputs):
                self.state.workers[tid].bindings[i] = self.state.signature[i]
        return True

    def __dealloc__(self):
        if self.context != NULL:
            blosc2_free_ctx(self.context)
        free(self.state.workers)
        free(self.placeholder)

    cdef int _schedule(self, int32_t *encoded, size_t *chunks, size_t *discarded) noexcept nogil:
        """evaluate()'s chunk loop: adds to *chunks and *discarded, leaves the last result in *encoded and
        returns the first error code, or 0.  The disposable prefilter ignores its scheduling source and
        writes directly to the real sink. Borrow that same sink's valid address range as the driver: no
        dummy input allocation or numerical copy."""
        cdef int64_t origin = 0, live
        cdef int32_t nbytes
        cdef int tid, rc = 0
        cdef blosc2_prefilter_params tail_params
        while origin < self.count:
            live = min(self.chunk_items, self.count - origin)
            nbytes = <int32_t>(live * self.itemsize)
            self.state.resident_origin = origin
            self.state.resident_chunk_items = live
            if live <= self.state.block_items:
                # A single-block chunk needs no thread pool and must not
                # let C-Blosc2's tuner shrink context->blocksize.
                tail_params = self.parameters
                tail_params.tid = 0
                tail_params.nchunk = <int32_t>chunks[0]
                tail_params.nblock = 0
                tail_params.output = self.placeholder
                tail_params.output_size = 0
                menudet_menudet_prefilter(&tail_params)
                encoded[0] = BLOSC2_MAX_OVERHEAD
            else:
                encoded[0] = blosc2_compress_ctx(self.context,
                    self.state.numpy_output + origin * self.itemsize, nbytes,
                    self.placeholder, self.placeholder_capacity)
            chunks[0] += 1
            if encoded[0] <= 0:
                rc = encoded[0]
                break
            discarded[0] += encoded[0]
            for tid in range(self.nworkers):
                if self.state.workers[tid].status:
                    rc = self.state.workers[tid].status
                    break
            if rc:
                break
            origin += live
        return rc

    def evaluate(self, inputs, out=None):
        cdef np.ndarray array, output
        cdef list owned = []
        cdef int i, tid, rc = 0, active_workers = 0
        cdef int32_t encoded = 0
        cdef size_t discarded = 0, chunks = 0
        cdef menudet_prefilter_worker *worker
        if self.context == NULL:
            raise RuntimeError("Resident prefilter context is not initialized")
        if self.running:
            raise RuntimeError("Resident prefilter context is already in use")
        if set(inputs) != set(self.names):
            raise ValueError("Resident prefilter inputs disagree with the artifact signature")
        output = np.empty(self.shape, dtype=self.output_dtype) if out is None else out
        if (type(output) is not np.ndarray or (<object>output).shape != self.shape
                or output.dtype != self.output_dtype or not output.flags.c_contiguous
                or not output.flags.aligned or not output.flags.writeable):
            raise ValueError("Invalid resident prefilter output shape, dtype or layout")
        # Complete all Python preflight before binding any borrowed data pointer.
        for name in self.names:
            value = inputs[name]
            if (type(value) is not np.ndarray or value.shape != self.shape
                    or value.dtype != self.input_dtypes[name] or not value.flags.c_contiguous
                    or not value.flags.aligned or not value.dtype.isnative):
                raise ValueError("Invalid resident prefilter input shape, dtype or layout")
            if np.shares_memory(output, value):
                raise ValueError("Resident prefilter output must not overlap an input")
            owned.append(value)
        self.running = True
        try:
            self.state.status = 0
            self.state.error_block = 0
            memset(&self.state.error, 0, sizeof(self.state.error))
            self.state.numpy_output = <uint8_t *>output.data
            for i in range(self.state.ninputs):
                array = owned[i]
                self.state.numpy_inputs[i] = <const uint8_t *>array.data
            for tid in range(self.nworkers):
                worker = &self.state.workers[tid]
                worker.status = 0
                worker.error_block = 0
                worker.fp_flags = 0
                worker.fp_supported = 1
                worker.evaluated_blocks = 0
                worker.output_zero_fill_bytes = 0
                memset(&worker.error, 0, sizeof(worker.error))
            if _nogil_enter(True):
                with nogil:
                    rc = self._schedule(&encoded, &chunks, &discarded)
                _nogil_exit()
            else:
                rc = self._schedule(&encoded, &chunks, &discarded)
            menudet_prefilter_merge(&self.state)
            if self.state.status:
                try:
                    raise_artifact_error(self.state.status, &self.state.error)
                except Exception as error:
                    error.fp_status = {"flags": self.state.fp_flags, "supported": bool(self.state.fp_supported)}
                    raise
            if encoded <= 0:
                raise RuntimeError(f"Resident prefilter scheduling failed: {rc}")
            for tid in range(self.nworkers):
                active_workers += self.state.workers[tid].evaluated_blocks != 0
            return output, {"route": "resident-prefilter", "tasks": self.nworkers,
                "threads": self.nworkers, "threads_used": active_workers,
                "evaluated_blocks": self.state.evaluated_blocks, "chunk_calls": chunks,
                "block_items": self.state.block_items, "chunk_items": self.chunk_items,
                "first_touch_order": "striped", "driver_buffer_bytes": 0,
                "discarded_output_bytes": discarded, "context_reused": self.invocations != 0,
                "fp_flags": self.state.fp_flags, "fp_supported": bool(self.state.fp_supported),
                "input_buffer_bytes": 0, "output_copy_bytes": 0, "normalization_bytes": 0}
        finally:
            # Neither cached native contexts nor their bindings retain operands,
            # even after partial execution or a worker error. compress_ctx joins.
            self.state.numpy_output = NULL
            for i in range(self.state.ninputs):
                self.state.numpy_inputs[i] = NULL
            for tid in range(self.nworkers):
                for i in range(self.state.ninputs):
                    self.state.workers[tid].bindings[i].data = NULL
                    self.state.workers[tid].bindings[i].capacity = 0
            self.invocations += 1
            self.running = False


def me_output_dtype(expression, operands):
    """Ask miniexpr what dtype *expression* would produce over *operands*.

    ``operands`` maps operand name -> numpy dtype.  Compiles with ME_AUTO, reads
    the inferred result back, and throws the program away.  python-blosc2 needs
    this before evaluating, because the output container must be allocated with a
    fixed itemsize and string widths are known only to miniexpr's own inference
    (e.g. `<U20` + `<U15` -> `<U34`).

    Returns a numpy dtype, or None when miniexpr cannot compile the expression,
    in which case the caller should use its numpy fallback.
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


cdef inline void _free_me_udata_tables(me_udata* udata, b2nd_array_t** inputs_,
                                       uint8_t** np_data, int32_t* np_typesizes):
    """Release the per-input tables and the udata block itself.

    ``_fill_me_udata`` has half a dozen allocation-failure exits; routing them
    all through here is what keeps the tables from drifting apart, which they
    already had once -- ``np_data``/``np_typesizes`` arrived later and every
    exit but the first kept freeing only ``inputs``.  ``free(NULL)`` is a no-op,
    so no exit needs to know which tables it got as far as allocating.
    """
    free(inputs_)
    free(np_data)
    free(np_typesizes)
    free(udata)


cdef int _me_compile_nd_configured(const char *expression, const me_variable *variables,
    int n, me_dtype dtype, int ndims, const int64_t *shape, const int32_t *chunkshape,
    const int32_t *blockshape, int jit_mode, int *error, me_expr **out_expr) except *:
    options = blosc2.jit_config.execution_options()
    cdef bytes math_bytes = options["math_backend"].encode("utf-8") if options["math_backend"] is not None else b""
    cdef bytes configured_expression
    cdef str expression_text
    cdef list parameter_names
    if math_bytes:
        # Plain miniexpr expressions do not consult the DSL math policy. A
        # function wrapper selects the same validated DSL path without a source
        # pragma, so author pragmas remain authoritative.
        expression_text = (<bytes>expression).decode("utf-8")
        if not any(line.lstrip().startswith("def ") for line in expression_text.splitlines()):
            parameter_names = [(<bytes>variables[i].name).decode("utf-8") for i in range(n)]
            expression_text = f"def __me_math({', '.join(parameter_names)}):\n    return {expression_text}"
            configured_expression = expression_text.encode("utf-8")
            expression = configured_expression
    cdef bytes compiler_bytes = options["compiler"].encode("utf-8") if options["compiler"] is not None else b""
    cdef bytes flags_bytes = options["cflags"].encode("utf-8") if options["cflags"] is not None else b""
    cdef bytes cache_bytes = options["cache_dir"].encode("utf-8") if options["cache_dir"] is not None else b""
    cdef me_jit_options native_options
    native_options.compiler = <const char *>compiler_bytes if compiler_bytes else NULL
    native_options.cflags = <const char *>flags_bytes if flags_bytes else NULL
    native_options.cache_dir = <const char *>cache_bytes if cache_bytes else NULL
    native_options.trace = int(options["trace"])
    native_options.compiler_output = int(options["compiler_output"])
    native_options.math_backend = <const char *>math_bytes if math_bytes else NULL
    return me_compile_nd_jit_options(expression, variables, n, dtype, ndims, shape,
                                    chunkshape, blockshape, jit_mode, &native_options, error, out_expr)


cdef inline str _me_compile_status_name(int rc):
    if rc == ME_COMPILE_SUCCESS:
        return "ME_COMPILE_SUCCESS"
    if rc == ME_COMPILE_ERR_OOM:
        return "ME_COMPILE_ERR_OOM"
    if rc == ME_COMPILE_ERR_PARSE:
        return "ME_COMPILE_ERR_PARSE"
    if rc == ME_COMPILE_ERR_INVALID_ARG:
        return "ME_COMPILE_ERR_INVALID_ARG"
    if rc == ME_COMPILE_ERR_REDUCTION_INVALID:
        return "ME_COMPILE_ERR_REDUCTION_INVALID"
    if rc == ME_COMPILE_ERR_VAR_MIXED:
        return "ME_COMPILE_ERR_VAR_MIXED"
    if rc == ME_COMPILE_ERR_VAR_UNSPECIFIED:
        return "ME_COMPILE_ERR_VAR_UNSPECIFIED"
    if rc == ME_COMPILE_ERR_INVALID_ARG_TYPE:
        return "ME_COMPILE_ERR_INVALID_ARG_TYPE"
    if rc == ME_COMPILE_ERR_MIXED_TYPE_NESTED:
        return "ME_COMPILE_ERR_MIXED_TYPE_NESTED"
    return "ME_COMPILE_ERR_UNKNOWN"


cdef inline str _me_compile_error_details(int rc, int error):
    cdef str details = f"{_me_compile_status_name(rc)} ({rc})"
    if rc == ME_COMPILE_ERR_PARSE and error > 0:
        details += f", parse_error_pos={error}"
    elif error != 0:
        details += f", error_pos={error}"
    return details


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

cdef inline c_bool _prefilter_runs_python(blosc2_prefilter_fn prefilter) noexcept:
    """Whether `prefilter` is set and calls Python, i.e. is not the C-only miniexpr, matmul or menudet one."""
    return (prefilter != NULL and prefilter != <blosc2_prefilter_fn>miniexpr_prefilter
            and prefilter != <blosc2_prefilter_fn>matmul_prefilter
            and prefilter != <blosc2_prefilter_fn>menudet_menudet_prefilter)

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
    return not (_prefilter_runs_python(cparams.prefilter) or _python_codec_ids[cparams.compcode]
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
        _raise_miniexpr_error(schunk.storage.cparams)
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
        if _prefilter_runs_python(cparams.prefilter):
            raise ValueError("`nthreads` must be 1 when a prefilter is set")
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
    lock.  miniexpr's native graph and artifact calls reach C-Blosc2 only through native span
    readers, so of those only NativeGraphSchedule._execute_sources_bound() counts."""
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

    # This is used internally for prefiltering
    @_handle_locked
    def _prefilter_data(self, nchunk, data, chunk_data):
        cdef Py_buffer buf
        PyObject_GetBuffer(data, &buf, PyBUF_SIMPLE)
        cdef Py_buffer chunk_buf
        PyObject_GetBuffer(chunk_data, &chunk_buf, PyBUF_SIMPLE)
        self.schunk.current_nchunk = nchunk  # prefilter needs this value to be set
        cdef int size
        try:
            size = _compress_ctx(self.schunk.cctx, buf.buf, <int32_t> buf.len, chunk_buf.buf,
                                 <int32_t> chunk_buf.len)
        finally:
            PyBuffer_Release(&buf)
            PyBuffer_Release(&chunk_buf)
        _raise_miniexpr_error(self.schunk.storage.cparams)
        _check_rc(size, "Could not compress the data")
        if size == 0:
            raise RuntimeError("The result could not fit ")
        return size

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
        cdef udf_udata* udf_data
        cdef user_filters_udata* udata
        cdef mm_udata* mm_data
        cdef me_udata* me_data
        cdef me_input_cache_s* input_cache
        cdef int i, tid

        if func_name is not None and func_name in blosc2.prefilter_funcs:
            del blosc2.prefilter_funcs[func_name]

        # Clean up the miniexpr handle if this is a miniexpr_prefilter
        if self.schunk.storage.cparams.prefilter == <blosc2_prefilter_fn>miniexpr_prefilter:
            if self.schunk.storage.cparams.preparams != NULL:
                me_data = <me_udata*>self.schunk.storage.cparams.preparams.user_data
                if me_data != NULL:
                    for tid in range(256):
                        if me_data.workers[tid].owned_buffers != NULL:
                            for i in range(me_data.ninputs):
                                if me_data.workers[tid].owned_buffers[i] != NULL:
                                    free(me_data.workers[tid].owned_buffers[i])
                            free(me_data.workers[tid].owned_buffers)
                        if me_data.workers[tid].decoders != NULL:
                            for i in range(me_data.ninputs):
                                if me_data.workers[tid].decoders[i] != NULL:
                                    blosc2_free_ctx(me_data.workers[tid].decoders[i])
                            free(me_data.workers[tid].decoders)
                        if me_data.workers[tid].owned_capacities != NULL:
                            free(me_data.workers[tid].owned_capacities)
                        if me_data.workers[tid].input_buffers != NULL:
                            free(me_data.workers[tid].input_buffers)
                    if me_data.input_chunk_caches != NULL:
                        for i in range(me_data.ninputs):
                            input_cache = &me_data.input_chunk_caches[i]
                            if input_cache.data != NULL:
                                free(input_cache.data)
                                input_cache.data = NULL
                            input_cache.nchunk = -1
                            input_cache.state = ME_CACHE_EMPTY
                            if input_cache.state_lock != NULL:
                                PyThread_free_lock(input_cache.state_lock)
                                input_cache.state_lock = NULL
                            if input_cache.ready_lock != NULL:
                                PyThread_free_lock(input_cache.ready_lock)
                                input_cache.ready_lock = NULL
                        free(me_data.input_chunk_caches)
                    if me_data.inputs != NULL:
                        free(me_data.inputs)
                    if me_data.np_data != NULL:
                        free(me_data.np_data)
                    if me_data.np_typesizes != NULL:
                        free(me_data.np_typesizes)
                    if me_data.miniexpr_handle != NULL:  # XXX do we really need the conditional?
                        me_free(me_data.miniexpr_handle)
                    b2_formula_grid_free(me_data.formula_grid_handle)
                    if me_data.eval_params != NULL:
                        free(me_data.eval_params)
                    free(me_data)
        elif self.schunk.storage.cparams.prefilter == <blosc2_prefilter_fn>matmul_prefilter:
            if self.schunk.storage.cparams.preparams != NULL:
                mm_data = <mm_udata*>self.schunk.storage.cparams.preparams.user_data
                if mm_data != NULL:
                    if mm_data.inputs != NULL:
                        free(mm_data.inputs)
                    free(mm_data)
        elif self.schunk.storage.cparams.prefilter != NULL:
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


cdef inline int _miniexpr_fail(me_worker_s *worker, const char *error) noexcept nogil:
    """Error exit of aux_miniexpr(): keep the worker's first `error` for _raise_miniexpr_error()."""
    if worker.error == NULL:
        worker.error = error
    return -1

# Auxiliary function for miniexpr as a prefilter
# Only meant for (input and output) arrays that are blosc2.NDArray objects.
# cdivision: ZeroDivisionError checks take the GIL; all operands are sizes and indices, divisors > 0.
@cython.cdivision(True)
cdef int aux_miniexpr(me_udata *udata, int64_t nchunk, int32_t nblock,
                      c_bool is_postfilter, uint8_t *params_output, int32_t typesize,
                      int32_t tid) noexcept nogil:
    # Declare all C variables at the beginning
    cdef int64_t chunk_ndim[B2ND_MAX_DIM]
    cdef int64_t block_ndim[B2ND_MAX_DIM]
    cdef int64_t start_ndim[B2ND_MAX_DIM]
    cdef int64_t stop_ndim[B2ND_MAX_DIM]
    cdef int64_t buffershape[B2ND_MAX_DIM]
    # Raw-NumPy-input gather (odometer copy of a block out of a C-order buffer)
    cdef int64_t counter[B2ND_MAX_DIM]
    cdef int64_t shape_strides[B2ND_MAX_DIM]
    cdef int64_t blockshape_strides[B2ND_MAX_DIM]
    cdef int32_t np_ts
    cdef int np_ndim
    cdef c_bool all_pad
    cdef int64_t ext, row_items, row_bytes, src_flat, dst_flat
    cdef int dd

    cdef b2nd_array_t* ndarr
    cdef int rc
    cdef me_worker_s* worker = &udata.workers[tid if 0 <= tid < 256 else 0]
    cdef void** input_buffers = NULL
    cdef uint8_t* src
    cdef uint8_t* chunk
    cdef c_bool needs_free
    cdef uint8_t* loaded_chunk
    cdef me_input_cache_s* input_cache
    cdef int32_t chunk_nbytes, chunk_cbytes, block_nbytes
    cdef int start, blocknitems, expected_blocknitems
    cdef int64_t valid_nitems
    cdef int64_t global_block
    cdef int32_t input_typesize
    cdef blosc2_context* dctx
    expected_blocknitems = -1
    valid_nitems = 0

    cdef me_expr* miniexpr_handle = udata.miniexpr_handle
    cdef void* aux_reduc_ptr

    if miniexpr_handle == NULL and udata.formula_grid_handle == NULL:
        return _miniexpr_fail(worker, "miniexpr: handle not assigned")

    # Query valid (unpadded) items for this block
    if udata.formula_grid_handle != NULL:
        rc = b2_formula_grid_valid(udata.formula_grid_handle, nchunk, nblock, &valid_nitems)
    else:
        rc = me_nd_valid_nitems(miniexpr_handle, nchunk, nblock, &valid_nitems)
    if rc != 0:
        return _miniexpr_fail(worker, "miniexpr: invalid block")
    if valid_nitems <= 0:
        # Nothing to compute for this block.
        # For reductions, keep aux_reduc neutral values untouched.
        if udata.aux_reduc_ptr == NULL:
            memset(params_output, 0, udata.array.blocknitems * typesize)
        return 0

    # Candidate-block pruning (1-D arrays only): when a bitmap is supplied and
    # this block is not a candidate, write a zero (false) result and return
    # without decompressing inputs or running miniexpr.  Disabled for reductions
    # (aux_reduc_ptr) to avoid perturbing accumulator state.
    if udata.candidate_blocks != NULL and udata.aux_reduc_ptr == NULL:
        global_block = nchunk * udata.blocks_in_chunk[0] + nblock
        if global_block < udata.candidate_blocks_len and udata.candidate_blocks[global_block] == 0:
            memset(params_output, 0, udata.array.blocknitems * typesize)
            return 0

    if udata.ninputs > 0:
        if worker.input_buffers == NULL:
            worker.input_buffers = <void**> calloc(udata.ninputs, sizeof(void*))
            worker.owned_buffers = <void**> calloc(udata.ninputs, sizeof(void*))
            worker.owned_capacities = <int32_t*> calloc(udata.ninputs, sizeof(int32_t))
            worker.decoders = <blosc2_context**> calloc(udata.ninputs, sizeof(blosc2_context*))
            if (worker.input_buffers == NULL or worker.owned_buffers == NULL or
                worker.owned_capacities == NULL or worker.decoders == NULL):
                return _miniexpr_fail(worker, "miniexpr: cannot allocate input buffer table")
        input_buffers = worker.input_buffers

    for i in range(udata.ninputs):
        if udata.np_data != NULL and udata.np_data[i] != NULL:
            # Raw NumPy input: gather block (nchunk, nblock) from a C-order buffer.
            # All geometry comes from the output array, valid because the Python
            # gates guarantee every operand shares the output's shape and grid.
            np_ts = udata.np_typesizes[i]
            blocknitems = udata.array.blocknitems
            block_nbytes = blocknitems * np_ts
            if expected_blocknitems == -1:
                expected_blocknitems = blocknitems
            elif blocknitems != expected_blocknitems:
                return _miniexpr_fail(worker, "miniexpr: inconsistent block element counts across inputs")
            np_ndim = udata.array.ndim
            if np_ndim == 1 and valid_nitems == blocknitems:
                start_ndim[0] = nchunk * udata.array.chunkshape[0] + nblock * udata.array.blockshape[0]
                input_buffers[i] = udata.np_data[i] + start_ndim[0] * np_ts
                continue
            if worker.owned_capacities[i] < block_nbytes:
                if worker.owned_buffers[i] != NULL:
                    free(worker.owned_buffers[i])
                worker.owned_buffers[i] = malloc(block_nbytes)
                if worker.owned_buffers[i] == NULL:
                    worker.owned_capacities[i] = 0
                    return _miniexpr_fail(worker, "miniexpr: cannot allocate input block buffer")
                worker.owned_capacities[i] = block_nbytes
            input_buffers[i] = worker.owned_buffers[i]
            if valid_nitems < blocknitems:
                # Partial blocks need zero-filled padding. Full blocks are
                # overwritten byte-for-byte by the raw NumPy gather below.
                memset(input_buffers[i], 0, block_nbytes)

            blosc2_unidim_to_multidim(np_ndim, udata.chunks_in_array, nchunk, chunk_ndim)
            blosc2_unidim_to_multidim(np_ndim, udata.blocks_in_chunk, nblock, block_ndim)

            all_pad = False
            for dd in range(np_ndim):
                start_ndim[dd] = chunk_ndim[dd] * udata.array.chunkshape[dd] + block_ndim[dd] * udata.array.blockshape[dd]
                ext = udata.array.shape[dd] - start_ndim[dd]
                stop_ndim[dd] = udata.array.blockshape[dd] if ext >= udata.array.blockshape[dd] else ext
                if stop_ndim[dd] <= 0:
                    all_pad = True  # fully-padded block: buffer stays zeroed

            if not all_pad:
                # C-order element strides for the full array shape and for the block shape.
                shape_strides[np_ndim - 1] = 1
                blockshape_strides[np_ndim - 1] = 1
                for dd in range(np_ndim - 2, -1, -1):
                    shape_strides[dd] = shape_strides[dd + 1] * udata.array.shape[dd + 1]
                    blockshape_strides[dd] = blockshape_strides[dd + 1] * udata.array.blockshape[dd + 1]

                row_items = stop_ndim[np_ndim - 1]
                row_bytes = row_items * np_ts
                for dd in range(np_ndim):
                    counter[dd] = 0
                # Odometer over the outer np_ndim-1 dims; the innermost dim is
                # copied in bulk per row (1-D collapses to a single memcpy).
                while True:
                    src_flat = 0
                    dst_flat = 0
                    for dd in range(np_ndim):
                        src_flat += (start_ndim[dd] + counter[dd]) * shape_strides[dd]
                        dst_flat += counter[dd] * blockshape_strides[dd]
                    memcpy(<uint8_t*> input_buffers[i] + dst_flat * np_ts,
                           udata.np_data[i] + src_flat * np_ts,
                           row_bytes)
                    dd = np_ndim - 2
                    while dd >= 0:
                        counter[dd] += 1
                        if counter[dd] < stop_ndim[dd]:
                            break
                        counter[dd] = 0
                        dd -= 1
                    else:
                        break
            continue

        ndarr = udata.inputs[i]
        # sc.data only holds the chunks of in-memory super-chunks that are not frames
        # (contiguous=True or from a cframe); read frames through blosc2_schunk_get_chunk()
        if ndarr.sc.storage.urlpath == NULL and ndarr.sc.frame == NULL:
            src = ndarr.sc.data[nchunk]
        else:
            input_cache = &udata.input_chunk_caches[i]
            if input_cache.state_lock == NULL or input_cache.ready_lock == NULL:
                return _miniexpr_fail(worker, "miniexpr: cache locks not assigned")
            while True:
                PyThread_acquire_lock(input_cache.state_lock, 1)
                if input_cache.state == ME_CACHE_READY and input_cache.nchunk == nchunk and input_cache.data != NULL:
                    src = input_cache.data
                    PyThread_release_lock(input_cache.state_lock)
                    break
                if input_cache.state == ME_CACHE_ERROR and input_cache.nchunk == nchunk:
                    PyThread_release_lock(input_cache.state_lock)
                    return _miniexpr_fail(worker, "miniexpr: error getting chunk")
                if input_cache.state == ME_CACHE_LOADING:
                    PyThread_release_lock(input_cache.state_lock)
                    PyThread_acquire_lock(input_cache.ready_lock, 1)
                    PyThread_release_lock(input_cache.ready_lock)
                    continue
                PyThread_acquire_lock(input_cache.ready_lock, 1)
                input_cache.state = ME_CACHE_LOADING
                input_cache.nchunk = nchunk
                PyThread_release_lock(input_cache.state_lock)

                rc = blosc2_schunk_get_chunk(ndarr.sc, nchunk, &chunk, &needs_free)
                if rc < 0:
                    PyThread_acquire_lock(input_cache.state_lock, 1)
                    input_cache.state = ME_CACHE_ERROR
                    PyThread_release_lock(input_cache.state_lock)
                    PyThread_release_lock(input_cache.ready_lock)
                    return _miniexpr_fail(worker, "miniexpr: error getting chunk")

                if not needs_free:
                    loaded_chunk = <uint8_t*> malloc(rc)
                    if loaded_chunk == NULL:
                        PyThread_acquire_lock(input_cache.state_lock, 1)
                        input_cache.state = ME_CACHE_ERROR
                        PyThread_release_lock(input_cache.state_lock)
                        PyThread_release_lock(input_cache.ready_lock)
                        return _miniexpr_fail(worker, "miniexpr: cannot allocate chunk copy")
                    memcpy(loaded_chunk, chunk, rc)
                else:
                    loaded_chunk = chunk

                PyThread_acquire_lock(input_cache.state_lock, 1)
                if input_cache.data != NULL:
                    free(input_cache.data)
                input_cache.data = loaded_chunk
                input_cache.nchunk = nchunk
                input_cache.state = ME_CACHE_READY
                src = input_cache.data
                PyThread_release_lock(input_cache.state_lock)
                PyThread_release_lock(input_cache.ready_lock)
                break
        rc = blosc2_cbuffer_sizes(src, &chunk_nbytes, &chunk_cbytes, &block_nbytes)
        if rc < 0:
            return _miniexpr_fail(worker, "miniexpr: error getting cbuffer sizes")
        if block_nbytes <= 0:
            return _miniexpr_fail(worker, "miniexpr: invalid block size")
        if worker.owned_capacities[i] < block_nbytes:
            if worker.owned_buffers[i] != NULL:
                free(worker.owned_buffers[i])
            worker.owned_buffers[i] = malloc(block_nbytes)
            if worker.owned_buffers[i] == NULL:
                worker.owned_capacities[i] = 0
                return _miniexpr_fail(worker, "miniexpr: cannot allocate input block buffer")
            worker.owned_capacities[i] = block_nbytes
        input_buffers[i] = worker.owned_buffers[i]
        input_typesize = ndarr.sc.typesize
        blocknitems = block_nbytes // input_typesize
        if expected_blocknitems == -1:
            expected_blocknitems = blocknitems
        elif blocknitems != expected_blocknitems:
            return _miniexpr_fail(worker, "miniexpr: inconsistent block element counts across inputs")
        if worker.decoders[i] == NULL:
            worker.decoders[i] = blosc2_create_dctx(BLOSC2_DPARAMS_DEFAULTS)
            if worker.decoders[i] == NULL:
                return _miniexpr_fail(worker, "miniexpr: cannot allocate decompression context")
        dctx = worker.decoders[i]
        if valid_nitems > blocknitems:
            return _miniexpr_fail(worker, "miniexpr: valid items exceed padded block size")
        # Ask in bytes: blosc2_getitem_ctx() counts in the typesize the *chunk*
        # records, which c-blosc2 caps to 1 above BLOSC_MAX_TYPESIZE (255), so its
        # unit changes silently with the data -- every block past the first once
        # came back as uninitialised memory here.  Bytes are unambiguous, and a
        # block offset is already one.
        rc = blosc2_getitem_bytes_ctx(dctx, src, chunk_cbytes, nblock * block_nbytes,
                                      block_nbytes, input_buffers[i], block_nbytes)
        if rc != block_nbytes:
            return _miniexpr_fail(worker, "miniexpr: error decompressing the chunk")
    # For reduction operations, we need to track which block we're processing
    # The linear_block_index should be based on the same grid the output shares
    # with every input (raw NumPy inputs have no b2nd_array_t to read ndim from).
    cdef int nblocks_per_chunk = 1
    for i in range(udata.array.ndim):
        nblocks_per_chunk *= <int>udata.blocks_in_chunk[i]
    # Calculate the global linear block index: nchunk * blocks_per_chunk + nblock
    # This works because blocks never span chunks (chunks are padded to block boundaries)
    cdef int64_t linear_block_index = nchunk * nblocks_per_chunk + nblock
    cdef uintptr_t offset_bytes = typesize * linear_block_index

    # Call thread-safe miniexpr C API
    # NOTE: me_eval_nd expects the OUTPUT block size (in items), not the input block size.
    # For element-wise operations with same dtypes, they're equal, but for type-changing
    # operations (e.g., arccos(int32) -> float64), we must use the output's block item count.
    cdef int output_blocknitems = udata.array.blocknitems

    if udata.aux_reduc_ptr == NULL:
        if valid_nitems < output_blocknitems:
            memset(params_output, 0, <size_t>output_blocknitems * <size_t>typesize)
        aux_reduc_ptr = <void *> params_output
    else:
        # Reduction operation: evaluate only valid items into a single output element.
        # NOTE: miniexpr handles scalar outputs in me_eval_nd without touching tail bytes.
        aux_reduc_ptr = <void *> (<uintptr_t> udata.aux_reduc_ptr + offset_bytes)
    if udata.formula_grid_handle != NULL:
        rc = b2_formula_grid_eval(udata.formula_grid_handle, <const void **>input_buffers,
                                 output_blocknitems, nchunk, nblock, aux_reduc_ptr)
    else:
        rc = me_eval_nd(miniexpr_handle, <const void**> input_buffers, udata.ninputs,
                       aux_reduc_ptr, output_blocknitems, nchunk, nblock, udata.eval_params)
    if rc != 0:
        return _miniexpr_fail(worker, "miniexpr: issues during evaluation")

    return 0

cdef int matmul_block_kernel(T* A, T* B, T* C, int M, int K, int N) noexcept nogil:
    cdef int r, c, k
    cdef T a
    cdef int rowA, rowC, rowB
    for r in range(M):
        rowA = r * K
        rowC = r * N
        for k in range(K):
            a = A[rowA + k]
            rowB = k * N
            for c in range(N):
                C[rowC + c] += <T>(a * B[rowB + c])
    return 0

cdef inline int _matmul_exit(void **input_buffers, blosc2_context *dctx, int rc) noexcept nogil:
    """Free what aux_matmul() allocated and return `rc`."""
    if dctx != NULL:
        blosc2_free_ctx(dctx)
    free(input_buffers[0])
    free(input_buffers[1])
    return rc

@cython.cdivision(True)  # see aux_miniexpr()
cdef int aux_matmul(mm_udata *udata, int64_t nchunk, int32_t nblock, void *params_output, int32_t typesize, int typecode) noexcept nogil:
    # Declare all C variables at the beginning
    cdef b2nd_array_t* out_arr
    cdef b2nd_array_t* ndarr
    cdef c_bool first_run
    cdef int rc, p, q, r
    cdef void* input_buffers[2]
    cdef uint8_t* src[2]
    cdef int32_t chunk_nbytes[2]
    cdef int32_t chunk_cbytes[2]
    cdef int32_t block_nbytes[2]
    cdef int startA, startB, expected_blocknitems
    cdef blosc2_context* dctx = NULL
    cdef int i, j, block_i, block_j, chunk_i, chunk_j, ncols, block_ncols, Bblock_ncols, Bncols, Ablock_ncols, Ancols
    cdef int nchunkA = 0, nchunkB = 0, nblockA = 0, nblockB = 0, offsetA = 0, offsetB = 0, offset = 0
    out_arr = udata.array
    cdef int ndim = out_arr.ndim
    cdef int nchunk_ = nchunk
    cdef int coord, batch, batch_, batches = 1
    cdef int out_chunk_nrows, out_chunk_ncols, out_block_nrows, out_block_ncols
    cdef int selected_backend = b2_get_selected_matmul_backend()
    input_buffers[0] = input_buffers[1] = NULL

    # batches = sum(strides[i]*elcoords[i])
    for i in range(ndim - 2):
        batches *= out_arr.blockshape[i]

    # nchunk = sum(strides[i]*chunkcoords[i])
    for i in range(ndim - 2):
        coord = nchunk_ // udata.chunks_strides[0][i]
        nchunk_ = nchunk_ % udata.chunks_strides[0][i]
        nchunkA += coord * udata.chunks_strides[1][i]
        nchunkB += coord * udata.chunks_strides[2][i]

    ncols = udata.chunks_strides[0][ndim - 2]
    Ancols = udata.chunks_strides[1][ndim - 2]
    Bncols = udata.chunks_strides[2][ndim - 2]
    out_chunk_nrows = out_arr.chunkshape[ndim - 2]
    out_chunk_ncols = out_arr.chunkshape[ndim - 1]

    # nblock = sum(strides[i]*blockcoords[i])
    cdef int nblock_ = nblock
    for i in range(ndim - 2):
        coord = nblock_ // udata.blocks_strides[0][i]
        nblock_ = nblock_ % udata.blocks_strides[0][i]
        nblockA += coord * udata.blocks_strides[1][i]
        nblockB += coord * udata.blocks_strides[2][i]

    block_ncols = udata.blocks_strides[0][ndim - 2]
    Ablock_ncols = udata.blocks_strides[1][ndim - 2]
    Bblock_ncols = udata.blocks_strides[2][ndim - 2]
    out_block_nrows = out_arr.blockshape[ndim - 2]
    out_block_ncols = out_arr.blockshape[ndim - 1]

    # Move nchunkA/nchunkB to the first chunks this output chunk needs: A's chunk in the
    # same row and B's chunk in the same column, both at K = 0.  The chunk loop reads src[]
    # from them, so this must happen before it starts.
    ndarr = udata.inputs[0]
    ndim = ndarr.ndim
    q = ndarr.blockshape[ndim - 1]
    p = ndarr.blockshape[ndim - 2]
    # nchunk_ = chunks_in_row * chunk_row + chunk_col
    # convert from chunk_idx to element idx chunk_i (row)
    chunk_i = nchunk_ // ncols * out_chunk_nrows
    nchunkA += chunk_i // ndarr.chunkshape[ndim - 2] * Ancols
    # nblock_ = blocks_in_chunkrow * block_row + block_col
    # convert from block_idx to element idx block_i (row)
    block_i = nblock_ // block_ncols * out_block_nrows
    block_startA = nblockA + block_i // p * Ablock_ncols
    # Elements of K from the current block on.  The chunks along K are whole blocks (see
    # _matmul_can_use_fast_path()), so each step of the block loop advances K by q.
    cdef int64_t k_left = ndarr.shape[ndim - 1]
    ndarr = udata.inputs[1]
    ndim = ndarr.ndim
    r = ndarr.blockshape[ndim - 1]
    # convert from chunk_idx to element idx chunk_j (col)
    chunk_j = nchunk_ % ncols * out_chunk_ncols
    nchunkB += chunk_j // ndarr.chunkshape[ndim - 1]
    # convert from block_idx to element idx block_j (col)
    block_j = nblock_ % block_ncols * out_block_ncols
    block_startB = nblockB + block_j // r

    memset(params_output, 0, out_arr.blocknitems * typesize)

    dctx = blosc2_create_dctx(BLOSC2_DPARAMS_DEFAULTS)
    if dctx == NULL:
        return _matmul_exit(input_buffers, dctx, -1)

    first_run = True
    while True: # chunk loop
        for i in range(2):
            chunk_idx = nchunkA if i == 0 else nchunkB
            ndarr = udata.inputs[i]
            ndim = ndarr.ndim
            src[i] = ndarr.sc.data[chunk_idx]
            rc = blosc2_cbuffer_sizes(src[i], &chunk_nbytes[i], &chunk_cbytes[i], &block_nbytes[i])
            if rc < 0 or block_nbytes[i] <= 0:
                return _matmul_exit(input_buffers, dctx, -1)
            if first_run:
                input_buffers[i] = malloc(block_nbytes[i])
            if input_buffers[i] == NULL:
                return _matmul_exit(input_buffers, dctx, -1)

        first_run = False
        nblockA = block_startA
        nblockB = block_startB
        while True: # block loop
            if k_left <= 0:
                break  # only padding left (in the last chunk along K)
            startA = nblockA * block_nbytes[0]
            startB = nblockB * block_nbytes[1]
            # In bytes, for the reason given in aux_miniexpr().  matmul only ever
            # sees numeric scalars (typesize <= 8), so the capped-typesize case is
            # unreachable here today; asking in the unambiguous unit keeps that from
            # becoming a latent trap if it ever stops being true.
            rc = blosc2_getitem_bytes_ctx(dctx, src[0], chunk_cbytes[0], startA,
                                          block_nbytes[0], input_buffers[0], block_nbytes[0])
            if rc != block_nbytes[0]:
                return _matmul_exit(input_buffers, dctx, -1)
            rc = blosc2_getitem_bytes_ctx(dctx, src[1], chunk_cbytes[1], startB,
                                          block_nbytes[1], input_buffers[1], block_nbytes[1])
            if rc != block_nbytes[1]:
                return _matmul_exit(input_buffers, dctx, -1)
            batch = 0
            if k_left < q:
                # The block ends in the padding, which need not hold zeros (full() fills it,
                # resize() leaves old data there): zero A's padding columns and B's padding
                # rows so that their products add nothing
                for i in range(block_nbytes[0] // (q * typesize)):
                    memset(<uint8_t*>input_buffers[0] + (i * q + k_left) * typesize, 0,
                           (q - k_left) * typesize)
                for i in range(block_nbytes[1] // (q * r * typesize)):
                    memset(<uint8_t*>input_buffers[1] + (i * q + k_left) * r * typesize, 0,
                           (q - k_left) * r * typesize)
            while batch < batches:
                batch_ = batch
                offsetA = 0
                offsetB = 0
                offset = 0
                for i in range(ndim - 2):
                    coord = batch_ // udata.el_strides[0][i]
                    batch_ = batch_ % udata.el_strides[0][i]
                    offsetA += coord * udata.el_strides[1][i]
                    offsetB += coord * udata.el_strides[2][i]
                    offset += coord * udata.el_strides[0][i]
                if typecode == 0:
                    if typesize == 4:
                        if selected_backend == B2_MATMUL_BACKEND_ACCELERATE:
                            rc = b2_gemm_accelerate_f32(
                                <float*>input_buffers[0] + offsetA,
                                <float*>input_buffers[1] + offsetB,
                                <float*>params_output + offset,
                                p,
                                q,
                                r,
                            )
                        elif selected_backend == B2_MATMUL_BACKEND_CBLAS:
                            rc = b2_gemm_cblas_f32(
                                <float*>input_buffers[0] + offsetA,
                                <float*>input_buffers[1] + offsetB,
                                <float*>params_output + offset,
                                p,
                                q,
                                r,
                            )
                        else:
                            rc = matmul_block_kernel[float](
                                <float*>input_buffers[0] + offsetA,
                                <float*>input_buffers[1] + offsetB,
                                <float*>params_output + offset,
                                p,
                                q,
                                r,
                            )
                    else:
                        if selected_backend == B2_MATMUL_BACKEND_ACCELERATE:
                            rc = b2_gemm_accelerate_f64(
                                <double*>input_buffers[0] + offsetA,
                                <double*>input_buffers[1] + offsetB,
                                <double*>params_output + offset,
                                p,
                                q,
                                r,
                            )
                        elif selected_backend == B2_MATMUL_BACKEND_CBLAS:
                            rc = b2_gemm_cblas_f64(
                                <double*>input_buffers[0] + offsetA,
                                <double*>input_buffers[1] + offsetB,
                                <double*>params_output + offset,
                                p,
                                q,
                                r,
                            )
                        else:
                            rc = matmul_block_kernel[double](
                                <double*>input_buffers[0] + offsetA,
                                <double*>input_buffers[1] + offsetB,
                                <double*>params_output + offset,
                                p,
                                q,
                                r,
                            )
                elif typecode == 1:
                    if typesize == 4:
                        rc = matmul_block_kernel[int32_t](<int32_t*>input_buffers[0] + offsetA, <int32_t*>input_buffers[1] + offsetB, <int32_t*>params_output + offset, p, q, r)
                    else:
                        rc = matmul_block_kernel[int64_t](<int64_t*>input_buffers[0] + offsetA, <int64_t*>input_buffers[1] + offsetB, <int64_t*>params_output + offset, p, q, r)
                else:
                    return _matmul_exit(input_buffers, dctx, -1)
                batch += 1
            k_left -= q
            nblockA += 1
            nblockB += Bblock_ncols
            if (nblockA % Ablock_ncols == 0):
                break
        nchunkA += 1
        nchunkB += Bncols
        if (nchunkA % Ancols == 0):
            break


    return _matmul_exit(input_buffers, dctx, 0)

# Aux function for prefilter and postfilter udf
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
cdef int miniexpr_prefilter(blosc2_prefilter_params *params) noexcept nogil:
    return aux_miniexpr(<me_udata *> params.user_data, params.nchunk, params.nblock, False,
                        params.output, params.output_typesize, params.tid)

cdef int matmul_prefilter(blosc2_prefilter_params *params) noexcept nogil:
    cdef int typecode

    cdef mm_udata* udata = <mm_udata *> params.user_data
    cdef b2nd_array_t* out_arr = udata.array
    cdef char dtype_kind = out_arr.dtype[1]
    if dtype_kind == 'f':
        typecode = 0
    elif dtype_kind == 'i':
        typecode = 1
    else:
        return -1  # _set_pref_matmul() lets no other dtype through
    return aux_matmul(udata, params.nchunk, params.nblock, params.output, params.output_typesize, typecode)

cdef inline c_bool _reads_need_python(blosc2_schunk *sc) noexcept:
    """Whether reading `sc` runs a codec or filter registered from Python, which the miniexpr, matmul
    and Menudet prefilters cannot do (they decompress their inputs on C-Blosc2's threads).  Judged by
    the super-chunk's cparams, not by each chunk's header: a chunk written with other cparams
    (update_chunk()) is not caught, but registering a Python codec or filter somewhere does not
    disable these paths for every other array (unlike _decompress_ctx())."""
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
    int b2nd_matmul_float_views(const b2nd_matmul_view *, const b2nd_matmul_view *,
                               const b2nd_matmul_view *, const b2nd_matmul_options *,
                               b2nd_matmul_view_report *) nogil


cdef extern from *:
    """
    #include "b2nd_matmul.h"
    static bool py_has_bfdot(void) {
    #if defined(B2ND_BF16_GEMV_API) && B2ND_BF16_GEMV_API >= 2
      return b2nd_has_bfdot() != 0;
    #else
      return false;
    #endif
    }
    static int py_bf16_product(const b2nd_matmul_view *a, const b2nd_matmul_view *x,
        const b2nd_matmul_view *y, const b2nd_matmul_options *options, int mode, int naxes, const int *la, const int *ra,
        b2nd_matmul_view_report *execution, size_t *counts) {
    #if defined(B2ND_BF16_GEMV_API)
      b2nd_bf16_report r = {0};
    #if defined(B2ND_BF16_MATMUL_API)
      int rc = naxes >= 0 ? b2nd_tensordot_bf16(a, x, naxes, la, ra, y, options, &r) :
          b2nd_matmul_bf16_views(a, x, y, options, (b2nd_bf16_mode)mode, &r);
    #else
      if (naxes >= 0) return 1;
      bool fused = mode < 0 ? py_has_bfdot() : mode != 0;
      int rc = b2nd_gemv_bf16(a, x, y, options, fused, &r);
      // A metadata-only decline precedes all writes. An ordinary decode may fit a smaller budget.
      if (rc == 1 && mode < 0 && fused)
        rc = b2nd_gemv_bf16(a, x, y, options, false, &r);
    #endif
      *execution = r.matmul;
      counts[0] = r.fused_blocks;
      counts[1] = r.raw_blocks;
      counts[2] = r.buffered_blocks;
      counts[3] = r.special_blocks;
      counts[4] = r.encoded_bytes;
      return rc;
    #else
      return 1;
    #endif
    }
    """
    c_bool py_has_bfdot() noexcept nogil
    int py_bf16_product(const b2nd_matmul_view *, const b2nd_matmul_view *, const b2nd_matmul_view *,
                     const b2nd_matmul_options *, int, int, const int *, const int *,
                     b2nd_matmul_view_report *, size_t *) noexcept nogil


cdef object matmul_view_binding(object op, b2nd_matmul_view *view, object axes=None):
    cdef NDArray array
    cdef np.ndarray resident
    cdef b2_exec_view bound
    cdef int d
    cdef object owner = op
    memset(view, 0, sizeof(b2nd_matmul_view))
    if isinstance(op, NDArray):
        array = op
        view.array = array.array
        shape = tuple(op.shape)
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


def _matmul_float(left, right, out, *, axes=None, vector_axis=None, output_shape=None, bf16_fused=None, contract_axes=None):
    """One native request; None is a metadata-only admission decline."""
    cdef b2nd_matmul_view sources[2], target
    cdef b2nd_matmul_view_report report
    cdef b2nd_matmul_options options
    cdef NDArray array
    cdef int i, d, rc, axis, rank
    cdef int64_t length, stride
    memset(&options, 0, sizeof(options))
    operands = tuple(op.src if type(op) is blosc2.SimpleProxy else op for op in (left, right))
    arrays = tuple(op for op in (*operands, out) if isinstance(op, NDArray))
    cdef int fusion_mode, naxes = -1
    cdef int la[B2ND_MAX_DIM], ra[B2ND_MAX_DIM]
    cdef size_t counts[5]
    cdef c_bool bf16 = (left.dtype.name == "bfloat16" and left.dtype == right.dtype and left.dtype.isnative
                        and (out.dtype == left.dtype or out.dtype == np.dtype("float32")))
    if contract_axes is not None:
        if not bf16: return None
        naxes = len(contract_axes[0])
        if naxes > B2ND_MAX_DIM or naxes != len(contract_axes[1]):
            raise ValueError("Invalid tensor contraction axes")
        for d in range(naxes):
            la[d], ra[d] = contract_axes[0][d], contract_axes[1][d]
    owners = []
    with HandleLocks(arrays):
        if not bf16 and out.dtype not in (np.dtype("float32"), np.dtype("float64")):
            return None
        if isinstance(out, NDArray):
            array = out
            if (_reads_need_python(array.array.sc)
                    or _prefilter_runs_python(array.array.sc.storage.cparams.prefilter)):
                return None
        elif not isinstance(out, np.ndarray) or not out.flags.c_contiguous or not out.flags.writeable:
            return None
        if (out.ndim > B2ND_MAX_DIM or
                out.ndim + (2 if vector_axis is not None else 0) > B2ND_MATMUL_MAX_DIM):
            return None
        for i, op in enumerate(operands):
            if not isinstance(op, (NDArray, np.ndarray)):
                return None
            if ((not bf16 and op.dtype != out.dtype) or (not op.ndim and naxes < 0) or op.ndim > B2ND_MAX_DIM
                    or op.ndim + (1 if vector_axis is not None else 0) > B2ND_MATMUL_MAX_DIM
                    or (naxes < 0 and vector_axis is None and output_shape is None and op.ndim < 2)):
                return None
            if isinstance(op, NDArray):
                array = op
                if _reads_need_python(array.array.sc) or array.schunk._has_postfilter:
                    return None
            order = None if axes is None else axes[i]
            try:
                owners.append(matmul_view_binding(op, &sources[i], order))
            except ValueError as exc:
                if str(exc) == "Typed buffer allocation extent is unknown":
                    return None
                raise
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
            elif naxes < 0 and op.ndim == 1:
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
        if bf16:
            fusion_mode = -1 if bf16_fused is None else int(bool(bf16_fused))
            if _nogil_enter(RELEASEGIL and not blosc2.IS_WASM):
                with nogil:
                    rc = py_bf16_product(&sources[0], &sources[1], &target, &options, fusion_mode, naxes, la, ra, &report, counts)
                _nogil_exit()
            else:
                rc = py_bf16_product(&sources[0], &sources[1], &target, &options, fusion_mode, naxes, la, ra, &report, counts)
        elif _nogil_enter(RELEASEGIL and not blosc2.IS_WASM):
            with nogil:
                rc = b2nd_matmul_float_views(&sources[0], &sources[1], &target, &options, &report)
            _nogil_exit()
        else:
            rc = b2nd_matmul_float_views(&sources[0], &sources[1], &target, &options, &report)
        if rc == 1:
            return None
        _check_rc(rc, "Could not compute floating matrix product")
        info = {"route": "native-vecdot" if vector_axis is not None else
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
                        bfdot_available=bool(py_has_bfdot()),
                        fused_blocks=counts[0], raw_blocks=counts[1],
                        buffered_blocks=counts[2], special_blocks=counts[3], encoded_bytes=counts[4])
        return info


def _matmul_integer_available():
    return bool(b2_matmul_integer_available())


def _matmul_integer(NDArray left, NDArray right, NDArray out):
    cdef int rc
    with HandleLocks((left, right, out)):
        if (not b2_matmul_integer_available()
                or _reads_need_python(left.array.sc) or _reads_need_python(right.array.sc)
                or _reads_need_python(out.array.sc)
                or any(array.schunk._has_postfilter for array in (left, right, out))
                or _prefilter_runs_python(out.array.sc.storage.cparams.prefilter)):
            return False
        if _nogil_enter(RELEASEGIL and not blosc2.IS_WASM):
            with nogil:
                rc = b2_matmul_integer(left.array, right.array, out.array)
            _nogil_exit()
        else:
            rc = b2_matmul_integer(left.array, right.array, out.array)
        _check_rc(rc, "Could not compute integer matrix product")
        return True


def _random_pcg64_available():
    return bool(b2_random_pcg64_available())


def _random_pcg64_nd_prefilter_available():
    return b2_random_pcg64_available() >= 2


def _random_sample_available():
    return b2_random_sample_available()


def _random_sample(NDArray out, np.ndarray states, int kind, double location, double scale,
                   uint64_t offset, uint64_t span, int fused):
    if states.dtype != np.dtype("uint64") or states.ndim != 2 or states.shape[1] != 4 or not (
        states.flags.c_contiguous and states.flags.aligned
    ):
        raise ValueError("PCG64 state must contain four uint64 words per chunk")
    cdef const uint64_t *words = <const uint64_t *>states.data
    cdef size_t count = states.shape[0]
    cdef int rc
    with out._handle_lock:
        if (not b2_random_sample_available() or _reads_need_python(out.array.sc)
                or (out.ndim != 1 and b2_random_sample_available() < 3) or out.schunk._has_postfilter
                or _prefilter_runs_python(out.array.sc.storage.cparams.prefilter)):
            return False
        if _nogil_enter(RELEASEGIL and not blosc2.IS_WASM):
            with nogil:
                rc = b2_random_sample(out.array, words, count, kind, location, scale, offset, span, fused)
            _nogil_exit()
        else:
            rc = b2_random_sample(out.array, words, count, kind, location, scale, offset, span, fused)
        if rc == 1:
            return False
        _check_rc(rc, "Could not generate PCG64 distribution samples")
        return True


def _random_pcg64(NDArray out, np.ndarray states):
    if states.dtype != np.dtype("uint64") or states.ndim != 2 or states.shape[1] != 4 or not (
        states.flags.c_contiguous and states.flags.aligned
    ):
        raise ValueError("PCG64 state must contain four uint64 words per chunk")
    cdef const uint64_t *words = <const uint64_t *>states.data
    cdef size_t count = states.shape[0]
    cdef int rc
    with out._handle_lock:
        if (not b2_random_pcg64_available() or _reads_need_python(out.array.sc)
                or out.schunk._has_postfilter or _prefilter_runs_python(out.array.sc.storage.cparams.prefilter)):
            return False
        if _nogil_enter(RELEASEGIL and not blosc2.IS_WASM):
            with nogil:
                rc = b2_random_pcg64(out.array, words, count)
            _nogil_exit()
        else:
            rc = b2_random_pcg64(out.array, words, count)
        _check_rc(rc, "Could not generate PCG64 samples")
        return True


def _group_counts_available():
    return bool(b2_group_counts_available())


def _group_counts(NDArray keys, NDArray values=None, NDArray live=None):
    return _group_reduce_native(keys, values, live, 0, True)


def _group_sum_mean_available():
    return bool(b2_group_sum_mean_available())


def _group_sum_mean(NDArray keys, NDArray values, NDArray live=None, bint mean=False, bint skip_nan=True):
    return _group_reduce_native(keys, values, live, 2 if mean else 1, skip_nan)


cdef _group_reduce_native(NDArray keys, NDArray values, NDArray live, int operation, bint skip_nan):
    cdef size_t budget = 64 * 1024**2
    cdef size_t capacity, n = 0
    cdef b2nd_array_t *data = NULL if values is None else values.array
    cdef b2nd_array_t *mask = NULL if live is None else live.array
    cdef np.ndarray groups, counts
    cdef int rc
    arrays = tuple(array for array in (keys, values, live) if array is not None)
    with HandleLocks(arrays):
        if (not (b2_group_sum_mean_available() if operation else b2_group_counts_available())
                or keys.ndim != 1 or keys.dtype not in (np.dtype("uint8"), np.dtype("uint16"))
                or (operation and (values is None or values.dtype != np.dtype("float64")))
                or (values is not None and (values.shape != keys.shape or
                    values.dtype not in (np.dtype("float32"), np.dtype("float64"))))
                or (live is not None and (live.shape != keys.shape or live.dtype != np.dtype("bool")))
                or _reads_need_python(keys.array.sc)
                or (values is not None and _reads_need_python(values.array.sc))
                or (live is not None and _reads_need_python(live.array.sc))
                or any(array.schunk._has_postfilter for array in arrays)
                or sum(array.schunk.chunksize for array in arrays) > budget):
            return None
        capacity = min(keys.shape[0], 1 << (keys.dtype.itemsize * 8))
        groups = np.empty(capacity, dtype=np.uint16)
        counts = np.empty(capacity, dtype=np.float64 if operation else np.int64)
        if _nogil_enter(RELEASEGIL and not blosc2.IS_WASM):
            with nogil:
                if operation:
                    rc = b2_group_sum_mean(keys.array, data, mask, operation == 2, skip_nan,
                                     <uint16_t *>groups.data, <double *>counts.data, capacity, &n, budget)
                else:
                    rc = b2_group_counts(keys.array, data, mask, <uint16_t *>groups.data, <int64_t *>counts.data,
                                     capacity, &n, budget)
            _nogil_exit()
        else:
            if operation:
                rc = b2_group_sum_mean(keys.array, data, mask, operation == 2, skip_nan,
                                     <uint16_t *>groups.data, <double *>counts.data, capacity, &n, budget)
            else:
                rc = b2_group_counts(keys.array, data, mask, <uint16_t *>groups.data, <int64_t *>counts.data,
                                 capacity, &n, budget)
        _check_rc(rc, "Could not compute grouped reduction")
        return groups[:n].astype(keys.dtype), counts[:n].copy()


cdef _raise_miniexpr_error(blosc2_cparams *cparams):
    """Raise the first error that aux_miniexpr() recorded in a worker slot, if any, and clear them.
    Call it after each compression with miniexpr_prefilter: C-Blosc2 ignores the prefilter's return
    code when the output is disposable (reductions), and only reports a generic failure otherwise."""
    cdef me_udata* udata
    cdef const char* error = NULL
    cdef int tid
    if cparams.prefilter != <blosc2_prefilter_fn>miniexpr_prefilter or cparams.preparams == NULL:
        return
    udata = <me_udata*> cparams.preparams.user_data
    if udata == NULL:
        return
    for tid in range(256):
        if udata.workers[tid].error != NULL:
            if error == NULL:
                error = udata.workers[tid].error
            udata.workers[tid].error = NULL
    if error != NULL:
        raise RuntimeError(error.decode())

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


cdef class slice_flatter:
    cdef long long ndim
    cdef int done
    cdef long long[:] shape
    cdef long long[:] start
    cdef long long[:] stop
    cdef long long[:] strides
    cdef long long[:] indices
    cdef long long current_slice_start
    cdef long long current_slice_end
    cdef long long current_flat_idx  # Track the current flat index

    def __cinit__(self, long long[:] start not None, long long[:] stop not None, long long[:] strides not None):
        self.ndim = start.shape[0]
        self.done = 0
        self.start = start
        self.stop = stop
        self.strides = strides
        self.current_slice_start = -1
        self.current_slice_end = -1
        shape = tuple(stop[i] - start[i] for i in range(self.ndim))
        self.shape = np.array(shape, dtype=np.int64)
        self.indices = np.zeros(self.ndim, dtype=np.int64)
        # Initialize the flat index
        self.current_flat_idx = 0
        for j in range(self.ndim):
            self.current_flat_idx += self.start[j] * self.strides[j]

    def __iter__(self):
        return self

    @cython.boundscheck(False)
    @cython.wraparound(False)
    def __next__(self):
        cdef long long j, next_flat_idx
        cdef int extended_slice = 0

        # Check if we're done
        if self.done:
            if self.current_slice_start != -1:
                result = slice(self.current_slice_start, self.current_slice_end + 1)
                self.current_slice_start = -1
                return result
            raise StopIteration

        # Initialize first slice point if needed
        if self.current_slice_start == -1:
            next_flat_idx = 0
            for j in range(self.ndim):
                next_flat_idx += (self.start[j] + self.indices[j]) * self.strides[j]
            self.current_slice_start = next_flat_idx
            self.current_slice_end = next_flat_idx
            self.current_flat_idx = next_flat_idx
            self.incr_indices()

            # If we're done after the first element, return it
            if self.done:
                result = slice(self.current_slice_start, self.current_slice_end + 1)
                self.current_slice_start = -1
                return result

        # Extend slice as long as indices remain contiguous
        while not self.done:
            # Calculate next flat index
            next_flat_idx = 0
            for j in range(self.ndim):
                next_flat_idx += (self.start[j] + self.indices[j]) * self.strides[j]

            # If indices are contiguous, extend current slice
            if next_flat_idx == self.current_slice_end + 1:
                self.current_slice_end = next_flat_idx
                self.current_flat_idx = next_flat_idx
                self.incr_indices()
                extended_slice = 1
            else:
                # Non-contiguous index found, return current slice
                result = slice(self.current_slice_start, self.current_slice_end + 1)
                self.current_slice_start = next_flat_idx
                self.current_slice_end = next_flat_idx
                self.current_flat_idx = next_flat_idx
                self.incr_indices()
                return result

        # If we've reached the end after extending the slice
        if extended_slice:
            result = slice(self.current_slice_start, self.current_slice_end + 1)
            self.current_slice_start = -1
            return result

        # Should never reach here
        raise StopIteration

    @cython.boundscheck(False)
    @cython.wraparound(False)
    cdef void incr_indices(self) nogil:
        cdef long long i
        for i in range(self.ndim - 1, -1, -1):
            self.indices[i] += 1
            if self.indices[i] < self.shape[i]:
                break
            self.indices[i] = 0
            if i == 0:
                self.done = 1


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
        # In bytes, for the reason given in aux_miniexpr(): an index summary over a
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

    cdef me_udata *_fill_me_udata(self, inputs, fp_accuracy, aux_reduc, jit=None):
        cdef me_udata *udata = NULL
        cdef me_eval_params* eval_params
        cdef b2nd_array_t** inputs_
        cdef uint8_t** np_data
        cdef int32_t* np_typesizes
        cdef me_input_cache_s* input_chunk_caches
        cdef void* aux_reduc_ptr = NULL
        cdef int i
        if aux_reduc is not None:
            if not isinstance(aux_reduc, np.ndarray):
                raise TypeError("aux_reduc must be a NumPy array")
            aux_reduc_ptr = <void *> np.PyArray_DATA(<np.ndarray> aux_reduc)
        operands = list(inputs.values())
        ninputs = len(operands)
        udata = <me_udata *> calloc(1, sizeof(me_udata))
        if udata == NULL:
            raise MemoryError("Cannot allocate miniexpr user data")
        inputs_ = NULL
        np_data = NULL
        np_typesizes = NULL
        if ninputs > 0:
            inputs_ = <b2nd_array_t**> malloc(ninputs * sizeof(b2nd_array_t*))
            if inputs_ == NULL:
                free(udata)
                raise MemoryError("Cannot allocate miniexpr input table")
            np_data = <uint8_t**> calloc(ninputs, sizeof(uint8_t*))
            np_typesizes = <int32_t*> calloc(ninputs, sizeof(int32_t))
            if np_data == NULL or np_typesizes == NULL:
                _free_me_udata_tables(udata, inputs_, np_data, np_typesizes)
                raise MemoryError("Cannot allocate miniexpr raw-input tables")
        for i, operand in enumerate(operands):
            if isinstance(operand, np.ndarray):
                # Caller (fast_eval) guarantees C-contiguous, native-endian, non-scalar.
                inputs_[i] = NULL
                np_data[i] = <uint8_t*> np.PyArray_DATA(<np.ndarray> operand)
                np_typesizes[i] = <int32_t> (<np.ndarray> operand).itemsize
            else:
                inputs_[i] = <b2nd_array_t*><uintptr_t>operand.c_array
        udata.inputs = inputs_
        udata.np_data = np_data
        udata.np_typesizes = np_typesizes
        udata.ninputs = ninputs
        input_chunk_caches = NULL
        if ninputs > 0:
            input_chunk_caches = <me_input_cache_s*> calloc(ninputs, sizeof(me_input_cache_s))
            if input_chunk_caches == NULL:
                _free_me_udata_tables(udata, inputs_, np_data, np_typesizes)
                raise MemoryError("Cannot allocate miniexpr chunk caches")
            for i in range(ninputs):
                input_chunk_caches[i].nchunk = -1
                input_chunk_caches[i].state = ME_CACHE_EMPTY
                input_chunk_caches[i].state_lock = PyThread_allocate_lock()
                if input_chunk_caches[i].state_lock == NULL:
                    while i > 0:
                        i -= 1
                        if input_chunk_caches[i].state_lock != NULL:
                            PyThread_free_lock(input_chunk_caches[i].state_lock)
                        if input_chunk_caches[i].ready_lock != NULL:
                            PyThread_free_lock(input_chunk_caches[i].ready_lock)
                    free(input_chunk_caches)
                    _free_me_udata_tables(udata, inputs_, np_data, np_typesizes)
                    raise MemoryError("Cannot allocate miniexpr chunk cache state lock")
                input_chunk_caches[i].ready_lock = PyThread_allocate_lock()
                if input_chunk_caches[i].ready_lock == NULL:
                    PyThread_free_lock(input_chunk_caches[i].state_lock)
                    input_chunk_caches[i].state_lock = NULL
                    while i > 0:
                        i -= 1
                        if input_chunk_caches[i].state_lock != NULL:
                            PyThread_free_lock(input_chunk_caches[i].state_lock)
                        if input_chunk_caches[i].ready_lock != NULL:
                            PyThread_free_lock(input_chunk_caches[i].ready_lock)
                    free(input_chunk_caches)
                    _free_me_udata_tables(udata, inputs_, np_data, np_typesizes)
                    raise MemoryError("Cannot allocate miniexpr chunk cache ready lock")
        udata.input_chunk_caches = input_chunk_caches
        eval_params = <me_eval_params*> malloc(sizeof(me_eval_params))
        if eval_params == NULL:
            for i in range(ninputs):
                if input_chunk_caches[i].state_lock != NULL:
                    PyThread_free_lock(input_chunk_caches[i].state_lock)
                if input_chunk_caches[i].ready_lock != NULL:
                    PyThread_free_lock(input_chunk_caches[i].ready_lock)
            free(input_chunk_caches)
            _free_me_udata_tables(udata, inputs_, np_data, np_typesizes)
            raise MemoryError("Cannot allocate miniexpr eval params")
        eval_params.disable_simd = False
        eval_params.simd_ulp_mode = ME_SIMD_ULP_3_5 if fp_accuracy == blosc2.FPAccuracy.MEDIUM else ME_SIMD_ULP_1
        if jit is None:
            eval_params.jit_mode = <me_jit_mode>b2_artifact_auto_jit_mode()
        elif jit:
            eval_params.jit_mode = ME_JIT_ON
        else:
            eval_params.jit_mode = ME_JIT_OFF
        udata.eval_params = eval_params
        udata.array = self.array
        udata.aux_reduc_ptr = aux_reduc_ptr
        # Save these in udf_udata to avoid computing them for each block
        for i in range(self.array.ndim):
            udata.chunks_in_array[i] = udata.array.extshape[i] // udata.array.chunkshape[i]
            udata.blocks_in_chunk[i] = udata.array.extchunkshape[i] // udata.array.blockshape[i]

        return udata

    cdef mm_udata *_fill_mm_udata(self, inputs):
        cdef mm_udata *udata = <mm_udata *> malloc(sizeof(mm_udata))
        cdef int cstrides, bstrides, estrides
        cdef b2nd_array_t* inp
        cdef b2nd_array_t** inputs_ = <b2nd_array_t**> malloc(2 * sizeof(b2nd_array_t*))
        for i in range(2):
            operand = inputs['x1'] if i == 0 else inputs['x2']
            inputs_[i] = <b2nd_array_t*><uintptr_t>operand.c_array
            inputs_[i].chunk_cache.nchunk = -1
            inputs_[i].chunk_cache.data = NULL
        udata.inputs = inputs_
        udata.array = self.array

        # Save these in udf_udata to avoid computing them for each block
        for i in range(3):
            udata.chunks_strides[i][self.array.ndim - 1] = 1
            udata.blocks_strides[i][self.array.ndim - 1] = 1
            udata.el_strides[i][self.array.ndim - 1] = 1
        for idx in range(2, self.array.ndim + 1):
            i = self.array.ndim - idx
            udata.chunks_strides[0][i] = udata.chunks_strides[0][i + 1] * udata.array.extshape[i + 1] // udata.array.chunkshape[i + 1]
            udata.blocks_strides[0][i] = udata.blocks_strides[0][i + 1] * udata.array.extchunkshape[i + 1] // udata.array.blockshape[i + 1]
            udata.el_strides[0][i] = udata.el_strides[0][i + 1] * udata.array.blockshape[i + 1]

        for j in range(1, 3):
            inp = inputs_[j - 1]
            cstrides = bstrides = estrides = 1
            for idx in range(2, self.array.ndim + 1):
                i = inp.ndim - idx
                if (inp.shape[i + 1] == 1 and i < inp.ndim - 3) or i < 0:
                    udata.chunks_strides[j][i] = 0
                    udata.blocks_strides[j][i] = 0
                    udata.el_strides[j][i] = 0
                else:
                    bstrides *= inp.extchunkshape[i + 1] // inp.blockshape[i + 1]
                    cstrides *= inp.extshape[i + 1] // inp.chunkshape[i + 1]
                    estrides *= inp.blockshape[i + 1]
                    udata.chunks_strides[j][i] = cstrides
                    udata.blocks_strides[j][i] = bstrides
                    udata.el_strides[j][i] = estrides

        return udata

    @_handle_locked
    def _set_pref_expr(self, expression, inputs, fp_accuracy, aux_reduc=None, jit=None,
                       candidate_blocks=None):
        for operand in inputs.values():
            if not isinstance(operand, np.ndarray) and _reads_need_python(
                    (<b2nd_array_t*><uintptr_t>operand.c_array).sc):
                raise ValueError("miniexpr cannot read operands that use a codec or filter registered "
                                 "from Python")
        # Do not install a prefilter or allocate worker state until preparation
        # succeeds: rejected source must leave the destination usable.
        cdef blosc2_cparams* cparams = self.array.sc.storage.cparams
        if cparams.prefilter != NULL:
            raise ValueError("The destination already has a prefilter")
        _check_cparams(cparams)

        cdef int jit_mode = b2_artifact_auto_jit_mode()
        if jit is True:
            jit_mode = ME_JIT_ON
        elif jit is False:
            jit_mode = ME_JIT_OFF

        cdef me_udata* udata = NULL
        cdef void* formula_grid_handle = NULL

        # Optional candidate-block bitmap (1-D only): a contiguous uint8 array,
        # one byte per global miniexpr block (0 = skip, non-zero = evaluate).
        # The contiguous buffer is returned so the caller can keep it alive until
        # the prefilter is removed (the prefilter runs synchronously during the
        # update_data loop); letting it be collected would dangle the pointer.
        cdef np.ndarray cb = None
        if candidate_blocks is not None and self.array.ndim == 1:
            cb = np.ascontiguousarray(candidate_blocks, dtype=np.uint8)

        # Get the compiled expression handle for multi-threading
        cdef Py_ssize_t n = len(inputs)
        if n > 128:
            raise ValueError("miniexpr supports at most 128 input slots")
        cdef me_variable variables[128]
        memset(variables, 0, sizeof(variables))
        names = [k.encode("utf-8") if isinstance(k, str) else k for k in inputs]
        cdef bytes var_name
        cdef me_variable *var
        cdef np.dtype out_np_dtype = np.dtype(self.dtype)
        cdef me_dtype me_output_dtype = _me_dtype_from_numpy_dtype(out_np_dtype)
        if <int>me_output_dtype < 0:
            raise TypeError(f"miniexpr does not support output dtype: {out_np_dtype}")

        cdef np.dtype operand_dtype
        for i, (k, v) in enumerate(inputs.items()):
            var = &variables[i]
            var_name = names[i]
            var.name = var_name
            operand_dtype = np.dtype(v.dtype)
            var.dtype = _me_dtype_from_numpy_dtype(operand_dtype)
            if <int>var.dtype < 0:
                raise TypeError(f"miniexpr does not support operand dtype '{operand_dtype}' for input '{k}'")
            var.address = NULL  # chunked compile: addresses provided later
            var.type = 0  # auto-set to ME_VARIABLE inside compiler
            var.context = NULL
            var.itemsize = v.dtype.itemsize if v.dtype.num in (18, 19) else 0 # only store item size for strings/bytes

        cdef int error = 0
        cdef bytes expression_bytes
        cdef str expression_display
        from blosc2.utils import canonicalize_miniexpr_functions
        expression = canonicalize_miniexpr_functions(expression)
        if isinstance(expression, str):
            expression_display = expression
            expression_bytes = (<str>expression).encode("utf-8")
        elif isinstance(expression, bytes):
            expression_bytes = expression
            expression_display = (<bytes>expression).decode("utf-8", "replace")
        else:
            expression_display = str(expression)
            expression_bytes = expression_display.encode("utf-8")
        cdef me_dtype = me_output_dtype
        cdef me_expr *out_expr = NULL
        cdef int ndims = self.array.ndim
        cdef int64_t* shape = &self.array.shape[0]
        cdef int32_t* chunkshape = &self.array.chunkshape[0]
        cdef int32_t* blockshape = &self.array.blockshape[0]
        cdef int rc
        import re
        # Formula reductions and ND coordinates are deliberately not part of the
        # new formula contract yet. Keep those historic callers on the
        # compatibility evaluator instead of silently changing their semantics.
        legacy_formula = re.search(
            r"\b(?:block_)?(?:sum|mean|prod|min|max|any|all|argmin|argmax|std|var)\s*\(",
            expression_display,
        ) or re.search(r"\b(?:_flat_idx|_ndim|_[in]\d+)\b", expression_display)
        if aux_reduc is None and not legacy_formula and not any(
                line.lstrip().startswith("def ") for line in expression_display.splitlines()):
            # Plain formulas keep their language regardless of JIT preference.
            rc = b2_formula_grid_prepare(expression_bytes, variables, n, me_dtype,
                                        out_np_dtype.itemsize, ndims, shape, chunkshape,
                                         blockshape, &formula_grid_handle)
            rc = ME_COMPILE_SUCCESS if rc == 0 else ME_COMPILE_ERR_OOM if rc == -6 else ME_COMPILE_ERR_INVALID_ARG
        else:
            # Explicit transition-only compatibility path. Never reclassify
            # full source or unresolved formula reductions as portable kernels.
            rc = _me_compile_nd_configured(expression_bytes, variables, n, me_dtype, ndims,
                                          shape, chunkshape, blockshape, jit_mode,
                                          &error, &out_expr)
        cdef str me_error_msg = _me_compile_error_details(rc, error)
        if rc != ME_COMPILE_SUCCESS:
            me_free(out_expr)
            b2_formula_grid_free(formula_grid_handle)
        if rc == ME_COMPILE_ERR_INVALID_ARG_TYPE:
            raise TypeError(f"miniexpr does not support operand or output dtype: {expression_display}; details: {me_error_msg}")
        if rc != ME_COMPILE_SUCCESS:
            raise NotImplementedError(f"Cannot compile expression: {expression_display}; details: {me_error_msg}")
        # The output container was allocated before compiling, so a width miniexpr
        # infers differently from the container's would overrun the block buffer.
        cdef size_t inferred_itemsize = me_get_itemsize(out_expr) if out_expr != NULL else out_np_dtype.itemsize
        if out_expr != NULL and me_output_dtype in (ME_STRING, ME_BYTES) and inferred_itemsize != <size_t> out_np_dtype.itemsize:
            me_free(out_expr)
            raise ValueError(
                f"miniexpr infers a {inferred_itemsize}-byte string result for "
                f"{expression_display}, but the output array is {out_np_dtype}"
            )
        cdef blosc2_prefilter_params* preparams = <blosc2_prefilter_params *> calloc(1, sizeof(blosc2_prefilter_params))
        if preparams == NULL:
            me_free(out_expr)
            b2_formula_grid_free(formula_grid_handle)
            raise MemoryError("Cannot allocate miniexpr prefilter parameters")
        try:
            udata = self._fill_me_udata(inputs, fp_accuracy, aux_reduc, jit=jit)
        except BaseException:
            free(preparams)
            me_free(out_expr)
            b2_formula_grid_free(formula_grid_handle)
            raise
        udata.miniexpr_handle = out_expr
        udata.formula_grid_handle = formula_grid_handle
        if cb is not None:
            udata.candidate_blocks = <const uint8_t*> np.PyArray_DATA(cb)
            udata.candidate_blocks_len = <int64_t> cb.shape[0]
        preparams.user_data = udata
        preparams.output_is_disposable = True if (aux_reduc is not None or cparams.clevel == 0) else False
        cparams.preparams = preparams
        cparams.prefilter = <blosc2_prefilter_fn> miniexpr_prefilter

        if self.array.sc.cctx != NULL:
            # Freeing NULL context can lead to segmentation fault
            blosc2_free_ctx(self.array.sc.cctx)
        self.array.sc.cctx = blosc2_create_cctx(dereference(cparams))
        if self.array.sc.cctx == NULL:
            (<SChunk>self.schunk)._remove_prefilter(None, False)
            raise RuntimeError("Could not create compression context")

        # Return the anchored bitmap buffer (or None) so the caller keeps it
        # alive for the duration of the prefilter-driven update_data loop.
        return cb

    def _dsl_jit_status(self, expression, inputs):
        """Compatibility spelling for a portable preparation-only JIT probe."""
        import re
        from blosc2.menudet_kernel import MenudetError, MenudetKernel, menudet_dtype_descriptor

        entry = re.search(r"(?m)^def ([A-Za-z_]\w*)\(", expression)
        if entry is None:
            return {"compiled": False, "jit": False, "status": "invalid_source"}
        ndim = self.ndim if re.search(r"\b(?:_flat_idx|_ndim|_[in]\d+)\b", expression) else 0
        recipe = {
            "version": 1, "language_version": "0.2", "source": expression,
            "entry_point": entry.group(1), "inputs": list(inputs), "constants": [],
            "output": menudet_dtype_descriptor(self.dtype),
            "cardinality": "elementwise", "ndim": ndim, "casting": "unsafe",
        }
        try:
            kernel = MenudetKernel.from_recipe(
                recipe, {name: value.dtype for name, value in inputs.items()}, jit=True
            )
        except MenudetError as error:
            if "declared elementwise result disagrees with block scalar source" not in str(error):
                return {"compiled": False, "jit": False, "status": error.status}
            recipe["cardinality"] = "block_scalar"
            try:
                kernel = MenudetKernel.from_recipe(
                    recipe, {name: value.dtype for name, value in inputs.items()}, jit=True
                )
            except MenudetError as scalar_error:
                return {"compiled": False, "jit": False, "status": scalar_error.status}
        return {"compiled": True, "jit": kernel.has_jit, "status": "ME_COMPILE_SUCCESS"}

    @_handle_locked
    def _set_pref_matmul(self, inputs, fp_accuracy):
        cdef b2nd_array_t* operand
        # matmul_prefilter() has kernels for these only, and cannot raise
        if self.dtype not in (np.float32, np.float64, np.int32, np.int64) or any(
                inputs[name].dtype != self.dtype for name in ("x1", "x2")):
            raise TypeError(
                "The fast matmul path needs operands and output of one dtype out of float32, float64, "
                f"int32, int64 (native byte order), not {inputs['x1'].dtype}, {inputs['x2'].dtype} -> "
                f"{self.dtype}"
            )
        for name in ("x1", "x2"):
            operand = <b2nd_array_t*><uintptr_t>inputs[name].c_array
            # aux_matmul() reads the chunks from sc.data, which frames (on disk, or in memory
            # with contiguous=True) do not fill
            if operand.sc.frame != NULL:
                raise ValueError("The fast matmul path does not support frame-backed operands")
            if _reads_need_python(operand.sc):
                raise ValueError("The fast matmul path does not support operands that use a codec or "
                                 "filter registered from Python")
        # Set prefilter for miniexpr
        cdef blosc2_cparams* cparams = self.array.sc.storage.cparams
        cparams.prefilter = <blosc2_prefilter_fn> matmul_prefilter

        cdef mm_udata* udata = self._fill_mm_udata(inputs)
        cdef b2nd_array_t* out_arr = udata.array
        cdef blosc2_prefilter_params* preparams = <blosc2_prefilter_params *> calloc(1, sizeof(blosc2_prefilter_params))
        preparams.user_data = udata
        preparams.output_is_disposable = False
        cparams.preparams = preparams
        _check_cparams(cparams)

        if self.array.sc.cctx != NULL:
            # Freeing NULL context can lead to segmentation fault
            blosc2_free_ctx(self.array.sc.cctx)
        self.array.sc.cctx = blosc2_create_cctx(dereference(cparams))
        if self.array.sc.cctx == NULL:
            raise RuntimeError("Could not create compression context")

    def _menudet_chunk_buffer(self):
        """Decode one physical chunk without leaking codec floating flags."""
        cdef fenv_t environment
        buffer = np.empty(self.array.sc.chunksize // self.dtype.itemsize, dtype=self.dtype)
        if feholdexcept(&environment):
            raise RuntimeError("Cannot isolate Menudet chunk decoder floating environment")
        try:
            self.schunk.decompress_chunk(0, dst=buffer)
        finally:
            if fesetenv(&environment):
                raise RuntimeError("Cannot restore Menudet chunk decoder floating environment")
        return buffer[:self.size]

    def _execute_menudet_prefilter(self, MenudetArtifactHandle kernel, inputs,
                                    np.ndarray numpy_out=None, chunk_range=None, driver_input=None,
                                    diagonal=None, chunk_indices=None,
                                    np.ndarray reduction_out=None, int reduction_op=0,
                                    int reduction_src_type=-1, int reduction_acc_type=-1,
                                    np.ndarray candidate_blocks=None, bint prune_chunks=False,
                                    bint identity_map=False,
                                    np.ndarray arg_indices=None):
        cdef menudet_prefilter_state state
        cdef menudet_prefilter_worker *worker
        cdef blosc2_prefilter_params parameters
        cdef blosc2_cparams *cparams = self.array.sc.storage.cparams
        cdef NDArray value
        cdef int i, tid, rc
        cdef int32_t decoded_bytes, encoded_bytes, block_bytes
        cdef size_t decoder_contexts = 0, input_buffer_allocations = 0, input_chunk_fetches = 0
        cdef size_t placeholder_bytes = 0
        cdef size_t processed_chunks = 0
        cdef int64_t chunk, blocks_per_chunk = 0, block_cursor
        cdef int64_t begin = 0, end = self.array.sc.nchunks
        cdef bint disposable_sink = numpy_out is not None or reduction_out is not None
        cdef bint has_candidate
        cdef b2_fp_env sum_environment
        cdef np.ndarray moments_partials = None
        cdef double moments_state[4]
        cdef int64_t moments_origin, moments_remaining, moments_chunk_blocks
        if chunk_range is not None:
            begin, end = chunk_range
        memset(&state, 0, sizeof(state))
        memset(&parameters, 0, sizeof(parameters))
        state.artifact = kernel._handle
        state.is_core = kernel._is_core
        state.ndim = kernel._native_rank()
        if diagonal is not None:
            state.diagonal_enabled = True
            state.diagonal = diagonal
        state.ninputs = len(inputs)
        state.size = (next(iter(inputs.values())).size if inputs
                      else (numpy_out.size if numpy_out is not None else self.array.shape[0]))
        state.chunk_items = self.array.chunkshape[0]
        state.block_items = self.array.blockshape[0]
        state.grid_ndim = self.array.ndim
        if inputs and state.grid_ndim > 1:
            # The eligibility gate admits only flat C-order chunk/block runs. Their
            # physical blocks are contiguous logical spans; flatten scheduling
            # without changing the artifact's (context-free) semantics.
            state.size = self.size
            state.chunk_items = int(np.prod(self.chunks))
            state.block_items = int(np.prod(self.blocks))
            state.grid_ndim = 1
        if state.grid_ndim > 1:
            state.size = 1
            state.chunk_items = 1
            state.block_items = 1
            for i in range(state.grid_ndim):
                state.shape[i] = self.array.shape[i]
                state.chunkshape[i] = self.array.chunkshape[i]
                state.blockshape[i] = self.array.blockshape[i]
                state.chunkgrid[i] = (state.shape[i] + state.chunkshape[i] - 1) // state.chunkshape[i]
                state.blockgrid[i] = (state.chunkshape[i] + state.blockshape[i] - 1) // state.blockshape[i]
                state.size *= state.shape[i]
                state.chunk_items *= state.blockgrid[i] * state.blockshape[i]
                state.block_items *= state.blockshape[i]
        state.fp_supported = 1
        if numpy_out is not None:
            state.numpy_output = <uint8_t *>numpy_out.data
        if reduction_out is not None:
            state.reduction_op = reduction_op
            state.reduction_src_type = reduction_src_type
            state.reduction_acc_type = reduction_acc_type
            state.reduction_acc_itemsize = reduction_out.dtype.itemsize
            if reduction_op == B2_REDUCE_MOMENTS:
                state.reduction_acc_itemsize *= 4
                memset(moments_state, 0, sizeof(moments_state))
                moments_partials = np.empty((state.chunk_items // state.block_items) * 4, dtype=np.float64)
                state.reduction_output = <uint8_t *>moments_partials.data
            else:
                state.reduction_output = <uint8_t *>reduction_out.data
        state.identity_map = identity_map
        state.arg_indices = <int64_t *>arg_indices.data if arg_indices is not None else NULL
        if candidate_blocks is not None:
            state.candidate_blocks = <const uint8_t *>candidate_blocks.data
            state.candidate_blocks_len = candidate_blocks.size
            blocks_per_chunk = state.chunk_items // state.block_items
        # All names and source arrays stay owned by kernel/inputs until the
        # synchronous compression workers have joined and the context is freed.
        for i, (name, source) in enumerate(inputs.items()):
            if type(source) is np.ndarray:
                state.numpy_inputs[i] = <const uint8_t *>(<np.ndarray>source).data
            else:
                value = source
                state.inputs[i] = value.array
            state.signature[i].name = kernel._native_name(i)
            # Mapping order may differ from the artifact's signature order.
            encoded_name = name.encode("utf-8")
            for j in range(state.ninputs):
                if encoded_name == <bytes>kernel._native_name(j):
                    state.signature[i].name = kernel._native_name(j)
                    state.signature[i].dtype = kernel._native_dtype(j)
                    state.signature[i].itemsize = kernel._native_width(j)
                    break
        data = (np.empty(self.array.sc.chunksize, dtype=np.uint8)
                if driver_input is None else driver_input)
        # One block offset plus one zero-run marker per byte stream. Small
        # chunks can take Blosc2's memcpy shortcut, so retain at least 128 bytes.
        placeholder_capacity = BLOSC2_MAX_OVERHEAD + max(
            128, ((self.array.sc.chunksize + self.array.sc.blocksize - 1)
                  // self.array.sc.blocksize) * (4 + 4 * self.array.sc.typesize))
        chunk_buffer = (np.empty(placeholder_capacity, dtype=np.uint8)
                        if disposable_sink else None)
        state.nworkers = cparams.nthreads
        # One compact allocation holds worker records and only the bindings
        # actually used by this signature, rather than 128 slots per worker.
        state.workers = <menudet_prefilter_worker *>calloc(state.nworkers,
            sizeof(menudet_prefilter_worker) + state.ninputs * (sizeof(b2_artifact_buffer) + sizeof(void *)))
        if state.workers == NULL:
            raise MemoryError()
        parameters.user_data = &state
        # Only external sinks discard the compressed placeholder. Retained
        # Blosc2 output, including clevel=0, uses the full-write contract below.
        parameters.output_is_disposable = disposable_sink
        cparams.prefilter = menudet_menudet_prefilter
        cparams.preparams = &parameters
        try:
            # Active workers allocate their private scratch on first use.
            for tid in range(state.nworkers):
                worker = &state.workers[tid]
                worker.bindings = <b2_artifact_buffer *>(state.workers + state.nworkers) + tid * state.ninputs
                worker.decoders = <blosc2_context **>(<b2_artifact_buffer *>(state.workers + state.nworkers)
                    + state.nworkers * state.ninputs) + tid * state.ninputs
                worker.fp_supported = 1
                for i in range(state.ninputs):
                    worker.bindings[i] = state.signature[i]
            if self.array.sc.cctx != NULL:
                blosc2_free_ctx(self.array.sc.cctx)
            self.array.sc.cctx = blosc2_create_cctx(cparams[0])
            if self.array.sc.cctx == NULL:
                raise MemoryError("Cannot create Menudet prefilter compression context")
            if blosc2_set_prefilter_full_write(self.array.sc.cctx, True) < 0:
                raise RuntimeError("Cannot enable Menudet prefilter full-write output")
            try:
                # Reuse the native context and scratch over a full range,
                # selected compressed chunks, or a NumPy worker's chunk queue.
                for chunk in (range(begin, end) if chunk_indices is None else chunk_indices):
                    if chunk < begin or chunk >= end:
                        raise ValueError("Dynamic prefilter chunk is outside the output domain")
                    if prune_chunks and state.candidate_blocks != NULL:
                        has_candidate = False
                        for block_cursor in range(chunk * blocks_per_chunk, (chunk + 1) * blocks_per_chunk):
                            if block_cursor < state.candidate_blocks_len and state.candidate_blocks[block_cursor]:
                                has_candidate = True
                                break
                        if not has_candidate:
                            continue
                    # Fetch/validate each compressed input chunk once. The
                    # synchronous update joins all workers before these shared
                    # read-only pointers advance to the next chunk.
                    for i in range(state.ninputs):
                        if state.numpy_inputs[i] != NULL:
                            continue
                        if state.chunk_owned[i]:
                            free(state.chunks[i])
                        state.chunks[i] = NULL
                        state.chunk_owned[i] = False
                        state.chunk_bytes[i] = blosc2_schunk_get_chunk(state.inputs[i].sc, chunk,
                            &state.chunks[i], &state.chunk_owned[i])
                        input_chunk_fetches += 1
                        if state.chunk_bytes[i] < 0:
                            state.status = -5
                            state.error.native_status = state.chunk_bytes[i]
                            strcpy(state.error.message, "Menudet prefilter could not read an input chunk")
                            raise_artifact_error(state.status, &state.error)
                        rc = blosc2_cbuffer_sizes(state.chunks[i], &decoded_bytes, &encoded_bytes, &block_bytes)
                        if rc < 0 or block_bytes != state.inputs[i].sc.blocksize:
                            state.status = -5
                            state.error.native_status = rc
                            strcpy(state.error.message, "Menudet prefilter input block layout mismatch")
                            raise_artifact_error(state.status, &state.error)
                    if disposable_sink:
                        # Always releases the GIL, including single-threaded
                        # contexts driven by independent coarse workers.
                        placeholder_bytes += self.schunk._prefilter_data(chunk, data, chunk_buffer)
                    else:
                        self.schunk.update_data(chunk, data, copy=False)
                    processed_chunks += 1
                    # Disposable sinks capture callback failures locally
                    # rather than propagating them through Blosc2.
                    for tid in range(state.nworkers):
                        if state.workers[tid].status:
                            menudet_prefilter_merge(&state)
                            raise_artifact_error(state.status, &state.error)
                    if reduction_op == B2_REDUCE_MOMENTS:
                        if b2_fp_hold(&sum_environment):
                            raise RuntimeError("Cannot isolate moments merge floating environment")
                        rc = 0
                        with nogil:
                            moments_origin = chunk * state.chunk_items
                            moments_remaining = min(state.chunk_items, state.size - moments_origin)
                            if moments_remaining > 0:
                                moments_chunk_blocks = (moments_remaining + state.block_items - 1) // state.block_items
                                rc = b2_moments_merge_chunk(
                                    moments_state,
                                    <const double *>moments_partials.data,
                                    moments_chunk_blocks,
                                )
                        state.workers[0].fp_flags |= b2_pairwise_flags()
                        if b2_fp_restore(&sum_environment):
                            raise RuntimeError("Cannot restore moments merge floating environment")
                        if rc:
                            raise RuntimeError("Native moments merge failed")
            except Exception:
                menudet_prefilter_merge(&state)
                if state.status:
                    raise_artifact_error(state.status, &state.error)
                raise
            menudet_prefilter_merge(&state)
            if state.status:
                raise_artifact_error(state.status, &state.error)
            if reduction_op == B2_REDUCE_MOMENTS:
                memcpy(reduction_out.data, moments_state, sizeof(moments_state))
        finally:
            if self.array.sc.cctx != NULL:
                blosc2_free_ctx(self.array.sc.cctx)
            cparams.prefilter = NULL
            cparams.preparams = NULL
            self.array.sc.cctx = blosc2_create_cctx(cparams[0])
            for tid in range(state.nworkers):
                worker = &state.workers[tid]
                free(worker.edge_output)
                for i in range(state.ninputs):
                    if state.numpy_inputs[i] != NULL:
                        continue
                    if worker.decoders[i] != NULL:
                        decoder_contexts += 1
                        blosc2_free_ctx(worker.decoders[i])
                    if worker.bindings[i].data != NULL:
                        input_buffer_allocations += 1
                    free(<void *>worker.bindings[i].data)
            free(state.workers)
            for i in range(state.ninputs):
                if state.chunk_owned[i]:
                    free(state.chunks[i])
        result = reduction_out if reduction_out is not None else (numpy_out if numpy_out is not None else self)
        return result, {"route": "menudet-prefilter", "evaluated_blocks": state.evaluated_blocks,
                          "identity_map_skipped": bool(identity_map),
                          "summation": None,
                          "logical_leaf_items": None,
                          "reduction_buffer_bytes": (
                              moments_partials.nbytes if reduction_op == B2_REDUCE_MOMENTS else 0
                          ),
                          "processed_chunks": processed_chunks,
                         "output_destination": ("reduction" if reduction_out is not None
                                                else ("numpy" if numpy_out is not None else "blosc2")),
                         "discarded_output_bytes": placeholder_bytes,
                        "fp_flags": state.fp_flags, "fp_supported": bool(state.fp_supported),
                         "threads": cparams.nthreads,
                          "native_decoder_contexts": decoder_contexts,
                         "input_buffer_allocations": input_buffer_allocations,
                         "input_chunk_fetches": input_chunk_fetches,
                         "output_zero_fill_bytes": state.output_zero_fill_bytes,
                          "output_chunk_buffer_bytes": (chunk_buffer.nbytes if disposable_sink
                                                       else self.array.sc.chunksize),
                         "input_buffer_bytes": cparams.nthreads * sum(
                             state.block_items * source.dtype.itemsize for source in inputs.values()
                             if isinstance(source, NDArray))}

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


def _repeat_bytes_available():
    return bool(b2_repeat_available())


def _repeat_bytes(shape, chunks, blocks, bytes pattern):
    cdef _B2ndContext ctx = create_b2nd_context(shape, chunks, blocks, np.dtype("uint8"), {})
    cdef b2nd_array_t *array
    _check_rc(b2_repeat_bytes(ctx.ptr, &array, pattern, len(pattern)), "Could not repeat byte pattern")
    return blosc2.NDArray(_schunk=PyCapsule_New(array.sc, <char *> "blosc2_schunk*", NULL),
                          _array=PyCapsule_New(array, <char *> "b2nd_array_t*", NULL))


def _generator_available():
    return bool(b2_generator_available())


def _generate(shape, chunks, blocks, dtype, MenudetArtifactHandle handle, diagonal, **kwargs):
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
            rc = b2_generate(ctx.ptr, &array, handle._handle, handle._is_core, offset)
        _nogil_exit()
    else:
        rc = b2_generate(ctx.ptr, &array, handle._handle, handle._is_core, offset)
    _check_rc(rc, "Could not materialize generator")
    result = blosc2.NDArray(_schunk=PyCapsule_New(array.sc, <char *> "blosc2_schunk*", NULL),
                            _array=PyCapsule_New(array, <char *> "b2nd_array_t*", NULL))
    result._schunk.mode = kwargs.get("mode", "a")
    return result


def _affine_available():
    return bool(b2_affine_available())


def _integer_affine_available():
    return bool(b2_integer_affine_available())


def _extended_eye_available():
    return bool(b2_extended_eye_available())


def _affine(shape, chunks, blocks, dtype, start, step, *, diagonal=False, **kwargs):
    cdef _B2ndContext ctx = create_b2nd_context(shape, chunks, blocks, dtype, kwargs)
    if ctx.ptr == NULL:
        raise RuntimeError("Error while creating the context")
    cdef b2nd_array_t *array
    if diagonal:
        _check_rc(b2_eye(ctx.ptr, &array, start), "Could not create diagonal")
    elif dtype.kind in "biu":
        _check_rc(b2_integer_affine(ctx.ptr, &array, start, step), "Could not create integer ramp")
    else:
        _check_rc(b2_affine(ctx.ptr, &array, start, step), "Could not create ramp")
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
        b2_set_matmul_backend(B2_MATMUL_BACKEND_AUTO)
    elif mode == "naive":
        b2_set_matmul_backend(B2_MATMUL_BACKEND_NAIVE)
    elif mode == "accelerate":
        b2_set_matmul_backend(B2_MATMUL_BACKEND_ACCELERATE)
    elif mode == "cblas":
        b2_set_matmul_backend(B2_MATMUL_BACKEND_CBLAS)
    else:
        raise ValueError("mode must be 'auto', 'naive', 'accelerate', or 'cblas'")


def get_matmul_block_backend():
    return b2_get_matmul_backend_name().decode("utf-8")


def get_selected_matmul_block_backend():
    return b2_get_selected_matmul_backend_name().decode("utf-8")


def get_loaded_matmul_cblas_library():
    cdef const char *path = b2_get_loaded_cblas_path()
    if path == NULL:
        return None
    return path.decode("utf-8")


def menudet_artifact_options_available():
    return bool(b2_artifact_options_available())


def menudet_prefilter_inputs_eligible(inputs, allow_numpy=False, output=None, output_dtype=None):
    """Metadata-only gate for bounded flat C-order chunk/block Menudet prefilters."""
    cdef NDArray value
    if not b2_artifact_descriptor_available() or blosc2.IS_WASM or len(inputs) > 128:
        return False
    if not inputs and not isinstance(output, NDArray):
        return False
    # Blizz needs a complete input block and cannot run a prefilter.
    if isinstance(output, NDArray) and (<NDArray>output).array.sc.compcode == blosc2.Codec.BLIZZ.value:
        return False
    first = next((source for source in inputs.values() if isinstance(source, NDArray)), None)
    if first is None and (allow_numpy or not inputs):
        first = output
    if not isinstance(first, NDArray) or not first.size:
        return False
    if not inputs and first.ndim > 1:
        return (first.ndim <= 16 and first.schunk.chunksize <= 32 * 1024**2)
    from .ndarray import chunks_tile_flat
    if not chunks_tile_flat(first.shape, first.chunks, first.blocks):
        return False
    # The scheduling dummy chunk is host scratch, separate from input blocks.
    # A supplied destination provides the exact output width; otherwise eight
    # bytes covers every numeric output dtype admitted by the Python gate.
    output_width = (output.dtype.itemsize if isinstance(output, NDArray)
                     else (np.dtype(output_dtype).itemsize if output_dtype is not None else 8))
    # Wide structured/string records use typesize=1 in C-Blosc2. The artifact
    # callback needs a complete logical item stride, not that byte-wise stride.
    if output_width > BLOSC_MAX_TYPESIZE:
        return False
    if int(np.prod(first.chunks)) * output_width > 32 * 1024**2:
        return False
    block_bytes = 0
    for source in inputs.values():
        if allow_numpy and type(source) is np.ndarray:
            if (source.shape != first.shape or source.dtype.kind not in "biuf" or not source.dtype.isnative
                    or not source.flags.c_contiguous or not source.flags.aligned):
                return False
            continue
        if not isinstance(source, NDArray):
            return False
        value = source
        if source.shape != first.shape or source.chunks != first.chunks or source.blocks != first.blocks:
            return False
        # The descriptor ABI carries fixed-width string item sizes as well as
        # numeric types. Python admission must still prove lane independence or
        # preserve complete original groups before selecting this executor.
        if source.dtype.kind not in "biufSU" or not source.dtype.isnative:
            return False
        if value.array.sc.storage.urlpath != NULL or value.array.sc.storage.dparams.postfilter != NULL:
            return False
        if _reads_need_python(value.array.sc):  # the prefilter decodes inputs on C-Blosc2's threads
            return False
        if source.schunk.cparams.use_dict:
            return False
        block_bytes += int(np.prod(source.blocks)) * source.dtype.itemsize
    return block_bytes <= 32 * 1024**2
