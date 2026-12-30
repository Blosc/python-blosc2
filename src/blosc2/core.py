#######################################################################
# Copyright (c) 2019-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#######################################################################

# Avoid checking the name of type annotations at run time
from __future__ import annotations

import contextlib
import copy
import ctypes
import ctypes.util
import hashlib
import json
import math
import os
import pathlib
import pickle
import platform
import re
import shutil
import stat
import subprocess
import sys
import threading
import urllib.parse
import urllib.request
import uuid
from dataclasses import asdict, fields
from functools import cache, lru_cache
from typing import TYPE_CHECKING, ClassVar

import numpy as np

import blosc2
from blosc2 import blosc2_ext

if TYPE_CHECKING:
    from collections.abc import Callable

    import tensorflow
    import torch

_wasm_releasegil_state = False
_nthreads_lock = threading.Lock()


def _check_typesize(typesize):
    if not 1 <= typesize <= blosc2_ext.MAX_TYPESIZE:
        raise ValueError(f"typesize can only be in the 1-{blosc2_ext.MAX_TYPESIZE} range.")


def _check_clevel(clevel):
    if not 0 <= clevel <= 9:
        raise ValueError("clevel can only be in the 0-9 range.")


def _check_input_length(input_name, input_len, typesize, _ignore_multiple_size=False):
    if input_len > blosc2_ext.MAX_BUFFERSIZE:
        raise ValueError(f"{input_name} cannot be larger than {blosc2_ext.MAX_BUFFERSIZE} bytes")
    if not _ignore_multiple_size and input_len % typesize != 0:
        raise ValueError(f"len({input_name}) can only be a multiple of typesize ({typesize}).")


def _check_filter(filter):
    if filter not in blosc2.Filter:
        raise ValueError(f"filter can only be one of: {blosc2.Filter.keys()}")


def _check_codec(codec):
    if codec not in blosc2.Codec:
        raise ValueError(f"codec can only be one of: {codecs}, not '{codec}'")


def compress(
    src: object,
    typesize: int = 8,
    clevel: int = 1,
    filter: blosc2.Filter = blosc2.Filter.SHUFFLE,
    codec: blosc2.Codec = blosc2.Codec.ZSTD,
    _ignore_multiple_size: bool = False,
) -> str | bytes:
    """Compress the given source data with specified parameters.

    Parameters
    ----------
    src: bytes-like object
        The data to be compressed. It must support the buffer interface.
    typesize: int (optional) from 1 to 255
        The data type size. The default is 8, or `src.itemsize` if it exists.
    clevel: int (optional)
        The compression level from 0 (no compression) to 9
        (maximum compression).  The default is 9.
    filter: :class:`Filter` (optional)
        The filter to be activated. The
        default is :py:obj:`Filter.SHUFFLE <Filter>`.
    codec: :class:`Codec` (optional)
        The default is :py:obj:`Codec.ZSTD <Codec>`. With :py:obj:`Codec.BLIZZ <Codec>`,
        the default shuffle is omitted because Blizz chooses filters per block.
    _ignore_multiple_size : bool (optional)
        If True, ignores the requirement that the length of `src` must be a multiple of `typesize`.

    Returns
    -------
    out: str or bytes
        The compressed data in as a Python str or bytes object.

    Raises
    ------
    TypeError
        If :paramref:`src` doesn't support the buffer interface.
    ValueError
        If :paramref:`src` is too long.
        If :paramref:`typesize` is not within the allowed range.
        If :paramref:`clevel` is not within the allowed range.
        If :paramref:`codec` is not within the supported compressors.

    Notes
    -----
    The `cname` and `shuffle` parameters in python-blosc API have been replaced by :paramref:`codec` and
    :paramref:`filter` respectively.
    To set :paramref:`codec` and :paramref:`filter`, use the enumerations :class:`Codec` and :class:`Filter`
    instead of the python-blosc API variables like `blosc.SHUFFLE` for :paramref:`filter`
    or strings like "blosclz" for :paramref:`codec`.

    This function only can deal with data < 2 GB.  If you want to compress
    larger buffers, you should use the :class:`~blosc2.SChunk` class or, if you want to save
    large arrays/tensors, the :func:`~blosc2.pack_tensor` function can be handier.

    Examples
    --------
    >>> import array, sys
    >>> a = array.array('i', range(1000*1000))
    >>> a_bytesobj = a.tobytes()
    >>> c_bytesobj = blosc2.compress(a_bytesobj, typesize=4)
    >>> len(c_bytesobj) < len(a_bytesobj)
    True

    See also
    --------
    :func:`~blosc2.decompress`
    :func:`~blosc2.pack_tensor`
    :class:`~blosc2.SChunk`
    """
    len_src = len(src)
    if hasattr(src, "itemsize"):
        if typesize is None:
            typesize = src.itemsize
        len_src *= src.itemsize
    else:
        # Let's not guess the typesize for non NumPy objects
        if typesize is None:
            typesize = 1
    _check_clevel(clevel)
    _check_typesize(typesize)
    _check_filter(filter)
    _check_input_length("src", len_src, typesize, _ignore_multiple_size=_ignore_multiple_size)
    return blosc2_ext.compress(src, typesize, clevel, filter, codec)


def decompress(
    src: object, dst: object | bytearray = None, as_bytearray: bool = False
) -> str | bytes | bytearray | None:
    """Decompresses a bytes-like compressed object.

    Parameters
    ----------
    src: bytes-like object
        The data to be decompressed.  Must be a bytes-like object
        that supports the Python Buffer Protocol, like bytes, bytearray,
        memoryview, or
        `numpy.ndarray <https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html>`_.
    dst: NumPy object or bytearray
        The destination NumPy object or bytearray to fill,
        the length of which must be greater than 0.
        It must be writable and have enough capacity to hold
        the decompressed data.
        Default is None, meaning that a new `bytes` or `bytearray` object
        is created, filled and returned.
    as_bytearray: bool (optional)
        If True, then return type will be a bytearray object
        instead of a bytes object.

    Returns
    -------
    out: str or bytes or bytearray
        If :paramref:`dst` is `None`, the decompressed data will be returned as a Python str or bytes object.
        If as_bytearray is True, the return type will be a bytearray object.

        If :paramref:`dst` is not `None`, the function will return `None` because the result
        will already be stored in :paramref:`dst`.

    Raises
    ------
    BufferError
        Raised if :paramref:`dst` is read-only, like a `bytes` object or a read-only memoryview.
    RuntimeError
        Raised if the compressed data is corrupted or the output buffer is not large enough.
        Also raised if a `bytes` object could not be obtained.
    TypeError
        Raised if :paramref:`src` does not support the Buffer Protocol.
    ValueError
        Raised if the length of :paramref:`src` is smaller than the minimum required length.
        Also raised if `dst` is not `None` and its length is 0, or if it is a read-only NumPy array.

    Examples
    --------
    >>> import array, sys
    >>> a = array.array('i', range(1000*1000))
    >>> a_bytesobj = a.tobytes()
    >>> c_bytesobj = blosc2.compress(a_bytesobj, typesize=4)
    >>> a_bytesobj2 = blosc2.decompress(c_bytesobj)
    >>> a_bytesobj == a_bytesobj2
    True
    >>> b"" == blosc2.decompress(blosc2.compress(b""))
    True
    >>> b"1"*7 == blosc2.decompress(blosc2.compress(b"1"*7, typesize=1))
    True
    >>> type(blosc2.decompress(blosc2.compress(b"1"*7, typesize=1),
    ...                        as_bytearray=True)) is bytearray
    True
    >>> import numpy as np
    >>> arr = np.arange(10)
    >>> comp_arr = blosc2.compress(arr)
    >>> dest = np.empty(arr.shape, arr.dtype)
    >>> blosc2.decompress(comp_arr, dst=dest)
    >>> np.array_equal(arr, dest)
    True
    """
    return blosc2_ext.decompress(src, dst, as_bytearray)


def pack(
    obj: object,
    clevel: int = 9,
    filter: blosc2.Filter = blosc2.Filter.SHUFFLE,
    codec: blosc2.Codec = blosc2.Codec.BLOSCLZ,
) -> str | bytes:
    """Pack (compress) a Python object.

    Parameters
    ----------
    obj: object
        The Python object to be packed. It must have an `itemsize` attribute.
    clevel: int (optional)
        The compression level from 0 (no compression) to 9
        (maximum compression).  The default is 9.
    filter: :class:`Filter` (optional)
        The filter to be activated. The
        default is :py:obj:`Filter.SHUFFLE <Filter>`.
    codec: :class:`Codec` (optional)
        The compressor used internally in Blosc. The default is
        :py:obj:`Codec.BLOSCLZ <Codec>`.

    Returns
    -------
    out: str or bytes
        The packed object as a Python str or bytes object.

    Raises
    ------
    AttributeError
        If :paramref:`obj` does not have an `itemsize` attribute.
        If :paramref:`obj` does not have an `size` attribute.
    ValueError
        If the pickled object size is larger than the maximum allowed buffer size.
        If typesize is not within the allowed range.
        If :paramref:`clevel` is not within the allowed range.
        If :paramref:`codec` is not within the supported compressors.

    Notes
    -----
    The `cname` and `shuffle` parameters in python-blosc API have been replaced by :paramref:`codec` and
    :paramref:`filter` respectively.
    To set :paramref:`codec` and :paramref:`filter`, use the enumerations :class:`Codec` and :class:`Filter`
    instead of the python-blosc API variables such as `blosc.SHUFFLE` for :paramref:`filter`
    or strings like "blosclz" for :paramref:`codec`.

    Examples
    --------
    >>> import numpy as np
    >>> a = np.arange(1e6)
    >>> parray = blosc2.pack(a)
    >>> len(parray) < a.size * a.itemsize
    True
    """
    if not hasattr(obj, "itemsize"):
        raise AttributeError("The object must have an itemsize attribute.")
    if not hasattr(obj, "size"):
        raise AttributeError("The object must have an size attribute.")

    itemsize = obj.itemsize
    _check_clevel(clevel)
    _check_codec(codec)
    _check_typesize(itemsize)
    pickled_object = pickle.dumps(obj, pickle.HIGHEST_PROTOCOL)
    # The object to be compressed is pickled_object, and not obj
    len_src = len(pickled_object)
    _check_input_length("pickled object", len_src, itemsize, _ignore_multiple_size=True)
    return compress(
        pickled_object,
        typesize=itemsize,
        clevel=clevel,
        filter=filter,
        codec=codec,
        _ignore_multiple_size=True,
    )


def unpack(packed_object: str | bytes, **kwargs: dict) -> object:
    """Unpack (decompress) an object.

    Parameters
    ----------
    packed_object: str or bytes
        The packed object to be decompressed.
    kwargs: dict, optional
        Parameters that can be passed to the
        `pickle.loads API <https://docs.python.org/3/library/pickle.html#pickle.loads>`_

    Returns
    -------
    out: object
        The decompressed data in form of the original object.

    Raises
    ------
    TypeError
        If :paramref:`packed_object` is not of type bytes or string.

    Examples
    --------
    >>> import numpy as np
    >>> a = np.arange(1e6)
    >>> parray = blosc2.pack(a)
    >>> len(parray) < a.size * a.itemsize
    True
    >>> a2 = blosc2.unpack(parray)
    >>> np.array_equal(a, a2)
    True
    >>> a = np.array(['å', 'ç', 'ø'])
    >>> parray = blosc2.pack(a)
    >>> a2 = blosc2.unpack(parray)
    >>> np.array_equal(a, a2)
    True
    """
    pickled_object = decompress(packed_object)
    if kwargs:
        obj = pickle.loads(pickled_object, **kwargs)
    else:
        obj = pickle.loads(pickled_object)

    return obj


def pack_array(
    arr: np.ndarray,
    clevel: int = 9,
    filter: blosc2.Filter = blosc2.Filter.SHUFFLE,
    codec: blosc2.Codec = blosc2.Codec.BLOSCLZ,
) -> str | bytes:
    """Pack (compress) a NumPy array. It is equivalent to the pack function.

    Parameters
    ----------
    arr: np.ndarray
        The NumPy array to be packed.
    clevel: int (optional)
        The compression level from 0 (no compression) to 9
        (maximum compression).  The default is 9.
    filter: :class:`Filter` (optional)
        The filter to be applied during compression. The
        default is :py:obj:`Filter.SHUFFLE <Filter>`.
    codec: :class:`Codec` (optional)
        The codec to be used for compression. The default is
        :py:obj:`Codec.BLOSCLZ <Codec>`.

    Returns
    -------
    out: str or bytes
        The packed array in the form of a Python str or bytes object.

    Raises
    ------
    AttributeError
        If :paramref:`arr` does not have an `itemsize` attribute.
        If :paramref:`arr` does not have a `size` attribute.
    ValueError
        If typesize is not within the allowed range.
        If the pickled object size is larger than the maximum allowed buffer size.
        If :paramref:`clevel` is not within the allowed range.
        If :paramref:`codec` is not within the supported compressors.

    See also
    --------
    :func:`~blosc2.pack`

    Examples
    --------
    >>> import numpy as np
    >>> a = np.arange(1e6)
    >>> parray = blosc2.pack_array(a)
    >>> len(parray) < a.size*a.itemsize
    True
    """
    return pack(arr, clevel, filter, codec)


def unpack_array(packed_array: str | bytes, **kwargs: dict) -> np.ndarray:
    """Restore a packed NumPy array.

    Parameters
    ----------
    packed_array: str or bytes
        The packed array to be restored.
    kwargs: dict, optional
        Parameters that can be passed to the
        `pickle.loads API <https://docs.python.org/3/library/pickle.html#pickle.loads>`_

    Returns
    -------
    out: ndarray
        The decompressed data in form of a NumPy array.

    Raises
    ------
    TypeError
        If :paramref:`packed_array` is not of type bytes or string.

    Examples
    --------
    >>> import numpy as np
    >>> a = np.arange(1e6)
    >>> parray = blosc2.pack_array(a)
    >>> len(parray) < a.size*a.itemsize
    True
    >>> a2 = blosc2.unpack_array(parray)
    >>> np.array_equal(a, a2)
    True
    >>> a = np.array(['å', 'ç', 'ø'])
    >>> parray = blosc2.pack_array(a)
    >>> a2 = blosc2.unpack_array(parray)
    >>> np.array_equal(a, a2)
    True
    """
    pickled_array = decompress(packed_array)
    if kwargs:
        arr = pickle.loads(pickled_array, **kwargs)
        if all(isinstance(x, bytes) for x in arr.tolist()):
            arr = np.array([x.decode("utf-8") for x in arr.tolist()])
    else:
        arr = pickle.loads(pickled_array)

    return arr


def pack_array2(arr: np.ndarray, chunksize: int | None = None, **kwargs: dict) -> bytes | int:
    """Pack (compress) a NumPy array. This method is faster and does not have a 2 GB limitation.

    Parameters
    ----------
    arr: np.ndarray
        The NumPy array to be packed.

    chunksize: int
        The size (in bytes) for the chunks during compression. If not provided,
        it is computed automatically.

    kwargs: dict, optional
        These are the same as the kwargs in :func:`SChunk.__init__ <blosc2.schunk.SChunk.__init__>`.

    Returns
    -------
    out: bytes | int
        The serialized version (cframe) of the array.
        If urlpath is provided, the number of bytes in file is returned instead.

    Examples
    --------
    >>> import numpy as np
    >>> a = np.arange(1e6)
    >>> cframe = blosc2.pack_array2(a)
    >>> len(cframe) < a.size * a.itemsize
    True

    See also
    --------
    :func:`~blosc2.unpack_array2`
    :func:`~blosc2.save_array`
    :func:`~blosc2.pack_tensor`
    :func:`~blosc2.save_tensor`
    """
    # May we raise a DeprecationWarning here in the future?
    return pack_tensor(arr, chunksize, **kwargs)


def unpack_array2(cframe: bytes) -> np.ndarray:
    """Unpack (decompress) a packed NumPy array from a cframe.

    Parameters
    ----------
    cframe: bytes
        The packed array to be restored.

    Returns
    -------
    out: np.ndarray
        The unpacked NumPy array.

    Raises
    ------
    TypeError
        If :paramref:`cframe` is not of type bytes, or not a cframe.
    RunTimeError
        If an error occurs during decompression.

    Examples
    --------
    >>> import numpy as np
    >>> a = np.arange(1e6)
    >>> cframe = blosc2.pack_array2(a)
    >>> len(cframe) < a.size*a.itemsize
    True
    >>> a2 = blosc2.unpack_array2(cframe)
    >>> np.array_equal(a, a2)
    True

    See also
    --------
    :func:`~blosc2.pack_array2`
    :func:`~blosc2.pack_tensor`
    :func:`~blosc2.save_array`
    :func:`~blosc2.save_tensor`
    """
    # May we raise a DeprecationWarning here in the future?
    return unpack_tensor(cframe)


def save_array(arr: np.ndarray, urlpath: str, chunksize: int | None = None, **kwargs: dict) -> int:
    """Save a serialized NumPy array to a specified file path.

    Parameters
    ----------
    arr: np.ndarray
        The NumPy array to be saved.

    urlpath: str
        The path for the file where the array will be saved.  An fsspec URL
        (``s3://``, ``gs://``, ``memory://``...) writes the whole container in one
        shot; it needs the ``fsspec`` extra and the protocol driver installed.

    chunksize: int
        The size (in bytes) for the chunks during compression. If not provided,
        it is computed automatically.

    kwargs: dict, optional
        These are the same as the kwargs in :func:`SChunk.__init__ <blosc2.schunk.SChunk.__init__>`.

    Returns
    -------
    out: int
        The number of bytes of the saved array.

    Examples
    --------
    >>> import numpy as np
    >>> a = np.arange(1e6)
    >>> serial_size = blosc2.save_array(a, "test.bl2", mode="w")
    >>> serial_size < a.size * a.itemsize
    True

    See also
    --------
    :func:`~blosc2.load_array`
    :func:`~blosc2.pack_array2`
    :func:`~blosc2.save_tensor`
    :func:`~blosc2.open`
    """
    # May we raise a DeprecationWarning here in the future?
    return pack_tensor(arr, chunksize=chunksize, urlpath=urlpath, **kwargs)


def load_array(
    urlpath: str, dparams: dict | None = None, *, storage_options: dict | None = None
) -> np.ndarray:
    """Load a serialized NumPy array from a file.

    Parameters
    ----------
    urlpath: str
        The path to the file containing the serialized array.
    dparams: dict, optional
        A dictionary with the decompression parameters, which can
        be used in the :func:`~blosc2.decompress2` function.
    storage_options: dict, optional
        Parameters passed to the underlying ``fsspec`` filesystem when opening
        an fsspec URL.

    Returns
    -------
    out: np.ndarray
        The deserialized NumPy array.

    Raises
    ------
    TypeError
        If :paramref:`urlpath` is not in cframe format
    RunTimeError
        If any other error is detected.

    Examples
    --------
    >>> import numpy as np
    >>> a = np.arange(1e6)
    >>> serial_size = blosc2.save_array(a, "test.bl2", mode="w")
    >>> serial_size < a.size * a.itemsize
    True
    >>> a2 = blosc2.load_array("test.bl2")
    >>> np.array_equal(a, a2)
    True

    See also
    --------
    :func:`~blosc2.save_array`
    :func:`~blosc2.load_tensor`
    :func:`~blosc2.pack_array2`
    :func:`~blosc2.pack_tensor`
    """
    # May we raise a DeprecationWarning here in the future?
    return load_tensor(urlpath, dparams=dparams, storage_options=storage_options)


def normalize_urlpath(urlpath: object) -> object:
    """Turn a `file://` URL into the native path it names, leaving anything else alone.

    Local URLs are kept off the fsspec branch so they can use mmap and every
    container format, which only works if the scheme is stripped first.  A
    `::` container path (e.g. ``file:///x.h5::/d0/a2``) rides along: only the
    part before it names the file, and Windows path conversion rejects `::`.
    """
    if isinstance(urlpath, str) and urlpath.startswith("file://"):
        base, sep, suffix = urlpath.partition("::")
        parsed = urllib.parse.urlparse(base)
        netloc = "" if parsed.netloc.lower() in ("", "localhost") else parsed.netloc
        if re.fullmatch("[A-Za-z]:", netloc):
            if os.name != "nt":
                raise ValueError(
                    f"{urlpath} names the host {netloc!r}; only Windows can reach one, as a drive"
                )
            # A Windows drive lands in netloc for the two-slash form, `file://C:/x`
            prefix = netloc
        elif not netloc:
            prefix = ""
        elif os.name == "nt":
            # A real authority is a UNC host, which keeps its two slashes
            prefix = "//" + netloc
        else:
            raise ValueError(
                f"{urlpath} names the host {netloc!r}; only Windows can reach one, as a UNC path"
            )
        return urllib.request.url2pathname(prefix + parsed.path) + sep + suffix
    return urlpath


def is_fsspec_url(urlpath: object) -> bool:
    """Whether *urlpath* should be routed through fsspec.

    Any URL with a scheme qualifies, except `file://`, which the local path
    handles better -- with mmap and every container format.  Chained URLs such as
    `zip://x.b2nd::s3://bucket/a.zip` qualify too, as fsspec resolves them.

    `http(s)://` included: a frame behind a plain web server is a frame like any
    other, and fsspec reads it in ranges wherever the server answers them.  A
    Caterva2 server is not reached this way -- its datasets are named by root
    and path rather than by URL, so :ref:`C2Array` is entered through
    :ref:`URLPath`, which `open` dispatches on before it ever gets here.
    """
    return isinstance(urlpath, str) and "://" in urlpath and not urlpath.startswith("file://")


def split_h5_url(url: str) -> tuple[str, str | None]:
    """Split an HDF5 URL on '.h5/' or '.hdf5/' if followed by a dataset subpath."""
    parsed = urllib.parse.urlsplit(url)
    # Include the authority for fsspec URLs such as memory://data.h5/group/a.
    path = f"{parsed.netloc}{parsed.path}" if parsed.netloc else parsed.path
    lower = path.lower()
    for ext in (".h5/", ".hdf5/"):
        idx = lower.find(ext)
        if idx != -1:
            base_len = idx + len(ext) - 1
            base = urllib.parse.urlunsplit(parsed._replace(path=path[len(parsed.netloc) : base_len]))
            rest = path[base_len + 1 :].strip("/")
            if rest:
                return base, rest
    return url, None


def find_url_separator(url: str) -> int:
    """Find the first ``::`` outside a bracketed IPv6 URL host, or return -1."""
    parsed = urllib.parse.urlsplit(url)
    index = url.find("::")
    if parsed.netloc and parsed.hostname and ":" in parsed.hostname:
        start = url.find("//") + 2 + parsed.netloc.rfind("[")
        end = url.find("]", start) + 1
        if start <= index < end:
            index = url.find("::", end)
    return index


def fsspec_filesystem(urlpath: str, storage_options: dict | None = None):
    """Resolve a filesystem without fsspec mistaking an IPv6 host for a chain."""
    fsspec = _import_fsspec(urlpath)
    parsed = urllib.parse.urlsplit(urlpath)
    if (
        parsed.scheme in {"http", "https"}
        and parsed.hostname
        and ":" in parsed.hostname
        and find_url_separator(urlpath) == -1
    ):
        # fsspec.url_to_fs currently splits on every ::, even inside [::1].
        # A direct HTTP filesystem preserves the complete URL as its path.
        options = dict(storage_options or {})
        protocol_options = dict(options.pop(parsed.scheme, {}))
        protocol_options.update(options)
        fs = fsspec.filesystem(parsed.scheme, **protocol_options)
        return fs, fs._strip_protocol(urlpath)
    return fsspec.core.url_to_fs(urlpath, **(storage_options or {}))


def _parse_b2z_url(urlpath, dataset):
    if find_url_separator(urlpath) != -1:
        return None  # A remaining separator belongs to an fsspec protocol chain.
    parsed = urllib.parse.urlsplit(urlpath)
    path_str = f"{parsed.netloc}/{parsed.path}" if parsed.netloc else parsed.path
    parts = path_str.split("/")
    for index, part in enumerate(parts):
        if part.endswith(".b2z"):
            subpath = "/".join(parts[index + 1 :]).strip("/")
            if subpath:
                if dataset is not None:
                    raise ValueError("Cannot specify dataset in both URL path and dataset parameter")
                base_path = parsed.path[: -len("/".join(parts[index + 1 :]))].rstrip("/")
                urlpath = urllib.parse.urlunsplit(parsed._replace(path=base_path))
                dataset = subpath
            return urlpath, dataset, "b2z"
    return None


def resolve_dataset_path(dataset, path):
    """Resolve the public path alias without changing persisted dataset names.

    None means unspecified. Empty strings and slash-only strings select the
    root; retain them until URL parsing so duplicate URL selectors still fail.
    """
    if dataset is not None and not isinstance(dataset, str):
        raise TypeError("dataset must be a string or None")
    if path is None:
        return dataset
    if not isinstance(path, str):
        raise TypeError("path must be a string or None")
    if dataset is not None:
        if dataset.strip("/") != path.strip("/"):
            raise ValueError("Conflicting dataset and path parameters")
        return dataset
    return path


def parse_container_url(
    urlpath: object,
    dataset: str | None = None,
) -> tuple[object, str | None, str | None]:
    """Parse container URL and dataset specification.

    Handles '::' container separator, '/subpath' for HDF5, and explicit 'dataset'.

    Returns (normalized_urlpath, normalized_dataset, source_format_hint).
    """
    if not isinstance(urlpath, str):
        return urlpath, dataset, None

    separator = find_url_separator(urlpath)
    if separator != -1:
        parts = (urlpath[:separator], urlpath[separator + 2 :])
        if "://" not in parts[1]:
            if dataset is not None:
                raise ValueError("Cannot specify dataset in both URL path and dataset parameter")
            urlpath = parts[0].rstrip("/")
            raw_dataset = parts[1].strip("/")
            dataset = raw_dataset if raw_dataset else None

    if b2z := _parse_b2z_url(urlpath, dataset):
        return b2z
    h5_base, h5_dataset = split_h5_url(urlpath)
    if h5_dataset is not None:
        if dataset is not None:
            raise ValueError("Cannot specify dataset in both URL path and dataset parameter")
        return h5_base, h5_dataset, "hdf5"

    if dataset is not None:
        dataset = dataset.strip("/")
        if not dataset:
            dataset = None

    parsed = urllib.parse.urlsplit(urlpath)
    path_str = f"{parsed.netloc}/{parsed.path}" if parsed.netloc else parsed.path
    parts = path_str.split("/")
    if any(part.lower().endswith((".h5", ".hdf5")) for part in parts):
        return urlpath, dataset, "hdf5"
    if any(part.endswith(".zarr") for part in parts):
        return urlpath, dataset, "zarr"
    if parsed.path.lower().endswith(".parquet"):
        return urlpath, dataset, "parquet"

    return urlpath, dataset, None


def _import_fsspec(urlpath: str):
    """Import fsspec with an actionable error when the extra is not installed."""
    try:
        import fsspec
    except ImportError:
        raise ImportError(
            f'Reading or writing {urlpath} requires fsspec: pip install "blosc2[fsspec]"'
        ) from None
    # Missing protocol backends (s3fs, gcsfs...) are fsspec's error to raise.
    return fsspec


def fsspec_open(urlpath: str, mode: str, storage_options: dict | None = None):
    """`fsspec.open()`, but complaining properly when fsspec is missing."""
    parsed = urllib.parse.urlsplit(urlpath)
    if parsed.scheme in {"http", "https"} and parsed.hostname and ":" in parsed.hostname:
        fs, path = fsspec_filesystem(urlpath, storage_options)
        from fsspec.core import OpenFile

        return OpenFile(fs, path, mode)
    return _import_fsspec(urlpath).open(urlpath, mode, **(storage_options or {}))


def cache_path_component(value: str) -> str:
    """Encode a bounded, portable cache path component without losing its identity."""
    name = urllib.parse.quote(value, safe="-_.")
    reserved = {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
    if not name or name in {".", ".."} or name.split(".")[0].upper() in reserved:
        name = "_" + name
    name = name.rstrip(".") or "_"
    if len(name) > 100:
        name = name[:80] + "--" + hashlib.sha256(value.encode()).hexdigest()[:12]
    return name


def cache_directory_name(urlpath: str, identity: bytes) -> str:
    """A recognizable source basename and a 48-bit cache identity."""
    if pathlib.PureWindowsPath(urlpath).drive and not is_fsspec_url(urlpath):
        name = pathlib.PureWindowsPath(urlpath).name
    else:
        parsed = urllib.parse.urlsplit(urlpath)
        name = pathlib.PurePosixPath(parsed.path.rstrip("/")).name or parsed.hostname or "remote"
    name = cache_path_component(urllib.parse.unquote(name))
    return name + "--" + hashlib.sha256(identity).hexdigest()[:12]


def fsspec_cache_path(
    urlpath: str,
    cache_storage: str | pathlib.Path,
    suffix: str = "",
    *,
    dataset: str | None = None,
    storage_options: dict | None = None,
    create_parent: bool = True,
) -> str:
    """Readable source directory and optional dataset path, creating parent directories."""
    identity = urlpath
    fingerprint = storage_options_fingerprint(storage_options)
    if fingerprint:
        identity += "::" + fingerprint
    directory = pathlib.Path(cache_storage) / cache_directory_name(urlpath, identity.encode())
    if suffix:
        parsed = urllib.parse.urlsplit(urlpath)
        name = pathlib.PurePosixPath(parsed.path.rstrip("/")).name or parsed.hostname or "remote"
        parts = dataset.strip("/").split("/") if dataset else [urllib.parse.unquote(name)]
        parts = [cache_path_component(part) for part in parts]
        if dataset or not parts[-1].endswith(suffix):
            parts[-1] += suffix
        path = directory.joinpath(*parts)
    else:
        path = directory
    if create_parent:
        path.parent.mkdir(parents=True, exist_ok=True)
    return str(path)


def storage_options_fingerprint(storage_options: dict | None) -> str:
    """A stable, non-reversible fingerprint of fsspec access configuration.

    Two endpoints or accounts can serve different data from the same URL, so a
    cache identity must include the backend options.  Hashing keeps credentials
    out of cache paths and persisted manifests.
    """
    if not storage_options:
        return ""
    payload = json.dumps(storage_options, sort_keys=True, default=repr).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@cache
def _basename_cache_mapper(suffix=""):
    """Keep a localized file's recognizable, dispatchable basename."""
    from fsspec.implementations.cache_mapper import AbstractCacheMapper

    class BasenameCacheMapper(AbstractCacheMapper):
        def __call__(self, path: str) -> str:
            name = cache_path_component(urllib.parse.unquote(pathlib.PurePosixPath(path).name))
            return name if not suffix or name.endswith(suffix) else name + suffix

    return BasenameCacheMapper()


def localize_fsspec_url(
    urlpath: str, cache_storage: str | pathlib.Path, storage_options: dict | None = None, *, suffix: str = ""
) -> str:
    """Materialize the container at *urlpath* under *cache_storage*, return its local path.

    Single-file containers go through fsspec's ``filecache``, which downloads
    once and afterwards pays one HEAD per open to check staleness.  Directory
    containers (``.b2d`` stores, sparse frames) have no such layer in fsspec, so
    the whole prefix is fetched and re-fetched whenever the remote listing stops
    matching the manifest written at download time.
    """
    fsspec = _import_fsspec(urlpath)
    from fsspec.utils import tokenize

    cache_storage = str(cache_storage)
    fs, path = fsspec_filesystem(urlpath, storage_options)

    if not fs.isdir(path):
        # check_files is off by default in fsspec, which would happily serve a
        # cached copy of an array that changed remotely -- the worst failure mode
        # this feature has, and worth one HEAD per open to avoid.
        opts = {
            "cache_storage": fsspec_cache_path(
                urlpath, cache_storage, suffix=suffix, storage_options=storage_options
            ),
            "check_files": True,
            "cache_mapper": _basename_cache_mapper(suffix),
        }
        with fsspec.filesystem("filecache", fs=fs, **opts).open(path, "rb") as f:
            return f.name

    # Native stores identify directory containers by their .b2d suffix too.
    suffix = ".b2d" if path.rstrip("/").endswith(".b2d") else ""
    localdir = fsspec_cache_path(urlpath, cache_storage, suffix=suffix)
    manifest = pathlib.Path(localdir + ".json")
    # tokenize(info) is what fs.ukey() hashes, so this asks each backend what
    # identifies a file rather than guessing which fields it exposes -- size and
    # mtime miss a same-size rewrite, and memory:// has no mtime at all
    listing = json.dumps(
        {name: tokenize(entry) for name, entry in sorted(fs.find(path, detail=True).items())}
    )
    if not manifest.exists() or manifest.read_text() != listing:
        shutil.rmtree(localdir, ignore_errors=True)
        fs.get(path.rstrip("/") + "/", localdir, recursive=True)
        manifest.write_text(listing)
    return localdir


def pack_tensor(
    tensor: tensorflow.Tensor | torch.Tensor | np.ndarray, chunksize: int | None = None, **kwargs: dict
) -> bytes | int:
    """Pack (compress) a TensorFlow or PyTorch tensor or a NumPy array.

    Parameters
    ----------
    tensor: tensorflow.Tensor, torch.Tensor, or np.ndarray.
        The tensor or array to be packed.

    chunksize: int, optional
        The size (in bytes) for the chunks during compression. If not provided,
        it is computed automatically.

    kwargs: dict, optional
        These are the same as the kwargs in :func:`SChunk.__init__ <blosc2.schunk.SChunk.__init__>`.

    Returns
    -------
    out: bytes | int
        The serialized version (cframe) of the array.
        If urlpath is provided, the number of bytes in file is returned instead.

    Notes
    -----
    In case you pass a TensorFlow/PyTorch tensor, the tensor will be converted to a NumPy array
    before being packed. The tensor will be restored to its original form when unpacked.

    Examples
    --------
    >>> import numpy as np
    >>> th = np.arange(1e6, dtype=np.float32)
    >>> cframe = blosc2.pack_tensor(th)
    >>> if not os.getenv("BTUNE_TRADEOFF"):
    ...     assert len(cframe) < th.size * th.itemsize
    ...

    See also
    --------
    :func:`~blosc2.unpack_tensor`
    :func:`~blosc2.save_tensor`
    """
    arr = np.asarray(tensor)

    # Object stores cannot be written incrementally, so build the whole cframe in
    # memory and PUT it in one go.
    remote_urlpath = kwargs.get("urlpath") if is_fsspec_url(kwargs.get("urlpath")) else None
    storage_options = kwargs.pop("storage_options", None)
    if remote_urlpath is not None:
        del kwargs["urlpath"]
        # A remote write always replaces, but reading mode still forbids one
        blosc2_ext.check_access_mode(remote_urlpath, kwargs.pop("mode", "a"))
    elif storage_options is not None:
        raise ValueError("storage_options is only supported for fsspec URLs")

    schunk = blosc2.SChunk(chunksize=chunksize, data=arr, **kwargs)

    # Guess the kind of tensor / array
    repr_tensor = repr(tensor)
    if "tensor" in repr_tensor:
        kind = "torch"
    elif "Tensor" in repr_tensor:
        kind = "tensorflow"
    elif "array" in repr_tensor:
        kind = "numpy"
    else:
        raise TypeError(f"Unrecognized tensor/array: {tensor!r}")

    # dtype encoding requires some care
    dtype = arr.dtype.descr if arr.dtype.kind == "V" else arr.dtype.str

    schunk.vlmeta["__pack_tensor__"] = (kind, arr.shape, dtype)

    if remote_urlpath is not None:
        cframe = schunk.to_cframe()
        with fsspec_open(remote_urlpath, "wb", storage_options=storage_options) as f:
            f.write(cframe)
        return len(cframe)

    if schunk.urlpath is None:
        return schunk.to_cframe()
    else:
        return os.stat(schunk.urlpath).st_size


def _unpack_tensor(schunk):
    kind, shape, dtype = schunk.vlmeta["__pack_tensor__"]
    # np.dtype() renames the empty-named padding fields in a descr ('' -> 'f2'),
    # turning padding into a phantom column; descr_to_dtype restores them as padding.
    out = np.empty(shape, dtype=np.lib.format.descr_to_dtype(dtype))
    schunk.get_slice(out=out)

    if kind == "torch":
        import torch

        th = torch.from_numpy(out)
    elif kind == "tensorflow":
        import tensorflow as tf

        th = tf.constant(out)
    elif kind == "numpy":
        th = out
    else:
        raise TypeError(f"Unrecognized tensor kind: {kind}")
    return th


def unpack_tensor(cframe: bytes) -> tensorflow.Tensor | torch.Tensor | np.ndarray:
    """Unpack (decompress) a packed TensorFlow or PyTorch tensor or a NumPy
    array from a cframe.

    Parameters
    ----------
    cframe: bytes
        The packed tensor to be restored.

    Returns
    -------
    out: tensorflow.Tensor, torch.Tensor, or np.ndarray
        The unpacked TensorFlow or PyTorch tensor or NumPy array.

    Raises
    ------
    TypeError
        If :paramref:`cframe` is not of type bytes, or not a cframe.
    RunTimeError
        If an error occurs during decompression.

    Examples
    --------
    >>> import os
    >>> import numpy as np
    >>> th = np.arange(1e3, dtype=np.float32)
    >>> cframe = blosc2.pack_tensor(th)
    >>> if not os.getenv("BTUNE_TRADEOFF"):
    ...     assert len(cframe) < th.size * th.itemsize
    ...
    >>> th2 = blosc2.unpack_tensor(cframe)
    >>> a = np.asarray(th)
    >>> a2 = np.asarray(th2)
    >>> np.array_equal(a, a2)
    True

    See also
    --------
    :func:`~blosc2.pack_tensor`
    :func:`~blosc2.save_tensor`
    """
    schunk = blosc2.schunk_from_cframe(cframe, False)
    return _unpack_tensor(schunk)


def save_tensor(
    tensor: tensorflow.Tensor | torch.Tensor | np.ndarray,
    urlpath: str,
    chunksize: int | None = None,
    **kwargs: dict,
) -> int:
    """Save a serialized PyTorch or TensorFlow tensor or NumPy array to
    a specified file path.

    Parameters
    ----------
    tensor: tensorflow.Tensor, torch.Tensor, or np.ndarray
        The tensor or array to be saved.

    urlpath: str
        The file path where the tensor or array will be saved.  An fsspec URL
        (``s3://``, ``gs://``, ``memory://``...) writes the whole container in one
        shot; it needs the ``fsspec`` extra and the protocol driver installed.

    chunksize: int
        The size (in bytes) for the chunks during compression. If not provided,
        it is computed automatically.

    kwargs: dict, optional
        These are the same as the kwargs in :func:`SChunk.__init__ <blosc2.schunk.SChunk.__init__>`.

    Returns
    -------
    out: int
        The number of bytes of the saved tensor or array.

    Examples
    --------
    >>> import numpy as np
    >>> th = np.arange(1e6, dtype=np.float32)
    >>> serial_size = blosc2.save_tensor(th, "test.bl2", mode="w")
    >>> if not os.getenv("BTUNE_TRADEOFF"):
    ...     assert serial_size < th.size * th.itemsize
    ...

    See also
    --------
    :func:`~blosc2.load_tensor`
    :func:`~blosc2.pack_tensor`
    :func:`~blosc2.open`
    """
    return pack_tensor(tensor, chunksize=chunksize, urlpath=urlpath, **kwargs)


def load_tensor(
    urlpath: str, dparams: dict | None = None, *, storage_options: dict | None = None
) -> tensorflow.Tensor | torch.Tensor | np.ndarray:
    """Load a serialized PyTorch or TensorFlow  tensor or NumPy array from a file.

    Parameters
    ----------
    urlpath: str
        The path to the file where the tensor or array is stored.

    dparams: dict, optional
        A dictionary with the decompression parameters, which are the same as those
        used in the :func:`~blosc2.decompress2` function.

    storage_options: dict, optional
        Parameters passed to the underlying ``fsspec`` filesystem when opening
        an fsspec URL.

    Returns
    -------
    out: tensor or ndarray
        The unpacked PyTorch or TensorFlow tensor or NumPy array.

    Raises
    ------
    TypeError
        If :paramref:`urlpath` is not in cframe format
    RunTimeError
        If some other problem is detected.

    Examples
    --------
    >>> import numpy as np
    >>> th = np.arange(1e6, dtype=np.float32)
    >>> size = blosc2.save_tensor(th, "test.bl2", mode="w")
    >>> if not os.getenv("BTUNE_TRADEOFF"):
    ...     assert size < th.size * th.itemsize
    ...
    >>> th2 = blosc2.load_tensor("test.bl2")
    >>> np.array_equal(th, th2)
    True

    See also
    --------
    :func:`~blosc2.save_tensor`
    :func:`~blosc2.pack_tensor`
    """
    schunk = blosc2.open(urlpath, mode="r", lazy=False, dparams=dparams, storage_options=storage_options)
    return _unpack_tensor(schunk)


def set_compressor(codec: blosc2.Codec) -> int:
    """Set the compressor to be used. If this function is not
    called, then :py:obj:`blosc2.Codec.BLOSCLZ <Codec>` will be used by default.

    Parameters
    ----------
    codec: :class:`Codec`
        The compressor to be used.

    Returns
    -------
    out: int
        The code for the compressor (>=0).

    Raises
    ------
    ValueError
        If the compressor is not recognized or is not supported.

    Notes
    -----
    The `compname` parameter in python-blosc API has been replaced by :paramref:`codec` , using `compname`
    as parameter or a string as a :paramref:`codec` value will not work.

    See also
    --------
    :func:`~blosc2.get_compressor`
    :func:`~blosc2.compressor_list`
    """
    return blosc2_ext.set_compressor(codec)


def free_resources() -> None:
    """Free any temporary memory and thread resources.

    Returns
    -------
    out: None

    Notes
    -----
    Blosc maintain a pool of threads waiting for work as well as some
    temporary space.  You can use this function to release these
    resources when you are not going to use Blosc for a long time.

    Examples
    --------
    >>> blosc2.free_resources()
    """
    blosc2_ext.free_resources()


def set_nthreads(nthreads: int) -> int:
    """Set the number of threads to be used during Blosc operations.

    Parameters
    ----------
    nthreads: int
        The number of threads to be used during Blosc operations.

    Returns
    -------
    out: int
        The previous number of threads used.

    Raises
    ------
    ValueError
        If :paramref:`nthreads` is larger than the maximum number of threads Blosc can use.
        If :paramref:`nthreads` is not a positive integer.

    Notes
    -----
    The number of threads can also be set via the ``BLOSC_NTHREADS`` environment
    variable (e.g., ``export BLOSC_NTHREADS=1``), which :attr:`~blosc2.nthreads`
    then starts from. While it is set, C-Blosc2 uses it for every compression and
    decompression, over this function and the ``nthreads`` of :class:`CParams` and
    :class:`DParams`. C-Blosc2 schedules built-in expressions.
    NumExpr thread settings do not affect Blosc2.

    The maximum number of threads for Blosc is :math:`2^{31} - 1`. In some
    cases, Blosc gets better results if you set the number of threads
    to a value slightly below your number of cores
    (via :func:`~blosc2.detect_number_of_cores`).

    Examples
    --------
    Set the number of threads to 2 and then to 1:

    >>> oldn = blosc2.set_nthreads(2)
    >>> blosc2.set_nthreads(1)
    2
    >>> _ = blosc2.set_nthreads(oldn)

    See also
    --------
    :attr:`~blosc2.nthreads`
    """
    if blosc2.IS_WASM:
        # Keep API validation semantics while forcing single-thread execution.
        if nthreads > 2**31 - 1:
            raise ValueError("nthreads must be less or equal than 2^31 - 1.")
        if nthreads < 1:
            raise ValueError("nthreads must be a positive integer.")
        nthreads = 1

    with _nthreads_lock:
        rc = blosc2_ext.set_nthreads(nthreads)
        blosc2.nthreads = nthreads
    return rc


def set_prefetch(nthreads: int, max_ahead: int = 0, piece_size: int = 0) -> int:
    """Read ahead when slicing arrays and super-chunks stored as contiguous frames on disk.

    A slice of an on-disk array reads the blocks it needs one after the other, each read at most as large
    as the kernel's read-ahead window. On a network file system every one of those reads is a round trip,
    so a cold slice can wait for hundreds of them in a row. With read-ahead, the chunks a slice needs (and
    that are not in the page cache yet) are read by :paramref:`nthreads` background threads in pieces of
    at most :paramref:`piece_size` bytes, in the order the slice decompresses them and at most
    :paramref:`max_ahead` bytes ahead of it, and each chunk is decompressed as soon as it is in. Of a
    chunk that a slice (``a[...]``, :meth:`NDArray.slice`) covers only in part, only the blocks it needs
    are read (after the chunk's header). The data goes to the page cache, so ``mmap_mode="r"`` stays
    zero-copy, and cached pages are not read again.

    It applies to :class:`NDArray` slices (``a[...]``, :meth:`NDArray.slice`), orthogonal selections
    (``a[[1, 5, 9], ...]``, :meth:`NDArray.get_oselection_numpy`) and :class:`SChunk` slices
    (``schunk[a:b]``, :meth:`SChunk.get_slice`).

    Which settings to use: reads that are not cached get faster on any storage, most on high-latency
    ones. The threads mostly wait for the storage, but the kernel spends CPU on every byte they read, and
    more per byte the more threads read one file at once.

    * 4 threads with the default piece size give most of the speed, on network file systems (NFS,
      SMB, ...) and on local disks; more threads help a little more on network storage and cost more
      CPU.
    * On local disks, fewer threads (1-2) or larger pieces (4-8 MiB) cost less CPU, for some of the
      speed (how much depends on the disk).
    * Keep 4 also with many reader processes or threads: in tests on NFS with 24 to 96 reader
      processes on 64 hardware threads, 4 threads were the fastest setting or within 10% of it. Only
      when the readers keep all cores busy can fewer threads, or none, be faster.

    How many threads run: each slice being read gets up to :paramref:`nthreads` read-ahead threads, and
    slices that threads of the process read at the same time get theirs each. So a process runs up to
    :paramref:`nthreads` times the number of slices it reads at once, at most 256 in all: a program that
    reads with one thread has :paramref:`nthreads` of them, one that reads with 8 threads at once (each
    with its own handle) up to 8 x :paramref:`nthreads`, and 8 processes with one reader each have
    :paramref:`nthreads` each. Decompression threads (``nthreads`` in ``dparams``, ``blosc2.nthreads``)
    are separate and do not count: they decompress a chunk while the read-ahead threads fetch the next
    ones, so readers can keep one decompression thread each and still read ahead.

    Parameters
    ----------
    nthreads: int
        Number of read-ahead threads (at most 256); 0 turns read-ahead off (the default).
    max_ahead: int
        Most bytes read ahead of the chunk being decompressed; 0 for the default (64 MiB).
    piece_size: int
        Largest read handed to one thread, in bytes; 0 for the default (1 MiB), else at least 64 KiB.
        Each thread keeps a buffer as large as the largest piece it has read.

    Returns
    -------
    out: int
        The previous number of read-ahead threads.

    Notes
    -----
    The setting and the threads are per process; a process created with ``fork()`` starts its own threads
    on first use. Read-ahead threads are started as needed and keep running, each with its buffer. The
    ``BLOSC_PREFETCH`` environment variable, set to a number of threads, turns read-ahead on when blosc2 is
    imported. It works with the default and the memory-mapped file I/O on POSIX systems (Linux, macOS); on
    Windows it has no effect. Skipping cached pages asks the kernel (``cachestat()`` on
    Linux >= 6.5, else ``mincore()``), which on Linux answers only for files the process owns or may write
    to (before 6.5: only files it owns); other files are read again even if cached, which is correct but
    costs a copy.

    Examples
    --------
    >>> old = blosc2.set_prefetch(4)  # network storage: 4 threads, 1 MiB pieces, up to 64 MiB ahead
    >>> _ = blosc2.set_prefetch(2, piece_size=8 << 20)  # less CPU: 2 threads, 8 MiB pieces
    >>> _ = blosc2.set_prefetch(old)
    """
    return blosc2_ext.set_prefetch(nthreads, max_ahead, piece_size)


def compressor_list(plugins: bool = False) -> list:
    """
    Returns a list of compressors (codecs) available in the C library.

    Parameters
    ----------
    plugins: bool
        Whether to include plugins or not.

    Returns
    -------
    out: list
        The list of codec names.

    See also
    --------
    :func:`~blosc2.get_compressor`
    :func:`~blosc2.set_compressor`

    """
    # Older extensions do not expose the native compressor list.
    builtin = getattr(blosc2_ext, "BUILTIN_CODECS", ("BLOSCLZ", "LZ4", "LZ4HC", "ZLIB", "ZSTD"))
    return [
        key
        for key in blosc2.Codec
        if key.name in builtin
        or (plugins and blosc2.DEFINED_CODECS_STOP < key.value <= blosc2.GLOBAL_REGISTERED_CODECS_STOP)
    ]


def set_blocksize(blocksize: int = 0) -> None:
    """
    Force the use of a specific blocksize.

    Parameters
    ----------
    blocksize: int
        The blocksize to use. If 0, an automatic blocksize will be used (the default).

    Returns
    -------
    out: None

    Notes
    -----
    This is a low-level function and is recommended for expert users only.

    Examples
    --------
    >>> blosc2.set_blocksize(512)
    >>> blosc2.set_blocksize(0)
    """
    blosc2_ext.set_blocksize(blocksize)


def clib_info(codec: blosc2.Codec) -> tuple:
    """Return information about the compression libraries in the C library.

    Parameters
    ----------
    codec: :class:`Codec`
        The compressor.

    Returns
    -------
    out: tuple
        The associated library name and version.

    Notes
    -----
    The `cname` parameter in python-blosc API has been replaced by :paramref:`codec` , using `cname`
    as parameter or a string as a :paramref:`codec` value will not work.
    """
    return blosc2_ext.clib_info(codec)


def get_clib(bytesobj: str | bytes) -> str:
    """
    Return the name of the compression library for Blosc :paramref:`bytesobj` buffer.

    Parameters
    ----------
    bytesobj: str or bytes
        The compressed buffer.

    Returns
    -------
    out: str
        The name of the compression library.
    """
    return blosc2_ext.get_clib(bytesobj).decode("utf-8")


def get_compressor() -> str:
    """Get the current compressor used for compression.

    Returns
    -------
    out: str
        The name of the compressor.

    See also
    --------
    :func:`~blosc2.set_compressor`
    :func:`~blosc2.compressor_list`

    """
    return blosc2_ext.get_compressor().decode("utf-8")


def set_releasegil(gilstate: bool) -> bool:
    """
    Set whether to release the Python global inter-lock (GIL)
    during c-blosc compress and decompress operations or not.  This defaults
    to False.

    Parameters
    ----------
    gilstate: bool
        True to release the GIL, False to retain it.

    Returns
    -------
    out: bool
        The previous value of the Python global inter-lock (GIL) release state.

    Notes
    -----
    Designed to be used with larger chunk sizes and a ThreadPool.  There is a
    small performance penalty with releasing the GIL that will more harshly
    penalize small block sizes.

    Reading slices of an :ref:`NDArray` releases the GIL while decompressing
    regardless of this setting, unless a Python postfilter, codec or filter
    could run during the read.

    Compressing keeps the GIL regardless of this setting when a Python callback
    (a prefilter, a filler, or a codec or filter registered from Python) could
    run.  :func:`decompress2` keeps it when the chunk uses a codec or filter
    registered from Python.

    Examples
    --------
    >>> oldReleaseState = blosc2.set_releasegil(True)
    >>> _ = blosc2.set_releasegil(oldReleaseState)
    """
    gilstate = bool(gilstate)
    if blosc2.IS_WASM:
        # wasm32 does not benefit from releasing the GIL and enabling this can
        # lead to incorrect results in some code paths.
        global _wasm_releasegil_state
        oldstate = _wasm_releasegil_state
        _wasm_releasegil_state = gilstate
        blosc2_ext.set_releasegil(False)
        return oldstate
    return blosc2_ext.set_releasegil(gilstate)


def detect_number_of_cores() -> int:
    """Detect the number of cores in this system.

    Returns
    -------
    out: int
        The number of cores in this system.
    """
    if "count" in blosc2.cpu_info:
        return blosc2.cpu_info["count"]
    return 1  # Default


# Dictionaries for the maps between compressor names and libs
codecs = compressor_list(plugins=True)
# Map for compression libraries and versions
clib_versions = {codec.name: clib_info(codec)[1].decode("utf-8") for codec in compressor_list(plugins=False)}


def os_release_pretty_name():
    for p in ("/etc/os-release", "/usr/lib/os-release"):
        try:
            with open(p) as f:
                for line in f:
                    name, _, value = line.rstrip().partition("=")
                    if name == "PRETTY_NAME":
                        if len(value) >= 2 and value[0] in "\"'" and value[0] == value[-1]:
                            value = value[1:-1]
                        return value
        except OSError:
            pass
    return None


def print_versions():
    """Print all the versions of software that python-blosc2 relies on."""
    print("-=" * 38)
    print(f"Python-Blosc2 version: {blosc2.__version__}")
    print(f"C-Blosc2 version: {blosc2.blosclib_version}")
    print(f"Codecs available (including plugins): {', '.join([codec.name for codec in codecs])}")
    print("Main codec library versions:")
    for clib in sorted(clib_versions.keys()):
        print(f"  {clib}: {clib_versions[clib]}")
    print(f"miniexpr version: {blosc2_ext.MINIEXPR_VERSION_STRING}")
    print(f"NumPy version: {np.__version__}")
    try:
        import httpx
    except ImportError:
        print("httpx version: not installed")
    else:
        print(f"httpx version: {httpx.__version__}")
    print(f"Python version: {sys.version}")
    (sysname, _nodename, release, version, machine, processor) = platform.uname()
    print(f"Platform: {sysname}-{release}-{machine} ({version})")
    if sysname == "Linux":
        distro = os_release_pretty_name()
        if distro:
            print(f"Linux dist: {distro}")
    if blosc2.IS_WASM:
        processor = "wasm32"
    if not processor:
        processor = "not recognized"
    print(f"Processor: {processor}")
    print(f"Byte-ordering: {sys.byteorder}")
    # Internal Blosc threading
    print(f"Detected cores: {blosc2.ncores}")
    print(f"Number of threads to use by default: {blosc2.nthreads}")
    print("-=" * 38)


def apple_silicon_cache_size(cache_level: int) -> int | None:
    """Get the data cache_level size in bytes for Apple Silicon in MacOS.

    Apple Silicon has two clusters, Performance (0) and Efficiency (1).
    This function returns the data cache size for the Performance cluster.
    Returns None if the cache size cannot be determined.
    """
    libc = ctypes.CDLL(ctypes.util.find_library("c"))
    size = ctypes.c_size_t()
    if cache_level == 1:
        # We are interested in the L1 *data* cache size
        hwcachesize = "hw.perflevel0.l1dcachesize"
    else:
        hwcachesize = f"hw.perflevel0.l{cache_level}cachesize"
    hwcachesize = hwcachesize.encode("ascii")
    libc.sysctlbyname(hwcachesize, ctypes.byref(size), ctypes.byref(ctypes.c_size_t(8)), None, 0)
    return size.value if size.value > 0 else None


def windows_cache_size(cache_level: int) -> int | None:
    """Get the data cache size in bytes for Windows.

    Semantics:
    - L1: data cache only
    - L2/L3: unified cache (data + instruction), as no split exists

    Returns None if the cache size cannot be determined.
    """
    from ctypes import wintypes

    if cache_level not in (1, 2, 3):
        return None

    # Windows constants
    RelationCache = 2

    # PROCESSOR_CACHE_TYPE enum values
    CacheUnified = 0
    CacheData = 2

    # Header structure to read Relationship and Size first
    class PROCESSOR_INFO_HEADER(ctypes.Structure):
        _fields_: ClassVar[list] = [
            ("Relationship", ctypes.c_int),
            ("Size", ctypes.c_uint),
        ]

    # Only the fields we need from CACHE_RELATIONSHIP (first 12 bytes)
    class CACHE_RELATIONSHIP(ctypes.Structure):
        _fields_: ClassVar[list] = [
            ("Level", ctypes.c_ubyte),
            ("Associativity", ctypes.c_ubyte),
            ("LineSize", ctypes.c_ushort),
            ("CacheSize", ctypes.c_uint),
            ("Type", ctypes.c_uint),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    size = wintypes.DWORD(0)

    # Query buffer size
    kernel32.GetLogicalProcessorInformationEx(
        RelationCache,
        None,
        ctypes.byref(size),
    )

    buffer = ctypes.create_string_buffer(size.value)

    # Retrieve cache info
    kernel32.GetLogicalProcessorInformationEx(
        RelationCache,
        buffer,
        ctypes.byref(size),
    )

    offset = 0
    header_size = ctypes.sizeof(PROCESSOR_INFO_HEADER)

    while offset < size.value:
        # Read header to get Size for advancing offset
        header = PROCESSOR_INFO_HEADER.from_buffer_copy(buffer[offset : offset + header_size])

        if header.Relationship == RelationCache:
            # Read cache info starting after the header
            cache = CACHE_RELATIONSHIP.from_buffer_copy(buffer[offset + header_size :])

            if cache.Level == cache_level and (
                (cache_level == 1 and cache.Type == CacheData)
                or (cache_level > 1 and cache.Type == CacheUnified)
            ):
                return cache.CacheSize

        offset += header.Size

    return None


def get_cache_info(cache_level: int) -> tuple:
    if cache_level == 0:
        cache_level = "1d"

    try:
        result = subprocess.run(["lscpu", "--json"], capture_output=True, check=True, text=True)
    except (FileNotFoundError, subprocess.CalledProcessError) as err:
        raise ValueError("lscpu not found or error running lscpu") from err
    lscpu_info = json.loads(result.stdout)
    for entry in lscpu_info["lscpu"]:
        if entry["field"] == f"L{cache_level} cache:":
            size_str, instances_str = entry["data"].split(" (")
            size, units = size_str.split()
            size = int(size)
            if units == "KiB":
                size *= 2**10
            elif units == "MiB":
                size *= 2**20
            elif units == "GiB":
                size *= 2**30
            else:
                raise ValueError("Unrecognized unit when guessing cache units")
            instances = int(instances_str.split()[0])
            return size, instances

    raise ValueError(f"L{cache_level} cache not found in lscpu output")


def linux_cache_size(cache_level: int) -> int | None:
    """Get the data cache_level size in bytes for Linux.

    Returns None if the cache size cannot be determined.
    """
    try:
        # Try to read the cache size from sysfs
        with open(f"/sys/devices/system/cpu/cpu0/cache/index{cache_level}/size") as f:
            size = f.read()
            if size.endswith("K\n"):
                return int(size[:-2]) * 2**10
            elif size.endswith("M\n"):
                return int(size[:-2]) * 2**20
            elif size.endswith("G\n"):
                return int(size[:-2]) * 2**30
    except FileNotFoundError:
        # Try with lscpu, if available.
        try:
            cache_size, cache_instances = get_cache_info(cache_level)
            # cache_instances typically refers to the number of sockets, CCXs or cores,
            # depending on the CPU and cache level.
            # In general, dividing the cache size by the number of instances would bring
            # best performance for private caches (L1 and L2).  For shared caches (L3),
            # this should be the case as well, but more experimentation is needed.
            return cache_size // cache_instances
        except (FileNotFoundError, ValueError):
            pass
    return None


def _available_cpus() -> int:
    try:
        # On Linux, this returns the number of CPUs available to the process,
        # which may be less than os.cpu_count() due to CPU affinity settings.
        return len(os.sched_getaffinity(0))
    except AttributeError:
        # os.sched_getaffinity is not available on all platforms
        return os.cpu_count() or 1


def _update_cache_sizes(
    cpu_info: dict, cache_size_func: Callable[[int], int | None], levels: tuple[int, int, int]
) -> None:
    """Update cpu_info with cache sizes from the given function.

    Args:
        cpu_info: Dictionary to update with cache sizes.
        cache_size_func: Function that takes a cache level and returns size or None.
        levels: Tuple of (l1_level, l2_level, l3_level) to pass to cache_size_func.
    """
    l1_level, l2_level, l3_level = levels
    if (l1_data_cache_size := cache_size_func(l1_level)) is not None:
        cpu_info["l1_data_cache_size"] = l1_data_cache_size
    if (l2_cache_size := cache_size_func(l2_level)) is not None:
        cpu_info["l2_cache_size"] = l2_cache_size
    if (l3_cache_size := cache_size_func(l3_level)) is not None:
        cpu_info["l3_cache_size"] = l3_cache_size


@lru_cache(maxsize=1)
def get_cpu_info():
    """
    Construct the result of cpuinfo.get_cpu_info(), without actually using
    cpuinfo.get_cpu_info() since that function takes 1s to run and this method is ran
    at import time.
    """
    cpu_info = {
        "count": _available_cpus(),
        "l1_data_cache_size": 32 * 1024,
        "l2_cache_size": 256 * 1024,
        "l3_cache_size": 1024 * 1024,
    }

    if blosc2.IS_WASM:
        # Emscripten/wasm32 does not have access to CPU information.
        # Return defaults.
        return cpu_info

    if platform.system() == "Darwin":
        _update_cache_sizes(cpu_info, apple_silicon_cache_size, (1, 2, 3))
    elif platform.system() == "Linux":
        # Cache level 0 is typically the L1 data cache, and level 1 is the L1 instruction cache
        _update_cache_sizes(cpu_info, linux_cache_size, (0, 2, 3))
    elif platform.system() == "Windows":
        _update_cache_sizes(cpu_info, windows_cache_size, (1, 2, 3))

    return cpu_info


def get_blocksize() -> int:
    """Get the internal blocksize to be used during compression.

    Returns
    -------
    out: int
        The size in bytes of the internal block size.
    """
    return blosc2_ext.get_blocksize()


def get_cbuffer_sizes(src: object) -> tuple[(int, int, int)]:
    """
    Get the sizes of a compressed `src` buffer.

    Parameters
    ----------
    src: bytes-like object
        A compressed buffer. Must be a bytes-like object
        that supports the Python Buffer Protocol, such as bytes,
        bytearray, memoryview, or numpy.ndarray.

    Returns
    -------
    (nbytes, cbytes, blocksize): tuple
        A tuple containing the number of bytes (`nbytes`), the compressed size in bytes
        (`cbytes`) and the block size in bytes (`blocksize`) of the
        `src` compressed buffer.
    """
    return blosc2_ext.cbuffer_sizes(src)


# Compute a decent value for chunksize based on L3 and/or heuristics
def get_chunksize(blocksize, l3_minimum=4 * 2**20, l3_maximum=2**26, reduc_factor=4):
    # Find a decent default when L3 cannot be detected by cpuinfo.
    # `reduc_factor` means that the chunk will be divided by this factor
    # 4 stems for 3 operands + 1 result, but some functions (e.g., linalg ones) may
    # decide to use another one (e.g., 1 for matmul has proved to be better).
    # Most of this is based mainly on heuristics and experimentation.
    chunksize = blocksize
    if blocksize * 32 < l3_maximum:
        chunksize = blocksize * 32

    # Refine with L2/L3 measurements (not always possible)
    cpu_info = blosc2.cpu_info
    if "l3_cache_size" in cpu_info:
        l3_cache_size = cpu_info["l3_cache_size"]
        # cpuinfo sometimes returns cache sizes as strings (like,
        # "4096 KB"), so refuse the temptation to guess and use the
        # value only when it is an actual int.
        # Also, sometimes cpuinfo does not return a correct L3 size;
        # so in general, enforcing L3 > L2 is a good sanity check.
        if isinstance(l3_cache_size, int) and l3_cache_size > 0:
            l2_cache_size = cpu_info.get("l2_cache_size", "Not found")
            if isinstance(l2_cache_size, int) and l3_cache_size > l2_cache_size:
                chunksize = l3_cache_size
        # When computing expressions, it is convenient to keep chunks for all operands
        # in L3 cache (reduc_factor will account for this).
        chunksize //= reduc_factor

    # Chunksize should be at least the size of L2 / reduc_factor so that
    # multi-operand expressions can keep all operands in cache.
    l2_cache_size = cpu_info.get("l2_cache_size", "Not found")
    if isinstance(l2_cache_size, int) and l2_cache_size > chunksize:
        if platform.system() == "Darwin":
            # On macOS, using the full L2 as a floor has shown better overall behavior
            chunksize = l2_cache_size
        else:
            chunksize = max(l2_cache_size // reduc_factor, chunksize)

    # Ensure a minimum size
    if chunksize < l3_minimum:
        chunksize = l3_minimum

    # In Blosc2, the chunksize cannot be larger than MAX_BUFFERSIZE
    if chunksize > blosc2.MAX_BUFFERSIZE:
        chunksize = blosc2.MAX_BUFFERSIZE

    # chunksize can never be larger than blocksize
    if chunksize < blocksize:
        chunksize = blocksize

    return chunksize


def nearest_divisor(a, b, strict=False):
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
    There is a version of this function in the Cython extension module
    that is *way* faster.
    """
    if a > 100_000 or strict:
        return blosc2_ext.divisor_at_most(a, b)

    # When `a` is smallish, use a more general algorithm that can find forwards and backwards
    # Get all divisors of `a`; use a generator to avoid creating a list
    divisors = (i for i in range(1, a + 1) if a % i == 0)
    # Find the divisor nearest to b
    return min(divisors, key=lambda x: abs(x - b))


# This could be a good alternative to nearest_divisor that deserves more testing
# Found at: https://gist.github.com/raphaelvallat/5d5af7205df720db53be4cc2ee7e7549
def find_closest_divisor(n, m):
    """Find the divisor of n closest to m"""
    divisors = np.array([i for i in range(1, int(np.sqrt(n) + 1)) if n % i == 0])
    divisions = n // divisors
    return divisions[np.argmin(np.abs(m - divisions))]


# Compute chunks and blocks partitions
def compute_partition(nitems, maxshape, minpart=None):
    if 0 in maxshape:
        raise ValueError("shapes with 0 dims are not supported")
    if nitems == 0:
        raise ValueError("zero-sized partitions are not supported")

    # Increase dims starting from the latest
    max_items = nitems
    if minpart is None:
        minpart = [1] * len(maxshape)
    partition = [1] * len(maxshape)
    for i, (size, minsize) in enumerate(zip(reversed(maxshape), reversed(minpart), strict=True)):
        if max_items <= 1:
            break
        rsize = max(size, minsize)
        if rsize <= max_items:
            rsize = rsize if size % rsize == 0 else blosc2_ext.nearest_divisor(size, rsize)
        else:
            rsize = max(max_items, minsize)
            new_rsize = rsize if size % rsize == 0 else blosc2_ext.divisor_at_most(size, rsize)
            # If the new rsize is not too far from the original rsize, use it
            if rsize // 2 < new_rsize < rsize * 2:
                rsize = new_rsize
        partition[-(i + 1)] = rsize
        max_items //= rsize

    return partition


def _frame_safe_chunks(shape, chunks, blocks, dtype, automatic, **kwargs):
    """Keep a frame's logical int64 offsets payload within native buffer limits."""
    storage = kwargs.get("storage")
    if isinstance(storage, blosc2.Storage):
        urlpath, contiguous = storage.urlpath, storage.contiguous
    elif storage is not None:
        urlpath, contiguous = storage.get("urlpath"), storage.get("contiguous")
    else:
        urlpath, contiguous = kwargs.get("urlpath"), kwargs.get("contiguous")
    # On-disk sparse storage also has a frame (for its index).
    if not (contiguous or urlpath is not None) or 0 in shape:
        return chunks

    # Python-only counterpart of C-Blosc2's int32 offsets-length constraint.
    # MAX_BUFFERSIZE also leaves room for the offsets chunk's Blosc header.
    max_chunks = blosc2.MAX_BUFFERSIZE // 8
    shape, chunks, blocks = ([int(x) for x in values] for values in (shape, chunks, blocks))
    grid = [(s + c - 1) // c for s, c in zip(shape, chunks, strict=True)]
    nchunks = math.prod(grid)
    if nchunks <= max_chunks:
        return chunks
    if not automatic:
        raise ValueError(
            f"Frame requires {nchunks:,} chunks, exceeding the offsets limit of "
            f"{max_chunks:,} chunks (8 bytes per offset; MAX_BUFFERSIZE="
            f"{blosc2.MAX_BUFFERSIZE:,} bytes). Increase chunks or reduce the array shape."
        )

    itemsize = np.dtype(dtype).itemsize
    while nchunks > max_chunks:
        padded = [(c + b - 1) // b * b for c, b in zip(chunks, blocks, strict=True)]
        chunk_bytes = math.prod(padded) * itemsize
        # Grow dimensions with the most remaining chunks first.  Cap growth
        # by the padded byte budget, not just the logical chunk volume.
        for axis in sorted(range(len(shape)), key=grid.__getitem__, reverse=True):
            block = blocks[axis]
            other_bytes = chunk_bytes // padded[axis]
            max_axis = blosc2.MAX_BUFFERSIZE // other_bytes // block * block
            candidate = min(shape[axis], (2 * chunks[axis] + block - 1) // block * block, max_axis)
            if candidate <= chunks[axis]:
                continue
            new_grid = (shape[axis] + candidate - 1) // candidate
            if new_grid >= grid[axis]:
                continue
            chunks[axis] = candidate
            grid[axis] = new_grid
            nchunks = math.prod(grid)
            break
        else:
            raise ValueError(
                f"Cannot select automatic chunks within the frame offsets limit of "
                f"{max_chunks:,} chunks and the padded chunk size limit "
                f"MAX_BUFFERSIZE={blosc2.MAX_BUFFERSIZE:,} bytes. Specify chunks or "
                "smaller blocks, or reduce the array shape."
            )

    return chunks


def compute_chunks_blocks(  # noqa: C901
    shape: tuple | list,
    chunks: tuple | list | None = None,
    blocks: tuple | list | None = None,
    dtype: np.dtype = np.uint8,
    **kwargs: dict,
) -> tuple:
    """
    Compute educated guesses for chunks and blocks of a :ref:`NDArray`.

    Parameters
    ----------
    shape: tuple or list
        The shape of the array.
    chunks: tuple or list
        The shape of the chunk.  If None, a guess is computed based on cache sizes
        and heuristics.
    blocks: tuple or list
        The shape of the block. Explicit values are preserved, and automatic
        chunks are chosen as multiples of these blocks. If None, a guess is
        computed based on cache sizes and heuristics.
    dtype: np.dtype
        The dtype of the array. Default is np.uint8.
    kwargs: dict
        Other keyword arguments supported by the
        :obj:`SChunk.__init__ <blosc2.schunk.SChunk.__init__>` constructor.

    Returns
    -------
    tuple
        A (chunks, blocks) tuple containing the computed chunk and block sizes.

    Notes
    -----
    For frame-backed storage (contiguous in-memory storage or any on-disk
    storage), automatic chunks are enlarged if necessary to keep the chunk
    offsets payload within the native buffer size limit. Blocks are unchanged.
    Explicit chunks are never enlarged; an oversized offsets payload raises
    ``ValueError`` instead. Padded chunk sizes must also fit within
    :data:`blosc2.MAX_BUFFERSIZE`.
    """

    # Return an arbitrary value for chunks and blocks when shape has any 0 dim
    if 0 in shape and chunks is None and blocks is None:
        return shape, shape

    if blocks:
        if not isinstance(blocks, tuple | list):
            blocks = [blocks]
        if len(blocks) != len(shape):
            raise ValueError("blocks should have the same length than shape")
        for block, dim in zip(blocks, shape, strict=True):
            if block == 0 and dim != 0:
                raise ValueError("blocks cannot contain 0 dimension if shape is not zero")
    if chunks:
        if not isinstance(chunks, tuple | list):
            chunks = [chunks]
        if len(chunks) != len(shape):
            raise ValueError("chunks should have the same length than shape")
        for chunk, dim in zip(chunks, shape, strict=True):
            if chunk == 0 and dim != 0:
                raise ValueError("chunks cannot contain 0 dimension if shape is not zero")

    if chunks is not None and blocks is not None:
        for block, chunk in zip(blocks, chunks, strict=True):
            if block > chunk:
                raise ValueError("blocks cannot be greater than chunks")
        _frame_safe_chunks(shape, chunks, blocks, dtype, False, **kwargs)
        return chunks, blocks

    automatic_chunks = chunks is None
    explicit_blocks = blocks is not None
    cparams = kwargs.get("cparams") or blosc2.CParams()  # just get defaults
    if isinstance(cparams, blosc2.CParams):
        # Shallow is enough (only keys are set below, filters only on a deep copy), and asdict()
        # costs more than the rest of this function
        cparams = {f.name: getattr(cparams, f.name) for f in fields(cparams)}
    # Typesize in dtype always has preference over typesize in cparams
    itemsize = cparams["typesize"] = np.dtype(dtype).itemsize

    if blocks is None:
        # Get the default blocksize for the compression params
        # Check if we need STUNE for lossy codecs/filters that have specific blocksize requirements
        codec = cparams.get("codec")
        filters = cparams.get("filters")
        needs_stune = codec in (
            blosc2.Codec.ZFP_RATE,
            blosc2.Codec.ZFP_PREC,
            blosc2.Codec.ZFP_ACC,
            blosc2.Codec.NDLZ,
        ) or (filters and any(f in (blosc2.Filter.NDMEAN, blosc2.Filter.NDCELL) for f in filters))

        if needs_stune:
            # Lossy codecs need proper blocksize calculation via STUNE
            # Using an 8 MB buffer should be enough for detecting the whole range of blocksizes
            nitems = 2**23 // itemsize
            # compress2 is used just to provide a hint on the blocksize
            # However, it does not work well with filters that are not shuffle or bitshuffle,
            # so let's get rid of them
            if filters:
                cparams2 = copy.deepcopy(cparams)
                for i, filter in enumerate(filters):
                    if filter not in (blosc2.Filter.SHUFFLE, blosc2.Filter.BITSHUFFLE):
                        cparams2["filters"][i] = blosc2.Filter.NOFILTER
            else:
                cparams2 = cparams
            # Force STUNE to get a hint on the blocksize
            aux_tuner = cparams2.get("tuner", blosc2.Tuner.STUNE)
            cparams2["tuner"] = blosc2.Tuner.STUNE
            src = blosc2.compress2(np.zeros(nitems, dtype=f"V{itemsize}"), **cparams2)
            _, _, blocksize = blosc2.get_cbuffer_sizes(src)
            cparams2["tuner"] = aux_tuner
        else:
            # We disable internal STUNE path for regular codecs as it is a bit costly, specially for small arrays.
            # The heuristic below should be good enough in general.
            blocksize = 32 * 1024
        # Minimum blocksize calculation
        min_blocksize = blocksize
        if platform.machine() == "x86_64":
            # For modern Intel/AMD archs, experiments say to split the cache among the operands
            min_blocksize = blosc2.cpu_info["l2_cache_size"] // 4
            if blosc2.cpu_info["l2_cache_size"] >= 2**21:
                # Incidentally, some modern Intel CPUs have a larger L2 cache (2 MB) and they
                # prefer smaller blocks.  This is somewhat heuristic, but it seems to work well.
                min_blocksize = blosc2.cpu_info["l1_data_cache_size"] * 4
            # New experiments say that using the 4x of the L1 size is even better
            # But let's avoid this because it does not work well for AMD archs
            # min_blocksize = blosc2.cpu_info["l1_data_cache_size"] * 4
        elif platform.system() == "Darwin" and "arm" in platform.machine():
            # For Apple Silicon, experiments say we can use 4x the L1 size
            # min_blocksize = blosc2.cpu_info["l1_data_cache_size"] * 4
            # However, let's adjust for several operands in cache, so let's use just L1
            min_blocksize = blosc2.cpu_info["l1_data_cache_size"] * 1
        elif "l1_data_cache_size" in blosc2.cpu_info and isinstance(
            blosc2.cpu_info["l1_data_cache_size"], int
        ):
            # For other archs, we don't have hints; be conservative and use 1x the L1 size
            min_blocksize = blosc2.cpu_info["l1_data_cache_size"] * 1

        if blocksize < min_blocksize:
            blocksize = min_blocksize

        # Fix for #364
        if blocksize < itemsize:
            blocksize = itemsize
    else:
        blocksize = math.prod(blocks) * itemsize

    # Check limits for blocksize
    if blocksize > blosc2.MAX_BLOCKSIZE:
        raise ValueError("blocksize is too large: it cannot exceed MAX_BLOCKSIZE (~512MB)")

    # Now that a sensible blocksize has been computed, let's compute the blocks
    if chunks is None:
        maxshape = shape
    else:
        maxshape = chunks
    if blocks is None:
        blocks = compute_partition(blocksize // itemsize, maxshape)
    else:
        # Keep explicit blocks, even when they do not divide the array shape.
        # The partition helper would snap them to divisors of maxshape.
        blocks = tuple(blocks)

    # Finally, the chunks
    if chunks is None:
        blocksize = math.prod(blocks) * itemsize
        reduc_factor = kwargs.get("_chunksize_reduc_factor", 4)
        chunksize = get_chunksize(blocksize, reduc_factor=reduc_factor)
        # Make chunksize to be a multiple of the blocksize. This allows for:
        # 1. Avoid unnecessary padding in chunks
        # 2. Avoid exceeding the maximum buffer size (see #392)
        if chunksize % blocksize != 0:
            chunksize = chunksize // blocksize * blocksize
        if explicit_blocks:
            # Distribute the cache budget over whole blocks, without snapping
            # chunk dimensions to divisors of the array shape.
            remaining = chunksize // blocksize
            chunks = list(blocks)
            for axis in reversed(range(len(shape))):
                count = min(max(1, shape[axis] // blocks[axis]), remaining)
                chunks[axis] *= count
                remaining //= count
        else:
            chunks = compute_partition(chunksize // itemsize, shape, blocks)
            # compute_partition snaps to a divisor of shape, which can break the
            # "chunks is a multiple of blocks" invariant established above.  Restore
            # it by rounding each chunks dimension up to the next multiple of the
            # corresponding blocks dimension, capped at the shape dimension so that
            # chunks never exceed the array size.
            chunks = [
                min(s, c if c % b == 0 else (c // b + 1) * b)
                for s, c, b in zip(shape, chunks, blocks, strict=False)
            ]

    chunks = _frame_safe_chunks(shape, chunks, blocks, dtype, automatic_chunks, **kwargs)
    return tuple(chunks), tuple(blocks)


def compress2(src: object, **kwargs: dict) -> str | bytes:
    """Compress the given :paramref:`src` buffer with the specified
    compression parameters.

    Parameters
    ----------
    src: bytes-like object
        The buffer to compress. Must support the buffer interface.

    kwargs: dict, optional
        Compression parameters. The default values are in :class:`blosc2.CParams`.
        Supported keyword arguments:

            cparams: :class:`blosc2.CParams` or dict
                All the compression parameters to use, provided as
                a :class:`blosc2.CParams` instance or dictionary.
            others: Any
                If `cparams` is not provided, all the parameters of a :class:`blosc2.CParams`
                can be passed as keyword arguments.

    Returns
    -------
    out: str or bytes
        The compressed data as a Python str or bytes object.

    Raises
    ------
    RuntimeError
        If the data cannot be compressed into `dst`.
        If an internal error occurs, likely due to an
        invalid parameter.

    Notes
    -----
    This function only can deal with data < 2 GB.  If you want to compress
    larger buffers, you should use the :class:`~blosc2.SChunk` class or, if you want to save
    large arrays/tensors, the :func:`~blosc2.pack_tensor` function can be handier.

    Examples
    --------
    >>> import numpy as np
    >>> data = np.arange(1e6, dtype=np.float32)
    >>> cparams = blosc2.CParams()
    >>> compressed_data = blosc2.compress2(data, cparams=cparams)
    >>> len(compressed_data) < data.nbytes
    True
    >>> np.testing.assert_array_equal(np.frombuffer(blosc2.decompress2(compressed_data), dtype=data.dtype), data)

    See also
    --------
    :func:`~blosc2.decompress2`
    :func:`~blosc2.pack_tensor`
    :class:`~blosc2.SChunk`
    """
    if kwargs is not None and "cparams" in kwargs:
        if len(kwargs) > 1:
            raise AttributeError("Cannot pass both cparams and other kwargs already included in CParams")
        if isinstance(kwargs.get("cparams"), blosc2.CParams):
            kwargs = asdict(kwargs.get("cparams"))
        else:
            kwargs = kwargs.get("cparams")
    if kwargs is None:
        kwargs = {}
    if blosc2.IS_WASM and kwargs.get("nthreads", 1) != 1:
        kwargs = kwargs.copy()
        kwargs["nthreads"] = 1

    return blosc2_ext.compress2(src, **kwargs)


def decompress2(src: object, dst: object | bytearray = None, **kwargs: dict) -> str | bytes:
    """Decompress the given :paramref:`src` buffer with the specified decompression params.

    Parameters
    ----------
    src: bytes-like object
        The data to be decompressed. Must support the buffer interface, such as bytes,
        bytearray, memoryview, or numpy.ndarray.
    dst: NumPy object or bytearray, optional
        The destination NumPy object or bytearray to fill. The length
        must be greater than 0. It must be writable and have enough
        capacity for the decompressed data. Default is `None`,
        meaning a new bytes object is created, filled and returned.

    kwargs: dict, optional
        Decompression parameters. The default values are in :class:`blosc2.DParams`.
        Supported keyword arguments:

            dparams: :class:`blosc2.DParams` or dict
                All the decompression parameters to use, provided as
                a :class:`blosc2.DParams` instance or dict.
            others: Any
                If `dparams` is not provided, all the parameters of a :class:`blosc2.DParams`
                can be passed as keyword arguments.

    Returns
    -------
    out: str or bytes
        The decompressed data as a Python str or bytes object if
        :paramref:`dst` is `None`. Otherwise, it will return `None` because the result
        will already be in :paramref:`dst`.

    Raises
    ------
    BufferError
        If :paramref:`dst` is read-only, like a `bytes` object or a read-only memoryview.
    RuntimeError
        If the data cannot be decompressed into :paramref:`dst`.
        If an internal error occurs, likely due to an invalid parameter
        If :paramref:`dst` is `None` and a bytes object could not be created to store the result.
    TypeError
        If :paramref:`src` does not support the Buffer Protocol.
    ValueError
        If the length of :paramref:`src` is smaller than the minimum.
        If :paramref:`dst` is not None and its length is 0, or if it is a read-only NumPy array.
    """
    if kwargs is not None and "dparams" in kwargs:
        if len(kwargs) > 1:
            raise AttributeError("Cannot pass both dparams and other kwargs already included in DParams")
        if isinstance(kwargs.get("dparams"), blosc2.DParams):
            kwargs = asdict(kwargs.get("dparams"))
        else:
            kwargs = kwargs.get("dparams")
    if kwargs is None:
        kwargs = {}
    if blosc2.IS_WASM and kwargs.get("nthreads", 1) != 1:
        kwargs = kwargs.copy()
        kwargs["nthreads"] = 1

    return blosc2_ext.decompress2(src, dst, **kwargs)


# Directory utilities
def remove_urlpath(path: str) -> None:
    """Permanently remove the file or the directory specified by :paramref:`path`.
    This function is used during the tests of a persistent SChunk to remove it.

    Parameters
    ----------
    path: str
        The path of the directory or file.

    Returns
    -------
    out: None
    """
    if path is not None:
        if isinstance(path, pathlib.PurePath):
            path = str(path)
        path = path.encode("utf-8") if isinstance(path, str) else path
        blosc2_ext.remove_urlpath(path)


def mkstemp_for_replace(target: str | os.PathLike, *, prefix: str = "", suffix: str = "") -> tuple[int, str]:
    """Create a temporary file next to *target*, to be ``os.replace()``-d onto it.

    Returns ``(fd, path)`` like ``tempfile.mkstemp()``, but the file gets the
    permissions that writing *target* in place would leave, not mkstemp's
    0o600: an existing *target* keeps its permission bits, a new one gets
    0o666 less the umask (or the directory's default ACL).  The kernel applies
    the umask at creation, so it is never read: ``os.umask()`` can only be read
    by setting it, process-wide, which races with other threads.
    """
    target = os.path.abspath(target)
    # 122 random bits: unlike mkstemp's short names, no retry loop is needed.
    path = os.path.join(os.path.dirname(target), f"{prefix}{uuid.uuid4().hex}{suffix}")
    mode = None
    # Windows only has a read-only flag (and a read-only target cannot be replaced).
    if os.name != "nt":
        with contextlib.suppress(OSError):  # no target: a new file
            mode = stat.S_IMODE(os.stat(target).st_mode)
    # Never more open than the target, not even until the chmod below: whoever
    # opened the file meanwhile could read what is written to it later.
    fd = os.open(
        path,
        os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0),
        0o666 if mode is None else mode & 0o666,
    )
    if mode is not None:
        # Through the fd, so a symlink swapped in for path cannot redirect it.
        # Best effort: some filesystems (e.g. vfat) refuse chmod.
        with contextlib.suppress(OSError):
            os.fchmod(fd, mode)
    return fd, path


def schunk_from_cframe(
    cframe: bytes | str, copy: bool = False, *, deserialize: str = "safe"
) -> blosc2.SChunk:
    """Create a :ref:`SChunk <SChunk>` instance from a contiguous frame buffer.

    Parameters
    ----------
    cframe: bytes or str
        The bytes object containing the in-memory cframe.
    copy: bool
        Whether to internally make a copy. If `False` (the default), the
        returned SChunk points into `cframe`'s buffer and keeps a reference
        to it, so the buffer lives for as long as the SChunk does.
    deserialize: {"safe", "full"}, optional
        Policy used by later metadata access. Defaults to ``"safe"``.

    Returns
    -------
    out: :ref:`SChunk <SChunk>`
        A new :ref:`SChunk <SChunk>` containing the data passed.

    See Also
    --------
    :func:`~blosc2.schunk.SChunk.to_cframe`

    Examples
    --------
    >>> import numpy as np
    >>> import blosc2
    >>> nchunks = 4
    >>> chunk_size = 200 * 1000 * 4
    >>> data = np.arange(nchunks * chunk_size // 4, dtype=np.int32)
    >>> cparams = blosc2.CParams(typesize=4)
    >>> schunk = blosc2.SChunk(data=data, cparams=cparams)
    >>> serialized_schunk = schunk.to_cframe()
    >>> len(serialized_schunk) < data.nbytes
    True
    >>> deserialized_schunk = blosc2.schunk_from_cframe(serialized_schunk)
    >>> start = 1000
    >>> stop = 1005
    >>> sl_bytes = deserialized_schunk[start:stop]
    >>> sl = np.frombuffer(sl_bytes, dtype=np.int32)
    >>> print("Slice from deserialized SChunk:", sl)
    Slice from deserialized SChunk: [1000 1001 1002 1003 1004]
    >>> expected_slice = data[start:stop]
    >>> print("Expected slice:", expected_slice)
    Expected slice: [1000 1001 1002 1003 1004]
    """
    from blosc2.deserialization import set_deserialize

    schunk = blosc2_ext.schunk_from_cframe(cframe, copy)
    set_deserialize(schunk, deserialize)
    if not copy:
        # Zero-copy: the C schunk's data points INTO `cframe`'s buffer
        # (avoid_cframe_free only prevents the double-free); pin the buffer
        # so a temporary cframe can't be reclaimed under a live SChunk.
        schunk._cframe = cframe
    return schunk


def ndarray_from_cframe(
    cframe: bytes | str, copy: bool = False, *, deserialize: str = "safe"
) -> blosc2.NDArray:
    """Create a :ref:`NDArray <NDArray>` instance from a contiguous frame buffer.

    Parameters
    ----------
    cframe: bytes or str
        The bytes object containing the in-memory cframe.
    copy: bool
        Whether to internally make a copy. If `False` (the default), the
        returned NDArray points into `cframe`'s buffer and keeps a reference
        to it, so the buffer lives for as long as the NDArray does.
    deserialize: {"safe", "full"}, optional
        Policy used by later metadata access. Defaults to ``"safe"``.

    Returns
    -------
    out: :ref:`NDArray <NDArray>`
        A new :ref:`NDArray <NDArray>` containing the data passed.

    See Also
    --------
    :func:`~blosc2.NDArray.to_cframe`
    """
    from blosc2.deserialization import set_deserialize

    # copy=False: the array pins `cframe` with its C memory (see blosc2_ext.ndarray_from_cframe)
    arr = blosc2_ext.ndarray_from_cframe(cframe, copy)
    set_deserialize(arr, deserialize)
    return arr


def from_cframe(
    cframe: bytes | str, copy: bool = True, *, deserialize: str = "safe", **kwargs
) -> (
    blosc2.EmbedStore
    | blosc2.NDArray
    | blosc2.SChunk
    | blosc2.ListArray
    | blosc2.BatchArray
    | blosc2.ObjectArray
    | blosc2.C2Array
    | blosc2.RemoteArray
):
    """Create a :ref:`EmbedStore <EmbedStore>`, :ref:`NDArray <NDArray>`, :ref:`SChunk <SChunk>`,
    :ref:`BatchArray <BatchArray>` or :ref:`ObjectArray <ObjectArray>` instance
    from a contiguous frame buffer.

    Parameters
    ----------
    cframe: bytes or str
        The bytes object containing the in-memory cframe.
    copy: bool
        Whether to internally make a copy. Default is `True`. With `False`
        the returned object points into `cframe`'s buffer and keeps a
        reference to it (the buffer lives for as long as the object does),
        saving time/memory at the cost of the buffer staying pinned.
    deserialize: {"safe", "full"}, optional
        Deserialization policy for logical objects, nested values, and later
        metadata/item access. Defaults to ``"safe"``.

    Returns
    -------
    out: :ref:`EmbedStore <EmbedStore>`, :ref:`NDArray <NDArray>`, :ref:`SChunk <SChunk>`,
         :ref:`BatchArray <BatchArray>`, :ref:`ObjectArray <ObjectArray>`, or
         :ref:`RemoteArray <RemoteArray>`
        A new instance of the appropriate type containing the data passed.

    See Also
    --------
    :func:`~blosc2.EmbedStore.from_cframe`
    :func:`~blosc2.NDArray.from_cframe`
    :func:`~blosc2.schunk.SChunk.from_cframe`
    """
    # Retrieve the SChunk; not doing a copy is cheap
    from blosc2.deserialization import DeserializeMode, normalize_deserialize
    from blosc2.exceptions import UnsafeDeserializationError

    # The kwargs extra argument for this specific function was originally thought for the EmbedStore _c_api params and _serialize_version

    deserialize = normalize_deserialize(deserialize)
    schunk = schunk_from_cframe(cframe, copy=False, deserialize=deserialize)
    # Check the metalayer to determine the type
    if "b2embed" in schunk.meta:
        return blosc2.estore_from_cframe(cframe, copy=copy, deserialize=deserialize, **kwargs)
    if "listarray" in schunk.meta:
        return blosc2.ListArray(_from_schunk=schunk_from_cframe(cframe, copy=copy, deserialize=deserialize))
    if "batcharray" in schunk.meta:
        return blosc2.BatchArray(_from_schunk=schunk_from_cframe(cframe, copy=copy, deserialize=deserialize))
    if "vlarray" in schunk.meta:
        return blosc2.objectarray_from_cframe(cframe, copy=copy, deserialize=deserialize)
    if "b2o" in schunk.meta:
        marker = schunk.meta["b2o"]
        kind = marker.get("kind", "b2o") if isinstance(marker, dict) else "b2o"
        if kind == "lazyudf":
            raise blosc2.UnsupportedLegacyRecipeError()
        if deserialize is DeserializeMode.SAFE and kind not in {"menudet", "lazyexpr"}:
            raise UnsafeDeserializationError(str(kind))
        return blosc2.open_b2object(ndarray_from_cframe(cframe, copy=copy, deserialize=deserialize))
    if schunk.meta.get("LazyArray") == 1:
        raise blosc2.UnsupportedLegacyRecipeError()
    if "b2nd" in schunk.meta:
        return ndarray_from_cframe(cframe, copy=copy, deserialize=deserialize)
    return schunk_from_cframe(cframe, copy=copy, deserialize=deserialize)


def register_codec(
    codec_name: str,
    id: int,
    encoder: Callable[[np.ndarray[np.uint8], np.ndarray[np.uint8], int, blosc2.SChunk], int] | None = None,
    decoder: Callable[[np.ndarray[np.uint8], np.ndarray[np.uint8], int, blosc2.SChunk], int] | None = None,
    version: int = 1,
) -> None:
    """Register a user defined codec.

    Parameters
    ----------
    codec_name: str
        Name of the codec.
    id: int
        Codec id, which must be between 160 and 255 (inclusive).
    encoder: Python function or None
        A Python function that receives an input to compress as a ndarray of dtype uint8,
        an output to fill the compressed buffer in as a ndarray of dtype uint8, the codec meta
        and the `SChunk` instance. It must return the size of the compressed buffer in bytes.
        If None, the codec name indicates a dynamic plugin that must be installed.
    decoder: Python function or None
        A Python function that receives an input to decompress as a ndarray of dtype uint8,
        an output to fill the decompressed buffer in as a ndarray of dtype uint8, the codec meta
        and the `SChunk` instance. It must return the size of the decompressed buffer in bytes.
        If None, then the codec name indicates a dynamic plugin which must be installed.
    version: int
        The codec version. Default is 1.

    Returns
    -------
    out: None

    Notes
    -----
    * Cannot use multi-threading when using a user-defined codec. A codec with Python
      functions cannot be registered while the ``BLOSC_NTHREADS`` environment variable is
      above 1, since C-Blosc2 would use that many threads for it.

    * User-defined codecs can only be used inside an `SChunk` instance.

    * Both encoder and decoder functions must be given (for a Python codec), or none (for
      a dynamic plugin).

    See Also
    --------
    :func:`register_filter`

    Examples
    --------
    .. code-block:: python

        # Define encoder and decoder functions
        def encoder(input, output, meta, schunk):
            # Check whether the data is an arange
            step = int(input[1] - input[0])
            res = input[1:] - input[:-1]
            if np.min(res) == np.max(res):
                output[0:4] = input[0:4]  # start
                n = step.to_bytes(4, sys.byteorder)
                output[4:8] = [n[i] for i in range(4)]
                return 8
            else:
                # Not compressible, tell Blosc2 to do a memcpy
                return 0


        def decoder1(input, output, meta, schunk):
            # For decoding we only have to worry about the arange case
            # (other cases are handled by Blosc2)
            output[:] = [input[0] + i * input[1] for i in range(output.size)]

            return output.size


        # Register codec
        codec_name = "codec1"
        id = 180
        blosc2.register_codec(codec_name, id, encoder, decoder)
    """
    if id in blosc2.ucodecs_registry:
        raise ValueError("Id already in use")
    blosc2_ext.register_codec(codec_name, id, encoder, decoder, version)


def register_filter(
    id: int,
    forward: Callable[[np.ndarray[np.uint8], np.ndarray[np.uint8], int, blosc2.SChunk], None] | None = None,
    backward: Callable[[np.ndarray[np.uint8], np.ndarray[np.uint8], int, blosc2.SChunk], None] | None = None,
    name: str | None = None,
) -> None:
    """Register a user-defined filter.

    Parameters
    ----------
    id: int
        Filter id, must be between 160 and 255 (inclusive).
    forward: Python function
        Function to apply the filter. Receives an input ndarray of dtype uint8, an output ndarray
        of dtype uint8, the filter meta and the corresponding `SChunk` instance.
        If None, the filter name indicates a dynamic plugin which must be installed.
    backward: Python function
        Function to reverse the filter. Receives an input ndarray of dtype uint8, an output ndarray
        of dtype uint8, the filter meta and the `SChunk` instance.
        If None then the filter name indicates a dynamic plugin which must be installed.
    name: str
        The filter name.
        If both `forward`and `backward` are None, this parameter must be passed to correctly
        load the dynamic filter.
    Returns
    -------
    out: None

    Notes
    -----
    * Multi-threading cannot be used with a user-defined filter. A filter with Python
      functions cannot be registered while the ``BLOSC_NTHREADS`` environment variable is
      above 1, since C-Blosc2 would use that many threads for it.

    * User-defined filters can only be used inside an `SChunk` instance.

    See Also
    --------
    :func:`register_codec`

    Examples
    --------
    .. code-block:: python

        # Define forward and backward functions
        def forward(input, output, meta, schunk):
            nd_input = input.view(dtype)
            nd_output = output.view(dtype)

            nd_output[:] = nd_input + 1


        def backward(input, output, meta, schunk):
            nd_input = input.view(dtype)
            nd_output = output.view(dtype)

            nd_output[:] = nd_input - 1


        # Register filter
        id = 160
        blosc2.register_filter(id, forward, backward)
    """
    if id in blosc2.ufilters_registry:
        raise ValueError("Id already in use")
    blosc2_ext.register_filter(id, forward, backward, name)
