#######################################################################
# Copyright (c) 2019-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#######################################################################

from __future__ import annotations

import ast
import contextlib
import enum
import hashlib
import math
import os
import re
import sys
import tempfile
import weakref
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

import blosc2

INDEXES_VLMETA_KEY = "blosc2_indexes"
INDEX_FORMAT_VERSION = 1
SELF_TARGET_NAME = "__self__"

# On Windows, mmap holds file locks that prevent later writes (vlmeta updates,
# sidecar recreation during rebuild_index, etc.).  Disable mmap for all index
# I/O on that platform.
_INDEX_MMAP_MODE = None if sys.platform == "win32" else "r"

FLAG_ALL_NAN = np.uint8(1 << 0)
FLAG_HAS_NAN = np.uint8(1 << 1)
# No row in the segment carries a value: every one of them is null.  Set
# together with FLAG_ALL_NAN, whose established meaning -- "min/max are
# placeholders, skip this segment" -- is exactly what a reader that predates
# null-aware summaries needs to do with it.
FLAG_ALL_NULL = np.uint8(1 << 2)

SEGMENT_LEVELS_BY_KIND = {
    # SUMMARY stores per-segment min/max.  Block granularity prunes far more
    # finely than whole-chunk min/max (chunks can be ~10-100x larger than
    # blocks), so it is the default; callers may override per index via the
    # ``granularity`` option (see ``SUMMARY_GRANULARITIES``).
    "summary": ("block",),
    "bucket": ("chunk", "block"),
    "partial": ("chunk", "block", "subblock"),
    "full": ("chunk", "block", "subblock"),
    "opsi": ("chunk", "block", "subblock"),
}

# Valid ``granularity`` values for SUMMARY indexes, coarsest to finest.
SUMMARY_GRANULARITIES = ("chunk", "block")


def _resolve_summary_levels(granularity: str | None) -> tuple[str, ...] | None:
    """Map a SUMMARY ``granularity`` to the level tuple, or ``None`` for default."""
    if granularity is None:
        return None
    if granularity not in SUMMARY_GRANULARITIES:
        raise ValueError(f"granularity must be one of {SUMMARY_GRANULARITIES}, got {granularity!r}")
    return (granularity,)


_IN_MEMORY_INDEXES: dict[int, dict] = {}
_IN_MEMORY_INDEX_FINALIZERS: dict[int, weakref.finalize] = {}
_PERSISTENT_INDEXES: dict[tuple[str, str | int], dict] = {}
# Records which array object owns the descriptor cached at a given
# ``(array_key, token)``.  In compact stores (.b2z/.b2d) every CTable column
# shares one urlpath, so ``_array_key`` collides across columns and a column's
# index store can be returned for a *different* column's predicate.  This map
# lets ``_descriptor_for_target`` reject a descriptor when the querying array is
# not the one the descriptor was registered for.  It is in-memory only and is
# never persisted to disk.
_DESCRIPTOR_OWNERS: dict[tuple, int] = {}
_DATA_CACHE: dict[tuple[int, str | None, str, str], np.ndarray] = {}
_SIDECAR_HANDLE_CACHE: dict[tuple[int, str | None, str, str], object] = {}

# ---------------------------------------------------------------------------
# Query-result cache constants and global state
# ---------------------------------------------------------------------------
QUERY_CACHE_VLMETA_KEY = "_blosc2_query_cache"
QUERY_CACHE_FORMAT_VERSION = 1
QUERY_CACHE_MAX_ENTRY_NBYTES = 65_536  # 64 KB of logical int64 positions per persistent entry
QUERY_CACHE_MAX_MEM_NBYTES = 131_072  # 128 KB for the in-process hot cache
QUERY_CACHE_MAX_PERSISTENT_NBYTES = 4 * 1024 * 1024  # 4 MB of logical int64 positions in the payload store


@dataclass(frozen=True, slots=True)
class _CompressedHotCoords:
    dtype: str
    nrows: int
    compressed: bool
    data: bytes

    @property
    def nbytes(self) -> int:
        return len(self.data)


# In-process hot cache: (array-scope, digest) -> compressed coordinate payload.
_HOT_CACHE: dict[tuple[tuple[str, str | int], str], _CompressedHotCoords] = {}
# Insertion-order list for LRU eviction.
_HOT_CACHE_ORDER: list[tuple[tuple[str, str | int], str]] = []
# Total bytes of arrays currently in the hot cache.
_HOT_CACHE_BYTES: int = 0
# Legacy query-cache sidecar handles: resolved urlpath -> open ObjectArray object.
# Query caches are hot-cache-only now, but we keep this state so invalidation can
# still drop stale artifacts produced by older versions.
_QUERY_CACHE_STORE_HANDLES: dict[str, object] = {}
# Cached mmap handles for data arrays used in full-query gather: urlpath -> NDArray.
_GATHER_MMAP_HANDLES: dict[str, object] = {}
# Last-seen on-disk fingerprint (mtime_ns, size) for persistent paths whose query
# handles/coordinates are cached above. Lets an in-place overwrite (same path, new
# contents) be detected and invalidated, not just an outright deletion.
_PERSISTENT_FINGERPRINTS: dict[str, tuple[int, int]] = {}
# Registry for index sidecar files stored inside a .b2z bundle.
# Maps absolute sidecar path -> (b2z_path, data_offset_in_zip).
# Populated by the storage layer so indexing code can open sidecars without
# extracting them to a temporary directory first.
_SIDECAR_ZIP_REGISTRY: dict[str, tuple[str, int]] = {}
# Remote CTable sidecars use the same readers as local sidecars.  The storage
# object owns the returned RemoteArray and unregisters the synthetic path when
# the table closes.
_SIDECAR_REMOTE_REGISTRY: dict[str, tuple[object, str]] = {}
_HOT_CACHE_GLOBAL_SCOPE = ("global", 0)

FULL_OOC_RUN_ITEMS = 10_000_000
FULL_OOC_MERGE_BUFFER_ITEMS = 500_000


def _sanitize_token(token: str) -> str:
    return re.sub(r"[^0-9A-Za-z_.-]+", "_", token)


def _cleanup_in_memory_store(key: int) -> None:
    _IN_MEMORY_INDEXES.pop(key, None)
    finalizer = _IN_MEMORY_INDEX_FINALIZERS.pop(key, None)
    if finalizer is not None:
        finalizer.detach()
    scope = ("memory", key)
    stale_data = [cache_key for cache_key in tuple(_DATA_CACHE) if cache_key[0] == scope]
    for cache_key in stale_data:
        _DATA_CACHE.pop(cache_key, None)
    stale_handles = [cache_key for cache_key in tuple(_SIDECAR_HANDLE_CACHE) if cache_key[0] == scope]
    for cache_key in stale_handles:
        _SIDECAR_HANDLE_CACHE.pop(cache_key, None)
    for owner_key in [owner_key for owner_key in tuple(_DESCRIPTOR_OWNERS) if owner_key[0] == scope]:
        _DESCRIPTOR_OWNERS.pop(owner_key, None)
    _hot_cache_clear(scope=("memory", key))


def evict_in_memory_index_cache(array: blosc2.NDArray) -> None:
    """Release process-wide index state for an array owned by a closing table."""
    _cleanup_in_memory_store(id(array))


def _persistent_cache_path_exists(path: str | int) -> bool:
    if not isinstance(path, str):
        return False
    path_obj = Path(path)
    return path_obj.exists() or path_obj.parent.exists()


def _purge_stale_persistent_caches() -> None:
    stale_scopes = {
        key
        for key in tuple(_PERSISTENT_INDEXES)
        if key[0] == "persistent" and not _persistent_cache_path_exists(key[1])
    }
    for key in stale_scopes:
        _PERSISTENT_INDEXES.pop(key, None)

    stale_data_keys = {
        key
        for key in tuple(_DATA_CACHE)
        if key[0][0] == "persistent" and not _persistent_cache_path_exists(key[0][1])
    }
    stale_scopes.update(key[0] for key in stale_data_keys)
    for key in stale_data_keys:
        _DATA_CACHE.pop(key, None)

    stale_handle_keys = {
        key
        for key in tuple(_SIDECAR_HANDLE_CACHE)
        if key[0][0] == "persistent" and not _persistent_cache_path_exists(key[0][1])
    }
    stale_scopes.update(key[0] for key in stale_handle_keys)
    for key in stale_handle_keys:
        _SIDECAR_HANDLE_CACHE.pop(key, None)

    stale_query_paths = [path for path in tuple(_QUERY_CACHE_STORE_HANDLES) if not Path(path).exists()]
    for path in stale_query_paths:
        _QUERY_CACHE_STORE_HANDLES.pop(path, None)

    stale_gather_paths = [path for path in tuple(_GATHER_MMAP_HANDLES) if not Path(path).exists()]
    for path in stale_gather_paths:
        _GATHER_MMAP_HANDLES.pop(path, None)

    stale_fingerprints = [path for path in tuple(_PERSISTENT_FINGERPRINTS) if not Path(path).exists()]
    for path in stale_fingerprints:
        _PERSISTENT_FINGERPRINTS.pop(path, None)

    for scope in stale_scopes:
        _hot_cache_clear(scope=scope)


def _file_fingerprint(path: str) -> tuple[int, int] | None:
    """Return a cheap change-detection fingerprint ``(mtime_ns, size)`` for *path*."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


def _drop_persistent_path_caches(raw_path: str, resolved: str) -> None:
    """Drop every process-global cache entry keyed by the persistent file *path*."""
    scope = ("persistent", resolved)
    _PERSISTENT_INDEXES.pop(scope, None)
    for cache in (_DATA_CACHE, _SIDECAR_HANDLE_CACHE):
        for key in [k for k in tuple(cache) if k[0] == scope]:
            cache.pop(key, None)
    _hot_cache_clear(scope=scope)
    for handles in (_QUERY_CACHE_STORE_HANDLES, _GATHER_MMAP_HANDLES):
        handles.pop(raw_path, None)
        handles.pop(resolved, None)


def _refresh_persistent_caches(path: str | None) -> None:
    """Invalidate cached handles/coordinates for *path* if its file changed on disk.

    Reuse of the process-global query caches is keyed by urlpath, and the entries are
    otherwise only dropped once their file is *deleted* (see
    :func:`_purge_stale_persistent_caches`).  A file that is overwritten in place (for
    instance re-uploaded with new contents at the same path) would therefore still be
    served from the stale mmap handle and coordinate cache of the previous file.

    Comparing the current ``(mtime_ns, size)`` against the fingerprint recorded when the
    caches were populated lets us detect that and drop the affected entries; they simply
    repopulate on the next query.
    """
    if not path:
        return
    raw_path = str(path)
    try:
        resolved = str(Path(raw_path).resolve())
    except OSError:
        return
    fingerprint = _file_fingerprint(resolved)
    if fingerprint is None:
        return
    previous = _PERSISTENT_FINGERPRINTS.get(resolved)
    if previous is not None and previous != fingerprint:
        _drop_persistent_path_caches(raw_path, resolved)
    _PERSISTENT_FINGERPRINTS[resolved] = fingerprint


def evict_cached_index_handles(root: str | None) -> None:
    """Drop cached sidecar handles/data for the persistent store at *root*.

    Index reads cache file-backed handles in process-global dicts for query
    reuse; they are normally only purged once their files are deleted, so a
    table closed but left on disk keeps its descriptors open — one per table,
    which exhausts the file-descriptor limit over a large session.  Closing a
    table calls this to pop (and thereby release) the handles it owns; the
    caches simply repopulate on the next query.
    """
    if not root:
        return
    try:
        resolved = str(Path(root).resolve())
    except Exception:
        return
    prefix = resolved + os.sep

    def _owned_scope(scope) -> bool:
        # scope is an _array_key: ("persistent", path) or ("memory", id).
        return (
            isinstance(scope, tuple)
            and len(scope) == 2
            and scope[0] == "persistent"
            and isinstance(scope[1], str)
            and (scope[1] == resolved or scope[1].startswith(prefix))
        )

    def _owned_path(path) -> bool:
        return isinstance(path, str) and (path == resolved or path.startswith(prefix))

    for cache in (_SIDECAR_HANDLE_CACHE, _DATA_CACHE, _HOT_CACHE):
        for key in [k for k in tuple(cache) if _owned_scope(k[0])]:
            cache.pop(key, None)
    for handles in (_QUERY_CACHE_STORE_HANDLES, _GATHER_MMAP_HANDLES):
        for path in [p for p in tuple(handles) if _owned_path(p)]:
            handles.pop(path, None)


def _open_sidecar_file(path: str, mmap_mode=None) -> blosc2.NDArray | blosc2.RemoteArray:
    """Open an index sidecar file, using zip-offset access when registered."""
    remote = _SIDECAR_REMOTE_REGISTRY.get(path)
    if remote is not None:
        storage, logical_key = remote
        return storage._open_array(logical_key)
    reg = _SIDECAR_ZIP_REGISTRY.get(path)
    if reg is not None:
        b2z_path, offset = reg
        from blosc2.schunk import process_opened_object

        return process_opened_object(
            blosc2.blosc2_ext.open(b2z_path, mode="r", offset=offset, mmap_mode=mmap_mode)
        )
    return blosc2.open(path, mode="r", mmap_mode=mmap_mode)


@dataclass(slots=True)
class IndexPlan:
    usable: bool
    reason: str
    descriptor: dict | None = None
    base: blosc2.NDArray | None = None
    target: dict | None = None
    field: str | None = None
    level: str | None = None
    segment_len: int | None = None
    candidate_units: np.ndarray | None = None
    total_units: int = 0
    selected_units: int = 0
    exact_positions: np.ndarray | None = None
    bucket_masks: np.ndarray | None = None
    bucket_len: int | None = None
    chunk_len: int | None = None
    block_len: int | None = None
    lower: object | None = None
    lower_inclusive: bool = True
    upper: object | None = None
    upper_inclusive: bool = True
    candidate_chunks: int = 0
    candidate_nav_segments: int = 0
    candidate_base_spans: int = 0
    lookup_path: str | None = None
    # Cross-column refinement: exact positions from one indexed column that
    # still need refinement against other predicates (different columns).
    partial_exact_positions: np.ndarray | None = None


@dataclass(slots=True)
class SegmentPredicatePlan:
    base: blosc2.NDArray
    candidate_units: np.ndarray
    descriptor: dict
    target: dict
    field: str | None
    level: str
    segment_len: int


@dataclass(slots=True)
class ExactPredicatePlan:
    base: blosc2.NDArray
    descriptor: dict
    target: dict
    field: str | None
    lower: object | None = None
    lower_inclusive: bool = True
    upper: object | None = None
    upper_inclusive: bool = True


@dataclass(slots=True)
class SortedRun:
    values_path: Path
    positions_path: Path
    length: int


@dataclass(slots=True)
class TempRunTracker:
    current_disk_bytes: int = 0
    peak_disk_bytes: int = 0
    total_written_bytes: int = 0


@dataclass(slots=True)
class OrderedIndexPlan:
    usable: bool
    reason: str
    descriptor: dict | None = None
    base: blosc2.NDArray | None = None
    field: str | None = None
    order_fields: list[str | None] | None = None
    total_rows: int = 0
    selected_rows: int = 0
    secondary_refinement: bool = False
    filter_positions: np.ndarray | None = None


@dataclass(frozen=True, slots=True)
class IndexComponent:
    label: str
    category: str
    name: str
    path: str | None


def _default_index_store() -> dict:
    return {"version": INDEX_FORMAT_VERSION, "indexes": {}}


def _array_key(array: blosc2.NDArray) -> tuple[str, str | int]:
    if _is_persistent_array(array):
        return ("persistent", str(Path(array.urlpath).resolve()))
    return ("memory", id(array))


def _register_descriptor_owner(array: blosc2.NDArray, token: str) -> None:
    """Record that *array* owns the descriptor cached at ``(_array_key, token)``.

    Called when a CTable injects a column's index descriptor into the shared
    (urlpath-keyed) persistent store, so that :func:`_descriptor_for_target` can
    later tell that descriptor apart from a sibling column whose ``_array_key``
    collides.
    """
    _DESCRIPTOR_OWNERS[(_array_key(array), token)] = id(array)


def _field_token(field: str | None) -> str:
    return "__self__" if field is None else field


def _target_token(target: dict) -> str:
    source = target.get("source")
    if source == "field":
        return _field_token(target.get("field"))
    if source == "expression":
        digest = hashlib.sha1(target["expression_key"].encode("utf-8")).hexdigest()[:12]
        return f"__expr__{digest}"
    raise ValueError(f"unsupported index target source {source!r}")


def _copy_nested_dict(value: dict | None) -> dict | None:
    if value is None:
        return None
    copied = value.copy()
    for key, item in list(copied.items()):
        if isinstance(item, dict):
            copied[key] = item.copy()
    return copied


def _copy_descriptor(descriptor: dict) -> dict:
    copied = descriptor.copy()
    if descriptor.get("cparams") is not None:
        copied["cparams"] = descriptor["cparams"].copy()
    copied["levels"] = _copy_nested_dict(descriptor.get("levels"))
    if descriptor.get("target") is not None:
        copied["target"] = descriptor["target"].copy()
    if descriptor.get("bucket") is not None:
        copied["bucket"] = descriptor["bucket"].copy()
    if descriptor.get("partial") is not None:
        copied["partial"] = descriptor["partial"].copy()
    if descriptor.get("full") is not None:
        copied["full"] = descriptor["full"].copy()
        if "runs" in copied["full"]:
            copied["full"]["runs"] = [run.copy() for run in copied["full"]["runs"]]
    if descriptor.get("opsi") is not None:
        copied["opsi"] = descriptor["opsi"].copy()
    return copied


def _descriptor_for_token(array: blosc2.NDArray, token: str) -> dict:
    descriptor = _load_store(array)["indexes"].get(token)
    if descriptor is None:
        raise KeyError("index not found")
    return descriptor


def _copy_descriptor_for_token(array: blosc2.NDArray, token: str) -> dict:
    return _copy_descriptor(_descriptor_for_token(array, token))


def _is_persistent_array(array: blosc2.NDArray) -> bool:
    return not isinstance(array, blosc2.RemoteArray) and getattr(array, "urlpath", None) is not None


def _tmpdir_for_array(array: blosc2.NDArray) -> str | None:
    """Return a directory on the same filesystem as *array* for temp files.

    When the array is backed by a file on disk we place temporaries next
    to it so that they share the same filesystem.  This avoids hitting
    size limits on ``/tmp`` (commonly a tmpfs with only a few GB).
    For in-memory arrays we fall back to the system default (``None``).
    """
    urlpath = getattr(array, "urlpath", None)
    if urlpath is not None:
        return str(Path(urlpath).resolve().parent)
    return None


def _resolve_full_index_tmpdir(array: blosc2.NDArray, tmpdir: str | None) -> str | None:
    """Resolve the workspace for temporary files used by OOC sorted index builds.

    An explicit ``tmpdir`` wins. Otherwise, persistent arrays default to the
    directory that stores the array so temporary sidecars stay on the same
    filesystem. In-memory arrays fall back to the system temporary directory.
    """
    if tmpdir is not None:
        return tmpdir
    return _tmpdir_for_array(array)


def _load_store(array: blosc2.NDArray) -> dict:
    _purge_stale_persistent_caches()
    if _is_persistent_array(array):
        key = _array_key(array)
        cached = _PERSISTENT_INDEXES.get(key)
        if cached is not None:
            return cached
        try:
            store = array.schunk.vlmeta[INDEXES_VLMETA_KEY]
        except KeyError:
            store = _default_index_store()
        if not isinstance(store, dict):
            store = _default_index_store()
        store.setdefault("version", INDEX_FORMAT_VERSION)
        store.setdefault("indexes", {})
        _PERSISTENT_INDEXES[key] = store
        return store

    key = id(array)
    cached = _IN_MEMORY_INDEXES.get(key)
    if cached is not None:
        return cached
    store = _default_index_store()
    _IN_MEMORY_INDEXES[key] = store
    _IN_MEMORY_INDEX_FINALIZERS[key] = weakref.finalize(array, _cleanup_in_memory_store, key)
    return store


def _may_have_indexes(array: blosc2.NDArray) -> bool:
    """Cheap pre-check for :func:`mark_indexes_stale`, which runs after every write.

    Resolving a persistent array's store costs ``realpath()`` and ``stat()`` calls on its
    file, and on NFS each ``stat()`` of a file with buffered writes first pushes them to
    the server: a synchronous round trip per ``__setitem__``. A file whose vlmeta has no
    index store, in a process that caches no store with indexes either, has nothing to
    mark.
    """
    if not _is_persistent_array(array):
        return True
    if any(store.get("indexes") for store in tuple(_PERSISTENT_INDEXES.values())):
        return True
    return INDEXES_VLMETA_KEY in array.schunk.vlmeta


def _save_store(array: blosc2.NDArray, store: dict) -> None:
    store.setdefault("version", INDEX_FORMAT_VERSION)
    store.setdefault("indexes", {})
    if _is_persistent_array(array):
        _PERSISTENT_INDEXES[_array_key(array)] = store
        array.schunk.vlmeta[INDEXES_VLMETA_KEY] = store
    else:
        key = id(array)
        _IN_MEMORY_INDEXES[key] = store
        _IN_MEMORY_INDEX_FINALIZERS.setdefault(key, weakref.finalize(array, _cleanup_in_memory_store, key))


# ---------------------------------------------------------------------------
# Stage 1 – Query cache: metadata helpers and container plumbing
# ---------------------------------------------------------------------------


def _query_cache_payload_path(array: blosc2.NDArray) -> str:
    """Return the path for the persistent query-cache ObjectArray payload store."""
    path, root = _sanitize_sidecar_root(array.urlpath)
    return str(path.with_name(f"{root}.__query_cache__.b2frame"))


def _query_cache_owner(array: blosc2.NDArray) -> blosc2.NDArray:
    owner = getattr(array, "ndarr", None)
    return owner if owner is not None else array


def _ensure_in_memory_array_finalizer(array: blosc2.NDArray) -> None:
    if _is_persistent_array(array):
        return
    key = id(array)
    _IN_MEMORY_INDEX_FINALIZERS.setdefault(key, weakref.finalize(array, _cleanup_in_memory_store, key))


def _query_cache_scope(array: blosc2.NDArray) -> tuple[str, str | int]:
    owner = _query_cache_owner(array)
    _ensure_in_memory_array_finalizer(owner)
    return _array_key(owner)


def _default_query_cache_catalog(payload_path: str) -> dict:
    return {
        "version": QUERY_CACHE_FORMAT_VERSION,
        "payload_ref": {"kind": "urlpath", "version": 1, "urlpath": payload_path},
        "max_entry_nbytes": QUERY_CACHE_MAX_ENTRY_NBYTES,
        "max_mem_nbytes": QUERY_CACHE_MAX_MEM_NBYTES,
        "max_persistent_nbytes": QUERY_CACHE_MAX_PERSISTENT_NBYTES,
        "persistent_nbytes": 0,
        "next_slot": 0,
        "entries": {},
    }


def _normalize_query_cache_catalog(catalog: dict) -> dict:
    """Ensure the prototype query-cache catalog has the current nbytes schema."""
    if not isinstance(catalog, dict):
        return _default_query_cache_catalog("")
    catalog.setdefault("version", QUERY_CACHE_FORMAT_VERSION)
    catalog.setdefault("payload_ref", {"kind": "urlpath", "version": 1, "urlpath": ""})
    catalog.setdefault("max_entry_nbytes", QUERY_CACHE_MAX_ENTRY_NBYTES)
    catalog.setdefault("max_mem_nbytes", QUERY_CACHE_MAX_MEM_NBYTES)
    catalog.setdefault("max_persistent_nbytes", QUERY_CACHE_MAX_PERSISTENT_NBYTES)
    catalog.setdefault("persistent_nbytes", 0)
    catalog.setdefault("next_slot", 0)
    catalog.setdefault("entries", {})
    return catalog


def _load_query_cache_catalog(array: blosc2.NDArray) -> dict | None:
    """Return ``None`` because query caches are intentionally not persisted."""
    return None


def _save_query_cache_catalog(array: blosc2.NDArray, catalog: dict) -> None:
    """No-op: query caches are intentionally not persisted."""
    return


def _open_query_cache_store(array: blosc2.NDArray, *, create: bool = False):
    """Return ``None`` because query caches are intentionally not persisted."""
    return


def _close_query_cache_store(path: str) -> None:
    """Drop a cached ObjectArray handle for *path*."""
    _QUERY_CACHE_STORE_HANDLES.pop(path, None)


# ---------------------------------------------------------------------------
# Stage 2 – Cache key normalization
# ---------------------------------------------------------------------------


def _normalize_query_descriptor(
    expression: str,
    tokens: list[str],
    order: list[str] | None,
) -> dict:
    """Build a canonical, order-stable query descriptor for cache keying."""
    try:
        normalized_expr = ast.unparse(ast.parse(expression, mode="eval"))
    except Exception:
        normalized_expr = expression
    return {
        "version": QUERY_CACHE_FORMAT_VERSION,
        "kind": "indices",
        "tokens": sorted(tokens),
        "expr": normalized_expr,
        "order": list(order) if order is not None else None,
    }


def _query_cache_digest(descriptor: dict) -> str:
    """Return a 32-character hex digest for *descriptor*."""
    import json

    canonical = json.dumps(descriptor, sort_keys=True, separators=(",", ":"))
    return hashlib.blake2b(canonical.encode(), digest_size=16).hexdigest()


# ---------------------------------------------------------------------------
# Stage 3 – Payload encode/decode and hot/persistent cache helpers
# ---------------------------------------------------------------------------


def _encode_coords_payload(coords: np.ndarray) -> dict:
    """Encode a coordinate array as a compact msgpack-safe mapping."""
    if coords.size == 0:
        dtype = np.dtype("<u4")
    else:
        dtype = np.dtype("<u4") if coords.max() <= np.iinfo(np.uint32).max else np.dtype("<u8")
    return {
        "version": QUERY_CACHE_FORMAT_VERSION,
        "dtype": dtype.str,
        "nrows": len(coords),
        "data": coords.astype(dtype).tobytes(),
    }


def _decode_coords_payload(payload: dict) -> np.ndarray:
    """Reconstruct a coordinate array from a cached payload mapping."""
    return np.frombuffer(payload["data"], dtype=np.dtype(payload["dtype"])).copy()


def _hot_cache_key(
    digest: str, scope: tuple[str, str | int] | None = None
) -> tuple[tuple[str, str | int], str]:
    return (_HOT_CACHE_GLOBAL_SCOPE if scope is None else scope, digest)


def _compress_hot_coords(coords: np.ndarray) -> _CompressedHotCoords:
    payload = _encode_coords_payload(np.asarray(coords))
    raw = payload["data"]
    compressed = False
    data = raw
    if len(raw) != 0:
        dtype = np.dtype(payload["dtype"])
        candidate = blosc2.compress2(raw, typesize=dtype.itemsize, codec=blosc2.Codec.LZ4, clevel=5)
        if len(candidate) < len(raw):
            data = candidate
            compressed = True
    return _CompressedHotCoords(
        dtype=payload["dtype"], nrows=int(payload["nrows"]), compressed=compressed, data=data
    )


def _decompress_hot_coords(entry: _CompressedHotCoords) -> np.ndarray:
    dtype = np.dtype(entry.dtype)
    if entry.nrows == 0:
        return np.empty((0,), dtype=dtype)
    raw = blosc2.decompress2(entry.data) if entry.compressed else entry.data
    return np.frombuffer(raw, dtype=dtype, count=entry.nrows).copy()


def _hot_cache_get(digest: str, scope: tuple[str, str | int] | None = None) -> np.ndarray | None:
    """Return the cached coordinate array for *digest*, or ``None``."""
    key = _hot_cache_key(digest, scope)
    entry = _HOT_CACHE.get(key)
    if entry is None:
        return None
    # Move to most-recently-used position.
    with contextlib.suppress(ValueError):
        _HOT_CACHE_ORDER.remove(key)
    _HOT_CACHE_ORDER.append(key)
    return _decompress_hot_coords(entry)


def _hot_cache_put(digest: str, coords: np.ndarray, scope: tuple[str, str | int] | None = None) -> None:
    """Insert *coords* into the hot cache, evicting LRU entries if needed."""
    global _HOT_CACHE_BYTES
    key = _hot_cache_key(digest, scope)
    entry = _compress_hot_coords(coords)
    entry_bytes = entry.nbytes
    if entry_bytes > QUERY_CACHE_MAX_MEM_NBYTES:
        # Single entry too large; skip.
        return
    # If already present, remove old accounting first.
    if key in _HOT_CACHE:
        _HOT_CACHE_BYTES -= _HOT_CACHE[key].nbytes
        with contextlib.suppress(ValueError):
            _HOT_CACHE_ORDER.remove(key)
    # Evict LRU entries until there is room.
    while _HOT_CACHE_ORDER and _HOT_CACHE_BYTES + entry_bytes > QUERY_CACHE_MAX_MEM_NBYTES:
        oldest = _HOT_CACHE_ORDER.pop(0)
        evicted = _HOT_CACHE.pop(oldest, None)
        if evicted is not None:
            _HOT_CACHE_BYTES -= evicted.nbytes
    _HOT_CACHE[key] = entry
    _HOT_CACHE_ORDER.append(key)
    _HOT_CACHE_BYTES += entry_bytes


def _hot_cache_clear(scope: tuple[str, str | int] | None = None) -> None:
    """Clear all in-process hot cache entries for *scope* (or all scopes)."""
    global _HOT_CACHE_BYTES
    if scope is not None:
        keys = [key for key in tuple(_HOT_CACHE) if key[0] == scope]
        for key in keys:
            _HOT_CACHE_BYTES -= _HOT_CACHE.pop(key).nbytes
        _HOT_CACHE_ORDER[:] = [key for key in list(_HOT_CACHE_ORDER) if key[0] != scope]
        return
    _HOT_CACHE.clear()
    _HOT_CACHE_ORDER.clear()
    _HOT_CACHE_BYTES = 0


def _persistent_cache_lookup(array: blosc2.NDArray, digest: str) -> np.ndarray | None:
    """Return ``None`` because query caches are intentionally not persisted."""
    return None


def _query_cache_entry_nbytes(coords: np.ndarray) -> int:
    """Return the logical int64 position bytes used for persistent budget accounting."""
    return int(np.asarray(coords).size) * np.dtype(np.int64).itemsize


def _reset_persistent_query_cache_catalog(array: blosc2.NDArray, catalog: dict | None = None) -> dict:
    """Drop persistent cache storage and return a fresh empty catalog preserving limits."""
    payload_path = _query_cache_payload_path(array)
    _close_query_cache_store(payload_path)
    blosc2.remove_urlpath(payload_path)

    fresh = _default_query_cache_catalog(payload_path)
    if catalog is not None:
        fresh["max_entry_nbytes"] = int(catalog.get("max_entry_nbytes", QUERY_CACHE_MAX_ENTRY_NBYTES))
        fresh["max_mem_nbytes"] = int(catalog.get("max_mem_nbytes", QUERY_CACHE_MAX_MEM_NBYTES))
        fresh["max_persistent_nbytes"] = int(
            catalog.get("max_persistent_nbytes", QUERY_CACHE_MAX_PERSISTENT_NBYTES)
        )
    _save_query_cache_catalog(array, fresh)
    return fresh


def _persistent_cache_insert(
    array: blosc2.NDArray,
    digest: str,
    coords: np.ndarray,
    query_descriptor: dict,
) -> bool:
    """Return ``False`` because query caches are intentionally not persisted."""
    return False


# ---------------------------------------------------------------------------
# Stage 5 – Query cache invalidation
# ---------------------------------------------------------------------------


def _invalidate_query_cache(array: blosc2.NDArray) -> None:
    """Drop the entire query cache for *array* (persistent file + hot cache)."""
    scope = _query_cache_scope(array)
    if not _is_persistent_array(array):
        _hot_cache_clear(scope=scope)
        return
    payload_path = _query_cache_payload_path(array)
    _close_query_cache_store(payload_path)
    blosc2.remove_urlpath(payload_path)
    with contextlib.suppress(KeyError, Exception):
        del array.schunk.vlmeta[QUERY_CACHE_VLMETA_KEY]
    _hot_cache_clear(scope=scope)
    # Drop any cached mmap handle for this array's data file so a re-opened or
    # extended array is not served from a stale mapping.
    urlpath = getattr(array, "urlpath", None)
    if urlpath is not None:
        _GATHER_MMAP_HANDLES.pop(str(urlpath), None)


# ---------------------------------------------------------------------------
# Public helper: cached coordinate lookup (used by lazyexpr.py integration)
# ---------------------------------------------------------------------------


def query_cache_tokens(array, operands) -> list[str] | None:
    """Include field bindings, and never cache across independently mutable arrays."""
    owner = _query_cache_owner(array)
    if type(owner) is not blosc2.NDArray:
        return None
    tokens = [SELF_TARGET_NAME]
    for name, value in operands.items():
        if value is owner or name == "_where_x":
            continue
        if type(value) is not blosc2.NDField or value.ndarr is not owner:
            return None
        if name != value.field:
            tokens.append(f"{name}:{value.field}")
    return tokens


def get_cached_coords(
    array: blosc2.NDArray,
    expression: str,
    tokens: list[str] | None,
    order: list[str] | None,
) -> np.ndarray | None:
    """Return cached coordinates for *expression*/*tokens*/*order*, or ``None``."""
    if tokens is None:
        return None
    owner = _query_cache_owner(array)
    scope = _query_cache_scope(owner)
    # Drop stale coordinates if the underlying file was overwritten in place.
    if _is_persistent_array(owner):
        _refresh_persistent_caches(getattr(owner, "urlpath", None))
    descriptor = _normalize_query_descriptor(expression, tokens, order)
    digest = _query_cache_digest(descriptor)
    return _hot_cache_get(digest, scope=scope)


def store_cached_coords(
    array: blosc2.NDArray,
    expression: str,
    tokens: list[str] | None,
    order: list[str] | None,
    coords: np.ndarray,
) -> None:
    """Store *coords* in the in-process hot cache only."""
    if tokens is None:
        return
    owner = _query_cache_owner(array)
    scope = _query_cache_scope(owner)
    descriptor = _normalize_query_descriptor(expression, tokens, order)
    digest = _query_cache_digest(descriptor)
    _hot_cache_put(digest, coords, scope=scope)


def _supported_index_dtype(dtype: np.dtype) -> bool:
    return np.dtype(dtype).kind in {"b", "i", "u", "f", "m", "M", "S", "U"}


def _field_target_descriptor(field: str | None) -> dict:
    return {"source": "field", "field": field}


def _expression_target_descriptor(expression: str, expression_key: str, dependencies: list[str]) -> dict:
    return {
        "source": "expression",
        "expression": expression,
        "expression_key": expression_key,
        "dependencies": list(dependencies),
    }


def _target_field(target: dict) -> str | None:
    return target.get("field") if target.get("source") == "field" else None


def _field_dtype(array: blosc2.NDArray, field: str | None) -> np.dtype:
    if field is None:
        return np.dtype(array.dtype)
    if array.dtype.fields is None:
        raise TypeError("field indexes require a structured dtype")
    if field not in array.dtype.fields:
        raise ValueError(f"field {field!r} is not present in the dtype")
    return np.dtype(array.dtype.fields[field][0])


def _validate_index_target(array: blosc2.NDArray, field: str | None) -> np.dtype:
    if not isinstance(array, blosc2.NDArray):
        raise TypeError("indexes are only supported on NDArray")
    if array.ndim != 1:
        raise ValueError("indexes are only supported on 1-D NDArray objects")
    dtype = _field_dtype(array, field)
    if not _supported_index_dtype(dtype):
        raise TypeError(f"dtype {dtype} is not supported by the current index engine")
    return dtype


def _normalize_index_kind(kind: blosc2.IndexKind | str) -> str:
    if isinstance(kind, enum.Enum):
        kind = kind.value
    if kind not in SEGMENT_LEVELS_BY_KIND:
        raise NotImplementedError(f"unsupported index kind {kind!r}")
    return kind


def _normalize_build_mode(build: str) -> str:
    if build not in {"auto", "memory", "ooc"}:
        raise ValueError("build must be one of 'auto', 'memory', or 'ooc'")
    return build


def _normalize_full_build_method(method: str | None) -> str:
    if method is None:
        return "global-sort"
    if method != "global-sort":
        raise ValueError("full index method must be 'global-sort'; use kind=IndexKind.OPSI for OPSI indexes")
    return method


def _field_name_exists(array: blosc2.NDArray, field: str | None) -> bool:
    return field is not None and array.dtype.fields is not None and field in array.dtype.fields


def _normalize_create_index_target(
    array: blosc2.NDArray,
    field: str | None,
    expression: str | None,
    operands: dict | None,
) -> tuple[dict, np.dtype]:
    if field is not None and expression is not None:
        raise ValueError("field and expression are mutually exclusive")

    if expression is not None:
        if operands is None:
            operands = array.fields if array.dtype.fields is not None else {"value": array}
        base, target, dtype = _normalize_expression_target(expression, operands)
        if base is not array:
            raise ValueError(
                "expression index operands must resolve to the same array passed to create_index()"
            )
        return target, dtype

    if operands is not None:
        raise ValueError("operands can only be provided together with expression")

    if _field_name_exists(array, field):
        return _field_target_descriptor(field), _validate_index_target(array, field)

    if field is not None:
        base_operands = array.fields if array.dtype.fields is not None else {"value": array}
        base, target, dtype = _normalize_expression_target(field, base_operands)
        if base is not array:
            raise ValueError(
                "expression index operands must resolve to the same array passed to create_index()"
            )
        return target, dtype

    return _field_target_descriptor(None), _validate_index_target(array, None)


class _OperandCanonicalizer(ast.NodeTransformer):
    def __init__(self, operands: dict):
        self.operands = operands
        self.base: blosc2.NDArray | None = None
        self.dependencies: list[str] = []
        self.valid = True

    def visit_Name(self, node: ast.Name) -> ast.AST:
        operand = self.operands.get(node.id)
        if operand is None:
            return node
        target = _operand_target(operand)
        if target is None:
            self.valid = False
            return node
        base, field = target
        if self.base is None:
            self.base = base
        elif self.base is not base:
            self.valid = False
            return node
        canonical = SELF_TARGET_NAME if field is None else field
        self.dependencies.append(canonical)
        return ast.copy_location(ast.Name(id=canonical, ctx=node.ctx), node)


def _normalize_expression_node(
    node: ast.AST, operands: dict
) -> tuple[blosc2.NDArray, str, list[str]] | None:
    canonicalizer = _OperandCanonicalizer(operands)
    normalized = canonicalizer.visit(
        ast.fix_missing_locations(ast.parse(ast.unparse(node), mode="eval")).body
    )
    if not canonicalizer.valid or canonicalizer.base is None or not canonicalizer.dependencies:
        return None
    dependencies = list(dict.fromkeys(canonicalizer.dependencies))
    return canonicalizer.base, ast.unparse(normalized), dependencies


def _normalize_expression_target(expression: str, operands: dict) -> tuple[blosc2.NDArray, dict, np.dtype]:
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError("expression is not valid Python syntax") from exc

    normalized = _normalize_expression_node(tree.body, operands)
    if normalized is None:
        raise ValueError("expression indexes require operands from a single 1-D NDArray target")
    base, expression_key, dependencies = normalized
    if base.ndim != 1:
        raise ValueError("expression indexes are only supported on 1-D NDArray objects")
    target = _expression_target_descriptor(expression, expression_key, dependencies)
    sample_stop = min(int(base.shape[0]), max(1, int(base.blocks[0]) if base.blocks else 1))
    sample = _slice_values_for_target(base, target, 0, sample_stop)
    dtype = np.dtype(sample.dtype)
    if sample.ndim != 1:
        raise ValueError("expression indexes require expressions returning a 1-D scalar stream")
    if not _supported_index_dtype(dtype):
        raise TypeError(f"dtype {dtype} is not supported by the current index engine")
    return base, target, dtype


def _sanitize_sidecar_root(urlpath: str | Path) -> tuple[Path, str]:
    path = Path(urlpath)
    suffix = "".join(path.suffixes)
    root = path.name[: -len(suffix)] if suffix else path.name
    return path, root


def _sidecar_path(array: blosc2.NDArray, token: str, kind: str, name: str) -> str:
    path, root = _sanitize_sidecar_root(array.urlpath)
    # Drop redundant kind prefix when category == kind (e.g. "summary.block" under kind="summary").
    if name.startswith(f"{kind}."):
        name = name[len(kind) + 1 :]
    # Omit __self__ token: it is the common case (self-indexed column) and adds no information.
    token_part = f".{_sanitize_token(token)}" if token != SELF_TARGET_NAME else ""
    # CTable index anchors use "_anchor" as a placeholder; the _indexes/{col}/ directory
    # already identifies the column, so no prefix is needed in the filename.
    # For standalone NDArray indexes the root.__index__ prefix avoids collisions with sibling files.
    if root == "_anchor":
        return str(path.parent / f"{kind}{token_part}.{name}.b2nd")
    return str(path.parent / f"{root}.__index__{token_part}.{kind}.{name}.b2nd")


def _segment_len(array: blosc2.NDArray, level: str) -> int:
    if level == "chunk":
        return int(array.chunks[0])
    if level == "block":
        return int(array.blocks[0])
    if level == "subblock":
        return max(1, int(array.blocks[0]) // 8)
    raise ValueError(f"unknown level {level!r}")


def _data_cache_key(array: blosc2.NDArray, token: str, category: str, name: str):
    return (_array_key(array), token, category, name)


def _clear_cached_data(array: blosc2.NDArray, token: str) -> None:
    prefix = (_array_key(array), token)
    keys = [key for key in tuple(_DATA_CACHE) if key[:2] == prefix]
    for key in keys:
        _DATA_CACHE.pop(key, None)
    handle_keys = [key for key in tuple(_SIDECAR_HANDLE_CACHE) if key[:2] == prefix]
    for key in handle_keys:
        _SIDECAR_HANDLE_CACHE.pop(key, None)


def _sidecar_handle_cache_key(
    array: blosc2.NDArray, token: str, category: str, name: str, path: str | None = None
):
    return (_array_key(array), token, category, name, path)


def _sidecar_storage_category(category: str) -> str:
    return category.removesuffix("_handle")


def _invalidate_sidecar_cache_entries(array: blosc2.NDArray, token: str, category: str, name: str) -> None:
    """Drop cached data/handles for a sidecar before replacing its storage."""
    storage_category = _sidecar_storage_category(category)
    categories = {storage_category, f"{storage_category}_handle"}
    for cache_category in categories:
        _DATA_CACHE.pop(_data_cache_key(array, token, cache_category, name), None)
        prefix = _sidecar_handle_cache_key(array, token, cache_category, name)
        for key in [k for k in tuple(_SIDECAR_HANDLE_CACHE) if k[:4] == prefix[:4]]:
            _SIDECAR_HANDLE_CACHE.pop(key, None)


def _open_sidecar_handle(array: blosc2.NDArray, token: str, category: str, name: str, path: str | None):
    _purge_stale_persistent_caches()
    cache_key = _sidecar_handle_cache_key(array, token, category, name, path)
    cached = _SIDECAR_HANDLE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    if path is None:
        storage_category = _sidecar_storage_category(category)
        legacy = _SIDECAR_HANDLE_CACHE.get(_sidecar_handle_cache_key(array, token, storage_category, name))
        if legacy is not None:
            _SIDECAR_HANDLE_CACHE[cache_key] = legacy
            return legacy
        legacy = _DATA_CACHE.get(_data_cache_key(array, token, storage_category, name))
        if legacy is None:
            raise RuntimeError("sidecar handle path is not available")
        handle = legacy if isinstance(legacy, blosc2.NDArray) else blosc2.asarray(np.asarray(legacy))
    else:
        handle = _open_sidecar_file(path, _INDEX_MMAP_MODE)
    _SIDECAR_HANDLE_CACHE[cache_key] = handle
    return handle


def _operands_for_dependencies(values: np.ndarray, dependencies: list[str]) -> dict[str, np.ndarray]:
    operands = {}
    for dependency in dependencies:
        if dependency == SELF_TARGET_NAME:
            operands[dependency] = values
        else:
            operands[dependency] = values[dependency]
    return operands


def _values_from_numpy_target(values: np.ndarray, target: dict) -> np.ndarray:
    if target["source"] == "field":
        field = target.get("field")
        return values if field is None else values[field]
    if target["source"] == "expression":
        from .lazyexpr import evaluate_chunk

        result = evaluate_chunk(
            target["expression_key"], _operands_for_dependencies(values, target["dependencies"])
        )
        return np.asarray(result)
    raise ValueError(f"unsupported index target source {target['source']!r}")


def _values_for_target(array: blosc2.NDArray, target: dict) -> np.ndarray:
    return _slice_values_for_target(array, target, 0, int(array.shape[0]))


def _slice_values_for_target(array: blosc2.NDArray, target: dict, start: int, stop: int) -> np.ndarray:
    return _values_from_numpy_target(array[start:stop], target)


def _summary_dtype(dtype: np.dtype) -> np.dtype:
    return np.dtype([("min", dtype), ("max", dtype), ("flags", np.uint8)])


def _boundary_dtype(dtype: np.dtype) -> np.dtype:
    return np.dtype([("start", dtype), ("end", dtype)])


def _compute_segment_summaries(values, dtype, segment_len, valid=None):
    return blosc2.blosc2_ext._index_summaries(values, [segment_len], _summary_dtype(dtype), valid=valid)[0]


def _compute_sorted_boundaries(values, dtype, segment_len):
    return blosc2.blosc2_ext._index_summaries(
        values, [segment_len], _boundary_dtype(dtype), sorted_keys=True
    )[0]


def _store_chunk_boundaries(values, chunk_id, segment_len, nsegments, chunks, segments, stored=None):
    """Pad the last row with its final segment, as required by the chunk-local layout."""
    first, row = blosc2.blosc2_ext._index_summaries(
        values, [len(values), segment_len], chunks.dtype, sorted_keys=True
    )
    if stored is not None and stored is not values:
        first = _compute_sorted_boundaries(stored, stored.dtype, len(stored))
    chunks[chunk_id] = first[0]
    start = chunk_id * nsegments
    segments[start : start + len(row)] = row
    if len(row) < nsegments:
        segments[start + len(row) : start + nsegments] = row[-1]


class _ExpressionIndexReader:
    """Bind the existing expression evaluator as a bounded source for summary builds."""

    ndim = 1

    def __init__(self, array, target, dtype):
        self.array, self.target = array, target
        self.shape, self.dtype = array.shape, np.dtype(dtype)

    def __getitem__(self, item):
        return _slice_values_for_target(self.array, self.target, item.start, item.stop)


def _summarize_levels(source, dtype, segment_lens, validity):
    valid, sentinel = validity if isinstance(validity, tuple) else (validity, None)
    outputs = blosc2.blosc2_ext._index_summaries(
        source, tuple(segment_lens.values()), _summary_dtype(dtype), valid=valid, sentinel=sentinel
    )
    return dict(zip(segment_lens, outputs, strict=True))


def _store_array_sidecar(
    array: blosc2.NDArray,
    token: str,
    kind: str,
    category: str,
    name: str,
    data: np.ndarray,
    persistent: bool,
    *,
    chunks: tuple[int, ...] | None = None,
    blocks: tuple[int, ...] | None = None,
    cparams: dict | None = None,
) -> dict:
    cache_key = _data_cache_key(array, token, category, name)
    handle_cache_key = _sidecar_handle_cache_key(array, token, category, name)
    _invalidate_sidecar_cache_entries(array, token, category, name)
    if persistent:
        path = _sidecar_path(array, token, kind, f"{category}.{name}")
        blosc2.remove_urlpath(path)
        kwargs = {"urlpath": path, "mode": "w"}
        if chunks is not None:
            kwargs["chunks"] = chunks
        if blocks is not None:
            kwargs["blocks"] = blocks
        if cparams is not None:
            kwargs["cparams"] = cparams
        # Do not retain writable persistent handles in the process-wide cache.
        # They keep native resources alive after index construction and can
        # accumulate badly across tests on macOS/Python 3.14.
        handle = blosc2.asarray(data, **kwargs)
        del handle
        _DATA_CACHE.pop(cache_key, None)
    else:
        path = None
        kwargs = {}
        if chunks is not None:
            kwargs["chunks"] = chunks
        if blocks is not None:
            kwargs["blocks"] = blocks
        if cparams is not None:
            kwargs["cparams"] = cparams
        handle_data = np.array(data, copy=True) if isinstance(data, np.memmap) else data
        handle = blosc2.asarray(handle_data, **kwargs)
        _SIDECAR_HANDLE_CACHE[handle_cache_key] = handle
        _DATA_CACHE.pop(cache_key, None)
    return {"path": path, "dtype": data.dtype.descr if data.dtype.fields else data.dtype.str}


def _create_persistent_sidecar_handle(
    array: blosc2.NDArray,
    token: str,
    kind: str,
    category: str,
    name: str,
    length: int,
    dtype: np.dtype,
    *,
    chunks: tuple[int, ...] | None = None,
    blocks: tuple[int, ...] | None = None,
    cparams: dict | None = None,
) -> tuple[blosc2.NDArray | None, dict]:
    _invalidate_sidecar_cache_entries(array, token, category, name)
    path = _sidecar_path(array, token, kind, f"{category}.{name}")
    blosc2.remove_urlpath(path)
    kwargs = {"urlpath": path, "mode": "w"}
    if chunks is not None:
        kwargs["chunks"] = chunks
    if blocks is not None:
        kwargs["blocks"] = blocks
    if cparams is not None:
        kwargs["cparams"] = cparams
    if length == 0:
        handle = blosc2.asarray(np.empty(0, dtype=dtype), **kwargs)
        del handle
        return None, {"path": path, "dtype": dtype.descr if dtype.fields else dtype.str}
    handle = blosc2.empty((length,), dtype=dtype, **kwargs)
    return handle, {"path": path, "dtype": dtype.descr if dtype.fields else dtype.str}


def _normalize_index_cparams(cparams) -> blosc2.CParams | None:
    if cparams is None:
        return None
    if isinstance(cparams, blosc2.CParams):
        return cparams
    return blosc2.CParams(**cparams)


def _plain_index_cparams(cparams: dict | blosc2.CParams | None) -> dict | None:
    if cparams is None:
        return None

    def _plain_value(value):
        if isinstance(value, enum.Enum):
            return value.value
        if isinstance(value, dict):
            return {key: _plain_value(item) for key, item in value.items()}
        if isinstance(value, list | tuple):
            return type(value)(_plain_value(item) for item in value)
        return value

    if isinstance(cparams, blosc2.CParams):
        cparams = asdict(cparams)
    else:
        cparams = cparams.copy()
    return {key: _plain_value(value) for key, value in cparams.items()}


def _load_array_sidecar(
    array: blosc2.NDArray, token: str, category: str, name: str, path: str | None = None
) -> np.ndarray:
    cache_key = _data_cache_key(array, token, category, name)
    cached = _DATA_CACHE.get(cache_key)
    if cached is not None:
        return cached
    handle = _SIDECAR_HANDLE_CACHE.get(_sidecar_handle_cache_key(array, token, category, name, path))
    if handle is None:
        raise RuntimeError("in-memory index metadata is missing from the current process")
    data = _read_sidecar_span(handle, 0, int(handle.shape[0]))
    _DATA_CACHE[cache_key] = data
    return data


def _build_levels_descriptor(
    array: blosc2.NDArray,
    target: dict,
    token: str,
    kind: str,
    dtype: np.dtype,
    values: np.ndarray,
    persistent: bool,
    cparams: dict | None = None,
    summary_levels: tuple[str, ...] | None = None,
    validity: tuple | Callable | None = None,
) -> dict:
    levels = {}
    levels_to_build = summary_levels if summary_levels is not None else SEGMENT_LEVELS_BY_KIND[kind]
    segment_lens = {level: _segment_len(array, level) for level in levels_to_build}
    all_summaries = _summarize_levels(values, dtype, segment_lens, validity)
    for level, segment_len in segment_lens.items():
        summaries = all_summaries[level]
        sidecar = _store_array_sidecar(
            array, token, kind, "summary", level, summaries, persistent, cparams=cparams
        )
        levels[level] = {
            "segment_len": segment_len,
            "nsegments": len(summaries),
            "path": sidecar["path"],
            "dtype": sidecar["dtype"],
        }
    return levels


def _build_levels_descriptor_ooc(
    array: blosc2.NDArray,
    target: dict,
    token: str,
    kind: str,
    dtype: np.dtype,
    persistent: bool,
    cparams: dict | None = None,
    summary_levels: tuple[str, ...] | None = None,
    precomputed_summaries: dict[str, np.ndarray] | None = None,
    validity: tuple | Callable | None = None,
) -> dict:
    size = int(array.shape[0])
    summary_dtype = _summary_dtype(dtype)
    levels_to_build = summary_levels if summary_levels is not None else SEGMENT_LEVELS_BY_KIND[kind]
    segment_lens = {level: _segment_len(array, level) for level in levels_to_build}
    nsegments_total = {level: math.ceil(size / slen) for level, slen in segment_lens.items()}
    # Precomputed extrema are valid only when built with the same validity policy.
    use_precomputed = (
        validity is None
        and precomputed_summaries is not None
        and all(
            level in precomputed_summaries
            and precomputed_summaries[level].dtype == summary_dtype
            and len(precomputed_summaries[level]) == nsegments_total[level]
            for level in levels_to_build
        )
    )
    if use_precomputed:
        all_summaries = {
            level: np.ascontiguousarray(precomputed_summaries[level]) for level in levels_to_build
        }
    elif levels_to_build:
        source = getattr(array, "_col_array", array)
        field = target.get("field")
        if target["source"] == "expression":
            source = _ExpressionIndexReader(array, target, dtype)
        elif field is not None:
            source = source.fields[field]
        all_summaries = _summarize_levels(source, dtype, segment_lens, validity)

    levels = {}
    for level in levels_to_build:
        sidecar = _store_array_sidecar(
            array, token, kind, "summary", level, all_summaries[level], persistent, cparams=cparams
        )
        levels[level] = {
            "segment_len": segment_lens[level],
            "nsegments": nsegments_total[level],
            "path": sidecar["path"],
            "dtype": sidecar["dtype"],
        }
    return levels


def _sidecar_storage_geometry(
    path: str | None, fallback_chunk_len: int, fallback_block_len: int
) -> tuple[int, int]:
    if path is None:
        return fallback_chunk_len, fallback_block_len
    sidecar = _open_sidecar_file(path, _INDEX_MMAP_MODE)
    return int(sidecar.chunks[0]), int(sidecar.blocks[0])


def _rebuild_full_navigation_sidecars(
    array: blosc2.NDArray,
    token: str,
    kind: str,
    full: dict,
    sorted_values: np.ndarray,
    persistent: bool,
    cparams: dict | None = None,
) -> None:
    chunk_len, block_len = _sidecar_storage_geometry(
        full.get("values_path"),
        int(full.get("sidecar_chunk_len", array.chunks[0])),
        int(full.get("sidecar_block_len", array.blocks[0])),
    )
    l1, l2 = blosc2.blosc2_ext._index_summaries(
        sorted_values, [chunk_len, block_len], _boundary_dtype(sorted_values.dtype), sorted_keys=True
    )
    l1_sidecar = _store_array_sidecar(array, token, kind, "full_nav", "l1", l1, persistent, cparams=cparams)
    l2_sidecar = _store_array_sidecar(array, token, kind, "full_nav", "l2", l2, persistent, cparams=cparams)
    full["l1_path"] = l1_sidecar["path"]
    full["l2_path"] = l2_sidecar["path"]
    full["sidecar_chunk_len"] = int(chunk_len)
    full["sidecar_block_len"] = int(block_len)


def _rebuild_full_navigation_sidecars_from_path(
    array: blosc2.NDArray,
    token: str,
    kind: str,
    full: dict,
    values_path: str,
    dtype: np.dtype,
    length: int,
    persistent: bool,
    cparams: dict | None = None,
) -> None:
    chunk_len, block_len = _sidecar_storage_geometry(values_path, int(array.chunks[0]), int(array.blocks[0]))
    handle = _open_sidecar_file(values_path, _INDEX_MMAP_MODE)
    l1, l2 = blosc2.blosc2_ext._index_summaries(
        handle, [chunk_len, block_len], _boundary_dtype(dtype), count=length, sorted_keys=True
    )
    l1_sidecar = _store_array_sidecar(array, token, kind, "full_nav", "l1", l1, persistent, cparams=cparams)
    l2_sidecar = _store_array_sidecar(array, token, kind, "full_nav", "l2", l2, persistent, cparams=cparams)
    full["l1_path"] = l1_sidecar["path"]
    full["l2_path"] = l2_sidecar["path"]
    full["sidecar_chunk_len"] = int(chunk_len)
    full["sidecar_block_len"] = int(block_len)
    full["l1_dtype"] = l1_sidecar["dtype"]
    full["l2_dtype"] = l2_sidecar["dtype"]


def _rebuild_full_navigation_sidecars_from_handle(
    array: blosc2.NDArray,
    token: str,
    kind: str,
    full: dict,
    values_handle,
    dtype: np.dtype,
    length: int,
    persistent: bool,
    cparams: dict | None = None,
) -> None:
    chunk_len = int(values_handle.chunks[0]) if hasattr(values_handle, "chunks") else int(array.chunks[0])
    block_len = int(values_handle.blocks[0]) if hasattr(values_handle, "blocks") else int(array.blocks[0])
    l1, l2 = blosc2.blosc2_ext._index_summaries(
        values_handle, [chunk_len, block_len], _boundary_dtype(dtype), count=length, sorted_keys=True
    )
    l1_sidecar = _store_array_sidecar(array, token, kind, "full_nav", "l1", l1, persistent, cparams=cparams)
    l2_sidecar = _store_array_sidecar(array, token, kind, "full_nav", "l2", l2, persistent, cparams=cparams)
    full["l1_path"] = l1_sidecar["path"]
    full["l2_path"] = l2_sidecar["path"]
    full["sidecar_chunk_len"] = int(chunk_len)
    full["sidecar_block_len"] = int(block_len)
    full["l1_dtype"] = l1_sidecar["dtype"]
    full["l2_dtype"] = l2_sidecar["dtype"]


def _stream_copy_sidecar_array(
    source_path: Path | str,
    dest_path: Path | str,
    length: int,
    dtype: np.dtype,
    chunks: tuple[int, ...],
    blocks: tuple[int, ...],
    cparams: dict | None = None,
) -> None:
    source = blosc2.open(str(source_path), mode="r", mmap_mode=_INDEX_MMAP_MODE)
    blosc2.remove_urlpath(str(dest_path))
    kwargs = {"chunks": chunks, "blocks": blocks, "urlpath": str(dest_path), "mode": "w"}
    if cparams is not None:
        kwargs["cparams"] = cparams
    dest = blosc2.empty((length,), dtype=dtype, **kwargs)
    blosc2.blosc2_ext._store_view(source, dest)
    del source, dest


def _full_sidecar_geometry(array: blosc2.NDArray, optlevel: int) -> tuple[tuple[int], tuple[int], int]:
    chunk_multiplier = _index_chunk_multiplier_for_optlevel(optlevel)
    block_len = int(array.blocks[0])
    chunk_len = _opsi_storage_chunk_len(int(array.chunks[0]), block_len, chunk_multiplier)
    return (chunk_len,), (block_len,), chunk_multiplier


def _stream_copy_temp_run_to_full_sidecars(
    array: blosc2.NDArray,
    token: str,
    kind: str,
    full: dict,
    run: SortedRun,
    dtype: np.dtype,
    persistent: bool,
    tracker: TempRunTracker | None = None,
    cparams: dict | None = None,
    optlevel: int = 5,
) -> None:
    if not persistent:
        raise ValueError("temp-run streaming only supports persistent runs")

    values_path = _sidecar_path(array, token, kind, "full.values")
    positions_path = _sidecar_path(array, token, kind, "full.positions")
    sidecar_chunks, sidecar_blocks, chunk_multiplier = _full_sidecar_geometry(array, optlevel)
    _remove_sidecar_path(values_path)
    _remove_sidecar_path(positions_path)
    _stream_copy_sidecar_array(
        run.values_path,
        values_path,
        run.length,
        dtype,
        sidecar_chunks,
        sidecar_blocks,
        cparams,
    )
    _stream_copy_sidecar_array(
        run.positions_path,
        positions_path,
        run.length,
        np.dtype(np.int64),
        sidecar_chunks,
        sidecar_blocks,
        cparams,
    )
    _tracker_register_delete(tracker, run.values_path, run.positions_path)
    run.values_path.unlink(missing_ok=True)
    run.positions_path.unlink(missing_ok=True)
    full["values_path"] = values_path
    full["positions_path"] = positions_path
    full["chunk_multiplier"] = chunk_multiplier
    full["runs"] = []
    full["next_run_id"] = 0
    _rebuild_full_navigation_sidecars_from_path(
        array, token, kind, full, values_path, dtype, run.length, persistent, cparams
    )


def _keysort_values_with_positions(values: np.ndarray, start: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Return values sorted with original/global positions carried in lockstep."""
    keys, positions, _ = blosc2.blosc2_ext._index_order(values, first=start, workers=_index_build_threads())
    return keys, positions


def _build_full_descriptor(
    array: blosc2.NDArray,
    token: str,
    kind: str,
    values: np.ndarray,
    persistent: bool,
    cparams: dict | None = None,
    optlevel: int = 5,
) -> dict:
    sorted_values, positions = _keysort_values_with_positions(values)
    sidecar_chunks, sidecar_blocks, chunk_multiplier = _full_sidecar_geometry(array, optlevel)
    values_sidecar = _store_array_sidecar(
        array,
        token,
        kind,
        "full",
        "values",
        sorted_values,
        persistent,
        chunks=sidecar_chunks,
        blocks=sidecar_blocks,
        cparams=cparams,
    )
    positions_sidecar = _store_array_sidecar(
        array,
        token,
        kind,
        "full",
        "positions",
        positions,
        persistent,
        chunks=sidecar_chunks,
        blocks=sidecar_blocks,
        cparams=cparams,
    )
    full = {
        "values_path": values_sidecar["path"],
        "positions_path": positions_sidecar["path"],
        "chunk_multiplier": chunk_multiplier,
        "sidecar_chunk_len": sidecar_chunks[0],
        "sidecar_block_len": sidecar_blocks[0],
        "runs": [],
        "next_run_id": 0,
    }
    _rebuild_full_navigation_sidecars(array, token, kind, full, sorted_values, persistent, cparams)
    return full


def _position_dtype(max_value: int) -> np.dtype:
    if max_value <= np.iinfo(np.uint8).max:
        return np.dtype(np.uint8)
    if max_value <= np.iinfo(np.uint16).max:
        return np.dtype(np.uint16)
    if max_value <= np.iinfo(np.uint32).max:
        return np.dtype(np.uint32)
    return np.dtype(np.uint64)


def _resolve_ooc_mode(kind: str, build: str) -> bool:
    if kind not in {"summary", "bucket", "partial", "full", "opsi"}:
        return False
    build = _normalize_build_mode(build)
    return build != "memory"


def _build_partial_descriptor(
    array: blosc2.NDArray,
    token: str,
    kind: str,
    values: np.ndarray,
    optlevel: int,
    persistent: bool,
    cparams: dict | None = None,
) -> dict:
    chunk_multiplier = _index_chunk_multiplier_for_optlevel(optlevel)
    chunk_len = int(array.chunks[0]) * chunk_multiplier
    nav_segment_len, nav_segment_divisor = _partial_nav_segment_len(
        int(array.blocks[0]), chunk_len, optlevel
    )
    sorted_values, positions, offsets, l2, _ = _build_chunk_sorted_payload(
        values, chunk_len, nav_segment_len, cparams
    )
    l1 = _compute_sorted_boundaries(sorted_values, np.dtype(values.dtype), chunk_len)
    partial = _chunk_index_payload_storage(
        array,
        token,
        kind,
        "partial",
        "values",
        sorted_values,
        "positions",
        positions,
        offsets,
        l1,
        l2,
        persistent,
        chunk_len,
        nav_segment_len,
        cparams,
    )
    partial["position_dtype"] = positions.dtype.str
    partial["nav_segment_divisor"] = nav_segment_divisor
    partial["chunk_multiplier"] = chunk_multiplier
    return partial


def _segment_row_count(chunk_len: int, nav_segment_len: int) -> int:
    return max(1, math.ceil(chunk_len / nav_segment_len))


def _chunk_offsets(size: int, chunk_len: int) -> np.ndarray:
    nchunks = math.ceil(size / chunk_len)
    offsets = np.empty(nchunks + 1, dtype=np.int64)
    offsets[0] = 0
    if nchunks == 0:
        return offsets
    offsets[1:] = np.minimum(np.arange(1, nchunks + 1, dtype=np.int64) * chunk_len, size)
    return offsets


def _index_build_threads(cparams: dict | blosc2.CParams | None = None) -> int:
    if blosc2.IS_WASM:
        return 1
    forced = os.getenv("BLOSC2_INDEX_BUILD_THREADS")
    configured = cparams.nthreads if isinstance(cparams, blosc2.CParams) else (cparams or {}).get("nthreads")
    requested = forced if forced is not None else configured
    try:
        return min(32767, max(1, int(blosc2.nthreads if requested is None else requested)))
    except (TypeError, ValueError):
        return 1


def _partial_nav_segment_divisor(optlevel: int) -> int:
    if optlevel <= 1:
        return 1
    if optlevel <= 3:
        return 2
    if optlevel <= 6:
        return 4
    if optlevel == 9:
        return 16
    return 8


def _partial_nav_segment_len(block_len: int, chunk_len: int, optlevel: int) -> tuple[int, int]:
    divisor = min(block_len, _partial_nav_segment_divisor(int(optlevel)))
    max_segments_per_chunk = 2048
    chunk_floor = max(1, math.ceil(int(chunk_len) / max_segments_per_chunk))
    return max(1, block_len // divisor, chunk_floor), divisor


def _build_chunk_sorted_payload(
    values: np.ndarray,
    chunk_len: int,
    nav_segment_len: int,
    cparams: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.dtype]:
    size = values.shape[0]
    nchunks = math.ceil(size / chunk_len)
    position_dtype = _position_dtype(chunk_len - 1)
    offsets = np.empty(nchunks + 1, dtype=np.int64)
    offsets[0] = 0
    sorted_values = np.empty_like(values)
    positions = np.empty(size, dtype=position_dtype)
    l1 = np.empty(nchunks, dtype=_boundary_dtype(values.dtype))
    nsegments_per_chunk = _segment_row_count(chunk_len, nav_segment_len)
    l2 = np.empty(nchunks * nsegments_per_chunk, dtype=_boundary_dtype(values.dtype))

    cursor = 0
    thread_count = _index_build_threads(cparams)
    for chunk_id in range(nchunks):
        start = chunk_id * chunk_len
        stop = min(start + chunk_len, size)
        chunk = values[start:stop]
        chunk_size = stop - start
        next_cursor = cursor + chunk_size
        chunk_sorted, chunk_positions = _sort_chunk_intra_chunk(
            chunk, position_dtype, thread_count=thread_count
        )
        sorted_values[cursor:next_cursor] = chunk_sorted
        positions[cursor:next_cursor] = chunk_positions
        offsets[chunk_id + 1] = next_cursor
        _store_chunk_boundaries(chunk_sorted, chunk_id, nav_segment_len, nsegments_per_chunk, l1, l2)
        cursor = next_cursor

    return sorted_values, positions, offsets, l2, position_dtype


def _sort_chunk_intra_chunk(
    chunk: np.ndarray,
    position_dtype: np.dtype,
    *,
    thread_count: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    workers = _index_build_threads() if thread_count is None else thread_count
    values, positions, _ = blosc2.blosc2_ext._index_order(chunk, workers=workers)
    return values, positions.astype(position_dtype, copy=False)


def _build_partial_chunk_payloads_intra_chunk(
    array: blosc2.NDArray,
    target: dict,
    dtype: np.dtype,
    chunk_len: int,
    nav_segment_len: int,
    cparams: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    size = int(array.shape[0])
    nchunks = math.ceil(size / chunk_len)
    position_dtype = _position_dtype(chunk_len - 1)
    sorted_values = np.empty(size, dtype=dtype)
    positions = np.empty(size, dtype=position_dtype)
    offsets = np.empty(nchunks + 1, dtype=np.int64)
    offsets[0] = 0
    l1 = np.empty(nchunks, dtype=_boundary_dtype(dtype))
    nsegments_per_chunk = _segment_row_count(chunk_len, nav_segment_len)
    l2 = np.empty(nchunks * nsegments_per_chunk, dtype=_boundary_dtype(dtype))
    cursor = 0
    thread_count = _index_build_threads(cparams)

    for chunk_id in range(nchunks):
        start = chunk_id * chunk_len
        stop = min(start + chunk_len, size)
        chunk_sorted, local_positions = _sort_chunk_intra_chunk(
            _slice_values_for_target(array, target, start, stop), position_dtype, thread_count=thread_count
        )
        chunk_size = stop - start
        next_cursor = cursor + chunk_size
        sorted_values[cursor:next_cursor] = chunk_sorted
        positions[cursor:next_cursor] = local_positions
        offsets[chunk_id + 1] = next_cursor
        _store_chunk_boundaries(chunk_sorted, chunk_id, nav_segment_len, nsegments_per_chunk, l1, l2)
        cursor = next_cursor

    return sorted_values, positions, offsets, l1, l2


def _chunk_index_payload_storage(
    array: blosc2.NDArray,
    token: str,
    kind: str,
    category: str,
    payload_name: str,
    payload: np.ndarray,
    aux_name: str,
    aux_payload: np.ndarray,
    offsets: np.ndarray,
    l1: np.ndarray,
    l2: np.ndarray,
    persistent: bool,
    chunk_len: int,
    nav_segment_len: int,
    cparams: dict | None = None,
) -> dict:
    nsegments_per_chunk = _segment_row_count(chunk_len, nav_segment_len)
    payload_sidecar = _store_array_sidecar(
        array,
        token,
        kind,
        category,
        payload_name,
        payload,
        persistent,
        chunks=(chunk_len,),
        blocks=(nav_segment_len,),
        cparams=cparams,
    )
    aux_sidecar = _store_array_sidecar(
        array,
        token,
        kind,
        category,
        aux_name,
        aux_payload,
        persistent,
        chunks=(chunk_len,),
        blocks=(nav_segment_len,),
        cparams=cparams,
    )
    offsets_sidecar = _store_array_sidecar(
        array, token, kind, category, "offsets", offsets, persistent, cparams=cparams
    )
    l1_sidecar = _store_array_sidecar(
        array, token, kind, f"{category}_nav", "l1", l1, persistent, cparams=cparams
    )
    l2_sidecar = _store_array_sidecar(
        array,
        token,
        kind,
        f"{category}_nav",
        "l2",
        l2,
        persistent,
        chunks=(nsegments_per_chunk,),
        blocks=(min(nsegments_per_chunk, max(1, nsegments_per_chunk)),),
        cparams=cparams,
    )
    return {
        "layout": "chunk-local-v1",
        "chunk_len": chunk_len,
        "nav_segment_len": nav_segment_len,
        "nsegments_per_chunk": nsegments_per_chunk,
        "values_path": payload_sidecar["path"],
        f"{aux_name}_path": aux_sidecar["path"],
        "offsets_path": offsets_sidecar["path"],
        "l1_path": l1_sidecar["path"],
        "l2_path": l2_sidecar["path"],
    }


def _prepare_chunk_index_payload_sidecars(
    array: blosc2.NDArray,
    token: str,
    kind: str,
    category: str,
    payload_name: str,
    payload_dtype: np.dtype,
    aux_name: str,
    aux_dtype: np.dtype,
    size: int,
    chunk_len: int,
    nav_segment_len: int,
    cparams: dict | None = None,
) -> tuple[blosc2.NDArray | None, dict, blosc2.NDArray | None, dict]:
    payload_handle, payload_sidecar = _create_persistent_sidecar_handle(
        array,
        token,
        kind,
        category,
        payload_name,
        size,
        payload_dtype,
        chunks=(chunk_len,),
        blocks=(nav_segment_len,),
        cparams=cparams,
    )
    aux_handle, aux_sidecar = _create_persistent_sidecar_handle(
        array,
        token,
        kind,
        category,
        aux_name,
        size,
        aux_dtype,
        chunks=(chunk_len,),
        blocks=(nav_segment_len,),
        cparams=cparams,
    )
    return payload_handle, payload_sidecar, aux_handle, aux_sidecar


def _finalize_chunk_index_payload_storage(
    array: blosc2.NDArray,
    token: str,
    kind: str,
    category: str,
    aux_name: str,
    offsets: np.ndarray,
    l1: np.ndarray,
    l2: np.ndarray,
    payload_sidecar: dict,
    aux_sidecar: dict,
    chunk_len: int,
    nav_segment_len: int,
    cparams: dict | None = None,
) -> dict:
    nsegments_per_chunk = _segment_row_count(chunk_len, nav_segment_len)
    offsets_sidecar = _store_array_sidecar(
        array, token, kind, category, "offsets", offsets, True, cparams=cparams
    )
    l1_sidecar = _store_array_sidecar(array, token, kind, f"{category}_nav", "l1", l1, True, cparams=cparams)
    l2_sidecar = _store_array_sidecar(
        array,
        token,
        kind,
        f"{category}_nav",
        "l2",
        l2,
        True,
        chunks=(nsegments_per_chunk,),
        blocks=(min(nsegments_per_chunk, max(1, nsegments_per_chunk)),),
        cparams=cparams,
    )
    return {
        "layout": "chunk-local-v1",
        "chunk_len": chunk_len,
        "nav_segment_len": nav_segment_len,
        "nsegments_per_chunk": nsegments_per_chunk,
        "values_path": payload_sidecar["path"],
        f"{aux_name}_path": aux_sidecar["path"],
        "offsets_path": offsets_sidecar["path"],
        "l1_path": l1_sidecar["path"],
        "l2_path": l2_sidecar["path"],
    }


def _build_partial_descriptor_ooc(
    array: blosc2.NDArray,
    target: dict,
    token: str,
    kind: str,
    dtype: np.dtype,
    optlevel: int,
    persistent: bool,
    cparams: dict | None = None,
) -> dict:
    if persistent:
        size = int(array.shape[0])
        chunk_multiplier = _index_chunk_multiplier_for_optlevel(optlevel)
        chunk_len = int(array.chunks[0]) * chunk_multiplier
        nav_segment_len, nav_segment_divisor = _partial_nav_segment_len(
            int(array.blocks[0]), chunk_len, optlevel
        )
        nchunks = math.ceil(size / chunk_len)
        position_dtype = _position_dtype(chunk_len - 1)
        offsets = np.empty(nchunks + 1, dtype=np.int64)
        offsets[0] = 0
        l1 = np.empty(nchunks, dtype=_boundary_dtype(dtype))
        nsegments_per_chunk = _segment_row_count(chunk_len, nav_segment_len)
        l2 = np.empty(nchunks * nsegments_per_chunk, dtype=_boundary_dtype(dtype))
        values_handle = positions_handle = None
        values_sidecar = positions_sidecar = None
        try:
            values_handle, values_sidecar, positions_handle, positions_sidecar = (
                _prepare_chunk_index_payload_sidecars(
                    array,
                    token,
                    kind,
                    "partial",
                    "values",
                    dtype,
                    "positions",
                    position_dtype,
                    size,
                    chunk_len,
                    nav_segment_len,
                    cparams,
                )
            )
            cursor = 0
            for chunk_id in range(nchunks):
                start = chunk_id * chunk_len
                stop = min(start + chunk_len, size)
                chunk_size = stop - start
                next_cursor = cursor + chunk_size
                chunk_sorted, local_positions = _sort_chunk_intra_chunk(
                    _slice_values_for_target(array, target, start, stop), position_dtype
                )
                if values_handle is not None:
                    values_handle[cursor:next_cursor] = chunk_sorted
                if positions_handle is not None:
                    positions_handle[cursor:next_cursor] = local_positions
                offsets[chunk_id + 1] = next_cursor
                _store_chunk_boundaries(chunk_sorted, chunk_id, nav_segment_len, nsegments_per_chunk, l1, l2)
                cursor = next_cursor
            del values_handle, positions_handle
            partial = _finalize_chunk_index_payload_storage(
                array,
                token,
                kind,
                "partial",
                "positions",
                offsets,
                l1,
                l2,
                values_sidecar,
                positions_sidecar,
                chunk_len,
                nav_segment_len,
                cparams,
            )
        except Exception:
            if values_sidecar is not None:
                _remove_sidecar_path(values_sidecar["path"])
            if positions_sidecar is not None:
                _remove_sidecar_path(positions_sidecar["path"])
            raise
        partial["position_dtype"] = position_dtype.str
        partial["nav_segment_divisor"] = nav_segment_divisor
        partial["chunk_multiplier"] = chunk_multiplier
        return partial

    chunk_multiplier = _index_chunk_multiplier_for_optlevel(optlevel)
    chunk_len = int(array.chunks[0]) * chunk_multiplier
    nav_segment_len, nav_segment_divisor = _partial_nav_segment_len(
        int(array.blocks[0]), chunk_len, optlevel
    )
    sorted_values, positions, offsets, l1, l2 = _build_partial_chunk_payloads_intra_chunk(
        array, target, dtype, chunk_len, nav_segment_len, cparams
    )
    partial = _chunk_index_payload_storage(
        array,
        token,
        kind,
        "partial",
        "values",
        sorted_values,
        "positions",
        positions,
        offsets,
        l1,
        l2,
        persistent,
        chunk_len,
        nav_segment_len,
        cparams,
    )
    partial["position_dtype"] = positions.dtype.str
    partial["nav_segment_divisor"] = nav_segment_divisor
    partial["chunk_multiplier"] = chunk_multiplier
    return partial


def _bucket_value_lossy_bits(dtype: np.dtype, optlevel: int) -> int:
    dtype = np.dtype(dtype)
    if dtype.kind in {"i", "u"} or dtype == np.dtype(np.float32) or dtype == np.dtype(np.float64):
        max_bits = dtype.itemsize
    else:
        return 0
    return min(max(0, 9 - int(optlevel)), max_bits)


def _build_bucket_chunk_payloads_intra_chunk(
    array: blosc2.NDArray,
    target: dict,
    dtype: np.dtype,
    chunk_len: int,
    nav_segment_len: int,
    value_lossy_bits: int,
    bucket_len: int,
    bucket_dtype: np.dtype,
    cparams: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    size = int(array.shape[0])
    nchunks = math.ceil(size / chunk_len)
    offsets = np.empty(nchunks + 1, dtype=np.int64)
    offsets[0] = 0
    sorted_values = np.empty(size, dtype=dtype)
    bucket_positions = np.empty(size, dtype=bucket_dtype)
    l1 = np.empty(nchunks, dtype=_boundary_dtype(dtype))
    nsegments_per_chunk = _segment_row_count(chunk_len, nav_segment_len)
    l2 = np.empty(nchunks * nsegments_per_chunk, dtype=_boundary_dtype(dtype))
    position_dtype = _position_dtype(chunk_len - 1)
    cursor = 0
    thread_count = _index_build_threads(cparams)

    for chunk_id in range(nchunks):
        start = chunk_id * chunk_len
        stop = min(start + chunk_len, size)
        chunk_sorted, local_positions = _sort_chunk_intra_chunk(
            _slice_values_for_target(array, target, start, stop), position_dtype, thread_count=thread_count
        )
        chunk_size = stop - start
        next_cursor = cursor + chunk_size
        stored_chunk_sorted = chunk_sorted
        if value_lossy_bits > 0:
            stored_chunk_sorted = blosc2.blosc2_ext._index_quantize(chunk_sorted, value_lossy_bits)
        sorted_values[cursor:next_cursor] = stored_chunk_sorted
        bucket_positions[cursor:next_cursor] = (local_positions // bucket_len).astype(
            bucket_dtype, copy=False
        )
        offsets[chunk_id + 1] = next_cursor
        _store_chunk_boundaries(
            chunk_sorted, chunk_id, nav_segment_len, nsegments_per_chunk, l1, l2, stored_chunk_sorted
        )
        cursor = next_cursor

    return sorted_values, bucket_positions, offsets, l1, l2


def _build_bucket_descriptor(
    array: blosc2.NDArray,
    token: str,
    kind: str,
    values: np.ndarray,
    optlevel: int,
    persistent: bool,
    cparams: dict | None = None,
) -> dict:
    chunk_multiplier = _index_chunk_multiplier_for_optlevel(optlevel)
    chunk_len = int(array.chunks[0]) * chunk_multiplier
    nav_segment_len = int(array.blocks[0])
    bucket_len = max(1, math.ceil(nav_segment_len / 64))
    bucket_count = math.ceil(chunk_len / bucket_len)
    value_lossy_bits = _bucket_value_lossy_bits(values.dtype, optlevel)
    sorted_values, positions, offsets, l2, _ = _build_chunk_sorted_payload(
        values, chunk_len, nav_segment_len, cparams
    )
    if value_lossy_bits > 0:
        sorted_values = blosc2.blosc2_ext._index_quantize(sorted_values, value_lossy_bits)
    bucket_dtype = _position_dtype(bucket_count - 1)
    bucket_positions = (positions // bucket_len).astype(bucket_dtype, copy=False)
    l1 = _compute_sorted_boundaries(sorted_values, np.dtype(sorted_values.dtype), chunk_len)
    bucket = _chunk_index_payload_storage(
        array,
        token,
        kind,
        "bucket",
        "values",
        sorted_values,
        "bucket_positions",
        bucket_positions,
        offsets,
        l1,
        l2,
        persistent,
        chunk_len,
        nav_segment_len,
        cparams,
    )
    bucket["bucket_count"] = bucket_count
    bucket["bucket_len"] = bucket_len
    bucket["chunk_multiplier"] = chunk_multiplier
    bucket["value_lossy_bits"] = value_lossy_bits
    bucket["bucket_dtype"] = bucket_positions.dtype.str
    return bucket


def _build_bucket_descriptor_ooc(
    array: blosc2.NDArray,
    target: dict,
    token: str,
    kind: str,
    dtype: np.dtype,
    optlevel: int,
    persistent: bool,
    cparams: dict | None = None,
) -> dict:
    chunk_multiplier = _index_chunk_multiplier_for_optlevel(optlevel)
    chunk_len = int(array.chunks[0]) * chunk_multiplier
    nav_segment_len = int(array.blocks[0])
    bucket_len = max(1, math.ceil(nav_segment_len / 64))
    bucket_count = math.ceil(chunk_len / bucket_len)
    value_lossy_bits = _bucket_value_lossy_bits(dtype, optlevel)
    bucket_dtype = _position_dtype(bucket_count - 1)

    if persistent:
        # Streaming path: write directly into sidecars chunk by chunk so that
        # we never allocate full-row-count payload arrays in RAM.
        size = int(array.shape[0])
        nchunks = math.ceil(size / chunk_len)
        nsegments_per_chunk = _segment_row_count(chunk_len, nav_segment_len)
        position_dtype = _position_dtype(chunk_len - 1)
        thread_count = _index_build_threads(cparams)

        offsets = np.empty(nchunks + 1, dtype=np.int64)
        offsets[0] = 0
        l1 = np.empty(nchunks, dtype=_boundary_dtype(dtype))
        l2 = np.empty(nchunks * nsegments_per_chunk, dtype=_boundary_dtype(dtype))

        values_handle = bucket_handle = None
        values_sidecar = bucket_sidecar = None
        try:
            values_handle, values_sidecar, bucket_handle, bucket_sidecar = (
                _prepare_chunk_index_payload_sidecars(
                    array,
                    token,
                    kind,
                    "bucket",
                    "values",
                    dtype,
                    "bucket_positions",
                    bucket_dtype,
                    size,
                    chunk_len,
                    nav_segment_len,
                    cparams,
                )
            )
            cursor = 0
            for chunk_id in range(nchunks):
                start = chunk_id * chunk_len
                stop = min(start + chunk_len, size)
                chunk_size = stop - start
                next_cursor = cursor + chunk_size
                chunk_sorted, local_positions = _sort_chunk_intra_chunk(
                    _slice_values_for_target(array, target, start, stop),
                    position_dtype,
                    thread_count=thread_count,
                )
                stored_chunk_sorted = chunk_sorted
                if value_lossy_bits > 0:
                    stored_chunk_sorted = blosc2.blosc2_ext._index_quantize(chunk_sorted, value_lossy_bits)
                if values_handle is not None:
                    values_handle[cursor:next_cursor] = stored_chunk_sorted
                if bucket_handle is not None:
                    bucket_handle[cursor:next_cursor] = (local_positions // bucket_len).astype(
                        bucket_dtype, copy=False
                    )
                offsets[chunk_id + 1] = next_cursor
                _store_chunk_boundaries(
                    chunk_sorted, chunk_id, nav_segment_len, nsegments_per_chunk, l1, l2, stored_chunk_sorted
                )
                cursor = next_cursor
            del values_handle, bucket_handle
            bucket = _finalize_chunk_index_payload_storage(
                array,
                token,
                kind,
                "bucket",
                "bucket_positions",
                offsets,
                l1,
                l2,
                values_sidecar,
                bucket_sidecar,
                chunk_len,
                nav_segment_len,
                cparams,
            )
        except Exception:
            if values_sidecar is not None:
                _remove_sidecar_path(values_sidecar["path"])
            if bucket_sidecar is not None:
                _remove_sidecar_path(bucket_sidecar["path"])
            raise
        bucket["bucket_count"] = bucket_count
        bucket["bucket_len"] = bucket_len
        bucket["chunk_multiplier"] = chunk_multiplier
        bucket["value_lossy_bits"] = value_lossy_bits
        bucket["bucket_dtype"] = bucket_dtype.str
        return bucket

    # Non-persistent path: full staging in RAM is acceptable.
    sorted_values, bucket_positions, offsets, l1, l2 = _build_bucket_chunk_payloads_intra_chunk(
        array,
        target,
        dtype,
        chunk_len,
        nav_segment_len,
        value_lossy_bits,
        bucket_len,
        bucket_dtype,
        cparams,
    )
    bucket = _chunk_index_payload_storage(
        array,
        token,
        kind,
        "bucket",
        "values",
        sorted_values,
        "bucket_positions",
        bucket_positions,
        offsets,
        l1,
        l2,
        persistent,
        chunk_len,
        nav_segment_len,
        cparams,
    )
    bucket["bucket_count"] = bucket_count
    bucket["bucket_len"] = bucket_len
    bucket["chunk_multiplier"] = chunk_multiplier
    bucket["value_lossy_bits"] = value_lossy_bits
    bucket["bucket_dtype"] = bucket_positions.dtype.str
    return bucket


def _temp_run_storage_geometry(
    length: int, dtype: np.dtype, buffer_items: int
) -> tuple[tuple[int], tuple[int]]:
    chunk_items = max(1, min(length, buffer_items))
    target_block_bytes = 256 * 1024
    block_items = max(1, min(chunk_items, target_block_bytes // max(1, dtype.itemsize)))
    return (chunk_items,), (block_items,)


def _path_disk_bytes(path: Path | str) -> int:
    path = Path(path)
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(entry.stat().st_size for entry in path.rglob("*") if entry.is_file())


def _tracker_register_create(tracker: TempRunTracker | None, *paths: Path) -> None:
    if tracker is None:
        return
    delta = sum(_path_disk_bytes(path) for path in paths)
    tracker.current_disk_bytes += delta
    tracker.total_written_bytes += delta
    tracker.peak_disk_bytes = max(tracker.peak_disk_bytes, tracker.current_disk_bytes)


def _tracker_register_delete(tracker: TempRunTracker | None, *paths: Path) -> None:
    if tracker is None:
        return
    delta = sum(_path_disk_bytes(path) for path in paths)
    tracker.current_disk_bytes = max(0, tracker.current_disk_bytes - delta)


def _create_blosc2_temp_array(
    path: Path, length: int, dtype: np.dtype, buffer_items: int, cparams: dict | None = None
):
    chunks, blocks = _temp_run_storage_geometry(length, dtype, buffer_items)
    if cparams is None:
        cparams = blosc2.CParams(codec=blosc2.Codec.ZSTD, clevel=1)
    return blosc2.empty(
        (length,),
        dtype=dtype,
        chunks=chunks,
        blocks=blocks,
        urlpath=str(path),
        mode="w",
        cparams=cparams,
    )


def _read_ndarray_linear_span(array: blosc2.NDArray | np.ndarray, start: int, out: np.ndarray) -> None:
    if len(out) == 0:
        return
    if isinstance(array, np.ndarray):
        out[...] = array[start : start + len(out)]
        return
    if not hasattr(array, "get_1d_span_numpy"):
        out[...] = array[start : start + len(out)]
        return
    chunk_len = int(array.chunks[0])
    cursor = int(start)
    out_cursor = 0
    while out_cursor < len(out):
        chunk_id = cursor // chunk_len
        local_start = cursor % chunk_len
        take = min(len(out) - out_cursor, chunk_len - local_start)
        target = out[out_cursor : out_cursor + take]
        try:
            array.get_1d_span_numpy(target, int(chunk_id), int(local_start), int(take))
        except RuntimeError:
            # Newer c-blosc2 builds can reject getitem on some tiny persistent
            # sidecars even though normal ndarray slicing still succeeds.
            target[...] = array[cursor : cursor + take]
        cursor += take
        out_cursor += take


def _write_ndarray_linear_span(array: blosc2.NDArray | np.ndarray, start: int, values: np.ndarray) -> None:
    if len(values) == 0:
        return
    stop = int(start) + len(values)
    if stop > int(array.shape[0]):
        raise RuntimeError(
            f"attempted to write past the end of temporary array: stop={stop}, length={int(array.shape[0])}"
        )
    if isinstance(array, np.ndarray):
        array[start:stop] = values
        return
    chunk_len = int(array.chunks[0])
    cursor = int(start)
    in_cursor = 0
    while in_cursor < len(values):
        chunk_id = cursor // chunk_len
        local_start = cursor % chunk_len
        take = min(len(values) - in_cursor, chunk_len - local_start)
        try:
            array[cursor : cursor + take] = values[in_cursor : in_cursor + take]
        except Exception as exc:
            raise RuntimeError(
                "failed temporary sidecar span write: "
                f"array_len={int(array.shape[0])}, chunk_len={chunk_len}, "
                f"write_start={cursor}, write_stop={cursor + take}, "
                f"write_items={take}, local_start={local_start}, chunk_id={chunk_id}, "
                f"input_offset={in_cursor}, input_len={len(values)}, dtype={np.dtype(array.dtype)}"
            ) from exc
        cursor += take
        in_cursor += take


def _read_sidecar_span(handle, start: int, stop: int) -> np.ndarray:
    if stop <= start:
        return np.empty(0, dtype=np.dtype(handle.dtype))
    out = np.empty(stop - start, dtype=np.dtype(handle.dtype))
    _read_ndarray_linear_span(handle, start, out)
    return out


def _materialize_sorted_run(
    values: np.ndarray,
    positions: np.ndarray,
    length: int,
    value_dtype: np.dtype,
    workdir: Path,
    prefix: str,
    tracker: TempRunTracker | None = None,
    cparams: dict | None = None,
) -> SortedRun:
    values_path = workdir / f"{prefix}.values.b2nd"
    positions_path = workdir / f"{prefix}.positions.b2nd"
    run_values = _create_blosc2_temp_array(
        values_path, length, value_dtype, FULL_OOC_MERGE_BUFFER_ITEMS, cparams
    )
    run_positions = _create_blosc2_temp_array(
        positions_path, length, np.dtype(np.int64), FULL_OOC_MERGE_BUFFER_ITEMS, cparams
    )
    _write_ndarray_linear_span(run_values, 0, values)
    _write_ndarray_linear_span(run_positions, 0, positions)
    del run_values, run_positions
    _tracker_register_create(tracker, values_path, positions_path)
    return SortedRun(values_path, positions_path, length)


def _copy_sidecar_to_temp_run(
    path: str,
    length: int,
    dtype: np.dtype,
    workdir: Path,
    prefix: str,
    tracker: TempRunTracker | None = None,
    cparams: dict | None = None,
) -> Path:
    out_path = workdir / f"{prefix}.b2nd"
    sidecar = _open_sidecar_file(path, _INDEX_MMAP_MODE)
    output = _create_blosc2_temp_array(out_path, length, dtype, FULL_OOC_MERGE_BUFFER_ITEMS, cparams)
    blosc2.blosc2_ext._store_view(sidecar, output)
    del output
    _tracker_register_create(tracker, out_path)
    return out_path


def _copy_sidecar_handle_to_temp_run(
    handle,
    length: int,
    dtype: np.dtype,
    workdir: Path,
    prefix: str,
    tracker: TempRunTracker | None = None,
    cparams: dict | None = None,
) -> Path:
    out_path = workdir / f"{prefix}.b2nd"
    output = _create_blosc2_temp_array(out_path, length, dtype, FULL_OOC_MERGE_BUFFER_ITEMS, cparams)
    blosc2.blosc2_ext._store_view(handle, output)
    del output
    _tracker_register_create(tracker, out_path)
    return out_path


def _merge_run_pair(
    left: SortedRun,
    right: SortedRun,
    workdir: Path,
    dtype: np.dtype,
    merge_id: int,
    buffer_items: int,
    tracker: TempRunTracker | None = None,
    cparams: dict | None = None,
) -> SortedRun:
    left_values_mm = blosc2.open(str(left.values_path), mode="r", mmap_mode=_INDEX_MMAP_MODE)
    left_positions_mm = blosc2.open(str(left.positions_path), mode="r", mmap_mode=_INDEX_MMAP_MODE)
    right_values_mm = blosc2.open(str(right.values_path), mode="r", mmap_mode=_INDEX_MMAP_MODE)
    right_positions_mm = blosc2.open(str(right.positions_path), mode="r", mmap_mode=_INDEX_MMAP_MODE)

    out_values_path = workdir / f"full_merge_values_{merge_id}.b2nd"
    out_positions_path = workdir / f"full_merge_positions_{merge_id}.b2nd"
    out_values = _create_blosc2_temp_array(
        out_values_path, left.length + right.length, dtype, buffer_items, cparams
    )
    out_positions = _create_blosc2_temp_array(
        out_positions_path, left.length + right.length, np.dtype(np.int64), buffer_items, cparams
    )
    blosc2.blosc2_ext._index_merge(
        left_values_mm, left_positions_mm, right_values_mm, right_positions_mm, out_values, out_positions
    )
    del out_values, out_positions
    _tracker_register_create(tracker, out_values_path, out_positions_path)
    del left_values_mm, left_positions_mm, right_values_mm, right_positions_mm
    _tracker_register_delete(
        tracker, left.values_path, left.positions_path, right.values_path, right.positions_path
    )
    left.values_path.unlink(missing_ok=True)
    left.positions_path.unlink(missing_ok=True)
    right.values_path.unlink(missing_ok=True)
    right.positions_path.unlink(missing_ok=True)
    return SortedRun(out_values_path, out_positions_path, left.length + right.length)


@dataclass
class OpsiStageSidecars:
    values: blosc2.NDArray | np.ndarray | None
    positions: blosc2.NDArray | np.ndarray | None
    mins: blosc2.NDArray | np.ndarray | None
    medians: blosc2.NDArray | np.ndarray | None
    maxs: blosc2.NDArray | np.ndarray | None
    values_path: str | None
    positions_path: str | None
    mins_path: str | None
    medians_path: str | None
    maxs_path: str | None
    chunk_len: int
    block_len: int
    nblocks: int


def _opsi_stage_create(
    array: blosc2.NDArray,
    token: str,
    kind: str,
    cycle: int,
    size: int,
    nblocks: int,
    dtype: np.dtype,
    persistent: bool,
    chunk_len: int,
    block_len: int,
    cparams: dict | blosc2.CParams | None = None,
) -> OpsiStageSidecars:
    category = f"opsi_cycle{cycle}"
    if persistent:
        values, values_info = _create_persistent_sidecar_handle(
            array,
            token,
            kind,
            category,
            "values",
            size,
            dtype,
            chunks=(chunk_len,),
            blocks=(block_len,),
            cparams=cparams,
        )
        positions, positions_info = _create_persistent_sidecar_handle(
            array,
            token,
            kind,
            category,
            "positions",
            size,
            np.dtype(np.int64),
            chunks=(chunk_len,),
            blocks=(block_len,),
            cparams=cparams,
        )
        minmax_chunk = max(1, min(nblocks, max(1, chunk_len // block_len)))
        mins, mins_info = _create_persistent_sidecar_handle(
            array,
            token,
            kind,
            category,
            "mins",
            nblocks,
            dtype,
            chunks=(minmax_chunk,),
            blocks=(minmax_chunk,),
            cparams=cparams,
        )
        medians, medians_info = _create_persistent_sidecar_handle(
            array,
            token,
            kind,
            category,
            "medians",
            nblocks,
            dtype,
            chunks=(minmax_chunk,),
            blocks=(minmax_chunk,),
            cparams=cparams,
        )
        maxs, maxs_info = _create_persistent_sidecar_handle(
            array,
            token,
            kind,
            category,
            "maxs",
            nblocks,
            dtype,
            chunks=(minmax_chunk,),
            blocks=(minmax_chunk,),
            cparams=cparams,
        )
        return OpsiStageSidecars(
            values,
            positions,
            mins,
            medians,
            maxs,
            values_info["path"],
            positions_info["path"],
            mins_info["path"],
            medians_info["path"],
            maxs_info["path"],
            chunk_len,
            block_len,
            nblocks,
        )

    return OpsiStageSidecars(
        np.empty(size, dtype=dtype),
        np.empty(size, dtype=np.int64),
        np.empty(nblocks, dtype=dtype),
        np.empty(nblocks, dtype=dtype),
        np.empty(nblocks, dtype=dtype),
        None,
        None,
        None,
        None,
        None,
        chunk_len,
        block_len,
        nblocks,
    )


def _opsi_drop_stage(stage: OpsiStageSidecars | None, *, keep_payload: bool = False) -> None:
    if stage is None:
        return
    values_path = stage.values_path
    positions_path = stage.positions_path
    mins_path = stage.mins_path
    medians_path = stage.medians_path
    maxs_path = stage.maxs_path
    # Release writable B2ND handles before removing their paths.  Otherwise,
    # when BLOSC_TRACE is enabled, c-blosc2 may report noisy short-write errors
    # from handle finalizers trying to flush files that have already been
    # removed.
    stage.values = None
    stage.positions = None
    stage.mins = None
    stage.medians = None
    stage.maxs = None
    if not keep_payload:
        _remove_sidecar_path(values_path)
        _remove_sidecar_path(positions_path)
    _remove_sidecar_path(mins_path)
    _remove_sidecar_path(medians_path)
    _remove_sidecar_path(maxs_path)


def _opsi_sort_values_positions(values: np.ndarray, positions: np.ndarray) -> None:
    values[:], positions[:], _ = blosc2.blosc2_ext._index_order(
        values, positions, workers=_index_build_threads()
    )


def _opsi_write_block_boundaries(
    stage: OpsiStageSidecars, chunk_start: int, chunk_values: np.ndarray, size: int
) -> None:
    if chunk_values.size == 0:
        return
    block_len = stage.block_len
    first_block = chunk_start // block_len
    nblocks = math.ceil(chunk_values.size / block_len)
    mins = np.empty(nblocks, dtype=chunk_values.dtype)
    medians = np.empty(nblocks, dtype=chunk_values.dtype)
    maxs = np.empty(nblocks, dtype=chunk_values.dtype)
    for idx in range(nblocks):
        local_start = idx * block_len
        local_stop = min(local_start + block_len, chunk_values.size)
        mins[idx] = chunk_values[local_start]
        medians[idx] = chunk_values[local_start + (local_stop - local_start - 1) // 2]
        maxs[idx] = chunk_values[local_stop - 1]
    _write_ndarray_linear_span(stage.mins, first_block, mins)
    _write_ndarray_linear_span(stage.medians, first_block, medians)
    _write_ndarray_linear_span(stage.maxs, first_block, maxs)


def _index_chunk_multiplier_for_optlevel(optlevel: int) -> int:
    """Return the chunk-local index chunk multiplier for *optlevel*."""
    if optlevel <= 1:
        return 1
    if optlevel <= 6:
        return 2
    if optlevel == 9:
        return 4
    return 3


def _opsi_max_cycles_for_optlevel(optlevel: int) -> int:
    """Return the OPSI max cycles for *optlevel*."""
    if optlevel <= 1:
        return 1
    if optlevel <= 6:
        return 2
    return 3


def _opsi_storage_chunk_len(chunk_len: int, block_len: int, multiplier: int = 1) -> int:
    """Return an OPSI sidecar chunk length aligned to whole OPSI blocks."""
    chunk_len = max(1, int(chunk_len))
    block_len = max(1, int(block_len))
    multiplier = max(1, int(multiplier))
    if chunk_len % block_len == 0:
        aligned_chunk_len = chunk_len
    elif chunk_len >= block_len:
        aligned_chunk_len = (chunk_len // block_len) * block_len
    else:
        aligned_chunk_len = block_len
    return max(block_len, aligned_chunk_len * multiplier)


def _opsi_build_stage1(
    array: blosc2.NDArray,
    target: dict,
    token: str,
    kind: str,
    dtype: np.dtype,
    persistent: bool,
    cycle: int,
    previous: OpsiStageSidecars | None,
    block_order: np.ndarray | None,
    cparams: dict | blosc2.CParams | None = None,
    chunk_multiplier: int = 1,
) -> OpsiStageSidecars:
    size = int(array.shape[0])
    source_chunk_len = int(array.chunks[0])
    block_len = int(array.blocks[0])
    chunk_len = _opsi_storage_chunk_len(source_chunk_len, block_len, chunk_multiplier)
    nblocks = math.ceil(size / block_len)
    stage = _opsi_stage_create(
        array, token, kind, cycle, size, nblocks, dtype, persistent, chunk_len, block_len, cparams
    )

    for chunk_start in range(0, size, chunk_len):
        chunk_stop = min(chunk_start + chunk_len, size)
        chunk_size = chunk_stop - chunk_start
        if previous is None:
            chunk_values = _slice_values_for_target(array, target, chunk_start, chunk_stop).astype(
                dtype, copy=True
            )
            chunk_positions = np.arange(chunk_start, chunk_stop, dtype=np.int64)
        else:
            chunk_values = np.empty(chunk_size, dtype=dtype)
            chunk_positions = np.empty(chunk_size, dtype=np.int64)
            local = 0
            while local < chunk_size:
                dst_global = chunk_start + local
                dst_block_id = dst_global // block_len
                src_block_id = int(block_order[dst_block_id])
                src_start = src_block_id * block_len
                src_stop = min(src_start + block_len, size)
                take = min(src_stop - src_start, chunk_size - local)
                _read_ndarray_linear_span(previous.values, src_start, chunk_values[local : local + take])
                _read_ndarray_linear_span(
                    previous.positions, src_start, chunk_positions[local : local + take]
                )
                local += take
        _opsi_sort_values_positions(chunk_values, chunk_positions)
        _write_ndarray_linear_span(stage.values, chunk_start, chunk_values)
        _write_ndarray_linear_span(stage.positions, chunk_start, chunk_positions)
        _opsi_write_block_boundaries(stage, chunk_start, chunk_values, size)
    return stage


def _opsi_ordered_le_array(left: np.ndarray, right: np.ndarray, dtype: np.dtype) -> np.ndarray:
    dtype = np.dtype(dtype)
    if dtype.kind != "f":
        return left <= right
    left_nan = np.isnan(left)
    right_nan = np.isnan(right)
    return (~left_nan & right_nan) | (left_nan & right_nan) | (~left_nan & ~right_nan & (left <= right))


def _opsi_is_csi(stage: OpsiStageSidecars, dtype: np.dtype) -> bool:
    if stage.nblocks <= 1:
        return True
    maxs = _read_sidecar_span(stage.maxs, 0, stage.nblocks - 1)
    mins = _read_sidecar_span(stage.mins, 1, stage.nblocks)
    return bool(np.all(_opsi_ordered_le_array(maxs, mins, dtype)))


def _opsi_block_pruning_score(stage: OpsiStageSidecars, dtype: np.dtype) -> tuple[float, int, float, float]:
    """Estimate point-query block lookup cost; lower is better.

    A candidate block count alone is not enough for out-of-core lookups: many
    isolated candidate blocks can be slower than a slightly larger but more
    contiguous set because each run becomes a separate sidecar read.  Score both
    total candidate blocks and run fragmentation, using a small read-run penalty
    so higher optlevels do not select layouts that prune more blocks but scatter
    the remaining candidates across the file.
    """
    if stage.nblocks <= 1:
        return (1.0, 1, 1.0, 1.0)
    mins = _read_sidecar_span(stage.mins, 0, stage.nblocks)
    medians = _read_sidecar_span(stage.medians, 0, stage.nblocks)
    maxs = _read_sidecar_span(stage.maxs, 0, stage.nblocks)
    sample_count = min(129, stage.nblocks)
    samples, _, _ = blosc2.blosc2_ext._index_order(medians)
    if sample_count < stage.nblocks:
        sample_ids = np.linspace(0, stage.nblocks - 1, sample_count, dtype=np.int64)
        samples = samples[sample_ids]
    costs = []
    counts = []
    runs = []
    read_run_penalty = 8.0
    for sample in samples:
        candidates = (mins <= sample) & (maxs >= sample)
        true_ids = np.flatnonzero(candidates)
        count = int(true_ids.size)
        if count == 0:
            run_count = 0
        else:
            run_count = int(np.count_nonzero(np.diff(true_ids) != 1) + 1)
        counts.append(count)
        runs.append(run_count)
        costs.append(count + read_run_penalty * run_count)
    nsamples = max(1, len(costs))
    return (
        float(sum(costs)) / nsamples,
        max(costs, default=0),
        float(sum(counts)) / nsamples,
        float(sum(runs)) / nsamples,
    )


def _opsi_compute_block_order(stage: OpsiStageSidecars, key_kind: str, size: int) -> np.ndarray:
    # Whole-block relocation assumes fixed-size destination block slots.  Keep
    # a final partial block, when present, in the final slot for now.
    sortable_blocks = stage.nblocks - 1 if size % stage.block_len else stage.nblocks
    if key_kind == "min":
        key_sidecar = stage.mins
    elif key_kind == "median":
        key_sidecar = stage.medians
    elif key_kind == "max":
        key_sidecar = stage.maxs
    else:
        raise ValueError(f"unsupported OPSI block-order key kind {key_kind!r}")
    keys = _read_sidecar_span(key_sidecar, 0, sortable_blocks)
    _, block_ids, _ = blosc2.blosc2_ext._index_order(keys)
    if sortable_blocks != stage.nblocks:
        block_ids = np.concatenate((block_ids, np.asarray([stage.nblocks - 1], dtype=np.int64)))
    return block_ids


def _build_opsi_descriptor(
    array: blosc2.NDArray,
    target: dict,
    token: str,
    kind: str,
    dtype: np.dtype,
    persistent: bool,
    cparams: dict | blosc2.CParams | None = None,
    max_cycles: int = 3,
    optlevel: int = 5,
) -> dict:
    max_cycles = max(0, int(max_cycles))
    chunk_multiplier = _index_chunk_multiplier_for_optlevel(optlevel)
    size = int(array.shape[0])
    if size == 0:
        values_sidecar = _store_array_sidecar(
            array, token, kind, "opsi", "values", np.empty(0, dtype=dtype), persistent, cparams=cparams
        )
        positions_sidecar = _store_array_sidecar(
            array,
            token,
            kind,
            "opsi",
            "positions",
            np.empty(0, dtype=np.int64),
            persistent,
            cparams=cparams,
        )
        mins_sidecar = _store_array_sidecar(
            array, token, kind, "opsi_nav", "mins", np.empty(0, dtype=dtype), persistent, cparams=cparams
        )
        maxs_sidecar = _store_array_sidecar(
            array, token, kind, "opsi_nav", "maxs", np.empty(0, dtype=dtype), persistent, cparams=cparams
        )
        return {
            "values_path": values_sidecar["path"],
            "positions_path": positions_sidecar["path"],
            "mins_path": mins_sidecar["path"],
            "maxs_path": maxs_sidecar["path"],
            "chunk_len": _opsi_storage_chunk_len(
                int(array.chunks[0]), int(array.blocks[0]), chunk_multiplier
            ),
            "block_len": int(array.blocks[0]),
            "chunk_multiplier": chunk_multiplier,
            "nblocks": 0,
            "cycles": 0,
            "max_cycles": max_cycles,
            "is_csi": True,
        }

    previous = None
    block_order = None
    current = None
    best = None
    best_cycle = 0
    best_is_csi = False
    best_score = (math.inf, math.inf, math.inf, math.inf)
    no_improve_patience = 3
    try:
        for cycle in range(max_cycles):
            old_previous = previous
            current = _opsi_build_stage1(
                array,
                target,
                token,
                kind,
                dtype,
                persistent,
                cycle,
                previous,
                block_order,
                cparams,
                chunk_multiplier,
            )
            is_csi = _opsi_is_csi(current, dtype)
            score = (1.0, 1, 1.0, 1.0) if is_csi else _opsi_block_pruning_score(current, dtype)
            if score < best_score:
                if best is not None and best is not old_previous and best is not current:
                    _opsi_drop_stage(best)
                best = current
                best_cycle = cycle + 1
                best_is_csi = is_csi
                best_score = score

            exhausted_budget = cycle == max_cycles - 1
            stalled = (cycle + 1 - best_cycle) >= no_improve_patience
            if is_csi or exhausted_budget or stalled:
                final = best if best is not None else current
                mins = _read_sidecar_span(final.mins, 0, final.nblocks)
                maxs = _read_sidecar_span(final.maxs, 0, final.nblocks)
                nav_chunk = max(1, min(final.nblocks, final.chunk_len // final.block_len))
                mins_sidecar = _store_array_sidecar(
                    array,
                    token,
                    kind,
                    "opsi_nav",
                    "mins",
                    mins,
                    persistent,
                    chunks=(nav_chunk,),
                    blocks=(nav_chunk,),
                    cparams=cparams,
                )
                maxs_sidecar = _store_array_sidecar(
                    array,
                    token,
                    kind,
                    "opsi_nav",
                    "maxs",
                    maxs,
                    persistent,
                    chunks=(nav_chunk,),
                    blocks=(nav_chunk,),
                    cparams=cparams,
                )
                opsi = {
                    "values_path": final.values_path,
                    "positions_path": final.positions_path,
                    "mins_path": mins_sidecar["path"],
                    "maxs_path": maxs_sidecar["path"],
                    "chunk_len": final.chunk_len,
                    "block_len": final.block_len,
                    "chunk_multiplier": chunk_multiplier,
                    "nblocks": final.nblocks,
                    "cycles": best_cycle,
                    "attempted_cycles": cycle + 1,
                    "max_cycles": max_cycles,
                    "is_csi": best_is_csi,
                    "block_pruning_score": best_score[0],
                    "block_pruning_blocks": best_score[2],
                    "block_pruning_runs": best_score[3],
                }
                if not persistent:
                    values = np.asarray(final.values)
                    positions = np.asarray(final.positions)
                    values_sidecar = _store_array_sidecar(
                        array,
                        token,
                        kind,
                        "opsi",
                        "values",
                        values,
                        persistent,
                        chunks=(final.chunk_len,),
                        blocks=(final.block_len,),
                        cparams=cparams,
                    )
                    positions_sidecar = _store_array_sidecar(
                        array,
                        token,
                        kind,
                        "opsi",
                        "positions",
                        positions,
                        persistent,
                        chunks=(final.chunk_len,),
                        blocks=(final.block_len,),
                        cparams=cparams,
                    )
                    opsi["values_path"] = values_sidecar["path"]
                    opsi["positions_path"] = positions_sidecar["path"]
                if old_previous is not final:
                    _opsi_drop_stage(old_previous)
                if current is not final:
                    _opsi_drop_stage(current)
                _opsi_drop_stage(final, keep_payload=persistent)
                return opsi
            key_kind = ("min", "median", "max")[cycle % 3]
            block_order = _opsi_compute_block_order(current, key_kind=key_kind, size=size)
            if old_previous is not best:
                _opsi_drop_stage(old_previous)
            previous = current
            current = None
        raise RuntimeError("OPSI max_cycles must be greater than zero")
    except Exception:
        _opsi_drop_stage(previous)
        _opsi_drop_stage(current)
        if best is not previous and best is not current:
            _opsi_drop_stage(best)
        raise


def _full_ooc_run_item_budget_for_optlevel(optlevel: int) -> int:
    return FULL_OOC_RUN_ITEMS * _index_chunk_multiplier_for_optlevel(optlevel)


def _build_full_descriptor_ooc(
    array: blosc2.NDArray,
    target: dict,
    token: str,
    kind: str,
    dtype: np.dtype,
    persistent: bool,
    workdir: Path,
    cparams: dict | None = None,
    optlevel: int = 5,
) -> dict:
    size = int(array.shape[0])
    tracker = TempRunTracker()
    if size == 0:
        sorted_values = np.empty(0, dtype=dtype)
        positions = np.empty(0, dtype=np.int64)
        sidecar_chunks, sidecar_blocks, chunk_multiplier = _full_sidecar_geometry(array, optlevel)
        values_sidecar = _store_array_sidecar(
            array,
            token,
            kind,
            "full",
            "values",
            sorted_values,
            persistent,
            chunks=sidecar_chunks,
            blocks=sidecar_blocks,
            cparams=cparams,
        )
        positions_sidecar = _store_array_sidecar(
            array,
            token,
            kind,
            "full",
            "positions",
            positions,
            persistent,
            chunks=sidecar_chunks,
            blocks=sidecar_blocks,
            cparams=cparams,
        )
        full = {
            "values_path": values_sidecar["path"],
            "positions_path": positions_sidecar["path"],
            "chunk_multiplier": chunk_multiplier,
            "sidecar_chunk_len": sidecar_chunks[0],
            "sidecar_block_len": sidecar_blocks[0],
            "runs": [],
            "next_run_id": 0,
            "ooc_run_items": 0,
            "ooc_run_item_budget": 0,
            "ooc_run_item_budget_source": "empty",
        }
        _rebuild_full_navigation_sidecars(array, token, kind, full, sorted_values, persistent, cparams)
        return full
    run_items_env = os.getenv("BLOSC2_FULL_OOC_RUN_ITEMS")
    run_item_budget_source = "optlevel"
    if run_items_env is not None:
        try:
            run_item_budget = max(1, int(run_items_env))
            run_item_budget_source = "env"
        except ValueError:
            run_item_budget = _full_ooc_run_item_budget_for_optlevel(optlevel)
    else:
        run_item_budget = _full_ooc_run_item_budget_for_optlevel(optlevel)
    run_items = max(int(array.chunks[0]), min(size, run_item_budget))
    runs = []
    for run_id, start in enumerate(range(0, size, run_items)):
        stop = min(start + run_items, size)
        values = _slice_values_for_target(array, target, start, stop)
        sorted_values, sorted_positions = _keysort_values_with_positions(values, start)
        runs.append(
            _materialize_sorted_run(
                sorted_values,
                sorted_positions,
                stop - start,
                dtype,
                workdir,
                f"full_run_{run_id}",
                tracker,
                cparams,
            )
        )

    merge_buffer_items = max(int(array.chunks[0]), FULL_OOC_MERGE_BUFFER_ITEMS)
    merge_id = 0
    while len(runs) > 1:
        next_runs = []
        for idx in range(0, len(runs), 2):
            if idx + 1 >= len(runs):
                next_runs.append(runs[idx])
                continue
            next_runs.append(
                _merge_run_pair(
                    runs[idx],
                    runs[idx + 1],
                    workdir,
                    dtype,
                    merge_id,
                    merge_buffer_items,
                    tracker,
                    cparams,
                )
            )
            merge_id += 1
        runs = next_runs

    final_run = runs[0]
    full = {
        "values_path": None,
        "positions_path": None,
        "runs": [],
        "next_run_id": 0,
        "temp_backend": "blosc2",
        "temp_peak_disk_bytes": tracker.peak_disk_bytes,
        "temp_total_written_bytes": tracker.total_written_bytes,
        "ooc_run_items": run_items,
        "ooc_run_item_budget": run_item_budget,
        "ooc_run_item_budget_source": run_item_budget_source,
    }
    if persistent:
        _stream_copy_temp_run_to_full_sidecars(
            array, token, kind, full, final_run, dtype, persistent, tracker, cparams, optlevel
        )
    else:
        sorted_values = blosc2.open(str(final_run.values_path), mode="r", mmap_mode=_INDEX_MMAP_MODE)[:]
        positions = blosc2.open(str(final_run.positions_path), mode="r", mmap_mode=_INDEX_MMAP_MODE)[:]
        sidecar_chunks, sidecar_blocks, chunk_multiplier = _full_sidecar_geometry(array, optlevel)
        values_sidecar = _store_array_sidecar(
            array,
            token,
            kind,
            "full",
            "values",
            sorted_values,
            persistent,
            chunks=sidecar_chunks,
            blocks=sidecar_blocks,
            cparams=cparams,
        )
        positions_sidecar = _store_array_sidecar(
            array,
            token,
            kind,
            "full",
            "positions",
            positions,
            persistent,
            chunks=sidecar_chunks,
            blocks=sidecar_blocks,
            cparams=cparams,
        )
        full["values_path"] = values_sidecar["path"]
        full["positions_path"] = positions_sidecar["path"]
        full["chunk_multiplier"] = chunk_multiplier
        full["sidecar_chunk_len"] = sidecar_chunks[0]
        full["sidecar_block_len"] = sidecar_blocks[0]
        _rebuild_full_navigation_sidecars(array, token, kind, full, sorted_values, persistent, cparams)
        del sorted_values, positions
        _tracker_register_delete(tracker, final_run.values_path, final_run.positions_path)
        final_run.values_path.unlink(missing_ok=True)
        final_run.positions_path.unlink(missing_ok=True)
    return full


def _build_descriptor(
    array: blosc2.NDArray,
    target: dict,
    token: str,
    kind: str,
    optlevel: int,
    persistent: bool,
    ooc: bool,
    name: str | None,
    dtype: np.dtype,
    levels: dict,
    bucket: dict | None,
    partial: dict | None,
    full: dict | None,
    cparams: dict | None = None,
    opsi: dict | None = None,
    null_aware: bool = False,
) -> dict:
    return {
        "name": name
        or (target["expression"] if target["source"] == "expression" else _field_token(target.get("field"))),
        "token": token,
        "target": target.copy(),
        "field": _target_field(target),
        "kind": kind,
        "version": INDEX_FORMAT_VERSION,
        "optlevel": optlevel,
        "persistent": persistent,
        "ooc": ooc,
        "stale": False,
        "dtype": np.dtype(dtype).str,
        "shape": tuple(array.shape),
        "chunks": tuple(array.chunks),
        "blocks": tuple(array.blocks),
        "levels": levels,
        "bucket": bucket,
        "partial": partial,
        "full": full,
        "opsi": opsi,
        "cparams": _plain_index_cparams(cparams),
        # True when the segment summaries were built with a validity channel,
        # so their extrema cover only rows that carry a value.  Absent on every
        # index built before null-aware summaries existed, which is why readers
        # must spell this ``.get("null_aware", False)``.
        "null_aware": bool(null_aware),
    }


def create_index(
    array: blosc2.NDArray,
    field: str | None = None,
    *,
    expression: str | None = None,
    operands: dict | None = None,
    kind: blosc2.IndexKind = blosc2.IndexKind.BUCKET,
    optlevel: int = 5,
    persistent: bool | None = None,
    build: str = "auto",
    name: str | None = None,
    tmpdir: str | None = None,
    **kwargs,
) -> dict:
    """Create an index descriptor for a 1-D array, field, or expression.

    Parameters are equivalent to :meth:`blosc2.NDArray.create_index`.
    ``tmpdir`` controls where temporary files for out-of-core ``kind=FULL``
    builds are created. If ``None``, persistent arrays default to their own
    directory and in-memory arrays use the system temporary directory.
    """
    cparams = _normalize_index_cparams(kwargs.pop("cparams", None))
    method = kwargs.pop("method", None)
    opsi_max_cycles_arg = kwargs.pop("opsi_max_cycles", None)
    summary_levels = kwargs.pop("summary_levels", None)
    precomputed_summaries = kwargs.pop("precomputed_summaries", None)
    validity = kwargs.pop("validity", None)
    if kwargs:
        unexpected = ", ".join(sorted(kwargs))
        raise TypeError(f"unexpected keyword argument(s): {unexpected}")
    if not isinstance(kind, blosc2.IndexKind):
        raise TypeError("kind must be a blosc2.IndexKind")
    if kind is blosc2.IndexKind.MEMBERSHIP:
        raise ValueError("IndexKind.MEMBERSHIP is only supported by CTable list columns")
    kind = _normalize_index_kind(kind)
    build = _normalize_build_mode(build)
    if opsi_max_cycles_arg is None:
        opsi_max_cycles = _opsi_max_cycles_for_optlevel(optlevel)
    else:
        opsi_max_cycles = max(1, int(opsi_max_cycles_arg))
    if kind == "full":
        _normalize_full_build_method(method)
    if method is not None and kind != "full":
        raise ValueError("method is only supported for kind=IndexKind.FULL")
    target, dtype = _normalize_create_index_target(array, field, expression, operands)
    token = _target_token(target)
    if persistent is None:
        persistent = _is_persistent_array(array)
    use_ooc = _resolve_ooc_mode(kind, build)

    if use_ooc:
        levels = _build_levels_descriptor_ooc(
            array,
            target,
            token,
            kind,
            dtype,
            persistent,
            cparams,
            summary_levels=summary_levels,
            precomputed_summaries=precomputed_summaries,
            validity=validity,
        )
        bucket = (
            _build_bucket_descriptor_ooc(array, target, token, kind, dtype, optlevel, persistent, cparams)
            if kind == "bucket"
            else None
        )
        partial = (
            _build_partial_descriptor_ooc(array, target, token, kind, dtype, optlevel, persistent, cparams)
            if kind == "partial"
            else None
        )
        full = None
        opsi = None
        if kind == "full":
            with tempfile.TemporaryDirectory(
                prefix="blosc2-index-ooc-", dir=_resolve_full_index_tmpdir(array, tmpdir)
            ) as tmpdir:
                full = _build_full_descriptor_ooc(
                    array, target, token, kind, dtype, persistent, Path(tmpdir), cparams, optlevel
                )
                full["build_method"] = "global-sort"
        if kind == "opsi":
            opsi = _build_opsi_descriptor(
                array, target, token, kind, dtype, persistent, cparams, opsi_max_cycles, optlevel
            )
        descriptor = _build_descriptor(
            array,
            target,
            token,
            kind,
            optlevel,
            persistent,
            True,
            name,
            dtype,
            levels,
            bucket,
            partial,
            full,
            cparams,
            opsi,
            validity is not None,
        )
    else:
        values = _values_for_target(array, target)
        levels = _build_levels_descriptor(
            array,
            target,
            token,
            kind,
            dtype,
            values,
            persistent,
            cparams,
            summary_levels=summary_levels,
            validity=validity,
        )
        bucket = (
            _build_bucket_descriptor(array, token, kind, values, optlevel, persistent, cparams)
            if kind == "bucket"
            else None
        )
        partial = (
            _build_partial_descriptor(array, token, kind, values, optlevel, persistent, cparams)
            if kind == "partial"
            else None
        )
        full = None
        opsi = None
        if kind == "full":
            full = _build_full_descriptor(array, token, kind, values, persistent, cparams, optlevel)
            full["build_method"] = "global-sort"
        if kind == "opsi":
            opsi = _build_opsi_descriptor(
                array, target, token, kind, dtype, persistent, cparams, opsi_max_cycles, optlevel
            )
        descriptor = _build_descriptor(
            array,
            target,
            token,
            kind,
            optlevel,
            persistent,
            False,
            name,
            dtype,
            levels,
            bucket,
            partial,
            full,
            cparams,
            opsi,
            validity is not None,
        )

    store = _load_store(array)
    store["indexes"][token] = descriptor
    _save_store(array, store)
    return _copy_descriptor(descriptor)


def _resolve_index_token(store: dict, field: str | None, name: str | None) -> str:
    token = None
    if field is not None:
        token = _field_token(field)
    elif name is None and len(store["indexes"]) == 1:
        token = next(iter(store["indexes"]))
    if token is None:
        for key, descriptor in store["indexes"].items():
            if descriptor.get("name") == name:
                token = key
                break
    if token is None or token not in store["indexes"]:
        raise KeyError("index not found")
    return token


def iter_index_components(array: blosc2.NDArray, descriptor: dict):
    levels = descriptor.get("levels") or {}
    for level in levels:
        level_info = levels[level]
        yield IndexComponent(f"summary.{level}", "summary", level, level_info.get("path"))

    membership = descriptor.get("membership")
    if membership is not None:
        yield IndexComponent(
            "membership.postings", "membership", "postings", membership.get("postings_path")
        )

    bucket = descriptor.get("bucket")
    if bucket is not None:
        yield IndexComponent("bucket.values", "bucket", "values", bucket.get("values_path"))
        yield IndexComponent(
            "bucket.bucket_positions", "bucket", "bucket_positions", bucket.get("bucket_positions_path")
        )
        yield IndexComponent("bucket.offsets", "bucket", "offsets", bucket.get("offsets_path"))
        yield IndexComponent("bucket_nav.l1", "bucket_nav", "l1", bucket.get("l1_path"))
        yield IndexComponent("bucket_nav.l2", "bucket_nav", "l2", bucket.get("l2_path"))

    partial = descriptor.get("partial")
    if partial is not None:
        yield IndexComponent("partial.values", "partial", "values", partial.get("values_path"))
        yield IndexComponent("partial.positions", "partial", "positions", partial.get("positions_path"))
        yield IndexComponent("partial.offsets", "partial", "offsets", partial.get("offsets_path"))
        yield IndexComponent("partial_nav.l1", "partial_nav", "l1", partial.get("l1_path"))
        yield IndexComponent("partial_nav.l2", "partial_nav", "l2", partial.get("l2_path"))

    full = descriptor.get("full")
    if full is not None:
        yield IndexComponent("full.values", "full", "values", full.get("values_path"))
        yield IndexComponent("full.positions", "full", "positions", full.get("positions_path"))
        yield IndexComponent("full_nav.l1", "full_nav", "l1", full.get("l1_path"))
        yield IndexComponent("full_nav.l2", "full_nav", "l2", full.get("l2_path"))
        for run in full.get("runs", ()):
            run_id = int(run["id"])
            yield IndexComponent(
                f"full_run.{run_id}.values",
                "full_run",
                f"{run_id}.values",
                run.get("values_path"),
            )
            yield IndexComponent(
                f"full_run.{run_id}.positions",
                "full_run",
                f"{run_id}.positions",
                run.get("positions_path"),
            )

    opsi = descriptor.get("opsi")
    if opsi is not None:
        yield IndexComponent("opsi.values", "opsi", "values", opsi.get("values_path"))
        yield IndexComponent("opsi.positions", "opsi", "positions", opsi.get("positions_path"))
        yield IndexComponent("opsi_nav.mins", "opsi_nav", "mins", opsi.get("mins_path"))
        yield IndexComponent("opsi_nav.maxs", "opsi_nav", "maxs", opsi.get("maxs_path"))


def _component_nbytes(array: blosc2.NDArray, descriptor: dict, component: IndexComponent) -> int:
    if component.path is not None:
        if component.category == "membership":
            return int(blosc2.BatchArray(urlpath=component.path, mode="r").nbytes)
        return int(_open_sidecar_file(component.path, _INDEX_MMAP_MODE).nbytes)
    token = descriptor["token"]
    return int(_load_array_sidecar(array, token, component.category, component.name, component.path).nbytes)


def _component_cbytes(array: blosc2.NDArray, descriptor: dict, component: IndexComponent) -> int:
    if component.path is not None:
        if component.category == "membership":
            return int(blosc2.BatchArray(urlpath=component.path, mode="r").cbytes)
        return int(_open_sidecar_file(component.path, _INDEX_MMAP_MODE).cbytes)
    token = descriptor["token"]
    sidecar = _load_array_sidecar(array, token, component.category, component.name, component.path)
    kwargs = {}
    cparams = descriptor.get("cparams")
    if cparams is not None:
        kwargs["cparams"] = cparams
    return int(blosc2.asarray(sidecar, **kwargs).cbytes)


class Index(Mapping):
    """Handle for an index attached to an :class:`blosc2.NDArray`.

    ``Index`` objects are returned by NDArray indexing helpers such as
    :meth:`blosc2.NDArray.create_index`, :meth:`blosc2.NDArray.index`, and
    :attr:`blosc2.NDArray.indexes`, and by the equivalent :class:`blosc2.CTable`
    helpers.  They expose descriptor metadata and convenience methods for
    dropping, rebuilding, or compacting the underlying index.  Users should not
    instantiate this class directly.
    """

    def __init__(
        self,
        array: blosc2.NDArray | None,
        token: str,
        *,
        table=None,
        descriptor: dict | None = None,
    ):
        self._array = array
        self._token = token
        self._table = table
        self._descriptor_snapshot = _copy_descriptor(descriptor) if descriptor is not None else None

    @classmethod
    def _from_table(cls, table, lookup_key: str, descriptor: dict) -> Index:
        """Create an index handle for a CTable catalog entry."""
        return cls(None, lookup_key, table=table, descriptor=descriptor)

    def _is_table_index(self) -> bool:
        return self._table is not None

    def _descriptor(self) -> dict:
        if self._table is None:
            return _descriptor_for_token(self._array, self._token)
        _, descriptor = self._table._root_table._resolve_index_catalog_entry(self._token)
        self._descriptor_snapshot = _copy_descriptor(descriptor)
        return descriptor

    def _target_array(self) -> blosc2.NDArray:
        if self._table is None:
            return self._array
        return self._table._root_table._index_target_array(self._token, self._descriptor())

    @property
    def descriptor(self) -> dict:
        """Copy of the index descriptor dictionary."""
        if self._table is None:
            return _copy_descriptor_for_token(self._array, self._token)
        return _copy_descriptor(self._descriptor())

    @property
    def kind(self) -> blosc2.IndexKind | str:
        """Kind of index.

        NDArray indexes return :class:`blosc2.IndexKind`; table indexes keep the
        catalog kind string used by CTable descriptors.
        """
        kind = self._descriptor()["kind"]
        if self._table is not None:
            return kind
        return blosc2.IndexKind(kind)

    @property
    def col_name(self) -> str | None:
        """CTable lookup key for this index target, if this is a table index."""
        return self._token if self._table is not None else None

    @property
    def field(self) -> str | None:
        """Structured-array field indexed by this handle, if any."""
        return self._descriptor().get("field")

    @property
    def name(self) -> str | None:
        """Optional human-readable name assigned at creation time."""
        return self._descriptor()["name"]

    @property
    def target(self) -> dict:
        """Descriptor of the indexed target."""
        return self.descriptor["target"]

    @property
    def persistent(self) -> bool:
        """True when index sidecars are stored persistently on disk."""
        return bool(self._descriptor()["persistent"])

    @property
    def stale(self) -> bool:
        """True if the index needs rebuilding before it can be reused."""
        return bool(self._descriptor()["stale"])

    @property
    def nbytes(self) -> int:
        """Total uncompressed size in bytes for this index payload."""
        descriptor = self._descriptor()
        array = self._target_array()
        return sum(
            _component_nbytes(array, descriptor, component)
            for component in iter_index_components(array, descriptor)
        )

    @property
    def cbytes(self) -> int:
        """Total compressed size in bytes for this index payload."""
        descriptor = self._descriptor()
        array = self._target_array()
        return sum(
            _component_cbytes(array, descriptor, component)
            for component in iter_index_components(array, descriptor)
        )

    @property
    def cratio(self) -> float:
        """Compression ratio for this index payload."""
        cbytes = self.cbytes
        if cbytes == 0:
            return math.inf
        return self.nbytes / cbytes

    def storage_stats(self) -> tuple[int, int, float] | None:
        """Return ``(nbytes, cbytes, cratio)`` when sidecars are directly measurable."""
        try:
            nbytes = self.nbytes
            cbytes = self.cbytes
        except (OSError, RuntimeError, KeyError, ValueError):
            if self._table is None:
                return None
            root = self._table._root_table
            storage = getattr(root, "_storage", None)
            if storage.__class__.__name__ != "FileTableStorage":
                return None

            descriptor = self._descriptor_snapshot or self.descriptor
            target_arr = root._index_target_array(self._token, descriptor)
            store = storage._open_store()
            nbytes = 0
            cbytes = 0
            try:
                for component in iter_index_components(target_arr, descriptor):
                    if component.path is None:
                        return None
                    key = self._component_store_key(component.path)
                    obj = store[key]
                    nbytes += int(obj.nbytes)
                    cbytes += int(obj.cbytes)
            except (OSError, RuntimeError, KeyError, ValueError):
                return None
        cratio = math.inf if cbytes == 0 else nbytes / cbytes
        return nbytes, cbytes, cratio

    @staticmethod
    def _component_store_key(path: str) -> str:
        """Return the logical TreeStore key for an index component path."""
        normalized = path.replace("\\", "/")
        marker = "_indexes/"
        idx = normalized.find(marker)
        if idx < 0:
            raise KeyError(f"Cannot resolve index component path {path!r} inside table store.")
        relpath = normalized[idx:]
        for suffix in (".b2nd", ".b2f", ".b2b"):
            if relpath.endswith(suffix):
                relpath = relpath[: -len(suffix)]
                break
        return "/" + relpath.lstrip("/")

    def drop(self) -> None:
        """Drop this index and delete its sidecar payloads."""
        if self._table is None:
            drop_index(self._array, field=self.field, name=self.name)
            return
        target = self._descriptor().get("target") or {}
        if target.get("source") == "expression":
            self._table.drop_index(expression=target.get("expression"), name=self.name)
        else:
            self._table.drop_index(self._token)

    def rebuild(self) -> Index:
        """Rebuild this index and return the updated handle."""
        if self._table is None:
            rebuild_index(self._array, field=self.field, name=self.name)
            return self
        target = self._descriptor().get("target") or {}
        if target.get("source") == "expression":
            return self._table.rebuild_index(expression=target.get("expression"), name=self.name)
        return self._table.rebuild_index(self._token)

    def compact(self) -> Index:
        """Compact this index, merging incremental runs, and return the updated handle."""
        if self._table is None:
            compact_index(self._array, field=self.field, name=self.name)
            return self
        target = self._descriptor().get("target") or {}
        if target.get("source") == "expression":
            return self._table.compact_index(expression=target.get("expression"), name=self.name)
        return self._table.compact_index(self._token)

    def __getitem__(self, key):
        """Return a descriptor value by key."""
        return self.descriptor[key]

    def __iter__(self):
        """Iterate over descriptor keys."""
        return iter(self.descriptor)

    def __len__(self) -> int:
        """Number of keys in the descriptor mapping."""
        return len(self.descriptor)

    def __repr__(self) -> str:
        """Return a concise representation of this index handle."""
        try:
            descriptor = self._descriptor()
        except KeyError:
            return "Index(<dropped>)"
        if self._table is not None:
            target = descriptor.get("target") or {}
            target_label = self._token if target.get("source") != "expression" else target.get("expression")
            return (
                f"Index(kind={descriptor['kind']!r}, col_name={target_label!r}, "
                f"name={descriptor.get('name')!r}, stale={descriptor.get('stale')!r})"
            )
        return (
            f"Index(kind={descriptor['kind']!r}, field={descriptor.get('field')!r}, "
            f"name={descriptor.get('name')!r}, stale={descriptor.get('stale')!r})"
        )


def _remove_sidecar_path(path: str | None) -> None:
    if path:
        blosc2.remove_urlpath(path)


def _drop_descriptor_sidecars(descriptor: dict) -> None:
    for level_info in descriptor["levels"].values():
        _remove_sidecar_path(level_info["path"])
    if descriptor.get("bucket") is not None:
        _remove_sidecar_path(descriptor["bucket"]["values_path"])
        _remove_sidecar_path(descriptor["bucket"]["bucket_positions_path"])
        _remove_sidecar_path(descriptor["bucket"]["offsets_path"])
        _remove_sidecar_path(descriptor["bucket"].get("l1_path"))
        _remove_sidecar_path(descriptor["bucket"].get("l2_path"))
    if descriptor.get("partial") is not None:
        _remove_sidecar_path(descriptor["partial"]["values_path"])
        _remove_sidecar_path(descriptor["partial"]["positions_path"])
        _remove_sidecar_path(descriptor["partial"]["offsets_path"])
        _remove_sidecar_path(descriptor["partial"].get("l1_path"))
        _remove_sidecar_path(descriptor["partial"].get("l2_path"))
    if descriptor.get("full") is not None:
        _remove_sidecar_path(descriptor["full"]["values_path"])
        _remove_sidecar_path(descriptor["full"]["positions_path"])
        _remove_sidecar_path(descriptor["full"].get("l1_path"))
        _remove_sidecar_path(descriptor["full"].get("l2_path"))
        for run in descriptor["full"].get("runs", ()):
            _remove_sidecar_path(run.get("values_path"))
            _remove_sidecar_path(run.get("positions_path"))
    if descriptor.get("opsi") is not None:
        _remove_sidecar_path(descriptor["opsi"]["values_path"])
        _remove_sidecar_path(descriptor["opsi"]["positions_path"])
        _remove_sidecar_path(descriptor["opsi"].get("mins_path"))
        _remove_sidecar_path(descriptor["opsi"].get("maxs_path"))


def _replace_levels_descriptor_tail(
    array: blosc2.NDArray, descriptor: dict, kind: str, old_size: int, persistent: bool
) -> None:
    target = descriptor["target"]
    token = descriptor["token"]
    dtype = np.dtype(descriptor["dtype"])
    new_size = int(array.shape[0])
    cparams = _normalize_index_cparams(descriptor.get("cparams"))
    for level, level_info in descriptor["levels"].items():
        segment_len = int(level_info["segment_len"])
        start_segment = old_size // segment_len
        prefix = _open_level_summary_handle(array, descriptor, level)[:start_segment]
        tail_start = start_segment * segment_len
        tail_values = _slice_values_for_target(array, target, tail_start, new_size)
        tail_summaries = _compute_segment_summaries(tail_values, dtype, segment_len)
        summaries = np.concatenate((prefix, tail_summaries)) if len(prefix) else tail_summaries
        sidecar = _store_array_sidecar(
            array, token, kind, "summary", level, summaries, persistent, cparams=cparams
        )
        level_info["path"] = sidecar["path"]
        level_info["dtype"] = sidecar["dtype"]
        level_info["nsegments"] = len(summaries)


def _replace_partial_descriptor_tail(
    array: blosc2.NDArray, descriptor: dict, old_size: int, persistent: bool
) -> None:
    del old_size
    target = descriptor["target"]
    partial = descriptor["partial"]
    cparams = _normalize_index_cparams(descriptor.get("cparams"))
    for key in ("values_path", "positions_path", "offsets_path", "l1_path", "l2_path"):
        _remove_sidecar_path(partial.get(key))
    if descriptor.get("ooc", False):
        rebuilt = _build_partial_descriptor_ooc(
            array,
            target,
            descriptor["token"],
            descriptor["kind"],
            np.dtype(descriptor["dtype"]),
            descriptor["optlevel"],
            persistent,
            cparams,
        )
    else:
        rebuilt = _build_partial_descriptor(
            array,
            descriptor["token"],
            descriptor["kind"],
            _values_for_target(array, target),
            descriptor["optlevel"],
            persistent,
            cparams,
        )
    descriptor["partial"] = rebuilt


def _replace_bucket_descriptor_tail(
    array: blosc2.NDArray, descriptor: dict, old_size: int, persistent: bool
) -> None:
    del old_size
    target = descriptor["target"]
    bucket = descriptor["bucket"]
    cparams = _normalize_index_cparams(descriptor.get("cparams"))
    for key in ("values_path", "bucket_positions_path", "offsets_path", "l1_path", "l2_path"):
        _remove_sidecar_path(bucket.get(key))
    if descriptor.get("ooc", False):
        rebuilt = _build_bucket_descriptor_ooc(
            array,
            target,
            descriptor["token"],
            descriptor["kind"],
            np.dtype(descriptor["dtype"]),
            descriptor["optlevel"],
            persistent,
            cparams,
        )
    else:
        rebuilt = _build_bucket_descriptor(
            array,
            descriptor["token"],
            descriptor["kind"],
            _values_for_target(array, target),
            descriptor["optlevel"],
            persistent,
            cparams,
        )
    descriptor["bucket"] = rebuilt


def _replace_full_descriptor(
    array: blosc2.NDArray,
    descriptor: dict,
    sorted_values: np.ndarray,
    positions: np.ndarray,
    persistent: bool,
) -> None:
    kind = descriptor["kind"]
    token = descriptor["token"]
    full = descriptor["full"]
    cparams = _normalize_index_cparams(descriptor.get("cparams"))
    for run in full.get("runs", ()):
        _remove_sidecar_path(run.get("values_path"))
        _remove_sidecar_path(run.get("positions_path"))
    _remove_sidecar_path(full.get("l1_path"))
    _remove_sidecar_path(full.get("l2_path"))
    _clear_cached_data(array, token)
    values_sidecar = _store_array_sidecar(
        array, token, kind, "full", "values", sorted_values, persistent, cparams=cparams
    )
    positions_sidecar = _store_array_sidecar(
        array, token, kind, "full", "positions", positions, persistent, cparams=cparams
    )
    full["values_path"] = values_sidecar["path"]
    full["positions_path"] = positions_sidecar["path"]
    full["runs"] = []
    full["next_run_id"] = 0
    _rebuild_full_navigation_sidecars(array, token, kind, full, sorted_values, persistent, cparams)


def _replace_full_descriptor_from_paths(
    array: blosc2.NDArray,
    descriptor: dict,
    values_path: Path,
    positions_path: Path,
    length: int,
) -> None:
    kind = descriptor["kind"]
    token = descriptor["token"]
    full = descriptor["full"]
    persistent = descriptor["persistent"]
    cparams = _normalize_index_cparams(descriptor.get("cparams"))
    if not persistent:
        raise ValueError("path-based full replacement requires persistent indexes")
    for run in full.get("runs", ()):
        _remove_sidecar_path(run.get("values_path"))
        _remove_sidecar_path(run.get("positions_path"))
    _remove_sidecar_path(full.get("l1_path"))
    _remove_sidecar_path(full.get("l2_path"))
    _clear_cached_data(array, token)
    final_values_path = _sidecar_path(array, token, kind, "full.values")
    final_positions_path = _sidecar_path(array, token, kind, "full.positions")
    _remove_sidecar_path(final_values_path)
    _remove_sidecar_path(final_positions_path)
    _stream_copy_sidecar_array(
        values_path,
        final_values_path,
        length,
        np.dtype(descriptor["dtype"]),
        (int(array.chunks[0]),),
        (int(array.blocks[0]),),
        cparams,
    )
    _stream_copy_sidecar_array(
        positions_path,
        final_positions_path,
        length,
        np.dtype(np.int64),
        (int(array.chunks[0]),),
        (int(array.blocks[0]),),
        cparams,
    )
    values_path.unlink(missing_ok=True)
    positions_path.unlink(missing_ok=True)
    full["values_path"] = final_values_path
    full["positions_path"] = final_positions_path
    full["runs"] = []
    full["next_run_id"] = 0
    _rebuild_full_navigation_sidecars_from_path(
        array,
        token,
        kind,
        full,
        final_values_path,
        np.dtype(descriptor["dtype"]),
        length,
        persistent,
        cparams,
    )


def _store_full_run_descriptor(
    array: blosc2.NDArray,
    descriptor: dict,
    run_id: int,
    sorted_values: np.ndarray,
    positions: np.ndarray,
) -> dict:
    kind = descriptor["kind"]
    token = descriptor["token"]
    persistent = descriptor["persistent"]
    cparams = _normalize_index_cparams(descriptor.get("cparams"))
    values_sidecar = _store_array_sidecar(
        array, token, kind, "full_run", f"{run_id}.values", sorted_values, persistent, cparams=cparams
    )
    positions_sidecar = _store_array_sidecar(
        array, token, kind, "full_run", f"{run_id}.positions", positions, persistent, cparams=cparams
    )
    return {
        "id": run_id,
        "length": len(sorted_values),
        "values_path": values_sidecar["path"],
        "positions_path": positions_sidecar["path"],
    }


def _append_full_descriptor(
    array: blosc2.NDArray, descriptor: dict, old_size: int, appended_values: np.ndarray
) -> None:
    full = descriptor.get("full")
    if full is None:
        raise RuntimeError("full-index metadata is not available")
    sorted_values, appended_positions = _keysort_values_with_positions(appended_values, old_size)
    run_id = int(full.get("next_run_id", 0))
    run = _store_full_run_descriptor(array, descriptor, run_id, sorted_values, appended_positions)
    runs = list(full.get("runs", ()))
    runs.append(run)
    full["runs"] = runs
    full["next_run_id"] = run_id + 1
    _clear_full_merge_cache(array, descriptor["token"])


def append_to_indexes(array: blosc2.NDArray, old_size: int, appended_values: np.ndarray) -> None:
    if _HOT_CACHE:
        _hot_cache_clear(scope=_array_key(array))
    store = _load_store(array)
    if not store["indexes"]:
        return

    for descriptor in store["indexes"].values():
        kind = descriptor["kind"]
        persistent = descriptor["persistent"]
        target = descriptor["target"]
        target_values = _values_from_numpy_target(appended_values, target)
        if descriptor.get("stale", False):
            continue
        if kind == "full":
            _append_full_descriptor(array, descriptor, old_size, target_values)
        elif kind == "partial":
            _replace_partial_descriptor_tail(array, descriptor, old_size, persistent)
        elif kind == "bucket":
            _replace_bucket_descriptor_tail(array, descriptor, old_size, persistent)
        _replace_levels_descriptor_tail(array, descriptor, kind, old_size, persistent)
        descriptor["shape"] = tuple(array.shape)
        descriptor["chunks"] = tuple(array.chunks)
        descriptor["blocks"] = tuple(array.blocks)
        descriptor["stale"] = False
    _save_store(array, store)
    _invalidate_query_cache(array)


def drop_index(array: blosc2.NDArray, field: str | None = None, name: str | None = None) -> None:
    store = _load_store(array)
    token = _resolve_index_token(store, field, name)
    descriptor = store["indexes"][token]
    _clear_cached_data(array, descriptor["token"])
    descriptor = store["indexes"].pop(token)
    _save_store(array, store)
    _drop_descriptor_sidecars(descriptor)
    _invalidate_query_cache(array)


def rebuild_index(array: blosc2.NDArray, field: str | None = None, name: str | None = None) -> dict:
    store = _load_store(array)
    token = _resolve_index_token(store, field, name)
    descriptor = store["indexes"][token]
    rebuild_kwargs = {}
    if descriptor["kind"] == "full":
        rebuild_kwargs["method"] = descriptor.get("full", {}).get("build_method")
    if descriptor["kind"] == "opsi":
        rebuild_kwargs["opsi_max_cycles"] = descriptor.get("opsi", {}).get("max_cycles")
    drop_index(array, field=descriptor["field"], name=descriptor["name"])
    if descriptor["target"]["source"] == "expression":
        operands = array.fields if array.dtype.fields is not None else {SELF_TARGET_NAME: array}
        return create_index(
            array,
            expression=descriptor["target"]["expression_key"],
            operands=operands,
            kind=blosc2.IndexKind(descriptor["kind"]),
            optlevel=descriptor["optlevel"],
            persistent=descriptor["persistent"],
            build="ooc" if descriptor.get("ooc", False) else "memory",
            name=descriptor["name"],
            **rebuild_kwargs,
        )
    return create_index(
        array,
        field=descriptor["field"],
        kind=blosc2.IndexKind(descriptor["kind"]),
        optlevel=descriptor["optlevel"],
        persistent=descriptor["persistent"],
        build="ooc" if descriptor.get("ooc", False) else "memory",
        name=descriptor["name"],
        **rebuild_kwargs,
    )


def _full_compaction_runs(array: blosc2.NDArray, descriptor: dict, workdir: Path) -> list[SortedRun]:
    full = descriptor["full"]
    dtype = np.dtype(descriptor["dtype"])
    runs = []
    base_length = int(array.shape[0]) - sum(int(run["length"]) for run in full.get("runs", ()))
    if full["values_path"] is not None and full["positions_path"] is not None:
        base_values_path = _copy_sidecar_to_temp_run(
            full["values_path"], base_length, dtype, workdir, "compact_base_values"
        )
        base_positions_path = _copy_sidecar_to_temp_run(
            full["positions_path"], base_length, np.dtype(np.int64), workdir, "compact_base_positions"
        )
        runs.append(SortedRun(base_values_path, base_positions_path, base_length))
    else:
        values_handle, positions_handle = _load_full_sidecar_handles(array, descriptor)
        base_values_path = _copy_sidecar_handle_to_temp_run(
            values_handle, base_length, dtype, workdir, "compact_base_values"
        )
        base_positions_path = _copy_sidecar_handle_to_temp_run(
            positions_handle, base_length, np.dtype(np.int64), workdir, "compact_base_positions"
        )
        runs.append(SortedRun(base_values_path, base_positions_path, base_length))

    for run in full.get("runs", ()):
        run_length = int(run["length"])
        run_id = int(run["id"])
        if run["values_path"] is not None and run["positions_path"] is not None:
            run_values_path = _copy_sidecar_to_temp_run(
                run["values_path"], run_length, dtype, workdir, f"run_{run_id}_values"
            )
            run_positions_path = _copy_sidecar_to_temp_run(
                run["positions_path"], run_length, np.dtype(np.int64), workdir, f"run_{run_id}_positions"
            )
            runs.append(SortedRun(run_values_path, run_positions_path, run_length))
            continue
        run_values_handle, run_positions_handle = _load_full_run_sidecar_handles(array, descriptor, run)
        run_values_path = _copy_sidecar_handle_to_temp_run(
            run_values_handle, run_length, dtype, workdir, f"run_{run_id}_values"
        )
        run_positions_path = _copy_sidecar_handle_to_temp_run(
            run_positions_handle, run_length, np.dtype(np.int64), workdir, f"run_{run_id}_positions"
        )
        runs.append(SortedRun(run_values_path, run_positions_path, run_length))
    return runs


def compact_index(array: blosc2.NDArray, field: str | None = None, name: str | None = None) -> dict:
    store = _load_store(array)
    token = _resolve_index_token(store, field, name)
    descriptor = store["indexes"][token]
    if descriptor["kind"] != "full":
        raise NotImplementedError("compact_index() is currently only implemented for full indexes")
    if descriptor.get("stale", False):
        raise RuntimeError("cannot compact a stale index; rebuild it first")

    full = descriptor["full"]
    if not full.get("runs"):
        if full.get("l1_path") is None or full.get("l2_path") is None:
            cparams = _normalize_index_cparams(descriptor.get("cparams"))
            dtype = np.dtype(descriptor["dtype"])
            _remove_sidecar_path(full.get("l1_path"))
            _remove_sidecar_path(full.get("l2_path"))
            if descriptor["persistent"] and full.get("values_path") is not None:
                _rebuild_full_navigation_sidecars_from_path(
                    array,
                    descriptor["token"],
                    descriptor["kind"],
                    full,
                    full["values_path"],
                    dtype,
                    int(array.shape[0]),
                    descriptor["persistent"],
                    cparams,
                )
            else:
                values_handle, _ = _load_full_sidecar_handles(array, descriptor)
                _rebuild_full_navigation_sidecars_from_handle(
                    array,
                    descriptor["token"],
                    descriptor["kind"],
                    full,
                    values_handle,
                    dtype,
                    int(array.shape[0]),
                    descriptor["persistent"],
                    cparams,
                )
        _clear_full_merge_cache(array, descriptor["token"])
        _save_store(array, store)
        _invalidate_query_cache(array)
        return _copy_descriptor(descriptor)

    dtype = np.dtype(descriptor["dtype"])
    with tempfile.TemporaryDirectory(prefix="blosc2-index-compact-", dir=_tmpdir_for_array(array)) as tmpdir:
        workdir = Path(tmpdir)
        runs = _full_compaction_runs(array, descriptor, workdir)
        merge_buffer_items = max(int(array.chunks[0]), FULL_OOC_MERGE_BUFFER_ITEMS)
        merge_id = 0
        while len(runs) > 1:
            next_runs = []
            for idx in range(0, len(runs), 2):
                if idx + 1 >= len(runs):
                    next_runs.append(runs[idx])
                    continue
                next_runs.append(
                    _merge_run_pair(runs[idx], runs[idx + 1], workdir, dtype, merge_id, merge_buffer_items)
                )
                merge_id += 1
            runs = next_runs
        final_run = runs[0]
        if descriptor["persistent"]:
            _replace_full_descriptor_from_paths(
                array, descriptor, final_run.values_path, final_run.positions_path, final_run.length
            )
        else:
            sorted_values = blosc2.open(str(final_run.values_path), mode="r", mmap_mode=_INDEX_MMAP_MODE)[:]
            positions = blosc2.open(str(final_run.positions_path), mode="r", mmap_mode=_INDEX_MMAP_MODE)[:]
            _replace_full_descriptor(array, descriptor, sorted_values, positions, descriptor["persistent"])
            del sorted_values, positions
            final_run.values_path.unlink(missing_ok=True)
            final_run.positions_path.unlink(missing_ok=True)

    _clear_full_merge_cache(array, descriptor["token"])
    _save_store(array, store)
    _invalidate_query_cache(array)
    return _copy_descriptor(descriptor)


def get_indexes(array: blosc2.NDArray) -> list[Index]:
    store = _load_store(array)
    return [Index(array, key) for key in sorted(store["indexes"])]


def get_index(array: blosc2.NDArray, field: str | None = None, name: str | None = None) -> Index:
    store = _load_store(array)
    token = _resolve_index_token(store, field, name)
    return Index(array, token)


def mark_indexes_stale(array: blosc2.NDArray) -> None:
    if _HOT_CACHE:
        _hot_cache_clear(scope=_array_key(array))
    if not _may_have_indexes(array):
        return
    store = _load_store(array)
    if not store["indexes"]:
        return
    changed = False
    for descriptor in store["indexes"].values():
        if not descriptor.get("stale", False):
            descriptor["stale"] = True
            changed = True
    if changed:
        _save_store(array, store)
        _invalidate_query_cache(array)


def _descriptor_for(array: blosc2.NDArray, field: str | None) -> dict | None:
    return _descriptor_for_target(array, _field_target_descriptor(field))


def _descriptor_for_target(
    array: blosc2.NDArray, target: dict, array_to_col: dict | None = None
) -> dict | None:
    token = _target_token(target)
    if array_to_col is not None and token == SELF_TARGET_NAME:
        col_name = array_to_col.get(id(array))
        if col_name is not None:
            token = col_name
    descriptor = _load_store(array)["indexes"].get(token)
    if descriptor is None or descriptor.get("stale", False):
        return None
    # In compact stores every column shares one urlpath, so the urlpath-keyed
    # index store can hand back a *sibling* column's descriptor.  When an owner
    # was registered for this (array_key, token), require *array* to be it;
    # otherwise this predicate is on a different column that merely shares the
    # urlpath and (post column-alignment) the same shape/chunks.
    owner_id = _DESCRIPTOR_OWNERS.get((_array_key(array), token))
    if owner_id is not None and owner_id != id(array):
        return None
    if descriptor.get("version") != INDEX_FORMAT_VERSION:
        return None
    if descriptor.get("kind") == "bucket":
        bucket = descriptor.get("bucket", {})
        if bucket.get("layout") != "chunk-local-v1" or "values_path" not in bucket:
            return None
    if descriptor.get("kind") == "partial":
        partial = descriptor.get("partial", {})
        if partial.get("layout") != "chunk-local-v1" or "values_path" not in partial:
            return None
    descriptor_shape = tuple(descriptor.get("shape", ()))
    if isinstance(array, blosc2.RemoteArray):
        if len(descriptor_shape) != 1 or descriptor_shape[0] < array.shape[0]:
            return None
    elif descriptor_shape != tuple(array.shape):
        return None
    if tuple(descriptor.get("chunks", ())) != tuple(array.chunks):
        return None
    return descriptor


def _open_level_summary_handle(array: blosc2.NDArray, descriptor: dict, level: str):
    level_info = descriptor["levels"][level]
    return _open_sidecar_handle(array, descriptor["token"], "summary_handle", level, level_info["path"])


def _candidate_units_from_summary_handle(summary_handle, op: str, value, dtype: np.dtype) -> np.ndarray:
    value = _normalize_scalar(value, dtype)
    return blosc2.blosc2_ext._summary_candidates(summary_handle, dtype, _comparison_bounds(op, value))


def _full_merge_cache_key(array: blosc2.NDArray, token: str, name: str):
    return _data_cache_key(array, token, "full_merged", name)


def _clear_full_merge_cache(array: blosc2.NDArray, token: str) -> None:
    _DATA_CACHE.pop(_full_merge_cache_key(array, token, "values"), None)
    _DATA_CACHE.pop(_full_merge_cache_key(array, token, "positions"), None)


def _load_full_navigation_handles(array: blosc2.NDArray, descriptor: dict):
    full = descriptor.get("full")
    if full is None:
        raise RuntimeError("full-index metadata is not available")
    token = descriptor["token"]
    l1 = _open_sidecar_handle(array, token, "full_nav_handle", "l1", full.get("l1_path"))
    l2 = _open_sidecar_handle(array, token, "full_nav_handle", "l2", full.get("l2_path"))
    return l1, l2


def _load_full_sidecar_handles(array: blosc2.NDArray, descriptor: dict):
    full = descriptor.get("full")
    if full is None:
        raise RuntimeError("full-index metadata is not available")
    token = descriptor["token"]
    values_sidecar = _open_sidecar_handle(array, token, "full_handle", "values", full["values_path"])
    positions_sidecar = _open_sidecar_handle(
        array, token, "full_handle", "positions", full["positions_path"]
    )
    return values_sidecar, positions_sidecar


def _load_opsi_sidecar_handles(array: blosc2.NDArray, descriptor: dict):
    opsi = descriptor.get("opsi")
    if opsi is None:
        raise RuntimeError("OPSI-index metadata is not available")
    token = descriptor["token"]
    values_sidecar = _open_sidecar_handle(array, token, "opsi_handle", "values", opsi["values_path"])
    positions_sidecar = _open_sidecar_handle(
        array, token, "opsi_handle", "positions", opsi["positions_path"]
    )
    return values_sidecar, positions_sidecar


def _load_opsi_navigation_handles(array: blosc2.NDArray, descriptor: dict):
    opsi = descriptor.get("opsi")
    if opsi is None:
        raise RuntimeError("OPSI-index metadata is not available")
    token = descriptor["token"]
    mins_sidecar = _open_sidecar_handle(array, token, "opsi_nav_handle", "mins", opsi.get("mins_path"))
    maxs_sidecar = _open_sidecar_handle(array, token, "opsi_nav_handle", "maxs", opsi.get("maxs_path"))
    return mins_sidecar, maxs_sidecar


def _load_full_run_sidecar_handles(array: blosc2.NDArray, descriptor: dict, run: dict):
    run_id = int(run["id"])
    token = descriptor["token"]
    values_sidecar = _open_sidecar_handle(
        array, token, "full_run_handle", f"{run_id}.values", run["values_path"]
    )
    positions_sidecar = _open_sidecar_handle(
        array, token, "full_run_handle", f"{run_id}.positions", run["positions_path"]
    )
    return values_sidecar, positions_sidecar


def _load_partial_l1_handle(array: blosc2.NDArray, descriptor: dict):
    partial = descriptor.get("partial")
    if partial is None:
        raise RuntimeError("partial-index metadata is not available")
    token = descriptor["token"]
    return _open_sidecar_handle(array, token, "partial_nav_handle", "l1", partial["l1_path"])


def _load_partial_sidecar_handles(array: blosc2.NDArray, descriptor: dict):
    partial = descriptor.get("partial")
    if partial is None:
        raise RuntimeError("partial-index metadata is not available")
    token = descriptor["token"]
    values_sidecar = _open_sidecar_handle(array, token, "partial_handle", "values", partial["values_path"])
    positions_sidecar = _open_sidecar_handle(
        array, token, "partial_handle", "positions", partial["positions_path"]
    )
    l2_sidecar = _open_sidecar_handle(array, token, "partial_nav_handle", "l2", partial["l2_path"])
    return values_sidecar, positions_sidecar, l2_sidecar


def _load_bucket_l1_handle(array: blosc2.NDArray, descriptor: dict):
    bucket = descriptor.get("bucket")
    if bucket is None:
        raise RuntimeError("bucket index metadata is not available")
    token = descriptor["token"]
    return _open_sidecar_handle(array, token, "bucket_nav_handle", "l1", bucket["l1_path"])


def _load_bucket_sidecar_handles(array: blosc2.NDArray, descriptor: dict):
    bucket = descriptor.get("bucket")
    if bucket is None:
        raise RuntimeError("bucket index metadata is not available")
    token = descriptor["token"]
    values_sidecar = _open_sidecar_handle(array, token, "bucket_handle", "values", bucket["values_path"])
    bucket_sidecar = _open_sidecar_handle(
        array, token, "bucket_handle", "bucket_positions", bucket["bucket_positions_path"]
    )
    l2_sidecar = _open_sidecar_handle(array, token, "bucket_nav_handle", "l2", bucket["l2_path"])
    return values_sidecar, bucket_sidecar, l2_sidecar


def _normalize_scalar(value, dtype: np.dtype):
    if isinstance(value, np.generic) and dtype.kind not in "Mm":
        value = value.item()
    if isinstance(value, float) and np.isnan(value):
        raise ValueError("NaN comparisons are not indexable")
    if dtype.kind in "biu" and isinstance(value, (int, float)):
        # Bind fractional and out-of-range limits separately for each side.
        return value
    if (
        dtype.kind in "SU"
        and isinstance(value, (str, bytes))
        and len(value) > dtype.itemsize // (4 if dtype.kind == "U" else 1)
    ):
        raise ValueError("Truncating a search key changes its ordering")
    return np.asarray(value, dtype=dtype)[()]


def _comparison_bounds(op, value):
    if op not in {"==", "<", "<=", ">", ">="}:
        raise ValueError(f"unsupported comparison operator {op!r}")
    lower = value if op in {"==", ">", ">="} else None
    upper = value if op in {"==", "<", "<="} else None
    return lower, op != ">", upper, op != "<"


def _operand_target(operand) -> tuple[blosc2.NDArray, str | None] | None:
    if isinstance(operand, blosc2.NDField):
        return operand.ndarr, operand.field
    if isinstance(operand, (blosc2.NDArray, blosc2.RemoteArray)):
        return operand, None
    return None


def _literal_value(node: ast.AST):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        value = _literal_value(node.operand)
        if isinstance(value, bool):
            raise ValueError("boolean negation is not a scalar literal here")
        return -value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _literal_value(node.operand)
    raise ValueError("node is not a supported scalar literal")


def _flip_operator(op: str) -> str:
    return {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "==": "=="}[op]


def _compare_operator(node: ast.AST) -> str | None:
    if isinstance(node, ast.Eq):
        return "=="
    if isinstance(node, ast.Lt):
        return "<"
    if isinstance(node, ast.LtE):
        return "<="
    if isinstance(node, ast.Gt):
        return ">"
    if isinstance(node, ast.GtE):
        return ">="
    return None


def _compare_target_from_node(node: ast.AST, operands: dict) -> tuple[blosc2.NDArray, dict] | None:
    if isinstance(node, ast.Name):
        operand = operands.get(node.id)
        target = _operand_target(operand) if operand is not None else None
        if target is None:
            return None
        base, field = target
        if base.ndim != 1:
            return None
        return base, _field_target_descriptor(field)

    normalized = _normalize_expression_node(node, operands)
    if normalized is None:
        return None
    base, expression_key, dependencies = normalized
    return base, _expression_target_descriptor(ast.unparse(node), expression_key, dependencies)


def _target_from_compare(
    node: ast.Compare, operands: dict
) -> tuple[blosc2.NDArray, dict, str, object] | None:
    if len(node.ops) != 1 or len(node.comparators) != 1:
        return None
    op = _compare_operator(node.ops[0])
    if op is None:
        return None

    try:
        left_target = _compare_target_from_node(node.left, operands)
        right_target = _compare_target_from_node(node.comparators[0], operands)
        if left_target is not None:
            value = _literal_value(node.comparators[0])
        elif right_target is not None:
            value = _literal_value(node.left)
            op = _flip_operator(op)
        else:
            return None
    except ValueError:
        return None

    base, target = left_target if left_target is not None else right_target
    return base, target, op, value


def _finest_level(descriptor: dict) -> str:
    level_names = tuple(descriptor["levels"])
    return level_names[-1]


def _plan_segment_compare(
    node: ast.Compare, operands: dict, array_to_col: dict | None = None
) -> SegmentPredicatePlan | None:
    target = _target_from_compare(node, operands)
    if target is None:
        return None
    base, target_info, op, value = target
    descriptor = _descriptor_for_target(base, target_info, array_to_col)
    if descriptor is None:
        return None
    level = _finest_level(descriptor)
    level_info = descriptor["levels"][level]
    dtype = np.dtype(descriptor["dtype"])
    try:
        summaries = _open_level_summary_handle(base, descriptor, level)
        candidate_units = _candidate_units_from_summary_handle(summaries, op, value, dtype)
    except (RuntimeError, ValueError, TypeError):
        return None
    return SegmentPredicatePlan(
        base=base,
        candidate_units=candidate_units,
        descriptor=descriptor,
        target=target_info,
        field=_target_field(target_info),
        level=level,
        segment_len=level_info["segment_len"],
    )


def _grid_compatible_segment_plans(left: SegmentPredicatePlan, right: SegmentPredicatePlan) -> bool:
    """Whether two segment plans share an identical row→segment grid.

    Segments are row-aligned (segment ``i`` always covers rows
    ``[i*segment_len, (i+1)*segment_len)``), so two plans with the same level,
    ``segment_len``, candidate-mask shape, and row count map every segment index
    to the same rows — even when they belong to *different* columns.  This is
    what lets cross-column AND/OR intersect their per-segment candidate masks.
    Compact-store columns that join the auto-aligned fast-eval grid share
    ``segment_len``; columns excluded from alignment may not, and fall back.
    """
    return (
        left.level == right.level
        and left.segment_len == right.segment_len
        and left.candidate_units.shape == right.candidate_units.shape
        and int(left.base.shape[0]) == int(right.base.shape[0])
    )


def _segment_plan_scan_rows(plan: SegmentPredicatePlan) -> int:
    """Estimated rows the downstream scan must visit for *plan* (selectivity)."""
    return int(np.count_nonzero(plan.candidate_units)) * int(plan.segment_len)


def _merge_segment_plans(
    left: SegmentPredicatePlan, right: SegmentPredicatePlan, op: str
) -> SegmentPredicatePlan | None:
    if not _grid_compatible_segment_plans(left, right):
        # Different columns can carry indexes on incompatible grids (e.g. a
        # column excluded from the aligned fast-eval set).  We cannot combine
        # their per-segment masks directly.
        if op == "and":
            # AND pruning by a *superset* of the true candidates is always
            # correct, because the downstream scan re-evaluates the full
            # predicate per row.  Keep whichever single side prunes more so we
            # never do worse than single-column pruning.
            return left if _segment_plan_scan_rows(left) <= _segment_plan_scan_rows(right) else right
        # OR cannot be pruned to one side's segments — the other column may
        # match rows in segments this side discarded.  Fall back to full scan.
        return None
    if op == "and":
        candidate_units = left.candidate_units & right.candidate_units
    else:
        candidate_units = left.candidate_units | right.candidate_units
    return SegmentPredicatePlan(
        base=left.base,
        candidate_units=candidate_units,
        descriptor=left.descriptor,
        target=left.target,
        field=left.field,
        level=left.level,
        segment_len=left.segment_len,
    )


def _plan_segment_boolop(
    node: ast.BoolOp, operands: dict, array_to_col: dict | None = None
) -> SegmentPredicatePlan | None:
    op = "and" if isinstance(node.op, ast.And) else "or" if isinstance(node.op, ast.Or) else None
    if op is None:
        return None
    plans = [_plan_segment_node(value, operands, array_to_col) for value in node.values]
    if op == "and":
        plans = [plan for plan in plans if plan is not None]
        if not plans:
            return None
    elif any(plan is None for plan in plans):
        return None

    plan = plans[0]
    for other in plans[1:]:
        merged = _merge_segment_plans(plan, other, op)
        if merged is None:
            return None
        plan = merged
    return plan


def _plan_segment_bitop(
    node: ast.BinOp, operands: dict, array_to_col: dict | None = None
) -> SegmentPredicatePlan | None:
    if isinstance(node.op, ast.BitAnd):
        op = "and"
    elif isinstance(node.op, ast.BitOr):
        op = "or"
    else:
        return None

    left = _plan_segment_node(node.left, operands, array_to_col)
    right = _plan_segment_node(node.right, operands, array_to_col)
    if op == "and":
        if left is None:
            return right
        if right is None:
            return left
        return _merge_segment_plans(left, right, op)
    if left is None or right is None:
        return None
    return _merge_segment_plans(left, right, op)


def _plan_segment_node(
    node: ast.AST, operands: dict, array_to_col: dict | None = None
) -> SegmentPredicatePlan | None:
    if isinstance(node, ast.Compare):
        return _plan_segment_compare(node, operands, array_to_col)
    if isinstance(node, ast.BoolOp):
        return _plan_segment_boolop(node, operands, array_to_col)
    if isinstance(node, ast.BinOp):
        return _plan_segment_bitop(node, operands, array_to_col)
    return None


def _plan_exact_compare(
    node: ast.Compare, operands: dict, array_to_col: dict | None = None
) -> ExactPredicatePlan | None:
    target = _target_from_compare(node, operands)
    if target is None:
        return None
    base, target_info, op, value = target
    descriptor = _descriptor_for_target(base, target_info, array_to_col)
    if descriptor is None or descriptor.get("kind") not in {"bucket", "partial", "full", "opsi"}:
        return None
    try:
        value = _normalize_scalar(value, np.dtype(descriptor["dtype"]))
    except (RuntimeError, ValueError, TypeError):
        return None
    if op not in {"==", "<", "<=", ">", ">="}:
        return None
    return ExactPredicatePlan(
        base, descriptor, target_info, _target_field(target_info), *_comparison_bounds(op, value)
    )


def _same_base(left: ExactPredicatePlan, right: ExactPredicatePlan) -> bool:
    return left.base is right.base and left.descriptor["token"] == right.descriptor["token"]


def _merge_lower_bound(
    left: object | None, left_inclusive: bool, right: object | None, right_inclusive: bool
) -> tuple[object | None, bool]:
    if left is None:
        return right, right_inclusive
    if right is None:
        return left, left_inclusive
    if left < right:
        return right, right_inclusive
    if left > right:
        return left, left_inclusive
    return left, left_inclusive and right_inclusive


def _merge_upper_bound(
    left: object | None, left_inclusive: bool, right: object | None, right_inclusive: bool
) -> tuple[object | None, bool]:
    if left is None:
        return right, right_inclusive
    if right is None:
        return left, left_inclusive
    if left < right:
        return left, left_inclusive
    if left > right:
        return right, right_inclusive
    return left, left_inclusive and right_inclusive


def _merge_exact_plans(
    left: ExactPredicatePlan, right: ExactPredicatePlan, op: str
) -> ExactPredicatePlan | None:
    if op != "and" or not _same_base(left, right):
        return None
    lower, lower_inclusive = _merge_lower_bound(
        left.lower, left.lower_inclusive, right.lower, right.lower_inclusive
    )
    upper, upper_inclusive = _merge_upper_bound(
        left.upper, left.upper_inclusive, right.upper, right.upper_inclusive
    )
    return ExactPredicatePlan(
        base=left.base,
        descriptor=left.descriptor,
        target=left.target,
        field=left.field,
        lower=lower,
        lower_inclusive=lower_inclusive,
        upper=upper,
        upper_inclusive=upper_inclusive,
    )


def _plan_exact_conjunction(
    node: ast.AST, operands: dict, array_to_col: dict | None = None
) -> list[ExactPredicatePlan] | None:
    if isinstance(node, ast.Compare):
        plan = _plan_exact_compare(node, operands, array_to_col)
        return None if plan is None else [plan]
    if isinstance(node, ast.BoolOp):
        if not isinstance(node.op, ast.And):
            return None
        plans = []
        for value in node.values:
            subplans = _plan_exact_conjunction(value, operands, array_to_col)
            if subplans is None:
                return None
            plans.extend(subplans)
        return plans
    if isinstance(node, ast.BinOp):
        if not isinstance(node.op, ast.BitAnd):
            return None
        left = _plan_exact_conjunction(node.left, operands, array_to_col)
        right = _plan_exact_conjunction(node.right, operands, array_to_col)
        if left is None and right is None:
            return None
        if left is None:
            return right
        if right is None:
            return left
        return left + right
    return None


def _plan_exact_boolop(
    node: ast.BoolOp, operands: dict, array_to_col: dict | None = None
) -> ExactPredicatePlan | None:
    if not isinstance(node.op, ast.And):
        return None
    plans = [_plan_exact_node(value, operands, array_to_col) for value in node.values]
    if any(plan is None for plan in plans):
        return None
    plan = plans[0]
    for other in plans[1:]:
        merged = _merge_exact_plans(plan, other, "and")
        if merged is None:
            return None
        plan = merged
    return plan


def _plan_exact_bitop(
    node: ast.BinOp, operands: dict, array_to_col: dict | None = None
) -> ExactPredicatePlan | None:
    if not isinstance(node.op, ast.BitAnd):
        return None
    left = _plan_exact_node(node.left, operands, array_to_col)
    right = _plan_exact_node(node.right, operands, array_to_col)
    if left is None or right is None:
        return None
    return _merge_exact_plans(left, right, "and")


def _plan_exact_node(
    node: ast.AST, operands: dict, array_to_col: dict | None = None
) -> ExactPredicatePlan | None:
    if isinstance(node, ast.Compare):
        return _plan_exact_compare(node, operands, array_to_col)
    if isinstance(node, ast.BoolOp):
        return _plan_exact_boolop(node, operands, array_to_col)
    if isinstance(node, ast.BinOp):
        return _plan_exact_bitop(node, operands, array_to_col)
    return None


def _range_is_empty(plan: ExactPredicatePlan) -> bool:
    if plan.lower is None or plan.upper is None:
        return False
    if plan.lower < plan.upper:
        return False
    if plan.lower > plan.upper:
        return True
    return not (plan.lower_inclusive and plan.upper_inclusive)


def _chunk_nav_supports_selective_ooc_lookup(array: blosc2.NDArray, descriptor: dict, kind: str) -> bool:
    if descriptor.get("kind") != kind or not descriptor.get("persistent", False):
        return False
    meta = descriptor.get("bucket" if kind == "bucket" else "partial")
    if meta is None or meta.get("layout") != "chunk-local-v1":
        return False
    required_paths = ("values_path", "l1_path", "l2_path")
    if any(meta.get(name) is None for name in required_paths):
        return False
    if kind == "bucket":
        if meta.get("bucket_positions_path") is None:
            return False
        try:
            values_sidecar, bucket_sidecar, l2_sidecar = _load_bucket_sidecar_handles(array, descriptor)
        except Exception:
            return False
        return (
            _supports_block_reads(array)
            and _supports_block_reads(values_sidecar)
            and _supports_block_reads(bucket_sidecar)
            and _supports_block_reads(l2_sidecar)
        )
    if meta.get("positions_path") is None:
        return False
    try:
        values_sidecar, positions_sidecar, l2_sidecar = _load_partial_sidecar_handles(array, descriptor)
    except Exception:
        return False
    return (
        _supports_block_reads(array)
        and _supports_block_reads(values_sidecar)
        and _supports_block_reads(positions_sidecar)
        and _supports_block_reads(l2_sidecar)
    )


def _gather_mmap_source(where_x):
    """Return a cached mmap handle for *where_x* for use in repeated gather operations.

    On Windows mmap is disabled (see ``_INDEX_MMAP_MODE``), so the original handle
    is returned unchanged.
    """
    if _INDEX_MMAP_MODE is None:
        return where_x
    urlpath = getattr(where_x, "urlpath", None)
    if not _supports_block_reads(where_x) or urlpath is None:
        return where_x
    _purge_stale_persistent_caches()
    urlpath = str(urlpath)
    if urlpath.endswith(".b2z") or where_x.schunk._has_postfilter:
        return where_x
    # Drop the cached mapping if the file was overwritten in place since we mapped it.
    _refresh_persistent_caches(urlpath)
    handle = _GATHER_MMAP_HANDLES.get(urlpath)
    if handle is None:
        handle = blosc2.open(urlpath, mode="r", mmap_mode=_INDEX_MMAP_MODE)
        _GATHER_MMAP_HANDLES[urlpath] = handle
    return handle


def _bit_count_sum(masks: np.ndarray) -> int:
    if masks.dtype == bool:
        return int(np.count_nonzero(masks))
    return sum(int(mask).bit_count() for mask in masks.tolist())


def _lookup_index(plan: ExactPredicatePlan) -> tuple[np.ndarray, int, int]:
    array, descriptor = plan.base, plan.descriptor
    kind = descriptor["kind"]
    if _range_is_empty(plan):
        empty = np.empty((0, 0), dtype=bool) if kind == "bucket" else np.empty(0, dtype=np.int64)
        return empty, 0, 0

    meta = descriptor[kind]
    buckets = 0
    if kind == "full":
        values, ids = _load_full_sidecar_handles(array, descriptor)
        chunk = int(meta.get("sidecar_chunk_len", values.chunks[0]))
        block = int(meta.get("sidecar_block_len", values.blocks[0]))
        # A non-aligned block grid can cross a chunk. Search those chunks directly.
        if "l1_path" in meta and "l2_path" in meta:
            bounds, segments = _load_full_navigation_handles(array, descriptor)
        else:
            bounds = segments = None
        if chunk % block:
            segments = None
        runs = [(values, ids, bounds, None, segments, chunk, block if segments is not None else 0)]
        for run in meta.get("runs", ()):
            values, ids = _load_full_run_sidecar_handles(array, descriptor, run)
            runs.append((values, ids, None, None, None, int(values.chunks[0]), 0))
    elif kind == "opsi":
        values, ids = _load_opsi_sidecar_handles(array, descriptor)
        starts, ends = _load_opsi_navigation_handles(array, descriptor)
        block = int(meta.get("block_len", values.blocks[0]))
        runs = [(values, ids, starts, ends, None, block, 0)]
    else:
        if kind == "bucket":
            buckets = int(meta["bucket_count"])
            bounds = _load_bucket_l1_handle(array, descriptor)
            values, ids, segments = _load_bucket_sidecar_handles(array, descriptor)
        else:
            bounds = _load_partial_l1_handle(array, descriptor)
            values, ids, segments = _load_partial_sidecar_handles(array, descriptor)
        runs = [(values, ids, bounds, None, segments, int(meta["chunk_len"]), int(meta["nav_segment_len"]))]
    workers = 1 if blosc2.IS_WASM else blosc2.nthreads
    return blosc2.blosc2_ext._index_lookup(
        runs,
        plan,
        local=kind == "partial",
        buckets=buckets,
        workers=workers,
        lossy_bits=int(meta.get("value_lossy_bits", 0)) if buckets else 0,
    )[:3]


def _exact_positions_from_plan(plan: ExactPredicatePlan) -> np.ndarray | None:
    if plan.descriptor["kind"] in {"full", "opsi", "partial"}:
        return _lookup_index(plan)[0]
    return None


def _multi_exact_positions(plans: list[ExactPredicatePlan]) -> tuple[blosc2.NDArray, np.ndarray] | None:
    if not plans:
        return None
    base = plans[0].base
    merged_by_target: dict[str, ExactPredicatePlan] = {}
    for plan in plans:
        if plan.base is not base:
            return None
        key = plan.descriptor["token"]
        current = merged_by_target.get(key)
        if current is None:
            merged_by_target[key] = plan
            continue
        merged = _merge_exact_plans(current, plan, "and")
        if merged is None:
            return None
        merged_by_target[key] = merged

    exact_arrays = []
    for plan in merged_by_target.values():
        positions = _exact_positions_from_plan(plan)
        if positions is None:
            return None
        exact_arrays.append(np.asarray(positions, dtype=np.int64))

    result = exact_arrays[0]
    for other in exact_arrays[1:]:
        result = np.intersect1d(result, other, assume_unique=False)
    return base, result


def _plan_cross_column_exact(plans: list[ExactPredicatePlan]) -> IndexPlan | None:
    """Try cross-column refinement when plans span different base NDArrays.

    When a conjunction has predicates on different columns (e.g. ``tips > 100
    AND km > 0 AND sec > 0``) and one of those columns has a FULL/PARTIAL
    index that can return compact exact positions, use those positions as a
    pre-filter.  The remaining comparison predicates are evaluated only on
    the candidate positions, skipping a full table scan.

    Returns an ``IndexPlan`` with ``partial_exact_positions`` and
    ``refine_plans`` when a compact candidate set is found, or ``None``.
    """
    threshold = _cross_column_threshold(plans)
    for plan in plans:
        positions = _exact_positions_from_plan(plan)
        if positions is None:
            continue
        positions = np.asarray(positions, dtype=np.int64)
        if len(positions) == 0 or len(positions) > threshold:
            continue
        # Compact exact positions found for this column's index.
        # The caller (``_try_index_where``) will evaluate the full
        # expression on these positions to refine against other
        # predicates.
        descriptor = _copy_descriptor(plan.descriptor)
        return IndexPlan(
            True,
            "cross-column exact refinement",
            descriptor=descriptor,
            base=plan.base,
            target=plan.descriptor.get("target"),
            field=plan.field,
            level=plan.descriptor["kind"],
            total_units=int(plan.base.shape[0]),
            selected_units=len(positions),
            partial_exact_positions=positions,
        )
    return None


def _cross_column_threshold(plans: list[ExactPredicatePlan]) -> int:
    """Return the maximum number of exact positions worth refining against.

    If the candidate set is too large the refinement cost (reading extra
    columns at every candidate position) outweighs the benefit over a
    full scan.  Cap at the smallest column size to stay conservative.
    """
    if not plans:
        return 100_000
    min_nrows = min(int(p.base.shape[0]) for p in plans)
    return min(100_000, max(1, min_nrows // 10))


def _plan_multi_exact_query(plans: list[ExactPredicatePlan]) -> IndexPlan | None:
    multi_exact = _multi_exact_positions(plans)
    if multi_exact is not None:
        base, exact_positions = multi_exact
        if len(exact_positions) >= int(base.shape[0]):
            return None
        descriptor = _copy_descriptor(plans[0].descriptor)
        lookup_path = None
        if descriptor["kind"] == "partial":
            lookup_path = (
                "chunk-nav-ooc"
                if _chunk_nav_supports_selective_ooc_lookup(base, descriptor, "partial")
                else "chunk-nav"
            )
        return IndexPlan(
            True,
            "multi-field positional indexes selected",
            descriptor=descriptor,
            base=base,
            target=plans[0].descriptor.get("target"),
            field=None,
            level="partial",
            total_units=int(base.shape[0]),
            selected_units=len(exact_positions),
            exact_positions=exact_positions,
            lookup_path=lookup_path,
        )
    # Cross-column fallback: try each plan's index individually.  If one
    # column's index produces compact exact positions we can use them as a
    # pre-filter and refine the remaining predicates cheaply.
    cross_col = _plan_cross_column_exact(plans)
    if cross_col is not None:
        return cross_col
    return None


#: Decline a bucket plan that would touch more than this fraction of the column's
#: blocks.  Buckets are far smaller than blocks, so a mask can select few buckets
#: and still force a read of nearly every block — at which point the scattered
#: reads cost more than the linear scan the index is meant to replace.
_BUCKET_MAX_BLOCK_FRACTION = 0.5


def _bucket_block_fraction(bucket_masks: np.ndarray, bucket: dict) -> float:
    """Fraction of the column's blocks that *bucket_masks* forces a read of.

    Selectivity in buckets overstates what the index saves: a read decompresses a
    whole block, so the cost unit is the block, not the bucket.
    """
    masks = np.asarray(bucket_masks, dtype=bool)
    if masks.size == 0:
        return 0.0
    # A bucket at least as wide as a block covers whole blocks, so the clamp to 1
    # is not a special case: the grouping below then reduces to the mask itself,
    # and the fraction of blocks read equals the fraction of buckets selected.
    per_block = max(1, int(bucket["nav_segment_len"]) // int(bucket["bucket_len"]))
    n_blocks = math.ceil(masks.shape[-1] / per_block)
    padded = np.zeros((*masks.shape[:-1], n_blocks * per_block), dtype=bool)
    padded[..., : masks.shape[-1]] = masks
    blocks_hit = padded.reshape(*masks.shape[:-1], n_blocks, per_block).any(axis=-1)
    return float(blocks_hit.mean())


def _plan_single_exact_query(exact_plan: ExactPredicatePlan) -> IndexPlan:
    kind = exact_plan.descriptor["kind"]
    if kind in {"full", "opsi"}:
        exact_positions = _lookup_index(exact_plan)[0]
        return IndexPlan(
            True,
            f"{kind} index selected",
            descriptor=_copy_descriptor(exact_plan.descriptor),
            base=exact_plan.base,
            target=exact_plan.descriptor.get("target"),
            field=exact_plan.field,
            level=kind,
            total_units=exact_plan.base.shape[0],
            selected_units=len(exact_positions),
            exact_positions=exact_positions,
        )
    if kind == "partial":
        exact_positions, candidate_chunks, candidate_nav_segments = _lookup_index(exact_plan)
        return IndexPlan(
            True,
            f"{kind} index selected",
            descriptor=_copy_descriptor(exact_plan.descriptor),
            base=exact_plan.base,
            target=exact_plan.descriptor.get("target"),
            field=exact_plan.field,
            level=kind,
            total_units=exact_plan.base.shape[0],
            selected_units=len(exact_positions),
            exact_positions=exact_positions,
            chunk_len=int(exact_plan.descriptor["partial"]["chunk_len"]),
            candidate_chunks=candidate_chunks,
            candidate_nav_segments=candidate_nav_segments,
            lookup_path="chunk-nav-ooc"
            if _chunk_nav_supports_selective_ooc_lookup(exact_plan.base, exact_plan.descriptor, "partial")
            else "chunk-nav",
        )
    bucket_masks, candidate_chunks, candidate_nav_segments = _lookup_index(exact_plan)
    bucket = exact_plan.descriptor["bucket"]
    total_units = bucket_masks.size
    selected_units = _bit_count_sum(bucket_masks)
    if (
        selected_units < total_units
        and _bucket_block_fraction(bucket_masks, bucket) <= _BUCKET_MAX_BLOCK_FRACTION
    ):
        return IndexPlan(
            True,
            "bucket approximate-order index selected",
            descriptor=_copy_descriptor(exact_plan.descriptor),
            base=exact_plan.base,
            target=exact_plan.descriptor.get("target"),
            field=exact_plan.field,
            level=kind,
            total_units=total_units,
            selected_units=selected_units,
            bucket_masks=bucket_masks,
            bucket_len=int(bucket["bucket_len"]),
            chunk_len=int(bucket["chunk_len"]),
            lower=exact_plan.lower,
            lower_inclusive=exact_plan.lower_inclusive,
            upper=exact_plan.upper,
            upper_inclusive=exact_plan.upper_inclusive,
            candidate_chunks=candidate_chunks,
            candidate_nav_segments=candidate_nav_segments,
            lookup_path="chunk-nav-ooc"
            if _chunk_nav_supports_selective_ooc_lookup(exact_plan.base, exact_plan.descriptor, "bucket")
            else "chunk-nav",
        )
    return IndexPlan(False, "available positional index does not prune any units for this predicate")


def plan_query(
    expression: str,
    operands: dict,
    where: dict | None,
    *,
    use_index: bool = True,
    array_to_col: dict | None = None,
) -> IndexPlan:
    if not use_index:
        return IndexPlan(False, "index usage disabled for this query")
    if where is None or len(where) != 1:
        return IndexPlan(False, "indexing is only available for where(x) style filtering")

    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        return IndexPlan(False, "expression is not valid Python syntax for planning")

    exact_terms = _plan_exact_conjunction(tree.body, operands, array_to_col)
    if exact_terms is not None and len(exact_terms) > 1:
        multi_exact_plan = _plan_multi_exact_query(exact_terms)
        if multi_exact_plan is not None:
            return multi_exact_plan

    exact_plan = _plan_exact_node(tree.body, operands, array_to_col)
    if exact_plan is not None:
        exact_query_plan = _plan_single_exact_query(exact_plan)
        if exact_query_plan.usable:
            return exact_query_plan

    # Cross-column refinement: the full expression tree has no single-plan
    # exact equivalent (different columns, only some indexed), but a
    # partial conjunction may give us compact exact positions from one
    # indexed column that we can refine against the other predicates.
    if exact_terms is not None and len(exact_terms) == 1:
        cross_col = _plan_cross_column_exact(exact_terms)
        if cross_col is not None:
            return cross_col

    segment_plan = _plan_segment_node(tree.body, operands, array_to_col)
    if segment_plan is None:
        return IndexPlan(False, "no usable index was found for this predicate")

    total_units = len(segment_plan.candidate_units)
    selected_units = int(np.count_nonzero(segment_plan.candidate_units))
    if selected_units == total_units:
        return IndexPlan(
            False,
            "available index does not prune any units for this predicate",
            descriptor=_copy_descriptor(segment_plan.descriptor),
            base=segment_plan.base,
            target=segment_plan.descriptor.get("target"),
            field=segment_plan.field,
            level=segment_plan.level,
            segment_len=segment_plan.segment_len,
            candidate_units=segment_plan.candidate_units,
            total_units=total_units,
            selected_units=selected_units,
        )

    return IndexPlan(
        True,
        f"{segment_plan.level} summaries selected",
        descriptor=_copy_descriptor(segment_plan.descriptor),
        base=segment_plan.base,
        target=segment_plan.descriptor.get("target"),
        field=segment_plan.field,
        level=segment_plan.level,
        segment_len=segment_plan.segment_len,
        candidate_units=segment_plan.candidate_units,
        total_units=total_units,
        selected_units=selected_units,
    )


def segment_query_positions(
    expression: str, operands: dict, plan: IndexPlan, execution=None
) -> np.ndarray | None:
    """Refine candidate segments or individual rows in one C selection."""
    from .native_graph import compute_filtered_source

    if plan.base is None:
        raise ValueError("Segment evaluation requires an indexed array")
    items = int(plan.base.shape[0])
    if plan.partial_exact_positions is not None:
        candidate_units = np.ascontiguousarray(plan.partial_exact_positions, dtype=np.int64)
        candidate_units = candidate_units[: np.searchsorted(candidate_units, items)]
        length = 1
    elif plan.bucket_masks is not None:
        if not plan.chunk_len or not plan.bucket_len:
            raise ValueError("Missing bucket geometry")
        length = int(plan.bucket_len)
        # A table sidecar can cover reserved rows beyond the exposed column.
        rows = (items + plan.chunk_len - 1) // plan.chunk_len
        columns = (plan.chunk_len + length - 1) // length
        candidate_units = blosc2.blosc2_ext._candidate_segments(
            plan.bucket_masks.reshape(-1)[: rows * columns], plan.chunk_len, length, items
        )
    elif plan.candidate_units is not None and plan.segment_len is not None:
        length = int(plan.segment_len)
        units = plan.candidate_units[: (items + length - 1) // length]
        candidate_units = np.flatnonzero(units).astype(np.int64, copy=False)
    else:
        return None
    if not len(candidate_units):
        return candidate_units

    expr = blosc2.LazyExpr(None)
    expr.expression, expr.operands = expression, operands
    expr._where_args, expr._indices = {"_where_x": plan.base}, True
    if execution is None:
        policy = blosc2.jit_config.execution_options()
        execution = policy["jit"], policy["jit_backend"], policy["fp_accuracy"]
    return compute_filtered_source(
        expr,
        (),
        {"_use_index": False, "_getitem": True},
        *execution,
        segments=(candidate_units, length, items),
    )


def gather_positions(where_x, positions: np.ndarray) -> np.ndarray:
    positions = np.ascontiguousarray(positions, dtype=np.int64)
    if isinstance(where_x, blosc2.NDField):
        return _gather_mmap_source(where_x.ndarr)._take_sparse_normalized(positions)[where_x.field]
    if isinstance(where_x, blosc2.NDArray):
        return _gather_mmap_source(where_x)._take_sparse_normalized(positions)
    return where_x[positions]


def _supports_block_reads(where_x) -> bool:
    return isinstance(where_x, blosc2.NDArray) and hasattr(where_x, "get_1d_span_numpy")


def indexed_positions(expr, order, tokens, execution):
    """Consult the coordinate cache first and reuse a single index plan."""
    expression, operands, where = expr.expression, expr.operands, expr._where_args
    target = where["_where_x"]
    cached = get_cached_coords(target, expression, tokens, order)
    if cached is not None:
        # Cache entries use unsigned 32- or 64-bit row IDs.
        return np.ascontiguousarray(cached, dtype=np.int64), "cached-selection"
    if order:
        coords = ordered_query_indices(expression, operands, where, order)
        if coords is None and is_expression_order(target, order):
            raise ValueError("expression order requires a matching full expression index")
    else:
        plan = plan_query(expression, operands, where)
        if not plan.usable or plan.base is None or plan.base.shape != target.shape:
            return None
        coords = plan.exact_positions
        if coords is None:
            coords = segment_query_positions(expression, operands, plan, execution)
    if coords is None:
        return None
    coords = np.ascontiguousarray(coords, dtype=np.int64)
    store_cached_coords(target, expression, tokens, order, coords)
    return coords, "indexed-selection"


def _normalize_primary_order_target(array: blosc2.NDArray, order: str | None) -> tuple[dict, str | None]:
    if order is None:
        return _field_target_descriptor(None), None
    if array.dtype.fields is not None and order in array.dtype.fields:
        return _field_target_descriptor(order), order
    operands = array.fields if array.dtype.fields is not None else {SELF_TARGET_NAME: array}
    base, target, _ = _normalize_expression_target(order, operands)
    if base is not array:
        raise ValueError("ordered expressions must resolve to the target array")
    return target, None


def _full_run_count(descriptor: dict | None) -> int:
    if descriptor is None or descriptor.get("full") is None:
        return 0
    return len(descriptor["full"].get("runs", ()))


def _full_lookup_path(descriptor: dict | None, *, ordered: bool) -> str | None:
    if descriptor is None or descriptor.get("kind") != "full":
        return None
    if _full_run_count(descriptor):
        return "ordered-stream-merge" if ordered else "run-bounded-ooc"
    if ordered:
        return "ordered-stream"
    if (
        descriptor.get("persistent")
        and descriptor["full"].get("l1_path")
        and descriptor["full"].get("l2_path")
    ):
        return "compact-selective-ooc"
    return "sidecar-stream"


def _normalize_order_fields(
    array: blosc2.NDArray, order: str | list[str] | None
) -> tuple[dict, list[str | None]]:
    if order is None:
        if array.dtype.fields is None:
            return _field_target_descriptor(None), [None]
        return _field_target_descriptor(array.dtype.names[0]), list(array.dtype.names)
    if isinstance(order, list):
        fields = list(order)
    else:
        fields = [order]
    primary_target, primary_field = _normalize_primary_order_target(array, fields[0])
    normalized_order = [primary_field if primary_field is not None else fields[0]]
    if len(fields) > 1:
        if array.dtype.fields is None:
            raise ValueError("secondary order keys are only supported for structured arrays")
        for field in fields[1:]:
            if field not in array.dtype.fields:
                raise ValueError(f"field {field!r} is not present in the dtype")
        normalized_order.extend(fields[1:])
    return primary_target, normalized_order


def is_expression_order(array: blosc2.NDArray, order: str | list[str] | None) -> bool:
    if order is None:
        return False
    primary = order[0] if isinstance(order, list) else order
    try:
        target, _ = _normalize_primary_order_target(array, primary)
    except (TypeError, ValueError):
        return False
    return target["source"] == "expression"


def plan_array_order(
    array: blosc2.NDArray, order: str | list[str] | None = None, *, require_full: bool = False
) -> OrderedIndexPlan:
    try:
        primary_target, order_fields = _normalize_order_fields(array, order)
    except (TypeError, ValueError) as exc:
        return OrderedIndexPlan(False, str(exc))
    primary_field = _target_field(primary_target)
    descriptor = _full_descriptor_for_order(array, primary_target)
    if descriptor is None:
        if require_full:
            label = primary_field if primary_field is not None else primary_target.get("expression")
            return OrderedIndexPlan(False, f"order target {label!r} must have an associated full index")
        return OrderedIndexPlan(False, "no matching full index was found for ordered access")
    return OrderedIndexPlan(
        True,
        "ordered access will reuse a full index",
        descriptor=_copy_descriptor(descriptor),
        base=array,
        field=primary_field,
        order_fields=order_fields,
        total_rows=int(array.shape[0]),
        selected_rows=int(array.shape[0]),
        secondary_refinement=len(order_fields) > 1,
    )


def _positions_in_input_order(
    positions: np.ndarray, start: int | None, stop: int | None, step: int | None
) -> np.ndarray:
    if step is None:
        step = 1
    if step == 0:
        raise ValueError("step cannot be zero")
    return positions[slice(start, stop, step)]


def _full_descriptor_for_order(array: blosc2.NDArray, target: dict) -> dict | None:
    descriptor = _descriptor_for_target(array, target)
    if descriptor is None or descriptor.get("kind") != "full":
        return None
    return descriptor


def _ordered_positions_from_exact_positions(
    array: blosc2.NDArray,
    descriptor: dict,
    exact_positions: np.ndarray | None,
    order_fields: list[str | None],
) -> np.ndarray:
    streams = [_load_full_sidecar_handles(array, descriptor)]
    for run in descriptor["full"].get("runs", ()):
        streams.append(_load_full_run_sidecar_handles(array, descriptor, run))
    secondary = [field for field in order_fields[1:] if field is not None]
    positions = blosc2.blosc2_ext._native_order_indices(
        array, secondary, True, subset=exact_positions, streams=streams
    )
    if positions is None:
        raise TypeError("Unsupported secondary index key")
    return positions


def _shortcut_ordered_indices(
    array: blosc2.NDArray,
    descriptor: dict,
    total_rows: int,
    start: int | None,
    stop: int | None,
    step: int | None,
    order_fields: list[str | None],
) -> np.ndarray | None:
    """Fast path: read head or tail of a FULL index directly.

    Returns positions array, or ``None`` if the shortcut does not apply
    (multi-field order, expression index, strided or mid-array slice).
    """
    if len(order_fields) > 1:
        return None  # secondary refinement needed, fall back
    full = descriptor.get("full")
    if full is None:
        return None

    step = 1 if step is None else step
    if abs(step) != 1:
        return None  # strided slice, fall back

    # Use Python range slicing (O(1) len + indexing) to determine the exact
    # set of indices the slice covers, without materializing them.
    actual = range(total_rows)[start:stop:step]
    k = len(actual)
    if k == 0:
        return np.empty(0, dtype=np.int64)
    first = actual[0]
    last = actual[-1]

    if step > 0:
        sidecar_start, sidecar_stop = first, last + 1
    else:
        sidecar_start, sidecar_stop = last, first + 1

    return _read_sidecar_range(array, descriptor, sidecar_start, sidecar_stop, step)


def _read_sidecar_range(
    array: blosc2.NDArray, descriptor: dict, sidecar_start: int, sidecar_stop: int, step: int
) -> np.ndarray:
    """Read positions [*sidecar_start*:*sidecar_stop*] from the FULL index."""
    full = descriptor["full"]
    streams = [_load_full_sidecar_handles(array, descriptor)]
    for run in full.get("runs", ()):
        streams.append(_load_full_run_sidecar_handles(array, descriptor, run))

    if len(streams) != 1:
        # Multi-run index (after append + rebuild): not worth the complexity.
        # Fall back to the normal path, which is correct just slower.
        return None

    # Single run: any contiguous slice is a direct read.
    _, pos_handle = streams[0]
    chunk = pos_handle[sidecar_start:sidecar_stop][:]
    if step < 0:
        chunk = chunk[::-1].copy()
    return np.asarray(chunk, dtype=np.int64)


def ordered_indices(
    array: blosc2.NDArray,
    order: str | list[str] | None = None,
    *,
    start: int | None = None,
    stop: int | None = None,
    step: int | None = None,
    require_full: bool = False,
) -> np.ndarray | None:
    ordered_plan = plan_array_order(array, order=order, require_full=require_full)
    if not ordered_plan.usable:
        if require_full:
            raise ValueError(ordered_plan.reason)
        return None
    order_fields = ordered_plan.order_fields
    descriptor = ordered_plan.descriptor
    total_rows = int(array.shape[0])

    shortcut = _shortcut_ordered_indices(array, descriptor, total_rows, start, stop, step, order_fields)
    if shortcut is not None:
        return shortcut

    positions = _ordered_positions_from_exact_positions(array, descriptor, None, order_fields)
    return _positions_in_input_order(positions, start, stop, step)


def plan_ordered_query(
    expression: str, operands: dict, where: dict, order: str | list[str]
) -> OrderedIndexPlan:
    if len(where) != 1:
        return OrderedIndexPlan(False, "ordered index reuse is only available for where(x) style filtering")
    base = where["_where_x"]
    if not isinstance(base, blosc2.NDArray) or base.ndim != 1:
        return OrderedIndexPlan(False, "ordered index reuse requires a 1-D NDArray target")

    base_order_plan = plan_array_order(base, order=order, require_full=False)
    if not base_order_plan.usable:
        return base_order_plan

    filter_plan = plan_query(expression, operands, where, use_index=True)
    if not filter_plan.usable:
        return OrderedIndexPlan(
            False, f"ordered access cannot reuse an index because filtering does not: {filter_plan.reason}"
        )
    if filter_plan.base is not base or filter_plan.exact_positions is None:
        return OrderedIndexPlan(
            False, "ordered access currently requires positional row matches from filtering"
        )

    return OrderedIndexPlan(
        True,
        "ordered access will reuse a full index after positional filtering",
        descriptor=base_order_plan.descriptor,
        base=base,
        field=base_order_plan.field,
        order_fields=base_order_plan.order_fields,
        total_rows=int(base.shape[0]),
        selected_rows=len(filter_plan.exact_positions),
        secondary_refinement=base_order_plan.secondary_refinement,
        filter_positions=filter_plan.exact_positions,
    )


def ordered_query_indices(
    expression: str,
    operands: dict,
    where: dict,
    order: str | list[str],
    *,
    start: int | None = None,
    stop: int | None = None,
    step: int | None = None,
) -> np.ndarray | None:
    ordered_plan = plan_ordered_query(expression, operands, where, order)
    if not ordered_plan.usable:
        return None
    positions = _ordered_positions_from_exact_positions(
        ordered_plan.base, ordered_plan.descriptor, ordered_plan.filter_positions, ordered_plan.order_fields
    )
    return _positions_in_input_order(positions, start, stop, step)


def read_sorted(
    array: blosc2.NDArray,
    order: str | list[str] | None = None,
    *,
    start: int | None = None,
    stop: int | None = None,
    step: int | None = None,
    require_full: bool = False,
) -> np.ndarray | None:
    positions = ordered_indices(
        array, order=order, start=start, stop=stop, step=step, require_full=require_full
    )
    if positions is None:
        return None
    return gather_positions(array, positions)


def iter_sorted(
    array: blosc2.NDArray,
    order: str | list[str] | None = None,
    *,
    start: int | None = None,
    stop: int | None = None,
    step: int | None = None,
    batch_size: int | None = None,
) -> np.ndarray:
    positions = ordered_indices(array, order=order, start=start, stop=stop, step=step, require_full=True)
    if batch_size is None:
        batch_size = max(1, int(array.blocks[0]))
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    for idx in range(0, len(positions), batch_size):
        yield from gather_positions(array, positions[idx : idx + batch_size])


def will_use_index(expr) -> bool:
    where = getattr(expr, "_where_args", None)
    order = getattr(expr, "_order", None)
    if order is not None:
        return plan_ordered_query(expr.expression, expr.operands, where, order).usable
    return plan_query(expr.expression, expr.operands, where).usable


def explain_query(expr) -> dict:
    """Return planning details for a lazy query.

    This is an internal helper behind :meth:`blosc2.LazyExpr.explain`. The
    returned mapping summarizes whether indexing can be used, which index kind
    was selected, and additional diagnostics such as candidate counts and the
    lookup path chosen for ``full`` indexes.
    """
    where = getattr(expr, "_where_args", None)
    order = getattr(expr, "_order", None)
    if order is not None:
        ordered_plan = plan_ordered_query(expr.expression, expr.operands, where, order)
        filter_plan = plan_query(expr.expression, expr.operands, where)
        return {
            "will_use_index": ordered_plan.usable,
            "reason": ordered_plan.reason,
            "target": None if ordered_plan.descriptor is None else ordered_plan.descriptor.get("target"),
            "field": ordered_plan.field,
            "kind": None if ordered_plan.descriptor is None else ordered_plan.descriptor["kind"],
            "level": "full" if ordered_plan.usable else None,
            "ordered_access": True,
            "order": ordered_plan.order_fields,
            "secondary_refinement": ordered_plan.secondary_refinement,
            "candidate_units": ordered_plan.selected_rows,
            "total_units": ordered_plan.total_rows,
            "candidate_chunks": ordered_plan.selected_rows,
            "total_chunks": ordered_plan.total_rows,
            "exact_rows": ordered_plan.selected_rows if ordered_plan.usable else None,
            "filter_reason": filter_plan.reason,
            "filter_level": filter_plan.level,
            "full_runs": _full_run_count(ordered_plan.descriptor),
            "lookup_path": _full_lookup_path(ordered_plan.descriptor, ordered=True),
            "descriptor": ordered_plan.descriptor,
        }

    plan = plan_query(expr.expression, expr.operands, where)
    return {
        "will_use_index": plan.usable,
        "reason": plan.reason,
        "target": None if plan.descriptor is None else plan.descriptor.get("target"),
        "field": plan.field,
        "kind": None if plan.descriptor is None else plan.descriptor["kind"],
        "level": plan.level,
        "ordered_access": False,
        "order": None,
        "secondary_refinement": False,
        "candidate_units": plan.selected_units,
        "total_units": plan.total_units,
        "candidate_chunks": plan.candidate_chunks if plan.candidate_chunks else plan.selected_units,
        "total_chunks": plan.total_units,
        "candidate_nav_segments": plan.candidate_nav_segments or None,
        "candidate_base_spans": plan.candidate_base_spans or None,
        "exact_rows": None if plan.exact_positions is None else len(plan.exact_positions),
        "full_runs": _full_run_count(plan.descriptor),
        "lookup_path": plan.lookup_path or _full_lookup_path(plan.descriptor, ordered=False),
        "descriptor": plan.descriptor,
    }
