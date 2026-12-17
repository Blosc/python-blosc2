"""Read-only remote hierarchy discovery and public store handles."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import tempfile
import threading
import uuid
import weakref
import zipfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit, urlunsplit

import numpy as np

import blosc2
from blosc2.core import mkstemp_for_replace, parse_container_url, storage_options_fingerprint
from blosc2.info import InfoReporter, format_nbytes_info, format_store_tree
from blosc2.proxy import CacheCoordinator
from blosc2.proxy_source import Traffic
from blosc2.remote_array import (
    CACHE_POLICY_DEFAULT,
    RemoteMetadataMapping,
    normalize_cache_limit,
    validate_persistable_url,
)
from blosc2.remote_object import RemoteObject

RESERVED_NAMES = {"embed.b2e", "__vlmeta__"}


class _Caterva2ArraySource(blosc2.C2Array):
    """C2Array whose chunks are synthesized from bounded API slices."""

    def _chunk_slice(self, nchunk):
        grid = tuple(
            (size + chunk - 1) // chunk for size, chunk in zip(self.shape, self.chunks, strict=True)
        )
        coords = np.unravel_index(nchunk, grid)
        return tuple(
            slice(int(index) * chunk, min((int(index) + 1) * chunk, size))
            for index, chunk, size in zip(coords, self.chunks, self.shape, strict=True)
        )

    def get_chunk(self, nchunk):
        from blosc2.c2array import fetch_data

        selection = self._chunk_slice(nchunk)
        data = fetch_data(
            self.path,
            self.urlbase,
            {"slice_": blosc2.c2array.slice_to_string(selection)},
            auth_token=self.auth_token,
            as_blosc2=True,
            traffic=self.traffic,
            transport=self._transport,
        )
        full = np.zeros(self.chunks, dtype=self.dtype)
        region = tuple(slice(0, item.stop - item.start) for item in selection)
        full[region] = data[...]
        # NumPy expands a top-level subarray dtype into trailing dimensions.
        # Keep the synthesized chunk's block ordering consistent with that
        # expanded buffer, without changing the source's logical geometry.
        inner_shape = self.dtype.subdtype[1] if self.dtype.subdtype is not None else ()
        packed = blosc2.asarray(
            full,
            chunks=(*self.chunks, *inner_shape),
            blocks=(*self.blocks, *inner_shape),
            cparams=self.cparams,
        )
        return packed.schunk.get_chunk(0)


class _Caterva2FrameCache:
    """Exact-result CTable cframe cache participating in a store budget."""

    def __init__(self, owner):
        self.owner = owner
        self._cache_key = f"{owner.cache_namespace}:caterva2-rows"
        self._cache_sizes = {}
        self._cache_lru = OrderedDict()
        self._memory = {}
        self._artifact_keys = set()
        self._load_disk_entries()
        if owner.artifact_path is not None and owner.disk is None and owner.restored_manifest:
            self._artifact_keys = set(owner.restored_manifest.get("caterva2_frames", []))
            for key in self._artifact_keys:
                member = f"_caterva2_rows/{key}.cframe"
                if owner.artifact_offsets is not None:
                    self._cache_sizes[key] = owner.artifact_offsets[member]["length"]
                else:
                    self._cache_sizes[key] = (Path(owner.artifact_path) / member).stat().st_size
                self._cache_lru[key] = None
        owner.cache_coordinator.register(self)

    @property
    def folder(self):
        if self.owner.disk is None:
            return None
        return self.owner.disk.path / f"{self.owner.generation}.b2d" / "_caterva2_rows"

    def _load_disk_entries(self):
        folder = self.folder
        if folder is None or not folder.is_dir():
            return
        for path in folder.glob("*.cframe"):
            self._cache_sizes[path.stem] = path.stat().st_size
            self._cache_lru[path.stem] = None

    def _path(self, key):
        return self.folder / f"{key}.cframe"

    def get(self, key, *, max_bytes=None):
        payload = self._memory.get(key)
        if payload is None and self.folder is not None:
            path = self._path(key)
            if path.is_file():
                if max_bytes is None:
                    payload = path.read_bytes()
                else:
                    with path.open("rb") as file:
                        payload = file.read(max_bytes + 1)
        if payload is None and key in self._artifact_keys and self.owner.artifact_path is not None:
            member = f"_caterva2_rows/{key}.cframe"
            if self.owner.artifact_offsets is None:
                payload = (Path(self.owner.artifact_path) / member).read_bytes()
            else:
                with zipfile.ZipFile(self.owner.artifact_path) as archive:
                    payload = archive.read(member)
        if payload is not None:
            if max_bytes is not None and len(payload) > max_bytes:
                raise ValueError("Cached file chunk exceeds compressed limit")
            self._cache_lru.pop(key, None)
            self._cache_lru[key] = None
            self.owner.cache_coordinator.touch(self, key)
        return payload

    def put(self, key, payload):
        if self.owner.cache_policy is blosc2.CachePolicy.NONE:
            return
        if self.folder is None:
            self._memory[key] = payload
        else:
            from blosc2.remote_store_cache import atomic_write

            self.folder.mkdir(parents=True, exist_ok=True)
            atomic_write(self._path(key), payload)
        self._cache_sizes[key] = len(payload)
        self._cache_lru.pop(key, None)
        self._cache_lru[key] = None
        self.owner.cache_coordinator.touch(self, key)
        self.owner.cache_coordinator.enforce()

    def _sync_evictions(self):
        if self.folder is not None:
            for key in tuple(self._cache_sizes):
                if not self._path(key).is_file() and key not in self._artifact_keys:
                    self._cache_sizes.pop(key, None)
                    self._cache_lru.pop(key, None)

    def _retained_cache_bytes(self):
        return sum(self._cache_sizes.values())

    def _trim_cache(self, target_bytes, *, max_chunks=64):
        removed = []
        while self._retained_cache_bytes() > target_bytes and self._cache_lru and len(removed) < max_chunks:
            key = next(iter(self._cache_lru))
            self._cache_lru.pop(key, None)
            self._cache_sizes.pop(key, None)
            self._memory.pop(key, None)
            if self.folder is not None:
                with contextlib.suppress(FileNotFoundError):
                    self._path(key).unlink()
            self.owner.cache_coordinator.forget(self, key)
            removed.append(key)
        return tuple(removed)


def public_source_url(url):
    parsed = urlsplit(url)
    if not parsed.scheme:
        return url
    clean = urlunsplit((parsed.scheme, parsed.netloc.rsplit("@", 1)[-1], parsed.path, parsed.query, ""))
    try:
        validate_persistable_url(clean)
    except ValueError:
        clean = urlunsplit((parsed.scheme, parsed.netloc.rsplit("@", 1)[-1], parsed.path, "", ""))
    return clean


class CacheMiss(Exception):
    """A cached-only table operation needs unavailable source data."""


def validate_remote_store_reference(descriptor):
    """Validate and normalize a persisted RemoteStore reference."""
    if not isinstance(descriptor, dict):
        raise ValueError("RemoteStore reference must be a mapping")
    if descriptor.get("version") != 1:
        raise ValueError("Unsupported RemoteStore reference version")
    kind = descriptor.get("kind")
    if kind not in {"b2z", "hdf5", "zarr"}:
        raise ValueError("Invalid RemoteStore reference kind")
    urlpath = descriptor.get("urlpath")
    if not isinstance(urlpath, str):
        raise ValueError("RemoteStore reference urlpath must be a string")
    validate_persistable_url(urlpath)
    dataset = descriptor.get("dataset", "")
    if not isinstance(dataset, str):
        raise ValueError("RemoteStore reference dataset must be a string")
    dataset = dataset.strip("/")
    RemoteDiscovery._validate(dataset)
    policy = descriptor.get("cache_policy", blosc2.CachePolicy.MEMORY.value)
    try:
        policy = blosc2.CachePolicy(policy)
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid RemoteStore reference cache policy") from exc
    if policy is blosc2.CachePolicy.DISK:
        policy = blosc2.CachePolicy.MEMORY
    limit = descriptor.get("max_cache_bytes")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 0):
        raise ValueError("Invalid RemoteStore reference cache limit")
    return {
        "kind": kind,
        "version": 1,
        "urlpath": urlpath,
        "dataset": dataset,
        "assume_immutable": True,
        "cache_policy": policy.value,
        "max_cache_bytes": limit,
    }


def caterva2_source_descriptor(urlpath, *, assume_immutable=True):
    """Build the common persisted descriptor for a Caterva2 API source."""
    if not isinstance(urlpath, blosc2.URLPath):
        raise TypeError("Caterva2 sources require a URLPath")
    if not isinstance(urlpath.urlbase, str) or not urlpath.urlbase:
        raise ValueError("Persisted Caterva2 sources require an explicit urlbase")
    validate_persistable_url(urlpath.urlbase)
    parsed = urlsplit(urlpath.urlbase)
    if parsed.scheme not in {"http", "https"} or parsed.query or parsed.fragment:
        raise ValueError("Caterva2 urlbase must be an HTTP(S) server base without query or fragment")
    path = urlpath.path
    if (
        not isinstance(path, str)
        or not path
        or path.startswith(("/", "\\"))
        or "://" in path
        or any(char in path for char in "\\%?#\0\n\r\t")
        or any(part in {"", ".", ".."} for part in path.split("/"))
    ):
        raise ValueError("Invalid Caterva2 dataset path")
    if not isinstance(assume_immutable, bool):
        raise TypeError("assume_immutable must be a bool")
    return {
        "kind": "caterva2",
        "version": 1,
        "urlbase": urlpath.urlbase.rstrip("/") + "/",
        "path": path,
        "assume_immutable": assume_immutable,
    }


def _caterva2_urlpath(descriptor, auth_token=""):
    if not isinstance(descriptor, dict) or descriptor.get("kind") != "caterva2":
        raise ValueError("Invalid Caterva2 source descriptor")
    expected = {"kind", "version", "urlbase", "path", "assume_immutable"}
    if set(descriptor) != expected or descriptor.get("version") != 1:
        raise ValueError("Invalid Caterva2 source descriptor")
    candidate = blosc2.URLPath(
        descriptor.get("path"), urlbase=descriptor.get("urlbase"), auth_token=auth_token
    )
    if (
        caterva2_source_descriptor(candidate, assume_immutable=descriptor.get("assume_immutable"))
        != descriptor
    ):
        raise ValueError("Non-canonical Caterva2 source descriptor")
    return candidate


def _caterva2_bound_urlpath(urlpath):
    """Freeze inherited credentials for this handle and its cache namespace."""
    if urlpath.auth_token is not None:
        return urlpath
    return blosc2.URLPath(
        urlpath.path, urlbase=urlpath.urlbase, auth_token=blosc2.c2array._server_data["auth_token"] or ""
    )


def _caterva2_cache_identity(source, urlpath):
    """Separate credential namespaces without persisting credentials."""
    identity = dict(source)
    token = urlpath.auth_token
    if token:
        identity["authorization_namespace"] = hashlib.sha256(token.encode()).hexdigest()
    return identity


def get_zip_offsets(zip_path: str) -> dict[str, dict[str, int]]:
    """Get offset, length, and storage status of files in a .b2z archive."""
    offsets = {}
    with open(zip_path, "rb") as f, zipfile.ZipFile(f) as zf:
        for info in zf.infolist():
            name = info.filename.rstrip("/")
            if not name or ":" in name:
                raise ValueError("Invalid RemoteStore archive path")
            if name != "embed.b2e":
                if name.startswith("parquet-groups/"):
                    parts = name.split("/")
                    if (
                        len(parts) < 3
                        or any(part in {"", ".", ".."} for part in parts)
                        or any(char in name for char in "\\\0\n\r\t")
                    ):
                        raise ValueError("Invalid Parquet cache archive path")
                else:
                    RemoteDiscovery._validate(name)
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("RemoteStore archives cannot contain symbolic links")
            if info.filename in offsets or info.flag_bits & 1:
                raise ValueError("Invalid RemoteStore archive member")
            f.seek(info.header_offset)
            local_header = f.read(30)
            filename_len = int.from_bytes(local_header[26:28], "little")
            extra_len = int.from_bytes(local_header[28:30], "little")
            data_offset = info.header_offset + 30 + filename_len + extra_len
            offsets[info.filename] = {
                "offset": data_offset,
                "length": info.compress_size,
                "stored": info.compress_type == zipfile.ZIP_STORED,
            }
    return offsets


@dataclass(frozen=True)
class RemoteNode:
    """Discovery metadata; unknown attributes are None and require opening the array."""

    path: str
    kind: str
    attrs: RemoteMetadataMapping | None
    diagnostic: str | None = None
    catalog_attrs: RemoteMetadataMapping | None = None


def _resolve_hdf5_options(hdf5_index, private_index, source_format):
    if hdf5_index is not None and private_index is not None:
        raise TypeError("hdf5_index was supplied twice")
    index = hdf5_index if hdf5_index is not None else private_index
    return index, "hdf5" if index is not None and source_format is None else source_format


class RemoteDiscovery:
    """Shared metadata and source resources, independent of browser presentation."""

    def __init__(  # noqa: C901
        self,
        urlpath,
        storage_options=None,
        *,
        dataset=None,
        manifest=None,
        persist_metadata=False,
        _filesystem=None,
        _source_validator=None,
        _batch_validator=None,
        _filesystem_resolver=None,
        _manifest_validator=None,
        _max_nodes=None,
        _source_format=None,
        _hdf5_index=None,
        _hdf5_blob=None,
        _traffic=None,
        _transport=None,
        _source_cache_dir=None,
        _refresh_source=False,
        _b2z_blob=None,
        _local_source=False,
        _parquet_conversion=None,
        _root_info=None,
    ):
        self.caterva2 = _caterva2_bound_urlpath(urlpath) if isinstance(urlpath, blosc2.URLPath) else None
        if self.caterva2 is not None:
            if dataset not in {None, "", self.caterva2.path}:
                raise ValueError("dataset is not supported for Caterva2 URLPath sources")
            descriptor = caterva2_source_descriptor(self.caterva2)
            self.urlpath = descriptor["urlbase"]
            dataset = descriptor["path"]
            self.format = "caterva2"
        else:
            self.urlpath, dataset, self.format = parse_container_url(urlpath, dataset)
        if _source_format is not None:
            self.format = _source_format
        elif manifest is not None:
            self.format = manifest["source"]["kind"]
        self.root = (dataset or "").strip("/")
        self._validate(self.root)
        self.storage_options = storage_options or {}
        self.local_source = _local_source
        self.source_cache_dir = _source_cache_dir
        self.refresh_source = _refresh_source
        self.b2z_source_cache = (None, None, None)
        if self.format == "b2z":
            from blosc2.b2z_source import SMALL_REMOTE_FILE, b2z_source_cache
            from blosc2.remote_source_cache import source_version

            self.b2z_source_cache = b2z_source_cache(
                self.urlpath, _source_cache_dir, self.storage_options, refresh=_refresh_source
            )
            marker = self.b2z_source_cache[1]
            if (
                self.b2z_source_cache[2] is None
                and _b2z_blob is not None
                and (marker is None or hashlib.sha256(_b2z_blob).hexdigest() == marker["token"])
            ):
                self.b2z_source_cache = (*self.b2z_source_cache[:2], _b2z_blob)
            if manifest and marker and source_version(manifest["metadata"]) != marker["token"]:
                manifest = None
            if (
                manifest
                and _source_cache_dir is not None
                and not source_version(manifest["metadata"])
                and SMALL_REMOTE_FILE
                and manifest["metadata"].get("object_info", {}).get("size", 0) <= SMALL_REMOTE_FILE
            ):
                manifest = None  # Rebind legacy metadata/payload to the source digest once.
        self.traffic = _traffic if _traffic is not None else Traffic()
        self.transport = _transport
        self.root_info = _root_info
        self.nodes = {}
        self.attrs = {}
        self.listed = {}
        self.notice = None
        self.archive = None
        self.zstore = None
        self.parquet_file = None
        self.parquet_handle = None
        self.parquet_cache = None
        self.parquet_conversion = _parquet_conversion or {}
        self.hdf5_blob = None
        self.hdf5_source_cache_path = None
        if _hdf5_blob is not None:
            self.hdf5_blob = _hdf5_blob
        self.sources = {}
        self.source_descriptors = {}
        self.caches = {}
        self.batch_caches = {}
        self.table_frame_cache = None
        self.linked_stores = {}
        self.linked_artifacts = {}
        self.disk = None
        self.generation = manifest["generation"] if manifest else uuid.uuid4().hex
        self.metadata = manifest["metadata"] if manifest else {}
        if self.format == "parquet" and manifest:
            from blosc2.ctable import NullPolicy
            from blosc2.remote_parquet import _restore_compression_options

            self.parquet_conversion = dict(self.metadata["parquet"].get("conversion", {}))
            self.parquet_conversion["_effective_null_policy"] = NullPolicy(
                **self.metadata["parquet"]["discovery"]["options"]["null_policy"]
            )
            _restore_compression_options(self.parquet_conversion)
        elif self.format == "parquet":
            from blosc2.ctable import get_null_policy

            self.parquet_conversion.setdefault("_effective_null_policy", get_null_policy())
        self.persist_metadata = persist_metadata
        self.parquet_persistent = persist_metadata
        self._external_filesystem = _filesystem
        self.source_validator = _source_validator
        self.batch_validator = _batch_validator
        self.filesystem_resolver = _filesystem_resolver
        self.manifest_validator = _manifest_validator
        self.max_nodes = 10000 if self.format == "caterva2" and _max_nodes is None else _max_nodes
        self.metadata_bytes = 0
        self.restoring = False
        self.filesystem = None
        self.mutable = False
        self.is_mutable = True
        self.artifact_path = None
        self.artifact_offsets = None
        self._cleanup_dir = None
        self._users = 0
        self._closed = False
        self.cache_namespace = ""
        self.nested_storage_options = None
        # ponytail: serialize store operations; finer locks if multi-leaf throughput matters.
        self.lock = threading.RLock()
        try:
            self.filesystem = _filesystem
            if (
                self.filesystem is None
                and self.format != "caterva2"
                and not (self.format == "hdf5" and os.path.isfile(self.urlpath))
            ):
                options = {**self.storage_options, "skip_instance_cache": True}
                self.filesystem, _ = blosc2.core.fsspec_filesystem(self.urlpath, options)
            self.restored_manifest = manifest
            if manifest:
                self._restore_manifest(manifest)
            elif self.format == "b2z":
                self._open_b2z()
            elif self.format == "hdf5":
                self._open_hdf5(_hdf5_index)
            elif self.format == "parquet":
                from blosc2.remote_parquet import discover_parquet

                discover_parquet(self, self.parquet_conversion)
            elif self.format == "caterva2":
                self._open_caterva2()
            else:
                self._open_zarr()
            self._check_node_limit()
            if self.root not in self.nodes:
                raise KeyError("Requested node does not exist in the container")
            self.is_tree = self.nodes[self.root][0] == "group"
        except BaseException:
            self.close()
            raise

    def _restore_manifest(self, manifest):  # noqa: C901
        if self.format == "parquet":
            from blosc2.remote_parquet import validate_parquet_metadata

            validate_parquet_metadata(manifest["metadata"])
        for path, entry in manifest["nodes"].items():
            self._validate(path)
            if (
                not isinstance(entry, (list, tuple))
                or len(entry) != 2
                or entry[0] not in {"group", "ndarray", "ctable", "remote_store", "unsupported", "file"}
            ):
                raise ValueError("Invalid RemoteStore node")
            self.nodes[path] = tuple(entry)
        for mapping in (manifest["attrs"], manifest["listed"]):
            for path in mapping:
                self._validate(path)
                if path not in self.nodes:
                    raise ValueError("Invalid RemoteStore metadata path")
        for parent, children in manifest["listed"].items():
            if not isinstance(children, list) or any(
                not isinstance(child, str) or child not in self.nodes or child.rpartition("/")[0] != parent
                for child in children
            ):
                raise ValueError("Invalid RemoteStore child list")
        self.attrs = manifest["attrs"]
        if self.format == "caterva2":
            for key, (kind, _) in self.nodes.items():
                if kind == "unsupported":
                    self.attrs.pop(key, None)
        self.listed = manifest["listed"]
        if self.format == "caterva2" and self.metadata.get("caterva2_listing_version") != 2:
            # Earlier snapshots marked all discovered groups as fully listed,
            # including unexpanded catalog mounts. Retain payload, rediscover
            # listings rather than permanently restoring false empty groups.
            self.listed = {}
            self.metadata["caterva2_listing_version"] = 2
        self.notice = manifest.get("notice")
        if self.format == "b2z" and self.archive is None:
            from blosc2.b2z_source import B2ZArchive

            self.archive = B2ZArchive(
                self.urlpath,
                storage_options=self.storage_options,
                _traffic=self.traffic,
                _metadata=self.metadata,
                _filesystem=self.filesystem,
                _source_cache=self.b2z_source_cache,
                _refresh=self.refresh_source,
            )
        elif self.format == "hdf5":
            self.hdf5_index = self.metadata
            self._validate_hdf5_index()
            # JSON round trips lose the shared table metadata used by lazy index discovery.
            for path, (kind, _) in self.nodes.items():
                if kind == "ctable":
                    self.nodes[path] = (kind, self.hdf5_index["datasets"][path])
        elif self.format == "zarr" and self.zstore is None:
            self._open_zarr()
        elif self.format == "parquet":
            from blosc2.remote_parquet import discover_parquet

            discover_parquet(self, self.parquet_conversion)
        self._check_node_limit()

    def _validate_hdf5_index(self):
        from blosc2.hdf5_source import validate_hdf5_index

        validate_hdf5_index(self.hdf5_index, self.urlpath, dataset=self.root or None)

    def save_manifest(self):
        if self.disk is None or self.restoring or not self.is_mutable:
            return
        # ponytail: publish whole discovery snapshots; add dirty tracking if large maps make this costly.
        if self.format == "hdf5":
            self._validate_hdf5_index()
            self.metadata = self.hdf5_index
        elif self.format == "b2z":
            self.metadata = self.archive.metadata
        nodes = {
            path: (kind, value if kind in {"ctable", "remote_store", "unsupported"} else None)
            for path, (kind, value) in self.nodes.items()
        }
        manifest = {
            "version": 1,
            "source": self.disk.source,
            "generation": self.generation,
            "nodes": nodes,
            "attrs": self.attrs,
            "listed": self.listed,
            "notice": self.notice,
            "metadata": self.metadata,
            "caches": sorted(self.caches),
            "batch_caches": sorted(self.batch_caches),
            "parquet_caches": (
                sorted(self.parquet_cache._cache_sizes) if self.parquet_cache is not None else []
            ),
            "cache_policy": getattr(self, "cache_policy", blosc2.CachePolicy.DISK).value,
            "max_cache_bytes": getattr(self, "max_cache_bytes", None),
            "mutable": getattr(self, "mutable", False),
        }
        if self.manifest_validator is not None:
            self.manifest_validator(manifest)
        self.metadata_bytes = self.disk.publish(manifest)

    @staticmethod
    def _validate(path):
        if not isinstance(path, str):
            raise ValueError("Remote container paths must be strings")
        parts = path.split("/")
        if path and (
            any(p in {"", ".", ".."} | RESERVED_NAMES for p in parts)
            or any(c in path for c in ":\\\0\n\r\t")
        ):
            raise ValueError("Unsafe path in remote container")

    def _add(self, path, kind, value=None):
        self._validate(path)
        if path in self.nodes and self.nodes[path][0] != "group":
            raise ValueError("Ambiguous duplicate logical key in remote container")
        if path in self.nodes and kind != "group":
            raise ValueError("Leaf/group collision in remote container")
        self.nodes[path] = (kind, value)
        parent = path
        while parent:
            parent = parent.rpartition("/")[0]
            if parent in self.nodes and self.nodes[parent][0] != "group":
                raise ValueError("Leaf/group collision in remote container")
            self.nodes.setdefault(parent, ("group", None))
        self._check_node_limit()

    def _check_node_limit(self):
        if self.max_nodes is not None and len(self.nodes) > self.max_nodes:
            raise ValueError("RemoteStore discovery exceeds the node limit")

    def _find_b2z_object_roots(self, members, embedded, registry):
        from blosc2.b2z_source import B2ZEmbeddedMetadata, member_vlmeta

        roots = {
            key.strip("/"): None
            for key, value in registry.items()
            if isinstance(value, dict) and value.get("kind") == "ctable"
        }
        embedded_reader = None
        # Match TreeStore's legacy CTable manifest check using metadata only.
        for name, info in members.items():
            if name == "_meta.b2f" or name.endswith("/_meta.b2f"):
                metadata = member_vlmeta(self.archive, info)
                if metadata.get("kind") in {"ctable", b"ctable"}:
                    roots[name.rpartition("/")[0]] = metadata
        for key, entry in embedded.items():
            if key.endswith("/_meta"):
                try:
                    if embedded_reader is None:
                        embedded_reader = B2ZEmbeddedMetadata(self.archive, members["embed.b2e"])
                    attrs = embedded_reader.attrs(entry)
                    if attrs.get("kind") in {"ctable", b"ctable"}:
                        roots[key.rpartition("/")[0].strip("/")] = attrs
                except NotImplementedError as exc:
                    roots.setdefault(key.rpartition("/")[0].strip("/"), None)
                    self.notice = f"Partial B2Z metadata: object boundary cannot be verified: {exc}."
        references = {}
        for key, value in registry.items():
            if not isinstance(value, dict) or value.get("kind") != "remote_store":
                continue
            path = key.strip("/")
            try:
                if value.get("version") != 1 or value.get("layout") != "reference":
                    raise ValueError("unsupported registry entry")
                references[path] = ("remote_store", validate_remote_store_reference(value.get("source")))
            except ValueError as exc:
                references[path] = ("unsupported", f"Invalid RemoteStore reference: {exc}")
        carriers, embedded_reader = self._find_b2z_link_carriers(members, embedded, embedded_reader)
        if references.keys() & carriers.keys():
            raise ValueError("Duplicate RemoteStore reference")
        references.update(carriers)
        return roots, references, embedded_reader

    def _find_b2z_link_carriers(self, members, embedded, embedded_reader):
        from blosc2.b2z_source import B2ZEmbeddedMetadata, member_vlmeta
        from blosc2.store_links import REMOTE_STORE_LEAF

        references = {}
        carriers = [
            (name.rpartition("/")[0], info)
            for name, info in members.items()
            if name.endswith("/" + REMOTE_STORE_LEAF + ".b2f")
        ]
        for path, info in carriers:
            references[path] = self._b2z_link_info(member_vlmeta(self.archive, info))
        for key, entry in embedded.items():
            if not key.endswith("/" + REMOTE_STORE_LEAF):
                continue
            path = key.rpartition("/")[0].strip("/")
            if path in references:
                raise ValueError("Duplicate RemoteStore reference")
            try:
                if embedded_reader is None:
                    embedded_reader = B2ZEmbeddedMetadata(self.archive, members["embed.b2e"])
                attrs = embedded_reader.attrs(entry)
                references[path] = self._b2z_link_info(attrs)
            except (KeyError, ValueError, NotImplementedError) as exc:
                references[path] = ("unsupported", f"Invalid RemoteStore reference: {exc}")
        return references, embedded_reader

    @staticmethod
    def _b2z_link_info(attrs):
        from blosc2.store_links import remote_store_info_from_attrs

        try:
            return "remote_store", remote_store_info_from_attrs(attrs)["source"]
        except (KeyError, ValueError) as exc:
            return "unsupported", f"Invalid RemoteStore reference: {exc}"

    def _b2z_key_decoder(self, members, fixed=None):
        from blosc2.b2z_source import member_meta
        from blosc2.dict_store import DictStore
        from blosc2.tree_store import TreeStorePython as TreeStore

        if "embed.b2e" not in members:
            return TreeStore._logical_key_from_relpath
        if fixed is None:
            fixed = member_meta(self.archive, members["embed.b2e"])
        store = TreeStore if "b2tree" in fixed or "b2dict" not in fixed else DictStore
        return store._logical_key_from_relpath

    def _process_b2z_members(self, members, roots, decode_key, *, tree):
        from blosc2.b2z_source import member_vlmeta

        for name, info in members.items():
            if info.is_dir():
                key = name.rstrip("/")
                if not any(key == root or key.startswith(root + "/") for root in roots):
                    self._add(key, "group")
                continue
            if name == "embed.b2e":
                continue
            if PurePosixPath(name).suffix not in {".b2nd", ".b2f", ".b2b"}:
                continue
            key = decode_key(name).lstrip("/")
            if any(key == root or key.startswith(root + "/") for root in roots):
                continue
            if tree and (key == "__vlmeta__" or key.endswith("/__vlmeta__")):
                group = key.rpartition("/")[0]
                self._add(group, "group")
                self.attrs[group] = member_vlmeta(self.archive, info)
                continue
            supported = name.endswith(".b2nd") and not info.flag_bits & 1 and info.compress_type == 0
            self._add(
                key,
                "ndarray" if supported else "unsupported",
                info
                if supported
                else "B2Z array access requires unencrypted ZIP_STORED external NDArray members",
            )

    def _process_b2z_embedded(self, embedded, roots, embedded_reader, members, *, tree):
        from blosc2.b2z_source import B2ZEmbeddedMetadata

        for key in embedded:
            path = key.strip("/")
            if any(path == root or path.startswith(root + "/") for root in roots):
                continue
            if tree and (path == "__vlmeta__" or path.endswith("/__vlmeta__")):
                group = path.rpartition("/")[0]
                self._add(group, "group")
                try:
                    if embedded_reader is None:
                        embedded_reader = B2ZEmbeddedMetadata(self.archive, members["embed.b2e"])
                    self.attrs[group] = embedded_reader.attrs(embedded[key])
                except NotImplementedError as exc:
                    self.attrs[group] = None
                    self.notice = f"Partial B2Z metadata: {exc}."
            else:
                self._add(path, "unsupported", "Embedded B2Z array access is unavailable")

    def _open_b2z(self):
        from blosc2.b2z_source import B2ZArchive, embed_store_entries, member_meta, member_vlmeta
        from blosc2.msgpack_utils import msgpack_unpackb

        self.archive = B2ZArchive(
            self.urlpath,
            storage_options=self.storage_options,
            _traffic=self.traffic,
            _metadata=self.metadata if self.persist_metadata else None,
            _filesystem=self.filesystem,
            _source_cache=self.b2z_source_cache,
            _refresh=self.refresh_source,
        )
        self.archive.capture_metadata = True
        members = {}
        for info in self.archive.members:
            if info.filename == "embed.b2e":
                if info.filename in members:
                    raise ValueError("Duplicate member in B2Z archive")
                members[info.filename] = info
                continue
            self._validate(info.filename.rstrip("/"))
            if info.filename in members:
                raise ValueError("Duplicate member in B2Z archive")
            members[info.filename] = info
        embedded = {}
        registry = {}
        fixed = member_meta(self.archive, members["embed.b2e"]) if "embed.b2e" in members else {}
        tree = "b2tree" in fixed or "b2dict" not in fixed
        decode_key = self._b2z_key_decoder(members, fixed)
        if "embed.b2e" in members:
            meta = member_vlmeta(self.archive, members["embed.b2e"])
            embedded = embed_store_entries(meta.get("estore_metadata"))
            registry = meta.get("_object_registry", {})
            if not tree and "b2dict_vlmeta" in meta:
                attributes = meta["b2dict_vlmeta"]
                if not isinstance(attributes, dict) or any(
                    not isinstance(key, str) or not isinstance(value, bytes)
                    for key, value in attributes.items()
                ):
                    raise ValueError("Invalid DictStore metadata")
                self.attrs[""] = {
                    key: msgpack_unpackb(blosc2.decompress(value), deserialize="safe")
                    for key, value in attributes.items()
                }

        roots, references, embedded_reader = self._find_b2z_object_roots(members, embedded, registry)
        if "" in roots:
            metadata = roots[""]
            self.nodes[""] = (
                ("ctable", metadata)
                if metadata is not None
                else ("unsupported", "CTable metadata is unavailable")
            )
            self.archive._opening_ranges.clear()
            self.archive.capture_metadata = False
            return
        self._add("", "group")
        for root in sorted(roots, key=len):
            if not any(root.startswith(other + "/") for other in roots if other != root):
                metadata = roots[root]
                if metadata is None:
                    self._add(root, "unsupported", "CTable metadata is unavailable")
                else:
                    self._add(root, "ctable", metadata)
        object_roots = {*roots, *references}
        for path, (kind, value) in references.items():
            if not any(path.startswith(other + "/") for other in object_roots if other != path):
                self._add(path, kind, value)
        self._process_b2z_members(members, object_roots, decode_key, tree=tree)
        self._process_b2z_embedded(embedded, object_roots, embedded_reader, members, tree=tree)
        self.archive._opening_ranges.clear()
        self.archive.capture_metadata = False

    def _open_hdf5(self, hdf5_index=None):
        from blosc2.hdf5_source import decode_hdf5_value, load_hdf5_index, scan_hdf5_index

        unsupported = {}
        if hdf5_index is None:
            self.hdf5_index, self.hdf5_blob = scan_hdf5_index(
                self.urlpath,
                self.storage_options,
                dataset=self.root or None,
                unsupported=unsupported,
                traffic=self.traffic,
                _filesystem=self.filesystem,
                _lazy_allocations=True,
                _return_blob=True,
                _blob=self.hdf5_blob,
            )
        else:
            self.hdf5_index = load_hdf5_index(
                hdf5_index,
                self.urlpath,
                self.storage_options,
                filesystem=self.filesystem,
                dataset=self.root or None,
            )
        for path, metadata in self.hdf5_index["groups"].items():
            self._add(path, "group")
            self.attrs[path] = {
                key: decode_hdf5_value(value) for key, value in metadata.get("attrs", {}).items()
            }
        for path, metadata in self.hdf5_index["datasets"].items():
            self._add(path, "ctable" if metadata.get("kind") == "ctable" else "ndarray", metadata)
            self.attrs[path] = {
                key: decode_hdf5_value(value) for key, value in metadata.get("attrs", {}).items()
            }
        for path, message in unsupported.items():
            self._validate(path)
            self.nodes[path] = ("unsupported", message)
        self.notice = "HDF5 view includes indexed groups and datasets; external and soft links are omitted."

    def ensure_hdf5_allocations(self, path):
        """Populate one deferred HDF5 allocation map and return its metadata."""
        from blosc2.hdf5_source import scan_hdf5_allocations

        with self.lock:
            metadata = self.hdf5_index["datasets"][path]
            if metadata["allocated"] is None:
                metadata["allocated"] = scan_hdf5_allocations(
                    self.urlpath,
                    path,
                    self.storage_options,
                    traffic=self.traffic,
                    _filesystem=self.filesystem,
                    _blob=self.hdf5_blob,
                )
                self.save_manifest()
            return metadata

    def ensure_hdf5_allocations_many(self, paths):
        """Populate deferred HDF5 allocation maps in one scan."""
        from blosc2.hdf5_source import scan_hdf5_allocations_many

        with self.lock:
            missing = [path for path in paths if self.hdf5_index["datasets"][path]["allocated"] is None]
            if missing:
                allocations = scan_hdf5_allocations_many(
                    self.urlpath,
                    missing,
                    self.storage_options,
                    traffic=self.traffic,
                    _filesystem=self.filesystem,
                    _blob=self.hdf5_blob,
                )
                for path, allocated in allocations.items():
                    self.hdf5_index["datasets"][path]["allocated"] = allocated
                self.save_manifest()

    def attach_hdf5_source_cache(self, path, marker):
        self.hdf5_source_cache_path = path
        self.hdf5_source_cache_marker = marker
        if path is not None and self.hdf5_blob is not None:
            self.hdf5_index = dict(self.hdf5_index)
            self.hdf5_index["source_sha256"] = hashlib.sha256(self.hdf5_blob).hexdigest()
        elif marker is not None:
            self.hdf5_index["source_cache_version"] = marker["token"]

    def publish_source_cache(self, *, refresh=False):
        if self.format == "b2z" and self.archive is not None:
            self.archive.publish_source(refresh=refresh)
        if self.hdf5_source_cache_path is not None:
            from blosc2.hdf5_source import publish_hdf5_source_cache

            publish_hdf5_source_cache(
                self.hdf5_source_cache_path,
                self.hdf5_blob,
                self.hdf5_index,
                expected=getattr(self, "hdf5_source_cache_marker", None),
                refresh=refresh,
            )

    def ensure_pytables_indexes(self, table_path):
        """Discover one table's hidden PyTables index nodes on first use."""
        from blosc2.hdf5_source import decode_hdf5_value, scan_pytables_indexes

        with self.lock:
            metadata = self.hdf5_index["datasets"][table_path]
            if "pytables_indexes" in metadata:
                return
            groups, datasets, indexes = scan_pytables_indexes(
                self.urlpath,
                table_path,
                metadata,
                self.storage_options,
                traffic=self.traffic,
                _filesystem=self.filesystem,
                _blob=self.hdf5_blob,
            )
            self.hdf5_index["groups"].update(groups)
            self.hdf5_index["datasets"].update(datasets)
            metadata["pytables_indexes"] = indexes
            for path, item in groups.items():
                if path not in self.nodes:
                    self._add(path, "group")
                self.attrs[path] = {
                    key: decode_hdf5_value(value) for key, value in item.get("attrs", {}).items()
                }
            for path, item in datasets.items():
                if path not in self.nodes:
                    self._add(path, "ndarray")
                self.attrs[path] = {
                    key: decode_hdf5_value(value) for key, value in item.get("attrs", {}).items()
                }
            self.save_manifest()

    def _open_zarr(self):
        import zarr

        from blosc2.zarr_source import counting_store, owned_fsspec_store

        self.zstore = counting_store(
            zarr,
            owned_fsspec_store(zarr, self.filesystem, self.filesystem._strip_protocol(self.urlpath)),
            self.traffic,
            metadata=self.metadata if self.persist_metadata else None,
        )
        # Open the requested node directly; array-only readers need no parent LIST.
        try:
            node = zarr.open(store=self.zstore, path=self.root, mode="r")
        except (ValueError, TypeError, NotImplementedError):
            # Invalid codec metadata in a consolidated sibling must not block
            # the group root. Ordinary discovery can isolate that child.
            node = zarr.open(store=self.zstore, path=self.root, mode="r", use_consolidated=False)
        self.nodes[self.root] = ("group" if isinstance(node, zarr.Group) else "ndarray", node)
        self.attrs[self.root] = dict(node.attrs)

    @staticmethod
    def _caterva2_kind(info):
        kind = info.get("kind")
        if kind in {"group", "ctable", "ndarray"}:
            return kind
        if "schema_dict" in info and "nrows" in info:
            return "ctable"
        if "shape" in info and "dtype" in info:
            return "ndarray"
        if kind in {"file", "schunk"} or all(
            key in info for key in ("nbytes", "nchunks", "chunksize", "cparams")
        ):
            from blosc2.remote_file import validate_file_metadata

            validate_file_metadata(info)
            return "file"
        return "unsupported"

    def _caterva2_table_metadata(self, path, info):
        schema = info.get("schema_dict")
        if not isinstance(schema, dict):
            raise ValueError("Caterva2 CTable metadata has no schema_dict")
        schema = dict(schema)
        if "n_rows" not in schema and isinstance(info.get("nrows"), int):
            schema["n_rows"] = info["nrows"]
        from blosc2.c2array import _auth_headers, _server_url, _sync_client

        url = _server_url(self.caterva2.urlbase, f"api/fetch/{path}")
        client = _sync_client() if self.transport is None else self.transport
        response = client.get(url, params={"slice_": "0:0"}, headers=_auth_headers(self.caterva2.auth_token))
        response.raise_for_status()
        self.traffic.charge(len(response.content))
        # Validate now so malformed frames never enter a durable manifest.
        empty = blosc2.ctable_from_cframe(response.content)
        if empty.nrows != 0:
            raise ValueError("Caterva2 empty CTable fetch returned rows")
        return {
            "kind": "ctable",
            "schema": json.dumps(schema),
            "info": info,
            "empty_cframe": response.content,
        }

    def _caterva2_get(self, endpoint, path):
        from blosc2.c2array import _auth_headers, _server_url, _sync_client

        url = _server_url(self.caterva2.urlbase, f"api/{endpoint}/{path}")
        client = _sync_client() if self.transport is None else self.transport
        response = client.get(url, headers=_auth_headers(self.caterva2.auth_token))
        response.raise_for_status()
        self.traffic.charge(len(response.content))
        if len(response.content) > 8 << 20:
            raise ValueError("Caterva2 discovery response exceeds 8 MiB")
        return response.json()

    def _open_caterva2(self):
        self.metadata["caterva2_listing_version"] = 2
        self._discover_caterva2_node(self.root)
        if self.nodes[self.root][0] not in {"group", "ctable", "ndarray", "file"}:
            raise ValueError("Caterva2 source root is not an array, group, or CTable")

    def _discover_caterva2_node(self, full):
        # attrs membership distinguishes actual metadata from structural group
        # placeholders. An unlisted mount must not be mistaken for an empty group.
        if full in self.attrs:
            return
        try:
            info = (
                self.root_info
                if full == self.root and self.root_info is not None
                else self._caterva2_get("info", full)
            )
        except Exception as error:
            if getattr(getattr(error, "response", None), "status_code", None) == 404:
                raise KeyError(full) from error
            raise
        if not isinstance(info, dict):
            raise ValueError("Invalid Caterva2 info response")
        kind = self._caterva2_kind(info)
        value = self._caterva2_table_metadata(full, info) if kind == "ctable" else None
        if kind == "unsupported":
            value = "Caterva2 object kind is unsupported"
        attrs = dict(info.get("attrs") or info.get("vlmeta") or {})
        annotations = dict(info.get("catalog_attrs") or {})
        # Validate all potentially failing work before changing the registry.
        # Only this node and its ancestors can change. Do not copy a complete
        # large catalog for each child's metadata request.
        ancestors = [full]
        while ancestors[-1]:
            ancestors.append(ancestors[-1].rpartition("/")[0])
        previous = {key: self.nodes.get(key) for key in ancestors}
        try:
            self.nodes.pop(full, None)
            self._add(full, kind, value)
        except BaseException:
            for key, old in previous.items():
                if old is None:
                    self.nodes.pop(key, None)
                else:
                    self.nodes[key] = old
            raise
        self.attrs[full] = attrs
        if kind == "file":
            from blosc2.remote_file import validate_file_metadata

            self.metadata.setdefault("caterva2_files", {})[full] = validate_file_metadata(info)
        if annotations:
            self.metadata.setdefault("catalog_attrs", {})[full] = annotations

    def _list_caterva2(self, full):
        leaves = self._caterva2_get("list", full)
        if not isinstance(leaves, list) or any(not isinstance(path, str) for path in leaves):
            raise ValueError("Invalid Caterva2 list response")
        if len(leaves) > 100000:
            raise ValueError("Caterva2 listing exceeds the 100000-entry discovery limit")
        children = set()
        for relative in leaves:
            if not relative:
                raise ValueError("Invalid empty Caterva2 list entry")
            self._validate(relative)
            if any(c in relative for c in "%?#"):
                raise ValueError("Unsafe Caterva2 list path")
            children.add(full + "/" + relative.split("/", 1)[0])
        previous = self.nodes.copy()
        try:
            for child in sorted(children):
                if child not in self.nodes:
                    self._add(child, "group")
        except BaseException:
            self.nodes = previous
            raise
        # Only the queried group is complete. Recursive server listings do not
        # imply that descendant groups/mounts have themselves been listed.
        self.listed[full] = sorted(children)

    def _path(self, path):
        if not isinstance(path, str):
            raise TypeError("RemoteStore paths must be strings")
        relative = path.strip("/")
        self._validate(relative)
        if self.format == "caterva2" and any(c in relative for c in "%?#"):
            raise ValueError("Unsafe Caterva2 dataset path")
        return "/".join(p for p in (self.root, relative) if p)

    def resolve(self, path):
        """Resolve a relative path without listing a Zarr parent."""
        full = self._path(path)
        if self.format == "caterva2":
            self._discover_caterva2_node(full)
        if self.format == "zarr" and (
            full not in self.nodes or (self.nodes[full][0] != "unsupported" and self.nodes[full][1] is None)
        ):
            import zarr

            try:
                node = zarr.open(store=self.zstore, path=full, mode="r", use_consolidated=False)
            except FileNotFoundError as exc:
                raise KeyError(path) from exc
            except (ValueError, TypeError, NotImplementedError) as exc:
                self._add(full, "unsupported", f"{type(exc).__name__}: {exc}")
            else:
                self.nodes.pop(full, None)
                self._add(full, "group" if isinstance(node, zarr.Group) else "ndarray", node)
                self.attrs[full] = dict(node.attrs)
        if full not in self.nodes:
            raise KeyError(path)
        return full

    def kind(self, path):
        return self.nodes[self.resolve(path)][0]

    def list_children(self, path):  # noqa: C901
        full = self._path(path)
        if self.nodes[full][0] != "group":
            return []
        if full not in self.listed:
            if self.format == "caterva2":
                self._list_caterva2(full)
            elif self.format == "zarr":
                import zarr

                group = self.nodes[full][1]
                try:
                    children = group.members(max_depth=0)
                except (ValueError, TypeError, NotImplementedError):
                    # One unknown codec must not hide supported siblings. Use the
                    # store's immediate-directory API only on this failure path.
                    from zarr.core.sync import sync

                    async def names():
                        return [name async for name in self.zstore.list_dir(full)]

                    try:
                        names = sync(names())
                    except Exception as exc:
                        raise OSError(
                            "Cannot list Zarr group; check LIST permission and backend support"
                        ) from exc
                    children = []
                    for name in names:
                        if name in {".zattrs", ".zarray", ".zgroup", ".zmetadata", "zarr.json"}:
                            continue
                        try:
                            children.append((name, group[name]))
                        except KeyError:
                            continue  # unrelated storage object
                        except (ValueError, TypeError, NotImplementedError) as exc:
                            key = "/".join(p for p in (full, name) if p)
                            self._validate(key)
                            self.nodes[key] = ("unsupported", f"{type(exc).__name__}: {exc}")
                except Exception as exc:
                    raise OSError(
                        "Cannot list Zarr group; check LIST permission and backend support"
                    ) from exc
                if (
                    not children
                    and group.metadata.consolidated_metadata is None
                    and urlsplit(self.urlpath).scheme in {"http", "https"}
                ):
                    from zarr.core.sync import sync

                    async def has_listing():
                        async for _ in self.zstore.list_dir(full):
                            return True
                        return False

                    if not sync(has_listing()):
                        raise OSError(
                            "Cannot list this HTTP Zarr group without a directory listing or consolidated "
                            "metadata. Run zarr.consolidate_metadata() on the source store and publish "
                            "its updated metadata. Direct array paths remain accessible."
                        )
                for name, node in children:
                    key = "/".join(p for p in (full, name) if p)
                    self._validate(key)
                    self.nodes[key] = ("group" if isinstance(node, zarr.Group) else "ndarray", node)
                    self.attrs[key] = dict(node.attrs)
            self.listed[full] = sorted(
                key for key in self.nodes if key != full and key.rpartition("/")[0] == full
            )
        self._check_node_limit()
        return self.listed[full].copy()

    def open_source(self, path):
        full = self.resolve(path)
        if full in self.sources:
            return self.sources[full]
        kind, value = self.nodes[full]
        if kind != "ndarray" and not (kind == "ctable" and self.format == "hdf5"):
            raise NotImplementedError(
                value if isinstance(value, str) else "Array access is unavailable for this node"
            )
        if self.format == "b2z":
            source = self._open_b2z_source(full)
        elif self.format == "hdf5":
            from blosc2.hdf5_source import HDF5NDSource

            source = HDF5NDSource(
                self.urlpath,
                full,
                hdf5_index=self.hdf5_index,
                storage_options=self.storage_options,
                _traffic=self.traffic,
                _filesystem=self.filesystem,
                _blob=self.hdf5_blob,
                _ensure_allocations=self.ensure_hdf5_allocations,
            )
        elif self.format == "caterva2":
            source = _Caterva2ArraySource(
                full,
                urlbase=self.caterva2.urlbase,
                auth_token=self.caterva2.auth_token,
                _traffic=self.traffic,
                _transport=self.transport,
            )
            self.source_descriptors[full] = caterva2_source_descriptor(
                blosc2.URLPath(full, urlbase=self.caterva2.urlbase)
            )
        else:
            from blosc2.zarr_source import ZarrNDSource

            url = urlsplit(self.urlpath)
            leaf_url = urlunsplit(url._replace(path=url.path.rstrip("/") + "/" + full))
            source = ZarrNDSource(self.zstore, _path=full, _urlpath=leaf_url, _traffic=self.traffic)
        if self.source_validator is not None:
            self.source_validator(source)
        self.sources[full] = source
        return source

    def open_ctable_array(self, table_path, logical_key):
        """Open one external NDArray member hidden below a CTable node."""
        if self.format != "b2z":
            raise NotImplementedError("Remote CTable access currently requires a B2Z source")
        full = "/".join(part.strip("/") for part in (table_path, logical_key) if part.strip("/"))
        self._validate(full)
        if full in self.sources:
            return self.sources[full]
        matches = [info for info in self.archive.members if info.filename == full + ".b2nd"]
        if len(matches) != 1:
            raise NotImplementedError(f"Remote CTable array {full!r} is unavailable or not external")
        info = matches[0]
        if info.flag_bits & 1 or info.compress_type != 0:
            raise NotImplementedError(
                f"Remote CTable array {full!r} requires an unencrypted ZIP_STORED member"
            )
        source = self._open_b2z_source(full)
        if self.source_validator is not None:
            self.source_validator(source)
        self.nodes[full] = ("ndarray", None)
        self.sources[full] = source
        return source

    def open_ctable_carrier(self, table_path, logical_key):
        """Open a RemoteArray carrier stored as a CTable column."""
        if self.format != "b2z":
            raise NotImplementedError("Remote CTable access currently requires a B2Z source")
        full = "/".join(part.strip("/") for part in (table_path, logical_key) if part.strip("/"))
        self._validate(full)
        matches = [info for info in self.archive.members if info.filename == full + ".b2nd"]
        if len(matches) != 1:
            raise NotImplementedError(f"Remote CTable source carrier {full!r} is unavailable")
        offset, length = self.archive.member_window(matches[0])
        carrier = blosc2.ndarray_from_cframe(self.archive._read_archive(offset, length), copy=True)
        return blosc2.RemoteArray._from_carrier_with_owner(carrier, self, full + ".source")

    def open_ctable_batch(self, full):  # noqa: C901
        """Open one external BatchArray member hidden below a CTable node."""
        if full in self.batch_caches:
            return self.batch_caches[full]
        if self.format != "b2z":
            raise NotImplementedError("Remote CTable access currently requires a B2Z source")
        self._validate(full)
        from blosc2.b2z_source import B2ZBatchSource

        generation = self.generation

        def check_open():
            if self._closed:
                raise RuntimeError("RemoteCTable handle is closed")
            if self.generation != generation:
                raise RuntimeError("RemoteCTable handle is stale; look it up again after refresh")

        self.archive.capture_metadata = True
        try:
            source = B2ZBatchSource(self.archive, full, check_open)
            if self.batch_validator is not None:
                self.batch_validator(source)
        finally:
            self.archive.capture_metadata = False
            self.archive._opening_ranges.clear()
        if self.cache_policy is blosc2.CachePolicy.NONE:
            return source
        from blosc2.remote_batch import _RemoteBatchCache

        path = None
        artifact = None
        if self.disk is not None:
            path = self.disk.batch_payload_path(self.generation, full)
        elif not self.is_mutable:
            if self.artifact_offsets is not None:
                prefix = f"{full}.b2b.cache/"
                offsets = {}
                for name, info in self.artifact_offsets.items():
                    if name.startswith(prefix):
                        suffix = name[len(prefix) :]
                        if not suffix.endswith(".chunk") or not suffix[:-6].isdigit():
                            raise ValueError("Invalid cached batch member")
                        offsets[int(suffix[:-6])] = info
                artifact = self.artifact_path, offsets
            elif self.artifact_path is not None:
                path = os.path.join(self.artifact_path, f"{full}.b2b.cache")
        key = f"{self.cache_namespace}:{full}" if self.cache_namespace else full
        self.batch_caches[full] = _RemoteBatchCache(
            source, key, self.cache_coordinator, path, read_only=not self.is_mutable, artifact=artifact
        )
        return self.batch_caches[full]

    def load_ctable_attrs(self, table_path):
        """Load one table's user attributes without opening its data arrays."""
        if self.format == "parquet":
            return {}
        if table_path in self.attrs:
            return dict(self.attrs[table_path])
        member = "/".join(part for part in (table_path, "_vlmeta.b2f") if part)
        matches = [info for info in self.archive.members if info.filename == member]
        if len(matches) > 1:
            raise ValueError(f"Duplicate Remote CTable metadata member {member!r}")
        if matches:
            from blosc2.b2z_source import member_vlmeta

            self.attrs[table_path] = dict(member_vlmeta(self.archive, matches[0]))
        else:
            self.attrs[table_path] = {}
        self.save_manifest()
        return dict(self.attrs[table_path])

    def fetch_caterva2_table(self, table_path, start, stop, field=None):
        """Fetch one bounded CTable result frame from a Caterva2 source."""
        if self.format != "caterva2":
            raise RuntimeError("Caterva2 table fetch used for a different source kind")
        from blosc2.c2array import _auth_headers, _server_url, _sync_client

        params = {"slice_": f"{start}:{stop}"}
        if field is not None:
            params["field"] = field
        cache_key = (
            hashlib.sha256(table_path.encode()).hexdigest()
            + "-"
            + hashlib.sha256(
                json.dumps(
                    [table_path, int(start), int(stop), field],
                    separators=(",", ":"),
                ).encode()
            ).hexdigest()
        )
        if start != stop and self.cache_policy is not blosc2.CachePolicy.NONE:
            if self.table_frame_cache is None:
                self.table_frame_cache = _Caterva2FrameCache(self)
            cached = self.table_frame_cache.get(cache_key)
            if cached is not None:
                return blosc2.ctable_from_cframe(cached)
        url = _server_url(self.caterva2.urlbase, f"api/fetch/{table_path}")
        client = _sync_client() if self.transport is None else self.transport
        response = client.get(url, params=params, headers=_auth_headers(self.caterva2.auth_token))
        response.raise_for_status()
        self.traffic.charge(len(response.content))
        result = blosc2.ctable_from_cframe(response.content)
        if start != stop and self.cache_policy is not blosc2.CachePolicy.NONE:
            self.table_frame_cache.put(cache_key, response.content)
        return result

    def _open_b2z_source(self, full):
        from blosc2.b2z_source import B2ZNDSource

        # Immutable archives trust their persisted identity when restoring leaves.
        seeds = self.archive.metadata.get("ctable_seeds", {})
        if full in seeds and self.archive.blob is None:
            return B2ZNDSource(
                self.urlpath,
                full,
                _seed=seeds[full],
                storage_options=self.storage_options,
                _filesystem=self.filesystem,
                _traffic=self.traffic,
            )
        kind, info = self.nodes.get(full, (None, None))
        if kind == "ndarray" and info is None:
            # Discovery snapshots keep logical nodes, not ZipInfo objects.
            # Reconstruct the physical name from the archive, never by guessing
            # whether '-' is a path separator or a literal tree key byte.
            members = {member.filename: member for member in self.archive.members}
            decode_key = self._b2z_key_decoder(members)
            matches = [
                member
                for name, member in members.items()
                if name.endswith(".b2nd") and decode_key(name).lstrip("/") == full
            ]
            if len(matches) == 1:
                info = matches[0]
                self.nodes[full] = (kind, info)
        # Discovery exposes decoded DictStore keys, but range reads must use
        # the archive's physical (possibly %HH-escaped) member name.
        dataset = info.filename.removesuffix(".b2nd") if kind == "ndarray" and info is not None else full
        source = B2ZNDSource(self.urlpath, dataset, _archive=self.archive)
        if self.persist_metadata and any(
            kind == "ctable" and full.startswith(root + "/" if root else "")
            for root, (kind, _) in self.nodes.items()
        ):
            self.archive.metadata.setdefault("ctable_seeds", {})[full] = source._seed
        return source

    def remote_array(self, full):
        """Return a RemoteArray sharing this discovery owner's resources."""
        if self.format == "hdf5" and full in self.nodes:
            from blosc2.hdf5_source import HDF5NDSource

            source = self.sources.get(full)
            if source is None:
                source = HDF5NDSource(
                    self.urlpath,
                    full,
                    hdf5_index=self.hdf5_index,
                    storage_options=self.storage_options,
                    _traffic=self.traffic,
                    _filesystem=self.filesystem,
                    _blob=self.hdf5_blob,
                    _ensure_allocations=self.ensure_hdf5_allocations,
                )
                if self.source_validator is not None:
                    self.source_validator(source)
                self.sources[full] = source
        else:
            relative = full[len(self.root) + 1 :] if self.root else full
            source = self.open_source(relative) if full in self.nodes else None
        if source is None:
            raise KeyError(full)
        descriptor = self.source_descriptors.get(full)
        if descriptor is None:
            descriptor = {
                "kind": self.format,
                "version": 1,
                "urlpath": source.urlpath,
                "assume_immutable": True,
            }
            if self.format in {"b2z", "hdf5"}:
                descriptor["dataset"] = source.dataset if self.format == "b2z" else full
        return blosc2.RemoteArray(
            source,
            _source_descriptor=descriptor,
            _store_owner=self,
            cache_policy=self.cache_policy,
            max_cache_bytes=(
                self.max_cache_bytes
                if self.cache_policy is not blosc2.CachePolicy.NONE
                else CACHE_POLICY_DEFAULT
            ),
        )

    def acquire(self):
        with self.lock:
            if self._closed:
                raise RuntimeError("RemoteStore resources are closed")
            self._users += 1

    def release(self):
        with self.lock:
            self._users -= 1
            if not self._users:
                self.close()

    def restore_caches(self, manifest):  # noqa: C901
        if self.format == "parquet":
            from blosc2.remote_parquet import ParquetCache

            if self.parquet_cache is not None:
                self.parquet_cache.close()
            if self.artifact_path is not None and self.disk is None and manifest:
                self._cleanup_dir = tempfile.TemporaryDirectory(prefix="parquet-artifact-")
                target = Path(self._cleanup_dir.name) / "parquet-groups"
                target.mkdir()
                members = set(manifest.get("parquet_caches", []))
                if self.artifact_offsets is not None:
                    with zipfile.ZipFile(self.artifact_path) as archive:
                        for info in archive.infolist():
                            parts = PurePosixPath(info.filename).parts
                            if len(parts) >= 3 and parts[0] == "parquet-groups" and parts[1] in members:
                                archive.extract(info, self._cleanup_dir.name)
                else:
                    for name in members:
                        source = Path(self.artifact_path) / "parquet-groups" / name
                        if source.is_dir():
                            shutil.copytree(source, target / name)
                self.parquet_artifact_dir = target
            self.parquet_cache = ParquetCache(self)
            return
        if manifest:
            self.restoring = True
            for path in manifest["caches"]:
                self._validate(path)
                if path.endswith(".source") and path not in self.nodes:
                    # External CTable columns are registered lazily when their
                    # persisted carrier is opened.  get_cache() adopts this
                    # artifact leaf after that source has been authorized.
                    continue
                if path not in self.nodes or (
                    self.nodes[path][0] != "ndarray"
                    and not (self.format == "hdf5" and self.nodes[path][0] == "ctable")
                ):
                    raise ValueError("Invalid cached RemoteStore leaf")
                if self.format == "hdf5":
                    from blosc2.hdf5_source import HDF5NDSource

                    source = self.sources.get(path)
                    if source is None:
                        source = HDF5NDSource(
                            self.urlpath,
                            path,
                            hdf5_index=self.hdf5_index,
                            storage_options=self.storage_options,
                            _traffic=self.traffic,
                            _filesystem=self.filesystem,
                            _blob=self.hdf5_blob,
                            _ensure_allocations=self.ensure_hdf5_allocations,
                        )
                        self.sources[path] = source
                    self.get_cache(source)
                    continue
                relative = path[len(self.root) + 1 :] if self.root else path
                self.resolve(relative)
                self.get_cache(self.open_source(relative))
            for path in manifest.get("batch_caches", []):
                self.open_ctable_batch(path)
            if self.format == "caterva2" and (
                manifest.get("caterva2_frames")
                or (
                    self.disk is not None
                    and (self.disk.path / f"{self.generation}.b2d" / "_caterva2_rows").is_dir()
                )
            ):
                self.table_frame_cache = _Caterva2FrameCache(self)
            self.cache_coordinator.enforce()
            self.restoring = False

    def group(self, number, physical):
        if self.format != "parquet" or self.parquet_cache is None:
            raise RuntimeError("Parquet cache is unavailable")
        return self.parquet_cache.group(number, physical)

    def get_cache(self, source, *, seed=None):
        key = next(path for path, value in self.sources.items() if value is source)
        coordinator_key = f"{self.cache_namespace}:{key}" if self.cache_namespace else key
        if key not in self.caches:
            if getattr(self, "shared", False):
                descriptor = self.source_descriptors.get(key)
                if descriptor is None:
                    descriptor = {
                        "kind": self.format,
                        "version": 1,
                        "urlpath": source.urlpath,
                        "assume_immutable": True,
                    }
                    if self.format in {"b2z", "hdf5"}:
                        descriptor["dataset"] = key
                runtime = blosc2.RemoteArray.with_sparse_cache(
                    source,
                    self.disk.payload_path(self.generation, key),
                    source_descriptor=descriptor,
                    max_cache_bytes=None,
                    carrier=seed,
                )
                proxy = runtime._proxy
                if proxy is None:
                    raise ValueError("Shared store caching requires a stable source identity")
                proxy._cache_coordinator = self.cache_coordinator
                proxy._cache_key = coordinator_key
                self.cache_coordinator.register(proxy)
                self.caches[key] = proxy
                self.save_manifest()
                return proxy
            if not self.is_mutable:
                carrier = None
                if self.artifact_offsets is not None:
                    leaf_name = f"{key}.b2nd"
                    if leaf_name in self.artifact_offsets:
                        offset = self.artifact_offsets[leaf_name]["offset"]
                        carrier = blosc2.blosc2_ext.open(self.artifact_path, mode="r", offset=offset)
                elif self.artifact_path is not None:
                    leaf_path = os.path.join(self.artifact_path, f"{key}.b2nd")
                    if os.path.exists(leaf_path):
                        carrier = blosc2.blosc2_ext.open(leaf_path, mode="r", offset=0)
                if carrier is None:
                    carrier = blosc2.empty(
                        source.shape,
                        source.dtype,
                        chunks=source.chunks,
                        blocks=source.blocks,
                        cparams=source.cparams,
                    )
                    carrier.schunk.mode = "r"
                self.caches[key] = blosc2.Proxy(
                    source,
                    _cache=carrier,
                    mode="r",
                    _refresh_source=False,
                    _cache_coordinator=self.cache_coordinator,
                    _cache_key=coordinator_key,
                    _persistent_dirty=False,
                )
                return self.caches[key]

            path = None if self.disk is None else str(self.disk.payload_path(self.generation, key))
            identity = {"generation": self.generation, "dataset": key}
            exists = path is not None and os.path.exists(path)
            self.caches[key] = blosc2.Proxy(
                source,
                urlpath=path,
                mode="a",
                _refresh_source=False,
                _cache_coordinator=self.cache_coordinator,
                _cache_key=coordinator_key,
                _persistent_dirty=self.disk is not None,
                meta={"remote-store": identity} if path is not None and not exists else None,
            )
            if exists and self.caches[key].schunk.meta.get("remote-store") != identity:
                self.caches.pop(key)
                raise ValueError("RemoteStore payload generation or dataset mismatch")
            self.save_manifest()
        return self.caches[key]

    def prepare_refresh(self, kind):
        """Prepare fresh discovery without publishing or retiring the current generation."""
        if not self.is_mutable:
            raise ValueError("Cannot refresh an immutable remote artifact; use a writable cache")
        replacement = RemoteDiscovery(
            self.caterva2 if self.format == "caterva2" else self.urlpath,
            self.storage_options,
            dataset=None if self.format == "caterva2" else self.root,
            persist_metadata=self.disk is not None,
            _filesystem=self._external_filesystem,
            _source_validator=self.source_validator,
            _batch_validator=self.batch_validator,
            _filesystem_resolver=self.filesystem_resolver,
            _manifest_validator=self.manifest_validator,
            _max_nodes=self.max_nodes,
            _source_format=self.format,
            _transport=self.transport,
            _source_cache_dir=self.source_cache_dir,
            _refresh_source=True,
            _local_source=self.local_source,
            _parquet_conversion=self.parquet_conversion,
        )
        try:
            if replacement.nodes[replacement.root][0] != kind:
                raise ValueError(f"Refreshed source is no longer a {kind}")
            replacement.cache_policy = self.cache_policy
            replacement.nested_storage_options = self.nested_storage_options
            replacement.max_cache_bytes = self.max_cache_bytes
            replacement.cache_coordinator = CacheCoordinator(self.max_cache_bytes)
            replacement.shared = getattr(self, "shared", False)
            replacement.mutable = self.mutable
            replacement.restoring = True
            replacement.disk = self.disk
            if replacement.format == "parquet":
                replacement.restore_caches(None)
            replacement.hdf5_source_cache_path = self.hdf5_source_cache_path
            if self.hdf5_source_cache_path is not None and replacement.hdf5_blob is None:
                # A large replacement has no retained bytes, but must invalidate
                # sibling scopes that still describe the previous small source.
                replacement.hdf5_index["source_cache_version"] = hashlib.sha256(
                    uuid.uuid4().bytes
                ).hexdigest()
            return replacement
        except BaseException:
            if replacement.disk is self.disk:
                replacement.disk = None
            replacement.close()
            raise

    def close(self):
        if self._closed:
            return
        try:
            self.save_manifest()
        finally:
            try:
                self._close_resources()
            finally:
                if self.disk is not None:
                    self.disk.close()
                if self._cleanup_dir is not None:
                    self._cleanup_dir.cleanup()
                    self._cleanup_dir = None

    def _close_resources(self):
        self._closed = True
        for store in getattr(self, "linked_stores", {}).values():
            store.close()
        getattr(self, "linked_stores", {}).clear()
        if self.archive is not None:
            self.archive.close()
            self.archive = None
        if self.zstore is not None:
            self.zstore.close()
            self.zstore = None
        if getattr(self, "parquet_cache", None) is not None:
            self.parquet_cache.close()
            self.parquet_cache = None
        if getattr(self, "parquet_file", None) is not None:
            self.parquet_file.close()
            self.parquet_file = None
        if getattr(self, "parquet_handle", None) is not None:
            self.parquet_handle.close()
            self.parquet_handle = None
        for source in self.sources.values():
            if isinstance(source, blosc2.HDF5NDSource):
                source.close()
        self.sources.clear()
        getattr(self, "source_descriptors", {}).clear()
        self.caches.clear()
        getattr(self, "batch_caches", {}).clear()
        self.table_frame_cache = None
        self.nodes.clear()
        self.attrs.clear()
        self.listed.clear()
        self.hdf5_index = None
        if self.filesystem is not None and self._external_filesystem is None:
            # s3fs already registered this exact close through weakref.finalize,
            # and its aiobotocore cleanup is not idempotent.  Other fsspec
            # clients (notably HTTP) still need deterministic closure here.
            session = getattr(self.filesystem, "_session", None)
            close = getattr(self.filesystem, "close_session", None)
            if close is not None and session is not None and not hasattr(self.filesystem, "_s3creator"):
                close(self.filesystem.loop, session)
        self.filesystem = None

    def _export_metadata(self):
        if self.format == "hdf5":
            self._validate_hdf5_index()
            return self.hdf5_index
        if self.format != "b2z":
            return self.metadata
        metadata = dict(self.archive.metadata)
        ranges = list(metadata.get("ranges", ()))
        for offset, data in (
            *self.archive._captured_ranges,
            *self.archive._opening_ranges,
            *self.archive._batch_ranges,
        ):
            if not any(
                start <= offset and offset + len(data) <= start + len(saved) for start, saved in ranges
            ):
                ranges.append((offset, data))
        metadata["ranges"] = ranges
        return metadata

    def save_selection(  # noqa: C901
        self,
        full_path,
        destination: str | os.PathLike,
        *,
        include_cache: bool = True,
        mutable: bool | None = None,
        overwrite: bool = False,
    ) -> str:
        """Export the current store or subtree to a portable .b2z reference archive."""
        if self.local_source and self.format != "parquet":
            raise ValueError("local-source caches cannot be exported as portable RemoteStore references")
        if not self.local_source:
            validate_persistable_url(self.urlpath)
        if not isinstance(include_cache, bool):
            raise TypeError("include_cache must be a boolean")
        if mutable is not None and not isinstance(mutable, bool):
            raise TypeError("mutable must be a boolean")
        dest_abs, dest_dir = self._validate_save_destination(destination, overwrite)

        with self.lock:
            if self.format == "parquet" and self.parquet_source_marker is None:
                from blosc2.remote_parquet import _source_marker

                self.parquet_source_marker = _source_marker(
                    self.urlpath, self.storage_options, self.filesystem
                )
                if "size" not in self.parquet_source_marker or len(self.parquet_source_marker) < 2:
                    raise ValueError(
                        "A portable Parquet reference requires source size and a version marker"
                    )
                self.metadata["parquet"]["source_marker"] = self.parquet_source_marker
            effective_mutable = self.mutable if mutable is None else mutable
            if include_cache:
                retained = self.cache_coordinator.cache_bytes
                if self.max_cache_bytes is not None and retained > self.max_cache_bytes:
                    raise ValueError(
                        f"Retained cache ({retained} bytes) exceeds max_cache_bytes ({self.max_cache_bytes})"
                    )

            metadata = self._export_metadata()

            src_desc, nodes, attrs, listed, candidates = self._collect_export_nodes(full_path, include_cache)
            if any(kind == "file" for kind, _ in nodes.values()):
                raise NotImplementedError(
                    "Hierarchy export containing files is unsupported; download files individually"
                )

            staging_dir = tempfile.mkdtemp(prefix="b2z-export-", dir=dest_dir)
            fd, tmp_zip = mkstemp_for_replace(dest_abs, prefix="export-", suffix=".b2z.tmp")
            # Written through the fd: the file may already have a read-only target's mode
            tmp_file = os.fdopen(fd, "w+b")
            try:
                exported_caches = []
                for orig_key in candidates:
                    proxy = self.caches.get(orig_key)
                    if proxy is None or not proxy._cache_sizes:
                        continue
                    self._copy_leaf_carrier(orig_key, proxy, staging_dir)
                    exported_caches.append(orig_key)

                exported_batches = self._export_batch_caches(full_path, staging_dir) if include_cache else []

                exported_parquet = []
                if self.format == "parquet" and include_cache:
                    for name, (table, _) in self.parquet_cache.cache.items():
                        filename = self.parquet_cache._filename(*name)
                        destination = Path(staging_dir) / "parquet-groups" / filename
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        with table.copy(urlpath=destination):
                            pass
                        exported_parquet.append(filename)
                    if self.parquet_cache.cache_dir is not None:
                        for path in self.parquet_cache.cache_dir.glob("*-*.b2d"):
                            if path.name not in exported_parquet and path.is_dir():
                                destination = Path(staging_dir) / "parquet-groups" / path.name
                                shutil.copytree(path, destination)
                                exported_parquet.append(path.name)

                exported_frames = []
                if self.format == "caterva2" and include_cache:
                    if self.table_frame_cache is None:
                        self.table_frame_cache = _Caterva2FrameCache(self)
                    allowed = {
                        hashlib.sha256(path.encode()).hexdigest()
                        for path, (kind, _) in nodes.items()
                        if kind == "ctable"
                    }
                    for key in self.table_frame_cache._cache_sizes:
                        if key.partition("-")[0] not in allowed:
                            continue
                        payload = self.table_frame_cache.get(key)
                        if payload is None:
                            continue
                        target = Path(staging_dir) / "_caterva2_rows" / f"{key}.cframe"
                        target.parent.mkdir(exist_ok=True)
                        target.write_bytes(payload)
                        exported_frames.append(key)

                linked_exports = self._export_linked_stores(full_path, staging_dir) if include_cache else {}

                exported_manifest = {
                    "version": 1,
                    "source": src_desc,
                    "generation": self.generation,
                    "nodes": nodes,
                    "attrs": attrs,
                    "listed": listed,
                    "notice": self.notice,
                    "metadata": metadata,
                    "caches": sorted(exported_caches),
                    "batch_caches": sorted(exported_batches),
                    "parquet_caches": sorted(exported_parquet),
                    "caterva2_frames": sorted(exported_frames),
                    "cache_policy": self.cache_policy.value,
                    "max_cache_bytes": self.max_cache_bytes,
                    "mutable": effective_mutable,
                    "linked": linked_exports,
                }

                embed_dst = os.path.join(staging_dir, "embed.b2e")
                st = blosc2.Storage(contiguous=True, urlpath=embed_dst, mode="w")
                st.meta = {"b2tree": {"version": 1}, "b2remote_store": {"version": 1}}
                embed = blosc2.SChunk(chunksize=2**13, data=None, storage=st)
                embed.vlmeta["b2remote_manifest"] = exported_manifest
                del embed

                filepaths = []
                for root, _, files in os.walk(staging_dir):
                    for file in files:
                        fp = os.path.join(root, file)
                        if os.path.abspath(fp) != os.path.abspath(embed_dst):
                            filepaths.append(fp)
                filepaths.sort(key=os.path.getsize, reverse=True)

                with tmp_file, zipfile.ZipFile(tmp_file, "w", zipfile.ZIP_STORED) as zf:
                    for fp in filepaths:
                        arcname = os.path.relpath(fp, staging_dir)
                        zf.write(fp, arcname)
                    zf.write(embed_dst, "embed.b2e")

                os.replace(tmp_zip, dest_abs)
                return dest_abs
            finally:
                tmp_file.close()
                if os.path.exists(tmp_zip):
                    with contextlib.suppress(OSError):
                        os.unlink(tmp_zip)
                shutil.rmtree(staging_dir, ignore_errors=True)

    def _export_batch_caches(self, full_path, staging_dir):
        exported = []
        for key, cache in self.batch_caches.items():
            if full_path and not key.startswith(full_path + "/"):
                continue
            if not cache._cache_sizes:
                continue
            folder = Path(staging_dir) / f"{key}.b2b.cache"
            folder.mkdir(parents=True, exist_ok=True)
            for index in cache._cache_sizes:
                (folder / f"{index}.chunk").write_bytes(cache.read_cached_chunk(index))
            exported.append(key)
        return exported

    def _export_linked_stores(self, full_path, staging_dir):
        exports = {}
        for mount, store in self.linked_stores.items():
            if full_path and mount != full_path and not mount.startswith(full_path + "/"):
                continue
            nested_file = os.path.join(staging_dir, f"linked-{len(exports)}.b2z")
            store.save(nested_file, include_cache=True, overwrite=True)
            manifest, offsets = RemoteStore._load_artifact_manifest(nested_file)
            prefix = f"__remote_links__/{hashlib.sha256(mount.encode()).hexdigest()}"
            with zipfile.ZipFile(nested_file) as nested_zip:
                for name in offsets:
                    if name == "embed.b2e":
                        continue
                    destination = os.path.join(staging_dir, prefix, name)
                    os.makedirs(os.path.dirname(destination), exist_ok=True)
                    with nested_zip.open(name) as src, open(destination, "wb") as dst:
                        shutil.copyfileobj(src, dst)
            os.unlink(nested_file)
            exports[mount] = {"manifest": manifest, "prefix": prefix}
        return exports

    def _validate_save_destination(self, destination, overwrite):
        destination = os.fspath(destination)
        if not destination.endswith(".b2z"):
            raise ValueError("destination must have a .b2z extension")
        dest_abs = os.path.abspath(destination)
        if os.path.isdir(dest_abs):
            raise ValueError("destination must name a file, not a directory")
        if os.path.exists(dest_abs) and not overwrite:
            raise FileExistsError(f"'{dest_abs}' already exists. Use overwrite=True to overwrite.")
        dest_dir = os.path.dirname(dest_abs)
        if not os.path.exists(dest_dir):
            raise FileNotFoundError(f"Destination directory '{dest_dir}' does not exist")
        if self.disk is not None:
            live_dir = os.path.abspath(str(self.disk.path))
            cache_root = os.path.abspath(str(self.disk.path.parent))
            if (
                dest_abs in (live_dir, cache_root)
                or dest_abs.startswith(live_dir + os.sep)
                or dest_abs.startswith(cache_root + os.sep)
            ):
                raise ValueError("destination cannot be inside live cache storage")
        if self.artifact_path is not None and dest_abs == os.path.abspath(self.artifact_path):
            raise ValueError("destination cannot be the source artifact")
        return dest_abs, dest_dir

    def _collect_export_nodes(self, group_full, include_cache):
        prefix = (group_full + "/") if group_full else ""
        for path, (kind, _) in self.nodes.items():
            if kind == "ctable" and (path == group_full or not prefix or path.startswith(prefix)):
                self.load_ctable_attrs(path)
        if self.format == "caterva2":
            exported_source = caterva2_source_descriptor(
                blosc2.URLPath(group_full, urlbase=self.caterva2.urlbase)
            )
        else:
            exported_source = {
                "urlpath": self.urlpath,
                "dataset": group_full,
                "kind": self.format,
            }
        if self.local_source:
            exported_source["local"] = True
        fingerprint = storage_options_fingerprint(getattr(self, "storage_options", None))
        if fingerprint:
            exported_source["storage_options"] = fingerprint
        if self.format == "parquet":
            from blosc2.remote_parquet import parquet_identity

            exported_source["options"] = parquet_identity(self.parquet_conversion)
        if prefix:
            exported_nodes = {
                k: (v[0], v[1] if v[0] in {"ctable", "remote_store", "unsupported"} else None)
                for k, v in self.nodes.items()
                if k == group_full or k.startswith(prefix)
            }
            exported_attrs = {k: v for k, v in self.attrs.items() if k == group_full or k.startswith(prefix)}
            exported_listed = {
                k: list(v) for k, v in self.listed.items() if k == group_full or k.startswith(prefix)
            }
            candidate_caches = [k for k in self.caches if k.startswith(prefix)] if include_cache else []
        else:
            exported_nodes = {
                k: (v[0], v[1] if v[0] in {"ctable", "remote_store", "unsupported"} else None)
                for k, v in self.nodes.items()
            }
            exported_attrs = dict(self.attrs)
            exported_listed = {k: list(v) for k, v in self.listed.items()}
            candidate_caches = list(self.caches) if include_cache else []
        return exported_source, exported_nodes, exported_attrs, exported_listed, candidate_caches

    def _copy_leaf_carrier(self, orig_key, proxy, staging_dir):
        leaf_filename = f"{orig_key}.b2nd"
        leaf_dst = os.path.join(staging_dir, leaf_filename)
        os.makedirs(os.path.dirname(leaf_dst), exist_ok=True)
        if self.artifact_offsets is not None:
            with zipfile.ZipFile(self.artifact_path, "r") as zf:
                zf.extract(leaf_filename, staging_dir)
        elif self.disk is not None and not getattr(self, "shared", False):
            src_file = self.disk.payload_path(self.generation, orig_key)
            if src_file.exists():
                shutil.copy2(src_file, leaf_dst)
        elif self.artifact_path is not None and os.path.isdir(self.artifact_path):
            src_file = os.path.join(self.artifact_path, leaf_filename)
            if os.path.exists(src_file):
                shutil.copy2(src_file, leaf_dst)
        else:
            # An in-memory proxy cache is an NDArray, so the leaf must be built the
            # same way a disk leaf is: a matching NDArray carrier, not a bare SChunk.
            # The ``remote-store`` identity and ``proxy-source`` metalayers are what
            # the mutable-reopen path validates when it adopts the extracted leaf.
            meta = {name: proxy._schunk_cache.meta[name] for name in proxy._schunk_cache.meta}
            meta.pop("b2nd", None)
            meta["remote-store"] = {"generation": self.generation, "dataset": orig_key}
            cache = proxy._cache
            if isinstance(cache, blosc2.NDArray):
                leaf = blosc2.empty(
                    cache.shape,
                    cache.dtype,
                    chunks=cache.chunks,
                    blocks=cache.blocks,
                    cparams=cache.cparams,
                    urlpath=leaf_dst,
                    mode="w",
                    meta=meta,
                )
                leaf_schunk = leaf.schunk
            else:
                st = blosc2.Storage(contiguous=True, urlpath=leaf_dst, mode="w")
                st.meta = meta
                leaf = blosc2.SChunk(chunksize=proxy._schunk_cache.chunksize, storage=st)
                leaf_schunk = leaf
            for nchunk in sorted(proxy._cache_sizes):
                chunk = proxy._schunk_cache.get_chunk(nchunk)
                if chunk is not None:
                    leaf_schunk.update_chunk(nchunk, chunk)
            for key, value in proxy._schunk_cache.vlmeta.items():
                leaf_schunk.vlmeta[key] = value
            del leaf


class RemoteStore(RemoteObject):
    """Read-only remote B2Z, Zarr, HDF5, or Caterva2 API hierarchy.

    Also used for local hierarchies opened with ``blosc2.open(..., cache_dir=...)``.

    Discovery and returned array handles share source resources and traffic.
    MEMORY shares one bounded cache across all leaves; NONE retains no payload.
    DISK retains payload and discovery under an exclusively owned cache directory.
    Sources must be immutable until an explicit root refresh.

    ``keys()`` lists immediate children; ``get_info()`` inspects metadata without
    creating an array cache. Paths are relative to this group. Closing a handle
    leaves its previously returned arrays and group handles usable.

    ``hdf5_index`` accepts a native index dictionary or a local/remote JSON path
    for HDF5 sources. Supplying one skips HDF5 discovery.

    ``path`` selects a group within the source. ``dataset`` remains a supported
    alias; when both are supplied they must agree after stripping outer slashes.
    None leaves selection unspecified; an empty string or slash selects the root.
    Selector keywords cannot be combined with a selector embedded in the URL.
    ``allow_table_root=True`` permits a table selection to remain a store handle
    for server integrations that manage one store operation across table reads.
    """

    @classmethod
    def _try_open_artifact(
        cls,
        urlpath,
        dataset,
        storage_options,
        cache_policy,
        max_cache_bytes,
        cache_dir,
        allow_array_root,
        allow_table_root,
    ):
        if not os.path.exists(urlpath):
            return None
        from blosc2.schunk import _meta_from_store

        meta = _meta_from_store(urlpath, 0)
        if meta is None or "b2remote_store" not in meta:
            return None
        kwargs = {
            "dataset": dataset,
            "storage_options": storage_options,
            "cache_policy": None if cache_policy is CACHE_POLICY_DEFAULT else cache_policy,
            "max_cache_bytes": None if max_cache_bytes is CACHE_POLICY_DEFAULT else max_cache_bytes,
            "cache_dir": cache_dir,
            "_allow_array_root": allow_array_root,
            "_as_store": True,
            "allow_table_root": allow_table_root,
        }
        return cls._open_artifact(urlpath, **kwargs)

    @staticmethod
    def _cache_source(urlpath, dataset, source_format, storage_options, parquet_conversion=None):
        base_url, root, kind = parse_container_url(urlpath, dataset)
        local = not urlsplit(base_url).scheme or bool(os.path.splitdrive(base_url)[0])
        if local:
            base_url = os.path.abspath(base_url)
        source = {
            "urlpath": base_url,
            "dataset": (root or "").strip("/"),
            "kind": source_format or kind,
        }
        if local:
            source["local"] = True
        fingerprint = storage_options_fingerprint(storage_options)
        if fingerprint:
            source["storage_options"] = fingerprint
        if source["kind"] == "parquet":
            from blosc2.remote_parquet import parquet_identity

            source["options"] = parquet_identity(parquet_conversion or {})
        return source

    @staticmethod
    def _validate_cache_config(cache_policy, max_cache_bytes, cache_dir):
        if cache_policy is CACHE_POLICY_DEFAULT:
            cache_policy = blosc2.CachePolicy.DISK if cache_dir is not None else blosc2.CachePolicy.MEMORY
        if not isinstance(cache_policy, blosc2.CachePolicy):
            raise TypeError("cache_policy must be a blosc2.CachePolicy instance")
        if (cache_policy is blosc2.CachePolicy.DISK) != (cache_dir is not None):
            raise ValueError("CachePolicy.DISK requires cache_dir; other policies reject it")
        limit = normalize_cache_limit(cache_policy, max_cache_bytes)
        return cache_policy, limit

    @staticmethod
    def _validate_nested_storage_options(value):
        if value is not None and not callable(value) and not isinstance(value, dict):
            raise TypeError("nested_storage_options must be a mapping or callable")

    def __init__(  # noqa: C901
        self,
        urlpath,
        *,
        dataset=None,
        path=None,
        storage_options=None,
        cache_policy=CACHE_POLICY_DEFAULT,
        max_cache_bytes=CACHE_POLICY_DEFAULT,
        cache_dir=None,
        hdf5_index=None,
        _allow_array_root=False,
        allow_table_root=False,
        _filesystem=None,
        _manifest=None,
        _source_validator=None,
        _batch_validator=None,
        _filesystem_resolver=None,
        _manifest_validator=None,
        _max_nodes=None,
        _source_format=None,
        _hdf5_index=None,
        _hdf5_blob=None,
        _traffic=None,
        _transport=None,
        nested_storage_options=None,
        _b2z_blob=None,
        _allow_local_source=False,
        _parquet_conversion=None,
        _root_info=None,
    ):
        dataset = blosc2.core.resolve_dataset_path(dataset, path)
        caterva2_input = isinstance(urlpath, blosc2.URLPath)
        if not isinstance(urlpath, (str, os.PathLike, blosc2.URLPath)):
            raise TypeError("RemoteStore requires a remote URL string or Caterva2 URLPath")
        if caterva2_input:
            caterva2_source_descriptor(urlpath)
            urlpath = _caterva2_bound_urlpath(urlpath)
            if dataset is not None:
                raise ValueError("dataset and path are not supported with a Caterva2 URLPath")
            if storage_options is not None:
                raise ValueError("storage_options is not supported with a Caterva2 URLPath")
        else:
            urlpath = os.fspath(urlpath)
        hdf5_index, _source_format = _resolve_hdf5_options(hdf5_index, _hdf5_index, _source_format)
        artifact = (
            None
            if caterva2_input
            else self._try_open_artifact(
                urlpath,
                dataset,
                storage_options,
                cache_policy,
                max_cache_bytes,
                cache_dir,
                _allow_array_root,
                allow_table_root,
            )
        )
        if artifact is not None:
            try:
                self._attach(artifact._owner, artifact._path)
            finally:
                artifact.close()
            return
        if dataset is not None and not isinstance(dataset, str):
            raise TypeError("dataset must be a string")
        self._validate_nested_storage_options(nested_storage_options)
        cache_policy, limit = self._validate_cache_config(cache_policy, max_cache_bytes, cache_dir)
        if caterva2_input:
            base_url, dataset = urlpath.urlbase, urlpath.path
            _source_format = "caterva2"
        else:
            base_url, dataset, _ = parse_container_url(urlpath, dataset)
            urlpath = base_url
        local_source = bool(
            _allow_local_source
            and (not urlsplit(base_url).scheme or os.path.splitdrive(base_url)[0])
            and os.path.exists(base_url)
        )
        if local_source:
            base_url = os.path.abspath(base_url)
            urlpath = base_url
        elif caterva2_input:
            pass
        elif (
            _source_format != "parquet" and parse_container_url(base_url)[2] != "parquet"
        ) or cache_policy is blosc2.CachePolicy.DISK:
            validate_persistable_url(base_url)
        local_hdf5 = local_source and _source_format == "hdf5"
        disk = None
        source_cache_path = source_cache_marker = None
        manifest = _manifest
        if cache_policy is blosc2.CachePolicy.DISK:
            from blosc2.remote_store_cache import StoreDiskCache

            source = (
                caterva2_source_descriptor(urlpath)
                if caterva2_input
                else self._cache_source(
                    urlpath, dataset, _source_format, storage_options, _parquet_conversion
                )
            )
            identity_source = _caterva2_cache_identity(source, urlpath) if caterva2_input else None
            disk = StoreDiskCache(cache_dir, source, identity_source=identity_source)
        try:
            manifest = disk.load() if disk is not None else manifest
            if disk is not None and source["kind"] == "hdf5" and not local_hdf5:
                from blosc2.hdf5_source import prepare_hdf5_source_cache

                source_cache_path, source_cache_marker, _hdf5_blob, hdf5_index, manifest = (
                    prepare_hdf5_source_cache(
                        base_url,
                        source["dataset"] or None,
                        cache_dir,
                        storage_options,
                        hdf5_index,
                        manifest,
                        _hdf5_blob,
                        explicit=_hdf5_index is None,
                    )
                )
            while True:
                try:
                    owner = RemoteDiscovery(
                        urlpath,
                        storage_options,
                        dataset=dataset,
                        manifest=manifest,
                        persist_metadata=disk is not None,
                        _filesystem=_filesystem,
                        _source_validator=_source_validator,
                        _batch_validator=_batch_validator,
                        _filesystem_resolver=_filesystem_resolver,
                        _manifest_validator=_manifest_validator,
                        _max_nodes=_max_nodes,
                        _source_format=_source_format,
                        _hdf5_index=hdf5_index,
                        _hdf5_blob=_hdf5_blob,
                        _traffic=_traffic,
                        _transport=_transport,
                        _source_cache_dir=cache_dir if disk is not None else None,
                        _b2z_blob=_b2z_blob,
                        _local_source=local_source,
                        _parquet_conversion=_parquet_conversion,
                        _root_info=_root_info,
                    )
                    break
                except (KeyError, TypeError, ValueError):
                    if disk is None or source["kind"] != "parquet" or manifest is None:
                        raise
                    manifest = None
            manifest = owner.restored_manifest
            owner.attach_hdf5_source_cache(source_cache_path, source_cache_marker)
        except BaseException:
            if disk is not None:
                disk.close()
            raise
        owner.disk = disk
        table_root = allow_table_root and owner.nodes[owner.root][0] == "ctable"
        if not owner.is_tree and not (_allow_array_root or table_root):
            kind, diagnostic = owner.nodes[owner.root]
            owner.close()
            if kind == "unsupported":
                raise NotImplementedError(str(diagnostic))
            if kind == "ctable":
                raise ValueError("RemoteStore requires a group; use RemoteCTable for a table")
            raise ValueError("RemoteStore requires a group; use RemoteArray for an array")
        owner.cache_policy = cache_policy
        owner.max_cache_bytes = limit
        owner.cache_coordinator = CacheCoordinator(limit)
        owner.nested_storage_options = nested_storage_options
        try:
            owner.restore_caches(manifest)
            owner.save_manifest()
            owner.publish_source_cache()
            if disk is not None:
                disk.discard_old_generations(owner.generation)
        except BaseException:
            owner.close()
            raise
        self._attach(owner, "")

    @classmethod
    def _from_reference(cls, descriptor, **runtime):
        obj = object.__new__(cls)
        obj._deferred_reference = validate_remote_store_reference(descriptor)
        obj._deferred_runtime = runtime
        obj._deferred_closed = False
        obj._owner = None
        parent = runtime.get("_parent_owner")
        obj._reference_parent = parent
        obj._reference_generation = None if parent is None else parent.generation
        obj._reference_parent_finalizer = None
        if parent is not None:
            parent.acquire()
            obj._reference_parent_finalizer = weakref.finalize(obj, parent.release)
        return obj

    def _ensure_open(self):  # noqa: C901
        if getattr(self, "_deferred_closed", False):
            raise RuntimeError("RemoteStore handle is closed")
        parent = getattr(self, "_reference_parent", None)
        if parent is not None and self._reference_generation != parent.generation:
            raise RuntimeError("RemoteStore handle is stale; look it up again after refresh")
        descriptor = getattr(self, "_deferred_reference", None)
        if descriptor is None:
            return
        runtime = dict(getattr(self, "_deferred_runtime", {}))
        parent = runtime.pop("_parent_owner", None)
        namespace = runtime.pop("_cache_namespace", "")
        mount = runtime.pop("_mount", None)
        artifact = runtime.pop("_artifact", None)
        resolver = runtime.pop("_storage_options_resolver", None)
        if "storage_options" not in runtime:
            if callable(resolver):
                runtime["storage_options"] = resolver(dict(descriptor))
            elif resolver is not None:
                runtime["storage_options"] = resolver.get(descriptor["urlpath"])
            else:
                runtime["storage_options"] = None
        runtime.setdefault("cache_policy", blosc2.CachePolicy(descriptor["cache_policy"]))
        runtime.setdefault("allow_table_root", True)
        if runtime["cache_policy"] is not blosc2.CachePolicy.NONE:
            runtime.setdefault("max_cache_bytes", descriptor["max_cache_bytes"] or CACHE_POLICY_DEFAULT)
        else:
            runtime.pop("max_cache_bytes", None)
        requested_policy = runtime["cache_policy"]
        if artifact is not None and parent is not None:
            prefix = artifact["prefix"].rstrip("/") + "/"
            offsets = {
                name[len(prefix) :]: info
                for name, info in parent.artifact_offsets.items()
                if name.startswith(prefix)
            }
            opened_owner = type(self)._open_immutable_artifact(
                parent.artifact_path,
                artifact["manifest"],
                offsets,
                runtime["storage_options"],
                requested_policy,
                parent.max_cache_bytes,
                None,
                _traffic=parent.traffic,
                _filesystem_resolver=parent.filesystem_resolver,
                _source_validator=parent.source_validator,
                _batch_validator=parent.batch_validator,
                _manifest_validator=parent.manifest_validator,
                _max_nodes=parent.max_nodes,
            )
            opened = object.__new__(type(self))
            opened._attach(opened_owner, "")
        elif (
            requested_policy is blosc2.CachePolicy.DISK and "cache_dir" not in runtime and parent is not None
        ):
            identity = hashlib.sha256(
                f"{namespace}\0{descriptor['kind']}\0{descriptor['urlpath']}\0{descriptor['dataset']}".encode()
            ).hexdigest()
            if getattr(parent, "shared", False):
                opened = type(self).with_sparse_cache(
                    descriptor["urlpath"],
                    parent.disk.parent / "nested" / identity,
                    dataset=descriptor["dataset"] or None,
                    max_cache_bytes=parent.max_cache_bytes,
                    storage_options=runtime["storage_options"],
                    _traffic=parent.traffic,
                    _filesystem=runtime.get("_filesystem"),
                    _filesystem_resolver=parent.filesystem_resolver,
                    _source_validator=parent.source_validator,
                    _batch_validator=parent.batch_validator,
                    _manifest_validator=parent.manifest_validator,
                    _max_nodes=parent.max_nodes,
                )
            elif parent.disk is not None:
                runtime["cache_dir"] = parent.disk.path / "nested" / identity
                opened = type(self)(
                    descriptor["urlpath"],
                    dataset=descriptor["dataset"] or None,
                    _source_format=descriptor["kind"],
                    _traffic=parent.traffic,
                    **runtime,
                )
            else:
                runtime["cache_policy"] = blosc2.CachePolicy.MEMORY
                opened = type(self)(
                    descriptor["urlpath"],
                    dataset=descriptor["dataset"] or None,
                    _source_format=descriptor["kind"],
                    _traffic=parent.traffic,
                    **runtime,
                )
        else:
            opened = type(self)(
                descriptor["urlpath"],
                dataset=descriptor["dataset"] or None,
                _source_format=descriptor["kind"],
                _traffic=None if parent is None else parent.traffic,
                **runtime,
            )
        owner, path = opened._owner, opened._path
        if parent is not None:
            owner.cache_policy = requested_policy
            owner.max_cache_bytes = parent.max_cache_bytes
            owner.cache_coordinator = parent.cache_coordinator
            owner.cache_namespace = namespace
            for key, cache in (*owner.caches.items(), *owner.batch_caches.items()):
                cache._cache_coordinator = parent.cache_coordinator
                cache._cache_key = f"{namespace}:{key}"
                parent.cache_coordinator.register(cache)
            owner.nested_storage_options = parent.nested_storage_options
            owner.filesystem_resolver = parent.filesystem_resolver
            owner.batch_validator = parent.batch_validator
            if mount is not None and mount not in parent.linked_stores:
                anchor = object.__new__(type(self))
                anchor._reference_parent = None
                anchor._reference_parent_finalizer = None
                anchor._deferred_reference = None
                anchor._deferred_closed = False
                anchor._attach(owner, path)
                parent.linked_stores[mount] = anchor
        self._attach(owner, path)
        opened.close()
        self._deferred_reference = None

    def _attach(self, owner, path):
        owner.acquire()
        self._owner = owner
        self._path = path
        self._generation = owner.generation
        self._finalizer = weakref.finalize(self, owner.release)

    @classmethod
    def with_sparse_cache(  # noqa: C901
        cls,
        urlpath,
        runtime_cache_path,
        *,
        dataset=None,
        path=None,
        manifest=None,
        max_cache_bytes=CACHE_POLICY_DEFAULT,
        carrier=None,
        storage_options=None,
        _filesystem=None,
        _source_validator=None,
        _batch_validator=None,
        _filesystem_resolver=None,
        _manifest_validator=None,
        _max_nodes=None,
        _traffic=None,
        _transport=None,
        _source_format=None,
        _hdf5_index=None,
        _parquet_conversion=None,
    ):
        """Attach an immutable remote hierarchy to a cache shared across processes.

        All users of this private cache must use this constructor. Operations
        serialize per store, reload discovery, and enforce one aggregate payload
        allowance. The caller authorizes the supplied filesystem and manifest;
        no credentials or filesystem objects are persisted. Portable artifacts
        are exported with ``save`` rather than opened as mutable runtime storage.
        ``path`` and ``dataset`` select the group as in the ordinary constructor.
        The aggregate compressed-payload budget defaults to 256 MiB; pass
        ``max_cache_bytes=None`` for unlimited retention. For ordinary shared
        caching, prefer ``blosc2.open(url, cache_dir=..., shared_cache=True)``.
        """
        from blosc2.remote_store_cache import SharedStoreCache, SharedStoreOperation

        dataset = blosc2.core.resolve_dataset_path(dataset, path)
        limit = normalize_cache_limit(blosc2.CachePolicy.DISK, max_cache_bytes)
        caterva2_input = isinstance(urlpath, blosc2.URLPath)
        if caterva2_input:
            urlpath = _caterva2_bound_urlpath(urlpath)
            if dataset is not None:
                raise ValueError("dataset is not supported with a Caterva2 URLPath")
            if storage_options is not None:
                raise ValueError("storage_options is not supported with a Caterva2 URLPath")
            source = caterva2_source_descriptor(urlpath)
            base, root, kind = urlpath, urlpath.path, "caterva2"
        else:
            base, root, kind = parse_container_url(os.fspath(urlpath), dataset)
        if _source_format is not None:
            kind = _source_format
        local_parquet = kind == "parquet" and (
            not urlsplit(base).scheme or bool(os.path.splitdrive(base)[0])
        )
        if local_parquet:
            base = os.path.abspath(base)
        elif not caterva2_input:
            validate_persistable_url(base)
        if not caterva2_input:
            source = {"urlpath": base, "dataset": (root or "").strip("/"), "kind": kind}
        if local_parquet:
            source["local"] = True
        fingerprint = storage_options_fingerprint(storage_options)
        if fingerprint:
            source["storage_options"] = fingerprint
        if kind == "parquet":
            from blosc2.remote_parquet import parquet_identity

            source["options"] = parquet_identity(_parquet_conversion or {})
        identity_source = _caterva2_cache_identity(source, urlpath) if caterva2_input else None
        disk = SharedStoreCache(runtime_cache_path, source, identity_source=identity_source)
        with disk.guard():
            current = disk.load()
            seed_manifest = None
            if current is None and carrier is not None:
                seed_manifest, seed_offsets = cls._load_artifact_manifest(os.fspath(carrier))
                if seed_manifest["source"] != source:
                    raise ValueError("RemoteStore seed source mismatch")
                current = dict(
                    seed_manifest, caches=[], batch_caches=[], linked={}, generation=uuid.uuid4().hex
                )
            if current is None and manifest is not None:
                cls._validate_artifact_manifest(manifest)
                if manifest["source"] != source:
                    raise ValueError("RemoteStore manifest source mismatch")
                current = dict(manifest, caches=[], batch_caches=[], linked={}, generation=uuid.uuid4().hex)
            owner = RemoteDiscovery(
                base,
                storage_options,
                dataset=root,
                manifest=current,
                persist_metadata=True,
                _filesystem=_filesystem,
                _source_validator=_source_validator,
                _batch_validator=_batch_validator,
                _filesystem_resolver=_filesystem_resolver,
                _manifest_validator=_manifest_validator,
                _max_nodes=_max_nodes,
                _traffic=_traffic,
                _transport=_transport,
                _source_format=kind,
                _hdf5_index=_hdf5_index,
                _parquet_conversion=_parquet_conversion,
                _local_source=local_parquet,
            )
            owner.disk = disk
            owner.shared = True
            owner.cache_policy = blosc2.CachePolicy.DISK
            owner.max_cache_bytes = limit
            owner.cache_coordinator = CacheCoordinator(limit)
            try:
                if seed_manifest is not None and kind == "parquet":
                    names = set(seed_manifest.get("parquet_caches", []))
                    target = disk.path / f"{owner.generation}.b2d"
                    if os.path.isdir(carrier):
                        for name in names:
                            shutil.copytree(
                                Path(carrier) / "parquet-groups" / name, target / "parquet-groups" / name
                            )
                    else:
                        with zipfile.ZipFile(carrier) as archive:
                            for info in archive.infolist():
                                parts = PurePosixPath(info.filename).parts
                                if len(parts) >= 3 and parts[0] == "parquet-groups" and parts[1] in names:
                                    archive.extract(info, target)
                if seed_manifest is not None and kind == "caterva2":
                    target = disk.path / f"{owner.generation}.b2d" / "_caterva2_rows"
                    for key in seed_manifest.get("caterva2_frames", []):
                        member = f"_caterva2_rows/{key}.cframe"
                        if os.path.isdir(carrier):
                            payload = (Path(carrier) / member).read_bytes()
                        else:
                            with zipfile.ZipFile(carrier) as archive:
                                payload = archive.read(member)
                        target.mkdir(parents=True, exist_ok=True)
                        (target / f"{key}.cframe").write_bytes(payload)
                owner.restore_caches(current)
                if seed_manifest is not None:
                    for key in seed_manifest["caches"]:
                        relative = key[len(owner.root) + 1 :] if owner.root else key
                        try:
                            src = owner.open_source(relative)
                        except KeyError as exc:
                            table = next(
                                (
                                    path
                                    for path, (kind, _) in owner.nodes.items()
                                    if kind == "ctable" and key.startswith(f"{path}/" if path else "")
                                ),
                                None,
                            )
                            if table is None:
                                raise ValueError("Invalid cached RemoteStore seed leaf") from exc
                            leaf = key[len(table) + 1 :] if table else key
                            src = owner.open_ctable_array(table, leaf)
                        name = key + ".b2nd"
                        seed = blosc2.blosc2_ext.open(
                            os.fspath(carrier),
                            "r",
                            seed_offsets[name]["offset"],
                        )
                        seed = blosc2.ndarray_from_cframe(seed.to_cframe(), copy=True)
                        descriptor = {
                            "kind": owner.format,
                            "version": 1,
                            "urlpath": src.urlpath,
                            "assume_immutable": True,
                        }
                        if owner.format in {"b2z", "hdf5"}:
                            descriptor["dataset"] = key
                        seed.schunk.vlmeta["b2o"] = {"kind": "remote_array", "source": descriptor}
                        owner.get_cache(src, seed=seed)
                    for key in seed_manifest.get("batch_caches", []):
                        prefix = f"{key}.b2b.cache/"
                        folder = disk.batch_payload_path(owner.generation, key)
                        folder.mkdir(parents=True, exist_ok=True)
                        members = [
                            (name[len(prefix) :], info)
                            for name, info in seed_offsets.items()
                            if name.startswith(prefix)
                        ]
                        if not members:
                            raise ValueError("Missing cached batch members in RemoteStore seed")
                        with open(os.fspath(carrier), "rb") as artifact:
                            for name, info in members:
                                if not name.endswith(".chunk") or not name[:-6].isdigit():
                                    raise ValueError("Invalid cached batch member in RemoteStore seed")
                                artifact.seek(info["offset"])
                                payload = artifact.read(info["length"])
                                if len(payload) != info["length"]:
                                    raise ValueError("Truncated cached batch member in RemoteStore seed")
                                (folder / name).write_bytes(payload)
                        owner.open_ctable_batch(key)
                    for mount, entry in seed_manifest.get("linked", {}).items():
                        descriptor = owner.nodes[mount][1]
                        namespace = f"{owner.generation}:{mount}"
                        identity = hashlib.sha256(
                            f"{namespace}\0{descriptor['kind']}\0{descriptor['urlpath']}\0{descriptor['dataset']}".encode()
                        ).hexdigest()
                        nested_dir = disk.parent / "nested" / identity
                        with tempfile.TemporaryDirectory(dir=disk.parent) as temporary:
                            nested_file = Path(temporary) / "linked.b2z"
                            st = blosc2.Storage(contiguous=True)
                            st.meta = {"b2tree": {"version": 1}, "b2remote_store": {"version": 1}}
                            embed = blosc2.SChunk(chunksize=8192, data=None, storage=st)
                            embed.vlmeta["b2remote_manifest"] = entry["manifest"]
                            prefix = entry["prefix"].rstrip("/") + "/"
                            with (
                                zipfile.ZipFile(os.fspath(carrier)) as original,
                                zipfile.ZipFile(nested_file, "w", zipfile.ZIP_STORED) as nested,
                            ):
                                nested.writestr("embed.b2e", embed.to_cframe())
                                for name in seed_offsets:
                                    if name.startswith(prefix):
                                        with (
                                            original.open(name) as source_file,
                                            nested.open(name[len(prefix) :], "w") as target_file,
                                        ):
                                            shutil.copyfileobj(source_file, target_file)
                            with cls.with_sparse_cache(
                                descriptor["urlpath"],
                                nested_dir,
                                dataset=descriptor["dataset"] or None,
                                max_cache_bytes=limit,
                                carrier=nested_file,
                                storage_options=storage_options,
                                _filesystem=(
                                    _filesystem_resolver(descriptor["urlpath"])
                                    if _filesystem_resolver is not None
                                    else None
                                ),
                                _source_validator=_source_validator,
                                _batch_validator=_batch_validator,
                                _filesystem_resolver=_filesystem_resolver,
                                _manifest_validator=_manifest_validator,
                                _max_nodes=_max_nodes,
                                _traffic=_traffic,
                            ):
                                pass
                    owner.cache_coordinator.enforce()
                owner.save_manifest()
                obj = object.__new__(cls)
                obj._attach(owner, "")
                owner.lock = SharedStoreOperation(owner)
                return obj
            except BaseException:
                owner.close()
                raise

    @staticmethod
    def trim_sparse_cache(runtime_cache_path, source, target_bytes, *, max_chunks=64):  # noqa: C901
        """Trim shared leaf payload without opening or contacting the source."""
        from blosc2.remote_store_cache import SharedStoreCache, validate_generation

        for value in (target_bytes, max_chunks):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("Cache trim limits must be non-negative integers")
        if not os.path.isdir(runtime_cache_path):
            return (), 0
        disk = SharedStoreCache(runtime_cache_path, source)
        with disk.guard():
            manifest = disk.load()
            if manifest is None:
                return (), 0
            leaves = []
            for key in manifest["caches"]:
                path = disk.payload_path(manifest["generation"], key)
                evicted, size = blosc2.RemoteArray.trim_sparse_cache(path, 1 << 63, max_chunks=0)
                leaves.append((key, path, size))
            batches = []
            for key in manifest.get("batch_caches", []):
                folder = disk.batch_payload_path(manifest["generation"], key)
                batches.extend(
                    (key, file, file.stat().st_size)
                    for file in folder.glob("*.chunk")
                    if file.stem.isdigit()
                )
            groups = []
            if manifest["source"]["kind"] == "parquet":
                from blosc2.remote_parquet import valid_group_name

                folder = disk.path / f"{manifest['generation']}.b2d" / "parquet-groups"
                for name in manifest.get("parquet_caches", []):
                    if not valid_group_name(name):
                        raise ValueError("Invalid cached Parquet group name")
                    path = folder / name
                    if path.is_dir() and not path.is_symlink():
                        groups.append(
                            (
                                name,
                                path,
                                sum(file.stat().st_size for file in path.rglob("*") if file.is_file()),
                            )
                        )
            nested = []
            nested_root = disk.parent / "nested"
            if nested_root.is_dir() and not nested_root.is_symlink():
                for parent in nested_root.iterdir():
                    if not parent.is_dir() or parent.is_symlink():
                        continue
                    for child in parent.iterdir():
                        if not child.is_dir() or child.is_symlink():
                            continue
                        active = child / "active_generation.json"
                        if not active.exists():
                            continue
                        generation = json.loads(active.read_text())["generation"]
                        validate_generation(generation)
                        embed = blosc2.blosc2_ext.open(
                            os.fspath(child / f"{generation}.b2d" / "embed.b2e"), "r", 0
                        )
                        source = embed.vlmeta["b2remote_manifest"]["source"]
                        del embed
                        _, size = RemoteStore.trim_sparse_cache(parent, source, 1 << 63, max_chunks=0)
                        nested.append((parent, source, size))
            total = (
                sum(size for _, _, size in leaves)
                + sum(size for _, _, size in batches)
                + sum(size for _, _, size in groups)
                + sum(size for _, _, size in nested)
            )
            removed = []
            # ponytail: leaf-order eviction; persist global recency if workloads need exact LRU.
            for key, path, size in leaves:
                if total <= target_bytes or len(removed) >= max_chunks:
                    break
                evicted, remaining = blosc2.RemoteArray.trim_sparse_cache(
                    path,
                    max(0, size - (total - target_bytes)),
                    max_chunks=max_chunks - len(removed),
                )
                removed.extend((key, chunk) for chunk in evicted)
                total += remaining - size
            for key, file, size in batches:
                if total <= target_bytes or len(removed) >= max_chunks:
                    break
                file.unlink()
                removed.append((key, int(file.stem)))
                total -= size
            for name, path, size in groups:
                if total <= target_bytes or len(removed) >= max_chunks:
                    break
                shutil.rmtree(path)
                removed.append(("parquet", name))
                total -= size
            for parent, source, size in nested:
                if total <= target_bytes or len(removed) >= max_chunks:
                    break
                evicted, remaining = RemoteStore.trim_sparse_cache(
                    parent,
                    source,
                    max(0, size - (total - target_bytes)),
                    max_chunks=max_chunks - len(removed),
                )
                removed.extend((f"linked:{parent.name}:{key}", chunk) for key, chunk in evicted)
                total += remaining - size
            if manifest["source"]["kind"] == "parquet" and any(key == "parquet" for key, _ in removed):
                manifest["parquet_caches"] = [
                    name for name in manifest.get("parquet_caches", []) if (folder / name).is_dir()
                ]
                disk.publish(manifest)
            return tuple(removed), total

    def read_cached(self, path, item=(), *, nchunk=None):
        """Return ``(hit, result)`` atomically without fetching missing payload."""
        self._ensure_open()
        with self._owner.lock:
            linked = self._linked_path(path)
            if linked is not None:
                mount, suffix, descriptor = linked
                with self._linked_store(mount, descriptor) as store:
                    return store.read_cached(suffix, item, nchunk=nchunk)
            _, full = self._resolve(path)
            if full not in self._owner.caches:
                return False, None
            with self[path] as array:
                return array.read_cached(item, nchunk=nchunk)

    def read_cached_table(self, operation):
        """Run a table operation from retained payload, returning ``(hit, value)``."""
        self._ensure_open()
        with self._owner.lock:
            if self._owner.cache_policy is blosc2.CachePolicy.NONE:
                return False, None
            coordinator = self._owner.cache_coordinator
            previous = coordinator.cached_only
            coordinator.cached_only = True
            try:
                return True, operation(self)
            except CacheMiss:
                return False, None
            finally:
                coordinator.cached_only = previous

    def _resolve(self, path):
        self._ensure_open()
        if not self._finalizer.alive:
            raise RuntimeError("RemoteStore handle is closed")
        if self._generation != self._owner.generation:
            raise RuntimeError("RemoteStore handle is stale; look it up again after refresh")
        if not isinstance(path, str):
            raise TypeError("RemoteStore paths must be strings")
        relative = path.strip("/")
        self._owner._validate(relative)
        joined = "/".join(part for part in (self._path, relative) if part)
        return joined, self._owner.resolve(joined)

    def _linked_path(self, path):
        if not isinstance(path, str):
            raise TypeError("RemoteStore paths must be strings")
        relative = path.strip("/")
        self._owner._validate(relative)
        joined = "/".join(part for part in (self._path, relative) if part)
        parts = joined.split("/") if joined else []
        for end in range(len(parts), 0, -1):
            mount = "/".join(parts[:end])
            node = self._owner.nodes.get(mount)
            if node is not None and node[0] == "remote_store":
                return mount, "/".join(parts[end:]), node[1]
        return None

    def _linked_store(self, mount, descriptor, **overrides):
        existing = self._owner.linked_stores.get(mount)
        if existing is not None:
            store = object.__new__(type(self))
            store._reference_parent = self._owner
            store._reference_generation = self._owner.generation
            self._owner.acquire()
            store._reference_parent_finalizer = weakref.finalize(store, self._owner.release)
            store._deferred_reference = None
            store._deferred_closed = False
            store._attach(existing._owner, existing._path)
            return store
        resolver = self._owner.nested_storage_options
        runtime = {
            "_storage_options_resolver": resolver,
            "cache_policy": self._owner.cache_policy,
            "_parent_owner": self._owner,
            "_cache_namespace": f"{self._owner.generation}:{mount}",
            "_mount": mount,
            "_filesystem_resolver": self._owner.filesystem_resolver,
            "_source_validator": self._owner.source_validator,
            "_batch_validator": self._owner.batch_validator,
            "_manifest_validator": self._owner.manifest_validator,
            "_max_nodes": self._owner.max_nodes,
        }
        if self._owner.filesystem_resolver is not None:
            runtime["_filesystem"] = self._owner.filesystem_resolver(descriptor["urlpath"])
        if self._owner.cache_policy is not blosc2.CachePolicy.NONE:
            runtime["max_cache_bytes"] = self._owner.max_cache_bytes
        runtime.update(overrides)
        artifact = self._owner.linked_artifacts.get(mount)
        if artifact is not None:
            runtime["_artifact"] = artifact
        return type(self)._from_reference(descriptor, **runtime)

    def keys(self):
        """Return sorted immediate child names, using only discovery metadata."""
        self._ensure_open()
        with self._owner.lock:
            path, _ = self._resolve("")
            result = [key.rsplit("/", 1)[-1] for key in self._owner.list_children(path)]
            self._owner.save_manifest()
            return result

    def __iter__(self):
        return iter(self.keys())

    def __getitem__(self, path):
        self._ensure_open()
        with self._owner.lock:
            linked = self._linked_path(path)
            if linked is not None:
                _, suffix, descriptor = linked
                store = self._linked_store(linked[0], descriptor)
                return store if not suffix else store[suffix]
            relative, full = self._resolve(path)
            self._owner.save_manifest()
            kind, value = self._owner.nodes[full]
            if kind == "group":
                group = object.__new__(type(self))
                group._attach(self._owner, relative)
                return group
            if kind == "ctable":
                return blosc2.RemoteCTable._from_owner(self._owner, full)
            if kind == "file":
                return blosc2.RemoteFile._from_owner(self._owner, full)
            if kind == "unsupported":
                raise NotImplementedError(f"{path!r}: {value}")
            self._owner.open_source(relative)
            return self._owner.remote_array(full)

    def get_info(self, path=""):
        """Return node kind, known attributes and unsupported-node diagnostics."""
        self._ensure_open()
        with self._owner.lock:
            linked = self._linked_path(path)
            if linked is not None:
                mount, suffix, descriptor = linked
                if not suffix:
                    return RemoteNode(path.strip("/"), "remote_store", None, None)
                with self._linked_store(mount, descriptor) as store:
                    info = store.get_info(suffix)
                    return RemoteNode(path.strip("/"), info.kind, info.attrs, info.diagnostic)
            _, full = self._resolve(path)
            kind, value = self._owner.nodes[full]
            attrs = self._owner.attrs.get(full, {} if kind == "group" else None)
            diagnostic = str(value) if kind == "unsupported" else self._owner.notice
            return RemoteNode(
                path.strip("/"),
                kind,
                None if attrs is None else RemoteMetadataMapping(attrs),
                diagnostic,
                RemoteMetadataMapping(self._owner.metadata.get("catalog_attrs", {}).get(full, {})),
            )

    def kind(self, path=""):
        """Return the discovered node kind."""
        return self.get_info(path).kind

    @property
    def info(self) -> InfoReporter:
        """Summary and hierarchy, discovering groups without opening leaf readers.

        Zarr discovery may issue metadata or listing requests. Linked remote
        stores are listed without following their references.
        """
        self._resolve("")
        return InfoReporter(self)

    @property
    def info_items(self) -> list[tuple[str, object]]:
        """The fields shown by :attr:`info`."""
        self._ensure_open()
        with self._owner.lock:
            _, root = self._resolve("")
            entries = {}
            unavailable = []
            pending = [""]
            listing_errors = (OSError, KeyError, ValueError)
            if self._owner.format == "caterva2":
                listing_errors += (blosc2.c2array._httpx().HTTPError,)
            while pending:
                requested = pending.pop()
                try:
                    path, _ = self._resolve(requested)
                    children = self._owner.list_children(path)
                except listing_errors as exc:
                    unavailable.append(f"/{requested}: {exc}")
                    continue
                for child in children:
                    relative = child[len(root) + 1 :] if root else child
                    owner_path = child[len(self._owner.root) + 1 :] if self._owner.root else child
                    try:
                        kind = self._owner.nodes[self._owner.resolve(owner_path)][0]
                    except listing_errors as exc:
                        unavailable.append(f"/{relative}: {exc}")
                        entries[relative] = " [unavailable]"
                        continue
                    entries[relative] = f" [{kind}]"
                    if kind == "group":
                        pending.append(relative)
            self._owner.save_manifest()
            items = [
                ("type", type(self).__name__),
                ("source", self.source),
                ("cache_policy", self.cache_policy.name),
                ("cache_bytes", format_nbytes_info(self.cache_bytes)),
                ("entries", f"{len(entries)} known (listing incomplete)" if unavailable else len(entries)),
                ("contents", format_store_tree(entries, "/" + root)),
            ]
            if unavailable:
                items.append(("listing", "\n".join(unavailable)))
            return items

    @property
    def attrs(self):
        """Read-only group attributes, or None when discovery cannot decode them."""
        return self.get_info().attrs

    @property
    def source(self):
        """Credential-free source descriptor, including this group's full path."""
        descriptor = getattr(self, "_deferred_reference", None)
        if descriptor is not None:
            return {
                key: descriptor[key] for key in ("kind", "version", "urlpath", "dataset", "assume_immutable")
            }
        with self._owner.lock:
            _, full = self._resolve("")
            if self._owner.format == "caterva2":
                return caterva2_source_descriptor(blosc2.URLPath(full, urlbase=self._owner.caterva2.urlbase))
            return {
                "kind": self._owner.format,
                "version": 1,
                "urlpath": public_source_url(self._owner.urlpath),
                "dataset": full,
                "assume_immutable": True,
            }

    @property
    def traffic(self):
        """Shared source counter, including discovery; aliases expose the same counter.

        Source reads are counted, not TCP connections or all HTTP requests.
        HEAD requests and failed Zarr probes are outside this counter.
        """
        self._resolve("")
        return self._owner.traffic

    @property
    def cache_policy(self):
        self._resolve("")
        return self._owner.cache_policy

    @property
    def max_cache_bytes(self):
        self._resolve("")
        return self._owner.max_cache_bytes

    @property
    def cache_bytes(self):
        """Retained payload bytes; NONE retains no payload between reads."""
        self._ensure_open()
        with self._owner.lock:
            self._resolve("")
            return self._owner.cache_coordinator.cache_bytes

    @property
    def metadata_bytes(self):
        """Encoded discovery manifest size, separate from retained payload."""
        self._ensure_open()
        with self._owner.lock:
            self._resolve("")
            self._owner.save_manifest()
            return self._owner.metadata_bytes

    @property
    def mutable(self) -> bool:
        """The export default mutability for future exports."""
        self._resolve("")
        return self._owner.mutable

    @mutable.setter
    def mutable(self, value: bool) -> None:
        self._resolve("")
        if not isinstance(value, bool):
            raise TypeError("mutable must be a boolean")
        self._owner.mutable = value

    @property
    def is_cache_mutable(self) -> bool:
        """Whether the currently opened cache is writable."""
        self._resolve("")
        return getattr(self._owner, "is_mutable", True)

    def refresh(self):
        """Rebuild root discovery atomically; existing child handles become stale."""
        self._ensure_open()
        with self._owner.lock:
            self._resolve("")
            if not getattr(self._owner, "is_mutable", True):
                raise ValueError(
                    "Cannot refresh an immutable RemoteStore artifact; use a new live session or a writable artifact"
                )
            if self._path:
                raise ValueError("refresh must be called on the root store handle")
            owner = self._owner
            replacement = owner.prepare_refresh(
                "ctable" if owner.nodes[owner.root][0] == "ctable" else "group"
            )
            try:
                replacement.restoring = False
                replacement.save_manifest()
                replacement.publish_source_cache(refresh=True)
                if replacement.disk is not None:
                    replacement.disk.discard_old_generations(replacement.generation)
            except BaseException:
                replacement.disk = None
                replacement.close()
                raise
            # Keep the owner and lifetime lock stable for dependent finalizers.
            users, lock = owner._users, owner.lock
            replacement._cleanup_dir = owner._cleanup_dir
            replacement.artifact_path = owner.artifact_path
            owner._close_resources()
            owner.__dict__.update(replacement.__dict__)
            owner._users, owner.lock = users, lock
            owner.cache_coordinator = CacheCoordinator(owner.max_cache_bytes)
            self._generation = owner.generation

    def close(self):
        """Release this handle; the last dependent handle closes shared resources."""
        if getattr(self, "_deferred_reference", None) is not None:
            self._deferred_closed = True
            finalizer = getattr(self, "_reference_parent_finalizer", None)
            if finalizer is not None:
                finalizer()
            return
        with self._owner.lock:
            self._finalizer()
        finalizer = getattr(self, "_reference_parent_finalizer", None)
        if finalizer is not None:
            finalizer()

    def _check_open(self):
        if getattr(self, "_deferred_reference", None) is not None:
            if self._deferred_closed:
                raise RuntimeError("RemoteStore handle is closed")
            return
        self._resolve("")

    def save(
        self,
        destination: str | os.PathLike,
        *,
        include_cache: bool = True,
        mutable: bool | None = None,
        overwrite: bool = False,
    ) -> str:
        """Export the current store or subtree to a portable .b2z reference archive."""
        self._ensure_open()
        if self._owner.metadata.get("caterva2_files"):
            raise NotImplementedError(
                "Caterva2 hierarchy export with ordinary files is unsupported; download files individually"
            )
        with self._owner.lock:
            _, full = self._resolve("")
            return self._owner.save_selection(
                full, destination, include_cache=include_cache, mutable=mutable, overwrite=overwrite
            )

    def materialize(self, destination, *, overwrite=False):
        """Write this hierarchy and reachable store references as one local TreeStore."""
        from blosc2.store_materialize import materialize_store

        self._ensure_open()
        return materialize_store(self, destination, overwrite=overwrite)

    @classmethod
    def _load_artifact_manifest(cls, urlpath):
        if os.path.isdir(urlpath):
            for directory, dirs, files in os.walk(urlpath):
                if any(os.path.islink(os.path.join(directory, name)) for name in dirs + files):
                    raise ValueError("RemoteStore artifacts cannot contain symbolic links")
            embed_path = os.path.join(urlpath, "embed.b2e")
            if not os.path.exists(embed_path):
                raise ValueError("Invalid RemoteStore artifact: missing embed.b2e")
            embed = blosc2.blosc2_ext.open(embed_path, "r", 0)
            manifest = embed.vlmeta.get("b2remote_manifest")
            del embed
            artifact_offsets = None
        else:
            artifact_offsets = get_zip_offsets(urlpath)
            if "embed.b2e" not in artifact_offsets:
                raise ValueError("Invalid RemoteStore artifact: missing embed.b2e")
            compressed = [name for name, info in artifact_offsets.items() if not info["stored"]]
            if compressed:
                raise ValueError(
                    "Invalid RemoteStore artifact: ZIP members must be ZIP_STORED, "
                    f"found compressed {sorted(compressed)}"
                )
            embed_offset = artifact_offsets["embed.b2e"]["offset"]
            embed = blosc2.blosc2_ext.open(urlpath, "r", embed_offset)
            manifest = embed.vlmeta.get("b2remote_manifest")
            del embed

        if not isinstance(manifest, dict) or manifest.get("version") != 1 or "source" not in manifest:
            raise ValueError("Invalid RemoteStore manifest in artifact")
        if not isinstance(manifest.get("mutable", False), bool):
            raise ValueError("Invalid RemoteStore manifest mutable flag")
        source = manifest["source"]
        if not isinstance(source, dict):
            raise ValueError("Invalid RemoteStore manifest source descriptor")
        if source.get("kind") == "caterva2":
            _caterva2_urlpath(source)
        else:
            if not isinstance(source.get("urlpath"), str):
                raise ValueError("Invalid RemoteStore manifest source descriptor")
            if not (
                (source.get("kind") == "parquet" or os.path.isdir(urlpath))
                and source.get("local")
                and os.path.isfile(source["urlpath"])
            ):
                validate_persistable_url(source["urlpath"])
        cls._validate_artifact_manifest(manifest)
        return manifest, artifact_offsets

    @staticmethod
    def _validate_artifact_manifest(manifest, _depth=0):  # noqa: C901
        from blosc2.remote_store_cache import validate_generation

        if _depth > 16:
            raise ValueError("RemoteStore reference nesting exceeds the limit")
        validate_generation(manifest.get("generation"))
        source = manifest["source"]
        root = source.get("path", "") if source.get("kind") == "caterva2" else source.get("dataset", "")
        RemoteDiscovery._validate(root)
        if source.get("kind") not in {"b2z", "hdf5", "zarr", "parquet", "caterva2"}:
            raise ValueError("Invalid RemoteStore source kind")
        if source.get("kind") == "caterva2":
            _caterva2_urlpath(source)
        for field in ("nodes", "attrs", "listed", "metadata"):
            if not isinstance(manifest.get(field), dict):
                raise ValueError(f"Invalid RemoteStore manifest {field}")
        nodes = manifest["nodes"]
        if source.get("kind") == "parquet":
            from blosc2.remote_parquet import validate_parquet_metadata

            required = {"urlpath", "dataset", "kind", "options"}
            if (
                not required <= set(source) <= required | {"local", "storage_options"}
                or not isinstance(source["options"], str)
                or len(source["options"]) != 64
                or any(char not in "0123456789abcdef" for char in source["options"])
                or ("local" in source and source["local"] is not True)
            ):
                raise ValueError("Invalid Parquet source descriptor")
            if root or set(nodes) != {""} or nodes[""][0] != "ctable":
                raise ValueError("Parquet RemoteStore requires one root CTable")
            validate_parquet_metadata(manifest["metadata"])
        for path, entry in nodes.items():
            RemoteDiscovery._validate(path)
            if (
                not isinstance(entry, (list, tuple))
                or len(entry) != 2
                or entry[0] not in {"group", "ndarray", "ctable", "remote_store", "unsupported"}
            ):
                raise ValueError("Invalid RemoteStore node")
            if entry[0] == "ctable":
                metadata = entry[1]
                if (
                    source.get("kind") not in {"b2z", "hdf5", "parquet", "caterva2"}
                    or not isinstance(metadata, dict)
                    or metadata.get("kind") not in {"ctable", b"ctable"}
                    or (
                        source.get("kind") != "parquet"
                        and not isinstance(metadata.get("schema"), (str, bytes))
                    )
                    or (
                        source.get("kind") == "hdf5"
                        and (
                            not isinstance(metadata.get("shape"), (list, tuple))
                            or len(metadata["shape"]) != 1
                            or not isinstance(metadata.get("dtype"), dict)
                        )
                    )
                ):
                    raise ValueError("Invalid RemoteStore CTable node")
            if entry[0] == "remote_store":
                validate_remote_store_reference(entry[1])
        if root not in nodes:
            raise ValueError("Missing RemoteStore root")
        if any(path not in nodes for field in ("attrs", "listed") for path in manifest[field]):
            raise ValueError("Invalid RemoteStore metadata path")
        for parent, children in manifest["listed"].items():
            if not isinstance(children, list) or any(
                not isinstance(child, str) or child not in nodes or child.rpartition("/")[0] != parent
                for child in children
            ):
                raise ValueError("Invalid RemoteStore child list")
        caches = manifest.get("caches")
        if not isinstance(caches, list):
            raise ValueError("Invalid RemoteStore caches")
        for path in caches:
            RemoteDiscovery._validate(path)
            if path.endswith(".source") and path not in nodes:
                continue
            if (
                path not in nodes
                or (
                    nodes[path][0] != "ndarray"
                    and not (source.get("kind") == "hdf5" and nodes[path][0] == "ctable")
                )
                or (source.get("kind") != "hdf5" and root and not path.startswith(root + "/"))
            ):
                raise ValueError("Invalid cached RemoteStore leaf")
        batches = manifest.get("batch_caches", [])
        if not isinstance(batches, list):
            raise ValueError("Invalid RemoteStore batch caches")
        for path in batches:
            RemoteDiscovery._validate(path)
            if (
                source.get("kind") != "b2z"
                or (root and not path.startswith(root + "/"))
                or not any(
                    kind == "ctable" and (not table or path.startswith(table + "/"))
                    for table, (kind, _) in nodes.items()
                )
            ):
                raise ValueError("Invalid cached RemoteStore batch")
        parquet_caches = manifest.get("parquet_caches", [])
        if not isinstance(parquet_caches, list) or (parquet_caches and source.get("kind") != "parquet"):
            raise ValueError("Invalid cached Parquet groups")
        from blosc2.remote_parquet import valid_group_name

        if any(not valid_group_name(name) for name in parquet_caches) or len(set(parquet_caches)) != len(
            parquet_caches
        ):
            raise ValueError("Invalid cached Parquet group name")
        frames = manifest.get("caterva2_frames", [])
        if not isinstance(frames, list) or (frames and source.get("kind") != "caterva2"):
            raise ValueError("Invalid cached Caterva2 table frames")
        allowed = {
            hashlib.sha256(path.encode()).hexdigest()
            for path, (kind, _) in nodes.items()
            if kind == "ctable"
        }
        if (
            any(not isinstance(key, str) for key in frames)
            or len(set(frames)) != len(frames)
            or any(
                len(key) != 129
                or key[64] != "-"
                or key[:64] not in allowed
                or any(char not in "0123456789abcdef" for char in key[:64] + key[65:])
                for key in frames
            )
        ):
            raise ValueError("Invalid cached Caterva2 table frame key")
        linked = manifest.get("linked", {})
        if not isinstance(linked, dict):
            raise ValueError("Invalid nested RemoteStore artifacts")
        for mount, entry in linked.items():
            RemoteDiscovery._validate(mount)
            if (
                mount not in nodes
                or nodes[mount][0] != "remote_store"
                or not isinstance(entry, dict)
                or not isinstance(entry.get("prefix"), str)
                or not isinstance(entry.get("manifest"), dict)
            ):
                raise ValueError("Invalid nested RemoteStore artifact")
            RemoteDiscovery._validate(entry["prefix"])
            if not entry["prefix"].startswith("__remote_links__/"):
                raise ValueError("Invalid nested RemoteStore artifact prefix")
            RemoteStore._validate_artifact_manifest(entry["manifest"], _depth + 1)

    @classmethod
    def _open_mutable_artifact(cls, urlpath, manifest, storage_options, cache_policy, limit, cache_dir):
        if cache_policy is not blosc2.CachePolicy.DISK:
            raise ValueError(
                "Mutable RemoteStore artifacts require CachePolicy.DISK: their payload is staged "
                "into writable runtime storage. Use the default policy or supply cache_dir."
            )
        cleanup_dir = None
        if cache_dir is not None:
            staged_cache_dir = cache_dir
        else:
            cleanup_dir = tempfile.TemporaryDirectory(prefix="remote-store-staged-")
            staged_cache_dir = cleanup_dir.name

        from blosc2.remote_store_cache import StoreDiskCache

        source_desc = manifest["source"]
        try:
            owner = RemoteDiscovery(
                (
                    _caterva2_urlpath(source_desc)
                    if source_desc.get("kind") == "caterva2"
                    else source_desc["urlpath"]
                ),
                storage_options,
                dataset=None if source_desc.get("kind") == "caterva2" else source_desc.get("dataset"),
                manifest=manifest,
                persist_metadata=True,
                _local_source=source_desc.get("local", False),
            )
        except BaseException:
            if cleanup_dir is not None:
                cleanup_dir.cleanup()
            raise

        owner.is_mutable = True
        owner.mutable = False
        owner.artifact_path = os.path.abspath(urlpath)
        owner.cache_policy = cache_policy
        owner.max_cache_bytes = limit
        owner.cache_coordinator = CacheCoordinator(limit)
        owner._cleanup_dir = cleanup_dir
        owner.restoring = True
        try:
            disk = StoreDiskCache(staged_cache_dir, source_desc)
            owner.disk = disk
            gen = manifest["generation"]
            b2d_dir = disk.path / f"{gen}.b2d"
            b2d_dir.mkdir(parents=True, exist_ok=True)
            if os.path.isdir(urlpath):
                shutil.copytree(urlpath, b2d_dir, dirs_exist_ok=True)
            else:
                with zipfile.ZipFile(urlpath, "r") as zf:
                    zf.extractall(b2d_dir)
            owner.restore_caches(manifest)
            owner.cache_coordinator.enforce()
            owner.save_manifest()
            disk.discard_old_generations(gen)
        except BaseException:
            owner.close()
            raise
        return owner

    @classmethod
    def _open_immutable_artifact(
        cls,
        urlpath,
        manifest,
        artifact_offsets,
        storage_options,
        cache_policy,
        limit,
        cache_dir,
        *,
        _traffic=None,
        _filesystem_resolver=None,
        _source_validator=None,
        _batch_validator=None,
        _manifest_validator=None,
        _max_nodes=None,
    ):
        if cache_dir is not None:
            raise ValueError("cache_dir cannot be specified for an immutable RemoteStore artifact")
        source_desc = manifest["source"]
        source_input = (
            _caterva2_urlpath(source_desc)
            if source_desc.get("kind") == "caterva2"
            else source_desc["urlpath"]
        )
        owner = RemoteDiscovery(
            source_input,
            storage_options,
            dataset=None if source_desc.get("kind") == "caterva2" else source_desc.get("dataset"),
            manifest=manifest,
            persist_metadata=False,
            _local_source=source_desc.get("local", False),
            _traffic=_traffic,
            _filesystem=(
                _filesystem_resolver(source_desc["urlpath"])
                if _filesystem_resolver is not None and source_desc.get("kind") != "caterva2"
                else None
            ),
            _filesystem_resolver=_filesystem_resolver,
            _source_validator=_source_validator,
            _batch_validator=_batch_validator,
            _manifest_validator=_manifest_validator,
            _max_nodes=_max_nodes,
        )
        owner.disk = None
        owner.is_mutable = False
        owner.mutable = False
        owner.artifact_path = os.path.abspath(urlpath)
        owner.artifact_offsets = artifact_offsets
        owner.linked_artifacts = manifest.get("linked", {})
        owner.cache_policy = cache_policy
        owner.max_cache_bytes = limit
        owner.cache_coordinator = CacheCoordinator(None)
        try:
            owner.restore_caches(manifest)
            retained = owner.cache_coordinator.cache_bytes
            if limit is not None and retained > limit:
                raise ValueError(
                    f"Requested max_cache_bytes ({limit}) is smaller than retained immutable "
                    f"payload ({retained} bytes); an immutable snapshot cannot be trimmed in place. "
                    f"Use a larger allowance or produce a smaller/cold export."
                )
            owner.cache_coordinator.max_cache_bytes = limit
        except BaseException:
            owner.close()
            raise
        return owner

    @classmethod
    def _open_artifact(cls, urlpath, mode="r", **kwargs):
        urlpath = os.fspath(urlpath)
        if not os.path.exists(urlpath):
            raise FileNotFoundError(f"Artifact {urlpath} does not exist")
        if mode not in ("r", "a"):
            raise ValueError(f"RemoteStore artifacts only support modes 'r' and 'a', not {mode!r}")
        manifest, artifact_offsets = cls._load_artifact_manifest(urlpath)
        if mode == "a" and not manifest.get("mutable", False):
            raise ValueError(
                "Immutable RemoteStore artifacts are read-only; export a mutable artifact to open for writes"
            )

        storage_options = kwargs.get("storage_options")
        cache_policy = kwargs.get("cache_policy")
        max_cache_bytes = kwargs.get("max_cache_bytes")
        cache_dir = kwargs.get("cache_dir")

        if cache_policy is not None:
            if not isinstance(cache_policy, blosc2.CachePolicy):
                raise TypeError("cache_policy must be a blosc2.CachePolicy instance")
            if cache_policy is blosc2.CachePolicy.NONE and (
                manifest.get("caches") or manifest.get("batch_caches") or manifest.get("parquet_caches")
            ):
                raise ValueError(
                    "Cannot reopen a warm RemoteStore artifact with CachePolicy.NONE; "
                    "use a cold export or a cache policy that permits retained payload."
                )
        else:
            try:
                cache_policy = (
                    blosc2.CachePolicy.DISK
                    if manifest.get("mutable", False)
                    else blosc2.CachePolicy(manifest.get("cache_policy", "disk"))
                )
            except ValueError as exc:
                raise ValueError("RemoteStore artifact has an unsupported cache policy") from exc

        if cache_policy is blosc2.CachePolicy.NONE:
            if max_cache_bytes is not None:
                raise ValueError("max_cache_bytes is not applicable to CachePolicy.NONE")
            limit = None
        elif max_cache_bytes is not None:
            limit = normalize_cache_limit(cache_policy, max_cache_bytes)
        else:
            # A cold artifact may still carry the exporting store's allowance; NONE
            # retains nothing, so its saved limit must not be treated as a conflict.
            saved_limit = manifest.get("max_cache_bytes")
            limit = normalize_cache_limit(cache_policy, saved_limit) if saved_limit is not None else None

        if manifest.get("mutable", False):
            owner = cls._open_mutable_artifact(
                urlpath, manifest, storage_options, cache_policy, limit, cache_dir
            )
        else:
            owner = cls._open_immutable_artifact(
                urlpath, manifest, artifact_offsets, storage_options, cache_policy, limit, cache_dir
            )

        if kwargs.get("_as_store"):
            if owner.nodes[owner.root][0] == "ctable" and not kwargs.get("allow_table_root"):
                owner.close()
                raise ValueError("RemoteStore requires a group; use RemoteCTable for a table")
            result = object.__new__(cls)
            result._attach(owner, "")
            return result
        return cls._select_artifact(owner, kwargs.get("dataset"), kwargs.get("max_concurrency"))

    @classmethod
    def _select_artifact(cls, owner, req_dataset, max_concurrency):
        if owner.nodes[owner.root][0] == "ctable":
            if req_dataset:
                owner.close()
                raise ValueError("dataset cannot select below a RemoteCTable artifact root")
            result = blosc2.RemoteCTable._from_owner(owner, owner.root)
        else:
            result = cls.__new__(cls)
            result._attach(owner, "")
            if req_dataset:
                store = result
                try:
                    result = store[req_dataset]
                finally:
                    store.close()
        try:
            if max_concurrency is not None:
                if not isinstance(result, blosc2.RemoteCTable):
                    raise NotImplementedError(
                        "max_concurrency is only supported for table artifact selections"
                    )
                result.max_concurrency = max_concurrency
            return result
        except BaseException:
            result.close()
            raise
