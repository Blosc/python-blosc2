########################################################################
# Copyright (c) 2026-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
########################################################################

"""Python-level RemoteStore links carried by embedded, data-free SChunks."""

REMOTE_STORE_REFERENCE = "_b2_remote_store"
REMOTE_STORE_MARKER = "b2remote"
REMOTE_STORE_LEAF = "__remote_store__"


def remote_store_descriptor(value):
    """Build the same portable descriptor used by legacy TreeStore links."""
    from blosc2.remote_store import validate_remote_store_reference

    deferred = getattr(value, "_deferred_reference", None)
    if deferred is not None:
        if value._deferred_closed:
            raise RuntimeError("RemoteStore handle is closed")
        runtime = value._deferred_runtime
        return validate_remote_store_reference(
            {
                **deferred,
                "cache_policy": runtime.get("cache_policy", deferred["cache_policy"]),
                "max_cache_bytes": runtime.get("max_cache_bytes", deferred["max_cache_bytes"]),
            }
        )
    return validate_remote_store_reference(
        {
            **value.source,
            "cache_policy": value.cache_policy.value,
            "max_cache_bytes": value.max_cache_bytes,
        }
    )


def remote_store_info(value):
    """Return validated object information, or None for an ordinary leaf."""
    from blosc2.msgpack_utils import msgpack_unpackb

    marker = getattr(value, "meta", {}).get(REMOTE_STORE_MARKER)
    if marker is None:
        return None
    if marker != {"version": 1}:
        raise ValueError("Unsupported RemoteStore carrier version")
    raw = value.vlmeta.get_vlmeta(REMOTE_STORE_REFERENCE)
    return remote_store_info_from_attrs({REMOTE_STORE_REFERENCE: msgpack_unpackb(raw, deserialize="safe")})


def remote_store_info_from_attrs(attrs):
    """Decode a carrier's metadata without resolving any references."""
    from blosc2.remote_store import validate_remote_store_reference

    return {
        "kind": "remote_store",
        "version": 1,
        "layout": "reference",
        "source": validate_remote_store_reference(attrs[REMOTE_STORE_REFERENCE]),
    }


def remote_store_carrier(value):
    """Build a data-free SChunk; no remote contents or runtime credentials are copied."""
    import blosc2

    descriptor = remote_store_descriptor(value)
    carrier = blosc2.SChunk(meta={REMOTE_STORE_MARKER: {"version": 1}})
    carrier.vlmeta[REMOTE_STORE_REFERENCE] = descriptor
    return carrier
