#######################################################################
# Copyright (c) 2019-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# This source code is licensed under a BSD-style license (found in the
# LICENSE file in the root directory of this source tree)
#######################################################################

"""Internal variable-length UTF-8 string column backed by offsets + bytes.

This module is *not* part of the public API.  It provides row-wise string
semantics (one ``str`` value per row) stored Arrow-style as two companion
:class:`blosc2.NDArray` objects:

* **offsets** — ``int64``, length ``n + 1`` where ``n`` is the number of
  persisted rows.  ``offsets[0]`` is always ``0`` and ``offsets[i+1]`` is the
  end byte position of row ``i``.
* **data** — ``uint8``, the concatenated UTF-8 encoding of all row values.
  Its length is at least ``offsets[n]`` (one slack byte is kept when empty
  because zero-length NDArrays cannot be created).

Reading rows ``[a, b)`` needs ``offsets[a : b + 1]`` plus
``bytes[offsets[a] : offsets[b]]`` — both plain NDArray slice reads.

Nulls are represented with a per-column sentinel string (like every other
scalar CTable column); ``None`` written to a nullable column is converted to
the sentinel, and reads return the sentinel verbatim.

Bulk reads return :class:`numpy.dtypes.StringDType` arrays (NumPy >= 2.0),
which support vectorized comparison, ordering, and ``np.strings`` functions.
"""

from __future__ import annotations

import itertools
import operator
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

# Pending rows are flushed to the backing arrays once either bound is hit.
# _FLUSH_ROWS is set well above what per-row overhead would suggest: each
# flush pays a fixed NDArray resize + slice-write cost, so fewer, larger
# flushes amortize that cost over more rows -- a taxi-like ASCII workload
# (1e7 rows, ~26-char average) measured a monotonic ingest speedup from
# 4096 (~3.6s) up to 65536 (~0.9s) with essentially no peak-memory increase,
# then diminishing returns beyond that (largely because _FLUSH_CHARS starts
# binding before _FLUSH_ROWS does).
_FLUSH_ROWS = 65536
_FLUSH_CHARS = 1 << 22  # ~4 Mi characters (>= 4 MiB encoded)

# Storage grids for freshly created backing arrays.  Both arrays are created
# tiny (shape (1,)) and grown by resize; the chunk shape is fixed at creation
# time, so it must be sized for the eventual data, not the initial shape.
_OFFSETS_CHUNKS = (2**17,)  # 1 MiB chunks of int64 row offsets
_DATA_CHUNKS = (2**21,)  # 2 MiB chunks of UTF-8 bytes

# Sparse gathers read the persisted region in clusters; a new cluster starts
# when the gap between consecutive row indices exceeds this many rows.
_GATHER_GAP = 1024

# Zero selects the C executor's defaults. Smaller limits exercise bounded execution.
UTF8_EXPR_SPAN = 0
UTF8_EXPR_BUDGET = 0


def utf8_compute_error(lead: str, *, source: str, compute: str, assignable: bool = True) -> str:
    """Message for every "utf8 does not compute here" refusal.

    The rule (utf8 stores and filters; fixed-width computes) is deliberate, so
    the error's job is to route rather than merely refuse: *lead* states what
    was rejected, and the shared tail spells out the three-line conversion,
    parameterized on how the caller got here.
    """
    write_back = (
        f"    t.add_column('out', blosc2.utf8(), values=blosc2.to_utf8(res))   # or {source}.assign(res)"
        if assignable
        else "    out = blosc2.to_utf8(res)"
    )
    return (
        f"{lead}\n"
        "utf8 stores and filters; fixed-width computes. Convert, compute, write back:\n"
        f"    fixed = blosc2.from_utf8({source})\n"
        f"    res = {compute}\n"
        f"{write_back}\n"
        "See 'Computing strings on a utf8 column' in the CTable reference docs."
    )


def _bind_utf8_comparisons(tree, columns, operands, arrays, sentinels, valids, n, n_phys):
    import ast

    class Comparisons(ast.NodeTransformer):
        # MiniExpr orders numeric keys. UTF-8 orders the original byte strings.
        def visit_Compare(self, node):
            if len(node.ops) != 1:
                return self.generic_visit(node)
            op = {
                ast.Eq: "eq",
                ast.NotEq: "ne",
                ast.Lt: "lt",
                ast.LtE: "le",
                ast.Gt: "gt",
                ast.GtE: "ge",
            }.get(type(node.ops[0]))
            left, right = node.left, node.comparators[0]
            if op and isinstance(left, ast.Constant):
                op = {"lt": "gt", "le": "ge", "gt": "lt", "ge": "le"}.get(op, op)
                left, right = right, left
            if not op or not isinstance(left, ast.Name) or left.id not in arrays:
                return self.generic_visit(node)
            if isinstance(right, ast.Name) and right.id in arrays:
                name, other = right.id, arrays[right.id]
            elif isinstance(right, ast.Constant) and isinstance(right.value, str):
                name, other = None, right.value
            else:
                return self.generic_visit(node)
            mask = arrays[left.id].compare_span(
                other,
                op,
                0,
                n,
                size=n_phys,
                valid=valids.get(left.id),
                sentinel=sentinels[left.id],
                other_valid=valids.get(name),
                other_sentinel=sentinels.get(name),
            )
            key = f"cmp{len(columns)}"
            while key in columns:
                key += "_"
            columns[key] = (mask, None, None, False, None, None)
            return ast.Name(key, ast.Load())

    tree = Comparisons().visit(tree)
    if isinstance(tree.body, ast.Name) and tree.body.id in columns.keys() - arrays.keys() - operands.keys():
        return columns[tree.body.id][0]
    return None


def utf8_span_eval(
    expr: str,
    operands: dict,
    arrays: dict,
    sentinels: dict,
    n_phys: int,
    *,
    valids: dict | None = None,
    strict: bool = False,
    span_rows: int = UTF8_EXPR_SPAN,
    budget: int = UTF8_EXPR_BUDGET,
):
    """Bind UTF-8 bytes, offsets and null channels to one native formula.

    A Boolean result rejects rows with missing values. Text keeps a common
    sentinel, or the physical fill for a mask-backed column. Table capacity
    beyond the logical rows stays empty. Both modes use the native executor.
    """
    import ast

    import blosc2
    from blosc2.lazyexpr import evaluation_mode, get_expr_globals, get_expr_operands, validate_expr
    from blosc2.utils import canonicalize_miniexpr_functions

    n = min(len(a) for a in arrays.values())
    if not n:
        return np.zeros(n_phys, dtype=bool)
    validate_expr(expr)
    tree = ast.parse(expr, mode="eval")
    if evaluation_mode() != "safe":
        allowed = get_expr_globals(expr)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id not in allowed
            ):
                raise NameError(f"name {node.func.id!r} is not defined")
    if not get_expr_operands(expr).intersection(arrays):
        # An unused UTF-8 binding only supplies the requested row extent.
        result = np.asarray(blosc2.lazyexpr(expr, operands).compute(strict_miniexpr=strict))
        out = np.zeros(n_phys, dtype=result.dtype)
        out[:n] = result
        return out
    valids = valids or {}
    columns = {name: (v, None, None, False, None, None) for name, v in operands.items()}
    for name, arr in arrays.items():
        arr.flush()
        columns[name] = (arr.data, valids.get(name), sentinels[name], False, arr.offsets, None)

    direct = _bind_utf8_comparisons(tree, columns, operands, arrays, sentinels, valids, n, n_phys)
    if direct is not None:
        return direct
    expr = canonicalize_miniexpr_functions(ast.unparse(tree))
    dtypes = {k: np.dtype("U1" if k in arrays else v[0].dtype) for k, v in columns.items()}
    dtypes = {k: np.dtype("f4") if v.kind == "f" and v.itemsize == 2 else v for k, v in dtypes.items()}
    dtype = blosc2.blosc2_ext.me_output_dtype(expr, dtypes)
    if dtype is None:
        raise ValueError(f"Unsupported UTF8 expression: {expr}")
    if dtype.kind != "U":
        out = np.zeros(n_phys, dtype=dtype)
        blosc2.blosc2_ext._eval_utf8(expr, columns, n, span_rows, budget, output=out)
        return out
    distinct = sorted({v for v in sentinels.values() if v is not None})
    if len(distinct) > 1:
        raise ValueError(
            f"utf8 operands carry different null sentinels ({distinct}). Give them a common null_value."
        )
    spec = blosc2.utf8(null_value=distinct[0] if distinct else None)
    offsets, data = _new_backend_arrays()
    offsets.resize((n_phys + 1,))
    blosc2.blosc2_ext._eval_utf8(expr, columns, n, span_rows, budget, offsets=offsets, data=data)
    return UTF8Array(spec, offsets, data)


class UTF8LazyExpr:
    """A deferred expression with at least one :class:`UTF8Array` operand.

    The native executor reads offset and data arrays on independent grids.
    Text results keep the variable-width layout.

    Only whole-array evaluation is offered — ``compute()``, ``[:]`` — matching
    the DSL-kernel columns in :class:`~blosc2.CTable`, which materialize for
    the same reason.  Slicing the *result* works normally.
    """

    def __init__(self, expression: str, operands: dict, *, eval_kwargs: dict | None = None) -> None:
        self.expression = expression
        self.operands = dict(operands)
        self._eval_kwargs = eval_kwargs
        self._utf8 = {k: v for k, v in self.operands.items() if isinstance(v, UTF8Array)}
        if not self._utf8:
            raise ValueError("UTF8LazyExpr needs at least one UTF8Array operand")

    def __len__(self) -> int:
        return min(len(v) for v in self._utf8.values())

    @property
    def shape(self) -> tuple[int, ...]:
        return (len(self),)

    def compute(self, item=(), **kwargs):
        """Evaluate the whole expression.

        Returns a :class:`UTF8Array` for a string result and a NumPy array for
        a boolean or numeric one. ``strict_miniexpr`` remains accepted.
        """
        if item not in ((), slice(None), Ellipsis):
            raise NotImplementedError(
                "expressions over a bare UTF8Array evaluate whole-array only; "
                "call compute() and slice the result"
            )
        strict = kwargs.pop("strict_miniexpr", False)
        if kwargs:
            raise TypeError(f"unexpected keyword arguments: {sorted(kwargs)}")
        return utf8_span_eval(
            self.expression,
            {k: v for k, v in self.operands.items() if k not in self._utf8},
            self._utf8,
            {k: v.spec.null_value for k, v in self._utf8.items()},
            len(self),
            strict=strict,
            # Read at call time, not bound as a default, so both are tunable.
            span_rows=UTF8_EXPR_SPAN,
            budget=UTF8_EXPR_BUDGET,
        )

    def __getitem__(self, item):
        result = self.compute()
        return result[item]

    def __str__(self) -> str:
        return self.expression

    def __repr__(self) -> str:
        return f"UTF8LazyExpr({self.expression!r}, shape={self.shape})"


# NumPy-compatible comparison spellings.
_COMPARE_OPS = {
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}


def have_string_dtype() -> bool:
    """True when the installed NumPy provides ``StringDType`` (NumPy >= 2.0)."""
    return hasattr(np.dtypes, "StringDType")


def string_dtype():
    """Return a ``numpy.dtypes.StringDType`` instance, or raise if unavailable."""
    try:
        return np.dtypes.StringDType()
    except AttributeError:  # pragma: no cover - only on numpy < 2.0
        raise TypeError(
            "utf8 columns require NumPy >= 2.0 (numpy.dtypes.StringDType); "
            f"installed version is {np.__version__}. Use blosc2.vlstring() or "
            "blosc2.string(max_length=...) instead."
        ) from None


def _pack_utf8_kernel():
    """Return the compiled bulk StringDType packer, or ``None``.

    ``None`` means the ``utf8_ext`` extension is unavailable (a source
    install without a C toolchain, a WASM build, or a NumPy without the
    StringDType C API); callers fall back to a pure-Python per-row loop.
    """
    try:
        from blosc2 import utf8_ext
    except ImportError:
        return None
    return getattr(utf8_ext, "pack_utf8_span", None)


def _encode_utf8_kernel():
    """Return the compiled bulk UTF-8 encoder, or ``None``.

    ``None`` means the ``utf8_ext`` extension is unavailable; callers fall
    back to the pure-Python join+encode paths in ``_rewrite_from``.
    """
    try:
        from blosc2 import utf8_ext
    except ImportError:
        return None
    return getattr(utf8_ext, "encode_utf8_span", None)


def _encode_rows(values: list[str]):
    kernel = _encode_utf8_kernel()
    if kernel is not None and values:
        data_arr, lengths = kernel(values)
    elif values and all(v.isascii() for v in values):
        data_arr = np.frombuffer("".join(values).encode("ascii"), dtype=np.uint8)
        lengths = np.fromiter(map(len, values), dtype=np.int64, count=len(values))
    else:
        encoded = [v.encode("utf-8") for v in values]
        data_arr = np.frombuffer(b"".join(encoded), dtype=np.uint8)
        lengths = np.fromiter((len(e) for e in encoded), dtype=np.int64, count=len(encoded))
    return data_arr, lengths


def utf8_literal_column(other):
    """Bind scalar or sequence literals for comparison and membership."""
    if isinstance(other, str):
        data = np.frombuffer(other.encode("utf-8"), dtype=np.uint8)
        offsets = np.array([0, data.size], dtype=np.int64)
    else:
        data, lengths = _encode_rows(other)
        offsets = np.empty(len(other) + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(lengths, out=offsets[1:])
    return data, None, None, False, offsets, None


def _new_backend_arrays(cparams=None, dparams=None, *, offsets_urlpath=None, data_urlpath=None):
    """Create fresh (offsets, data) NDArrays for an empty utf8 column."""
    import blosc2

    kwargs: dict[str, Any] = {}
    if cparams is not None:
        kwargs["cparams"] = cparams
    if dparams is not None:
        kwargs["dparams"] = dparams
    off_kwargs = dict(kwargs)
    data_kwargs = dict(kwargs)
    if offsets_urlpath is not None:
        off_kwargs["urlpath"] = offsets_urlpath
        off_kwargs["mode"] = "w"
    if data_urlpath is not None:
        data_kwargs["urlpath"] = data_urlpath
        data_kwargs["mode"] = "w"
    offsets = blosc2.zeros((1,), dtype=np.int64, chunks=_OFFSETS_CHUNKS, **off_kwargs)
    data = blosc2.zeros((1,), dtype=np.uint8, chunks=_DATA_CHUNKS, **data_kwargs)
    return offsets, data


class UTF8Array:
    """Row-wise variable-length UTF-8 string array over offsets + bytes NDArrays.

    Provides the row-oriented interface expected by CTable columns:
    ``append``, ``extend``, ``flush``, ``__len__``, ``__getitem__``, and
    ``__setitem__``.  Bulk reads return ``StringDType`` NumPy arrays; single
    reads return ``str``.

    In-place assignment to row ``i`` rewrites the byte blob and offsets of
    every row after ``i`` (a new value usually has a different byte length,
    which shifts all subsequent offsets), so ``__setitem__`` costs O(n - i).

    This class is internal; obtain instances via
    ``storage.create_varlen_scalar_column()`` or
    ``storage.open_varlen_scalar_column()`` with a ``UTF8Spec``.

    Parameters
    ----------
    spec:
        The :class:`~blosc2.schema.UTF8Spec` describing this column.
    offsets:
        ``int64`` NDArray of row offsets (length ``n + 1``).  Created fresh
        (in memory) when ``None``.
    data:
        ``uint8`` NDArray with the concatenated UTF-8 bytes.  Created fresh
        (in memory) when ``None``.
    """

    def __init__(self, spec, offsets=None, data=None) -> None:
        from blosc2.remote_array import RemoteArray
        from blosc2.schema import UTF8Spec

        if not isinstance(spec, UTF8Spec):
            raise TypeError(f"UTF8Array requires a UTF8Spec, got {type(spec)!r}")
        self._dtype = string_dtype()
        self._spec = spec
        if (offsets is None) != (data is None):
            raise ValueError("offsets and data must be provided together")
        if offsets is None:
            offsets, data = _new_backend_arrays()
        self._offsets = offsets
        self._data = data
        self._remote = isinstance(offsets, RemoteArray) or isinstance(data, RemoteArray)
        self._persisted_rows: int = int(offsets.shape[0]) - 1
        # End byte position of the persisted region; resolved lazily because it
        # needs a chunk read from the offsets array.
        self._bytes_used_cache: int | None = 0 if self._persisted_rows == 0 else None
        # Rows not yet flushed to the backing arrays (list of str).
        self._pending: list[str] = []
        self._pending_chars: int = 0

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _check_open(self) -> None:
        if self._remote:
            self._offsets._check_open()
            self._data._check_open()

    def _check_writable(self) -> None:
        self._check_open()
        if self._remote:
            raise ValueError("Remote UTF8Array is read-only")

    @property
    def _bytes_used(self) -> int:
        if self._bytes_used_cache is None:
            self._bytes_used_cache = int(self._offsets[self._persisted_rows])
        return self._bytes_used_cache

    def _coerce(self, value: Any) -> str:
        """Coerce *value* to ``str``, mapping ``None`` to whatever fills a null slot.

        Under sentinel storage that is the sentinel string itself.  Under mask
        storage it is the zero-length fill, and what actually records the null
        is the column's validity sidecar — written by the caller alongside this
        value, not here.
        """
        if value is None:
            if getattr(self._spec, "uses_mask", False):
                return ""
            null_value = getattr(self._spec, "null_value", None)
            if null_value is None:
                raise TypeError("Column of utf8 strings is not nullable; received None.")
            return null_value
        if isinstance(value, str):
            return str(value)  # np.str_ instances are normalized to plain str
        raise TypeError(f"Expected str for utf8 column, got {type(value).__name__!r}.")

    def _flush_if_needed(self) -> None:
        if len(self._pending) >= _FLUSH_ROWS or self._pending_chars >= _FLUSH_CHARS:
            self.flush()

    def _read_persisted_span(self, a: int, b: int) -> np.ndarray:
        """Return persisted rows ``[a, b)`` as a StringDType array."""
        n = b - a
        if n <= 0:
            return np.empty(0, dtype=self._dtype)
        offs = np.asarray(self._offsets[a : b + 1], dtype=np.int64)
        start, end = int(offs[0]), int(offs[-1])
        rel = offs - start
        out = np.empty(n, dtype=self._dtype)
        kernel = _pack_utf8_kernel()
        if kernel is not None:
            data = (
                np.ascontiguousarray(self._data[start:end]) if end > start else np.zeros(1, dtype=np.uint8)
            )
            kernel(rel, data, out)
            return out
        blob = np.asarray(self._data[start:end]).tobytes() if end > start else b""
        for i in range(n):
            out[i] = blob[rel[i] : rel[i + 1]].decode("utf-8")
        return out

    def _gather_persisted(self, indices: np.ndarray) -> np.ndarray:
        """Gather persisted rows at *indices* (any order) as a StringDType array.

        Indices are read in sorted clusters of nearby rows so that a sparse
        gather (e.g. a few head and tail rows for display) does not read the
        whole column.
        """
        out = np.empty(len(indices), dtype=self._dtype)
        if len(indices) == 0:
            return out
        order = np.argsort(indices, kind="stable")
        sorted_idx = indices[order]
        cluster_starts = np.flatnonzero(np.diff(sorted_idx) > _GATHER_GAP) + 1
        pos = 0
        for cluster in np.split(sorted_idx, cluster_starts):
            lo, hi = int(cluster[0]), int(cluster[-1])
            span = self._read_persisted_span(lo, hi + 1)
            out[order[pos : pos + len(cluster)]] = span[cluster - lo]
            pos += len(cluster)
        return out

    def _read_span(self, a: int, b: int) -> np.ndarray:
        """Return rows ``[a, b)`` (persisted + pending) as a StringDType array."""
        np_rows = self._persisted_rows
        if b <= np_rows:
            return self._read_persisted_span(a, b)
        persisted = self._read_persisted_span(a, min(b, np_rows)) if a < np_rows else None
        pending = np.array(self._pending[max(0, a - np_rows) : b - np_rows], dtype=self._dtype)
        if persisted is None:
            return pending
        return np.concatenate([persisted, pending])

    def _get_many(self, indices: np.ndarray) -> np.ndarray:
        indices = np.asarray(indices)
        if indices.ndim != 1:
            indices = indices.ravel()
        n = len(self)
        indices = np.where(indices < 0, indices + n, indices).astype(np.int64, copy=False)
        m = len(indices)
        if m and (indices.min() < 0 or indices.max() >= n):
            raise IndexError("UTF8Array index out of range")
        if m and indices[-1] - indices[0] == m - 1 and bool((np.diff(indices) == 1).all()):
            # A contiguous ascending run (e.g. a full-column read routed here
            # via an index array rather than a step-1 slice) is just a span
            # read -- skip the sort/cluster/scatter-copy gather below, which
            # pays a full StringDType element-wise copy for no reason here.
            return self._read_span(int(indices[0]), int(indices[-1]) + 1)
        out = np.empty(m, dtype=self._dtype)
        np_rows = self._persisted_rows
        pending_mask = indices >= np_rows
        if pending_mask.any():
            out[pending_mask] = [self._pending[i - np_rows] for i in indices[pending_mask]]
        if not pending_mask.all():
            persisted_mask = ~pending_mask
            out[persisted_mask] = self._gather_persisted(indices[persisted_mask])
        return out

    def _rewrite_from(self, pos: int, values: list[str]) -> None:
        """Replace persisted rows ``pos ..`` with *values*, shifting offsets.

        ``pos + len(values)`` becomes the new persisted row count; the byte
        blob and offsets after ``pos`` are rewritten.
        """
        data_arr, lengths = _encode_rows(values)
        if pos == 0:
            start = 0
        elif pos == self._persisted_rows:
            start = self._bytes_used
        else:
            start = int(self._offsets[pos])
        new_used = start + len(data_arr)
        new_rows = pos + len(values)
        if int(self._data.shape[0]) != max(new_used, 1):
            self._data.resize((max(new_used, 1),))
        if len(data_arr):
            self._data[start:new_used] = data_arr
        if int(self._offsets.shape[0]) != new_rows + 1:
            self._offsets.resize((new_rows + 1,))
        if values:
            self._offsets[pos + 1 : new_rows + 1] = start + np.cumsum(lengths)
        self._persisted_rows = new_rows
        self._bytes_used_cache = new_used

    # ------------------------------------------------------------------
    # Public write interface
    # ------------------------------------------------------------------

    def append(self, value: Any) -> None:
        """Append one string row (``None`` maps to the null sentinel)."""
        self._check_writable()
        value = self._coerce(value)
        self._pending.append(value)
        self._pending_chars += len(value)
        self._flush_if_needed()

    def extend(self, values: Iterable[Any]) -> None:
        """Append many string rows.

        Processed in ``_FLUSH_ROWS``-sized chunks so the char-count flush
        bound is only checked once per chunk rather than once per row; an
        unusual batch of many multi-MB strings can therefore overshoot
        ``_FLUSH_CHARS`` by up to one chunk before a flush is triggered.
        """
        self._check_writable()
        it = iter(values)
        while True:
            chunk = list(itertools.islice(it, _FLUSH_ROWS))
            if not chunk:
                break
            if all(type(v) is str for v in chunk):
                self._pending.extend(chunk)
                self._pending_chars += sum(map(len, chunk))
            else:
                for v in chunk:
                    v = self._coerce(v)
                    self._pending.append(v)
                    self._pending_chars += len(v)
            self._flush_if_needed()

    def extend_arrow(self, array) -> None:
        """Append an Arrow string array directly from offsets and UTF-8 buffers.

        No Python strings are materialized. Null slots use the same physical
        fill as ``extend``; CTable remains responsible for validity sidecars.
        Sliced arrays are rebased, and view-based strings are cast within Arrow.
        """
        import pyarrow as pa
        import pyarrow.compute as pc

        self._check_writable()
        if not isinstance(array, (pa.Array, pa.ChunkedArray)):
            raise TypeError("extend_arrow requires an Arrow string array")
        is_view = getattr(pa.types, "is_string_view", lambda _: False)(array.type)
        if not (pa.types.is_string(array.type) or pa.types.is_large_string(array.type) or is_view):
            raise TypeError("extend_arrow requires an Arrow string array")
        if isinstance(array, pa.ChunkedArray):
            for chunk in array.chunks:
                self.extend_arrow(chunk)
            return
        if is_view:
            array = array.cast(pa.large_string())
        array.validate(full=True)
        if not len(array):
            return
        if array.null_count:
            array = pc.fill_null(array, self._coerce(None))
        _, offsets_buffer, data_buffer = array.buffers()
        dtype = np.dtype("<i8" if pa.types.is_large_string(array.type) else "<i4")
        offsets = np.frombuffer(
            offsets_buffer, dtype=dtype, count=len(array) + 1, offset=array.offset * dtype.itemsize
        )
        first, last = int(offsets[0]), int(offsets[-1])
        data = (
            np.frombuffer(data_buffer, dtype=np.uint8, count=last - first, offset=first)
            if last > first
            else np.empty(0, dtype=np.uint8)
        )
        # Preserve the ordering of any earlier Python-string appends.
        self.flush()
        start = self._bytes_used
        rows = self._persisted_rows + len(array)
        used = start + len(data)
        self._data.resize((max(used, 1),))
        if len(data):
            self._data[start:used] = data
        self._offsets.resize((rows + 1,))
        self._offsets[self._persisted_rows + 1 : rows + 1] = (
            offsets[1:].astype(np.int64, copy=False) - first + start
        )
        self._persisted_rows = rows
        self._bytes_used_cache = used

    def flush(self) -> None:
        """Write pending rows to the backing offsets/data NDArrays."""
        self._check_open()
        if not self._pending:
            return
        self._check_writable()
        values, self._pending = self._pending, []
        self._pending_chars = 0
        self._rewrite_from(self._persisted_rows, values)

    def set_all(self, values: Iterable[Any]) -> None:
        """Replace the whole column content in one bulk write.

        Writes through the existing backing offsets/data NDArrays, so a
        store-backed column stays persistent (unlike building a fresh
        in-memory ``UTF8Array``).  Used by ``sort_by(inplace=True)`` and
        ``compact()`` to rewrite a column in a new row order.
        """
        self._check_writable()
        coerced = [self._coerce(v) for v in values]
        self._pending = []
        self._pending_chars = 0
        self._rewrite_from(0, coerced)

    # ------------------------------------------------------------------
    # Public read interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        self._check_open()
        return self._persisted_rows + len(self._pending)

    def __iter__(self) -> Iterator[str]:
        yield from self[:]

    def __getitem__(self, index: int | slice | list | tuple | np.ndarray):
        self._check_open()
        if isinstance(index, (int, np.integer)):
            n = len(self)
            index = int(index)
            if index < 0:
                index += n
            if not (0 <= index < n):
                raise IndexError("UTF8Array index out of range")
            if index >= self._persisted_rows:
                return self._pending[index - self._persisted_rows]
            return str(self._read_persisted_span(index, index + 1)[0])

        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            if step == 1:
                return self._read_span(start, stop)
            return self._get_many(np.arange(start, stop, step, dtype=np.int64))

        if isinstance(index, np.ndarray) and index.dtype == np.bool_:
            if len(index) != len(self):
                raise IndexError(f"Boolean mask length {len(index)} does not match array length {len(self)}")
            return self._get_many(np.flatnonzero(index))

        if isinstance(index, (list, tuple, np.ndarray)):
            return self._get_many(np.asarray(index, dtype=np.int64))

        raise TypeError(f"UTF8Array indices must be int, slice, or array; got {type(index)!r}")

    def __setitem__(self, index: int, value: Any) -> None:
        """Overwrite the value at *index*.

        Because row values have variable byte lengths, overwriting a persisted
        row rewrites the byte blob and offsets of all subsequent rows —
        an O(n - index) operation.
        """
        self._check_writable()
        if not isinstance(index, (int, np.integer)):
            raise TypeError(f"UTF8Array assignment index must be int, got {type(index)!r}")
        value = self._coerce(value)
        n = len(self)
        index = int(index)
        if index < 0:
            index += n
        if not (0 <= index < n):
            raise IndexError("UTF8Array index out of range")
        if index >= self._persisted_rows:
            self._pending[index - self._persisted_rows] = value
            return
        # The tail bytes themselves are unchanged; only their position moves
        # by the length delta of the replaced value, so shift raw bytes and
        # add the delta to the tail offsets instead of decoding/re-encoding
        # every following row.
        encoded = value.encode("utf-8")
        bounds = np.asarray(self._offsets[index : index + 2], dtype=np.int64)
        old_start, old_end = int(bounds[0]), int(bounds[1])
        delta = len(encoded) - (old_end - old_start)
        old_used = self._bytes_used
        new_used = old_used + delta
        tail = np.asarray(self._data[old_end:old_used]).copy() if delta != 0 and old_used > old_end else None
        if delta > 0 and int(self._data.shape[0]) < new_used:
            self._data.resize((new_used,))
        if encoded:
            self._data[old_start : old_start + len(encoded)] = np.frombuffer(encoded, dtype=np.uint8)
        if tail is not None:
            self._data[old_end + delta : new_used] = tail
        if delta < 0 and int(self._data.shape[0]) != max(new_used, 1):
            self._data.resize((max(new_used, 1),))
        if delta != 0:
            n = self._persisted_rows
            self._offsets[index + 1 : n + 1] = (
                np.asarray(self._offsets[index + 1 : n + 1], dtype=np.int64) + delta
            )
            self._bytes_used_cache = new_used

    # ------------------------------------------------------------------
    # Comparisons
    # ------------------------------------------------------------------

    def compare_span(
        self,
        other,
        op,
        start,
        stop,
        *,
        size=None,
        valid=None,
        sentinel=None,
        other_valid=None,
        other_sentinel=None,
    ):
        """Compare UTF-8 bytes directly, with optional table null channels."""
        import blosc2

        self.flush()
        left = (self.data, valid, sentinel, False, self.offsets, None)
        if isinstance(other, UTF8Array):
            other.flush()
            right = (other.data, other_valid, other_sentinel, False, other.offsets, None)
        else:
            right = utf8_literal_column(other)
        n = stop - start
        return blosc2.blosc2_ext._compare_utf8(left, right, op, start, n, n if size is None else size)

    def _compare(self, other: Any, op: str) -> np.ndarray:
        """Return a Boolean mask in logical row order."""
        fn = _COMPARE_OPS[op]
        if isinstance(other, np.ndarray) and other.ndim <= 1 and other.dtype.kind in "UT":
            other = other.tolist()
        if isinstance(other, tuple | list) and all(isinstance(v, str) for v in other):
            other = list(other)
        elif not isinstance(other, str | UTF8Array):
            return fn(np.asarray(self[:]), other)
        n = len(self) if isinstance(other, str) else np.broadcast_shapes(self.shape, (len(other),))[0]
        return self.compare_span(other, fn.__name__, 0, n)

    # Identity hashing is kept: these objects were hashable before __eq__ was
    # defined, and an element-wise __eq__ never returns a bool for the hash
    # contract to apply to.
    __hash__ = object.__hash__

    def __eq__(self, other: Any, /):
        import blosc2

        if blosc2._disable_overloaded_equal:
            return self is other
        return self._compare(other, "==")

    def __ne__(self, other: Any, /):
        import blosc2

        if blosc2._disable_overloaded_equal:
            return self is not other
        return self._compare(other, "!=")

    def __lt__(self, other: Any, /):
        return self._compare(other, "<")

    def __le__(self, other: Any, /):
        return self._compare(other, "<=")

    def __gt__(self, other: Any, /):
        return self._compare(other, ">")

    def __ge__(self, other: Any, /):
        return self._compare(other, ">=")

    # ------------------------------------------------------------------
    # Properties mirroring the interface expected by CTable
    # ------------------------------------------------------------------

    @property
    def spec(self):
        self._check_open()
        return self._spec

    @property
    def dtype(self):
        """The ``StringDType`` used for materialized reads."""
        self._check_open()
        return self._dtype

    @property
    def shape(self) -> tuple[int, ...]:
        """Row count as a 1-D shape.  Completes the :class:`blosc2.Array` protocol."""
        return (len(self),)

    @property
    def ndim(self) -> int:
        """Always 1: a utf8 array is a flat sequence of strings."""
        self._check_open()
        return 1

    @property
    def size(self) -> int:
        """Number of rows, matching NumPy's ``size`` for a 1-D array."""
        return len(self)

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        """Materialize for NumPy, keeping ``StringDType`` unless asked otherwise.

        Without this, ``np.asarray`` falls back to iterating the rows and infers
        a fixed-width ``<Un`` from them -- a different dtype than ``arr[:]``
        gives for the same object, and one that costs 4 bytes per character of
        the *longest* row for every row.
        """
        out = self[:]
        return out if dtype is None else out.astype(dtype)

    @property
    def offsets(self):
        """The underlying ``int64`` NDArray of row offsets (length ``n + 1``)."""
        self._check_open()
        return self._offsets

    @property
    def data(self):
        """The underlying ``uint8`` NDArray with the concatenated UTF-8 bytes."""
        self._check_open()
        return self._data

    @property
    def schunk(self):
        self._check_open()
        return self._offsets.schunk

    @property
    def urlpath(self) -> str | None:
        self._check_open()
        return getattr(self._offsets, "urlpath", None)

    @property
    def nbytes(self) -> int:
        self._check_open()
        if self._remote:
            return self._offsets.src.storage_nbytes + self._data.src.storage_nbytes
        return self._offsets.schunk.nbytes + self._data.schunk.nbytes

    @property
    def cbytes(self) -> int:
        return self._offsets.cbytes + self._data.cbytes

    @property
    def cratio(self) -> float:
        cb = self.cbytes
        if cb == 0:
            return float("inf")
        return self.nbytes / cb

    def factorizer(self) -> UTF8Factorizer:
        """Return a fresh incremental factorizer over this column's rows."""
        return UTF8Factorizer(self)

    def factorize_span(self, a: int, b: int) -> tuple[np.ndarray, np.ndarray]:
        """Factorize rows ``[a, b)`` without decoding them.

        Returns ``(codes, uniques)`` where ``uniques`` is a ``StringDType``
        array of the distinct values sorted ascending and ``codes`` (int64,
        length ``b - a``) maps each row to its value — the same contract as
        ``np.unique(values, return_inverse=True)``, but computed from the raw
        offsets/bytes buffers. Only distinct values are decoded.
        """
        codes, strings = self._factorize(a, b)
        return codes, np.asarray(strings, dtype=self._dtype)

    def _factorize(self, start, stop, **kwargs):
        import blosc2

        self.flush()
        return blosc2.blosc2_ext._factorize_utf8(self.data, self.offsets, start, stop - start, **kwargs)

    def equal_mask_span(self, value: str, a: int, b: int) -> np.ndarray:
        """Return the raw byte equality mask for rows in [a, b)."""
        return self.compare_span(value, "eq", a, b)

    def order_masks_span(self, value: str, a: int, b: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the less-than and greater-than masks for rows in [a, b)."""
        return self.compare_span(value, "lt", a, b), self.compare_span(value, "gt", a, b)

    def arrow_slice(self, pa, a: int, b: int, null_value: str | None = None, *, valid=None):
        """Persisted rows ``[a, b)`` as a ``pyarrow.LargeStringArray``.

        The storage layout (int64 offsets + UTF-8 byte blob) is exactly
        Arrow's ``large_string`` layout, so the array is built directly from
        the raw buffers with no per-row decode or Python string objects.

        Nullity comes from whichever channel the column uses.  Pass *valid* --
        a boolean array over rows ``[a, b)``, ``True`` where the row is not
        null -- for mask storage; pass *null_value* for sentinel storage, where
        rows equal to the sentinel become Arrow nulls, matched on raw bytes and
        still without decoding.

        The validity bitmap is produced by handing the booleans to pyarrow and
        taking the resulting array's data buffer, rather than packing the bits
        here.  Arrow packs booleans and validity bitmaps the same way (LSB
        first), so this borrows pyarrow's own packing and removes any chance of
        emitting the bitmap in the wrong bit order -- a bug a round-trip test
        cannot catch, because import would unpack it the same wrong way.
        """
        n = b - a
        offs = np.ascontiguousarray(self._offsets[a : b + 1], dtype=np.int64)
        start, end = int(offs[0]), int(offs[-1])
        rel = offs - start
        data = np.ascontiguousarray(self._data[start:end]) if end > start else np.empty(0, dtype=np.uint8)
        validity = None
        null_count = 0
        if n > 0:
            if valid is not None:
                valid = np.ascontiguousarray(valid, dtype=np.bool_)
                null_count = n - int(np.count_nonzero(valid))
                if null_count:
                    validity = pa.array(valid).buffers()[1]
            elif null_value is not None:
                mask = self.equal_mask_span(null_value, a, b)
                null_count = int(mask.sum())
                if null_count:
                    validity = pa.array(~mask).buffers()[1]
        return pa.LargeStringArray.from_buffers(
            n, pa.py_buffer(rel), pa.py_buffer(data), validity, null_count
        )

    def astype(self, dtype=None, *, span_rows: int = 65536) -> np.ndarray:
        """Materialize as a fixed-width NumPy ``U`` array.

        This is the conversion half of the rule utf8 columns follow for
        compute: they store and filter as variable-length text, and
        string-returning expressions run on fixed-width arrays.  See
        :func:`blosc2.to_utf8` for the way back.

        Parameters
        ----------
        dtype:
            Target dtype.  ``None`` or an unsized ``"<U"`` sizes the result to
            the longest value, so nothing truncates.  An explicit width is used
            as given and truncates longer values, exactly as NumPy's
            ``astype`` does.
        span_rows:
            Rows materialized per iteration.  Bounds peak memory; the result
            itself is always a single array.

        Returns
        -------
        numpy.ndarray
            A ``<Un`` array.  Nulls surface as the column's sentinel, the same
            as a plain ``arr[:]`` read.

        Examples
        --------
        >>> import blosc2
        >>> arr = blosc2.utf8_array(["hello", "café", "日本語"])
        >>> arr.astype().dtype
        dtype('<U5')
        """
        import blosc2

        if span_rows <= 0:
            raise ValueError("span_rows must be positive")
        dtype = np.dtype("U" if dtype is None else dtype)
        if dtype.kind != "U":
            raise ValueError(f"astype() on a UTF8Array needs a U dtype, got {dtype!r}.")
        self.flush()
        if not dtype.itemsize:
            width = blosc2.blosc2_ext._unpack_utf8(self.data, self.offsets, span_rows)
            dtype = np.dtype(f"U{max(1, width)}")
        out = np.empty(len(self), dtype=dtype)
        blosc2.blosc2_ext._unpack_utf8(self.data, self.offsets, span_rows, out)
        return out

    def copy(self, spec=None, **kwargs: Any) -> UTF8Array:
        """Return an in-memory copy."""
        if spec is None:
            spec = self._spec
        out = UTF8Array(spec)
        out.extend(self)
        out.flush()
        return out


def repeated_utf8(count: int, fill: str) -> UTF8Array:
    """Construct the offsets and byte storage of a repeated UTF-8 scalar."""
    import blosc2

    if count <= 0:
        return UTF8Array(blosc2.utf8())
    pattern = fill.encode("utf-8")
    nbytes = count * len(pattern)
    if max(count + 1, nbytes) > np.iinfo(np.int64).max:
        raise OverflowError("UTF-8 fill exceeds int64 storage limits")
    if pattern:
        off_shape = (count + 1,)
        dtype = np.dtype("int64")
        chunks, blocks = blosc2.compute_chunks_blocks(off_shape, _OFFSETS_CHUNKS, None, dtype)
        offsets = blosc2.blosc2_ext._affine(off_shape, chunks, blocks, dtype, 0, len(pattern))
        chunks, blocks = blosc2.compute_chunks_blocks((nbytes,), _DATA_CHUNKS, None, np.dtype("uint8"))
        data = blosc2.blosc2_ext._repeat_bytes((nbytes,), chunks, blocks, pattern)
    else:
        offsets = blosc2.zeros((count + 1,), dtype=np.int64, chunks=_OFFSETS_CHUNKS)
        data = blosc2.zeros((1,), dtype=np.uint8, chunks=_DATA_CHUNKS)
    return UTF8Array(blosc2.utf8(), offsets, data)


def utf8_array(seq, spec=None, **kwargs) -> UTF8Array:
    """Build a :class:`UTF8Array` from an iterable of strings.

    Parameters
    ----------
    seq:
        Iterable of ``str`` (or ``None`` for a nullable *spec*).
    spec:
        The :class:`~blosc2.schema.UTF8Spec` describing the array.  Defaults
        to ``blosc2.utf8()`` (non-nullable).
    kwargs:
        Forwarded to :class:`UTF8Array` (``offsets``, ``data``).

    Returns
    -------
    UTF8Array

    Examples
    --------
    >>> import blosc2
    >>> arr = blosc2.utf8_array(["hello", "café", "日本語"])
    >>> str(arr[1])
    'café'
    """
    import blosc2

    arr = UTF8Array(spec if spec is not None else blosc2.utf8(), **kwargs)
    arr.extend(seq)
    arr.flush()
    return arr


def from_utf8(arr, dtype=None) -> np.ndarray:
    """Convert variable-length UTF-8 text to a fixed-width NumPy ``U`` array.

    The outbound half of the utf8 compute rule: utf8 stores and filters text
    compactly, while string-returning expressions and DSL kernels run on
    fixed-width arrays.  :func:`to_utf8` is the way back.

    Parameters
    ----------
    arr:
        A :class:`UTF8Array`, a utf8 :class:`~blosc2.CTable` column, a NumPy
        ``StringDType`` array, or any iterable of ``str``.
    dtype:
        Target dtype.  ``None`` (or an unsized ``"<U"``) sizes the result to
        the longest value, so nothing truncates.  An explicit width truncates
        longer values, as NumPy's ``astype`` does.

    Returns
    -------
    numpy.ndarray
        A ``<Un`` array.  Nulls surface as the column's sentinel.

    Examples
    --------
    >>> import blosc2
    >>> arr = blosc2.utf8_array(["hello", "café"])
    >>> fixed = blosc2.from_utf8(arr)
    >>> fixed.dtype
    dtype('<U5')
    >>> blosc2.to_utf8(fixed)[1]
    'café'
    """
    raw = getattr(arr, "raw", arr)  # a CTable Column exposes its container here
    if isinstance(raw, UTF8Array):
        return raw.astype(dtype)
    values = np.asarray(raw if isinstance(raw, np.ndarray) else list(raw))
    if dtype is None or (isinstance(dtype, str) and dtype in ("U", "<U", ">U", "=U")):
        if values.dtype.kind == "U":
            return values
        dtype = np.dtype(f"<U{max(1, max((len(v) for v in values), default=0))}")
    return values.astype(dtype)


def to_utf8(values, spec=None) -> UTF8Array:
    """Build a :class:`UTF8Array` from fixed-width or otherwise decoded strings.

    The inbound half of the pair described in :func:`from_utf8`, and the way a
    computed string result becomes storable again::

        fixed = blosc2.from_utf8(t["name"])
        res = blosc2.lazyexpr("'x=' + a", {"a": fixed}).compute()[:]
        t.add_column("prefixed", blosc2.utf8(), values=blosc2.to_utf8(res))

    Parameters
    ----------
    values:
        NumPy ``U``/``StringDType`` array, or any iterable of ``str`` (or
        ``None`` for a nullable *spec*).
    spec:
        The :class:`~blosc2.schema.UTF8Spec` describing the result.  Defaults
        to ``blosc2.utf8()`` (non-nullable).

    Returns
    -------
    UTF8Array
    """
    if isinstance(values, np.ndarray):
        # tolist() yields plain str, which is UTF8Array.extend's fast path;
        # iterating the array yields np.str_, which is not.
        values = values.tolist()
    return utf8_array(values, spec)


def is_string_dtype(dtype) -> bool:
    """True for NumPy's variable-length ``StringDType`` (kind ``'T'``)."""
    if dtype is None:
        return False
    try:
        return np.dtype(dtype).kind == "T"
    except TypeError:
        # np.dtype() rejects StringDType passed as a class rather than instance.
        return isinstance(dtype, type) and getattr(dtype, "kind", None) == "T"


def asarray_utf8(array, copy=None, **kwargs) -> UTF8Array:
    """Back :func:`blosc2.asarray` when the *target* dtype is ``StringDType``.

    A ``StringDType`` array keeps its payload outside its own buffer (a 100
    character string still reports ``nbytes == 16``) and offers no buffer
    protocol at all, so an :class:`~blosc2.NDArray` -- which compresses that
    buffer -- cannot hold one: it would persist pointers.  A
    :class:`UTF8Array` holds the same text as offsets + UTF-8 bytes, the
    layout Arrow uses for ``large_string``, so that is what this returns.
    """
    if kwargs:
        raise TypeError(
            f"blosc2.asarray() does not accept {sorted(kwargs)!r} for variable-length "
            "text; use blosc2.utf8_array(values, spec) to control its storage."
        )
    ndim = getattr(array, "ndim", 1)
    if ndim != 1:
        raise ValueError(
            f"Variable-length text is 1-D only, got a {ndim}-D array. Reshape it, or ask "
            "for a fixed-width '<U' dtype to get an N-D NDArray."
        )
    if isinstance(array, UTF8Array):
        return array.copy() if copy else array
    return to_utf8(np.asarray(array))


class UTF8Factorizer:
    """Assign first-occurrence codes across spans, decoding only new keys."""

    def __init__(self, arr: UTF8Array) -> None:
        import blosc2

        self._arr = arr
        self._history = blosc2.blosc2_ext._UTF8History()
        self._values: list[str] = []

    def uniques(self) -> np.ndarray:
        """The vocabulary so far, decoded, in global code order."""
        return np.array(self._values, dtype=self._arr._dtype)

    def codes_for_span(self, a: int, b: int) -> np.ndarray:
        """Global codes (int64) for rows in [a, b)."""
        codes, strings = self._arr._factorize(a, b, history=self._history)
        self._values.extend(strings)
        return codes
