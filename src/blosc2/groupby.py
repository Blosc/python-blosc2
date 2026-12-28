#######################################################################
# Copyright (c) 2019-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#######################################################################

"""Group-by support for :class:`blosc2.CTable`.

Grouping reads the key columns, aggregation columns, and live-row mask from
the source table through the C-Blosc2 grouped reduction executor.
"""

from __future__ import annotations

import copy
import dataclasses
import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from itertools import pairwise
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

import blosc2
from blosc2.ctable_nulls import is_nan_sentinel
from blosc2.dsl_kernel import SourceKernel as DSLKernel
from blosc2.schema import DictionarySpec, NDArraySpec, SchemaSpec, float64, int64
from blosc2.schema import bool as b2_bool
from blosc2.schema import field as b2_field
from blosc2.schema_compiler import _validate_column_name

if TYPE_CHECKING:  # pragma: no cover
    from blosc2.ctable import CTable


AggName = Literal["size", "count", "sum", "mean", "min", "max", "argmin", "argmax", "udf"]


@dataclasses.dataclass
class _AggSpec:
    input_col: str | None
    op: AggName
    output_col: str
    udf: Callable | None = None
    explicit_dtype: SchemaSpec | None = None


def _is_column_like(value: Any) -> bool:
    return isinstance(getattr(value, "_col_name", None), str)


def _column_name(value: Any) -> str:
    name = getattr(value, "_col_name", value)
    if not isinstance(name, str):
        raise TypeError(f"Expected a column name or Column object, got {type(value)!r}")
    return name


_OP_ALIAS_CACHE: dict | None = None


def _op_alias_map() -> dict:
    """Map blosc2 reduction *function objects* to group-by op names, by identity.

    Built lazily (and cached) to avoid importing the top-level package at module
    load time.  Only the functions that have a matching group-by op are included;
    matching is by object identity, so a user function merely named ``sum`` does
    not collide with :func:`blosc2.sum`.
    """
    global _OP_ALIAS_CACHE
    if _OP_ALIAS_CACHE is None:
        import blosc2

        mapping = {}
        for op in ("sum", "mean", "min", "max", "argmin", "argmax"):
            fn = getattr(blosc2, op, None)
            if fn is not None:
                mapping[fn] = op
        _OP_ALIAS_CACHE = mapping
    return _OP_ALIAS_CACHE


def group_column(table, name, *, key=False):
    """Bind the physical values, null channel and labels for a C group request."""
    info = table._schema.columns_by_name[name]
    spec = info.spec
    values = table._cols[name]
    valid = table._null_mask(name)
    sentinel = None if getattr(spec, "uses_mask", False) else getattr(spec, "null_value", None)
    offsets = labels = None
    if table._is_dictionary_column(info):
        labels = np.asarray(values._dict_store[:], dtype="U")
        values, sentinel = values.codes, spec.null_code
    elif table._is_utf8_column(info):
        values.flush()
        values, offsets = values._data, values._offsets
    skip_nan = key or is_nan_sentinel(sentinel)
    return values, valid, sentinel, skip_nan, offsets, labels


class CTableGroupBy:
    """Deferred group-by operation returned by :meth:`CTable.group_by`.

    The object stores the source table, grouping keys, and execution options.
    It is not a :class:`CTable` view and does not materialize grouped data until
    a terminal method such as :meth:`size`, :meth:`count`, or :meth:`agg` is
    called.
    """

    def __init__(
        self,
        table: CTable,
        keys: str | Sequence[str],
        *,
        sort: bool | None = None,
        dropna: bool = True,
        engine: str = "auto",
        chunk_size: int | None = None,
    ) -> None:
        if isinstance(keys, str) or _is_column_like(keys):
            keys = [_column_name(keys)]
        else:
            keys = [_column_name(k) for k in keys]
        if not keys:
            raise ValueError("group_by() requires at least one key column")

        self.table = table
        self.keys = [table._logical_to_physical_name(k) for k in keys]
        self.sort = sort
        self.dropna = bool(dropna)
        self.engine = engine
        self.chunk_size = chunk_size
        for name in self.keys:
            if name in table._computed_cols:
                raise NotImplementedError("group_by() over computed columns is not supported yet")
            if name not in table._cols:
                raise KeyError(f"No column named {name!r}. Available: {table.col_names}")
            table._ensure_generated_column_not_stale(name)
            col_info = table._schema.columns_by_name[name]
            if isinstance(col_info.spec, NDArraySpec):
                raise TypeError(
                    f"Cannot group by ndarray column {name!r} with per-row shape {col_info.spec.item_shape}. "
                    "Materialize a scalar generated column first, e.g. embedding_norm or embedding_max."
                )
            if table._is_list_column(col_info) or (
                table._is_varlen_scalar_column(col_info) and not table._is_utf8_column(col_info)
            ):
                raise TypeError(f"Cannot group by variable-length/list column {name!r} in Phase 1")

    def size(self, *, urlpath: str | None = None):
        """Return row counts per group as a new :class:`CTable`.

        This is equivalent to SQL ``COUNT(*)``: it counts rows in each group and
        is independent of null values in non-key columns.  If *urlpath* is
        provided, the result is written as a persistent CTable at that path.
        """
        return self._execute([_AggSpec(None, "size", "size")], urlpath=urlpath)

    def count(self, column: str, *, urlpath: str | None = None):
        """Return non-null value counts for *column* per group.

        This is equivalent to SQL ``COUNT(column)`` and to
        ``group_by(...).agg({column: "count"})``.
        """
        col = self.table._logical_to_physical_name(_column_name(column))
        return self._execute([_AggSpec(col, "count", f"{col}_count")], urlpath=urlpath)

    def sum(self, column: str, *, urlpath: str | None = None):
        """Return sums of *column* per group.

        This is equivalent to ``group_by(...).agg({column: "sum"})``.
        """
        return self.agg({_column_name(column): "sum"}, urlpath=urlpath)

    def mean(self, column: str, *, urlpath: str | None = None):
        """Return means of *column* per group.

        This is equivalent to ``group_by(...).agg({column: "mean"})``.
        """
        return self.agg({_column_name(column): "mean"}, urlpath=urlpath)

    def min(self, column: str, *, urlpath: str | None = None):
        """Return minimum values of *column* per group.

        This is equivalent to ``group_by(...).agg({column: "min"})``.
        """
        return self.agg({_column_name(column): "min"}, urlpath=urlpath)

    def max(self, column: str, *, urlpath: str | None = None):
        """Return maximum values of *column* per group.

        This is equivalent to ``group_by(...).agg({column: "max"})``.
        """
        return self.agg({_column_name(column): "max"}, urlpath=urlpath)

    def argmin(self, column: str, *, urlpath: str | None = None):
        """Return logical row positions of minimum non-null *column* values per group.

        Ties keep the first row in the grouped input table or view.  Groups with
        no non-null values for *column* receive ``-1``.
        """
        return self.agg({_column_name(column): "argmin"}, urlpath=urlpath)

    def argmax(self, column: str, *, urlpath: str | None = None):
        """Return logical row positions of maximum non-null *column* values per group.

        Ties keep the first row in the grouped input table or view.  Groups with
        no non-null values for *column* receive ``-1``.
        """
        return self.agg({_column_name(column): "argmax"}, urlpath=urlpath)

    def agg(
        self,
        aggregations: Mapping[str, str | Sequence[str]]
        | Sequence[tuple[Any, str | Sequence[str]]]
        | None = None,
        *,
        urlpath: str | None = None,
        **named: tuple[str, str],
    ):
        """Aggregate value columns per group.

        Three ways to specify aggregations and name the output columns, which may
        be combined:

        * **Auto-named mapping** -- pass *aggregations* as a mapping from input
          column name to an aggregation name (or list of names).  Each result
          column is named ``"<column>_<op>"`` (e.g. ``price_sum``).  Compact and
          collision-safe when a column is aggregated several ways.
        * **Auto-named list of pairs** -- pass *aggregations* as a list of
          ``(column, op-or-ops)`` pairs.  Same ``"<column>_<op>"`` naming, but
          unlike the mapping form it accepts :class:`~blosc2.ctable.Column`
          objects (e.g. ``t.price``), which cannot be dict keys.
        * **Explicitly named** -- pass ``output_name=(column, op)`` keyword
          arguments (pandas-style named aggregation), giving the result column
          exactly the name you want.  This is also the only form that accepts a
          **custom UDF aggregation**: ``output_name=(column, callable)``, or
          ``output_name=(column, callable, dtype)`` to give the output column's
          schema spec explicitly instead of inferring it from the callable's
          results.

        Parameters
        ----------
        aggregations:
            Either a mapping ``{column: op-or-ops}`` or a list of
            ``(column, op-or-ops)`` pairs.  Columns may be name strings or
            :class:`~blosc2.ctable.Column` objects (list/named forms only).
            Supported operations are ``"count"``, ``"sum"``, ``"mean"``,
            ``"min"``, ``"max"``, ``"argmin"``, ``"argmax"`` and the special
            row-count spelling ``"*": "size"``.  An op may also be given as the
            corresponding blosc2 reduction *function* (``blosc2.sum``, ``mean``,
            ``min``, ``max``, ``argmin``, ``argmax``), matched by identity; this
            is a naming shorthand, not a UDF mechanism.  Result columns are
            named ``"<column>_<op>"``.  Custom callables are only accepted via
            the named-aggregation form (see below).
        urlpath:
            If given, write the result as a persistent CTable at that path.
        **named:
            Named aggregations as ``output_name=(column, op)`` pairs, or
            ``output_name=(column, callable[, dtype])`` for a custom UDF
            aggregation.  Use ``("*", "size")`` for a row count.

            A UDF callable receives a 1-D NumPy array of the group's live,
            non-null values (nulls are pre-filtered, same as the built-in
            aggregations) and returns a scalar.  It is called once per group
            with a plain Python loop -- there is no acceleration yet, this is
            the "slow but correct" baseline and semantics oracle for any
            future JIT path.  The output dtype is inferred from the results
            across *every* group (raising a clear error if they disagree) unless
            *dtype* is given explicitly as a blosc2 schema spec.

        Examples
        --------
        >>> g = t.group_by("city")  # doctest: +SKIP
        >>> # Auto-named mapping: columns become sales_sum / sales_mean.
        >>> g.agg({"sales": ["sum", "mean"]})  # doctest: +SKIP
        >>> # Auto-named list of pairs: same names, but accepts Column objects
        >>> # and blosc2 reduction functions as ops.
        >>> g.agg([(t.sales, [blosc2.sum, "mean"])])  # doctest: +SKIP
        >>> # Explicitly named: columns become revenue / avg_sale.
        >>> g.agg(revenue=("sales", "sum"), avg_sale=("sales", "mean"))  # doctest: +SKIP
        >>> # Forms combine, e.g. a list of pairs plus a named row count.
        >>> g.agg([(t.sales, "sum")], n=("*", "size"))  # doctest: +SKIP
        >>> # Custom UDF aggregation (named form only).
        >>> g.agg(sales_range=("sales", lambda a: a.max() - a.min()))  # doctest: +SKIP
        """
        specs = self._normalize_aggs(aggregations, named)
        return self._execute(specs, urlpath=urlpath)

    def _resolve_op(self, op):
        """Resolve an aggregation *op* to its name string.

        Accepts a name string, or one of blosc2's own reduction *functions*
        (:func:`blosc2.sum`, ``mean``, ``min``, ``max``, ``argmin``, ``argmax``)
        matched **by identity** -- so a user function that merely shares a name
        (e.g. a UDF called ``sum``) is *not* silently accepted here.  Custom UDF
        aggregations are only accepted via the named form (``output_name=(col,
        callable)``, see :meth:`agg`); this method only ever sees a callable
        when it fell through that path (auto-named mapping/list forms, which
        cannot derive an output column name for an arbitrary callable).
        """
        if isinstance(op, str):
            return op
        if callable(op):
            alias = _op_alias_map().get(op)
            if alias is not None:
                return alias
            raise ValueError(
                f"Unsupported aggregation function {getattr(op, '__name__', op)!r}.  Pass a "
                f"string op name (e.g. 'sum') or a blosc2 reduction function "
                f"(blosc2.sum/mean/min/max/argmin/argmax).  Custom UDF aggregations are "
                f"supported only via the named form, e.g. "
                f"g.agg(my_range=(col, {getattr(op, '__name__', 'my_func')}))."
            )
        raise ValueError(f"Aggregation op must be a string or a blosc2 reduction function, got {op!r}")

    def _build_agg_spec(
        self, col_name, op, output_col: str | None = None, *, dtype: SchemaSpec | None = None
    ) -> _AggSpec:
        """Validate a single (column, op) pair and build its :class:`_AggSpec`.

        ``output_col`` overrides the default ``"<column>_<op>"`` name; ``"*"`` as
        *col_name* (only with ``op="size"``) yields a row count.  *col_name* may
        be a column name string or a :class:`~blosc2.ctable.Column` object; *op*
        may be an op name string, a blosc2 reduction function (see
        :meth:`_resolve_op`), or an arbitrary callable UDF aggregation (see
        :meth:`agg`), in which case *dtype* optionally gives the output
        column's schema spec (e.g. ``blosc2.float64()``) instead of inferring
        it from the UDF's first result.
        """
        if output_col is not None and callable(op) and op not in _op_alias_map():
            # Only the named form (output_col given) may carry a custom UDF;
            # the auto-named mapping/list forms cannot derive a column name
            # for an arbitrary callable, so they fall through to _resolve_op()
            # below and get its "unsupported aggregation function" error.
            physical = self.table._logical_to_physical_name(_column_name(col_name))
            self._validate_value_column(physical)
            return _AggSpec(physical, "udf", output_col, udf=op, explicit_dtype=dtype)
        op = self._resolve_op(op)
        # Guard the "*" check with isinstance: a Column object overloads __eq__
        # to build an expression, so a bare ``col_name == "*"`` would not return
        # a bool.  Only the literal string "*" is the row-count sentinel.
        if isinstance(col_name, str) and col_name == "*":
            if op != "size":
                raise ValueError("Only the 'size' aggregation is supported for '*' input")
            return _AggSpec(None, "size", output_col or "size")
        physical = self.table._logical_to_physical_name(_column_name(col_name))
        self._validate_value_column(physical)
        if op not in {"count", "sum", "mean", "min", "max", "argmin", "argmax"}:
            raise ValueError(f"Unsupported aggregation {op!r}")
        self._validate_agg_for_column(physical, op)
        return _AggSpec(physical, op, output_col or f"{physical}_{op}")

    def _expand_ops(self, col_name, ops) -> list[_AggSpec]:
        """Expand a (column, op-or-ops) entry into one auto-named spec per op."""
        # A single op may be a string or a reduction function (both non-iterable
        # in the sense we want); only a real sequence of ops is expanded.
        op_list = [ops] if isinstance(ops, str) or callable(ops) else list(ops)
        if not op_list:
            raise ValueError(f"No aggregations specified for column {col_name!r}")
        return [self._build_agg_spec(col_name, op) for op in op_list]

    def _normalize_aggs(
        self,
        aggregations: Mapping[str, str | Sequence[str]] | Sequence[tuple[Any, str | Sequence[str]]] | None,
        named: Mapping[str, tuple[str, str]] | None = None,
    ) -> list[_AggSpec]:
        if not aggregations and not named:
            raise ValueError("agg() requires a mapping/list of pairs and/or named aggregations")
        specs: list[_AggSpec] = []
        if aggregations:
            if isinstance(aggregations, Mapping):
                entries = list(aggregations.items())
            elif isinstance(aggregations, Sequence) and not isinstance(aggregations, (str, bytes)):
                # List of (column, ops) pairs -- lets you use Column objects,
                # which cannot be dict keys (Column is unhashable).
                entries = []
                for pair in aggregations:
                    if not (isinstance(pair, (tuple, list)) and len(pair) == 2):
                        raise ValueError(
                            f"agg() positional list must contain (column, ops) pairs, got {pair!r}"
                        )
                    entries.append(pair)
            else:
                raise ValueError(
                    "agg() positional argument must be a mapping or a list of (column, ops) pairs"
                )
            for col_name, ops in entries:
                specs.extend(self._expand_ops(col_name, ops))
        for out_name, value in (named or {}).items():
            if not (isinstance(value, (tuple, list)) and len(value) in (2, 3)):
                raise ValueError(
                    f"Named aggregation {out_name!r} must be a (column, op) or "
                    f"(column, op, dtype) tuple, got {value!r}"
                )
            col_name, op, *rest = value
            dtype = rest[0] if rest else None
            if dtype is not None and not (callable(op) and op not in _op_alias_map()):
                raise ValueError(
                    f"Named aggregation {out_name!r}: an explicit dtype is only supported "
                    "for callable UDF aggregations"
                )
            if isinstance(op, (tuple, list, set)):
                raise ValueError(
                    f"Named aggregation {out_name!r} takes a single op, got {op!r}.  "
                    f"Each named output maps to one (column, op); use the mapping "
                    f"form agg({{column: [...]}}) for several ops, or give each its "
                    f"own name (e.g. {out_name}_sum=(col, 'sum'))."
                )
            specs.append(self._build_agg_spec(col_name, op, output_col=out_name, dtype=dtype))
        output_names = [s.output_col for s in specs]
        if len(output_names) != len(set(output_names)):
            raise ValueError("Aggregation output column names must be unique")
        return specs

    def _validate_agg_for_column(self, name: str, op: str) -> None:
        dtype = getattr(self.table._schema.columns_by_name[name].spec, "dtype", None)
        if op in {"sum", "mean"} and dtype is not None and dtype.kind not in "biuf":
            raise TypeError(f"Aggregation {op!r} is not supported for column {name!r} with dtype {dtype}")
        if op in {"min", "max", "argmin", "argmax"} and dtype is not None and dtype.kind == "c":
            raise TypeError(f"Aggregation {op!r} is not supported for complex column {name!r}")

    def _validate_value_column(self, name: str) -> None:
        if name in self.table._computed_cols:
            raise NotImplementedError("group_by() aggregations over computed columns are not supported yet")
        if name not in self.table._cols:
            raise KeyError(f"No column named {name!r}. Available: {self.table.col_names}")
        self.table._ensure_generated_column_not_stale(name)
        col_info = self.table._schema.columns_by_name[name]
        if self.table._is_list_column(col_info) or self.table._is_varlen_scalar_column(col_info):
            raise TypeError(f"Cannot aggregate variable-length/list column {name!r} in Phase 1")
        if isinstance(col_info.spec, NDArraySpec):
            raise TypeError(
                f"Cannot aggregate ndarray column {name!r} with per-row shape {col_info.spec.item_shape}. "
                "Materialize a scalar generated column first."
            )
        if self.table._is_dictionary_column(col_info):
            raise TypeError(f"Cannot aggregate dictionary column {name!r} in Phase 1")

    def _execute(self, specs: list[_AggSpec], *, urlpath: str | None = None):
        self._validate_output_names(specs)
        if self.chunk_size is not None and self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        nkeys = len(self.keys)
        values = dict.fromkeys(s.input_col for s in specs if s.op != "size")
        indices = {name: i for i, name in enumerate(values, nkeys)}
        columns = [group_column(self.table, name, key=True) for name in self.keys]
        columns.extend(group_column(self.table, name) for name in values)
        groups = blosc2.blosc2_ext._group_reduce_native(
            columns,
            nkeys,
            [(s.op, indices[s.input_col] if s.op != "size" else 0) for s in specs],
            self.table._valid_rows,
            self.sort,
            self.dropna,
            int(self.chunk_size or 0),
        )
        result = {}
        for name, (items, valid) in zip(self.keys, groups[:nkeys], strict=True):
            info = self.table._schema.columns_by_name[name]
            if self.table._is_dictionary_column(info):
                items = self.table._cols[name].decode_batch(items)
            elif getattr(info.spec, "uses_mask", False):
                items = _fill_empty(items, valid, None)
            result[name] = items
        for spec, (items, valid) in zip(specs, groups[nkeys:], strict=True):
            if spec.op == "udf":
                items = self._apply_udf(spec, items, valid, result)
            elif valid is not None:
                items = _fill_empty(items, valid, _null_output_value(self._result_spec_for_agg(spec)))
            result[spec.output_col] = items
        return self._build_result(result, specs, urlpath)

    def _apply_udf(self, spec, items, offsets, keys):
        callback = spec.udf.func if isinstance(spec.udf, DSLKernel) else spec.udf
        results = []
        for i, (start, end) in enumerate(pairwise(offsets)):
            try:
                value = _python_scalar(callback(items[start:end])) if end > start else None
            except Exception as exc:
                key = tuple(_python_scalar(keys[name][i]) for name in self.keys)
                raise RuntimeError(
                    f"UDF aggregation {spec.output_col!r} raised for group {key!r}: {exc}"
                ) from exc
            results.append(value)
        if spec.explicit_dtype is None:
            spec.explicit_dtype = self._infer_udf_spec(
                [v for v in results if v is not None], spec.output_col
            )
        null = _null_output_value(spec.explicit_dtype)
        return [v if v is not None else null for v in results]

    @staticmethod
    def _infer_udf_spec(results: list, name: str) -> SchemaSpec:
        """Infer a CTable schema spec from a UDF aggregation's collected results.

        Probing every group's result (not just the first) means a UDF that
        returns inconsistent types (e.g. int for one group, a string for
        another) is caught here with a clear error, rather than surfacing as
        an opaque failure while building the result table.
        """
        if not results:
            # No group ever produced a value (e.g. an empty table, or every
            # group is all-null so the UDF was never called) -- there is
            # nothing to infer a dtype from.
            raise ValueError(
                f"Cannot infer a CTable dtype for UDF aggregation {name!r}: it was never "
                f"called (empty table, or every group had no non-null values). Pass an "
                f"explicit dtype in the named-agg tuple, e.g. "
                f"g.agg({name}=(col, fn, blosc2.float64()))."
            )
        try:
            arr = np.asarray(results)
        except ValueError as exc:
            # Ragged/inhomogeneous results (e.g. a UDF returning a list for
            # one group and a scalar for another) raise here rather than
            # producing an object array.
            raise ValueError(
                f"UDF aggregation {name!r} produced inconsistent or unsupported types "
                f"across groups: {results!r} ({exc}). Pass an explicit dtype in the "
                f"named-agg tuple, e.g. g.agg({name}=(col, fn, blosc2.float64()))."
            ) from exc
        if arr.dtype == object:
            raise ValueError(
                f"UDF aggregation {name!r} produced inconsistent or unsupported types "
                f"across groups: {results!r}. Pass an explicit dtype in the named-agg "
                f"tuple, e.g. g.agg({name}=(col, fn, blosc2.float64()))."
            )
        if arr.dtype.kind == "b":
            return b2_bool()
        if arr.dtype.kind in "iu":
            return int64()
        if arr.dtype.kind == "f":
            return float64()
        raise ValueError(
            f"Cannot infer a CTable dtype for UDF aggregation {name!r} result dtype "
            f"{arr.dtype!r}. Pass an explicit dtype in the named-agg tuple, e.g. "
            f"g.agg({name}=(col, fn, blosc2.string(max_length=32)))."
        )

    def _build_result(self, result, specs: list[_AggSpec], urlpath):
        from blosc2.ctable import CTable

        columns = self.keys + [spec.output_col for spec in specs]
        schema_specs = {name: self._result_spec_for_key(name) for name in self.keys}
        for spec in specs:
            schema_specs[spec.output_col] = self._result_spec_for_agg(spec)

        # CTable construction is schema-from-dataclass based, and dataclass field
        # names must be Python identifiers.  Build with temporary identifier
        # aliases, then rename the result columns back to their requested logical
        # names.  This keeps nested names such as ``trip.sec`` in the resulting
        # table while reusing the normal CTable initialization path.
        alias_by_name = self._result_aliases(columns)
        fields = []
        for name in columns:
            alias = alias_by_name[name]
            fields.append((alias, _python_type_for_spec(schema_specs[name]), b2_field(schema_specs[name])))
        row_type = dataclasses.make_dataclass("CTableGroupByRow", fields)
        data = {alias_by_name[name]: result[name] for name in columns}
        kwargs = {"urlpath": str(urlpath), "mode": "w"} if urlpath is not None else {}
        out = CTable(
            row_type,
            new_data=data,
            expected_size=max(len(data[alias_by_name[self.keys[0]]]), 1),
            validate=False,
            **kwargs,
        )
        for name in columns:
            alias = alias_by_name[name]
            if alias != name:
                out.rename_column(alias, name)
        return out

    def _result_aliases(self, names: Sequence[str]) -> dict[str, str]:
        final_names = set(names)
        aliases: dict[str, str] = {}
        used: set[str] = set()
        for i, name in enumerate(names):
            alias = f"groupby_result_col_{i}"
            suffix = 0
            while alias in final_names or alias in used:
                suffix += 1
                alias = f"groupby_result_col_{i}_{suffix}"
            aliases[name] = alias
            used.add(alias)
        return aliases

    def _validate_output_names(self, specs: list[_AggSpec]) -> None:
        names = self.keys + [s.output_col for s in specs]
        for name in names:
            _validate_column_name(name)
        if len(names) != len(set(names)):
            raise ValueError("Group-by result column names would not be unique")

    def _result_spec_for_key(self, name: str) -> SchemaSpec:
        return copy.deepcopy(self.table._schema.columns_by_name[name].spec)

    def _result_spec_for_agg(self, spec: _AggSpec) -> SchemaSpec:
        if spec.op in {"size", "count"}:
            return int64()
        if spec.op in {"argmin", "argmax"}:
            return int64(null_value=-1)
        if spec.op == "mean":
            return float64()
        if spec.op == "udf":
            # _apply_udf() always sets this (inferred, unless the user gave
            # an explicit dtype) before _build_result() reads it.
            assert spec.explicit_dtype is not None
            return spec.explicit_dtype
        assert spec.input_col is not None
        input_spec = self.table._schema.columns_by_name[spec.input_col].spec
        dtype = getattr(input_spec, "dtype", None)
        if spec.op == "sum":
            if dtype is not None and dtype.kind in "iu":
                return int64()
            if dtype is not None and dtype.kind == "b":
                return int64()
            if dtype is not None and dtype.kind == "f":
                return float64()
        return copy.deepcopy(input_spec)


def _python_scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    return value


def _python_type_for_spec(spec: SchemaSpec):
    if isinstance(spec, DictionarySpec):
        return str
    if isinstance(spec, b2_bool):
        return bool
    dtype = getattr(spec, "dtype", None)
    if dtype is not None:
        if dtype.kind in "iu":
            return int
        if dtype.kind == "f":
            return float
        if dtype.kind == "b":
            return bool
        if dtype.kind in "US":
            return str if dtype.kind == "U" else bytes
    return getattr(spec, "python_type", object)


def _fill_empty(data, valid, null):
    if valid is None or valid.all():
        return data
    if null is None:
        return [value if ok else None for value, ok in zip(data, valid, strict=True)]
    data[~valid] = null
    return data


def _null_output_value(spec: SchemaSpec):
    """The value to write for a group whose aggregate is missing.

    A mask-storage output column answers ``None``: nullity goes in its sidecar,
    so the result is a *real* null rather than a value standing in for one --
    which is the whole reason a group with no non-null input no longer has to
    come back as ``0`` or ``NaN`` and hope nobody reads it as data.
    """
    dtype = getattr(spec, "dtype", None)
    if getattr(spec, "uses_mask", False):
        return None
    null_value = getattr(spec, "null_value", None)
    if null_value is not None:
        return null_value
    if dtype is not None and dtype.kind == "f":
        return math.nan
    if dtype is not None and dtype.kind in "iu":
        return 0
    if dtype is not None and dtype.kind == "b":
        return False
    if dtype is not None and dtype.kind == "U":
        return ""
    if dtype is not None and dtype.kind == "S":
        return b""
    return None


# ----------------------------------------------------------------------
# Public array-oriented grouped reductions
# ----------------------------------------------------------------------


def group_reduce(keys, values=None, op: AggName = "size", *, sort: bool | None = None, dropna: bool = True):
    """Group *keys* and reduce *values* with *op*.

    This is a lower-level, array-oriented grouped reduction primitive.  It exposes
    Blosc2's optimized group-reduce kernels for one-dimensional array-like inputs,
    including NumPy arrays and :class:`blosc2.NDArray`, without requiring a
    :class:`blosc2.CTable`.

    Parameters
    ----------
    keys : array-like
        One-dimensional grouping keys.
    values : array-like, optional
        One-dimensional values to reduce.  Required for ``"count"``, ``"sum"``,
        ``"mean"``, ``"min"`` and ``"max"``.  Ignored for ``"size"``.
    op : {"size", "count", "sum", "mean", "min", "max"}, default: "size"
        Reduction operation.  ``"size"`` counts rows per group, while
        ``"count"`` counts non-NaN values per group.
    sort : bool or None, default: None
        Output group ordering.  ``True`` always sorts groups by key; ``False``
        never sorts (order is implementation dependent but deterministic for a
        given input); ``None`` (the default) sorts numeric keys.
    dropna : bool, default: True
        If true, skip NaN float keys.  If false, all NaN keys form one group.

    Returns
    -------
    groups, result : numpy.ndarray, numpy.ndarray
        Group keys and reduced values.

    Notes
    -----
    C-Blosc2 scans columns in logical row order, including across unequal
    chunk grids. Floating-point keys group signed zeros together.

    Examples
    --------
    >>> import blosc2
    >>> keys = blosc2.array([1, 2, 1, 2, 1])
    >>> values = blosc2.array([10., 20., 30., 40., 50.])
    >>> groups, sums = blosc2.group_reduce(keys, values, op="sum", sort=True)
    >>> groups
    array([1, 2])
    >>> sums
    array([90., 60.])
    """
    if op not in {"size", "count", "sum", "mean", "min", "max"}:
        raise ValueError(f"unsupported group_reduce operation {op!r}")

    keys = _group_array(keys, "keys")
    columns = [(keys, None, None, keys.dtype.kind in "fO", None, None)]
    if op != "size":
        if values is None:
            raise ValueError(f"values are required for group_reduce op {op!r}")
        values = _group_array(values, "values")
        if values.shape != keys.shape:
            raise ValueError("keys and values must have the same length")
        if op == "sum" and values.dtype.kind not in "biufcO":
            raise TypeError(f"Cannot compute {op} of {values.dtype} values")
        if op == "mean" and values.dtype.kind == "c":
            warnings.warn(
                "Casting complex values to real discards the imaginary part",
                np.exceptions.ComplexWarning,
                stacklevel=2,
            )
        if (op == "mean" and values.dtype.kind not in "biufc") or (op == "sum" and values.dtype.kind == "O"):
            raw = _NumericValues(values)
        else:
            raw = values
        columns.append((raw, None, None, raw.dtype.kind in "fO", None, None))
    order = False if sort is None and keys.dtype.kind in "US" else sort
    (groups, _), (result, valid) = blosc2.blosc2_ext._group_reduce_native(
        columns, 1, [(op, int(op != "size"))], None, order, dropna, 0
    )
    if op in ("size", "count"):
        return groups, result
    dtype = _result_dtype(keys, values, op)
    if dtype.kind in "fO":
        result = _fill_empty(result, valid, math.nan)
    return groups, result.astype(dtype, copy=False)


class _NumericValues:
    """Convert object and text inputs on demand for the legacy numeric casts."""

    dtype = np.dtype("f8")
    ndim = 1

    def __init__(self, values):
        self.values = values
        self.shape = values.shape

    def __getitem__(self, item):
        return np.asarray(self.values[item], dtype=self.dtype)


def _group_array(data, name):
    if not isinstance(data, (blosc2.NDArray, blosc2.NDField, np.ndarray)):
        data = np.asarray(data)
    if data.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array")
    return data.astype("O") if data.dtype.kind == "T" else data


def _result_dtype(keys, values, op):
    if op == "mean":
        return np.dtype("f8")
    dtype = np.dtype(values.dtype)
    if op == "sum" and dtype.kind in "biu":
        return np.dtype("i8")
    if keys.shape[0] and keys.dtype.kind in "biuf" and dtype.kind == "f":
        return np.dtype("f8")
    if keys.shape[0] and keys.dtype.kind in "biu" and dtype.kind in "biu":
        return np.dtype("i8")
    return dtype
