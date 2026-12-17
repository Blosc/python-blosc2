#######################################################################
# Copyright (c) 2019-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# This source code is licensed under a BSD-style license (found in the
# LICENSE file in the root directory of this source tree)
#######################################################################

"""Row-level validation for CTable schemas.

Provides lightweight native Python/NumPy validation for ``validate_row`` and
``validate_rows_rowwise``, plus an optional ``build_validator_model`` helper
for callers that explicitly request a Pydantic ``BaseModel``.
"""

from __future__ import annotations

import math
import re
from dataclasses import MISSING
from typing import TYPE_CHECKING, Any

import numpy as np

from blosc2.ctable_nulls import is_null_value as _null_value_matches
from blosc2.ctable_nulls import sentinel_mask
from blosc2.list_array import _coerce_struct_item, coerce_list_cell
from blosc2.schema import (
    ListSpec,
    NDArraySpec,
    StructSpec,
    _ComplexSpec,
    _NumericSpec,
)
from blosc2.schema import (
    bool as BoolSpec,
)
from blosc2.schema import (
    bytes as BytesSpec,
)
from blosc2.schema import (
    string as StringSpec,
)

if TYPE_CHECKING:
    from pydantic import BaseModel

    from blosc2.schema_compiler import CompiledColumn, CompiledSchema


def build_validator_model(schema: CompiledSchema) -> type[BaseModel]:
    """Return (and cache) a Pydantic model class for *schema*.

    Built once per schema; subsequent calls return the cached class.
    Requires the optional ``pydantic`` package.
    """
    if schema.validator_model is not None:
        return schema.validator_model

    try:
        from pydantic import Field, create_model
    except ImportError as exc:
        raise ImportError(
            "build_validator_model() requires 'pydantic'. Install it with: pip install pydantic"
        ) from exc

    field_definitions: dict[str, Any] = {}
    for col in schema.columns:
        pydantic_kwargs = col.spec.to_pydantic_kwargs()
        is_nullable = getattr(col.spec, "null_value", None) is not None or bool(
            getattr(col.spec, "nullable", False)
        )
        if isinstance(col.spec, ListSpec):
            item_type = col.spec.item_spec.python_type
            py_type = list[item_type] | None if is_nullable else list[item_type]
        else:
            py_type = col.py_type | None if is_nullable else col.py_type

        if col.default is MISSING:
            default = None if is_nullable else MISSING
            if default is MISSING:
                field_definitions[col.name] = (py_type, Field(**pydantic_kwargs))
            else:
                field_definitions[col.name] = (py_type, Field(default=default, **pydantic_kwargs))
        else:
            field_definitions[col.name] = (py_type, Field(default=col.default, **pydantic_kwargs))

    cls_name = schema.row_cls.__name__ if schema.row_cls is not None else "Unknown"
    model_cls = create_model(f"_Validator_{cls_name}", **field_definitions)
    schema.validator_model = model_cls
    return model_cls


def _is_null_value(val, null_value) -> bool:
    """Return True if *val* equals the null sentinel, handling NaN correctly."""
    return _null_value_matches(val, null_value)


def _mask_nulls(schema: CompiledSchema, row: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Replace null sentinel values with ``None`` so constraint checks are skipped.

    Nullable columns accept ``None`` regardless of ``ge``/``le``/``pattern``
    constraints.  The original sentinel is stashed in *nulled* and restored
    after validation.

    Returns (masked_row, nulled) where nulled maps column name → sentinel value.
    """
    masked = dict(row)
    nulled: dict[str, Any] = {}
    for col in schema.columns:
        nv = getattr(col.spec, "null_value", None)
        if nv is None:
            continue
        val = row.get(col.name)
        if isinstance(col.spec, NDArraySpec):
            try:
                arr = np.asarray(val, dtype=col.spec.dtype)
                is_null = arr.shape == col.spec.item_shape and bool(
                    sentinel_mask(arr, nv, item_ndim=len(col.spec.item_shape))[0]
                )
            except Exception:
                is_null = val is None
        else:
            is_null = _is_null_value(val, nv)
        if is_null:
            nulled[col.name] = val
            masked[col.name] = None
    return masked, nulled


def _coerce_int_value(col_name: str, val: Any) -> int:
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        if not math.isfinite(fval) or not fval.is_integer():
            raise ValueError(f"Column {col_name!r}: expected integer, got {val!r}")
        return int(fval)
    if isinstance(val, str):
        try:
            return int(val)
        except ValueError as exc:
            raise ValueError(f"Column {col_name!r}: expected integer, got {val!r}") from exc
    raise ValueError(f"Column {col_name!r}: expected integer, got {val!r}")


def _coerce_bool_value(col_name: str, val: Any) -> bool:
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)) and val in (0, 1):
        return bool(val)
    if isinstance(val, str):
        low = val.lower()
        if low in {"true", "1", "yes", "on", "t", "y"}:
            return True
        if low in {"false", "0", "no", "off", "f", "n"}:
            return False
    raise ValueError(f"Column {col_name!r}: expected bool, got {val!r}")


def _validate_numeric_value(col: CompiledColumn, spec: _NumericSpec, val: Any) -> int | float:
    is_int = col.py_type is int or (col.dtype is not None and col.dtype.kind in ("i", "u"))
    if is_int:
        coerced: int | float = _coerce_int_value(col.name, val)
    else:
        if isinstance(val, (str, bytes, bytearray, np.bytes_)) and not isinstance(val, str):
            raise ValueError(f"Column {col.name!r}: expected float, got {val!r}")
        try:
            coerced = float(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Column {col.name!r}: expected float, got {val!r}") from exc

    if spec.ge is not None and not (coerced >= spec.ge):
        raise ValueError(f"Column {col.name!r}: value {coerced!r} violates ge={spec.ge}")
    if spec.gt is not None and not (coerced > spec.gt):
        raise ValueError(f"Column {col.name!r}: value {coerced!r} violates gt={spec.gt}")
    if spec.le is not None and not (coerced <= spec.le):
        raise ValueError(f"Column {col.name!r}: value {coerced!r} violates le={spec.le}")
    if spec.lt is not None and not (coerced < spec.lt):
        raise ValueError(f"Column {col.name!r}: value {coerced!r} violates lt={spec.lt}")
    return coerced


def _validate_string_value(col_name: str, spec: StringSpec, val: Any) -> str:
    if isinstance(val, np.str_):
        sval = str(val)
    elif isinstance(val, str):
        sval = val
    else:
        raise ValueError(f"Column {col_name!r}: expected str, got {type(val).__name__}")

    if spec.min_length is not None and len(sval) < spec.min_length:
        raise ValueError(f"Column {col_name!r}: length {len(sval)} violates min_length={spec.min_length}")
    if spec.max_length is not None and len(sval) > spec.max_length:
        raise ValueError(f"Column {col_name!r}: length {len(sval)} violates max_length={spec.max_length}")
    if spec.pattern is not None and re.search(spec.pattern, sval) is None:
        raise ValueError(f"Column {col_name!r}: value {sval!r} does not match pattern {spec.pattern!r}")
    return sval


def _validate_bytes_value(col_name: str, spec: BytesSpec, val: Any) -> bytes:
    if isinstance(val, (bytes, bytearray, memoryview, np.bytes_)):
        bval = bytes(val)
    else:
        raise ValueError(f"Column {col_name!r}: expected bytes, got {type(val).__name__}")

    if spec.min_length is not None and len(bval) < spec.min_length:
        raise ValueError(f"Column {col_name!r}: length {len(bval)} violates min_length={spec.min_length}")
    if spec.max_length is not None and len(bval) > spec.max_length:
        raise ValueError(f"Column {col_name!r}: length {len(bval)} violates max_length={spec.max_length}")
    return bval


def _validate_column_value(col: CompiledColumn, val: Any) -> Any:
    spec = col.spec
    if isinstance(spec, _NumericSpec):
        return _validate_numeric_value(col, spec, val)
    if isinstance(spec, StringSpec):
        return _validate_string_value(col.name, spec, val)
    if isinstance(spec, BytesSpec):
        return _validate_bytes_value(col.name, spec, val)
    if isinstance(spec, BoolSpec) or col.py_type is bool:
        return _coerce_bool_value(col.name, val)
    if isinstance(spec, _ComplexSpec) or col.py_type is complex:
        try:
            return complex(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Column {col.name!r}: expected complex, got {val!r}") from exc
    if isinstance(spec, ListSpec):
        if not isinstance(val, list):
            raise ValueError(f"Column {col.name!r}: expected list, got {type(val).__name__}")
        return val
    return val


def _validate_single_row(schema: CompiledSchema, row: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(row)
    for col in schema.columns:
        if isinstance(col.spec, ListSpec) and col.name in normalized:
            normalized[col.name] = coerce_list_cell(col.spec, normalized[col.name])
        elif (
            isinstance(col.spec, StructSpec) and col.name in normalized and normalized[col.name] is not None
        ):
            normalized[col.name] = _coerce_struct_item(col.spec, normalized[col.name])

    masked_row, nulled = _mask_nulls(schema, normalized)
    result: dict[str, Any] = {}
    for col in schema.columns:
        is_nullable = getattr(col.spec, "null_value", None) is not None or bool(
            getattr(col.spec, "nullable", False)
        )
        if col.name not in masked_row:
            if col.default is not MISSING:
                result[col.name] = col.default
                continue
            if is_nullable:
                result[col.name] = None
                continue
            raise ValueError(f"Column {col.name!r}: required value is missing")

        val = masked_row[col.name]
        if val is None:
            if is_nullable or col.py_type is object:
                result[col.name] = None
                continue
            raise ValueError(f"Column {col.name!r}: None is not allowed for non-nullable column")

        result[col.name] = _validate_column_value(col, val)

    result.update(nulled)
    return result


def validate_row(schema: CompiledSchema, row: dict[str, Any]) -> dict[str, Any]:
    """Validate a single row dict and return the coerced values.

    Parameters
    ----------
    schema:
        Compiled schema for the table.
    row:
        ``{column_name: value}`` mapping for one row.

    Returns
    -------
    dict
        Validated and coerced values ready for storage.

    Raises
    ------
    ValueError
        If any constraint is violated.  The message includes the column
        name and the violated constraint.
    """
    return _validate_single_row(schema, row)


def validate_rows_rowwise(schema: CompiledSchema, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Validate a list of row dicts.  Returns a list of validated dicts.

    Parameters
    ----------
    schema:
        Compiled schema for the table.
    rows:
        List of ``{column_name: value}`` mappings.

    Raises
    ------
    ValueError
        On the first row that violates a constraint, with the row index
        and the validation error details.
    """
    result = []
    for i, row in enumerate(rows):
        try:
            validated = _validate_single_row(schema, row)
        except ValueError as exc:
            raise ValueError(f"Row {i}: {exc}") from exc
        result.append(validated)
    return result
