#######################################################################
# Copyright (c) 2019-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#######################################################################

# Avoid checking the name of type annotations at run time
from __future__ import annotations

import ast
import builtins
import concurrent.futures
import contextlib
import contextvars
import copy
import enum
import math
import operator
import os
import pathlib
import re
import sys
import threading
from abc import ABC, abstractmethod, abstractproperty
from collections import OrderedDict
from collections.abc import MutableMapping
from dataclasses import asdict, dataclass
from enum import Enum
from functools import lru_cache
from pathlib import Path
from queue import Empty, Full, Queue
from typing import TYPE_CHECKING, Any

from . import exceptions

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

import ndindex
import numpy as np

import blosc2
from blosc2 import compute_chunks_blocks
from blosc2.info import InfoReporter

from .b2objects import (
    encode_b2object_payload,
    encode_operand_reference,
    make_b2object_carrier,
    read_b2object_user_vlmeta,
    write_b2object_payload,
    write_b2object_user_vlmeta,
)
from .dsl_kernel import DSLSyntaxError
from .dsl_kernel import SourceKernel as DSLKernel
from .expression_evaluator import (
    binary_result_dtype,
    compute_typed_map,
)
from .expression_graph import (
    _NUMPY_VALUE_PROMOTION,
    arithmetic_names,
    evaluate_expression,
    evaluation_mode,
    expression_constructor,
    expression_evaluation,
    expression_method,
    expression_syntax,
    normalize_operands,
    parse_expression,
    record_expression_metadata,
    requires_numpy1_semantics,
    validate_operands,
)
from .ndarray import blocks_contiguous
from .prepared_evaluate import remember_evaluation
from .proxy_source import convert_dtype
from .utils import (
    check_smaller_shape,
    compute_smaller_slice,
    constructors,
    elementwise_funcs,
    format_expr_scalar,
    get_chunk_operands,
    get_chunks_idx,
    get_intersecting_chunks,
    infer_shape,
    linalg_attrs,
    linalg_funcs,
    npcumprod,
    npcumsum,
    populate_safe_numpy_globals,
    process_key,
    reducers,
    safe_numpy_globals,
    sliced_chunk_iter,
)

# Canonical expression text has no quoted strings or attribute names to rewrite.
_IDENTIFIER_RE = re.compile(r"\b[A-Za-z_]\w*\b")


def _int64_datetime_operands(local_dict):
    """Return `local_dict` with datetime64/timedelta64 values viewed as int64.

    Both are int64 counts underneath, so a comparison against a count is exact
    in that representation. Returns None when the substitution would not be faithful:

    * mixed units, because the counts are then on different scales (NumPy
      promotes to the finer unit instead);
    * NaT, which views as INT64_MIN and would come out as the smallest value
      rather than never comparing true.
    """
    converted = {}
    units = set()
    for key, value in local_dict.items():
        dtype = getattr(value, "dtype", None)
        # Frame locals get merged in below, so `local_dict` also carries blosc2
        # containers that cannot be reinterpreted as resident counts; leave
        # anything that is not a NumPy value alone.
        if dtype is None or dtype.kind not in "Mm" or not isinstance(value, np.ndarray | np.generic):
            converted[key] = value
            continue
        units.add(np.datetime_data(dtype)[0])
        if len(units) > 1 or np.isnat(value).any():
            return None
        converted[key] = np.asarray(value).view("i8")
    return converted if units else None


@lru_cache(maxsize=1024)
def _numpy_boolean_graph(expression):
    """Admit array-aware boolean evaluation without rewriting scalar control flow."""
    if not any(tok in expression for tok in ("and", "or", "not")):
        return None
    try:
        _, nodes = expression_syntax(expression)
        if any(
            isinstance(node, ast.BoolOp) or (isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not))
            for node in nodes
        ):
            return parse_expression(expression)
    except (SyntaxError, exceptions.UnsafeDeserializationError):
        # Trusted full-mode syntax outside the admitted graph keeps Python's
        # own control flow. No execution has occurred at this admission gate.
        pass
    return None


def _eval_numpy_expression(expression, globals_, operands):
    graph = _numpy_boolean_graph(expression) if globals_ is safe_numpy_globals else None
    if graph is not None and graph.names <= operands.keys():
        # Graph traversal stays lazy for scalars, including their operand-valued
        # and/or results. Only actual arrays select NumPy logical operations.
        return graph.evaluate(operands, numpy_bool_ops=True)
    # In trusted full mode an unbound name in an unvisited scalar branch need
    # not resolve at all. Safe-mode evaluation keeps its original binding checks.
    return evaluate_expression(expression, globals_, operands)


def _numpy_eval_datetime_aware(expression, _globals, local_dict):
    """``eval`` an expression with NumPy, reading bare numbers as datetime counts.

    NumPy refuses to compare a datetime64 against a plain number, but a string
    expression has no way to spell a datetime literal, so blosc2 reads the
    number as a count in the operand's own unit (see
    `_int64_datetime_operands`).  Only comparisons are meant by this; anything
    else keeps NumPy's error.
    """
    try:
        return _eval_numpy_expression(expression, _globals, local_dict)
    except TypeError:
        int_dict = _int64_datetime_operands(local_dict)
        if int_dict is None:
            raise
        res = _eval_numpy_expression(expression, _globals, int_dict)
        if getattr(res, "dtype", None) != np.bool_:
            raise
        return res


def evaluate_chunk(expression, local_dict=None, **kwargs):
    """Resolve the caller's names for the historical ne_evaluate alias."""
    operands = {} if local_dict is None else dict(local_dict)
    depth = kwargs.pop("_frame_depth", 0)
    optimization = kwargs.pop("optimization", kwargs.pop("_optimization", "moderate"))
    graph = parse_expression(expression)
    if graph.names - operands.keys():
        frame = sys._getframe(depth + 1)
        try:
            for name in graph.names - operands.keys():
                if name in frame.f_locals:
                    operands[name] = frame.f_locals[name]
                elif name in frame.f_globals:
                    operands[name] = frame.f_globals[name]
        finally:
            del frame
    validate_operands(operands)
    # A projected record may be present solely as the payload for a predicate.
    operands = {name: value for name, value in operands.items() if name in graph.names}
    output = kwargs.pop("out", None)
    validate_evaluate_options(kwargs)
    if any(hasattr(v, "shape") and not np.isscalar(v) for v in operands.values()):
        # This alias returns a scalar for a short circuit. Public evaluate()
        # broadcasts the same value over the shapes of all named operands.
        result = None
        if _numpy_boolean_graph(expression) is not None:
            from .native_graph import bind_boolean_root

            _, result = bind_boolean_root(ast.parse(expression, mode="eval").body, operands)
        if result is None:
            return evaluate(expression, local_dict=operands, out=output, optimization=optimization, **kwargs)
    else:
        # Scalar-only expressions are folded when building a LazyExpr.
        with np.errstate(all="ignore"):
            result = _numpy_eval_datetime_aware(expression, safe_numpy_globals, operands)
    result = np.asarray(result)
    if output is not None:
        if result is not output:
            np.copyto(output, result, casting=kwargs.get("casting", "same_kind"))
        return output
    return result


# Temporary compatibility alias; a direct alias preserves caller-scope lookup.
ne_evaluate = evaluate_chunk


# Define empty ndindex tuple for function defaults
NDINDEX_EMPTY_TUPLE = ndindex.Tuple()

# All the dtypes that are supported by the expression evaluator
dtype_symbols = {
    "int8": np.int8,
    "int16": np.int16,
    "int32": np.int32,
    "int64": np.int64,
    "uint8": np.uint8,
    "uint16": np.uint16,
    "uint32": np.uint32,
    "uint64": np.uint64,
    "float16": np.float16,
    "float32": np.float32,
    "float64": np.float64,
    "complex64": np.complex64,
    "complex128": np.complex128,
    "bool": np.bool_,
    "str": np.str_,
    "bytes": np.bytes_,
    "i1": np.int8,
    "i2": np.int16,
    "i4": np.int32,
    "i8": np.int64,
    "u1": np.uint8,
    "u2": np.uint16,
    "u4": np.uint32,
    "u8": np.uint64,
    "f4": np.float32,
    "f8": np.float64,
    "c8": np.complex64,
    "c16": np.complex128,
    "b1": np.bool_,
    "S": np.str_,
    "V": np.bytes_,
}
blosc2_funcs = constructors + linalg_funcs + elementwise_funcs + reducers
# functions that have to be evaluated before chunkwise lazyexpr machinery
eager_funcs = linalg_funcs + reducers + ["slice"] + ["." + attr for attr in linalg_attrs]
functions = blosc2_funcs
_constructor_call_patterns = {name: re.compile(rf"\b{re.escape(name)}\s*\(") for name in constructors}
_any_constructor_call_pattern = re.compile(
    rf"\b(?:{'|'.join(re.escape(name) for name in constructors)})\s*\("
)


def _restore_code_unit_shuffle(cparams: blosc2.CParams, dtype) -> None:
    """Give SHUFFLE the code-unit width that constructing a CParams erases.

    Left to itself, ``blosc2.uninit()`` shuffles a ``<U`` array by 4 bytes --
    the UCS4 code unit -- which for text groups the (mostly zero) high bytes of
    every codepoint together.  ``CParams`` defaults ``filters_meta`` to all
    zeros, meaning "shuffle by the whole item", so merely passing a ``CParams``
    to set something unrelated silently scatters characters across the slot
    instead.  That cost 3.2x on the compressed result of every string
    expression: 2.01 MB against 0.63 for the same bytes.

    Only touches an entry the caller left at 0, and only for ``U``.
    """
    if getattr(dtype, "kind", None) != "U":
        return
    for i, filt in enumerate(cparams.filters):
        if filt == blosc2.Filter.SHUFFLE and cparams.filters_meta[i] == 0:
            cparams.filters_meta[i] = 4


_INITIAL_COMPUTE_CODEC = blosc2.cparams_dflts["codec"]
_INITIAL_COMPUTE_CLEVEL = blosc2.cparams_dflts["clevel"]
_INITIAL_COMPUTE_FILTERS = blosc2.cparams_dflts["filters"]
_INITIAL_COMPUTE_FILTER_VALUES = tuple(_INITIAL_COMPUTE_FILTERS)
_INITIAL_COMPUTE_ACTIVE_FILTERS = tuple(
    f for f in _INITIAL_COMPUTE_FILTER_VALUES if f != blosc2.Filter.NOFILTER
)
_INHERITABLE_COMPUTE_CODECS = frozenset(
    {
        blosc2.Codec.BLOSCLZ,
        blosc2.Codec.LZ4,
        blosc2.Codec.LZ4HC,
        blosc2.Codec.ZLIB,
        blosc2.Codec.ZSTD,
    }
)
_INHERITABLE_COMPUTE_FILTERS = frozenset(
    {
        blosc2.Filter.SHUFFLE,
        blosc2.Filter.BITSHUFFLE,
        blosc2.Filter.DELTA,
        blosc2.Filter.BYTEDELTA,
    }
)


def _collect_compute_ndarrays(values, ndarrays, seen):
    """Collect underlying NDArray operands; return False if any non-NDArray array is present."""
    for value in values:
        if value is None or isinstance(value, (bool, int, float, complex, str, bytes, np.generic)):
            continue
        obj_id = id(value)
        if obj_id in seen:
            continue
        seen.add(obj_id)
        if isinstance(value, blosc2.NDArray):
            ndarrays.append(value)
        elif isinstance(value, LazyExpr):
            if not _collect_compute_ndarrays(value.operands.values(), ndarrays, seen):
                return False
        elif isinstance(value, LazyUDF):
            if not _collect_compute_ndarrays(value.inputs, ndarrays, seen):
                return False
        elif isinstance(value, LazyArray) and hasattr(value, "inputs") and isinstance(value.inputs, dict):
            if not _collect_compute_ndarrays(value.inputs.values(), ndarrays, seen):
                return False
        else:
            return False
    return True


def inherited_operand_cparams(operands, output_dtype):
    """Return safe compression parameters inherited from uniform NDArray operands.

    Returns ``None`` when defaults should apply: global ``blosc2.cparams_dflts``
    were customized, the output dtype is non-numeric or differs in kind from an
    operand, operands are non-uniform or include non-NDArray arrays, or any
    operand uses ``clevel == 0``, dictionaries, or a lossy/non-standard codec
    or filter.
    """
    if output_dtype is None:
        return None
    output_dtype = np.dtype(output_dtype)
    if output_dtype.kind not in "iufc":
        return None
    global_filters = blosc2.cparams_dflts["filters"]
    if (
        blosc2.cparams_dflts["codec"] != _INITIAL_COMPUTE_CODEC
        or blosc2.cparams_dflts["second_codec"] is not None
        or blosc2.cparams_dflts["clevel"] != _INITIAL_COMPUTE_CLEVEL
        or global_filters is not _INITIAL_COMPUTE_FILTERS
        or tuple(global_filters) != _INITIAL_COMPUTE_FILTER_VALUES
    ):
        return None
    ndarrays = []
    if not _collect_compute_ndarrays(operands, ndarrays, set()) or not ndarrays:
        return None
    common = None
    for arr in ndarrays:
        if arr.dtype.kind != output_dtype.kind:
            return None
        cp = arr.cparams
        if cp.clevel <= 0 or cp.use_dict or cp.codec not in _INHERITABLE_COMPUTE_CODECS:
            return None
        active_filters = tuple(f for f in cp.filters if f != blosc2.Filter.NOFILTER)
        if not all(f in _INHERITABLE_COMPUTE_FILTERS for f in active_filters):
            return None
        candidate = (cp.codec, cp.second_codec, cp.clevel, active_filters)
        if common is None:
            common = candidate
        elif candidate != common:
            return None
    if common == (_INITIAL_COMPUTE_CODEC, None, _INITIAL_COMPUTE_CLEVEL, _INITIAL_COMPUTE_ACTIVE_FILTERS):
        return None
    codec, second_codec, clevel, active_filters = common
    return {
        "codec": codec,
        "second_codec": second_codec,
        "clevel": clevel,
        "filters": list(active_filters),
    }


def _resolve_lazyudf_cparams(self_kwargs, call_kwargs, inputs, dtype):
    has_explicit = self_kwargs.get("cparams") is not None or call_kwargs.get("cparams") is not None
    merged = self_kwargs.get("cparams") or {}
    merged = asdict(merged) if isinstance(merged, blosc2.CParams) else dict(merged)
    override = call_kwargs.get("cparams") or {}
    override = asdict(override) if isinstance(override, blosc2.CParams) else override
    merged.update(override)
    if merged:
        # Only when something was actually asked for: passing an empty dict
        # still materializes CParams' defaults, whose all-zero filters_meta
        # overrides the dtype-aware shuffle width (4 for <U, the UCS4 code
        # unit) that the container would otherwise pick for itself.
        return merged
    if not has_explicit and self_kwargs.get("out") is None and call_kwargs.get("out") is None:
        return inherited_operand_cparams(inputs, dtype)
    return None


def _has_constructor_call(expression: str, constructor: str) -> bool:
    return _constructor_call_patterns[constructor].search(expression) is not None


def _has_any_constructor_call(expression: str) -> bool:
    return _any_constructor_call_pattern.search(expression) is not None


def _find_constructor_call(expression: str, constructor: str) -> re.Match | None:
    return _constructor_call_patterns[constructor].search(expression)


relational_ops = ["==", "!=", "<", "<=", ">", ">="]
# Arithmetic whose result dtype NumPy defines specially for datetime operands
_datetime_binops = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.truediv,
    "//": operator.floordiv,
    "%": operator.mod,
}
logical_ops = ["&", "|", "^", "~"]
not_complex_ops = ["maximum", "minimum", "<", "<=", ">", ">="]
funcs_2args = (
    "arctan2",
    "contains",
    "pow",
    "power",
    "nextafter",
    "copysign",
    "hypot",
    "logaddexp",
    "maximum",
    "minimum",
    "startswith",
    "endswith",
)


def get_expr_globals(expression):
    """Build a dictionary of functions needed for evaluating the expression."""
    if evaluation_mode() == "safe":
        parse_expression(expression)
        return {"blosc2": blosc2}
    _globals = {"np": np, "blosc2": blosc2, "nan": math.nan, "inf": math.inf}
    # Only check for functions that actually appear in the expression.
    for func in functions:
        if func in expression:
            if hasattr(blosc2, func):
                _globals[func] = getattr(blosc2, func)
            else:
                try:
                    _globals[func] = safe_numpy_globals[func]
                except KeyError as e:
                    raise AttributeError(f"Function {func} not found in blosc2 or numpy") from e

    # Lazily support bare numpy calls not covered by the Blosc2 function list.
    populate_safe_numpy_globals(expression)
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        return _globals
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        func = node.func.id
        if func in _globals:
            continue
        if hasattr(blosc2, func):
            _globals[func] = getattr(blosc2, func)
        elif func in safe_numpy_globals:
            _globals[func] = safe_numpy_globals[func]

    return _globals


if not hasattr(enum, "member"):
    # copy-pasted from Lib/enum.py
    class MyMember:
        """
        Forces item to become an Enum member during class creation.
        """

        def __init__(self, value):
            self.value = value
else:
    MyMember = enum.member  # only available after python 3.11


class ReduceOp(Enum):
    """
    Available reduce operations.
    """

    # wrap as enum.member so that Python doesn't treat some funcs
    # as class methods (rather than Enum members)
    SUM = MyMember(np.add)
    PROD = MyMember(np.multiply)
    MEAN = MyMember(np.mean)
    STD = MyMember(np.std)
    VAR = MyMember(np.var)
    # Computing a median from partial results is not straightforward because the median
    # is a positional statistic, which means it depends on the relative ordering of all
    # the data points. Unlike statistics such as the sum or mean, you can't compute a median
    # from partial results without knowing the entire dataset, and this is way too expensive
    # for arrays that cannot typically fit in-memory (e.g. disk-based NDArray).
    # MEDIAN = np.median
    MAX = MyMember(np.maximum)
    MIN = MyMember(np.minimum)
    ANY = MyMember(np.any)
    ALL = MyMember(np.all)
    ARGMAX = MyMember(np.argmax)
    ARGMIN = MyMember(np.argmin)
    CUMULATIVE_SUM = MyMember(npcumsum)
    CUMULATIVE_PROD = MyMember(npcumprod)


class LazyArrayEnum(Enum):
    """
    Available LazyArrays.
    """

    Expr = 0
    UDF = 1


class LazyArrayVLMeta(MutableMapping):
    """User metadata attached to a LazyArray."""

    def __init__(self, lazyarr: LazyArray):
        self.lazyarr = lazyarr

    def __getitem__(self, key):
        return self.lazyarr._get_user_vlmeta()[key]

    def __setitem__(self, key, value):
        data = self.lazyarr._get_user_vlmeta()
        data[key] = value
        self.lazyarr._sync_user_vlmeta()

    def __delitem__(self, key):
        data = self.lazyarr._get_user_vlmeta()
        del data[key]
        self.lazyarr._sync_user_vlmeta()

    def __iter__(self):
        return iter(self.lazyarr._get_user_vlmeta())

    def __len__(self):
        return len(self.lazyarr._get_user_vlmeta())

    def getall(self):
        return self.lazyarr._get_user_vlmeta().copy()

    def __repr__(self):
        return repr(self.getall())

    def __str__(self):
        return str(self.getall())


class LazyArray(ABC, blosc2.Operand):
    """Base class for lazy array expressions that compute data on demand."""

    def _get_user_vlmeta(self) -> dict[str, Any]:
        if not hasattr(self, "_vlmeta_user"):
            self._vlmeta_user = {}
        return self._vlmeta_user

    def _set_user_vlmeta(self, metadata: dict[str, Any], *, sync: bool = True) -> None:
        self._vlmeta_user = dict(metadata)
        if sync:
            self._sync_user_vlmeta()

    def _sync_user_vlmeta(self) -> None:
        array = getattr(self, "array", None)
        if array is not None:
            write_b2object_user_vlmeta(array, self._get_user_vlmeta())

    @property
    def attrs(self):
        """User attributes; the recommended alias for :attr:`vlmeta`.

        Shares the existing metadata storage and access rules without filtering keys.
        """
        return self.vlmeta

    @property
    def vlmeta(self) -> LazyArrayVLMeta:
        """User variable-length metadata for this LazyArray."""
        if not hasattr(self, "_vlmeta_proxy"):
            self._vlmeta_proxy = LazyArrayVLMeta(self)
        return self._vlmeta_proxy

    def __enter__(self) -> LazyArray:
        """Enter a context manager and return this lazy array."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        """Exit a context manager.

        Lazy arrays do not currently keep explicit closeable resources, so this
        is a logical no-op kept for API consistency with :func:`blosc2.open`.
        """
        return False

    @abstractmethod
    def argsort(self, order: str | list[str] | None = None) -> blosc2.LazyArray:
        """
        Return an :ref:`LazyArray` containing the positions selected by self.

        The LazyArray must be of bool dtype (e.g. a condition).

        Parameters
        ----------
        order: str, list of str, optional
            Specifies which fields to compare first, second, etc. A single
            field can be specified as a string. Not all fields need to be
            specified, only the ones by which the array is to be sorted.

        Returns
        -------
        out: :ref:`LazyArray`
            The positions of the :ref:`LazyArray` self that are True.
        """
        pass

    @abstractmethod
    def sort(self, order: str | list[str] | None = None) -> blosc2.LazyArray:
        """
        Return a sorted :ref:`LazyArray`.

        This is only valid for LazyArrays with structured dtypes.

        Parameters
        ----------
        order: str, list of str, optional
            Specifies which fields to compare first, second, etc. A single
            field can be specified as a string. Not all fields need to be
            specified, only the ones by which the array is to be sorted.

        Returns
        -------
        out: :ref:`LazyArray`
            A sorted :ref:`LazyArray`.
        """
        pass

    @abstractmethod
    def compute(
        self,
        item: slice | list[slice] | None = None,
        fp_accuracy: blosc2.FPAccuracy | None = None,
        **kwargs: Any,
    ) -> blosc2.NDArray:
        """
        Return a :ref:`NDArray` containing the evaluation of the :ref:`LazyArray`.

        Parameters
        ----------
        item: slice, list of slices, optional
            If provided, item is used to slice the operands *prior* to computation; not to retrieve specified slices of
            the evaluated result. This difference between slicing operands and slicing the final expression
            is important when reductions or a where clause are used in the expression.

        fp_accuracy: :class:`blosc2.FPAccuracy`, optional
            Specifies the floating-point accuracy to be used during computation.
            By default, :attr:`blosc2.FPAccuracy.DEFAULT` is used.

        kwargs: Any, optional
            Keyword arguments that are supported by the :func:`empty` constructor.
            These arguments will be set in the resulting :ref:`NDArray`.
            When ``cparams`` is omitted (and global ``blosc2.cparams_dflts``
            codec/clevel/filters are unchanged), numeric outputs whose
            ``NDArray`` operands all share the same ``dtype.kind`` and a
            uniform lossless ``(codec, clevel, filters)`` setting (with
            ``clevel > 0`` and ``use_dict=False``) inherit that
            ``(codec, clevel, filters)`` triple; other parameters such as
            ``typesize``, ``blocksize``, ``filters_meta``, and ``nthreads``
            are chosen for the output array.
            Additionally, the following special kwargs are supported:

            - ``eval_kwargs`` (dict): for :ref:`LazyExpr`, override the expression
              evaluation options supplied to :func:`lazyexpr` for this call.
              ``ne_args`` is a compatibility alias; do not pass both names.

            - ``strict_miniexpr`` (bool) disables automatic JS selection for
              compatibility kernels on WebAssembly. Native execution errors
              always propagate without retrying the operation.

            - ``jit`` (bool | None): enable (``True``) or disable (``False``) JIT compilation
              of the expression via miniexpr. None inherits :ref:`JITOptions` defaults.
              With built-in defaults, JIT is only used
              for DSL kernels; plain expressions are evaluated by the bytecode interpreter.
              Setting ``jit=True`` requests auto-lift of plain expressions into DSL
              kernels. Native JIT is best effort: compilation/allocation/loading
              failures use the interpreter quietly. See :ref:`JITOptions`.

            - ``jit_backend`` (str | None): select the JIT compiler backend.  Valid
              values are ``"tcc"`` (bundled Tiny C Compiler), ``"cc"`` (system C
              compiler, e.g. gcc or clang), and ``"js"`` (transpile the DSL kernel to
              JavaScript in Pyodide). Pyodide runs prepared Menudet kernels
              through the interpreter by default. Request ``"js"`` for a
              supported floating-point source kernel. An explicit JS request
              raises on other platforms.

            - ``BLOSC_ME_JIT`` environment variable: when set to ``"1"``, ``"true"``,
              ``"on"``, ``"tcc"``, or ``"cc"``, it forces ``jit=True`` and overrides
              ``jit`` on paths calling ``LazyExpr.compute()``. Setting it to
              ``"tcc"`` or ``"cc"`` additionally overrides ``jit_backend``. It is
              not a universal constructor/LazyUDF override, and ``"0"`` does not
              disable JIT. Use ``ME_DSL_JIT=0`` to disable miniexpr runtime JIT.

            - ``BLOSC_ME_JIT_TRACE=1`` prints execution diagnostics for authored kernels.

        Returns
        -------
        out: :ref:`NDArray`
            A :ref:`NDArray` containing the result of evaluating the
            :ref:`LazyUDF` or :ref:`LazyExpr`.

        Notes
        -----
        * If self is a LazyArray from an udf, the kwargs used to store the resulting
          array will be the ones passed to the constructor in :func:`lazyudf` (except the
          `urlpath`) updated with the kwargs passed when calling this method.

        Examples
        --------
        >>> import blosc2
        >>> import numpy as np
        >>> dtype = np.float64
        >>> shape = [3, 3]
        >>> size = shape[0] * shape[1]
        >>> a = np.linspace(0, 5, num=size, dtype=dtype).reshape(shape)
        >>> b = np.linspace(0, 5, num=size, dtype=dtype).reshape(shape)
        >>> #  Convert numpy arrays to Blosc2 arrays
        >>> a1 = blosc2.asarray(a)
        >>> b1 = blosc2.asarray(b)
        >>> # Perform the mathematical operation
        >>> expr = a1 + b1
        >>> output = expr.compute()
        >>> f"Result of a + b (lazy evaluation): {output[:]}"
        Result of a + b (lazy evaluation):
                    [[ 0.    1.25  2.5 ]
                    [ 3.75  5.    6.25]
                    [ 7.5   8.75 10.  ]]
        """
        pass

    @abstractmethod
    def __getitem__(self, item: int | slice | Sequence[slice]) -> np.ndarray:
        """
        Return a numpy.ndarray containing the evaluation of the :ref:`LazyArray`.

        Parameters
        ----------
        item: int, slice or sequence of slices
            If provided, item is used to slice the operands *prior* to computation; not to retrieve specified slices of
            the evaluated result. This difference between slicing operands and slicing the final expression
            is important when reductions or a where clause are used in the expression.

        Returns
        -------
        out: np.ndarray
            An array with the data containing the evaluated slice.

        Examples
        --------
        >>> import blosc2
        >>> import numpy as np
        >>> dtype = np.float64
        >>> shape = [30, 4]
        >>> size = shape[0] * shape[1]
        >>> a = np.linspace(0, 10, num=size, dtype=dtype).reshape(shape)
        >>> b = np.linspace(0, 10, num=size, dtype=dtype).reshape(shape)
        >>> #  Convert numpy arrays to Blosc2 arrays
        >>> a1 = blosc2.asarray(a)
        >>> b1 = blosc2.asarray(b)
        >>> # Perform the mathematical operation
        >>> expr = a1 + b1  # LazyExpr expression
        >>> expr[3]
        [2.01680672 2.18487395 2.35294118 2.5210084 ]
        >>> expr[2:4]
        [[1.34453782 1.51260504 1.68067227 1.8487395 ]
        [2.01680672 2.18487395 2.35294118 2.5210084 ]]
        """
        pass

    @abstractmethod
    def save(self, **kwargs: Any) -> None:
        """
        Save the :ref:`LazyArray` on disk.

        Parameters
        ----------
        kwargs: Any, optional
            Keyword arguments that are supported by the :func:`empty` constructor.
            The `urlpath` must always be provided.

        Returns
        -------
        out: None

        Notes
        -----
        * All the operands of the LazyArray must be Python scalars, or :class:`blosc2.Array` objects.
        * If an operand is a :ref:`Proxy`, keep in mind that Python-Blosc2 will only be able to reopen it as such
          if its source is a :ref:`SChunk`, :ref:`NDArray` or a :ref:`C2Array` (see :func:`blosc2.open` notes
          section for more info). A :ref:`RemoteArray` is persisted as its
          portable source descriptor rather than embedding its carrier cache.
        * This is currently only supported for :ref:`LazyExpr` and :ref:`LazyUDF`
          (including internally normalized source kernels).
        * User metadata can be attached via :attr:`vlmeta`. For in-memory LazyArrays
          this stays in memory; for persisted LazyArrays it is serialized and restored
          on reopen.

        Examples
        --------
        >>> import blosc2
        >>> import numpy as np
        >>> dtype = np.float64
        >>> shape = [3, 3]
        >>> size = shape[0] * shape[1]
        >>> a = np.linspace(0, 5, num=size, dtype=dtype).reshape(shape)
        >>> b = np.linspace(0, 5, num=size, dtype=dtype).reshape(shape)
        >>> # Define file paths for storing the arrays
        >>> a1 = blosc2.asarray(a, urlpath='a_array.b2nd', mode='w')
        >>> b1 = blosc2.asarray(b, urlpath='b_array.b2nd', mode='w')
        >>> # Perform the mathematical operation to create a LazyExpr expression
        >>> expr = a1 + b1
        >>> # Save the LazyExpr to disk
        >>> expr.save(urlpath='lazy_array.b2nd', mode='w')
        >>> # Open and load the LazyExpr from disk
        >>> disk_expr = blosc2.open('lazy_array.b2nd', mode='r')
        >>> disk_expr[:2]
        [[0.   1.25 2.5 ]
        [3.75 5.   6.25]]
        """
        pass

    # Provide a way to serialize the LazyArray
    def to_cframe(self) -> bytes:
        """
        Compute LazyArray and convert to cframe.

        Returns
        -------
        out: bytes
            The buffer containing the serialized :ref:`NDArray` instance.
        """
        return self.compute().to_cframe()

    @abstractproperty
    def chunks(self) -> tuple[int]:
        """
        Return :ref:`LazyArray` chunks.
        """
        pass

    @abstractproperty
    def blocks(self) -> tuple[int]:
        """
        Return :ref:`LazyArray` blocks.
        """
        pass

    def get_chunk(self, nchunk):
        """Get the `nchunk` of the expression, evaluating only that one."""
        # Create an empty array with the chunkshape and dtype; this is fast
        shape = self.shape
        chunks = self.chunks
        # Calculate the shape of the (chunk) slice_ (especially at the end of the array)
        chunks_idx, _ = get_chunks_idx(shape, chunks)
        coords = tuple(np.unravel_index(nchunk, chunks_idx))
        slice_ = tuple(
            slice(c * s, min((c + 1) * s, shape[i]))
            for i, (c, s) in enumerate(zip(coords, chunks, strict=True))
        )
        loc_chunks = tuple(s.stop - s.start for s in slice_)
        out = blosc2.empty(shape=self.chunks, dtype=self.dtype, chunks=self.chunks, blocks=self.blocks)
        if loc_chunks == self.chunks:
            self.compute(item=slice_, out=out)
        else:
            _slice_ = tuple(slice(0, s) for s in loc_chunks)
            out[_slice_] = self.compute(item=slice_)
        return out.schunk.get_chunk(0)


def convert_inputs(inputs):
    if not inputs or len(inputs) == 0:
        return []
    inputs_ = []
    for obj in inputs:
        # CTable Column — unwrap to the backing NDArray so shape and identity match.
        with contextlib.suppress(AttributeError):
            obj = obj._raw_col
        if not isinstance(obj, np.ndarray | blosc2.Operand) and not np.isscalar(obj):
            try:
                obj = blosc2.SimpleProxy(obj)
            except Exception:
                print(
                    "Inputs not being np.ndarray, Array or Python scalar objects"
                    " should be convertible to SimpleProxy."
                )
                raise
        inputs_.append(obj)
    return inputs_


def compute_broadcast_shape(arrays):
    """
    Returns the shape of the outcome of an operation with the input arrays.
    """
    # When dealing with UDFs, one can arrive params that are not arrays
    shapes = [arr.shape for arr in arrays if hasattr(arr, "shape") and arr is not np]
    return np.broadcast_shapes(*shapes) if shapes else None


def _jit_from_env(jit, jit_backend):
    """Apply BLOSC_ME_JIT environment variable to jit/jit_backend defaults."""
    env_jit = os.environ.get("BLOSC_ME_JIT", "")
    if not env_jit:
        return jit, jit_backend
    env_jit_lower = env_jit.lower()
    # Env var always wins over both jit= and jit_backend= for easy CLI experimentation.
    if env_jit_lower in ("1", "true", "on", "tcc", "cc"):
        jit = True
    if env_jit_lower in ("tcc", "cc"):
        jit_backend = env_jit_lower
    return jit, jit_backend


# Define the patterns for validation
validation_patterns = [
    r"[\;]",  # Flow control characters
    r"(^|[^\w])__[\w]+__($|[^\w])",  # Dunder methods
    r"\.\b(?!real|imag|T|mT|(\d*[eE]?[+-]?\d+)|(\d*[eE]?[+-]?\d+j)|\d*j\b|(sum|prod|min|max|std|mean|var|any|all|where)"
    r"\s*\([^)]*\)|[a-zA-Z_]\w*\s*\([^)]*\))",  # Attribute patterns
]

# Compile the blacklist regex
_blacklist_re = re.compile("|".join(validation_patterns))

# Define valid method names
valid_methods = {
    "sum",
    "prod",
    "min",
    "max",
    "std",
    "mean",
    "var",
    "any",
    "all",
    "where",
    "reshape",
    "slice",
}
valid_methods |= {"int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"}
valid_methods |= {"float32", "float64", "complex64", "complex128"}
valid_methods |= {"bool", "str", "bytes"}
valid_methods |= {
    name for name in dir(blosc2.NDArray) if not name.startswith("_")
}  # allow attributes and methods


def validate_expr(expr: str) -> None:
    """
    Validate expression for forbidden syntax and valid method names.

    Parameters
    ----------
    expr : str
        The expression to validate.

    Returns
    -------
    None
    """
    if evaluation_mode() == "safe":
        parse_expression(expr)
        return
    # Remove whitespace and skip quoted strings
    no_whitespace = re.sub(r"\s+", "", expr)
    skip_quotes = re.sub(r"(\'[^\']*\')", "", no_whitespace)

    # Check for forbidden patterns
    forbiddens = _blacklist_re.search(skip_quotes)
    if forbiddens is not None:
        raise ValueError(f"'{expr}' is not a valid expression.")

    # Check for invalid characters not covered by the tokenizer
    invalid_chars = re.compile(r"[^\w\s+\-*/%()[].,=<>!&|~^]")
    if invalid_chars.search(skip_quotes) is not None:
        invalid_chars = invalid_chars.findall(skip_quotes)
        raise ValueError(f"Expression {expr} contains invalid characters: {invalid_chars}")

    # Check for invalid method names
    method_calls = re.findall(r"\.\b(\w+)\s*\(", skip_quotes)
    for method in method_calls:
        if method not in valid_methods:
            raise ValueError(f"Invalid method name: {method}")


def extract_and_replace_slices(expr, operands):
    """
    Return new expression and operands with op.slice(...) replaced by temporary operands.
    """
    # Copy shapes and operands
    shapes = {k: () if not hasattr(v, "shape") else v.shape for k, v in operands.items()}
    new_ops = operands.copy()  # copy dictionary

    # Parse the expression
    tree = ast.parse(expr, mode="eval")

    # Mapping of AST nodes to new variable names
    replacements = {}

    class SliceCollector(ast.NodeTransformer):
        def visit_Call(self, node):
            # Recursively visit children first
            self.generic_visit(node)

            # Detect method calls: obj.slice(...)
            if isinstance(node.func, ast.Attribute) and node.func.attr == "slice":
                obj = node.func.value

                # If the object is already replaced, keep the replacement
                base_name = None
                if isinstance(obj, ast.Name):
                    base_name = obj.id
                elif isinstance(obj, ast.Call) and obj in replacements:
                    base_name = replacements[obj]["base_var"]

                # Build the full slice chain expression as a string
                full_expr = ast.unparse(node)

                # Create a new temporary variable
                new_var = f"o{len(new_ops)}"

                # Infer shape
                try:
                    shape = infer_shape(full_expr, shapes)
                except Exception as e:
                    print(f"Shape inference failed for {full_expr}: {e}")
                    shape = ()

                # Determine dtype
                dtype = new_ops[base_name].dtype if base_name else None

                # Create placeholder array
                if isinstance(new_ops[base_name], blosc2.NDArray):
                    new_op = blosc2.ones((1,) * len(shape), dtype=dtype)
                else:
                    new_op = np.ones((1,) * len(shape), dtype=dtype)

                new_ops[new_var] = new_op
                shapes[new_var] = shape

                # Record replacement
                replacements[node] = {"new_var": new_var, "base_var": base_name}

                # Replace the AST node with the new variable
                return ast.Name(id=new_var, ctx=ast.Load())

            return node

    # Transform the AST
    transformer = SliceCollector()
    new_tree = transformer.visit(tree)
    ast.fix_missing_locations(new_tree)

    # Convert back to expression string
    new_expr = ast.unparse(new_tree)

    return new_expr, new_ops


def get_expr_operands(expression: str) -> set:
    """
    Given an expression in string form, return its operands.

    Parameters
    ----------
    expression : str
        The expression in string form.

    Returns
    -------
    set
        A set of operands found in the expression.
    """

    class OperandVisitor(ast.NodeVisitor):
        def __init__(self):
            self.operands = set()
            self.function_names = set()

        def visit_Name(self, node):
            if node.id == "np":
                # Skip NumPy namespace (e.g. np.int8, which will be treated separately)
                return
            if node.id not in self.function_names and node.id not in dtype_symbols:
                self.operands.add(node.id)
            self.generic_visit(node)

        def visit_Call(self, node):
            if isinstance(node.func, ast.Name):
                self.function_names.add(node.func.id)
            self.generic_visit(node)

    tree = ast.parse(expression)
    visitor = OperandVisitor()
    visitor.visit(tree)
    return set(visitor.operands)


def conserve_functions(  # noqa: C901
    expression: str,
    operands_old: dict[str, blosc2.Array],
    operands_new: dict[str, blosc2.Array],
    *,
    tree=None,
) -> tuple[str, dict[str, blosc2.Array]]:
    """
    Given an expression in string form, return its operands.

    Parameters
    ----------
    expression : str
        The expression in string form.

    operands_old: dict[str : blosc2.ndarray | blosc2.LazyExpr]
        Dict of operands from expression prior to eval.

    operands_new: dict[str : blosc2.ndarray | blosc2.LazyExpr]
        Dict of operands from expression after eval.
    Returns
    -------
    newexpression
        A modified string expression with the functions/constructors conserved and
        true operands rebased and written in o- notation.
    newoperands
        Dict of the set of rebased operands.
    """

    operand_to_key = {id(v): k for k, v in operands_new.items()}
    for k, v in operands_old.items():  # extend operands_to_key with old operands
        if isinstance(
            v, blosc2.LazyExpr
        ):  # unroll operands in LazyExpr (only necessary when have reduced a lazyexpr)
            d = v.operands
        else:
            d = {k: v}
        for newk, newv in d.items():
            try:
                operand_to_key[id(newv)]
            except KeyError:
                newk = (
                    f"o{len(operands_new)}" if newk in operands_new else newk
                )  # possible that names coincide
                operand_to_key[id(newv)] = newk
                operands_new[newk] = newv

    class OperandVisitor(ast.NodeVisitor):
        def __init__(self):
            self.operandmap = {}
            self.operands = {}
            self.opcounter = 0
            self.function_names = set()

        def update_func(self, localop):
            k = operand_to_key[id(localop)]
            if k not in self.operandmap:
                newkey = f"o{self.opcounter}"
                self.operands[newkey] = operands_new[k]
                self.operandmap[k] = newkey
                self.opcounter += 1
                return newkey
            else:
                return self.operandmap[k]

        def visit_Name(self, node):
            if node.id in {"np", "numpy", "blosc2"}:  # Registered namespaces are not operands
                return
            if node.id in self.function_names:  # Skip function names
                return
            elif node.id in operands_old or node.id not in dtype_symbols:
                if node.id in ("nan", "inf") and node.id not in operands_old:
                    return  # non-finite float literal, not an operand
                localop = operands_old[node.id]
                if isinstance(localop, blosc2.LazyExpr):
                    newexpr = localop.expression
                    for (
                        opname,
                        v,
                    ) in localop.operands.items():  # expression operands already in terms of basic operands
                        # add illegal character ; to track changed operands and not overwrite later
                        newopname = ";" + self.update_func(v)
                        newexpr = re.sub(
                            rf"(?<=\s){opname}|(?<=\(){opname}", newopname, newexpr
                        )  # replace with newopname
                    # remove all instances of ; as all changes completed
                    node.id = newexpr.replace(";", "")
                else:
                    node.id = self.update_func(localop)
            self.generic_visit(node)

        def visit_Call(self, node):
            if isinstance(
                node.func, ast.Name
            ):  # visits Call first, then Name, so don't increment operandcounter yet
                self.function_names.add(node.func.id)
            self.generic_visit(node)

    if tree is None:
        tree = ast.parse(expression)
    else:
        # Renaming must not mutate syntax shared by other expressions or threads.
        def clone(node):
            if isinstance(node, ast.AST):
                return type(node)(**{name: clone(value) for name, value in ast.iter_fields(node)})
            if isinstance(node, list):
                return [clone(value) for value in node]
            return node

        tree = clone(tree)
    visitor = OperandVisitor()
    visitor.visit(tree)
    newexpression, newoperands = ast.unparse(tree), visitor.operands
    return newexpression, newoperands


def convert_to_slice(expression):
    """
    Takes expression and converts all instances of [] to .slice(....)

    Parameters
    ----------
    expression: str

    Returns
    -------
    new_expr : str
    """

    new_expr = ""
    skip_to_char = 0
    for i, expr_i in enumerate(expression):
        if i < skip_to_char:
            continue
        if expr_i == "[":
            k = expression[i:].find("]")  # start checking from after [
            slice_convert = expression[i : i + k + 1]  # include [ and ]
            try:
                slicer = parse_expression(f"a{slice_convert}").root[2]
                # Build the slice tuple directly without indexing an actual array.
                from .expression_graph import evaluate_index

                slicer = evaluate_index(slicer)
                slicer = (slicer,) if not isinstance(slicer, tuple) else slicer  # standardise to tuple
                if any(isinstance(el, str) for el in slicer):  # handle fields
                    raise ValueError("Cannot handle fields for slicing lazy expressions.")
                slicer = str(slicer)
                # use slice so that lazyexpr uses blosc arrays internally
                # (and doesn't decompress according to getitem syntax)
                new_expr += f".slice({slicer})"
                skip_to_char = i + k + 1
                continue
            except Exception:
                pass
        new_expr += expr_i  # if slice_convert is e.g. a list, not a slice, do nothing
    return new_expr


class TransformNumpyCalls(ast.NodeTransformer):
    def __init__(self):
        self.replacements = {}
        self.tmp_counter = 0

    def visit_Call(self, node):
        # Check if the call is a numpy type-casting call
        if (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in ["np", "numpy"]
            and isinstance(node.args[0], ast.Constant)
        ):
            # Create a new temporary variable name
            tmp_var = f"tmp{self.tmp_counter}"
            self.tmp_counter += 1

            # Evaluate the type-casting call to create the new variable's value
            numpy_type = getattr(np, node.func.attr)
            self.replacements[tmp_var] = numpy_type(node.args[0].value)

            # Replace the call node with a variable node
            return ast.copy_location(ast.Name(id=tmp_var, ctx=ast.Load()), node)
        return self.generic_visit(node)


def extract_numpy_scalars(expr: str):
    # Parse the expression into an AST
    tree = ast.parse(expr, mode="eval")

    # Transform the AST
    transformer = TransformNumpyCalls()
    transformed_tree = transformer.visit(tree)

    # Generate the modified expression
    transformed_expr = ast.unparse(transformed_tree)

    return transformed_expr, transformer.replacements


def _isscalar(arr):
    return np.isscalar(arr) or (hasattr(arr, "shape") and arr.shape == ())


def validate_inputs(inputs: dict, out=None, reduce=False) -> tuple:  # noqa: C901
    """Validate the inputs for the expression."""
    if not inputs:
        if out is None:
            raise ValueError(
                "You really want to pass at least one input or one output for building a LazyArray."
                " Maybe you want blosc2.empty() instead?"
            )
        if isinstance(out, blosc2.NDArray):
            return out.shape, out.chunks, out.blocks, True
        else:
            return out.shape, None, None, True

    raw_inputs = [input_ for input_ in inputs.values() if (input_ is not np and not _isscalar(input_))]
    if not raw_inputs:
        # Scalar-only expressions have scalar output shape but can use miniexpr
        return (), None, None, True

    # This will raise an exception if the input shapes are not compatible
    shape = compute_broadcast_shape(raw_inputs)

    if not all(np.array_equal(shape, input.shape) for input in raw_inputs):
        # If inputs have different shapes (other than scalars), we cannot take the fast path
        return shape, None, None, False

    # More checks specific to NDArray inputs
    # NDInputs are either non-SimpleProxy with chunks or are SimpleProxy with src having chunks
    NDinputs = [
        input
        for input in raw_inputs
        if (hasattr(input, "chunks") and not isinstance(input, blosc2.SimpleProxy))
        or (isinstance(input, blosc2.SimpleProxy) and hasattr(input.src, "chunks"))
    ]
    if not NDinputs:
        # All inputs are NumPy arrays, so we cannot take the fast path
        if raw_inputs and hasattr(raw_inputs[0], "shape"):
            shape = raw_inputs[0].shape
        else:
            shape = None
        return shape, None, None, False

    # Check if we can take the fast path
    # For this we need that the chunks and blocks for all inputs (and a possible output)
    # are the same
    fast_path = True
    first_input = NDinputs[0]
    # Check the out NDArray (if present) first
    if isinstance(out, blosc2.NDArray) and not reduce:
        if first_input.shape != out.shape:
            return None, None, None, False
        if first_input.chunks != out.chunks:
            fast_path = False
        if first_input.blocks != out.blocks:
            fast_path = False
        if 0 in out.chunks:  # fast_eval has zero division error for 0 shapes
            fast_path = False
    # Then, the rest of the operands
    for input_ in NDinputs:
        if first_input.chunks != input_.chunks:
            fast_path = False
        if first_input.blocks != input_.blocks:
            fast_path = False
        if 0 in input_.chunks:  # fast_eval has zero division error for 0 shapes
            fast_path = False

    return first_input.shape, first_input.chunks, first_input.blocks, fast_path


def is_full_slice(item):
    """Check whether the slice represented by item is a full slice."""
    if item == ():
        # This is the case when the user does not pass any slice in compute() method
        return True
    if isinstance(item, tuple):
        return all((isinstance(i, slice) and i == slice(None, None, None)) or i == Ellipsis for i in item)
    elif isinstance(item, int | bool):
        return False
    else:
        return item in (slice(None, None, None), Ellipsis)


def do_slices_intersect(slice1: list | tuple, slice2: list | tuple) -> bool:
    """
    Check whether two slices intersect.

    Parameters
    ----------
    slice1: list of slices
        The first slice
    slice2: list of slices
        The second slice

    Returns
    -------
    bool
        Whether the slices intersect
    """

    # Pad the shorter slice list with full slices (:)
    while len(slice1) < len(slice2):
        slice1.append(slice(None))
    while len(slice2) < len(slice1):
        slice2.append(slice(None))

    # Check each dimension for intersection
    for s1, s2 in zip(slice1, slice2, strict=True):
        if s1 is Ellipsis or s2 is Ellipsis:
            return True
        if s1.start >= s2.stop:
            return False
        if s1.stop <= s2.start:
            return False

    return True


def get_chunk(arr, info, nchunk):
    reduc, low_mem, chunks_idx = info

    if low_mem:
        # We don't want to uncompress the chunk, so keep it compressed and
        # decompress it just before execution.  This is normally slower, but
        # can be useful in scarce memory situations.
        return arr.schunk.get_chunk(nchunk)

    # First check if the chunk is a special zero chunk.
    # Using lazychunks is very effective here because we only need to read the header.
    if reduc:
        # Reductions can treat zero scalars as zero chunks
        chunk = arr.schunk.get_lazychunk(nchunk)
        special = blosc2.SpecialValue((chunk[31] & 0x70) >> 4)
        if special == blosc2.SpecialValue.ZERO:
            return np.zeros((), dtype=arr.dtype)

    shape, chunks = arr.shape, arr.chunks
    coords = tuple(np.unravel_index(nchunk, chunks_idx))
    slice_ = tuple(
        # slice(c * s, min((c + 1) * s, shape))  # uncomment to make code hang here
        slice(c * s, min((c + 1) * s, shape[i]))
        for i, (c, s) in enumerate(zip(coords, chunks, strict=True))
    )
    return arr[slice_]


def _stoppable_put(queue, item, stop):
    """Put *item* into the bounded *queue*, giving up when *stop* gets set.

    Returns False when aborted, so the producer can exit instead of blocking
    forever on a queue whose consumer is gone.
    """
    while not stop.is_set():
        try:
            queue.put(item, timeout=0.1)
            return True
        except Full:
            continue
    return False


def read_chunks_worker(arrs, info, queue, stop):
    """Read the chunks of all operands concurrently and feed them into *queue*.

    For each chunk index, the reads are submitted to a thread pool (one task per
    operand) so that file reads and decompression overlap; the bounded queue in
    :func:`sync_read_chunks` provides the prefetch ahead of the consumer.
    """
    shape, chunks_ = arrs[0].shape, arrs[0].chunks
    max_workers = max(1, min(len(arrs), int(getattr(blosc2, "nthreads", 1) or 1)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        my_chunk_iter = range(arrs[0].schunk.nchunks)
        if len(info) == 4:
            if info[-1] is not None:
                my_chunk_iter = sliced_chunk_iter(chunks_, (), shape, axis=info[-1], nchunk=True)
            info = info[:3]
        for i, nchunk in enumerate(my_chunk_iter):
            futures = [executor.submit(get_chunk, arr, info, nchunk) for arr in arrs]
            # result() keeps operand order and propagates the first exception raised
            if not _stoppable_put(queue, (i, [future.result() for future in futures]), stop):
                return

    _stoppable_put(queue, None, stop)  # signal the end of the chunks


def sync_read_chunks(arrs, info):
    queue_size = 2  # maximum number of chunks in the queue
    queue = Queue(maxsize=queue_size)
    # Signals the producer to bail out when the consumer goes away (e.g. an
    # exception during evaluation closes this generator early); without it,
    # the producer can block forever on a full queue and deadlock the
    # thread.join() below during generator finalization.
    stop = threading.Event()
    worker_exc = None

    def _run_reader():
        nonlocal worker_exc
        try:
            read_chunks_worker(arrs, info, queue, stop)
        except BaseException as exc:
            worker_exc = exc
            _stoppable_put(queue, None, stop)

    # Start the file reading in a separate thread
    thread = threading.Thread(target=_run_reader)
    thread.start()

    try:
        # Read the chunks synchronously from the queue
        while True:
            try:
                chunks = queue.get(timeout=1)  # Wait for the next chunk
                if chunks is None:  # End of chunks
                    if worker_exc is not None:
                        raise worker_exc
                    break
                yield chunks
            except Empty:
                if not thread.is_alive():
                    if worker_exc is not None:
                        raise worker_exc from None
                    break
                continue
    finally:
        stop.set()
        thread.join()


def read_nchunk(arrs, info):
    with contextlib.closing(sync_read_chunks(arrs, info)) as reader:
        for _, chunks in reader:
            yield chunks


@dataclass
class _ChunkReadState:
    """Own one callback traversal, including nested invocations."""

    iterator: Any = None

    def close(self):
        iterator, self.iterator = self.iterator, None
        if iterator is not None:
            iterator.close()


_chunk_read_state = contextvars.ContextVar("chunk_read_state", default=None)


def _chunk_buffers(operands, shape, chunks):
    """Reusable chunk-sized buffers for the NDArray operands of `shape` and `chunks` whose
    decompressed chunks are C-order.

    That is the case when blocks are C-contiguous runs of their chunk (as with the default
    partitions), so a plain decompress_chunk() gives the (padded) chunk, and is cheaper than a
    slice read.
    """
    return {
        key: np.empty(value.chunks, dtype=value.dtype)
        for key, value in operands.items()
        if isinstance(value, blosc2.NDArray)
        and value.ndim > 0
        and value.shape == shape
        and value.chunks == chunks
        and 0 not in value.blocks
        and blocks_contiguous(value.chunks, value.blocks)
    }


def fill_chunk_operands(
    operands,
    slice_,
    chunks_,
    full_chunk,
    nchunk,
    iter_disk,
    chunk_operands,
    reduc=False,
    axis=None,
    chunk_buffers=None,
):
    """Retrieve the chunk operands for evaluating an expression.

    This function provides an optimized path for full chunks and a slower path for partial chunks.
    Operands with a buffer in `chunk_buffers` (see `_chunk_buffers`) get their chunk decompressed
    into it, whether the chunk is full or not.
    """
    if iter_disk:
        # Use an environment variable to control the memory usage
        low_mem = os.environ.get("BLOSC_LOW_MEM", False)
        # This method is only useful when all operands are NDArray and shows better
        # performance only when at least one of them is persisted on disk
        state = _chunk_read_state.get()
        if state is None:
            raise RuntimeError("Persisted chunk reads require an invocation-local reader")
        iter_chunks = state.iterator
        if iter_chunks is None:
            # Initialize the iterator for reading the chunks
            # Take any operand (all should have the same shape and chunks)
            arr = next(iter(operands.values()))
            chunks_idx, _ = get_chunks_idx(arr.shape, arr.chunks)
            info = (reduc, low_mem, chunks_idx, axis)
            iter_chunks = read_nchunk(list(operands.values()), info)
            state.iterator = iter_chunks
        # Run the asynchronous file reading function from a synchronous context
        chunks = next(iter_chunks)

        for i, (key, value) in enumerate(operands.items()):
            # The reader already returns valid-shaped edge chunks (or scalar
            # zeros for reductions). Do not decompress edge chunks a second time.
            chunk_operands[key] = chunks[i] if not low_mem else value[slice_]
        return

    # Get the starts and stops for the slice
    starts = [s.start if s.start is not None else 0 for s in slice_]
    stops = [s.stop if s.stop is not None else sh for s, sh in zip(slice_, chunks_, strict=True)]

    for key, value in operands.items():
        if np.isscalar(value):
            chunk_operands[key] = value
            continue
        if value.shape == ():
            chunk_operands[key] = value[()]
            continue
        buf = chunk_buffers.get(key) if chunk_buffers else None
        if buf is not None:
            value.schunk.decompress_chunk(nchunk, buf)
            chunk_operands[key] = buf if full_chunk else buf[tuple(slice(0, n) for n in chunks_)]
            continue
        if not isinstance(value, blosc2.NDArray):
            chunk_operands[key] = value[slice_]
            continue

        # Read valid-shaped edge chunks directly too. General __getitem__ adds
        # key/metadata processing that this scheduler has already performed.
        if key not in chunk_operands or chunks_ != chunk_operands[key].shape:
            chunk_operands[key] = np.empty(chunks_, dtype=value.dtype)
        value.get_slice_numpy(chunk_operands[key], (starts, stops))


def _apply_jit_backend_pragma(expression: str, inputs: dict, jit_backend: str | None) -> str:
    # Author-written pragmas are authoritative. Python's synthesized pragma is
    # only a local default and must not override the native environment policy.
    if "# me:compiler=" in expression:
        return expression
    if jit_backend is None:
        return expression
    if jit_backend == "js":
        # "js" is handled earlier (DSL kernels -> JS bridge); it never carries a C pragma.
        return expression
    if jit_backend not in ("tcc", "cc"):
        raise ValueError("jit_backend must be one of: None, 'tcc', 'cc', 'js'")

    env_backend = os.environ.get("ME_DSL_JIT_COMPILER", "").strip().lower()
    if env_backend in ("tcc", "cc"):
        jit_backend = env_backend

    pragma = f"# me:compiler={jit_backend}\n"
    stripped = "\n".join(
        line for line in expression.splitlines() if not line.lstrip().startswith("#")
    ).lstrip()
    if stripped.startswith("def "):
        return pragma + expression
    params = ", ".join(k for k, v in inputs.items() if hasattr(v, "dtype"))
    return f"{pragma}def __me_auto({params}):\n    return {expression}"


def _is_dsl_kernel_expression(expression) -> bool:
    return isinstance(expression, DSLKernel) and expression.dsl_source is not None


def _as_js_udf(expression, shape=None):
    """For jit_backend="js": transpile a DSL kernel to JS and return a plain per-block
    callable (so the normal UDF path runs it). Browser/Pyodide only.

    *shape* (the whole-array output shape) is forwarded to the transpiler so kernels using
    index/shape symbols can reconstruct global coordinates per block."""
    if not _is_dsl_kernel_expression(expression):
        raise ValueError('jit_backend="js" requires a compatibility DSLKernel')
    if not blosc2.IS_WASM:
        raise RuntimeError('jit_backend="js" is only available under WebAssembly/Pyodide')
    from .dsl_js import js_kernel

    return js_kernel(expression, shape=shape)


def _js_dtypes_ok(operands, kwargs) -> bool:
    """True only if the JS bridge (which computes in float64) is safe for these operands.

    The output dtype must be floating: integer/complex *output* goes to miniexpr (the bridge
    can't reproduce integer division/overflow/truncation semantics, and float64 can't hold
    int64 exactly). Smaller integer inputs are exactly representable in float64,
    but 64-bit integer inputs must stay on miniexpr: comparisons can retain their
    integer precision even with a float output. Complex inputs are rejected
    (the bridge is real-only)."""
    dt = kwargs.get("dtype")
    if dt is None:
        # Inferred output: only safe when all operands are float (so the output is float too).
        return all(np.issubdtype(op.dtype, np.floating) for op in operands.values() if hasattr(op, "dtype"))
    if not np.issubdtype(np.dtype(dt), np.floating):
        return False
    return all(
        np.issubdtype(op.dtype, np.floating)
        or (np.issubdtype(op.dtype, np.integer) and op.dtype.itemsize < 8)
        for op in operands.values()
        if hasattr(op, "dtype")
    )


def _trace_js_backend(expression):
    """Trace the JS bridge before it enters the UDF callback path."""
    if blosc2.jit_config.trace_enabled() or os.environ.get("BLOSC_ME_JIT_TRACE", "").lower() in (
        "1",
        "true",
        "on",
    ):
        source = getattr(expression, "dsl_source", None) or expression
        expr_short = str(source)[:120].replace("\n", " ")
        stream = sys.stderr if blosc2.jit_config.trace_enabled() else sys.stdout
        print(f"[blosc2] engine=js expr={expr_short}", file=stream, flush=True)


def _maybe_js_backend(expression, jit, jit_backend, reduce_args, operands, kwargs, shape=None):
    """Resolve the JS backend for a DSL kernel.

    - ``jit_backend="js"`` (explicit): transpile to the JS bridge, or raise if it can't.
    - ``jit_backend=None`` under WebAssembly, unless ``jit=False``: *prefer* JS (it is a
      JIT too, and the fastest one here) for transpilable float DSL kernels, silently
      falling back to miniexpr for anything it can't do (non-float dtypes, reductions, or
      unsupported DSL constructs).  ``jit=True`` and ``jit=None`` both prefer JS; only
      ``jit=False`` (interpreter), ``strict_miniexpr=True``, or an explicit ``jit_backend``
      opts out.

    *shape* is the whole-array output shape, forwarded to the transpiler for kernels that
    use index/shape symbols (``_i0``/``_n0``/``_flat_idx``); without it such kernels fall
    back to miniexpr.

    Returns ``(expression, jit, jit_backend)`` — expression becomes a plain per-block
    callable when JS is chosen, else everything passes through unchanged.
    """
    if jit_backend == "js":
        if reduce_args:
            raise ValueError('jit_backend="js" does not support reductions')
        out_dtype = kwargs.get("dtype")
        if out_dtype is not None and not np.issubdtype(np.dtype(out_dtype), np.floating):
            # The JS bridge computes in float64 and cannot reproduce integer/complex output
            # semantics (division/overflow/truncation); keep those on miniexpr.
            raise ValueError(
                'jit_backend="js" requires a floating-point output dtype '
                f"(got {np.dtype(out_dtype)}); drop jit_backend to use miniexpr"
            )
        bridge = _as_js_udf(expression, shape)
        _trace_js_backend(expression)
        return bridge, None, None
    prefer_js = (
        jit is not False  # jit=True/None prefer the best JIT (js); only jit=False forces interpreter
        and jit_backend is None
        and not kwargs.get("strict_miniexpr")  # explicit strict_miniexpr=True keeps miniexpr
        and blosc2.IS_WASM
        and _is_dsl_kernel_expression(expression)
        and operands  # at least one operand: the zero-input DSL path stays on miniexpr
        and not reduce_args
        and _js_dtypes_ok(operands, kwargs)
    )
    if not prefer_js:
        return expression, jit, jit_backend
    try:
        bridge = _as_js_udf(expression, shape)  # transpiles; raises on any unsupported construct
    except Exception:
        return expression, jit, jit_backend  # fall back to miniexpr, no regression
    _trace_js_backend(expression)
    return bridge, None, None


def _named_numeric_scalar(value):
    """Preserve strong dtypes and nonfinite Python floats without embedding their repr."""
    if type(value) is float:
        return not math.isfinite(value)
    if not isinstance(value, np.generic) and getattr(value, "shape", None) != ():
        return False
    dtype = getattr(value, "dtype", None)
    return dtype is not None and convert_dtype(dtype).kind in "biufc"


def fast_eval(  # noqa: C901
    expression: Callable[[tuple, np.ndarray, tuple[int]], None],
    operands: dict,
    getitem: bool,
    **kwargs,
) -> blosc2.NDArray | np.ndarray:
    """Run a Python callback over inputs with a common chunk grid."""
    out = kwargs.pop("_output", None)
    owned_output = False
    kwargs.pop("fp_accuracy", None)
    kwargs.pop("strict_miniexpr", None)
    _in_place = kwargs.pop("in_place", None)
    dtype = kwargs.pop("dtype", None)
    requested_shape = kwargs.pop("shape", None)
    if isinstance(out, blosc2.NDArray):
        # If 'out' has been passed, and is a NDArray, use it as the base array
        basearr = out
    elif isinstance(out, np.ndarray) and not any(hasattr(o, "chunks") for o in operands.values()):
        # If 'out' is a NumPy array, create a NDArray with the same shape and dtype
        basearr = blosc2.empty(out.shape, dtype=out.dtype, **kwargs)
    else:
        # Otherwise, find the operand with the 'chunks' attribute and the longest shape
        operands_with_chunks = [o for o in operands.values() if hasattr(o, "chunks")]
        if operands_with_chunks and any(arr.chunks != () for arr in operands_with_chunks):
            basearr = max(operands_with_chunks, key=lambda x: len(x.shape))
        else:
            if requested_shape is None:
                raise ValueError("Cannot infer output shape without operands; pass `shape` explicitly")
            if dtype is None:
                raise ValueError("Cannot infer output dtype without operands; pass `dtype` explicitly")
            basearr = blosc2.empty(
                requested_shape,
                dtype=dtype,
                chunks=kwargs.get("chunks"),
                blocks=kwargs.get("blocks"),
            )

    # Get the shape of the base array
    shape = basearr.shape
    chunks = kwargs.pop("chunks", None)
    if chunks is None:
        chunks = basearr.chunks
    blocks = kwargs.pop("blocks", None)
    if blocks is None:
        blocks = basearr.blocks
    # Check whether the partitions are behaved
    behaved = blosc2.are_partitions_behaved(shape, chunks, blocks)

    # Check that all operands are NDArray for fast path
    all_ndarray = all(isinstance(value, blosc2.NDArray) and value.shape != () for value in operands.values())
    # Check that there is some NDArray that is persisted in the disk
    any_persisted = any(
        (isinstance(value, blosc2.NDArray) and value.shape != () and value.schunk.urlpath is not None)
        for value in operands.values()
    )
    if not blosc2.IS_WASM:
        iter_disk = all_ndarray and any_persisted
    else:
        # WebAssembly does not support threading, so we cannot use the iter_disk option
        iter_disk = False

    if blosc2.jit_config.trace_enabled() or os.environ.get("BLOSC_ME_JIT_TRACE", "").lower() in (
        "1",
        "true",
        "on",
    ):
        expr_short = str(expression)[:120].replace("\n", " ")
        stream = sys.stderr if blosc2.jit_config.trace_enabled() else sys.stdout
        print(f"[blosc2] engine=python-udf expr={expr_short}", file=stream, flush=True)

    chunk_operands = {}
    chunk_buffers = None if iter_disk else _chunk_buffers(operands, shape, chunks)
    # Check which chunks intersect with _slice
    all_chunks = get_intersecting_chunks((), shape, chunks)  # if _slice is (), returns all chunks
    for nchunk, chunk_slice in enumerate(all_chunks):
        cslice = chunk_slice.raw
        offset = tuple(s.start for s in cslice)  # offset for the udf
        chunks_ = tuple(s.stop - s.start for s in cslice)

        full_chunk = chunks_ == chunks  # slice is same as chunk
        fill_chunk_operands(
            operands,
            cslice,
            chunks_,
            full_chunk,
            nchunk,
            iter_disk,
            chunk_operands,
            # Partial chunks keep their contiguous slice reads, which UDFs may rely on
            chunk_buffers=chunk_buffers if full_chunk else None,
        )

        if out is None:
            # We can enter here when using any of the compute() or __getitem__() methods
            if getitem:
                out = np.empty(shape, dtype=dtype)
            else:
                out = blosc2.empty(shape, chunks=chunks, blocks=blocks, dtype=dtype, **kwargs)
                owned_output = type(out) is blosc2.NDArray and out.urlpath is None

        if _in_place:
            expression(tuple(chunk_operands.values()), out, offset=offset)
            continue
        result = np.empty(chunks_, dtype=out.dtype)
        expression(tuple(chunk_operands.values()), result, offset=offset)
        if getitem or isinstance(out, np.ndarray):
            out[cslice] = result
        else:
            if behaved and result.shape == chunks_ and result.dtype == out.dtype:
                # Fast path only works for results that are full chunks
                out.schunk.update_data(nchunk, result, copy=False)
            elif (
                owned_output
                and type(result) is np.ndarray
                and result.shape == chunks_
                and result.dtype == out.dtype
                and result.flags.c_contiguous
            ):
                # Fresh private outputs have no user indexes/aliases to refresh
                # or invalidate. Avoid general assignment's proxy construction
                # and repeated storage-policy inference for every chunk.
                out.set_slice((offset, tuple(s.stop for s in cslice)), result)
            else:
                out[cslice] = result

    return out


def slices_eval(  # noqa: C901
    expression: Callable[[tuple, np.ndarray, tuple[int]], None],
    operands: dict,
    getitem: bool,
    _slice=NDINDEX_EMPTY_TUPLE,
    shape=None,
    **kwargs,
) -> blosc2.NDArray | np.ndarray:
    """Apply a callback to intersections of the selected region and the output grid."""
    out: blosc2.NDArray | None = kwargs.pop("_output", None)
    chunks = kwargs.get("chunks")
    kwargs.pop("strict_miniexpr", None)
    kwargs.pop("fp_accuracy", None)
    dtype = kwargs.pop("dtype", None)
    _in_place = kwargs.pop("in_place", False)
    shape_slice = None
    need_final_slice = False

    # keep orig_slice
    _slice = _slice.raw
    orig_slice = _slice

    # Compute the shape and chunks of the output array, including broadcasting
    if shape is None:  # lazyudf provides shape kwarg
        shape = compute_broadcast_shape(operands.values())

    if _slice != ():
        # Check whether _slice contains an integer, or any step that are not None or 1
        if any((isinstance(s, int)) for s in _slice):
            need_final_slice = True
        _slice = tuple(slice(i, i + 1, 1) if isinstance(i, int) else i for i in _slice)
        # shape_slice in general not equal to final shape:
        # dummy dims (due to ints) will be dealt with by taking final_slice
        shape_slice = ndindex.ndindex(_slice).newshape(shape)
    if out is not None:
        shape_ = shape_slice if shape_slice is not None else shape
        if shape_ != out.shape and not _in_place:
            raise ValueError("Provided output shape does not match the slice shape.")

    if chunks is None:  # Guess chunk shape
        # Either out, or operand with `chunks`, can be used to get the chunks
        operands_ = [o for o in operands.values() if hasattr(o, "chunks") and o.shape == shape]
        if out is not None and hasattr(out, "chunks"):
            chunks = out.chunks
        elif len(operands_) > 0:
            # Use the first operand with chunks to get the necessary chunking information
            chunks = operands_[0].chunks
        else:
            # Typically, we enter here when using UDFs, and out is a NumPy array.
            # Use operands to get the shape and chunks
            # operand will be a 'fake' NDArray just to get the necessary chunking information
            chunks = blosc2.empty(shape, dtype=dtype).chunks

    # Iterate over the operands and get the chunks
    chunk_operands = {}
    # Check which chunks intersect with _slice (handles zero chunks internally)
    intersecting_chunks = get_intersecting_chunks(
        _slice, shape, chunks
    )  # if _slice is (), returns all chunks
    for chunk_slice in intersecting_chunks:
        cslice = chunk_slice.raw
        if cslice != () and _slice != ():
            # get intersection of chunk and target
            cslice = step_handler(cslice, _slice)
        offset = tuple(s.start for s in cslice)  # offset for the udf
        cslice_shape = tuple(s.stop - s.start for s in cslice)
        # get local index of part of out that is to be updated
        cslice_subidx = (
            ndindex.ndindex(cslice).as_subindex(_slice).raw
        )  # in the case _slice=(), just gives cslice

        get_chunk_operands(operands, cslice, chunk_operands, shape)

        if out is None:
            shape_ = shape_slice if shape_slice is not None else shape
            out = np.empty(shape_, dtype=dtype) if getitem else blosc2.empty(shape_, dtype=dtype, **kwargs)
        if _in_place:
            expression(tuple(chunk_operands.values()), out, offset=offset)
        else:
            result = np.empty(cslice_shape, dtype=out.dtype)
            expression(tuple(chunk_operands.values()), result, offset=offset)
            out[cslice_subidx] = result

    if need_final_slice:
        axes = tuple(i for i, index in enumerate(orig_slice) if isinstance(index, int))
        if isinstance(out, np.ndarray):
            out = np.squeeze(out, axis=axes)
        else:
            out = out.squeeze(axes)
    return out


def slices_eval_getitem(
    expression: Callable,
    operands: dict,
    _slice=NDINDEX_EMPTY_TUPLE,
    **kwargs,
) -> np.ndarray:
    """Invoke a Python callback once when the complete selection fits in memory."""
    out: np.ndarray | None = kwargs.pop("_output", None)
    _in_place = kwargs.pop("in_place", False)
    dtype = kwargs.pop("dtype", None)
    shape = kwargs.pop("shape", None)
    if shape is None:
        if out is None:
            # Compute the shape and chunks of the output array, including broadcasting
            shape = compute_broadcast_shape(operands.values())
        else:
            shape = out.shape

    # compute the shape of the output array
    _slice = _slice.raw
    _slice_bcast = tuple(slice(i, i + 1) if isinstance(i, int) else i for i in _slice)
    slice_shape = ndindex.ndindex(_slice_bcast).newshape(shape)  # includes dummy dimensions

    # A UDF writes into an output of slice_shape, which keeps the integer-indexed
    # axes as length 1; slicing its operands with the raw index would drop those
    # axes and leave the kernel unable to write its result (e.g. `udf[:, 0]` on a
    # 2-dim array: operand (10,) into output (10, 1)). Plain expressions keep
    # the raw index; their result no longer carries an explicit UDF destination.

    # Get the slice of each operand
    slice_operands = {}
    for key, value in operands.items():
        if np.isscalar(value):
            slice_operands[key] = value
            continue
        if value.shape == ():
            slice_operands[key] = value[()]
            continue
        if check_smaller_shape(value.shape, shape, slice_shape, _slice_bcast):
            # We need to fetch the part of the value that broadcasts with the operand
            smaller_slice = compute_smaller_slice(shape, value.shape, _slice_bcast)
            slice_operands[key] = value[smaller_slice]
            continue

        slice_operands[key] = value[_slice_bcast]

    # Evaluate the expression using slices of operands
    offset = tuple(0 if s is None else s.start for s in _slice_bcast)
    if _in_place:
        expression(tuple(slice_operands.values()), out, offset=offset)
        return out
    result = np.empty(slice_shape, dtype=dtype)
    expression(tuple(slice_operands.values()), result, offset=offset)
    if out is None:
        return result
    out[_slice] = result
    return out


def _drop_indexed_axes(result, shape, item):
    """Reshape a ``__getitem__`` result to the shape NumPy would have produced.

    Evaluation keeps integer-indexed axes as length 1 so that kernels always
    see the array's own ndim; NumPy drops them.  Squeezing every length-1 axis
    instead also ate ones the index kept, so ask NumPy for the answer:
    ``broadcast_to`` has zero strides and allocates nothing, which makes its
    shape algebra -- Ellipsis, ``None``, negative indices and all -- free.

    See e.g. examples/ndarray/animated_plot.py
    """
    if not (isinstance(item, int) or (hasattr(item, "__iter__") and any(isinstance(i, int) for i in item))):
        return result
    try:
        newshape = np.broadcast_to(np.empty((), dtype=bool), shape)[item].shape
    except IndexError:
        # `item` does not describe `shape` at all: a full reduction consumes the
        # index while slicing its operands (see `_slice_operands_for_eager`), so
        # by now the result is 0-d and there is nothing left to drop.
        return result
    # A where() result is filtered, so its length is data-dependent and `shape`
    # says nothing about it; leave those alone.
    return result.reshape(newshape) if math.prod(newshape) == result.size else result


def _slice_operands_for_eager(operands, item):
    """Slice operands prior to eager evaluation of a full-reduction expression.

    A full reduction (e.g. ``mean(a + b)``) yields a 0-d result, so there is
    nothing to slice in it; slice the operands first instead, e.g.
    ``lazyexpr("mean(a + b)")[:10]`` means ``mean((a + b)[:10])`` (issue #457).

    An operand that only broadcasts cannot take `item` verbatim -- it has fewer
    axes than the expression, or length-1 ones the index would overrun -- so it
    gets the matching slice of itself instead.
    """
    sliceable = {
        key: value
        for key, value in operands.items()
        if not np.isscalar(value) and hasattr(value, "__getitem__") and hasattr(value, "shape")
    }
    if not sliceable:
        return operands
    # The broadcast-slice machinery below pairs each entry of the index with one
    # axis, so it only understands entries that keep an axis.  An integer or a
    # fancy component (array, list, mask) does not, and every operand then has
    # to take the index verbatim -- correct whenever the operands share a shape,
    # and NumPy's own error when one of them only broadcasts.
    if isinstance(item, tuple) and not all(isinstance(i, slice) or i is Ellipsis or i is None for i in item):
        return {key: value[item] if key in sliceable else value for key, value in operands.items()}
    shape = np.broadcast_shapes(*(value.shape for value in sliceable.values()))
    _slice = ndindex.ndindex(item).expand(shape).raw
    slice_shape = ndindex.ndindex(_slice).newshape(shape)

    sliced = {}
    for key, value in operands.items():
        if key not in sliceable:
            sliced[key] = value
        elif check_smaller_shape(value.shape, shape, slice_shape, _slice):
            sliced[key] = value[compute_smaller_slice(shape, value.shape, _slice)]
        else:
            sliced[key] = value[item]
    return sliced


def _reduction_axis(axis):
    if axis is None or type(axis) is int:
        return axis
    if isinstance(axis, (tuple, list)):
        return tuple(map(operator.index, axis))
    return operator.index(axis)


def _store_reduction(result, storage, kwargs):
    if storage and kwargs.get("out") is None and np.ndim(result):
        return blosc2.asarray(result, **storage)
    return result


def infer_reduction_dtype(dtype, operation):
    # It may change in the future, but mostly array-api compliant
    my_float = np.result_type(
        dtype, np.float32 if dtype in (np.float32, np.complex64) else blosc2.DEFAULT_FLOAT
    )
    if operation in {ReduceOp.SUM, ReduceOp.PROD, ReduceOp.CUMULATIVE_SUM, ReduceOp.CUMULATIVE_PROD}:
        if np.issubdtype(dtype, np.bool_):
            return np.int64
        if np.issubdtype(dtype, np.unsignedinteger):
            return np.result_type(dtype, np.uint64)
        return np.result_type(dtype, np.int64 if np.issubdtype(dtype, np.integer) else my_float)
    elif operation in {ReduceOp.MEAN, ReduceOp.STD, ReduceOp.VAR}:
        return my_float
    elif operation in {ReduceOp.MIN, ReduceOp.MAX}:
        return dtype
    elif operation in {ReduceOp.ANY, ReduceOp.ALL}:
        return np.bool_
    elif operation in {ReduceOp.ARGMAX, ReduceOp.ARGMIN}:
        return np.int64
    else:
        raise ValueError(f"Unsupported operation: {operation}")


def step_handler(cslice, _slice):
    out = ()
    for s1, s2 in zip(cslice, _slice, strict=True):
        s1start, s1stop = s1.start, s1.stop
        s2start, s2stop, s2step = s2.start, s2.stop, s2.step
        # assume s1step = 1
        newstart = builtins.max(s1start, s2start)
        newstop = builtins.min(s1stop, s2stop)
        rem = (newstart - s2start) % s2step
        if rem != 0:  # only pass through here if s2step is not 1
            newstart += s2step - rem
            # true_stop = start + n*step + 1 -> stop = start + n * step + 1 + residual
            # so n = (stop - start - 1) // step
            newstop = newstart + (newstop - newstart - 1) // s2step * s2step + 1
        out += (slice(newstart, newstop, s2step),)
    return out


def check_reopened_output(operands, out, urlpath=None):
    """Separate handles can cache conflicting chunk offsets for the same file."""
    if isinstance(out, blosc2.NDArray):
        urlpath = out.urlpath
    if urlpath is None or not os.path.exists(urlpath):
        return
    for source in operands.values():
        if isinstance(source, blosc2.NDField):
            source = source.ndarr
        if isinstance(source, LazyExpr):
            check_reopened_output(source.operands, out, urlpath)
        if not isinstance(source, blosc2.NDArray) or source is out or source.urlpath is None:
            continue
        if source.urlpath == urlpath or os.path.samefile(source.urlpath, urlpath):
            raise ValueError("out refers to the same persisted array through a separate handle")


def _validate_chunked_eval_inputs(operands: dict, out, shape) -> bool:
    if operands:
        _, _, _, fast_path = validate_inputs(operands, out)
        return fast_path
    if shape is None and out is None:
        raise ValueError(
            "For UDFs with no inputs, provide `shape` (or an output array) to indicate result shape"
        )
    return False


@blosc2.jit_config.jit_execution
def chunked_eval(
    expression: Callable[[tuple, np.ndarray, tuple[int]], None], operands: dict, item=(), **kwargs
):
    """Schedule an explicit Python UDF or JavaScript bridge over its input grids."""
    reader = _ChunkReadState()
    token = _chunk_read_state.set(reader)
    try:
        # standardise slice to be ndindex.Tuple
        item = () if item == slice(None, None, None) else item
        item = item if isinstance(item, tuple) else (item,)
        item = tuple(
            slice(s.start, s.stop, 1 if s.step is None else s.step) if isinstance(s, slice) else s
            for s in item
        )
        item = ndindex.ndindex(item)
        shape = kwargs.pop("shape", None)
        if item.raw != () and shape is not None:
            item = item.expand(shape)  # converts to standard tuple form

        getitem = kwargs.pop("_getitem", False)
        out = kwargs.get("_output")
        # Execution policy for miniexpr JIT paths only; never forward to array constructors.
        jit = kwargs.pop("jit", None)
        jit_backend = kwargs.pop("jit_backend", None)
        expression, _, _ = _maybe_js_backend(expression, jit, jit_backend, {}, operands, kwargs, shape=shape)
        if _is_dsl_kernel_expression(expression):
            raise RuntimeError("The requested signature is unsupported by Menudet.")

        fast_path = _validate_chunked_eval_inputs(operands, out, shape)

        # Activate last read cache for NDField instances
        for op in operands:
            if isinstance(operands[op], blosc2.NDField):
                operands[op].ndarr.keep_last_read = True

        if is_full_slice(item.raw):
            if fast_path and (getitem or (kwargs.get("chunks") is None and kwargs.get("blocks") is None)):
                return fast_eval(expression, operands, getitem=getitem, shape=shape, **kwargs)
        elif getitem:
            unit_steps = all(s.step == 1 for s in item.raw if isinstance(s, slice))
            shape_operands = item.newshape(shape) if unit_steps else shape
            width = np.dtype(kwargs.get("dtype", np.float64)).itemsize
            if math.prod(shape_operands) * len(operands) * width < blosc2.MAX_FAST_PATH_SIZE:
                return slices_eval_getitem(expression, operands, _slice=item, shape=shape, **kwargs)
        return slices_eval(expression, operands, getitem=getitem, _slice=item, shape=shape, **kwargs)
    finally:
        # Close this invocation's producer even on failure; nested evaluations
        # restore their caller's still-live reader rather than consuming it.
        try:
            reader.close()
        finally:
            _chunk_read_state.reset(token)


def fuse_operands(operands1, operands2):
    new_operands = {}
    dup_operands = {}
    new_pos = len(operands1)
    operand_to_key = {id(v): k for k, v in operands1.items()}
    for k2, v2 in operands2.items():
        try:
            k1 = operand_to_key[id(v2)]
            # The operand is duplicated; keep track of it
            dup_operands[k2] = k1
        except KeyError:
            # The value is not among operands1, so rebase it
            new_op = f"o{new_pos}"
            new_pos += 1
            new_operands[new_op] = v2
    return new_operands, dup_operands


def fuse_expressions(expr, new_base, dup_op):
    new_expr = ""
    skip_to_char = 0
    old_base = 0
    prev_pos = {}
    for i, expr_i in enumerate(expr):
        if i < skip_to_char:
            continue
        if expr_i == "o":
            if i > 0 and expr[i - 1] not in {" ", "("}:
                # Not a variable
                new_expr += expr_i
                continue
            # This is a variable.  Find the end of it.
            j = i + 1
            for k in range(len(expr[j:])):
                if expr[j + k] in " )[,":  # Added comma to the list of delimiters
                    j = k
                    break
            if expr[i + j] == ")":
                j -= 1
            # Extract only the numeric part, handling cases where there might be a comma
            operand_str = expr[i + 1 : i + j + 1]
            # Split by comma and take the first part (the operand index)
            operand_num_str = operand_str.split(",")[0]
            old_pos = int(operand_num_str)
            old_op = f"o{old_pos}"
            if old_op not in dup_op:
                if old_pos in prev_pos:
                    # Keep track of duplicated old positions inside expr
                    new_pos = prev_pos[old_pos]
                else:
                    new_pos = old_base + new_base
                    old_base += 1
                new_expr += f"o{new_pos}"
                prev_pos[old_pos] = new_pos
            else:
                new_expr += dup_op[old_op]
            skip_to_char = i + j + 1
        else:
            new_expr += expr_i
    return new_expr


def check_dtype(op, value1, value2):
    if op in ("contains", "startswith", "endswith"):
        return np.dtype(np.bool_)

    v1_dtype = blosc2.result_type(value1)
    v2_dtype = v1_dtype if value2 is None else blosc2.result_type(value2)
    if op in not_complex_ops and (v1_dtype == np.complex128 or v2_dtype == np.complex128):
        # Ensure that throw exception for functions which don't support complex args
        raise ValueError(f"Invalid operand type for {op}: {v1_dtype, v2_dtype}")
    if op in relational_ops:
        return np.dtype(np.bool_)
    if op in logical_ops:
        # Ensure that both operands are booleans or ints
        if v1_dtype not in (np.bool_, np.int32, np.int64):
            raise ValueError(f"Invalid operand type for {op}: {v1_dtype}")
        if v2_dtype not in (np.bool_, np.int32, np.int64):
            raise ValueError(f"Invalid operand type for {op}: {v2_dtype}")

    if op == "/" and v1_dtype == np.int32 and v2_dtype == np.int32:
        return np.dtype("float32")

    result = binary_result_dtype(op, value1, value2)
    if result is not None:
        return result

    if op == "/" and np.issubdtype(v1_dtype, np.integer) and np.issubdtype(v2_dtype, np.integer):
        return blosc2.float64

    if op == "arctan2":
        return np.arctan2(np.empty(0, v1_dtype), np.empty(0, v2_dtype)).dtype

    if (v1_dtype.kind in "Mm" or v2_dtype.kind in "Mm") and op in _datetime_binops:
        # result_type describes promotion, not operator semantics, and the two
        # part ways for datetimes: subtracting two datetime64s gives a
        # timedelta64, and adding a timedelta64 to one gives a datetime64.
        # Ask NumPy on empty operands, which costs nothing.
        with contextlib.suppress(TypeError, ValueError):
            return _datetime_binops[op](np.empty(0, v1_dtype), np.empty(0, v2_dtype)).dtype

    # Follow NumPy rules for scalar-array operations
    return blosc2.result_type(value1, value2)


def result_type(
    *arrays_and_dtypes: blosc2.NDArray | int | float | complex | bool | str | blosc2.dtype,
) -> blosc2.dtype:
    """
    Returns the dtype that results from applying type promotion rules (see Type Promotion Rules) to the arguments.

    Parameters
    ----------
    arrays_and_dtypes: Sequence[NDarray | int | float | complex | bool | blosc2.dtype])
        An arbitrary number of input arrays, scalars, and/or dtypes.

    Returns
    -------
    out: blosc2.dtype
        The dtype resulting from an operation involving the input arrays, scalars, and/or dtypes.
    """
    # Follow NumPy rules for scalar-array operations
    # Create small arrays with the same dtypes and let NumPy's type promotion determine the result type
    arrs = [
        (np.array(value).dtype if isinstance(value, str | bytes) else value)
        if (
            np.isscalar(value)
            or not hasattr(value, "dtype")
            or (isinstance(value, np.ndarray) and value.ndim == 0)
        )
        else np.array([0], dtype=convert_dtype(value.dtype))
        for value in arrays_and_dtypes
    ]
    return np.result_type(*arrs)


def _arithmetic_recipe_text(expression, operands):
    """Canonical operand text for an eligible binary arithmetic expression.

    Returns ``None`` unless every operand is an exact expression name and the
    graph is plain binary arithmetic with ASCII names. Canonical text comes from
    the shared syntax tree, so no graph lowering is needed.
    """
    names = arithmetic_names(expression)
    if (
        names is None
        or len(names) != len(operands)
        or not all(type(name) is str for name in operands)
        or names != tuple(sorted(operands))
    ):
        return None
    tree, _ = expression_syntax(expression)
    if not isinstance(tree.body, ast.BinOp) or not all(name.isascii() for name in names):
        return None
    return ast.unparse(tree.body)


@lru_cache(maxsize=128)
def _numeric_recipe_dtype(source, signature):
    # Cache signatures only, never operand objects or their values. This query
    # does not select the execution kernel's compiler, FP or math policy.
    return blosc2.blosc2_ext._b2nd_expression_metadata(source, dict(signature))


def _simple_reduction_metadata(expression, operands):  # noqa: C901 -- explicit metadata admission
    """Data-free whole-domain metadata for a narrow, reviewed arithmetic recipe."""
    if "#" in expression or _blacklist_re.search(expression):
        return None
    try:
        tree, nodes = expression_syntax(expression)
    except (SyntaxError, RecursionError):
        return None
    call = tree.body
    if not isinstance(call, ast.Call) or call.keywords:
        return None
    if any(
        isinstance(node, ast.Constant)
        and type(node.value) is int
        and not -(1 << 63) <= node.value < (1 << 63)
        for node in nodes
    ):
        return None
    reducers = {"min", "max", "any", "all", "sum"}
    if isinstance(call.func, ast.Name) and call.func.id in reducers and len(call.args) == 1:
        if call.func.id in operands:
            return None
        reducer, value = call.func.id, call.args[0]
    elif isinstance(call.func, ast.Attribute) and call.func.attr in reducers and not call.args:
        reducer, value = call.func.attr, call.func.value
    else:
        return None
    # Preserve the reviewed source span rather than importing ast's unparser
    # on the first construction. Parentheses also retain multiline arithmetic.
    text = f"({ast.get_source_segment(expression, value)})"
    names = arithmetic_names(text)
    if (
        names is None
        or not names
        or not all(type(name) is str for name in operands)
        or names != tuple(sorted(operands))
        or not all(name.isascii() and name not in {"true", "false", "null"} for name in names)
    ):
        return None
    for value in operands.values():
        if type(value) not in (np.ndarray, blosc2.NDArray):
            return None
        dtype = value.dtype
        if (
            dtype.kind not in "biuf"
            or dtype.itemsize > 8
            or dtype == np.dtype("float16")
            or not dtype.isnative
            or dtype.metadata is not None
            or not value.size
            or value.ndim > 16
        ):
            return None
    # Validate broadcasting without touching array data, even though the
    # whole-domain reduction's output is scalar.
    shape = np.broadcast_shapes(*(value.shape for value in operands.values()))
    if math.prod(shape) > sys.maxsize // 8:
        return None
    bindings, aliases = {}, {}

    def rebase(match):
        name = match[0]
        if name not in operands:
            return name
        value = operands[name]
        key = aliases.get(id(value))
        if key is None:
            key = aliases[id(value)] = f"o{len(bindings)}"
            bindings[key] = value
        return key

    text = _IDENTIFIER_RE.sub(rebase, text)
    if len(bindings) > 128:
        return None
    source = f"def mapped({', '.join(bindings)}):\n    return {text}\n".encode("ascii")
    signature = tuple((name, value.dtype) for name, value in bindings.items())
    dtype = _numeric_recipe_dtype(source, signature)
    if dtype is None or dtype.kind not in "biuf":
        return None
    if reducer in {"any", "all"}:
        dtype = np.dtype(bool)
    elif reducer == "sum":
        # Apply the existing public accumulator promotion without executing a
        # dummy sum (which otherwise prepares another throwaway map kernel).
        dtype = np.dtype(infer_reduction_dtype(dtype, ReduceOp.SUM))
    return f"({reducer}({text}))", bindings, dtype


def can_cast(from_: blosc2.dtype | blosc2.NDArray, to: blosc2.dtype) -> bool:
    """
    Determines if one data type can be cast to another data type according to (NumPy) type promotion rules.

    Parameters
    ----------
    from_: dtype | NDArray
        Input data type or array from which to cast.

    to: dtype
    Desired data type.

    Returns
    -------
    out:bool
        True if the cast can occur according to type promotion rules; otherwise, False.
    """
    arrs = np.array([0], dtype=from_.dtype) if hasattr(from_, "shape") else from_
    return np.result_type(arrs)


class LazyExpr(LazyArray):
    """Class for hosting lazy expressions.

    This is not meant to be called directly from user space.

    Once the lazy expression is created, it can be evaluated via :func:`LazyExpr.compute`.
    """

    @expression_constructor
    def __init__(self, new_op):  # noqa: C901
        if new_op is None:
            self.expression = ""
            self.operands = {}
            return
        value1, op, value2 = new_op
        value1 = value1._raw_col if hasattr(value1, "_raw_col") else value1
        value2 = value2._raw_col if hasattr(value2, "_raw_col") else value2
        dtype_ = check_dtype(op, value1, value2)  # perform some checks
        # Check that operands are proper Operands, LazyArray or scalars; if not, convert to NDArray objects
        value1 = (
            blosc2.SimpleProxy(value1)
            if not (isinstance(value1, blosc2.Operand | np.ndarray) or np.isscalar(value1))
            else value1
        )
        # Keep numeric NumPy scalars strongly typed; normalize only other scalars.
        value1 = (
            value1.item()
            if np.isscalar(value1) and hasattr(value1, "item") and not _named_numeric_scalar(value1)
            else value1
        )
        if value2 is None:
            if isinstance(value1, LazyExpr):
                self.expression = value1.expression if op is None else f"{op}({value1.expression})"
                # handle constructors which can give empty operands
                self._dtype = (
                    value1.dtype
                    if op is None
                    else _numpy_eval_expr(f"{op}(o0)", {"o0": value1}, prefer_blosc=False).dtype
                )
                self.operands = value1.operands
            else:
                if np.isscalar(value1):
                    value1 = evaluate_chunk(f"{op}({value1!r})")
                    op = None
                self.operands = {"o0": value1}
                self.expression = "o0" if op is None else f"{op}(o0)"
                if op is None and isinstance(value1, blosc2.NDArray):
                    # A bare array (as the NDArray reductions build): no need to infer the dtype
                    self._dtype = value1.dtype
            return
        value2 = (
            blosc2.SimpleProxy(value2)
            if not (isinstance(value2, blosc2.Operand | np.ndarray) or np.isscalar(value2))
            else value2
        )

        # Numeric NumPy scalars are strong operands, even when their value fits
        # in a Python scalar. Normalizing them changes NumPy 2 promotion rules.
        if (
            np.isscalar(value2)
            and hasattr(value2, "item")
            and not _named_numeric_scalar(value2)
            and np.dtype(type(value2)).itemsize < 8
        ):
            value2 = value2.item()

        if isinstance(value1, LazyExpr) or isinstance(value2, LazyExpr):
            if isinstance(value1, LazyExpr):
                newexpr = value1.update_expr(new_op)
            else:
                newexpr = value2.update_expr(new_op)
            self.expression = newexpr.expression
            self.operands = newexpr.operands
            self._dtype = newexpr.dtype
            return
        elif op in funcs_2args:
            if np.isscalar(value1) and np.isscalar(value2):
                self.expression = "o0"
                self.operands = {
                    "o0": evaluate_chunk(f"{op}(o0, o1)", {"o0": value1, "o1": value2})
                }  # eager evaluation, preserving strong scalar dtypes
            elif np.isscalar(value2):
                if _named_numeric_scalar(value2):
                    self.operands = {"o0": value1, "o1": value2}
                    self.expression = f"{op}(o0, o1)"
                else:
                    self.operands = {"o0": value1}
                    self.expression = f"{op}(o0, {format_expr_scalar(value2)})"
            elif np.isscalar(value1):
                if _named_numeric_scalar(value1):
                    self.operands = {"o0": value2, "o1": value1}
                    self.expression = f"{op}(o1, o0)"
                else:
                    self.operands = {"o0": value2}
                    self.expression = f"{op}({format_expr_scalar(value1)}, o0)"
            else:
                self.operands = {"o0": value1, "o1": value2}
                self.expression = f"{op}(o0, o1)"
            return

        self._dtype = dtype_
        if np.isscalar(value1) and np.isscalar(value2):
            self.expression = "o0"
            self.operands = {"o0": evaluate_chunk(f"(o0 {op} o1)", {"o0": value1, "o1": value2})}
        elif np.isscalar(value2):
            if hasattr(value2, "dtype") or _named_numeric_scalar(value2):
                self.operands = {"o0": value1, "o1": value2}
                self.expression = f"(o0 {op} o1)"
            else:
                self.operands = {"o0": value1}
                self.expression = f"(o0 {op} {value2!r})"
        elif hasattr(value2, "shape") and value2.shape == () and not _named_numeric_scalar(value2):
            self.operands = {"o0": value1}
            self.expression = f"(o0 {op} {value2[()]})"
        elif np.isscalar(value1):
            if hasattr(value1, "dtype") or _named_numeric_scalar(value1):
                self.operands = {"o0": value2, "o1": value1}
                self.expression = f"(o1 {op} o0)"
            else:
                self.operands = {"o0": value2}
                self.expression = f"({value1!r} {op} o0)"
        elif hasattr(value1, "shape") and value1.shape == () and not _named_numeric_scalar(value1):
            self.operands = {"o0": value2}
            self.expression = f"({value1[()]} {op} o0)"
        else:
            if value1 is value2:
                self.operands = {"o0": value1}
                self.expression = f"(o0 {op} o0)"
            else:
                # This is the very first time that a LazyExpr is formed from two operands
                # that are not LazyExpr themselves
                self.operands = {"o0": value1, "o1": value2}
                self.expression = f"(o0 {op} o1)"

    @expression_method
    def update_expr(self, new_op):
        # Operand deduplication uses identity; never change global equality
        # behavior while other threads may be constructing expressions.
        value1, op, value2 = new_op
        value1 = value1._raw_col if hasattr(value1, "_raw_col") else value1
        value2 = value2._raw_col if hasattr(value2, "_raw_col") else value2
        dtype_ = check_dtype(op, value1, value2)  # conserve dtype
        # The new expression and operands
        expression = None
        new_operands = {}
        # where() handling requires evaluating the expression prior to merge.
        # This is different from reductions, where the expression is evaluated
        # and returned a NumPy array (for usability convenience).
        # We do things like this to enable the fusion of operations like
        # `a.where(0, 1).sum()`.
        # Another possibility would have been to always evaluate where() and produce
        # an NDArray, but that would have been less efficient for the case above.
        if hasattr(value1, "_where_args"):
            value1 = value1.compute()
        if hasattr(value2, "_where_args"):
            value2 = value2.compute()

        if not isinstance(value1, LazyExpr) and not isinstance(value2, LazyExpr):
            # We converted some of the operands to NDArray (where() handling above)
            new_operands = {"o0": value1, "o1": value2}
            expression = "op(o0, o1)" if op in funcs_2args else f"(o0 {op} o1)"
            return self._new_expr(expression, new_operands, guess=False, out=None, where=None)
        elif isinstance(value1, LazyExpr) and isinstance(value2, LazyExpr):
            # Expression fusion
            # Fuse operands in expressions and detect duplicates
            new_operands, dup_op = fuse_operands(value1.operands, value2.operands)
            # Take expression 2 and rebase the operands while removing duplicates
            new_expr = fuse_expressions(value2.expression, len(value1.operands), dup_op)
            expression = (
                f"{op}({value1.expression}, {new_expr})"
                if op in funcs_2args
                else f"({value1.expression} {op} {new_expr})"
            )
            def_operands = value1.operands
        elif isinstance(value1, LazyExpr):
            if np.isscalar(value2) and not _named_numeric_scalar(value2):
                v2 = format_expr_scalar(value2)
            elif hasattr(value2, "shape") and value2.shape == () and not _named_numeric_scalar(value2):
                v2 = format_expr_scalar(value2[()])
            else:
                operand_to_key = {id(v): k for k, v in value1.operands.items()}
                try:
                    v2 = operand_to_key[id(value2)]
                except KeyError:
                    v2 = f"o{len(value1.operands)}"
                    new_operands = {v2: value2}
            if op == "~":
                expression = f"({op}{value1.expression})"
            else:
                expression = (
                    f"{op}({value1.expression}, {v2})"
                    if op in funcs_2args
                    else f"({value1.expression} {op} {v2})"
                )
            def_operands = value1.operands
        else:
            if np.isscalar(value1) and not _named_numeric_scalar(value1):
                v1 = format_expr_scalar(value1)
            elif hasattr(value1, "shape") and value1.shape == () and not _named_numeric_scalar(value1):
                v1 = format_expr_scalar(value1[()])
            else:
                operand_to_key = {id(v): k for k, v in value2.operands.items()}
                try:
                    v1 = operand_to_key[id(value1)]
                except KeyError:
                    v1 = f"o{len(value2.operands)}"
                    new_operands = {v1: value1}
            if op == "[]":  # syntactic sugar for slicing
                expression = f"({v1}[{value2.expression}])"
            else:
                expression = (
                    f"{op}({v1}, {value2.expression})"
                    if op in funcs_2args
                    else f"({v1} {op} {value2.expression})"
                )
                def_operands = value2.operands
        # Return a new expression
        operands = def_operands | new_operands
        expr = self._new_expr(expression, operands, guess=False, out=None, where=None)
        expr._dtype = dtype_  # override dtype with preserved dtype
        return expr

    def _miniexpr_string_dtype(self):
        """Width of a string-valued result, as inferred by miniexpr itself.

        Only miniexpr knows the width its kernels produce: concat adds operand
        widths, and case mapping can expand (numpy's ``result_type`` models
        neither).  Allocating the output container from numpy's answer makes the
        kernel silently truncate, so ask miniexpr whenever a string operand is
        involved.  Returns None when no string is involved or miniexpr cannot
        compile the expression, leaving the numpy path in charge.
        """
        try:
            operands = self.operands
            if not operands or any(v is None for v in operands.values()):
                return None
            dtypes = {}
            for k, v in operands.items():
                dt = getattr(v, "dtype", None)
                if dt is None:
                    return None
                dtypes[k] = dt
            if not any(np.dtype(dt).kind in "US" for dt in dtypes.values()):
                return None
            # The width follows the operand dtypes, not just the expression text, so
            # both go in the key: rebinding the same expression to wider operands
            # must not be answered from the narrower build's cache.  Collecting the
            # dtypes is cheap; what the key protects is the miniexpr compile below.
            key = (self.expression, tuple((k, str(dt)) for k, dt in dtypes.items()))
            cached = getattr(self, "_me_str_dtype_", None)
            if cached is not None and self._me_str_key_ == key:
                return cached[0]
            from blosc2 import blosc2_ext

            out = blosc2_ext.me_output_dtype(self.expression, dtypes)
        except Exception:
            return None
        if out is not None and np.dtype(out).kind not in "US":
            out = None
        self._me_str_dtype_ = (out,)
        self._me_str_key_ = key
        return out

    @property
    @expression_method
    def dtype(self):
        # miniexpr owns string widths; see _miniexpr_string_dtype.
        string_dtype = self._miniexpr_string_dtype()
        if string_dtype is not None:
            return string_dtype
        # Honor self._dtype; it can be set during the building of the expression
        if hasattr(self, "_dtype"):
            # In some situations, we already know the dtype
            return self._dtype
        if (
            hasattr(self, "_dtype_")
            and hasattr(self, "_expression_")
            and self._expression_ == self.expression
        ):
            # Use the cached dtype
            return self._dtype_

        # Return None if there is a missing operand (e.g. a removed file on disk)
        if any(v is None for v in self.operands.values()):
            return None

        _out = _numpy_eval_expr(self.expression, self.operands, prefer_blosc=False)
        self._dtype_ = _out.dtype
        self._expression_ = self.expression
        return self._dtype_

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    @expression_method
    def shape(self):
        # Honor self._shape; it can be set during the building of the expression
        if hasattr(self, "_shape"):
            return self._shape
        if (
            hasattr(self, "_shape_")
            and hasattr(self, "_expression_")
            and self._expression_ == self.expression
        ):
            # Use the cached shape
            return self._shape_

        # Return None if there is a missing operand (e.g. a removed file on disk)
        if any(v is None for v in self.operands.values()):
            return None

        # Operands shape can change, so we always need to recompute this
        if _has_any_constructor_call(self.expression):
            # might have an expression with pure constructors
            opshapes = {k: v if not hasattr(v, "shape") else v.shape for k, v in self.operands.items()}
            _shape = infer_shape(self.expression, opshapes)  # infer shape, includes constructors
        else:
            _shape, chunks, blocks, fast_path = validate_inputs(self.operands, getattr(self, "_out", None))
            if fast_path:
                # fast_path ensure that all the operands have the same partitions
                self._chunks = chunks
                self._blocks = blocks

        self._shape_ = _shape
        self._expression_ = self.expression
        return _shape

    @property
    @expression_method
    def chunks(self):
        if hasattr(self, "_chunks"):
            return self._chunks
        shape, self._chunks, self._blocks, fast_path = validate_inputs(
            self.operands, getattr(self, "_out", None)
        )
        if not hasattr(self, "_shape"):
            self._shape = shape
        if self._shape != shape:  # validate inputs only works for elementwise funcs so returned shape might
            fast_path = False  # be incompatible with true output shape
        if not fast_path:
            # Not using the fast path, so we need to compute the chunks/blocks automatically
            self._chunks, self._blocks = compute_chunks_blocks(self.shape, None, None, dtype=self.dtype)
        return self._chunks

    @property
    @expression_method
    def blocks(self):
        if hasattr(self, "_blocks"):
            return self._blocks
        shape, self._chunks, self._blocks, fast_path = validate_inputs(
            self.operands, getattr(self, "_out", None)
        )
        if not hasattr(self, "_shape"):
            self._shape = shape
        if self._shape != shape:  # validate inputs only works for elementwise funcs so returned shape might
            fast_path = False  # be incompatible with true output shape
        if not fast_path:
            # Not using the fast path, so we need to compute the chunks/blocks automatically
            self._chunks, self._blocks = compute_chunks_blocks(self.shape, None, None, dtype=self.dtype)
        return self._blocks

    @expression_method
    def where(self, value1=None, value2=None):
        """
        Select value1 or value2 values based on the condition of the current expression.

        Parameters
        ----------
        value1: array_like, optional
            The value to select when the condition is True.
        value2: array_like, optional
            The value to select when the condition is False.

        Returns
        -------
        out: LazyExpr
            A new expression with the where condition applied.
        """
        if evaluation_mode() == "safe":
            validate_operands({"value1": value1, "value2": value2})
        if not np.issubdtype(self.dtype, np.bool_):
            raise ValueError("where() can only be used with boolean expressions")
        # This just acts as a 'decorator' for the existing expression
        if value1 is not None and value2 is not None:
            # Guess the outcome dtype for value1 and value2
            dtype = blosc2.result_type(value1, value2)
            args = {"_where_x": value1, "_where_y": value2}
        elif value1 is not None:
            if hasattr(value1, "dtype"):
                dtype = value1.dtype
            else:
                dtype = np.asarray(value1).dtype
            args = {"_where_x": value1}
        elif value2 is not None:
            raise ValueError("where() requires value1 when using value2")
        else:
            args = {}
            dtype = None

        # Create a new expression
        new_expr = blosc2.LazyExpr(new_op=(self, None, None))
        new_expr.expression = self.expression
        new_expr.operands = self.operands
        new_expr._where_args = args
        new_expr._dtype = dtype
        if evaluation_mode() == "safe":
            record_expression_metadata(new_expr)
        return new_expr

    @staticmethod
    def _normalize_where(where, *, keep_resident=False):
        if where is None:
            return None
        if evaluation_mode() == "safe":
            validate_operands({"where": where})
        raw_col = getattr(where, "_raw_col", None)
        if raw_col is not None:
            where = raw_col
        if isinstance(where, np.ndarray) and where.dtype == np.bool_:
            if keep_resident and type(where) is np.ndarray:
                return where
            where = blosc2.asarray(where)
        if not (
            isinstance(where, (blosc2.NDArray, blosc2.LazyExpr))
            and getattr(where, "dtype", None) == np.bool_
        ):
            raise TypeError(f"Expected boolean blosc2.NDArray or LazyExpr, got {type(where).__name__}")
        return where

    def _reduction_storage(self, kwargs, where=None):
        # Validate persisted outputs before a reader can open an alias.
        options = {
            k: kwargs.pop(k)
            for k in tuple(kwargs)
            if k in {"chunks", "blocks", "storage", "cparams", "dparams", "meta", "device"}
            or k in blosc2.Storage.__annotations__
        }
        storage = options.get("storage")
        path = storage.get("urlpath") if isinstance(storage, dict) else getattr(storage, "urlpath", None)
        path = options.get("urlpath", path)
        out = kwargs.get("out")
        if path is not None or isinstance(out, blosc2.NDArray):
            check_reopened_output(self.operands, out, path)
            check_reopened_output(getattr(self, "_where_args", {}), out, path)
            check_reopened_output({"where": where}, out, path)
        return options

    def _reduce(self, op, axis, keepdims, fp_accuracy, kwargs, dtype=None, where=None):
        axis = _reduction_axis(axis)
        if op not in {"sum", "prod"}:
            # Extrema, index and truth reductions have a fixed result dtype.
            kwargs.pop("dtype", None)
        storage = self._reduction_storage(kwargs, where) if kwargs else None
        if where is not None:
            result = self._masked_reduction(op, where, axis, keepdims, fp_accuracy, kwargs, dtype)
        else:
            reduction = {
                "op": ReduceOp[op.upper()],
                "op_str": op,
                "axis": axis,
                "keepdims": keepdims,
            }
            if dtype is not None:
                reduction["dtype"] = dtype
            result = self.compute(_reduce_args=reduction, fp_accuracy=fp_accuracy, **kwargs)
        return _store_reduction(result, storage, kwargs)

    def _masked_reduction(self, op, where, axis, keepdims, fp_accuracy, kwargs, dtype=None):
        from .native_graph import compute_selected_source

        where = self._normalize_where(where, keep_resident=True)
        if kwargs.keys() <= {"item", "out", "jit", "jit_backend", "math_backend", "initial"}:
            self.__dict__.pop("_native_execution_report", None)
            jit, backend = _jit_from_env(kwargs.get("jit"), kwargs.get("jit_backend"))
            result = compute_selected_source(
                self,
                kwargs.get("item", ()),
                operation=op,
                axis=axis,
                keepdims=keepdims,
                dtype=dtype,
                where=where,
                initial=kwargs.get("initial"),
                out=kwargs.get("out"),
                fp_accuracy=fp_accuracy,
                execution_kwargs={
                    "jit": jit,
                    "jit_backend": backend,
                    "math_backend": kwargs.get("math_backend"),
                },
            )
            if result is not None:
                return result
        if op in {"sum", "prod"}:
            kwargs["dtype"] = dtype
            identity = int(op == "prod")
        elif op in {"any", "all"}:
            identity = op == "all"
        else:
            identity = self._reduction_identity(op)
        masked = self._normalize_where(where).where(self, identity)
        return getattr(masked, op)(axis=axis, keepdims=keepdims, fp_accuracy=fp_accuracy, **kwargs)

    def _reduction_identity(self, op):
        dtype = np.dtype(self.dtype)
        if dtype.kind == "b":
            return op == "min"
        if dtype.kind in "iu":
            info = np.iinfo(dtype)
            return info.max if op == "min" else info.min
        if dtype.kind == "f":
            return np.inf if op == "min" else -np.inf
        raise TypeError(f"where= for {op} is not supported for dtype {dtype!r}")

    @expression_method
    def sum(
        self,
        axis=None,
        dtype=None,
        keepdims=False,
        where=None,
        fp_accuracy: blosc2.FPAccuracy | None = None,
        **kwargs,
    ):
        return self._reduce("sum", axis, keepdims, fp_accuracy, kwargs, dtype, where)

    @expression_method
    def prod(
        self,
        axis=None,
        dtype=None,
        keepdims=False,
        where=None,
        fp_accuracy: blosc2.FPAccuracy | None = None,
        **kwargs,
    ):
        return self._reduce("prod", axis, keepdims, fp_accuracy, kwargs, dtype, where)

    def get_num_elements(self, axis, item, fp_accuracy=None, **execution_kwargs):
        if hasattr(self, "_where_args") and len(self._where_args) == 1:
            predicate = copy.copy(self)
            del predicate._where_args
            predicate._dtype = np.dtype("bool")
            return predicate.sum(
                axis=axis, dtype=np.int64, item=item, fp_accuracy=fp_accuracy, **execution_kwargs
            )
        # Compute the number of elements in the array
        shape = self.shape
        if np.isscalar(axis):
            axis = (axis,)
        if item != ():
            # Compute the shape of the slice
            shape = ndindex.ndindex(item).newshape(shape)
        axis = tuple(range(len(shape))) if axis is None else axis
        axis = tuple(a if a >= 0 else a + len(shape) for a in axis)  # handle negative indexing
        return math.prod([shape[i] for i in axis])

    @expression_method
    @blosc2.jit_config.scope_compiler_options
    def mean(
        self,
        axis=None,
        dtype=None,
        keepdims=False,
        where=None,
        fp_accuracy: blosc2.FPAccuracy | None = None,
        **kwargs,
    ):
        return self._statistics("mean", axis, dtype, keepdims, 0, where, fp_accuracy, kwargs)

    def _statistics(self, operation, axis, dtype, keepdims, ddof, where, fp_accuracy, kwargs):
        from .native_graph import compute_native_statistics_if_eligible, compute_selected_source

        self.__dict__.pop("_native_execution_report", None)
        if not isinstance(ddof, (int, float, np.integer, np.floating)):
            raise TypeError("ddof must be a real number")
        axis = _reduction_axis(axis)
        where = self._normalize_where(where, keep_resident=True)
        setup = blosc2.jit_config.pop_execution_options(kwargs)
        kwargs.pop("_require_native", None)
        item = kwargs.pop("item", ())
        storage = self._reduction_storage(kwargs, where) if kwargs else None
        options = {
            "operation": operation,
            "axis": axis,
            "dtype": dtype,
            "ddof": ddof,
            "keepdims": keepdims,
            "where": where,
            "out": kwargs.get("out"),
            "fp_accuracy": fp_accuracy,
            "execution_kwargs": setup,
        }
        full = self._is_full_slice(item) and (len(item) if type(item) is tuple else 1) <= self.ndim
        result = compute_native_statistics_if_eligible(self, **options) if full else None
        if result is None:
            result = compute_selected_source(self, item, **options)
        if result is None:
            raise ValueError(f"Unsupported {operation} input, selection or output")
        if kwargs.get("out") is not None:
            return kwargs["out"]
        return _store_reduction(np.asarray(result), storage, kwargs)

    @expression_method
    @blosc2.jit_config.scope_compiler_options
    def std(
        self,
        axis=None,
        dtype=None,
        keepdims=False,
        ddof=0,
        where=None,
        fp_accuracy: blosc2.FPAccuracy | None = None,
        **kwargs,
    ):
        return self._statistics("std", axis, dtype, keepdims, ddof, where, fp_accuracy, kwargs)

    @expression_method
    @blosc2.jit_config.scope_compiler_options
    def var(
        self,
        axis=None,
        dtype=None,
        keepdims=False,
        ddof=0,
        where=None,
        fp_accuracy: blosc2.FPAccuracy | None = None,
        **kwargs,
    ):
        return self._statistics("var", axis, dtype, keepdims, ddof, where, fp_accuracy, kwargs)

    @expression_method
    def min(
        self,
        axis=None,
        keepdims=False,
        where=None,
        fp_accuracy: blosc2.FPAccuracy | None = None,
        **kwargs,
    ):
        return self._reduce("min", axis, keepdims, fp_accuracy, kwargs, where=where)

    @expression_method
    def max(
        self,
        axis=None,
        keepdims=False,
        where=None,
        fp_accuracy: blosc2.FPAccuracy | None = None,
        **kwargs,
    ):
        return self._reduce("max", axis, keepdims, fp_accuracy, kwargs, where=where)

    @expression_method
    def any(
        self,
        axis=None,
        keepdims=False,
        fp_accuracy: blosc2.FPAccuracy | None = None,
        **kwargs,
    ):
        return self._reduce("any", axis, keepdims, fp_accuracy, kwargs, where=kwargs.pop("where", None))

    @expression_method
    def all(
        self,
        axis=None,
        keepdims=False,
        fp_accuracy: blosc2.FPAccuracy | None = None,
        **kwargs,
    ):
        return self._reduce("all", axis, keepdims, fp_accuracy, kwargs, where=kwargs.pop("where", None))

    @expression_method
    def argmax(
        self,
        axis=None,
        keepdims=False,
        fp_accuracy: blosc2.FPAccuracy | None = None,
        **kwargs,
    ):
        if axis is not None:
            axis = operator.index(axis)
        return self._reduce("argmax", axis, keepdims, fp_accuracy, kwargs)

    @expression_method
    def argmin(
        self,
        axis=None,
        keepdims=False,
        fp_accuracy: blosc2.FPAccuracy | None = None,
        **kwargs,
    ):
        if axis is not None:
            axis = operator.index(axis)
        return self._reduce("argmin", axis, keepdims, fp_accuracy, kwargs)

    @blosc2.jit_config.scope_compiler_options
    def cumulative_sum(
        self,
        axis=None,
        include_initial: bool = False,
        fp_accuracy: blosc2.FPAccuracy | None = None,
        **kwargs,
    ):
        return self._scan(ReduceOp.CUMULATIVE_SUM, axis, include_initial, fp_accuracy, kwargs)

    @blosc2.jit_config.scope_compiler_options
    def cumulative_prod(
        self,
        axis=None,
        include_initial: bool = False,
        fp_accuracy: blosc2.FPAccuracy | None = None,
        **kwargs,
    ):
        return self._scan(ReduceOp.CUMULATIVE_PROD, axis, include_initial, fp_accuracy, kwargs)

    @expression_method
    def cumsum(self, axis=None, dtype=None, out=None):
        return self._scan(
            ReduceOp.CUMULATIVE_SUM, axis, False, None, {"dtype": dtype, "out": out}, flatten=True
        )

    @expression_method
    def cumprod(self, axis=None, dtype=None, out=None):
        return self._scan(
            ReduceOp.CUMULATIVE_PROD, axis, False, None, {"dtype": dtype, "out": out}, flatten=True
        )

    def _scan(self, op, axis, include_initial, fp_accuracy, kwargs, *, flatten=False):
        from .native_graph import compute_native_scan_if_eligible

        operation = op.name.lower()
        if isinstance(axis, (tuple, list)):
            axes = _reduction_axis(axis)
            if any(not -self.ndim <= i < self.ndim for i in axes) or len({i % self.ndim for i in axes}) != 1:
                raise ValueError(f"{operation} requires a single axis")
            axis = axes[0]
        kwargs.pop("_require_native", None)
        if "eval_kwargs" in kwargs:
            validate_evaluate_options(kwargs.pop("eval_kwargs") or {})
        storage = self._reduction_storage(kwargs) if kwargs else None
        native = compute_native_scan_if_eligible(
            self,
            operation=operation,
            axis=axis,
            include_initial=include_initial,
            fp_accuracy=fp_accuracy,
            execution_kwargs=kwargs,
            flatten=flatten,
        )
        if native is None:
            if self.ndim != 1 and axis is None and not flatten:
                raise ValueError(f"axis must be specified for {operation} of non-1D array.")
            raise ValueError(f"Unsupported {operation} input, selection or output")
        return _store_reduction(native, storage, kwargs)

    def _eval_constructor(self, expression, constructor, operands):
        """Evaluate a constructor function inside a string expression."""

        def find_args(expr):
            idx = expr.find("(") + 1
            count = 1
            for i, c in enumerate(expr[idx:], start=idx):
                if c == "(":
                    count += 1
                elif c == ")":
                    count -= 1
                if count == 0:
                    return expr[idx:i], i + 1
            raise ValueError("Unbalanced parenthesis in expression")

        # Find the index of the first constructor call.
        match = _find_constructor_call(expression, constructor)
        if match is None:
            raise ValueError(f"Constructor '{constructor}' not found in expression: {expression}")
        idx = match.start()
        # Find the arguments of the constructor function
        try:
            args, idx2 = find_args(expression[idx + len(constructor) :])
        except ValueError as err:
            raise ValueError(f"Unbalanced parenthesis in expression: {expression}") from err
        idx2 = idx + len(constructor) + idx2

        # Give a chance to a possible .reshape() method
        if expression[idx2 : idx2 + len(".reshape(")] == ".reshape(":
            args2, idx3 = find_args(expression[idx2 + len("reshape(") :])
            # Remove a possible shape= from the reshape call (due to rewriting the expression
            # via extract_numpy_scalars(), other variants like .reshape(shape = shape_) work too)
            args2 = args2.replace("shape=", "")
            args = f"{args}, shape={args2}"
            idx2 += len(".reshape") + idx3

        # Evaluate the constructor function
        constructor_func = getattr(blosc2, constructor)
        _globals = {constructor: constructor_func}
        # Add the blosc2 constructors and dtype symbols to the globals
        _globals |= {k: getattr(blosc2, k) for k in constructors}
        _globals |= dtype_symbols
        evalcons = f"{constructor}({args})"

        # Constructor results that read operands are values, not immutable
        # plans. Rebuild them on each safe evaluation, even if metadata did not
        # change. Constant-only constructors may keep their existing cache.
        cacheable = evaluation_mode() == "full" or not parse_expression(evalcons).names

        # Internal constructors will be cached for avoiding multiple computations
        if not hasattr(self, "cons_cache"):
            self.cons_cache = {}
        if cacheable and evalcons in self.cons_cache:
            value = self.cons_cache[evalcons]
            if evaluation_mode() == "safe":
                validate_operands({"constructor": value})
            return value, expression[idx:idx2]
        _globals["blosc2"] = blosc2
        value = evaluate_expression(evalcons, _globals, operands)
        if cacheable:
            self.cons_cache[evalcons] = value

        return value, expression[idx:idx2]

    @staticmethod
    def _is_full_slice(lazy_item):
        """Return True if *lazy_item* is a no-op full slice (() or slice(None))."""
        if isinstance(lazy_item, slice):
            return lazy_item == slice(None)
        if isinstance(lazy_item, tuple):
            return lazy_item == () or all(isinstance(s, slice) and s == slice(None) for s in lazy_item)
        return False

    def _resolved_expression(self, expr, item, options):
        # Only constructors and embedded reducers should have run so far.
        if expr.expression == self.expression:
            raise ValueError(f"Unresolved expression: {self.expression}")
        if hasattr(self, "_where_args"):
            expr = expr.where(*self._where_args.values())
        if hasattr(self, "_optimization"):
            expr = copy.copy(expr)
            expr._optimization = self._optimization
        result = expr.compute(item, **options)
        if hasattr(expr, "_native_execution_report"):
            self._native_execution_report = expr._native_execution_report
        return result

    def _compute_expr(self, item, kwargs):  # noqa: C901
        output = kwargs.get("out")
        if any(method in self.expression for method in eager_funcs):
            # We have reductions in the expression (probably coming from a string lazyexpr)
            # Also includes slice
            from .native_graph import compute_expression_reduction

            operands = self.operands
            # Test the type before the value: `item` can be an array (fancy
            # indexing), and `==` against a slice would broadcast instead of
            # answering yes or no.
            is_sliced = isinstance(item, slice) or (
                isinstance(item, tuple) and any(isinstance(i, slice) for i in item)
            )
            # A bare full slice is a no-op.
            if isinstance(item, slice) and item == slice(None, None, None):
                item, is_sliced = (), False
            slice_inputs = (
                is_sliced
                and self.shape == ()
                # `.slice()` already carries its own index; do not apply ours twice
                and ".slice(" not in self.expression
            )
            # A scalar reduction has no result axis. mean(a + b)[:10] selects its inputs.
            lazy_expr = compute_expression_reduction(self, operands, item if slice_inputs else (), kwargs)
            if slice_inputs:
                if lazy_expr is None:
                    operands = _slice_operands_for_eager(operands, item)
                    lazy_expr = compute_expression_reduction(self, operands, (), kwargs)
                item = ()
            if lazy_expr is None:
                lazy_expr = evaluate_expression(self.expression, get_expr_globals(self.expression), operands)
            if not isinstance(lazy_expr, blosc2.LazyExpr):
                key, mask = process_key(item, lazy_expr.shape)
                if hasattr(self, "_where_args"):
                    predicate = blosc2.lazyexpr("predicate", {"predicate": lazy_expr})
                    return self._resolved_expression(predicate, item, kwargs)
                if output is not None:
                    output[...] = lazy_expr[key]
                    return output
                arr = lazy_expr[key]
                if builtins.sum(mask) > 0:
                    # Correct shape to adjust to NumPy convention.
                    new_shape = tuple(arr.shape[i] for i in range(len(mask)) if not mask[i])
                    arr = np.reshape(arr, new_shape)
                return arr

            return self._resolved_expression(lazy_expr, item, kwargs)

        if _has_any_constructor_call(self.expression):
            expression = self.expression
            newexpr = expression
            newops = self.operands.copy()
            # We have constructors in the expression (probably coming from a string lazyexpr)
            # Let's replace the constructors with the actual NDArray objects
            for constructor in constructors:
                if not _has_constructor_call(newexpr, constructor):
                    continue
                while _has_constructor_call(newexpr, constructor):
                    # Get the constructor function and replace it by an NDArray object in the operands
                    # Find the constructor call and its arguments
                    value, constexpr = self._eval_constructor(newexpr, constructor, newops)
                    # Add the new operand to the operands; its name will be temporary
                    newop = f"_c{len(newops)}"
                    newops[newop] = value
                    # Replace the constructor call by the new operand
                    newexpr = newexpr.replace(constexpr, newop)

            _globals = get_expr_globals(newexpr)
            lazy_expr = evaluate_expression(newexpr, _globals, newops)
            if isinstance(lazy_expr, blosc2.NDArray | np.ndarray):
                # Almost done (probably the expression is made of only constructors)
                # We only have to define the trivial expression ("o0")
                lazy_expr = blosc2.LazyExpr(new_op=(lazy_expr, None, None))

            return self._resolved_expression(lazy_expr, item, kwargs)

        if not any(hasattr(self, name) for name in ("_where_args", "_order", "_indices")):
            options = dict(kwargs)
            options.pop("out", None)
            options.pop("_eval_kwargs", None)
            mapped = compute_typed_map(
                self.expression,
                self.operands,
                dtype=self.dtype,
                getitem=options.pop("_getitem", False),
                out=output,
                jit=options.pop("jit", None),
                jit_backend=options.pop("jit_backend", None),
                fp_accuracy=options.pop("fp_accuracy", None),
                candidate_blocks=options.pop("_candidate_blocks", None),
                prune_chunks=options.pop("_prune_chunks", False),
                optimization=getattr(self, "_optimization", "moderate"),
                item=None if self._is_full_slice(item) else item,
                options=options,
            )
            if mapped is not None:
                return mapped
        raise ValueError(f"Unsupported map: {self.expression}")

    # TODO: argsort and sort are repeated in LazyUDF; refactor
    def argsort(self, order: str | list[str] | None = None) -> blosc2.LazyArray:
        if self.dtype.fields is None:
            raise NotImplementedError("argsort() can only be used with structured arrays")
        if not hasattr(self, "_where_args") or len(self._where_args) != 1:
            raise ValueError("argsort() can only be used with conditions")
        # Build a new lazy array
        lazy_expr = copy.copy(self)
        # ... and assign the new attributes
        lazy_expr._indices = True
        if order:
            lazy_expr._order = order
        # dtype changes to int64
        lazy_expr._dtype = np.dtype(np.int64)
        return lazy_expr

    def sort(self, order: str | list[str] | None = None) -> blosc2.LazyArray:
        if self.dtype.fields is None:
            raise NotImplementedError("sort() can only be used with structured arrays")
        if not hasattr(self, "_where_args") or len(self._where_args) != 1:
            raise ValueError("sort() can only be used with conditions")
        # Build a new lazy expression
        lazy_expr = copy.copy(self)
        # ... and assign the new attributes
        if order:
            lazy_expr._order = order
        return lazy_expr

    def will_use_index(self) -> bool:
        """Return whether the current lazy query can use an index."""
        from . import indexing

        return indexing.will_use_index(self)

    def explain(self) -> dict:
        """Explain how this lazy query will be executed.

        Returns a dictionary describing the planner decision for the current
        query. Typical fields include whether an index will be used, the chosen
        index kind and level, candidate counts, and the lookup path selected
        for ``full`` indexes.

        Returns:
            dict: Query planning metadata for the current expression.

        Examples:
            >>> import numpy as np
            >>> import blosc2
            >>> arr = blosc2.asarray(np.arange(10))
            >>> _ = arr.create_index(kind=blosc2.IndexKind.FULL)
            >>> expr = blosc2.lazyexpr("(a >= 3) & (a < 6)", {"a": arr}).where(arr)
            >>> info = expr.explain()
            >>> info["will_use_index"]
            True
            >>> info["kind"]
            'full'
        """
        from . import indexing

        return indexing.explain_query(self)

    @expression_method
    @blosc2.jit_config.scope_compute_options("math_backend")
    def compute(  # noqa: C901 -- native-first/strict dispatch plus legacy output policies
        self,
        item=(),
        fp_accuracy: blosc2.FPAccuracy | None = None,
        jit=None,
        jit_backend: str | None = None,
        math_backend: str | None = None,
        _require_native=None,
        _native_tile_items=1024,
        **kwargs,
    ) -> blosc2.NDArray:
        self.__dict__.pop("_native_execution_report", None)
        # Ordinary expressions already require native execution on every platform.
        kwargs.pop("strict_miniexpr", None)
        if (
            hasattr(self, "_storage_defaults")
            and not kwargs.get("_getitem")
            and not kwargs.get("_reduce_args")
        ):
            defaults = self._storage_defaults
            cparams = _resolve_lazyudf_cparams(defaults, kwargs, self.operands.values(), self.dtype)
            kwargs = {**defaults, **kwargs}
            if cparams is not None:
                kwargs["cparams"] = cparams
        output = kwargs.get("out", getattr(self, "_output", None))
        storage = kwargs.get("storage")
        path = storage.get("urlpath") if isinstance(storage, dict) else getattr(storage, "urlpath", None)
        path = kwargs.get("urlpath", path)
        check_reopened_output(self.operands, output, path)
        if hasattr(self, "_where_args"):
            check_reopened_output(self._where_args, output, path)
        if (
            kwargs.get("cparams") is None
            and kwargs.get("out") is None
            and not kwargs.get("_reduce_args")
            and not kwargs.get("_getitem")
            and self.shape != ()
        ):
            inherited = inherited_operand_cparams(self.operands.values(), self.dtype)
            if inherited is not None:
                kwargs["cparams"] = inherited
        if "ne_args" in kwargs:
            if "eval_kwargs" in kwargs:
                raise TypeError("Pass only one of 'eval_kwargs' and the legacy 'ne_args' alias")
            kwargs["eval_kwargs"] = kwargs.pop("ne_args")
        if "eval_kwargs" in kwargs:
            kwargs["_eval_kwargs"] = kwargs.pop("eval_kwargs")
        evaluate = kwargs.pop("_eval_kwargs", getattr(self, "_eval_kwargs", None))
        if evaluate:
            validate_evaluate_options(evaluate)
            if type(output) is np.ndarray and "_reduce_args" not in kwargs:
                _check_casting(self.dtype, output.dtype, evaluate)
        if _require_native:
            from .native_graph import compute_native_graph

            if jit_backend is not None or fp_accuracy is not None:
                raise ValueError(
                    "Native-required Menudet execution does not accept acceleration/accuracy overrides"
                )
            return compute_native_graph(self, item, tile_items=_native_tile_items, jit=jit is True, **kwargs)
        jit, jit_backend = _jit_from_env(jit, jit_backend)
        from .native_graph import (
            compute_native_graph,
            compute_native_prefilter_if_eligible,
            compute_resident_if_eligible,
            prepare_native_first,
        )

        policy = blosc2.jit_config.execution_options()
        native_jit = policy["jit"] if jit is None else jit
        native_backend = policy["jit_backend"] if jit_backend is None else jit_backend
        native_accuracy = fp_accuracy
        if native_accuracy is None and policy["fp_accuracy"] != blosc2.FPAccuracy.DEFAULT:
            native_accuracy = policy["fp_accuracy"]

        if ".astype" in self.expression:
            from .native_graph import compute_cast

            cast = compute_cast(self, item, kwargs, native_jit, native_backend, native_accuracy)
            if cast is not None:
                return cast

        if hasattr(self, "_where_args"):
            from .native_graph import compute_filtered_source

            filtered = compute_filtered_source(
                self, item, kwargs, native_jit, native_backend, native_accuracy
            )
            if filtered is not None:
                return filtered

        if native_jit is False and native_backend is None and native_accuracy is None:
            from .typed_exec import compute_typed_resident_if_eligible

            typed = compute_typed_resident_if_eligible(self, item, _native_tile_items, kwargs)
            if typed is not None:
                return typed

        reduction = kwargs.get("_reduce_args", {})
        resident = (
            compute_resident_if_eligible(
                self,
                item,
                jit=native_jit,
                jit_backend=native_backend,
                fp_accuracy=native_accuracy,
                options=kwargs,
            )
            if _native_tile_items == 1024
            else None
        )
        if resident is not None:
            return resident

        stored = compute_native_prefilter_if_eligible(
            self,
            item,
            jit=native_jit,
            jit_backend=native_backend,
            fp_accuracy=native_accuracy,
            options=kwargs,
        )
        if stored is not None:
            return stored

        native_options = dict(kwargs)
        if hasattr(self, "_output"):
            native_options.setdefault("out", self._output)
        if type(native_options.get("out")) in (np.ndarray, blosc2.NDArray):
            native_options["_getitem"] = True

        prepared = prepare_native_first(
            self,
            item,
            jit=native_jit,
            jit_backend=native_backend,
            fp_accuracy=native_accuracy,
            options=native_options,
        )
        if prepared is not None:
            return compute_native_graph(
                self,
                item,
                tile_items=_native_tile_items,
                prepared=prepared,
                parallel_reductions=True,
                **native_options,
            )
        sliced_reduce = reduction.get("op_str") and (
            kwargs.keys() <= {"_reduce_args", "out", "initial"}
            or (
                reduction.get("axis") is None
                and not reduction.get("keepdims")
                and kwargs.keys() <= {"_reduce_args", "chunks", "blocks", "cparams"}
            )
        )
        resident_out = type(native_options.get("out")) is np.ndarray and native_options.keys() <= {
            "_getitem",
            "out",
        }
        if _native_tile_items == 1024 and (kwargs == {"_getitem": True} or sliced_reduce or resident_out):
            from .native_graph import compute_selected_source

            selected = compute_selected_source(
                self,
                item,
                operation=reduction.get("op_str"),
                axis=reduction.get("axis"),
                dtype=reduction.get("dtype"),
                keepdims=reduction.get("keepdims", False),
                initial=kwargs.get("initial"),
                out=native_options.get("out"),
                fp_accuracy=native_accuracy,
                execution_kwargs={"jit": native_jit, "jit_backend": native_backend},
            )
            if selected is not None:
                return selected

        if reduction:
            if native_backend == "js":
                raise ValueError('jit_backend="js" does not support reductions')
            if kwargs.get("out") is not None:
                raise ValueError("Provided output shape does not match the reduced shape.")
            raise ValueError(f"Unsupported {reduction['op_str']} input, selection or options")
        if not kwargs.get("_getitem") and _native_tile_items == 1024:
            from .native_graph import compute_stored_map

            stored = compute_stored_map(self, item, kwargs, native_jit, native_backend, native_accuracy)
            if stored is not None:
                return stored

        if output is not None:
            kwargs["out"] = output
        if evaluate:
            kwargs["_eval_kwargs"] = evaluate
        result = self._compute_expr(
            item,
            {**kwargs, "jit": native_jit, "jit_backend": native_backend, "fp_accuracy": native_accuracy},
        )
        if kwargs.get("_getitem") or output is not None or isinstance(result, blosc2.NDArray):
            return result
        storage = {k: v for k, v in kwargs.items() if not k.startswith("_")}
        return blosc2.asarray(result, **storage)

    def native_kernel(self):
        """Export the eligible elementwise safe graph as an immutable native Menudet 0.1 beta plan.

        Unsupported syntax/signatures reject; no Python numerical fallback. Root
        logical reduction options are separate from this elementwise artifact.
        This explicit API uses Menudet's NumPy-2-style numerical semantics even
        when the installed NumPy is older than 2.
        """
        from .native_graph import lower_native_graph

        plan, _, reduction = lower_native_graph(self)
        if reduction:
            raise ValueError("Root logical reductions require native compute, not an elementwise export")
        return blosc2.MenudetKernel.from_json(plan.map_json())

    def __getitem__(self, item):
        safe = evaluation_mode() == "safe" or getattr(self, "_evaluation", "full") == "safe"
        # Use admitted pre-read geometry for axis removal. A remote refresh may
        # invalidate the handle after its read completed; do not re-enter that
        # dependency merely to reshape the already independent result.
        shape = self.shape if safe else None
        kwargs = {"_getitem": True}
        result = self.compute(item, **kwargs)
        return _drop_indexed_axes(result, shape if safe else self.shape, item)

    def slice(self, item):
        return self.compute(item)  # should do a slice since _getitem = False

    def __str__(self):
        return f"{self.expression}"

    @property
    def info(self):
        return InfoReporter(self)

    @property
    def info_items(self):
        items = []
        items += [("type", f"{self.__class__.__name__}")]
        items += [("expression", self.expression)]
        opsinfo = {}
        for key, value in self.operands.items():
            if isinstance(value, blosc2.RemoteArray):
                urlpath = value.urlpath
                opsinfo[key] = urlpath if isinstance(urlpath, str) else str(value)
                continue
            schunk = getattr(value, "schunk", None)
            if schunk is not None:
                urlpath = getattr(schunk, "urlpath", None)
                opsinfo[key] = str(value) if urlpath is None else urlpath
            else:
                # C2Array is a remote reference without a local SChunk.
                opsinfo[key] = getattr(value, "urlpath", str(value))
        items += [("operands", opsinfo)]
        items += [("shape", self.shape)]
        items += [("dtype", self.dtype)]
        return items

    def save(self, urlpath=None, **kwargs):
        if urlpath is None:
            raise ValueError("To save a LazyArray you must provide an urlpath")

        kwargs["urlpath"] = urlpath
        kwargs["mode"] = "w"  # always overwrite the file in urlpath
        self._to_b2object_carrier(**kwargs)

    def to_cframe(self) -> bytes:
        return self._to_b2object_carrier().to_cframe()

    @expression_method
    def _expression_recipe(self):
        expression = self.expression_tosave if hasattr(self, "expression_tosave") else self.expression
        operands_ = self.operands_tosave if hasattr(self, "operands_tosave") else self.operands
        validate_expr(expression)
        return expression, operands_

    def _to_b2object_carrier(self, **kwargs):
        expression, operands_ = self._expression_recipe()
        validate_expr(expression)

        payload = {"kind": "lazyexpr", "version": 1, "expression": expression, "operands": {}}
        carrier_urlpath = kwargs.get("urlpath")
        carrier_parent = Path(carrier_urlpath).parent if carrier_urlpath is not None else None
        for key, value in operands_.items():
            if type(value) is blosc2.NDField:
                payload["operands"][key] = encode_operand_reference(value, base_path=carrier_parent)
                continue
            if isinstance(value, blosc2.C2Array):
                payload["operands"][key] = encode_b2object_payload(value)
                continue
            if isinstance(value, blosc2.RemoteArray):
                payload["operands"][key] = blosc2.Ref.from_object(value).to_dict()
                continue
            if isinstance(value, blosc2.Proxy):
                value = value._cache
            ref = getattr(value, "_blosc2_ref", None)
            if isinstance(ref, blosc2.Ref):
                payload["operands"][key] = ref.to_dict()
                continue
            if not hasattr(value, "schunk"):
                raise ValueError("To save a LazyArray, all operands must be persistent Blosc2 array objects")
            if value.schunk.urlpath is None:
                raise ValueError("To save a LazyArray, all operands must be stored on disk/network")
            operand_urlpath = Path(value.schunk.urlpath)
            if carrier_parent is not None and not operand_urlpath.is_absolute():
                ref_urlpath = operand_urlpath.as_posix()
            elif carrier_parent is not None:
                try:
                    ref_urlpath = operand_urlpath.relative_to(carrier_parent).as_posix()
                except ValueError:
                    ref_urlpath = operand_urlpath.as_posix()
            else:
                ref_urlpath = operand_urlpath.as_posix()
            payload["operands"][key] = {"kind": "urlpath", "version": 1, "urlpath": ref_urlpath}
        array = make_b2object_carrier(
            "lazyexpr",
            self.shape,
            self.dtype,
            chunks=self.chunks,
            blocks=self.blocks,
            **kwargs,
        )
        write_b2object_payload(array, payload)
        write_b2object_user_vlmeta(array, self._get_user_vlmeta())
        return array

    @classmethod
    def _new_expr(cls, expression, operands, guess, out=None, where=None, eval_kwargs=None):  # noqa: C901
        native_metadata = (
            guess
            and type(expression) is str
            and type(operands) is dict
            and operands
            and out is None
            and where is None
            and eval_kwargs is None
            and not (_NUMPY_VALUE_PROMOTION and requires_numpy1_semantics(expression, operands))
            and evaluation_mode() == "full"
        )
        metadata = _simple_reduction_metadata(expression, operands) if native_metadata else None
        if metadata is not None:
            renamed, bindings, dtype = metadata
            result = cls(None)
            result.expression, result.operands = renamed, bindings
            result.expression_tosave, result.operands_tosave = expression, operands
            result._eval_kwargs, result._evaluation = eval_kwargs, "full"
            result._dtype, result._shape = dtype, ()
            return result
        text = _arithmetic_recipe_text(expression, operands) if native_metadata else None
        if text is None or "#" in expression or _blacklist_re.search(expression):
            validate_expr(expression)
        if native_metadata:
            from .native_graph import (
                _native_first_array,
                _native_first_syntax,
                _native_plan_cache_key,
            )

            if all(_native_first_array(value) for value in operands.values()):
                graph = None
                renamed = bindings = None
                if text is None:
                    try:
                        graph = parse_expression(expression)
                    except (exceptions.UnsafeDeserializationError, ValueError):
                        graph = (
                            None  # Trusted expressions outside the reviewed grammar keep legacy preparation.
                        )
                    if (
                        graph is not None
                        and graph.names == operands.keys()
                        and (graph.arithmetic or _native_first_syntax(expression))
                    ):
                        tree, nodes = expression_syntax(expression)
                        if (
                            graph.root[0] == "binary"
                            and all(name.isascii() for name in graph.names)
                            and (graph.arithmetic or not any(isinstance(node, ast.Call) for node in nodes))
                        ):
                            text = graph.text
                        else:
                            renamed, bindings = conserve_functions(
                                expression, operands, dict(operands), tree=tree
                            )
                if text is not None:
                    bindings, aliases = {}, {}

                    def rebase(match):
                        name = match[0]
                        if name not in operands:
                            return name
                        value = operands[name]
                        key = aliases.get(id(value))
                        if key is None:
                            key = aliases[id(value)] = f"o{len(bindings)}"
                            bindings[key] = value
                        return key

                    # Canonical numeric text has no quoted strings or attribute names to rewrite.
                    renamed = _IDENTIFIER_RE.sub(rebase, text)
                if renamed is not None:
                    root_kind = "binary" if text is not None else graph.root[0]
                    result = cls(None)
                    result.expression = f"({renamed})"
                    result.operands = bindings
                    result.expression_tosave = expression
                    result.operands_tosave = operands
                    result._eval_kwargs = eval_kwargs
                    result._evaluation = "full"
                    policy = blosc2.jit_config.execution_options()
                    native_jit, native_backend = _jit_from_env(policy["jit"], policy["jit_backend"])
                    if (
                        native_backend is None
                        and policy["fp_accuracy"] == blosc2.FPAccuracy.DEFAULT
                        and root_kind in {"binary", "unary", "compare"}
                        and not re.search(r"\bcopy\s*\(", expression)
                    ):
                        try:
                            from .native_graph import (
                                lower_native_graph,
                                native_weak_scalars_eligible,
                                prepare_resident,
                            )

                            # The reviewed arithmetic subset can get metadata from its execution plan.
                            inputs = result.operands
                            resident = prepare_resident(result.expression, inputs, jit=native_jit)
                            if resident is not None:
                                result._resident_native = resident
                                _, plan, schedule = resident
                                info = {"dtype": plan.inferred_dtype, "shape": resident[0][2]}
                            else:
                                plan, inputs, _ = lower_native_graph(result, jit=native_jit)
                                if not native_weak_scalars_eligible(plan, result.expression, inputs):
                                    raise NotImplementedError(
                                        "Checked scalar metadata requires legacy preparation"
                                    )
                                schedule = plan.specialize(
                                    {name: (value.dtype, value.shape) for name, value in inputs.items()}
                                )
                                info = schedule.info()
                            if plan.stages == 1 and info["dtype"].kind in "biuf":
                                result._dtype = info["dtype"]
                                result._shape = info["shape"]
                                key = _native_plan_cache_key(
                                    result,
                                    native_jit,
                                    {"_getitem": True},
                                    configuration=None if resident is None else resident[0][-1][0],
                                )
                                prepared = (key, (plan, tuple(inputs), False))
                                if all(type(value) is np.ndarray for value in inputs.values()):
                                    result._prepared_native = prepared
                                else:
                                    # Compressed inputs must still pass execution/layout admission before reuse.
                                    result._metadata_native = prepared
                                return result
                        except (NotImplementedError, blosc2.MenudetError, TypeError, ValueError):
                            pass
                    if graph is None:
                        graph = parse_expression(expression)
                    shape = graph.infer_shape(operands)
                    dtype = graph.infer_dtype(operands)
                    if shape is not None and dtype is not None:
                        # Reviewed metadata avoids evaluating synthetic operands.
                        result._dtype = dtype
                        result._shape = shape
                        return result
        graph_shape, graph_dtype = None, None
        if (
            eval_kwargs is None
            and guess
            and evaluation_mode() == "full"
            and "(" in expression
            and all(
                type(v) in (np.ndarray, blosc2.NDArray)
                and v.dtype.kind in "biufc"
                and v.dtype.metadata is None
                for v in operands.values()
            )
        ):
            try:
                graph = parse_expression(expression)
            except (exceptions.UnsafeDeserializationError, ValueError):
                graph = None
            if graph is not None and graph.root[0] in {"call", "method"} and graph.names == operands.keys():
                graph_shape = graph.infer_shape(operands)
                graph_dtype = graph.infer_dtype(operands)
        if evaluation_mode() == "safe":
            graph = parse_expression(expression)
            operands = normalize_operands(operands)
            validate_operands(operands)
            graph_shape = graph.infer_shape(operands)
            graph_dtype = graph.infer_dtype(operands)
            binding = graph.bind_root_reduction(operands)
            if binding is not None:
                normalized, root_shape, graph_dtype = binding
                graph_shape = root_shape if root_shape is not None else graph_shape
                expression = normalized or expression
        expression = convert_to_slice(expression)
        chunks, blocks = None, None
        if guess:
            # The expression has been validated, so we can evaluate it
            # in guessing mode to avoid computing reductions
            # Extract possible numpy scalars
            _expression, local_vars = extract_numpy_scalars(expression)
            _operands = operands | local_vars
            # Check that operands are proper Operands, LazyArray or scalars; if not, convert to NDArray objects
            for op, val in _operands.items():
                if not (isinstance(val, blosc2.Operand | np.ndarray) or np.isscalar(val)):
                    _operands[op] = blosc2.SimpleProxy(val)
            # for scalars just return value (internally converts to () if necessary)
            opshapes = {k: v if not hasattr(v, "shape") else v.shape for k, v in _operands.items()}
            _shape = graph_shape if graph_shape is not None else infer_shape(_expression, opshapes)
            # substitutes with dummy operands (cheap for reductions) and
            # defaults to blosc2 functions (cheap for constructors)
            if graph_shape is not None and graph_dtype is not None:
                # Data-free graph rules supplied metadata. Do not
                # execute that reduction on all-one dummies (ddof may exceed
                # their size even when the real input is perfectly valid).
                new_expr = np.empty((), dtype=graph_dtype)
            else:
                # Handle slices before dummy evaluation: a[10] cannot index a
                # synthetic array of shape (1, 1).
                desliced_expr, desliced_ops = extract_and_replace_slices(_expression, _operands)
                new_expr = _numpy_eval_expr(desliced_expr, desliced_ops, prefer_blosc=True)
            _dtype = (
                graph_dtype
                if graph_dtype is not None
                else (new_expr.dtype if hasattr(new_expr, "dtype") else np.dtype(type(new_expr)))
            )
            if isinstance(new_expr, blosc2.LazyExpr):
                # DO NOT restore the original expression and operands
                # Instead rebase operands and restore only constructors
                expression_, operands_ = conserve_functions(
                    _expression, _operands, new_expr.operands | local_vars
                )
            elif _shape == () and not _operands:  # passed scalars
                expression_ = "o0"
                operands_ = {"o0": evaluate_chunk(_expression)}
            else:
                # An immediate evaluation happened
                # (e.g. all operands are numpy arrays or constructors)
                # or passed "a", "a[:10]", 'sum(a)'
                expression_, operands_ = conserve_functions(_expression, _operands, local_vars)
                if hasattr(new_expr, "chunks") and new_expr.chunks != (1,) * len(_shape):
                    # for constructors with chunks in kwargs, chunks will be specified
                    # for general expression new_expr is just with dummy scalar variables (so ignore)
                    chunks = new_expr.chunks
                    blocks = new_expr.blocks
            new_expr = cls(None)
            new_expr._evaluation = evaluation_mode()
            new_expr.expression = f"({expression_})"  # force parenthesis
            new_expr.operands = operands_
            new_expr.expression_tosave = expression
            new_expr.operands_tosave = operands
            # Cache the dtype and shape (should be immutable)
            new_expr._dtype = _dtype
            new_expr._shape = _shape
            if chunks is not None and blocks is not None:
                new_expr._chunks, new_expr._blocks = chunks, blocks
        else:
            # Create a new LazyExpr object
            new_expr = cls(None)
            new_expr.expression = expression
            new_expr.operands = operands
        if out is not None:
            new_expr._output = out
        if where is not None:
            new_expr._where_args = where
        new_expr._eval_kwargs = eval_kwargs
        new_expr._evaluation = evaluation_mode()
        if evaluation_mode() == "safe":
            record_expression_metadata(new_expr)
        return new_expr


def _dsl_kernel_string_dtype(func, inputs):
    """Output dtype of a string-returning Menudet kernel, per miniexpr.

    Returns None when the kernel is not string-valued or miniexpr cannot type
    it, leaving the existing dtype handling in charge.
    """
    try:
        params = list(getattr(func, "input_names", None) or [])
        if not params or len(params) != len(inputs):
            return None
        dtypes = {}
        for name, arr in zip(params, inputs, strict=True):
            dt = getattr(arr, "dtype", None)
            if dt is None:
                return None
            dtypes[name] = dt
        if not any(np.dtype(dt).kind in "US" for dt in dtypes.values()):
            return None

        from blosc2 import blosc2_ext

        out = blosc2_ext.me_output_dtype(func.dsl_source, dtypes)
    except Exception:
        return None
    if out is None or np.dtype(out).kind not in "US":
        return None
    return np.dtype(out)


def _guard_utf8_udf_inputs(inputs) -> None:
    """Reject variable-length utf8 operands in a UDF, naming the conversion."""
    from blosc2._utf8_array import UTF8Array, utf8_compute_error

    for operand in inputs or ():
        raw = getattr(operand, "raw", operand)  # a CTable Column exposes its container here
        if not isinstance(raw, UTF8Array):
            continue
        name = getattr(operand, "_col_name", None)
        source = f"t[{name!r}]" if name else "arr"
        raise NotImplementedError(
            utf8_compute_error(
                (
                    f"Column {name!r} is a variable-length utf8 column and cannot be a UDF operand."
                    if name
                    else "A variable-length UTF8Array cannot be a UDF operand."
                ),
                source=source,
                compute="blosc2.lazyudf(kernel, (fixed,)).compute()[:]",
                assignable=name is not None,
            )
        )


class LazyUDF(LazyArray):
    def __init__(
        self, func, inputs, dtype, shape=None, chunked_eval=True, jit=None, jit_backend=None, **kwargs
    ):
        # A utf8 operand only duck-types as an array: convert_inputs() would wrap
        # it in a SimpleProxy widened to a fixed <Un, and the output container is
        # then allocated from a StringDType the NDArray dtype round-trip cannot
        # parse -- an obscure "malformed node" ValueError, on every evaluation,
        # whatever the kernel returns.  Refuse it here, where the operand is
        # still recognizable, and name the conversion instead.
        _guard_utf8_udf_inputs(inputs)
        # After this, all the inputs should be np.ndarray or NDArray objects
        self.inputs = convert_inputs(inputs)
        # Get res shape
        if shape is None:
            self._shape = compute_broadcast_shape(self.inputs)
            if self._shape is None:
                raise ValueError(
                    "If all inputs are scalars, pass a `shape` argument to indicate the output shape"
                )
        else:
            self._shape = shape

        if isinstance(func, DSLKernel):
            # Keep the original widest-dtype grouping without copying other operands.
            arrays = [v for v in self.inputs if isinstance(v, blosc2.NDArray) and v.ndim]
            if arrays and all(v.shape == self._shape for v in arrays):
                source = max(arrays, key=lambda v: v.dtype.itemsize)
                self._chunks, self._blocks = source.chunks, source.blocks

        if dtype is None and isinstance(func, DSLKernel) and func.dsl_source is not None:
            # A string-returning DSL kernel needs miniexpr's own width inference:
            # the output container is allocated before evaluation, and nothing on
            # the Python side can predict a concat/case-mapping width.
            dtype = _dsl_kernel_string_dtype(func, self.inputs) or dtype

        self.kwargs = kwargs
        self.kwargs["dtype"] = dtype
        self.kwargs["shape"] = self._shape
        self.kwargs["jit"] = jit
        self.kwargs["jit_backend"] = jit_backend
        in_place = kwargs.get("in_place", False)
        self.kwargs["in_place"] = in_place
        self._dtype = dtype
        self.func = func
        if isinstance(self.func, DSLKernel) and self.func.dsl_error is not None:
            udf_name = getattr(self.func.func, "__name__", self.func.__name__)
            raise DSLSyntaxError(f"Invalid DSL kernel '{udf_name}'.\n{self.func.dsl_error}") from None

        if not isinstance(self.kwargs.get("dparams", {}), dict):
            raise TypeError("dparams should be a dictionary")

        if isinstance(self.func, DSLKernel) and self.func.input_names:
            # DSL kernels are using input names that are extracted from params as a list,
            # and we need to use them for matching variables in miniexpr
            # (instead of the 'o{%d}' notation).
            names = self.func.input_names
            if len(names) != len(self.inputs):
                # Otherwise this surfaces as a bare "zip() argument 2 is longer
                # than argument 1", which names neither the kernel nor the counts.
                udf_name = getattr(self.func.func, "__name__", self.func.__name__)
                raise ValueError(
                    f"DSL kernel {udf_name!r} takes {len(names)} operand(s) "
                    f"({', '.join(names)}), but {len(self.inputs)} were passed."
                )
            self.inputs_dict = dict(zip(names, self.inputs, strict=True))
        else:
            self.inputs_dict = {f"o{i}": obj for i, obj in enumerate(self.inputs)}

    @property
    def dtype(self):
        return self._dtype

    @property
    def nbytes(self):
        return math.prod(self.shape) * np.dtype(self.dtype).itemsize

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def shape(self):
        return self._shape

    @property
    def info(self):
        return InfoReporter(self)

    @property
    def info_items(self):
        inputs = {}
        for key, value in self.inputs_dict.items():
            if isinstance(value, blosc2.Array):
                inputs[key] = f"<{value.__class__.__name__}> {value.shape} {value.dtype}"
            else:
                inputs[key] = str(value)
        return [
            ("type", f"{self.__class__.__name__}"),
            ("inputs", inputs),
            ("shape", self.shape),
            ("dtype", self.dtype),
        ]

    @property
    def chunks(self):
        if hasattr(self, "_chunks"):
            return self._chunks
        if not self.inputs_dict:
            req_chunks = self.kwargs.get("chunks")
            req_blocks = self.kwargs.get("blocks")
            self._chunks, self._blocks = compute_chunks_blocks(
                self.shape, req_chunks, req_blocks, dtype=self.dtype
            )
            return self._chunks
        shape, self._chunks, self._blocks, fast_path = validate_inputs(
            self.inputs_dict, getattr(self, "_out", None)
        )
        if not hasattr(self, "_shape"):
            self._shape = shape
        if self._shape != shape:  # validate inputs only works for elementwise funcs so returned shape might
            fast_path = False  # be incompatible with true output shape
        if not fast_path:
            # Not using the fast path, so we need to compute the chunks/blocks automatically
            self._chunks, self._blocks = compute_chunks_blocks(self.shape, None, None, dtype=self.dtype)
        return self._chunks

    @property
    def blocks(self):
        if not hasattr(self, "_blocks"):
            _ = self.chunks
        return self._blocks

    # TODO: argsort and sort are repeated in LazyExpr; refactor
    def argsort(self, order: str | list[str] | None = None) -> blosc2.LazyArray:
        if self.dtype.fields is None:
            raise NotImplementedError("argsort() can only be used with structured arrays")
        if not hasattr(self, "_where_args") or len(self._where_args) != 1:
            raise ValueError("argsort() can only be used with conditions")
        # Build a new lazy array
        lazy_expr = copy.copy(self)
        # ... and assign the new attributes
        lazy_expr._indices = True
        if order:
            lazy_expr._order = order
        # dtype changes to int64
        lazy_expr._dtype = np.dtype(np.int64)
        return lazy_expr

    def sort(self, order: str | list[str] | None = None) -> blosc2.LazyArray:
        if self.dtype.fields is None:
            raise NotImplementedError("sort() can only be used with structured arrays")
        if not hasattr(self, "_where_args") or len(self._where_args) != 1:
            raise ValueError("sort() can only be used with conditions")
        # Build a new lazy expression
        lazy_expr = copy.copy(self)
        # ... and assign the new attributes
        if order:
            lazy_expr._order = order
        return lazy_expr

    def compute(
        self,
        item=(),
        fp_accuracy: blosc2.FPAccuracy | None = None,
        jit=None,
        jit_backend=None,
        **kwargs,
    ):
        # Get kwargs
        if kwargs is None:
            kwargs = {}
        # Do copy to avoid modifying the original parameters
        aux_kwargs = copy.deepcopy(self.kwargs)

        # Update is not recursive
        resolved_cparams = _resolve_lazyudf_cparams(aux_kwargs, kwargs, self.inputs, self.dtype)
        if resolved_cparams is not None:
            aux_kwargs["cparams"] = resolved_cparams

        aux_dparams = aux_kwargs.get("dparams", {})
        if isinstance(aux_dparams, blosc2.DParams):
            # Convert to dictionary
            aux_dparams = asdict(aux_dparams)
        dparams = kwargs.get("dparams", {})
        if isinstance(dparams, blosc2.DParams):
            # Convert to dictionary
            dparams = asdict(dparams)
        aux_dparams.update(dparams)
        aux_kwargs["dparams"] = aux_dparams

        _ = kwargs.pop("cparams", None)
        _ = kwargs.pop("dparams", None)
        if jit is not None:
            aux_kwargs["jit"] = jit
        if jit_backend is not None:
            aux_kwargs["jit_backend"] = jit_backend
        if fp_accuracy is not None:
            aux_kwargs["fp_accuracy"] = fp_accuracy
        urlpath = kwargs.get("urlpath")
        if urlpath is not None and urlpath == aux_kwargs.get(
            "urlpath",
        ):
            raise ValueError("Cannot use the same urlpath for LazyArray and eval NDArray")
        _ = aux_kwargs.pop("urlpath", None)

        if "out" in kwargs:  # use provided out preferentially
            aux_kwargs["_output"] = kwargs.pop("out")
        elif hasattr(self, "_output"):
            aux_kwargs["_output"] = self._output
        aux_kwargs.update(kwargs)

        # aux_kwargs includes self.shape and self.dtype
        from .dsl_execution import evaluate_dsl_udf

        handled, result = evaluate_dsl_udf(self, item, getitem=False, options=aux_kwargs)
        if handled:
            return result
        return chunked_eval(self.func, self.inputs_dict, item, _getitem=False, **aux_kwargs)

    def __getitem__(self, item):
        from .dsl_execution import evaluate_dsl_udf

        handled, result = evaluate_dsl_udf(self, item, getitem=True, options=self.kwargs)
        if handled:
            return result
        result = chunked_eval(self.func, self.inputs_dict, item, _getitem=True, **self.kwargs)
        return _drop_indexed_axes(result, self.shape, item)

    def save(self, urlpath=None, **kwargs):
        """
        Save the :ref:`LazyUDF` on disk.

        Parameters
        ----------
        urlpath: str
            The path to the file where the LazyUDF will be stored.
        kwargs: Any, optional
            Keyword arguments that are supported by the :func:`empty` constructor.

        Returns
        -------
        out: None

        Notes
        -----
        * All operands must be :ref:`NDArray` or :ref:`C2Array` objects stored on
          disk or a remote server (i.e. they must have a ``urlpath``).
        * Internally normalized source kernels validate as Menudet
          0.1 before saving. Python UDFs and noncompliant kernels reject before
          writing. Block-scalar kernels require the explicit Menudet API.
          Historical source-backed files are unsupported under all loading
          policies; materialize them in a previous release before upgrading.
        """
        if urlpath is None:
            raise ValueError("To save a LazyArray you must provide an urlpath")

        from blosc2.menudet_lazy import menudet_from_lazyudf

        menudet_result = menudet_from_lazyudf(self)
        menudet_result.save(urlpath, **kwargs)
        self.array, self.schunk = menudet_result.array, menudet_result.schunk

    def to_cframe(self) -> bytes:
        return self._to_b2object_carrier().to_cframe()

    def _to_b2object_carrier(self, **kwargs):
        payload = encode_b2object_payload(self)
        if payload is None:
            raise TypeError("Persistent Blosc2 object payload is not supported for this LazyUDF")

        carrier_urlpath = kwargs.get("urlpath")
        carrier_parent = Path(carrier_urlpath).parent if carrier_urlpath is not None else None
        for operand_payload in payload["operands"].values():
            if operand_payload["kind"] not in {"urlpath", "dictstore_key"}:
                continue
            operand_urlpath = Path(operand_payload["urlpath"])
            if carrier_parent is not None and not operand_urlpath.is_absolute():
                ref_urlpath = operand_urlpath.as_posix()
            elif carrier_parent is not None:
                try:
                    ref_urlpath = operand_urlpath.relative_to(carrier_parent).as_posix()
                except ValueError:
                    ref_urlpath = operand_urlpath.as_posix()
            else:
                ref_urlpath = operand_urlpath.as_posix()
            operand_payload["urlpath"] = ref_urlpath

        from blosc2.msgpack_utils import msgpack_packb

        msgpack_packb(payload)
        msgpack_packb(self._get_user_vlmeta())
        array = make_b2object_carrier(
            "menudet",
            self.shape,
            self.dtype,
            chunks=self.chunks,
            blocks=self.blocks,
            **kwargs,
        )
        write_b2object_payload(array, payload)
        write_b2object_user_vlmeta(array, self._get_user_vlmeta())
        return array


def _numpy_eval_expr(expression, operands, prefer_blosc=False):
    npops = {
        key: np.ones(np.ones(len(value.shape), dtype=int), dtype=value.dtype)
        if hasattr(value, "shape")
        else value
        for key, value in operands.items()
    }
    if prefer_blosc:
        # convert blosc arrays to small dummies
        ops = {
            key: blosc2.ones((1,) * len(value.shape), dtype=value.dtype)
            if hasattr(value, "chunks")
            else value  # some of these could be numpy arrays
            for key, value in operands.items()
        }
        # change numpy arrays
        ops = {
            key: np.ones((1,) * len(value.shape), dtype=value.dtype)
            if isinstance(value, np.ndarray)
            else value
            for key, value in ops.items()
        }
    else:  # wasm pathway assumes numpy arrs
        ops = npops

    # Create a globals dict with blosc2 version of functions preferentially
    # (default to numpy func if not implemented in blosc2)
    if prefer_blosc:
        _globals = get_expr_globals(expression)
        _globals |= dtype_symbols
        if all(type(value) is np.ndarray or np.isscalar(value) for value in ops.values()):
            # Blosc2's bare where/copy expect lazy or stored receivers, while
            # these synthetic operands represent ordinary resident NumPy values.
            _globals.update(where=np.where, copy=np.copy)
    else:
        _globals = safe_numpy_globals | dtype_symbols
    try:
        # Dummy values are only for shape/dtype inference. Their artificial
        # domain boundaries must not emit diagnostics for the actual operands.
        with np.errstate(all="ignore"):
            _out = _numpy_eval_datetime_aware(expression, _globals, ops)
    except RuntimeWarning:
        # Sometimes, numpy gets a RuntimeWarning when evaluating expressions
        # with synthetic operands (1's). Try the native/NumPy chunk evaluator.
        # about this.
        ops = npops if blosc2.IS_WASM else ops
        _out = evaluate_chunk(expression, local_dict=ops)
    return _out


def lazyudf(
    func: Callable[[tuple, np.ndarray, tuple[int]], None],
    inputs: Sequence[Any] | None,
    dtype: np.dtype | None = None,
    shape: tuple | list | None = None,
    chunked_eval: bool = True,
    jit: bool | None = None,
    jit_backend: str | None = None,
    **kwargs: Any,
) -> LazyUDF:
    """
    Get a LazyUDF from a python user-defined function.

    Parameters
    ----------
    func: Python function
        The user-defined function to apply to each block. This function will
        always receive the following parameters:

        - `inputs_tuple`: A tuple containing the corresponding slice for the block of each input
          in :paramref:`inputs`.
        - `output`: The buffer to be filled as a multidimensional numpy.ndarray.
        - `offset`: The multidimensional offset corresponding to the start of the block
          being computed. Example signature::

            def myudf(inputs_tuple, output, offset):
                x, y = inputs_tuple
                ...
                output[:] = result
    inputs: Sequence[Any] or None
        The sequence of inputs. Besides objects compliant with the blosc2.Array protocol,
        any other object is supported too, and it will be passed as-is to the
        user-defined function. If not needed, this can be empty, but `shape` must
        be provided.
    dtype: np.dtype
        The resulting ndarray dtype in NumPy format. Required.
    shape: tuple, optional
        The shape of the resulting array. If None, the shape will be guessed from inputs.
    chunked_eval: bool, optional
        Whether to evaluate the function in chunks or not (blocks).
    jit: bool or None, optional
        JIT policy for miniexpr-backed execution:
        ``None`` inherits configured defaults (built-in DSL defaults try JIT),
        ``True`` prefers JIT, ``False`` disables JIT.
    jit_backend: {"tcc", "cc", "js"} or None, optional
        Native builds default to the bundled Tiny C Compiler (``"tcc"``).
        The ``"cc"`` backend uses an installed C compiler with persistent caching.
        Native JIT requests can use the interpreter if compilation or loading
        fails. Pyodide uses the interpreter for prepared source kernels and
        supports a JavaScript bridge (``"js"``) for compatible floating kernels.
        See :ref:`JITOptions` for requirements, diagnostics, and environment settings.
    kwargs: Any, optional
        Keyword arguments that are supported by the :func:`empty` constructor.
        These arguments will be used by the :meth:`LazyArray.__getitem__` and
        :meth:`LazyArray.compute` methods. The
        last one will ignore the `urlpath` parameter passed in this function.
        In addition, one may provide ``in_place``, a bool (default False), which indicates whether
        the function should modify the output directly (rather than chunks of the output, which
        are later written to output). Example::

            def inplace_udf(inputs_tuple, output, offset):
                x, y = inputs_tuple
                ...
                out[3] += 1

    Returns
    -------
    out: :ref:`LazyUDF`
        A :ref:`LazyUDF` is returned.

    Notes
    -----
    Menudet functions and kernels are not accepted by this constructor. Call a
    decorated function as ``function(*inputs)``, or bind a specialized kernel
    with ``kernel.lazy({name: operand, ...})``. See
    https://blosc.org/python-blosc2/guides/migrating_to_menudet.html.

    Examples
    --------
    >>> import blosc2
    >>> import numpy as np
    >>> dtype = np.float64
    >>> shape = [3, 3]
    >>> size = shape[0] * shape[1]
    >>> a = np.linspace(0, 10, num=size, dtype=dtype).reshape(shape)
    >>> b = np.linspace(10, 20, num=size, dtype=dtype).reshape(shape)
    >>> a1 = blosc2.asarray(a)
    >>> b1 = blosc2.asarray(b)
    >>> # Define a user-defined function that will be applied to each block of data
    >>> def my_function(inputs_tuple, output, offset):
    >>>     a, b = inputs_tuple
    >>>     output[:] = a + b
    >>> # Create a LazyUDF object using the user-defined function
    >>> lazy_udf = blosc2.lazyudf(my_function, [a1, b1], dtype)
    >>> type(lazy_udf)
    <class 'blosc2.lazyexpr.LazyUDF'>
    >>> f"Result of LazyUDF evaluation: {lazy_udf[:]}"
    Result of LazyUDF evaluation:
            [[10.  12.5 15. ]
            [17.5 20.  22.5]
            [25.  27.5 30. ]]
    """
    if isinstance(func, blosc2.MenudetFunction):
        raise TypeError(
            "lazyudf() does not accept a MenudetFunction; call function(*inputs) directly. "
            "See https://blosc.org/python-blosc2/guides/migrating_to_menudet.html"
        )
    if isinstance(func, blosc2.MenudetKernel):
        raise TypeError(
            "lazyudf() does not accept a MenudetKernel; use kernel.lazy({name: operand, ...}). "
            "See https://blosc.org/python-blosc2/guides/migrating_to_menudet.html"
        )
    if isinstance(func, DSLKernel) and func.dsl_error is not None:
        udf_name = getattr(func.func, "__name__", func.__name__)
        raise DSLSyntaxError(f"Invalid DSL kernel '{udf_name}'.\n{func.dsl_error}") from None
    # Ahead of the dtype inference below, which a StringDType operand fails with
    # a bare NumPy promotion error naming neither the column nor the way out.
    _guard_utf8_udf_inputs(inputs)
    if dtype is None:
        if isinstance(func, DSLKernel):
            dep_dtypes = [arr.dtype for arr in (inputs or []) if hasattr(arr, "dtype")]
            if not dep_dtypes:
                raise TypeError(
                    "Cannot infer dtype for DSL kernel with no array inputs; pass dtype= explicitly."
                )
            # A string-returning kernel is not a promotion of its inputs: only
            # miniexpr knows the concat/case-mapping width bound.
            dtype = _dsl_kernel_string_dtype(func, inputs) or np.result_type(*dep_dtypes)
        else:
            raise TypeError("dtype is required for non-DSL UDFs.")
    return LazyUDF(func, inputs, dtype, shape, chunked_eval, jit, jit_backend, **kwargs)


def seek_operands(names, local_dict=None, global_dict=None, _frame_depth: int = 2):
    """
    Get the arguments based on the names.
    """
    call_frame = sys._getframe(_frame_depth)

    clear_local_dict = False
    if local_dict is None:
        local_dict = call_frame.f_locals
        clear_local_dict = True
    try:
        frame_globals = call_frame.f_globals
        if global_dict is None:
            global_dict = frame_globals

        # If `call_frame` is the top frame of the interpreter we can't clear its
        # `local_dict`, because it is actually the `global_dict`.
        clear_local_dict = clear_local_dict and frame_globals is not local_dict

        op_dict = {}
        for name in names:
            try:
                a = local_dict[name]
            except KeyError:
                a = global_dict[name]
            op_dict[name] = a
    finally:
        # If we generated local_dict via an explicit reference to f_locals,
        # clear the dict to prevent creating extra ref counts in the caller's scope
        if clear_local_dict and hasattr(local_dict, "clear"):
            local_dict.clear()

    return op_dict


def _resolve_eval_kwargs(eval_kwargs, ne_args):
    """Normalize the public legacy option name without changing caller frames."""
    if ne_args is None:
        return eval_kwargs
    if eval_kwargs is not None:
        raise TypeError("Pass only one of 'eval_kwargs' and the legacy 'ne_args' alias")
    return ne_args


def lazyexpr(
    expression: str | bytes | LazyArray | blosc2.NDArray,
    operands: dict | None = None,
    out: blosc2.Array = None,
    where: tuple | list | None = None,
    local_dict: dict | None = None,
    global_dict: dict | None = None,
    eval_kwargs: dict | None = None,
    _frame_depth: int = 2,
    *,
    evaluation: str | None = None,
    ne_args: dict | None = None,
) -> LazyExpr:
    """
    Get a LazyExpr from an expression.

    Parameters
    ----------
    expression: str or bytes or LazyExpr or NDArray
        The expression to evaluate, using supported numerical and array operations.
        If a LazyExpr is passed, the expression will be
        updated with the new operands.
    operands: dict[blosc2.Array], optional
        The dictionary with operands. Supported values are Python scalars,
        or any instance that is blosc2.Array compliant.
        If None, the operands will be seeked in the local and global dictionaries.
    out: blosc2.Array, optional
        The output array where the result will be stored. If not provided,
        a new NumPy array will be created and returned.
        Eligible one-dimensional compressed inputs use the miniexpr prefilter
        to write directly into this new NumPy allocation, without storing an
        intermediate Blosc2 result. A supplied NumPy output uses bounded chunk
        scratch instead. Other layouts retain the regular evaluation paths.
    where: tuple, list, optional
        A sequence of arguments for the where clause in the expression.
    local_dict: dict, optional
        The local dictionary to use when looking for operands in the expression.
        If not provided, the local dictionary of the caller will be used.
    global_dict: dict, optional
        The global dictionary to use when looking for operands in the expression.
        If not provided, the global dictionary of the caller will be used.
    eval_kwargs: dict, optional
        Expression evaluation options, validated independently of backend.
    ne_args: dict, optional
        Compatibility alias for ``eval_kwargs``. Do not pass both names.
    _frame_depth: int, optional
        The depth of the frame to use when looking for operands in the expression.
        The default value is 2.


    Returns
    -------
    out: :ref:`LazyExpr`
        A :ref:`LazyExpr` is returned.

    Examples
    --------
    >>> import blosc2
    >>> import numpy as np
    >>> dtype = np.float64
    >>> shape = [3, 3]
    >>> size = shape[0] * shape[1]
    >>> a = np.linspace(0, 5, num=size, dtype=dtype).reshape(shape)
    >>> b = np.linspace(0, 5, num=size, dtype=dtype).reshape(shape)
    >>> a1 = blosc2.asarray(a)
    >>> a1[:]
    [[0.    0.625 1.25 ]
    [1.875 2.5   3.125]
    [3.75  4.375 5.   ]]
    >>> b1 = blosc2.asarray(b)
    >>> expr = 'a * b + 2'
    >>> operands = { 'a': a1, 'b': b1 }
    >>> lazy_expr = blosc2.lazyexpr(expr, operands=operands)
    >>> f"Lazy expression created: {lazy_expr}"
    Lazy expression created: a * b + 2
    >>> lazy_expr[:]
    [[ 2.        2.390625  3.5625  ]
    [ 5.515625  8.25     11.765625]
    [16.0625   21.140625 27.      ]]
    """
    eval_kwargs = _resolve_eval_kwargs(eval_kwargs, ne_args)
    if evaluation is not None:
        with expression_evaluation(evaluation):
            return lazyexpr(
                expression,
                operands,
                out,
                where,
                local_dict,
                global_dict,
                eval_kwargs,
                _frame_depth=_frame_depth + 1,
            )
    if isinstance(expression, str) and evaluation_mode() == "safe":
        parse_expression(expression)
    if operands is not None and isinstance(expression, str):
        # Keep the UTF-8 span budget and output container across expressions.
        from blosc2._utf8_array import UTF8Array, UTF8LazyExpr

        if any(isinstance(v, UTF8Array) for v in operands.values()):
            if out is not None or where is not None:
                raise NotImplementedError(
                    "'out' and 'where' are not supported for expressions over a bare "
                    "UTF8Array; use a CTable column, which supports both."
                )
            return UTF8LazyExpr(expression, operands, eval_kwargs=eval_kwargs)

    if isinstance(expression, LazyExpr):
        if operands is not None:
            expression.operands.update(operands)
        if out is not None:
            expression._output = out
        expression._eval_kwargs = eval_kwargs
        if where is not None:
            where_args = {"_where_x": where[0], "_where_y": where[1]}
            expression._where_args = where_args
        return expression
    elif isinstance(expression, blosc2.NDArray):
        operands = {"o0": expression}
        return LazyExpr._new_expr("o0", operands, guess=False, out=out, where=where, eval_kwargs=eval_kwargs)

    if operands is None:
        # Try to get operands from variables in the stack
        operand_set = get_expr_operands(expression)
        # If no operands are found, raise an error
        if operand_set:
            # Look for operands in the stack
            operands = seek_operands(operand_set, local_dict, global_dict, _frame_depth=_frame_depth)
        else:
            # No operands found in the expression. Maybe a constructor?
            constructor = _has_any_constructor_call(expression)
            if not constructor and parse_expression(expression).names:
                # Approved constant-only numerical expressions are valid too;
                # parsing, rather than Python eval, decides whether to admit them.
                raise ValueError("No operands nor constructors found in the expression")
            # _new_expr will take care of the constructor, but needs an empty dict in operands
            operands = {}

    return LazyExpr._new_expr(
        expression, operands, guess=True, out=out, where=where, eval_kwargs=eval_kwargs
    )


def _reconstruct_lazyudf(expr, lazyarray, operands_dict, array):
    """Recognize the retired source recipe without executing Python."""
    raise blosc2.UnsupportedLegacyRecipeError()


def open_lazyarray(array):
    from blosc2.deserialization import DeserializeMode, get_deserialize
    from blosc2.exceptions import UnsafeDeserializationError

    value = array.schunk.meta["LazyArray"]
    if value == LazyArrayEnum.UDF.value:
        raise blosc2.UnsupportedLegacyRecipeError()
    policy = get_deserialize(array)
    if policy is not DeserializeMode.FULL:
        raise UnsafeDeserializationError("legacy LazyArray")
    lazyarray = array.schunk.vlmeta["_LazyArray"]
    if value == LazyArrayEnum.Expr.value:
        expr = lazyarray["expression"]
    else:
        raise ValueError("Argument `array` is not LazyExpr or LazyUDF instance.")

    operands = lazyarray["operands"]
    parent_path = Path(array.schunk.urlpath).parent
    operands_dict = {}
    missing_ops = {}
    for key, v in operands.items():
        if isinstance(v, str):
            v = parent_path / v
            try:
                op = blosc2.open(v, mode="r", deserialize=policy)
            except FileNotFoundError:
                missing_ops[key] = v
            else:
                operands_dict[key] = op
        elif isinstance(v, dict):
            # C2Array
            operands_dict[key] = blosc2.C2Array(
                pathlib.Path(v["path"]).as_posix(),
                urlbase=v["urlbase"],
            )
        else:
            raise TypeError("Error when retrieving the operands")

    if missing_ops:
        exc = exceptions.MissingOperands(expr, missing_ops)
        exc.expr = expr
        exc.missing_ops = missing_ops
        raise exc

    # LazyExpr
    if value == LazyArrayEnum.Expr.value:
        new_expr = LazyExpr._new_expr(expr, operands_dict, guess=True, out=None, where=None)

    # Make the array info available for the user (only available when opened from disk)
    new_expr.array = array
    # We want to expose schunk too, so that .info() can be used on the LazyArray
    new_expr.schunk = array.schunk
    new_expr._set_user_vlmeta(read_b2object_user_vlmeta(array), sync=False)
    return new_expr


# NumExpr-style convenience interface with backend-independent contracts.
@dataclass(frozen=True, slots=True)
class _EvaluateRecipe:
    """Operand-free construction metadata and optional immutable resident schedule."""

    expression: str
    bindings: tuple
    dtype: np.dtype
    shape: tuple
    chunks: tuple | None
    blocks: tuple | None
    resident: tuple | None = None


_evaluate_recipe_cache = OrderedDict()
_evaluate_recipe_lock = threading.Lock()
_EVALUATE_RECIPE_CACHE_SIZE = 128


@lru_cache(maxsize=128)
def _evaluate_recipe_names(expression):
    """Restrict caching to reviewed elementwise syntax with literal constants."""
    if type(expression) is not str:
        return None
    names = arithmetic_names(expression)
    if names is not None:
        return names or None
    try:
        graph = parse_expression(expression)
        if graph.arithmetic:
            return tuple(sorted(graph.names)) or None
        tree, nodes = expression_syntax(expression)
    except (exceptions.UnsafeDeserializationError, ValueError, SyntaxError):
        return None
    allowed = (
        ast.Expression,
        ast.Name,
        ast.Load,
        ast.Constant,
        ast.BinOp,
        ast.UnaryOp,
        ast.Compare,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.FloorDiv,
        ast.Mod,
        ast.Pow,
        ast.LShift,
        ast.RShift,
        ast.UAdd,
        ast.USub,
        ast.Invert,
        ast.BitAnd,
        ast.BitOr,
        ast.BitXor,
        ast.Eq,
        ast.NotEq,
        ast.Lt,
        ast.LtE,
        ast.Gt,
        ast.GtE,
    )
    from .native_graph import NATIVE_ELEMENTWISE_CALLS, REDUCERS

    calls = {
        **NATIVE_ELEMENTWISE_CALLS,
        **dict.fromkeys(REDUCERS, 1),
        "ones_like": 1,
        "contains": 2,
    }
    for node in nodes:
        if isinstance(node, ast.Call):
            if (
                not isinstance(node.func, ast.Name)
                or node.func.id not in calls
                or node.keywords
                or len(node.args) != calls[node.func.id]
            ):
                return None
        elif not isinstance(node, allowed):
            return None
    return tuple(sorted(graph.names)) or None


def _prepare_cached_evaluate(expression, local_dict, global_dict, optimization="aggressive"):
    if type(expression) is not str or len(expression) > 65536:
        return None
    names = _evaluate_recipe_names(expression)
    if names is None:
        return None
    # seek_operands -> this helper -> evaluate -> user; preserve evaluate's
    # ordinary caller-local/global resolution, including explicitly supplied dicts.
    inputs = seek_operands(names, local_dict, global_dict, _frame_depth=3)
    if any(
        type(value) not in (np.ndarray, blosc2.NDArray)
        or value.dtype.kind not in "biufcS"
        or not value.dtype.isnative
        or value.dtype.metadata is not None
        for value in inputs.values()
    ) or len({id(value) for value in inputs.values()}) != len(inputs):
        # Avoid ambiguous alias-to-name mappings and scalar capture semantics.
        return lazyexpr(expression, operands=inputs, eval_kwargs=None)
    validate_operands(inputs)
    mode = evaluation_mode()
    signature = tuple(
        (
            name,
            type(value),
            value.dtype,
            tuple(value.shape),
            value.chunks if type(value) is blosc2.NDArray else None,
            value.blocks if type(value) is blosc2.NDArray else None,
        )
        for name, value in inputs.items()
    )
    key = (expression, signature, mode, optimization, blosc2.jit_config.execution_options()["math_backend"])
    with _evaluate_recipe_lock:
        recipe = _evaluate_recipe_cache.get(key)
        if recipe is not None:
            _evaluate_recipe_cache.move_to_end(key)
    from .native_graph import prepare_resident

    policy = blosc2.jit_config.execution_options()
    native_jit, native_backend = _jit_from_env(policy["jit"], policy["jit_backend"])
    resident = prepare_resident(
        expression,
        inputs,
        jit=native_jit,
        jit_backend=native_backend,
        cached=recipe.resident if recipe is not None else None,
        optimization=optimization,
    )
    if resident is not None and (recipe is None or resident is not recipe.resident):
        # Division, comparisons and mixed inputs can produce a different dtype from every operand.
        info = resident[2].info()
        recipe = _EvaluateRecipe(
            expression,
            tuple((name, name) for name in inputs),
            info["dtype"],
            info["shape"],
            None,
            None,
            resident,
        )
        with _evaluate_recipe_lock:
            _evaluate_recipe_cache[key] = recipe
            _evaluate_recipe_cache.move_to_end(key)
            while len(_evaluate_recipe_cache) > _EVALUATE_RECIPE_CACHE_SIZE:
                _evaluate_recipe_cache.popitem(last=False)
    elif recipe is None:
        expr = lazyexpr(expression, operands=inputs, eval_kwargs=None)
        # Match constructor-renamed bindings to original names without retaining
        # arrays in either the cache key or recipe. Aliased inputs were excluded.
        source_names = {id(value): name for name, value in inputs.items()}
        if any(id(value) not in source_names for value in expr.operands.values()):
            return expr
        recipe = _EvaluateRecipe(
            expr.expression,
            tuple((name, source_names[id(value)]) for name, value in expr.operands.items()),
            np.dtype(expr.dtype),
            tuple(expr.shape),
            tuple(expr._chunks) if hasattr(expr, "_chunks") else None,
            tuple(expr._blocks) if hasattr(expr, "_blocks") else None,
        )
        with _evaluate_recipe_lock:
            _evaluate_recipe_cache[key] = recipe
            _evaluate_recipe_cache.move_to_end(key)
            while len(_evaluate_recipe_cache) > _EVALUATE_RECIPE_CACHE_SIZE:
                _evaluate_recipe_cache.popitem(last=False)
        return expr
    if resident is not None:
        return resident, inputs
    expr = LazyExpr(None)
    expr.expression = recipe.expression
    expr.operands = {name: inputs[source] for name, source in recipe.bindings}
    expr.expression_tosave = expression
    expr.operands_tosave = dict(inputs)
    expr._dtype, expr._shape = recipe.dtype, recipe.shape
    if recipe.chunks is not None:
        expr._chunks, expr._blocks = recipe.chunks, recipe.blocks
    expr._eval_kwargs = None
    expr._evaluation = mode
    if mode == "safe":
        record_expression_metadata(expr)
    return expr


def validate_evaluate_options(options):
    """Validate public options before choosing a numerical backend."""
    unknown = options.keys() - {"order", "casting", "optimization"}
    if unknown:
        raise ValueError(f"Unknown keyword argument {sorted(unknown)[0]!r}")
    order = options.get("order", "K")
    if not isinstance(order, str) or order.upper() not in {"C", "F", "A", "K"}:
        raise ValueError("order must be one of 'C', 'F', 'A', or 'K'")
    if options.get("optimization", "aggressive") not in ("none", "moderate", "aggressive"):
        raise ValueError("optimization must be 'none', 'moderate', or 'aggressive'")
    # Ask NumPy to validate the casting spelling even when no output was supplied.
    np.can_cast(np.dtype("float64"), np.dtype("float64"), casting=options.get("casting", "same_kind"))


def _check_casting(source, target, options):
    casting = options.get("casting", "same_kind")
    if not np.can_cast(source, target, casting=casting):
        raise TypeError(f"Cannot cast result from {source} to {target} with casting={casting!r}")


def _evaluate_ordered_output(expr, order):
    """Allocate using NumPy's broadcast iteration order without reading operands."""
    arrays = [value for value in expr.operands.values() if type(value) is np.ndarray]
    if order == "C" or not arrays:
        return np.empty(expr.shape, dtype=expr.dtype, order="F" if order == "F" else "C")
    try:
        broadcast_shape = np.broadcast_shapes(*(value.shape for value in arrays))
    except ValueError:
        broadcast_shape = None  # Reduced intermediates may broadcast even when inputs do not.
    if broadcast_shape == expr.shape:
        with np.nditer(
            [*arrays, None],
            flags=["zerosize_ok", "refs_ok"],
            op_flags=[["readonly"] for _ in arrays] + [["writeonly", "allocate"]],
            op_dtypes=[None for _ in arrays] + [expr.dtype],
            order=order,
        ) as iterator:
            return iterator.operands[-1]
    # Reductions/shape-changing expressions do not share the input iteration domain.
    fortran = order == "F" or (order in {"A", "K"} and all(a.flags.f_contiguous for a in arrays))
    return np.empty(expr.shape, dtype=expr.dtype, order="F" if fortran else "C")


def _array_owner(value):
    while True:
        base = value.obj if isinstance(value, memoryview) else getattr(value, "base", None)
        if base is None:
            return value
        value = base


@remember_evaluation
@blosc2.jit_config.scope_compute_options("jit", "jit_backend", "math_backend", "fp_accuracy")
def evaluate(
    ex: str,
    local_dict: dict | None = None,
    global_dict: dict | None = None,
    out: blosc2.Array = None,
    *,
    jit: bool | None = None,
    jit_backend: str | None = None,
    math_backend: str | None = None,
    fp_accuracy: blosc2.FPAccuracy | None = None,
    **kwargs: Any,
) -> blosc2.Array:
    """
    Evaluate a string expression using the Blosc2 compute engine.

    The NumExpr-style interface accepts NumPy arrays and Blosc2 NDArrays in
    the same expression. C-Blosc2 reads compressed operands in bounded tiles
    and runs built-in arithmetic with MiniExpr.

    Repeated array-only reviewed arithmetic, math and reduction expressions
    without extra options reuse a bounded, operand-free preparation recipe.
    Current inputs and any supplied output are rebound on every call; otherwise
    a fresh NumPy output is allocated. Neither operand/output arrays nor numerical
    results are retained in the cache.

    Aligned C-contiguous native numeric maps with matching operand shapes bind
    directly to immutable native schedules, avoiding general lazy/storage dispatch.
    Large partitionable maps retain parallel execution with the current thread count.

    Eligible numeric arithmetic and elementwise math calls use the native
    Menudet kernels, including explicit NumPy or Blosc2 destinations. Compressed
    destinations retain bounded input tiles; matching floating storage grids use
    the compression prefilter. Unsupported signatures, aliasing and explicit
    accuracy policies retain the existing dispatch rules. Explicit compiler options
    on eligible resident maps use the option-aware Menudet compiler without
    routing through general chunk execution.

    Eligible expressions default to native interpretation through the shared
    native structural policy (single-return expression versus program), also used
    by Menudet kernels and graph-generated maps. Explicit JIT settings from
    :func:`blosc2.set_jit_options`, :func:`blosc2.jit_options` or ``ME_DSL_JIT``
    retain their existing precedence. For example, use
    ``with blosc2.jit_options(jit=True):`` to opt into best-effort JIT execution.

    Parameters
    ----------
    ex: str
        The expression to evaluate.
    local_dict: dict, optional
        The local dictionary to use when looking for operands in the expression.
        If not provided, the local dictionary of the caller will be used.
    global_dict: dict, optional
        The global dictionary to use when looking for operands in the expression.
        If not provided, the global dictionary of the caller will be used.
    out: blosc2.Array, optional
        The output array where the result will be stored. If not provided,
        a new NumPy array will be created and returned.
    jit, jit_backend, math_backend, fp_accuracy : optional
        Per-call overrides for :ref:`JITOptions`. ``None`` inherits the current
        settings. Unsupported array expressions raise before execution.
    kwargs: Any, optional
        Accepted options are ``order``, ``casting`` and ``optimization``.
        ``optimization`` defaults to ``"aggressive"``, matching NumExpr's default.
        Constant real floating-point squares use multiplication. Aggressive optimization allows
        native multiplication chains for constant integer powers, including negative
        exponents. These can change rounding and floating-point status, but do not
        enable global fast-math or alter integer/complex base semantics. Explicit
        ``"moderate"`` or ``"none"`` retains general power for other exponents;
        constant squares still use multiplication.
        ``casting`` defaults to ``"same_kind"`` and controls conversion into an
        explicit destination, not arithmetic precision.
        ``order`` controls newly allocated NumPy output: ``"C"`` or ``"F"``
        requests contiguous row-major or column-major storage, ``"A"`` follows
        Fortran-contiguous operands when possible, and ``"K"`` (default)
        follows operand iteration order. An explicit output retains its layout
        and identity, including when it is empty. Blosc2 consumes ``order`` as
        an allocation policy. Native destination descriptors support strided
        outputs. An unsupported operation raises before execution.
        The legacy ``truediv``, ``sanitize`` and ``disable_cache`` options are no
        longer accepted. Division follows NumPy semantics, validation follows
        the expression evaluation policy, and preparation caches are automatic.

    Returns
    -------
    out: blosc2.Array
        The result of the expression evaluation.  If out is provided, the result
        will be stored in out and returned at the same time.

    Examples
    --------
    >>> import blosc2
    >>> import numpy as np
    >>> dtype = np.float64
    >>> shape = [3, 3]
    >>> size = shape[0] * shape[1]
    >>> a = np.linspace(0, 5, num=size, dtype=dtype).reshape(shape)
    >>> b = blosc2.linspace(0, 5, num=size, dtype=dtype, shape=shape)
    >>> expr = 'a * b + 2'
    >>> out = blosc2.evaluate(expr)
    >>> out
    [[ 2.        2.390625  3.5625  ]
    [ 5.515625  8.25     11.765625]
    [16.0625   21.140625 27.      ]]
    """
    if kwargs:
        validate_evaluate_options(kwargs)
    optimization = kwargs.pop("optimization", "aggressive")
    order = kwargs.pop("order", "K")
    order = order.upper()
    lexpr = _prepare_cached_evaluate(ex, local_dict, global_dict, optimization) if not kwargs else None
    if isinstance(lexpr, tuple):
        from .native_graph import _native_cached_output_ok, execute_resident

        resident, inputs = lexpr
        if order in {"C", "A", "K"} and (
            out is None
            or (
                type(out) is np.ndarray
                and out.flags.c_contiguous
                and _native_cached_output_ok(inputs, resident[2], out)
                and not any(_array_owner(value) is _array_owner(out) for value in inputs.values())
            )
        ):
            # Admission and policy were resolved for these current arrays; execution never falls back.
            return execute_resident(resident, inputs, out=out)[0]
        # Layout/casting/storage requests retain the public output preflight and the same native plan.
        lexpr = LazyExpr(None)
        lexpr.expression = ex
        lexpr.operands = inputs
        lexpr.expression_tosave, lexpr.operands_tosave = ex, dict(inputs)
        info = resident[2].info()
        lexpr._dtype, lexpr._shape = info["dtype"], info["shape"]
        lexpr._eval_kwargs, lexpr._evaluation = None, evaluation_mode()
        lexpr._resident_native = resident
        if lexpr._evaluation == "safe":
            record_expression_metadata(lexpr)
    if lexpr is None:
        lexpr = lazyexpr(
            ex,
            local_dict=local_dict,
            global_dict=global_dict,
            out=out,
            eval_kwargs=kwargs or None,
            _frame_depth=3,
        )
    lexpr._optimization = optimization
    if out is None and (
        order == "F"
        or (
            order in {"A", "K"}
            and any(
                type(value) is np.ndarray and not value.flags.c_contiguous
                for value in lexpr.operands.values()
            )
        )
    ):
        out = _evaluate_ordered_output(lexpr, order)
    if out is not None:
        if type(out) is np.ndarray:
            if not out.flags.writeable:
                raise ValueError("output array is read-only")
            _check_casting(lexpr.dtype, out.dtype, kwargs)
            if np.broadcast_shapes(lexpr.shape, out.shape) != out.shape:
                raise ValueError("output shape cannot hold the expression result")
            # Snapshot overlapping inputs before any writes, including shifted
            # views. NumExpr's copy opcode itself is not overlap-safe.
            lexpr.operands = {
                name: value.copy()
                if type(value) is np.ndarray
                and (_array_owner(value) is _array_owner(out) or np.shares_memory(value, out))
                else value
                for name, value in lexpr.operands.items()
            }
        lexpr._output = out
        # The user specified an output array
        result = lexpr.compute()
        if type(out) is np.ndarray and out.size == 0 and np.shape(result) == out.shape:
            return out
        return result
    # The user did not specify an output array, so return a NumPy array
    return lexpr[()]


if __name__ == "__main__":
    from time import time

    # Create initial containers
    na1 = np.linspace(0, 10, 10_000_000, dtype=np.float64)
    a1 = blosc2.asarray(na1)
    na2 = np.copy(na1)
    a2 = blosc2.asarray(na2)
    na3 = np.copy(na1)
    a3 = blosc2.asarray(na3)
    na4 = np.copy(na1)
    a4 = blosc2.asarray(na4)
    # Interesting slice
    # sl = None
    sl = slice(0, 10_000)
    # Create a simple lazy expression
    expr = a1 + a2
    print(expr)
    t0 = time()
    nres = na1 + na2
    print(f"Elapsed time (numpy, [:]): {time() - t0:.3f} s")
    t0 = time()
    nres = evaluate_chunk("na1 + na2")
    print(f"Elapsed time (native/NumPy, [:]): {time() - t0:.3f} s")
    nres = nres[sl] if sl is not None else nres
    t0 = time()
    res = expr.compute(item=sl)
    print(f"Elapsed time (evaluate): {time() - t0:.3f} s")
    res = res[sl] if sl is not None else res[:]
    t0 = time()
    res2 = expr[sl]
    print(f"Elapsed time (getitem): {time() - t0:.3f} s")
    np.testing.assert_allclose(res, nres)
    np.testing.assert_allclose(res2, nres)

    # Complex lazy expression
    expr = blosc2.tan(a1) * (blosc2.sin(a2) * blosc2.sin(a2) + blosc2.cos(a3)) + (blosc2.sqrt(a4) * 2)
    # expr = blosc2.sin(a1) + 2 * a1 + 1
    expr += 2
    print(expr)
    t0 = time()
    nres = np.tan(na1) * (np.sin(na2) * np.sin(na2) + np.cos(na3)) + (np.sqrt(na4) * 2) + 2
    # nres = np.sin(na1[:]) + 2 * na1[:] + 1 + 2
    print(f"Elapsed time (numpy, [:]): {time() - t0:.3f} s")
    t0 = time()
    nres = evaluate_chunk("tan(na1) * (sin(na2) * sin(na2) + cos(na3)) + (sqrt(na4) * 2) + 2")
    print(f"Elapsed time (native/NumPy, [:]): {time() - t0:.3f} s")
    nres = nres[sl] if sl is not None else nres
    t0 = time()
    res = expr.compute(sl)
    print(f"Elapsed time (evaluate): {time() - t0:.3f} s")
    res = res[sl] if sl is not None else res[:]
    t0 = time()
    res2 = expr[sl]
    print(f"Elapsed time (getitem): {time() - t0:.3f} s")
    np.testing.assert_allclose(res, nres)
    np.testing.assert_allclose(res2, nres)
    print("Everything is working fine")
