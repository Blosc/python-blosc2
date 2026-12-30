"""Native graph lowering; Python is metadata/storage frontend only.

Plans own scalar captures, not operand results. This module contains no fallback
to an unrelated expression engine. Table selections, opaque operands and nested
lazy values are deliberately outside the eligible subset.
"""

from __future__ import annotations

import ast
import json
import math
import operator
import os
import struct
import sys
import tempfile
import threading
import warnings
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from functools import lru_cache

import numpy as np

from .expression_graph import (
    _NUMPY_VALUE_PROMOTION,
    FLOAT32_MAX,
    bind_map_precision,
    bind_numpy1_scalars,
    expression_syntax,
    parse_expression,
    requires_numpy1_semantics,
    validate_operands,
)
from .storage_readers import StorageReader

SCAN_ALIASES = {"cumsum": "cumulative_sum", "cumprod": "cumulative_prod"}
SCAN_OPERATIONS = {"cumulative_sum", "cumulative_prod"}
REDUCERS = (
    {"sum", "prod", "min", "max", "any", "all", "argmin", "argmax"} | SCAN_OPERATIONS | SCAN_ALIASES.keys()
)
PARALLEL_GRAPH_REDUCERS = {"sum", "min", "max", "any", "all"}
GRAPH_REDUCERS = REDUCERS | {"mean", "var", "std"}
TRUTH_GRAPH_REDUCERS = {"any", "all"}
# The compression prefilter pays fixed worker and decoder-context setup. Below
# this size the legacy chunked route is at least as fast and keeps its own JIT
# tracing, so the adapter must not claim these requests.
MINIMUM_PREFILTER_ITEMS = 4_096
_CHECKED_OUTPUT_STAGING_BYTES = 64 * 1024**2
_NATIVE_PLAN_CACHE_SIZE = 128
_native_plan_cache = OrderedDict()
_native_plan_cache_lock = threading.Lock()
_NATIVE_CASTS = {
    "bool",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "float32",
    "float64",
}
NATIVE_ELEMENTWISE_CALLS = {
    **dict.fromkeys(_NATIVE_CASTS, 1),
    **dict.fromkeys(
        (
            "abs",
            "positive",
            "negative",
            "copy",
            "fabs",
            "sqrt",
            "cbrt",
            "sin",
            "cos",
            "tan",
            "asin",
            "acos",
            "atan",
            "arcsin",
            "arccos",
            "arctan",
            "sinh",
            "cosh",
            "tanh",
            "asinh",
            "acosh",
            "atanh",
            "arcsinh",
            "arccosh",
            "arctanh",
            "exp",
            "exp2",
            "expm1",
            "exp10",
            "log",
            "log2",
            "log10",
            "log1p",
            "erf",
            "erfc",
            "lgamma",
            "tgamma",
            "ceil",
            "floor",
            "trunc",
            "round",
            "rint",
            "reciprocal",
            "square",
            "sign",
            "real",
            "imag",
            "conj",
            "sinpi",
            "cospi",
            "isfinite",
            "isinf",
            "isnan",
            "signbit",
        ),
        1,
    ),
    **dict.fromkeys(
        (
            "atan2",
            "arctan2",
            "copysign",
            "fdim",
            "hypot",
            "nextafter",
            "fmod",
            "remainder",
            "pow",
            "power",
            "minimum",
            "maximum",
            "fmin",
            "fmax",
            "logaddexp",
            "complex",
            "ldexp",
        ),
        2,
    ),
    "fma": 3,
    "clip": 3,
    "where": 3,
}


def _native_first_operand(value, *, allow_empty=False, allow_complex=False):
    import blosc2

    if type(value) is complex:
        return allow_complex
    if type(value) in (np.ndarray, blosc2.NDArray) or isinstance(value, np.generic):
        if allow_complex and value.dtype.kind == "c":
            return value.dtype.isnative and value.dtype.itemsize in (8, 16)
        if (
            value.dtype.kind not in "biuf"
            or value.dtype.itemsize > 8
            or not value.dtype.isnative
            or value.dtype == np.dtype("float16")
        ):
            return False
        if type(value) in (np.ndarray, blosc2.NDArray):
            return bool(value.size) or allow_empty
    elif type(value) not in (bool, int, float):
        return False
    if type(value) is int and not -(1 << 63) <= value < (1 << 63):
        return False
    try:
        scalar_descriptor(value)
    except ValueError:
        return False
    return True


@lru_cache(maxsize=256)
def _native_first_syntax(expression, *, reduction_only=False, complex_literals=False):  # noqa: C901 -- explicit syntax/arity admission
    # Deliberately exclude arbitrary calls, nested reductions, indexing and
    # Python short-circuit expressions. Numeric inference remains native-owned.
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
    try:
        tree, nodes = expression_syntax(expression)
    except SyntaxError:
        return False
    if isinstance(tree.body, ast.Call):
        call = tree.body
        reducers = PARALLEL_GRAPH_REDUCERS if reduction_only else REDUCERS
        if isinstance(call.func, ast.Name) and call.func.id in reducers and len(call.args) == 1:
            value = call.args[0]
        elif isinstance(call.func, ast.Attribute) and call.func.attr in reducers:
            qualified = isinstance(call.func.value, ast.Name) and call.func.value.id in {"np", "numpy"}
            if qualified and len(call.args) == 1:
                value = call.args[0]
            elif not qualified and not call.args:
                value = call.func.value
            else:
                return False
        elif (
            isinstance(call.func, ast.Name)
            and call.func.id in NATIVE_ELEMENTWISE_CALLS
            and not reduction_only
        ):
            value = None
        else:
            return False
        seen = set()
        for keyword in call.keywords:
            if (
                keyword.arg not in {"axis", "keepdims", "dtype", "initial", "include_initial"}
                or keyword.arg in seen
            ):
                return False
            seen.add(keyword.arg)
            try:
                ast.literal_eval(keyword.value)
            except (ValueError, TypeError):
                return False
        if value is not None:
            tree = ast.Expression(body=value)
            nodes = ast.walk(tree)
    elif reduction_only:
        return False
    for node in nodes:
        if isinstance(node, ast.Call):
            if (
                not isinstance(node.func, ast.Name)
                or node.func.id not in NATIVE_ELEMENTWISE_CALLS
                or node.keywords
                or len(node.args) != NATIVE_ELEMENTWISE_CALLS[node.func.id]
            ):
                return False
            continue
        if not isinstance(node, allowed):
            return False
        if isinstance(node, ast.Compare) and len(node.ops) != 1:
            return False
        if isinstance(node, ast.Constant) and not _native_first_operand(node.value):
            if complex_literals and type(node.value) is complex:
                continue
            # The positive magnitude of INT64_MIN occurs before unary minus in Python's AST.
            if node.value == 1 << 63 and any(
                isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub) and n.operand is node
                for n in nodes
            ):
                continue
            return False
    return True


def _native_first_array(value):
    """Exact array operand for automatic ingestion; rejects object/exotic dtypes cheaply."""
    import blosc2

    if type(value) not in (np.ndarray, blosc2.NDArray):
        return False
    dtype = value.dtype
    if (
        dtype.kind not in "biuf"
        or dtype.itemsize > 8
        or not dtype.isnative
        or dtype.metadata is not None
        or (dtype.kind == "f" and dtype.itemsize == 2)
    ):
        return False
    return bool(value.size)


def _native_plan_cache_key(expr, jit, options, configuration=None):
    """Metadata-only plan-cache key; never retains operand or output arrays."""
    import blosc2

    if type(expr.operands) is not dict or not expr.operands:
        return None
    signature = []
    for name, value in sorted(expr.operands.items()):
        if type(value) not in (np.ndarray, blosc2.NDArray):
            return None
        compressed = type(value) is blosc2.NDArray
        signature.append(
            (
                name,
                type(value).__name__,
                value.dtype.str,
                repr(value.dtype.metadata),
                tuple(value.shape),
                getattr(value, "chunks", None) if compressed else None,
                getattr(value, "blocks", None) if compressed else None,
            )
        )
    return (
        expr.expression,
        tuple(signature),
        jit,
        _graph_configuration(jit) if configuration is None else configuration,
        getattr(expr, "_evaluation", "full"),
        bool(options.get("_getitem", False)),
        getattr(expr, "_optimization", "moderate"),
    )


def _resident_signature(expression, inputs, jit, optimization="moderate", *, jit_backend=None):
    import blosc2

    if not inputs:
        return None
    first = None
    dtypes = []
    for name, value in inputs.items():
        if type(value) is not np.ndarray:
            return None
        dtype = value.dtype
        if (
            dtype.kind not in "biuf"
            or dtype.itemsize > 8
            or not dtype.isnative
            or dtype.metadata is not None
            or (dtype.kind == "f" and dtype.itemsize == 2)
            or not value.flags.c_contiguous
            or not value.flags.aligned
        ):
            return None
        if first is None:
            first = value
            if not value.size:
                return None
        elif value.shape != first.shape:
            return None
        dtypes.append((name, dtype.str))
    policy = blosc2.jit_config.execution_options()
    if jit_backend is not None:
        policy["jit_backend"] = jit_backend
    configuration = (
        _graph_configuration(jit),
        tuple(policy.items()),
        optimization,
    )
    return (expression, tuple(dtypes), first.shape, jit, configuration)


def _checked_literals(nodes, metadata):
    """Skip validated axis metadata and in-range integer comparisons."""
    checked = set()
    for node in nodes:
        if isinstance(node, ast.keyword) and node.arg == "axis":
            checked.update(ast.walk(node.value))
            continue
        if not isinstance(node, ast.Compare) or len(node.ops) != 1:
            continue
        left, right = node.left, node.comparators[0]
        if not isinstance(left, (ast.Name, ast.Call)):
            left, right = right, left
        if (
            isinstance(left, ast.Call)
            and isinstance(left.func, ast.Name)
            and left.func.id in {"abs", "absolute"}
            and len(left.args) == 1
        ):
            left = left.args[0]
        dtype = getattr(metadata.get(getattr(left, "id", None)), "dtype", None)
        if dtype is None or dtype.kind not in "iu":
            continue
        negative = isinstance(right, ast.UnaryOp) and isinstance(right.op, ast.USub)
        literal = right.operand if negative else right
        if isinstance(literal, ast.Constant) and type(literal.value) is int:
            value = -literal.value if negative else literal.value
            if np.iinfo(dtype).min <= value <= np.iinfo(dtype).max:
                checked.update((literal, right))
    return checked


def native_weak_scalars_eligible(plan, expression, inputs, *, executing=False):
    """Retain NumPy's preparation-time scalar range errors for checked native maps."""
    import blosc2

    partitionable = getattr(plan, "partitionable", False) or plan.info().get("partitionable", False)
    if partitionable:
        return True
    metadata = {
        name: np.empty((0,) * len(value.shape), dtype=value.dtype)
        if type(value) is blosc2.NDArray
        or _reader_operand(value)
        or (type(value) is np.ndarray and value.ndim)
        else value
        for name, value in inputs.items()
    }
    try:
        if parse_expression(expression).infer_dtype(metadata) is not None:
            return True
    except OverflowError:
        if executing:
            raise
        return False
    # Dtype inference deliberately omits function calls. A checked native plan
    # can still run when every weak literal fits even the narrowest input.
    nodes = expression_syntax(expression)[1]
    checked = _checked_literals(nodes, metadata)
    literals = [n.value for n in nodes if isinstance(n, ast.Constant) and n not in checked]
    literals.extend(v for v in inputs.values() if type(v) in (float, int))
    # Calendar conversion factors multiply int64 counts.
    if any(type(v) is _TimeCounts for v in inputs.values()) and all(
        getattr(v, "dtype", None) == np.dtype("i8") for v in inputs.values()
    ):
        return all(type(v) in (int, bool) and -(1 << 63) <= v < (1 << 63) for v in literals)
    # Executing maps have already bound narrowing float conversions at their use sites.
    return all(
        (type(v) in (int, bool) and 0 <= v <= 127)
        or (type(v) is float and (executing or not math.isfinite(v) or abs(v) <= 65504))
        for v in literals
    ) and not any(
        isinstance(n, ast.UnaryOp)
        and isinstance(n.op, ast.USub)
        and isinstance(n.operand, ast.Constant)
        and type(n.operand.value) is int
        and n not in checked
        for n in nodes
    )


def prepare_resident(
    expression,
    inputs,
    *,
    jit=None,
    jit_backend=None,
    cached=None,
    plan=None,
    optimization="moderate",
    explicit=False,
):
    """Prepare a resident map, retaining metadata/native owners, never values.

    NumPy 1 value-dependent scalar promotion applies to ordinary expressions.
    An explicit Menudet signature already fixes its operand types.
    """
    import blosc2

    if _NUMPY_VALUE_PROMOTION and not explicit and requires_numpy1_semantics(expression, inputs):
        return None
    signature = _resident_signature(expression, inputs, jit, optimization, jit_backend=jit_backend)
    if signature is None:
        return None
    if cached is not None and cached[0] == signature:
        return cached
    policy = dict(signature[-1][1])
    high_accuracy = policy["fp_accuracy"] != blosc2.FPAccuracy.DEFAULT
    if high_accuracy and explicit:
        return None
    configured = high_accuracy or policy["jit_backend"] is not None
    try:
        if plan is None:
            plan = compile_plan(
                expression,
                False if configured else jit,
                signature[-1],
                input_dtypes=tuple((name, value.dtype) for name, value in inputs.items()),
                optimization=optimization,
                preferred_math=None if explicit else preferred_expression_math(policy["fp_accuracy"]),
            )
        if plan.stages != 1 or (configured and not plan.partitionable):
            return None
        schedule = plan.specialize({name: (value.dtype, value.shape) for name, value in inputs.items()}, 0)
        info = schedule.info()
        if info["shape"] != next(iter(inputs.values())).shape or info["dtype"].kind not in "biuf":
            return None
        if not native_weak_scalars_eligible(plan, expression, inputs):
            return None
        if configured:
            # Never let a rejected graph proof become parallel-safe merely by
            # reimporting its artifact. Nonpartitionable maps retain serial order.
            kernel = configured_map_kernel(plan, jit, tuple(policy.items()), _graph_configuration(jit))
            if kernel.output_dtype != info["dtype"]:
                return None
            from .resident_execution import prepare_kernel_schedule

            schedule = prepare_kernel_schedule(kernel, inputs)
            if schedule is None:
                return None
            schedule.kernel = kernel  # Preserve the configured policy for execution diagnostics.
    except (NotImplementedError, blosc2.MenudetError, TypeError, ValueError):
        return None
    return signature, plan, schedule


def execute_resident(prepared, inputs, *, out=None):
    """Bind current arrays and thread count to an admitted native schedule."""
    import blosc2

    return prepared[2].execute(
        inputs,
        out=out,
        workers=1 if blosc2.IS_WASM else max(1, blosc2.nthreads),
        max_worker_scratch=64 * 1024**2,
    )


def compute_resident_if_eligible(expr, item, *, jit=None, jit_backend=None, fp_accuracy=None, options=None):
    """Bind current arrays to a prepared whole-domain map without general graph/storage dispatch."""
    import blosc2

    prepared = getattr(expr, "_resident_native", None)
    if prepared is None or fp_accuracy is not None:
        return None
    options = options or {}
    output = options.get("out", getattr(expr, "_output", None))
    if (
        type(expr) is not blosc2.LazyExpr
        or any(hasattr(expr, name) for name in ("_where_args", "_indices", "_order"))
        or getattr(expr, "_eval_kwargs", None) is not None
        or options.keys() - {"_getitem", "out"}
        or (not options.get("_getitem", False) and type(output) is not np.ndarray)
        or ("out" in options and output is None)
    ):
        return None
    selection = item if isinstance(item, tuple) else (item,)
    if len(selection) > len(prepared[0][2]) or any(
        not isinstance(part, slice) or part != slice(None) for part in selection
    ):
        return None
    if prepared[0] != _resident_signature(
        expr.expression,
        expr.operands,
        jit,
        getattr(expr, "_optimization", "moderate"),
        jit_backend=jit_backend,
    ):
        return None
    _, plan, schedule = prepared
    if output is not None and (
        type(output) is not np.ndarray
        or not output.flags.c_contiguous
        or not _native_cached_output_ok(expr, schedule, output)
    ):
        return None
    # Once execution starts, errors propagate; no other route may replay a failed kernel.
    result, report = execute_resident(prepared, expr.operands, out=output)
    expr._native_execution_report = {
        **report,
        "route": "parallel-resident" if report["tasks"] > 1 else "native-resident",
        "threads": report["tasks"],
        "semantic_revision": "menudet-numpy-0.1",
        "backend": "menudet-jit" if report["jit_stages"] else "menudet-interpreter",
        "frontend": getattr(plan, "_frontend", "native-expression"),
        "plan_cache": compile_plan.cache_info()._asdict(),
        "input_materialization_bytes": 0,
        "output_copy_bytes": 0,
    }
    return result


def _native_cached_output_ok(expr, schedule, output):

    if output is None:
        return True
    if type(output) is not np.ndarray:
        return False
    info = schedule.info()
    if output.shape != info["shape"] or output.dtype != info["dtype"]:
        return False
    if not output.flags.writeable or not output.flags.aligned or not output.dtype.isnative:
        return False
    operands = expr.values() if isinstance(expr, dict) else expr.operands.values()
    return not any(type(value) is np.ndarray and np.shares_memory(output, value) for value in operands)


def _bind_subexpression(operands, expr, prefix):
    """Reuse shared inputs and give independent subexpressions disjoint names."""
    if (
        any(hasattr(expr, key) for key in ("_where_args", "_indices", "_order", "_output"))
        or getattr(expr, "_eval_kwargs", None) is not None
        or not _native_first_syntax(expr.expression)
    ):
        return None
    names = {}
    for key, value in expr.operands.items():
        name = next((k for k, v in operands.items() if v is value), None)
        if name is None:
            name = prefix + key
            while name in operands:
                name += "_"
            operands[name] = value
        names[key] = name
    tree = ast.parse(normalize_native_arithmetic(expr.expression, expr.operands), mode="eval")
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in names:
            node.id = names[node.id]
        elif isinstance(node, ast.Name) and node.id not in NATIVE_ELEMENTWISE_CALLS:
            return None
    return tree.body


def _native_select_expression(expr, options):
    import copy

    import blosc2

    from .lazyexpr import check_reopened_output

    arms = expr._where_args
    if arms.keys() != {"_where_x", "_where_y"} or not _native_first_syntax(expr.expression):
        return None
    operands = dict(expr.operands)
    names = []
    for name in ("_where_x", "_where_y"):
        value = arms[name]
        if type(value) is blosc2.LazyExpr:
            if hasattr(value, "_where_args"):
                value = _native_select_expression(value, {})
                if value is None:
                    return None
            branch = _bind_subexpression(operands, value, name + "_")
            if branch is None:
                return None
            names.append(ast.unparse(branch))
            continue
        if not (
            _needs_bound_view(value) or _native_first_operand(value, allow_empty=True, allow_complex=True)
        ):
            return None
        # Python integer branches use NumPy's platform integer width for Boolean selection.
        if type(value) is int and expr.dtype == np.dtype(np.intp):
            if not np.iinfo(np.intp).min <= value <= np.iinfo(np.intp).max:
                return None
            value = np.intp(value)
        shared = next((k for k, v in operands.items() if v is value), None)
        if shared is None:
            while name in operands:
                name += "_"
            operands[name] = value
        names.append(shared or name)
    if np.broadcast_shapes(*(getattr(value, "shape", ()) for value in operands.values())) != expr.shape:
        return None
    check_reopened_output(operands, (options or {}).get("out", getattr(expr, "_output", None)))
    mapped = copy.copy(expr)
    del mapped._where_args
    mapped.expression = f"where(({expr.expression}), {names[0]}, {names[1]})"
    mapped.operands = operands
    return mapped


def _empty_extrema(op):
    if op.startswith("arg"):
        raise ValueError(f"attempt to get {op} of an empty sequence")
    name = "minimum" if op == "min" else "maximum"
    raise ValueError(f"zero-size array to reduction operation {name} which has no identity")


def _requires_numpy1(expr, where=None):
    import blosc2

    return (
        type(expr) is not blosc2.LazyExpr
        or requires_numpy1_semantics(expr.expression, expr.operands)
        or (type(where) is blosc2.LazyExpr and requires_numpy1_semantics(where.expression, where.operands))
    )


def _bind_numpy1_scalar(expr):
    import copy

    # A direct reader has no operation to promote, including parsed text and masks.
    if not _requires_numpy1(expr) or isinstance(expression_syntax(expr.expression)[0].body, ast.Name):
        return expr
    bound = bind_numpy1_scalars(expr.expression, expr.operands)
    if bound is None:
        return None
    original = expr
    expr = copy.copy(original)
    expr.expression, expr.operands = bound
    if any(getattr(v, "dtype", None) == np.dtype("f2") for v in original.operands.values()):
        from .expression_graph import record_expression_metadata

        # A scalar converted to float32 must not be narrowed a second time.
        expr._dtype = original.dtype
        record_expression_metadata(expr)
    return expr


def _scalar_axis(axis, ndim):
    if ndim or axis is None:
        return axis
    if isinstance(axis, (int, np.integer)) and axis in (-1, 0):
        return None
    if isinstance(axis, (tuple, list)):
        if not axis:
            return axis
        axis = axis[0]
    raise np.exceptions.AxisError(axis, ndim)


def prepare_native_first(expr, item, *, jit=True, jit_backend=None, fp_accuracy=None, options=None):  # noqa: C901 -- conservative metadata-only admission gates
    """Prepare the conservative automatic subset, without reading array values.

    Return None for unsupported requests. Execution errors are never caught here:
    once a prepared plan is selected, callers must not replay it on another route.
    Compressed inputs require graph reader support.
    Proxy inputs remain outside this automatic subset.
    """
    import blosc2

    if type(expr) is not blosc2.LazyExpr or any(hasattr(expr, name) for name in ("_indices", "_order")):
        return None
    # Only scans can read a partial result with a whole-domain plan.
    if not expr._is_full_slice(item) and not any(
        op in expr.expression for op in (*SCAN_OPERATIONS, *SCAN_ALIASES)
    ):
        return None
    if _NUMPY_VALUE_PROMOTION and _requires_numpy1(expr):
        return None
    if hasattr(expr, "_where_args"):
        expr = _native_select_expression(expr, options)
        if expr is None:
            return None
    if getattr(expr, "_eval_kwargs", None) is not None:
        return None
    compressed = any(type(value) is blosc2.NDArray for value in expr.operands.values())
    if compressed:
        from .resident_execution import typed_storage_inputs_eligible

        if not typed_storage_inputs_eligible(
            {
                name: value
                for name, value in expr.operands.items()
                if type(value) in (np.ndarray, blosc2.NDArray)
            }
        ):
            return None
    options = options or {}
    output = options.get("out", getattr(expr, "_output", None))
    if "out" in options and output is None and "_reduce_args" not in options:
        return None
    stored_output = type(output) is blosc2.NDArray
    if output is not None and type(output) not in (np.ndarray, blosc2.NDArray):
        return None
    explicit = options.get("_reduce_args")
    configured = jit_backend is not None or fp_accuracy is not None
    if configured:
        policy = blosc2.jit_config.execution_options()
        if (
            jit_backend not in {None, "cc", "tcc"}
            or (fp_accuracy is not None and not isinstance(fp_accuracy, blosc2.FPAccuracy))
            or (explicit is None and not _native_first_syntax(expr.expression, reduction_only=True))
        ):
            return None
        if jit_backend is not None:
            policy["jit_backend"] = jit_backend
        if fp_accuracy is not None:
            policy["fp_accuracy"] = fp_accuracy
    reduction_options = None
    if explicit is not None:
        if not {"op", "op_str", "axis", "keepdims"} <= explicit.keys():
            return None
        if explicit["op_str"] not in REDUCERS:
            return None
        normalized_axis = _scalar_axis(explicit["axis"], expr.ndim) if explicit["axis"] is not None else None
        if normalized_axis is not None:
            axes = normalized_axis if isinstance(normalized_axis, (tuple, list)) else (normalized_axis,)
            for axis in axes:
                if not isinstance(axis, (int, np.integer)):
                    return None
                if not -expr.ndim <= axis < expr.ndim:
                    raise np.exceptions.AxisError(axis, expr.ndim)
        reduction_options = {
            "reduction": explicit["op_str"],
            "axis": normalized_axis,
            "dtype": explicit.get("dtype"),
            "keepdims": explicit["keepdims"],
        }
        if (
            np.dtype(np.intp).itemsize == 4
            and reduction_options["reduction"] in {"sum", "prod"}
            and reduction_options["dtype"] is None
            and expr.dtype.kind in "biu"
            and expr.dtype.itemsize <= 4
        ):
            reduction_options["dtype"] = np.dtype("uint32" if expr.dtype.kind == "u" else "int32")
    if options.keys() - {"_getitem", "_reduce_args", "initial", "out"}:
        return None
    cache_key = None
    if (
        not (stored_output or configured)
        and ((isinstance(item, tuple) and not item) or (isinstance(item, slice) and item == slice(None)))
        and explicit is None
        and "initial" not in options
    ):
        cache_key = _native_plan_cache_key(expr, jit, options)
        if cache_key is not None:
            with _native_plan_cache_lock:
                cached = _native_plan_cache.get(cache_key)
                if cached is not None:
                    _native_plan_cache.move_to_end(cache_key)
            if cached is None:
                prepared = getattr(expr, "_prepared_native", None)
                if prepared is not None and prepared[0] == cache_key:
                    cached = prepared[1]
                    # Locally prepared plans also participate in shared reuse and eviction.
                    with _native_plan_cache_lock:
                        _native_plan_cache[cache_key] = cached
                        _native_plan_cache.move_to_end(cache_key)
                        while len(_native_plan_cache) > _NATIVE_PLAN_CACHE_SIZE:
                            _native_plan_cache.popitem(last=False)
            if cached is not None:
                plan, input_names, reduction = cached
                # The cache key validates input metadata; only a destination needs another preflight.
                if output is not None:
                    try:
                        schedule = plan.specialize(
                            {
                                name: (expr.operands[name].dtype, expr.operands[name].shape)
                                for name in input_names
                            }
                        )
                    except (ValueError, TypeError, blosc2.MenudetError):
                        return None
                    if not _native_cached_output_ok(expr, schedule, output):
                        return None
                return plan, {name: expr.operands[name] for name in input_names}, reduction
    # Only whole-domain reads: even a full slice of a staged graph is currently
    # treated as a partial read by the strict adapter.
    selection = item if isinstance(item, tuple) else (item,)
    if not all(_native_first_operand(value, allow_empty=True) for value in expr.operands.values()):
        return None
    if not any(type(value) in (np.ndarray, blosc2.NDArray) for value in expr.operands.values()):
        return None
    if not _native_first_syntax(expr.expression):
        return None
    if any(
        isinstance(node, ast.Name)
        and node.id not in expr.operands
        and node.id not in REDUCERS
        and node.id not in NATIVE_ELEMENTWISE_CALLS
        and node.id not in {"np", "numpy"}
        for node in expression_syntax(expr.expression)[1]
    ):
        return None
    try:
        with blosc2.compute_options(**policy) if configured else nullcontext():
            prepared = lower_native_graph(
                expr,
                jit=jit,
                reduction_options=reduction_options,
                root_options={"initial": options["initial"]} if "initial" in options else None,
                allow_output=True,
            )
        if configured and not prepared[2]:
            return None
        if not native_weak_scalars_eligible(prepared[0], expr.expression, expr.operands):
            return None
        reducer = prepared[0].reduction_info() if prepared[2] else None
        scan = reducer and reducer["op"] in SCAN_OPERATIONS
        if (
            reducer
            and reducer["op"] in {"min", "max", "argmin", "argmax"}
            and not reducer["initial"]
            and any(value.size == 0 for value in prepared[1].values())
        ):
            # The public empty-domain contract also applies when there are zero output groups.
            if prepared[0].info()["stages"] != 1:
                return None
            shape = np.broadcast_shapes(*(value.shape for value in prepared[1].values()))
            axes = reducer["axes"]
            if axes is None or any(-len(shape) <= axis < len(shape) and shape[axis] == 0 for axis in axes):
                _empty_extrema(reducer["op"])
        if not scan and any(not isinstance(s, slice) or s != slice(None) for s in selection):
            return None
        if scan and (
            any(type(s) is not int and not isinstance(s, (slice, type(Ellipsis))) for s in selection)
            or (output is not None and selection)
        ):
            return None
        if prepared[2] and selection and not scan:
            return None
        if compressed and not prepared[2] and not options.get("_getitem", False):
            return None  # Compressed-result compute() keeps its prefilter route.
        # Native preparation and specialization own dtype/broadcast validation.
        # Neither phase evaluates operands or creates an output destination.
        schedule = prepared[0].specialize(
            {name: (value.dtype, value.shape) for name, value in prepared[1].items()}
        )
        if not prepared[2] and 0 in schedule.info()["map_shape"]:
            return None
        if (
            scan
            and blosc2.IS_WASM
            and schedule.info()["dtype"].kind == "f"
            and any(mode != "ignore" for mode in np.geterr().values())
            and (
                not prepared[0].info()["identity"]
                or len(prepared[1]) != 1
                or next(iter(prepared[1].values())).dtype != schedule.info()["dtype"]
                or _numpy_scan_signals(schedule.info()["dtype"], reducer["op"] == "cumulative_prod")
            )
        ):
            return None  # Preserve NumPy warning policy without native floating exception support.
        if stored_output:
            if not prepared[2] or not schedule.admit_array_output(prepared[1], output):
                return None
        elif output is not None and (
            output.shape != schedule.info()["shape"]
            or output.dtype != schedule.info()["dtype"]
            or not output.flags.aligned
            or not output.flags.writeable
            or any(
                type(value) is np.ndarray and np.shares_memory(output, value)
                for value in prepared[1].values()
            )
        ):
            return None
        if not scan and len(selection) > len(schedule.info()["map_shape"]):
            return None
    except NotImplementedError:
        return None
    except blosc2.MenudetError as error:
        if error.status not in {"invalid_signature", "invalid_source", "unsupported"}:
            raise
        return None
    if cache_key is not None and not prepared[2] and all(name in expr.operands for name in prepared[1]):
        with _native_plan_cache_lock:
            _native_plan_cache[cache_key] = (prepared[0], tuple(prepared[1]), False)
            _native_plan_cache.move_to_end(cache_key)
            while len(_native_plan_cache) > _NATIVE_PLAN_CACHE_SIZE:
                _native_plan_cache.popitem(last=False)
    return prepared


def compute_native_prefilter_if_eligible(  # noqa: C901 -- metadata-only layout/output admission
    expr, item, *, jit=True, jit_backend=None, fp_accuracy=None, options=None
):
    """Use the shared Menudet prefilter for matching Blosc2 result storage."""
    from types import SimpleNamespace

    import blosc2

    from .storage_readers import compute_storage_if_eligible

    if fp_accuracy is not None or (_NUMPY_VALUE_PROMOTION and _requires_numpy1(expr)):
        return None
    policy = blosc2.jit_config.execution_options()
    configured = jit_backend is not None or any(
        policy[name] for name in ("compiler", "cflags", "trace", "compiler_output", "cache_dir")
    )
    if type(expr) is not blosc2.LazyExpr or any(
        hasattr(expr, name) for name in ("_where_args", "_indices", "_order")
    ):
        return None
    if getattr(expr, "_eval_kwargs", None) is not None:
        return None
    options = dict(options or {})
    if options.pop("_getitem", False):
        return None
    options.pop("_use_index", None)
    if options.keys() - {
        "out",
        "chunks",
        "blocks",
        "cparams",
        "dparams",
        "meta",
        "urlpath",
        "contiguous",
        "mode",
        "mmap_mode",
        "initial_mapping_size",
        "locking",
        "storage",
    }:
        return None
    output = options.get("out", getattr(expr, "_output", None))
    if output is not None:
        if type(output) is not blosc2.NDArray:
            return None
        options["out"] = output
    selection = item if isinstance(item, tuple) else (item,)
    if any(not isinstance(s, slice) or s != slice(None) for s in selection):
        return None
    values = tuple(expr.operands.values())
    if (
        configured
        and any(type(value) is blosc2.NDArray for value in values)
        and max(value.size for value in values) < MINIMUM_PREFILTER_ITEMS
    ):
        # With an explicit compiler configuration small compressed maps keep the
        # legacy route, which owns their JIT tracing and disk-cache behavior.
        return None
    resident = bool(values) and all(
        type(value) is np.ndarray
        and value.ndim == 1
        and value.shape == values[0].shape
        and value.flags.c_contiguous
        and value.flags.aligned
        for value in values
    )
    if (
        not configured
        and output is not None
        and not resident
        and not all(
            output.ndim == 1
            and type(value) is blosc2.NDArray
            and value.dtype.kind in "biuf"
            and value.shape == output.shape
            and value.chunks == output.chunks
            and value.blocks == output.blocks
            for value in expr.operands.values()
        )
    ):
        stored = _compute_native_stored_output(expr, output, options, jit=jit)
        if stored is not None:
            return stored
    # Mixed storage, broadcasting and scalar operands retain their existing
    # stored-output fallback. Admission must remain metadata-only.
    if not values or any(
        (type(value) is not blosc2.NDArray and not resident)
        or value.dtype.kind not in "biuf"
        or not _native_first_operand(value)
        for value in values
    ):
        return None
    first = values[0]
    if (
        not first.ndim
        or not first.size
        or any(
            value.shape != first.shape
            or (not resident and (value.chunks != first.chunks or value.blocks != first.blocks))
            for value in values
        )
    ):
        return None
    if not _native_first_syntax(expr.expression):
        return None
    if any(
        isinstance(node, ast.Name)
        and node.id not in expr.operands
        and node.id not in NATIVE_ELEMENTWISE_CALLS
        for node in expression_syntax(expr.expression)[1]
    ):
        return None
    try:
        # Graph preparation currently accepts math policy, not compiler options.
        # Preserve its NumPy semantic profile and weak captures, then import the
        # validated map artifact through the option-aware Menudet compiler.
        plan, inputs, reduction = lower_native_graph(
            expr, jit=False if configured else jit, allow_output=True
        )
        if reduction or plan.info()["stages"] != 1:
            return None
        kernel = (
            configured_map_kernel(plan, jit, tuple(policy.items()), _graph_configuration(jit))
            if configured
            else resident_map_kernel(plan, jit=jit, configuration=_graph_configuration(jit))
        )
    except NotImplementedError:
        return None
    except blosc2.MenudetError as error:
        if error.status not in {"invalid_signature", "invalid_source", "unsupported"}:
            raise
        return None
    if kernel is None or kernel.output_dtype != expr.dtype:
        return None
    lazy = SimpleNamespace(
        kernel=kernel,
        inputs=inputs,
        _domain=first.shape,
        shape=first.shape,
        dtype=expr.dtype,
        native_plan=None if configured else plan,
    )
    result = compute_storage_if_eligible(lazy, options)
    if result is None:
        if output is not None and not configured:
            return _compute_native_stored_output(expr, output, options, jit=jit)
        if not configured and output is None and not options.keys() & {"urlpath", "storage"}:
            target = blosc2.uninit(first.shape, dtype=expr.dtype, **options)
            return _compute_native_stored_output(expr, target, {"out": target}, jit=jit)
        return None
    output, report = result
    expr._native_execution_report = {
        **report,
        "semantic_revision": "menudet-numpy-0.1",
        "backend": "menudet-jit" if kernel.has_jit else "menudet-interpreter",
        "frontend": getattr(plan, "_frontend", "declarative-json"),
        "plan_cache": compile_plan.cache_info()._asdict(),
        "input_materialization_bytes": 0,
        "output_copy_bytes": 0,
    }
    return output


def _compute_native_stored_output(expr, output, options, *, jit=True):
    """Bounded native elementwise tiles for an explicit Blosc2 destination.

    This also covers mixed NumPy/compressed operands and storage layouts that
    compression-prefilter admission excludes. Preparation completes
    before reads/writes; numerical or storage failures are never replayed.
    """
    import blosc2

    if options.keys() - {"out"} or not output.ndim or not output.size:
        return None
    if not _native_first_syntax(expr.expression) or not all(
        _native_first_operand(value) for value in expr.operands.values()
    ):
        return None
    if any(
        type(value) is blosc2.NDArray
        and (
            value is output
            or value.schunk is output.schunk
            or (value.urlpath is not None and value.urlpath == output.urlpath)
        )
        for value in expr.operands.values()
    ):
        return None
    try:
        plan, inputs, reduction = lower_native_graph(expr, jit=jit, allow_output=True)
        # This schedule runs serial, bounded native tiles; interpreter artifacts
        # have the same binding/lifetime contract and do not require JIT.
        if reduction or plan.info()["stages"] != 1:
            return None
        schedule = plan.specialize(
            {name: (value.dtype, value.shape) for name, value in inputs.items()},
            0,
        )
        if schedule.info()["shape"] != output.shape or schedule.info()["dtype"] != output.dtype:
            return None
    except NotImplementedError:
        return None
    except blosc2.MenudetError as error:
        if error.status not in {"invalid_signature", "invalid_source", "unsupported"}:
            raise
        return None
    from .resident_execution import typed_storage_inputs_eligible

    if typed_storage_inputs_eligible(inputs) and schedule.admit_array_output(inputs, output):
        result, report = schedule.execute_arrays(
            inputs, out=output, workers=max(1, blosc2.nthreads), max_worker_scratch=64 * 1024**2
        )
        expr._native_execution_report = {
            **report,
            "backend": "menudet-jit" if report["has_jit"] else "menudet-interpreter",
            "output_copy_bytes": 0,
        }
        return result
    return None


def _bind_statistics_mask(adapter, where):
    import blosc2

    from .resident_execution import typed_storage_inputs_eligible

    if type(where) is blosc2.LazyExpr:
        where = _bind_predicates(where)
        mask_arrays = {
            name: value
            for name, value in where.operands.items()
            if type(value) in (np.ndarray, blosc2.NDArray)
        }
        if mask_arrays and not typed_storage_inputs_eligible(mask_arrays):
            return None
        tree = _bind_subexpression(adapter.operands, where, "mask_")
        return None if tree is None else adapter.visit(tree)
    else:
        name = "mask"
        while name in adapter.operands:
            name += "_"
        adapter.arrays[name] = where
        return adapter.add("input", name=name, dtype="bool")


def _compile_reduction_plan(adapter, root, jit, backend, fp_accuracy, math_backend):
    import blosc2

    graph = json.dumps(_graph_document(adapter, root), sort_keys=True, separators=(",", ":"))
    policy = blosc2.jit_config.execution_options()
    if math_backend is None:
        math_backend = preferred_expression_math(fp_accuracy)
        # Accelerate pow reports divide/invalid for 0**positive inside fused predicates.
        if math_backend == "accelerate" and any(n["op"] == "pow" for n in adapter.nodes):
            math_backend = "system"
    options = {"jit_backend": backend, "fp_accuracy": fp_accuracy, "math_backend": math_backend}
    if any(value != policy[name] for name, value in options.items()):
        with blosc2.compute_options(**(policy | options)):
            return compile_plan(graph, jit, _graph_configuration(jit))
    return compile_plan(graph, jit, _graph_configuration(jit))


def _expression_views(tree, operands):
    """Bind the literal slices emitted by convert_to_slice as separate input views."""
    selections = {}
    operands = operands.copy()

    class Views(ast.NodeTransformer):
        def visit_Call(self, call):
            if not (isinstance(call.func, ast.Attribute) and call.func.attr == "slice"):
                return self.generic_visit(call)
            if not isinstance(call.func.value, ast.Name) or len(call.args) != 1 or call.keywords:
                raise ValueError("Expected a single basic slice of an input")
            value = operands[call.func.value.id]
            arg = call.args[0]
            index = tuple(
                slice(*map(ast.literal_eval, part.args))
                if isinstance(part, ast.Call)
                and getattr(part.func, "id", None) == "slice"
                and not part.keywords
                else ast.literal_eval(part)
                for part in (arg.elts if isinstance(arg, ast.Tuple) else [arg])
            )
            if (
                index
                and all(type(k) is slice and k == slice(None) for k in index)
                and len(index) <= value.ndim
            ):
                return call.func.value
            geometry = _selected_source_geometry(value.shape, index)
            if geometry is None:
                raise ValueError("Expected a basic slice")
            key = f"view{len(operands)}"
            while key in operands:
                key += "_"
            operands[key] = value
            selections[key] = geometry
            return ast.Name(id=key, ctx=ast.Load())

    tree = Views().visit(tree)
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    return tree, {k: v for k, v in operands.items() if k in names}, selections


def _expression_statistics(nodes, bound, numpy):
    """Keep the receiver's empty-axis behavior even when there are no output groups."""
    from .expression_graph import reduction_axes

    check_empty = any(0 in shape for _, shape in bound.values())
    shapes = []
    empty = None
    for node in nodes:
        op = node["op"]
        if numpy and op in {"mean", "var", "std"}:
            node["array_statistics"] = True
        if not check_empty:
            continue
        if op == "input":
            shapes.append(bound[node["name"]][1])
            continue
        shape = np.broadcast_shapes(*(shapes[i] for i in node.get("args", ())))
        if op not in GRAPH_REDUCERS or op in SCAN_OPERATIONS:
            shapes.append(shape)
            continue
        axes = reduction_axes(shape, None if node["axes"] is None else tuple(node["axes"])) or ()
        shapes.append(
            tuple(1 if i in axes else n for i, n in enumerate(shape) if node["keepdims"] or i not in axes)
        )
        if node.get("where") is not None or node.get("initial") is not None or all(shape[i] for i in axes):
            continue
        if op in {"min", "max", "argmin", "argmax"}:
            _empty_extrema(op)
        if op in {"mean", "var", "std"}:
            if not numpy:
                raise ValueError("mean of an empty array is not defined")
            if op == "mean" or node.get("ddof", 0) >= 0:
                empty = op
    return empty


def _expression_graph(expr, operands, item):
    import blosc2

    text = expr.expression
    stored = any(type(v) is blosc2.NDArray for v in operands.values())
    if stored:
        text = normalize_native_arithmetic(text, operands)
    tree = ast.parse(text, mode="eval").body
    selections = {}
    if ".slice(" in text:
        tree, operands, selections = _expression_views(tree, operands)
    adapter = GraphAdapter.from_sources(operands)
    root = adapter.visit_map(tree, reduction=True)
    owners = adapter.arrays
    reducers = [n for n in adapter.nodes if n["op"] in GRAPH_REDUCERS - SCAN_OPERATIONS]
    if not owners or not reducers:
        return None
    if not expr._is_full_slice(item):
        domain = np.broadcast_shapes(*(v.shape for v in owners.values()))
        selected = _selected_source_geometry(domain, item)
        if selected is None:
            return None
        selections = _project_selections(owners, selected[0], selected[2])
    bound = {
        k: (_logical_dtype(v.dtype), selections[k][1] if k in selections else v.shape)
        for k, v in owners.items()
    }
    node = adapter.nodes[root]
    if _NUMPY_VALUE_PROMOTION and not expr.shape:
        for index in node["args"]:
            if adapter.nodes[index]["op"] == "constant":
                adapter.nodes[index]["category"] = "typed_scalar"
    if node.get("dtype") == "float16":
        node["dtype"] = "float32"
    if expr.dtype.type is np.float16 and node["op"] == "function" and len(node["args"]) == 1:
        # The typed math loop for half-precision results consumes float32.
        adapter.nodes.pop()
        value = adapter.add("cast", args=node["args"], dtype="float32")
        root = adapter.add("function", name=node["name"], args=[value])
    numpy = not stored or not expr._is_full_slice(item)
    return adapter, root, selections, bound, reducers, numpy


def _bind_reduction_scalar(expr, operands, options):
    """NumPy 1 picks the dtype of array arithmetic from the reduced scalar's value."""
    import blosc2

    tree = ast.parse(expr.expression, mode="eval").body
    if not isinstance(tree, ast.BinOp) or (
        isinstance(tree.op, ast.Div)
        and expr.dtype == np.dtype("f8")
        and not any(type(v) is blosc2.NDArray for v in operands.values())
    ):
        return None
    for side in ("left", "right"):
        part = getattr(tree, side)
        if not any(
            isinstance(child, ast.Call)
            and getattr(child.func, "id", getattr(child.func, "attr", None))
            in {"sum", "prod", "min", "max", "argmin", "argmax"}
            for child in ast.walk(part)
        ):
            continue
        source = ast.unparse(part)
        graph = parse_expression(source)
        if graph.infer_shape(operands) != ():
            continue
        name = "reduced"
        while name in operands:
            name += "_"
        setattr(tree, side, ast.Name(name, ast.Load()))
        text = ast.unparse(tree)
        rest = {k: operands[k] for k in parse_expression(text).names - {name}}
        if bind_numpy1_scalars(text, {**rest, name: np.int64(1)}) is None:
            return None
        scalar = blosc2.lazyexpr(source, {k: operands[k] for k in graph.names}, evaluation="safe")
        if scalar.dtype.kind not in "iu" and not isinstance(part, ast.BinOp):
            return None
        value = compute_expression_reduction(scalar, scalar.operands, (), options)
        if value is None:
            return None
        rest[name] = value[()]
        return blosc2.lazyexpr(text, rest, evaluation="safe")
    return None


def _execute_reduction_sources(plan, schedule, owners, selections):
    import blosc2

    from .resident_execution import typed_storage_inputs_eligible

    selected = _select_owners(owners, selections, not selections)
    workers = 1 if blosc2.IS_WASM else max(1, blosc2.nthreads)
    single = next(iter(selected.values())) if len(selected) == 1 else None
    # Keep one decoded chunk across stages if the second worker gets less than half a tile.
    reuse_chunk = (
        type(single) is blosc2.NDArray
        and single.schunk.nchunks == 1
        and (workers == 1 or single.size < 1.5 * schedule.info()["tile_items"])
    )
    if (
        plan.stages > 1
        and blosc2.blosc2_ext._staged_workers
        and not selections
        and not reuse_chunk
        and typed_storage_inputs_eligible(selected)
        and not any(_needs_bound_view(v) for v in selected.values())
    ):
        values, report = schedule.execute_arrays(selected, workers=workers)
        report.update(requested_workers=workers, threads=report["tasks"])
        return values, report
    return blosc2.blosc2_ext._execute_selected_schedule(schedule, selected, selections)


def compute_expression_reduction(expr, operands, item, options):
    """Reduce inside a string expression before slicing its result."""
    import blosc2

    if not all(
        (type(v) in (np.ndarray, blosc2.NDArray) and _numeric_source(v.dtype))
        or type(v) in (bool, int, float)
        or isinstance(v, np.generic)
        for v in operands.values()
    ):
        return None
    policy = blosc2.jit_config.execution_options()
    backend = options["jit_backend"] or policy["jit_backend"]
    if backend not in {None, "cc", "tcc"}:
        return None
    try:
        graph = _expression_graph(expr, operands, item)
        if graph is None:
            return None
        adapter, root, selections, bound, reducers, numpy = graph
    except (ValueError, KeyError, TypeError, NotImplementedError):
        return None
    if _NUMPY_VALUE_PROMOTION and expr.shape and len(reducers) == 1 and not selections:
        rebound = _bind_reduction_scalar(expr, operands, options)
        if rebound is not None:
            return rebound
    empty = _expression_statistics(adapter.nodes, bound, numpy)
    owners = adapter.arrays
    try:
        plan = _compile_reduction_plan(
            adapter,
            root,
            policy["jit"] if options["jit"] is None else options["jit"],
            backend,
            options["fp_accuracy"] or policy["fp_accuracy"],
            None,
        )
        schedule = plan.specialize(bound, tile_items=0, pairwise_sum=adapter.nodes[root]["op"] == "sum")
    except blosc2.MenudetError as error:
        if error.status not in {"invalid_signature", "invalid_source", "unsupported"}:
            raise
        return None
    except (ValueError, KeyError, TypeError, NotImplementedError):
        return None
    expected = _logical_dtype(expr.dtype)
    if schedule.info()["dtype"] != expected or schedule.info()["shape"] != expr.shape:
        return None
    if adapter.complex_cast:
        from .ndarray import warn_complex_cast

        warn_complex_cast(*adapter.complex_cast)
    result = _execute_reduction_sources(plan, schedule, owners, selections)
    if result is None:
        return None
    values, expr._native_execution_report = result
    if expr.dtype.type is np.float16:
        values, flags = blosc2.blosc2_ext._pack_float16(values)
        expr._native_execution_report["fp_flags"] |= flags
    _expression_diagnostics(
        expr._native_execution_report, adapter, reducers[-1], numpy, empty, expr.dtype.type is np.float16
    )
    return values


def _expression_diagnostics(report, adapter, reducer, numpy, empty, half):
    operation = reducer["op"]
    divide = "divide"
    if numpy:
        if empty == "mean" or (operation == "mean" and report["empty_statistic"]):
            warnings.warn("Mean of empty slice", RuntimeWarning, stacklevel=3)
        if empty in {"var", "std"} or report["invalid_dof"]:
            warnings.warn("Degrees of freedom <= 0 for slice", RuntimeWarning, stacklevel=3)
        if report["empty_statistic"] and operation in {"std", "var"}:
            translate_statistical_fp_flags(1, "divide")
        if reducer["axes"] is None and not reducer["keepdims"] and not half:
            divide = "scalar divide"
        operation = "reduce"
    elif any(v.dtype.kind == "c" for v in adapter.arrays.values()):
        operation = "reduce"
    if report["fp_flags"] and report.get("stage_reports"):
        last = report["stage_reports"][-1]
        if last["fp_flags"]:
            op = adapter.nodes[last["node"]]["op"]
            operation = {"sub": "subtract", "add": "add", "mul": "multiply", "div": "divide"}.get(
                op, operation
            )
    translate_statistical_fp_flags(report["mean_divide_flags"], divide)
    translate_statistical_fp_flags(report["fp_flags"] & ~report["mean_divide_flags"], operation)


def _selected_source_geometry(source_shape, item):
    from ndindex import ndindex

    selection = item if type(item) is tuple else (item,)
    if (
        not selection
        or all(type(part) is slice and part == slice(None) for part in selection)
        or any(
            part is not Ellipsis and type(part) not in (int, slice) and not isinstance(part, np.integer)
            for part in selection
        )
    ):
        return None
    normalized = selection
    if len(selection) != len(source_shape) or any(type(i) is not slice for i in selection):
        normalized = ndindex(item).expand(source_shape).raw
    geometry, shape = [], []
    for part, size in zip(normalized, source_shape, strict=True):
        if type(part) is int:
            geometry.append((part, 1, 1))
        else:
            start, stop, step = part.indices(size)
            extent = len(range(start, stop, step))
            if not -(1 << 63) < step < (1 << 63):
                return None
            geometry.append((start, step, extent) if extent else (0, 1, 0))
            shape.append(extent)
    return geometry, tuple(shape), tuple(type(part) is slice for part in normalized)


def _selection_cache_bytes(value, compact):
    if compact and value.ndim == 1:
        return value.blocks[0] * value.schunk.typesize
    return value.schunk.chunksize


class TextPredicate:
    """A fixed-width comparison supplies Boolean tiles to the numerical plan."""

    dtype = np.dtype("?")

    def __init__(self, op, left, right):
        import blosc2

        self.op = op
        self.operands = {0: left, 1: right}
        self.shape = np.broadcast_shapes(left.shape, right.shape)
        self.ndim = len(self.shape)
        self.stored = tuple(
            v.ndarr if type(v) is blosc2.NDField else v
            for v in (left, right)
            if type(v) in (blosc2.NDArray, blosc2.NDField)
        )

    def cache_bytes(self, compact=False):
        return sum(_selection_cache_bytes(v, compact) for v in self.stored)

    def bind(self, selection):
        from .storage_readers import ReaderState, StorageReader

        external = {i: v for i, v in self.operands.items() if _external_reader(v)}
        owners = {i: v for i, v in self.operands.items() if i not in external}
        projections = {}
        if selection is not None:
            geometry, _, kept = selection
            projections = _project_selections(owners, geometry, kept)
            owners = _select_owners(owners, projections, False)
        for i, value in external.items():
            item = _selection_item(selection) if selection is not None else None
            if item is None and value.shape != self.shape:
                item = (slice(None),) * self.ndim
            owners[i] = ReaderState(StorageReader(value, self.shape, item))
        return owners, projections


class _NumericText(StorageReader):
    """Parse NumPy's Unicode and scalar syntax at the binding boundary."""

    def __init__(self, value, dtype, selection=None):
        super().__init__(value, value.shape, selection)
        self.dtype = dtype

    def read(self, indices):
        return np.asarray(super().read(indices), dtype=self.dtype)

    def bind(self, selection):
        from .storage_readers import ReaderState

        state = ReaderState(self if selection is None else _NumericText(self.value, self.dtype, selection))
        state.dtype = _logical_dtype(self.dtype)
        return state


class _TimeCounts:
    """Borrow the physical int64 counts of a stored datetime or timedelta."""

    dtype = np.dtype("i8")

    def __init__(self, value):
        self.value = value
        self.shape = value.shape


def _time_term(name, dtype, common):
    """Lower time-unit promotion to integer operations on the native graph."""
    unit, step = np.datetime_data(dtype)
    target, multiple = np.datetime_data(common)
    if unit in ("Y", "M") and target not in ("Y", "M"):
        # A March-based Gregorian year puts the extra day at the end.
        month = f"({name} * {step * (12 if unit == 'Y' else 1)} - 2)"
        year = f"({month} // 12 + 1970)"
        days = (
            f"(365 * {year} + {year} // 4 - {year} // 100 + {year} // 400"
            f" + (153 * ({month} % 12) + 2) // 5 - 719468)"
        )
        if target == "W":
            return f"({days} // {7 * multiple})"
        scale = int(np.timedelta64(1, "D").astype(f"m8[{target}]").view("i8"))
        return f"({days} * {scale} // {multiple})"
    scale = int(np.array(1, dtype=dtype).astype(dtype.kind + common.str[2:]).view("i8"))
    return name if scale == 1 else f"({name} * {scale})"


def _bind_times(expr, times):
    import copy

    node = ast.parse(expr.expression, mode="eval").body
    compare = isinstance(node, ast.Compare) and len(node.ops) == 1
    if compare:
        args = (node.left, node.comparators[0])
        if len({v.dtype.kind for v in times.values()}) != 1:
            return expr
    elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)) and expr.dtype.kind in "Mm":
        args = (node.left, node.right)
    else:
        return expr
    if any(not isinstance(arg, (ast.Name, ast.Constant)) for arg in args):
        return expr
    bound = copy.copy(expr)
    operands = bound.operands = dict(expr.operands)
    nat = "missingtime"
    while nat in operands:
        nat += "_"
    operands[nat] = np.asarray(np.iinfo("i8").min)
    missing = []
    common = np.result_type(*(v.dtype for v in times.values()))
    terms = {}
    for name, value in times.items():
        dtype = value.dtype
        if type(value) in (np.datetime64, np.timedelta64):
            operands[name] = np.asarray(value.astype(dtype.kind + common.str[2:])).view("i8")
        else:
            operands[name] = (
                value.view(dtype.str[0] + "i8") if type(value) is np.ndarray else _TimeCounts(value)
            )
            terms[name] = _time_term(name, dtype, common)
        missing.append(f"({name} == {nat})")
    for arg in args:
        if isinstance(arg, ast.Name) and arg.id in terms:
            promoted = ast.parse(terms[arg.id], mode="eval").body
            if arg is node.left:
                node.left = promoted
            elif compare:
                node.comparators[0] = promoted
            else:
                node.right = promoted
    invalid = str(isinstance(node.ops[0], ast.NotEq)) if compare else nat
    bound.expression = f"where({' | '.join(missing)}, {invalid}, {ast.unparse(node)})"
    return bound


def compute_cast(expr, item, options, jit, backend, accuracy):
    """Bind the receiver of a validated NumPy astype call before converting its selected values."""
    import blosc2

    from .ndarray import numeric_cast, warn_complex_cast

    if options.get("_reduce_args") or hasattr(expr, "_where_args") or getattr(expr, "_eval_kwargs", None):
        return None
    graph = parse_expression(expr.expression)
    if graph.root[:2] != ("method", "astype"):
        return None
    target = graph.infer_dtype(expr.operands)
    if target is None and expr.dtype.kind in "SU":
        target = expr.dtype
    if target is None or not target.isnative:
        return None
    receiver = expression_syntax(expr.expression)[0].body.func.value
    if isinstance(receiver, ast.Name):
        source = expr.operands[receiver.id]
    else:
        source = blosc2.lazyexpr(ast.unparse(receiver), expr.operands, evaluation="safe")
    to_string = target.kind in "SU"
    if not to_string and not numeric_cast(source.dtype, target):
        return None
    if type(source) is blosc2.LazyExpr:
        values = source.compute(item, _getitem=True, jit=jit, jit_backend=backend, fp_accuracy=accuracy)
    else:
        values = source[item]
    values = np.asarray(values)
    out = options.get("out", getattr(expr, "_output", None))
    if to_string:
        # NumPy owns conversion to a formatted byte or Unicode string.
        result = values.astype(target)
        if out is not None:
            out[...] = result
            return out
        return result if options.get("_getitem") else blosc2.asarray(result, **options)
    if out is None and not options.get("_getitem"):
        result = blosc2.asarray(values, dtype=target, **options)
        expr._native_execution_report = getattr(result, "_native_execution_report", {"route": "native-view"})
        return result
    warn_complex_cast(values.dtype, target)
    result, flags = blosc2.blosc2_ext._cast_view(values, target)
    expr._native_execution_report = {"route": "native-cast", "cast_flags": flags}
    if out is not None:
        out[...] = result
        return out
    return result


def bind_boolean_root(tree, inputs):
    """Fold scalar short circuits before lowering array logical operations."""
    from .expression_graph import arithmetic_names

    scalars = {
        name: value
        for name, value in inputs.items()
        if type(value) in (bool, int, float)
        or (
            (type(value) is np.ndarray or isinstance(value, np.generic))
            and not value.shape
            and value.dtype.kind in "biuf"
        )
    }

    def scalar(node):
        if isinstance(node, ast.Name):
            return scalars.get(node.id)
        if isinstance(node, ast.Constant):
            return node.value if type(node.value) in (bool, int, float) else None
        text = ast.unparse(node)
        names = arithmetic_names(text)
        if names is not None and all(name in scalars for name in names):
            return parse_expression(text).evaluate(scalars)
        return None

    def truth(node, invert=False):
        if not invert and isinstance(node, ast.Compare):
            return node
        op = ast.Eq() if invert else ast.NotEq()
        return ast.Compare(node, [op], [ast.Constant(0)])

    class Bind(ast.NodeTransformer):
        def visit_UnaryOp(self, node):
            if isinstance(node.op, ast.Not):
                return truth(self.visit(node.operand), invert=True)
            return self.generic_visit(node)

        def visit_BoolOp(self, node):
            conjunction = isinstance(node.op, ast.And)
            result = self.visit(node.values[0])
            for child in node.values[1:]:
                value = scalar(result)
                if value is not None:
                    if bool(value) != conjunction:
                        break
                    result = self.visit(child)
                    continue
                op = ast.BitAnd() if conjunction else ast.BitOr()
                result = ast.BinOp(truth(result), op, truth(self.visit(child)))
            return result

    root = Bind().visit(tree)
    return root, scalar(root)


def _bind_boolean(expr):
    import copy

    if not any(token in expr.expression for token in (" and ", " or ", "not ")):
        return expr
    tree, nodes = expression_syntax(expr.expression)
    if not any(isinstance(n, (ast.BoolOp, ast.Not)) for n in nodes):
        return expr
    inputs = expr.operands
    root, value = bind_boolean_root(copy.deepcopy(tree.body), inputs)
    bound = copy.copy(expr)
    names = {node.id for node in ast.walk(root) if isinstance(node, ast.Name)}
    bound.operands = {k: v for k, v in inputs.items() if k in names}
    shape = np.broadcast_shapes(*(getattr(v, "shape", ()) for v in inputs.values()))
    bound._shape = shape
    if value is not None:
        bound.expression = "chosen"
        bound.operands = {"chosen": np.broadcast_to(np.asarray(value), shape)}
    else:
        bound.expression = ast.unparse(root)
        logical = (
            isinstance(tree.body, ast.BoolOp)
            and isinstance(root, ast.BinOp)
            and isinstance(root.op, (ast.BitAnd, ast.BitOr))
        )
        numeric = logical and not hasattr(expr, "_where_args") and expr.dtype.kind in "iuf"
        active = np.broadcast_shapes(*(getattr(v, "shape", ()) for v in bound.operands.values()))
        if numeric or active != shape:
            # Preserve the declared logical output dtype and the domain of a skipped operand.
            name = "unit"
            while name in inputs:
                name += "_"
            unit = np.asarray(1, dtype=expr.dtype if numeric else bool)
            bound.operands[name] = unit if active == shape else np.broadcast_to(unit, shape)
            bound.expression = f"({bound.expression}) * {name}"
    return bound


def _bind_predicates(expr):
    from types import SimpleNamespace

    import blosc2

    expr = _bind_boolean(expr)
    arrays = (blosc2.NDArray, blosc2.NDField, np.ndarray)
    times = {
        name: v
        for name, v in expr.operands.items()
        if type(v) in (*arrays, np.datetime64, np.timedelta64) and v.dtype.kind in "Mm"
    }
    if times:
        return _bind_times(expr, times)
    if not any(
        (type(v) in arrays or _external_reader(v)) and v.dtype.kind in "SU" for v in expr.operands.values()
    ):
        return expr
    operands = dict(expr.operands)

    def operand(node):
        value = operands.get(node.id) if isinstance(node, ast.Name) else getattr(node, "value", None)
        if type(value) in (str, bytes, np.str_, np.bytes_):
            return np.asarray(value)
        if (
            (type(value) in arrays or _external_reader(value))
            and value.dtype.isnative
            and value.dtype.kind in "SU"
            and value.dtype.itemsize
        ):
            return value
        return None

    class Bind(ast.NodeTransformer):
        def bind(self, node, op, args):
            left, right = map(operand, args)
            if left is None or right is None or left.dtype.kind != right.dtype.kind:
                return self.generic_visit(node)
            name = f"text{len(operands)}"
            while name in operands:
                name += "_"
            operands[name] = TextPredicate(op, left, right)
            return ast.Name(name, ast.Load())

        def visit_Compare(self, node):
            op = {ast.Eq: "eq", ast.NotEq: "ne", ast.Lt: "lt", ast.LtE: "le", ast.Gt: "gt", ast.GtE: "ge"}
            if len(node.ops) == 1 and type(node.ops[0]) in op:
                return self.bind(node, op[type(node.ops[0])], [node.left, *node.comparators])
            return self.generic_visit(node)

        def visit_Call(self, node):
            if (
                isinstance(node.func, ast.Name)
                and node.func.id in {"startswith", "endswith", "contains"}
                and len(node.args) == 2
                and not node.keywords
            ):
                return self.bind(node, node.func.id, node.args)
            return self.generic_visit(node)

    tree = Bind().visit(ast.parse(expr.expression, mode="eval"))
    if len(operands) == len(expr.operands):
        return expr
    # Keep internal tile readers out of serialized LazyExpr operands. The
    # public expression retains its validation policy and its original inputs.
    bound = SimpleNamespace(**vars(expr))
    bound.dtype, bound.shape = expr.dtype, expr.shape
    bound._is_full_slice = expr._is_full_slice
    bound._reduction_identity = expr._reduction_identity
    bound.expression = ast.unparse(tree)
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    bound.operands = {k: v for k, v in operands.items() if k in names}
    return bound


def _external_reader(value):
    import blosc2

    if type(value) in (np.ndarray, blosc2.NDArray, int, float, complex, bool):
        return False

    from .ctable_storage import _AllValidRows, _RemoteHDF5Field
    from .remote_parquet import _ParquetColumn

    return type(value) in (
        blosc2.C2Array,
        blosc2.RemoteArray,
        blosc2.SimpleProxy,
        blosc2.Proxy,
        blosc2.ProxyNDField,
        _AllValidRows,
        _RemoteHDF5Field,
        _ParquetColumn,
    )


def _reader_operand(value):
    import blosc2

    from .menudet_lazy import MenudetLazyArray

    return type(value) in (
        blosc2.NDField,
        TextPredicate,
        MenudetLazyArray,
        _TimeCounts,
        _NumericText,
    ) or _external_reader(value)


def _extended_dtype(dtype):
    return dtype is not None and (
        (dtype.kind == "f" and dtype.itemsize > 8) or (dtype.kind == "c" and dtype.itemsize > 16)
    )


def _extended_result_type(dtype, requested, operation):
    if not operation:
        return dtype
    if operation in {"any", "all"}:
        return np.dtype("?")
    if operation in {"argmin", "argmax"}:
        return np.dtype("intp")
    if requested is not None and operation not in {"min", "max"}:
        return requested.newbyteorder("=")
    if operation in {"std", "var"} and dtype.kind == "c":
        return np.empty((), dtype).real.dtype.newbyteorder("=")
    return dtype.newbyteorder("=")


def _extended_source(
    original,
    expr,
    where,
    selected,
    newshape,
    full,
    operation,
    axis,
    keepdims,
    requested,
    ddof,
    initial,
    include_initial,
    out,
    storage_options,
    row_ids,
    source_shape,
):
    import blosc2

    from .lazyexpr import check_reopened_output
    from .typed_exec import extended_records

    geometry, shape, kept = selected
    operands = {k: np.asarray(v) if isinstance(v, np.generic) else v for k, v in expr.operands.items()}
    adapter = GraphAdapter(operands)
    mapped = adapter.visit(expression_syntax(expr.expression)[0].body)
    mask = _bind_statistics_mask(adapter, where) if where is not None else None
    if where is not None and mask is None:
        return None
    if source_shape is not None:
        shape = source_shape
    elif row_ids is not None:
        shape = (len(row_ids), *shape[1:])
    dtype = _extended_result_type(expr.dtype, requested, operation)
    if operation:
        scan = operation in SCAN_OPERATIONS
        opts = {"axis": axis}
        if scan:
            opts["include_initial"] = bool(include_initial)
        else:
            opts.update(keepdims=keepdims, where=mask)
        root = adapter.reduction(operation, mapped, opts)
        adapter.nodes[root]["ddof"] = float(ddof)
        if operation in {"min", "max"} and mask is not None and initial is None:
            initial = expr._reduction_identity(operation)
    records, names, result_shape = extended_records(adapter.nodes, shape, operation)
    owners = adapter.arrays
    selections = _project_selections(owners, geometry, kept)
    bound = _select_owners(owners, selections, full, operation=operation, axis=axis, domain=expr.shape)
    check_reopened_output(owners, out, (storage_options or {}).get("urlpath"))
    if out is not None and (
        out.shape != result_shape or not np.can_cast(dtype, out.dtype, casting="same_kind")
    ):
        return None
    stored = storage_options is not None
    info = {"shape": result_shape, "dtype": dtype}
    with _checked_output_scratch(info if stored or out is not None else None) as values:
        if values is None:
            values = np.empty(result_shape, dtype=dtype)
        result = blosc2.blosc2_ext._execute_selected_schedule(
            None,
            bound,
            {} if full else selections,
            out=values,
            row_ids=row_ids,
            extended=(records, names, initial, None),
            source_shape=source_shape,
        )
        if result is None:
            return None
        values, report = result
        original._native_execution_report = report
        translate_statistical_fp_flags(report["fp_flags"], operation or "map")
        if stored and out is None:
            out = blosc2.uninit(result_shape, dtype=dtype, **storage_options)
        if type(out) is blosc2.NDArray and out.dtype == dtype:
            return blosc2.blosc2_ext._store_view(values, out)
        if out is not None:
            out[...] = values
            return out
        return values if newshape is None else values.reshape(newshape)


def _numeric_source(dtype):
    return (dtype.kind in "biuf" and dtype.itemsize <= 8) or (
        dtype.kind == "c" and dtype.itemsize in (8, 16)
    )


def _needs_bound_view(value):
    import blosc2

    if type(value) in (np.ndarray, blosc2.NDArray):
        dtype = value.dtype
        return not dtype.isnative or dtype.type is np.float16 or _extended_dtype(dtype)
    return type(value) is np.float16 or _reader_operand(value)


def _logical_dtype(dtype):
    return np.dtype("f4") if dtype.kind == "f" and dtype.itemsize == 2 else dtype.newbyteorder("=")


def _project_selections(owners, geometry, kept):
    selections = {}
    for name, owner in owners.items():
        offset = len(geometry) - len(owner.shape)
        projected = [
            g if size != 1 or not g[2] else (0, 1, 1)
            for size, g in zip(owner.shape, geometry[offset:], strict=True)
        ]
        owner_shape = tuple(g[2] for g, keep in zip(projected, kept[offset:], strict=True) if keep)
        selections[name] = projected, owner_shape, kept[offset:]
    return selections


def _callback_array(owner):
    import blosc2

    return type(owner) is blosc2.NDArray and (
        owner.schunk._has_postfilter or blosc2.blosc2_ext.reads_need_python(owner)
    )


def _selection_item(projection):
    projected, _, kept = projection
    # A normalized negative stop below zero must stay before index zero.
    parts = []
    for (start, step, extent), keep in zip(projected, kept, strict=True):
        stop = start + step * extent
        parts.append(slice(start, None if step < 0 and stop < 0 else stop, step) if keep else start)
    return tuple(parts)


def _select_owners(
    owners, selections, full, *, operation=None, axis=None, domain=None, grid=None, getitem=False
):
    import blosc2

    selected_owners = {}
    for name, owner in owners.items():
        if type(owner) is _NumericText:
            selected_owners[name] = owner.bind(None if full else _selection_item(selections[name]))
            continue
        if type(owner) is _TimeCounts:
            owner = owner.value
        if type(owner) is np.float16:
            owner = np.asarray(owner)
        if type(owner) is blosc2.SimpleProxy and type(owner.src) is np.ndarray:
            owner = owner.src
        callback = _callback_array(owner)
        external = _external_reader(owner) or callback
        selection = None
        if not full and name in selections and (external or type(owner) is np.ndarray):
            selection = _selection_item(selections[name])
        if type(owner) in (blosc2.Proxy, blosc2.ProxyNDField):
            proxy = owner if type(owner) is blosc2.Proxy else owner.proxy
            # A bounded cache can evict a selected chunk during a later fetch.
            if proxy._cache_coordinator is None and proxy._schunk_cache.mode != "r":
                cache = proxy.fetch(selection or ())
                selected_owners[name] = cache if owner is proxy else cache.fields[owner.field]
                continue
        if external:
            from .storage_readers import PostfilterReader, ReaderState, SequentialChunkReader, StorageReader

            if callback and full and grid is None and owner.ndim == 1 and owner.shape == domain:
                reader = SequentialChunkReader(owner)
            elif callback and owner.schunk._has_postfilter:
                dense = (
                    getitem
                    and selection is not None
                    and owner.size * owner.dtype.itemsize * len(owners) < blosc2.MAX_FAST_PATH_SIZE
                )
                reader = PostfilterReader(
                    owner, selection, axis, domain, operation in SCAN_OPERATIONS, grid=grid, dense=dense
                )
            else:
                reader = StorageReader(owner, owner.shape, selection)
            owner = ReaderState(reader)
            owner.dtype = _logical_dtype(owner.dtype)
        elif selection:
            selections.pop(name)
            owner = np.asarray(owner[selection])
        selected_owners[name] = owner
    return selected_owners


def column_selection(shape, rows, selection=(), *, flatten=False):
    """Describe the logical row view without loading the column."""
    item, ids = (), None
    if isinstance(rows, slice):
        item = (rows,)
        shape = (len(range(*rows.indices(shape[0]))), *shape[1:])
    elif rows is not None:
        ids = rows
        shape = (len(rows), *shape[1:])
    if selection:
        from ndindex import ndindex

        # A new axis changes the logical shape but consumes no source dimension.
        shape = (shape[0], *ndindex(selection).newshape(shape[1:]))
        item = (*(item or (slice(None),)), *(s for s in selection if s is not None))
        if all(type(s) is slice and s == slice(None) for s in item):
            item = ()
    if flatten:
        shape = (shape[0], math.prod(shape[1:]))
    return item, ids, shape


def compute_column_norm(values, order, axis, rows=None, *, projection=None):
    """Bind a fixed-shape column or transform batch to the native norm reducer."""
    import operator

    import blosc2

    from .expression_graph import reduction_axes

    item, ids, shape = projection or column_selection(values.shape, rows)
    rank = len(shape)
    if axis is None:
        axes = () if order is None else tuple(range(rank))
    else:
        axes = tuple(map(operator.index, axis)) if isinstance(axis, tuple) else (operator.index(axis),)
        if len(axes) == 1 and isinstance(order, str):
            raise ValueError("Invalid norm order for vectors")
        reduction_axes(shape, axes)
        axes = tuple(i % rank for i in axes)
    if len(axes) > 2 or (not axes and (axis is not None or order is not None)):
        raise ValueError("Improper number of dimensions to norm.")
    if isinstance(order, str) and (len(axes) != 2 or order not in ("f", "fro", "nuc")):
        raise ValueError("Invalid norm order")
    if len(axes) == 2 and order in (2, -2, "nuc") and values.dtype.type is np.float16:
        raise TypeError("array type float16 is unsupported in linalg")
    full = not item
    if order in (1, 2, np.inf) and axes and 0 in shape and np.lib.NumpyVersion(np.__version__) < "2.3.0":
        # Before NumPy 2.3 the final maximum had no zero identity.
        leading = order == np.inf and not shape[axes[0]]
        matrix = len(axes) == 2 and (
            (order == 1 and not shape[axes[1]]) or (order == 2 and min(shape[d] for d in axes) == 0)
        )
        if leading or matrix:
            _empty_extrema("max")
    selections = {}
    if not full:
        selections["values"] = _selected_source_geometry(values.shape, item)
    owners = _select_owners(
        {"values": values}, selections, full, operation="norm", axis=axis, domain=values.shape
    )
    result = blosc2.blosc2_ext._execute_selected_schedule(
        None, owners, selections, row_ids=ids, norm=(axes, order), source_shape=shape
    )
    if result is None:
        raise TypeError("Unsupported column norm source")
    dtype = values.dtype
    if dtype.kind in "fc":
        target = np.empty((), dtype=dtype).real.dtype.newbyteorder("=")
        if target != result.dtype:
            result, _ = blosc2.blosc2_ext._cast_view(result, target)
    return result[()] if not result.ndim else result


def compute_stored_map(expr, item, options, jit, backend, accuracy):
    import blosc2

    options = dict(options)
    options.pop("_use_index", None)
    out = options.pop("out", getattr(expr, "_output", None))
    if out is not None and (type(out) is not blosc2.NDArray or options):
        return None
    if options.keys() - {
        "chunks",
        "blocks",
        "cparams",
        "dparams",
        "meta",
        "urlpath",
        "contiguous",
        "mode",
        "mmap_mode",
        "initial_mapping_size",
        "locking",
        "storage",
    }:
        return None
    return compute_selected_source(
        expr,
        item,
        out=out,
        fp_accuracy=accuracy,
        execution_kwargs={"jit": jit, "jit_backend": backend},
        storage_options=options,
    )


def _materialize_map(schedule, owners, info, out, options, full, selections, domain):
    import blosc2

    from .lazyexpr import check_reopened_output
    from .menudet_lazy import MenudetLazyArray
    from .resident_execution import typed_storage_inputs_eligible

    owners = _select_owners(owners, selections, full, domain=domain)
    arrays = {
        (k, i): v.ndarr if type(v) is blosc2.NDField else v
        for k, owner in owners.items()
        for i, v in enumerate(
            owner.operands.values()
            if type(owner) is TextPredicate
            else owner.inputs.values()
            if type(owner) is MenudetLazyArray
            else (owner,)
        )
    }
    check_reopened_output(arrays, out, options.get("urlpath"))
    if any(
        v is out
        or (
            type(v) is blosc2.NDArray
            and (v.schunk._has_postfilter or blosc2.blosc2_ext.reads_need_python(v))
        )
        for v in arrays.values()
    ):
        return None
    if (
        sum(
            _selection_cache_bytes(v, type(owners[key]) is TextPredicate)
            for (key, _), v in arrays.items()
            if type(v) is blosc2.NDArray
        )
        > 64 * 1024**2
    ):
        return None
    if out is not None and (_has_output_callback(out) or blosc2.blosc2_ext.reads_need_python(out)):
        return None
    if out is None:
        options = dict(options)
        if full and "chunks" not in options and "blocks" not in options:
            first = next((v for v in arrays.values() if type(v) is blosc2.NDArray), None)
            if first is not None and first.shape == info["shape"]:
                options.update(chunks=first.chunks, blocks=first.blocks)
        out = blosc2.uninit(info["shape"], dtype=info["dtype"], **options)
    if (
        full
        and not any(_needs_bound_view(v) for v in owners.values())
        and typed_storage_inputs_eligible(owners)
        and schedule.admit_array_output(owners, out)
    ):
        return schedule.execute_arrays(
            owners, out=out, workers=max(1, blosc2.nthreads), max_worker_scratch=64 * 1024**2
        )
    return blosc2.blosc2_ext._execute_selected_schedule(
        schedule, owners, {} if full else selections, out=out
    )


def compute_selected_source(  # noqa: C901 -- validate slice and reduction metadata before native execution
    expr,
    item,
    *,
    operation=None,
    axis=None,
    dtype=None,
    ddof=0,
    keepdims=False,
    include_initial=False,
    initial=None,
    where=None,
    out=None,
    fp_accuracy=None,
    execution_kwargs=None,
    storage_options=None,
    row_ids=None,
    source_shape=None,
):
    import blosc2

    original = expr
    evaluate = getattr(expr, "_eval_kwargs", None)
    if evaluate is not None:
        from .lazyexpr import validate_evaluate_options

        validate_evaluate_options(evaluate)
    if operation in {"prod", "cumulative_prod"} and expr.dtype.kind in "SU" and dtype is not None:
        import copy

        node = expression_syntax(expr.expression)[0].body
        if not isinstance(node, ast.Name) or np.dtype(dtype).kind not in "biufc":
            return None
        expr = copy.copy(expr)
        expr._dtype = np.dtype(dtype)
        expr.operands = {node.id: _NumericText(expr.operands[node.id], expr._dtype)}
    if operation in {"any", "all"} and expr.dtype.kind in "SU":
        import copy

        node = expression_syntax(expr.expression)[0].body
        if not isinstance(node, ast.Name):
            return None
        value = expr.operands[node.id]
        if type(value) not in (np.ndarray, blosc2.NDArray, blosc2.NDField) or not value.dtype.isnative:
            return None
        expr = copy.copy(expr)
        expr.operands = {node.id: TextPredicate("ne", value, np.asarray("", dtype=expr.dtype.char))}
        expr._dtype = np.dtype("?")
    filtered = operation and getattr(expr, "_where_args", {}).keys() == {"_where_x"}
    if filtered:
        import copy

        # A single arm denotes compaction. Keep the predicate in the reducer
        # so a filtered aggregate needs neither a temporary array nor a count pass.
        if (
            where is not None
            or any(hasattr(expr, key) for key in ("_indices", "_order", "_output"))
            or (axis is not None and expr.ndim != 1)
        ):
            return None
        target = expr._where_args["_where_x"]
        where = copy.copy(expr)
        del where._where_args
        where._dtype = np.dtype("bool")
        if type(target) is blosc2.LazyExpr:
            expr = target
        elif type(target) in (np.ndarray, blosc2.NDArray, blosc2.NDField):
            expr = copy.copy(where)
            expr.expression, expr.operands = "value", {"value": target}
            expr._dtype = target.dtype
        else:
            return None
        if len(getattr(expr, "_where_args", ())) == 1 or expr.dtype.kind not in "biufc":
            return None
    if any(type(v) is blosc2.LazyUDF for v in expr.operands.values()):
        import copy

        from .dsl_execution import prepare_dsl_udf

        expr = copy.copy(expr)
        expr.operands = dict(expr.operands)
        for key, udf in expr.operands.items():
            if type(udf) is blosc2.LazyUDF:
                generated = prepare_dsl_udf(udf, dict(udf.kwargs))
                if generated is None or generated.shape != udf.shape:
                    return None
                expr.operands[key] = generated
    predicate = _bind_predicates(expr)
    if _NUMPY_VALUE_PROMOTION:
        if type(where) is blosc2.LazyExpr and _bind_predicates(where) is where:
            where = _bind_numpy1_scalar(where)
            if where is None:
                return None
        if predicate is expr:
            predicate = _bind_numpy1_scalar(expr)
            if predicate is None:
                return None
    expr = predicate
    if hasattr(expr, "_where_args"):
        expr = _native_select_expression(expr, {"out": out})
        if expr is None:
            return None
    if (
        not operation
        and storage_options is None
        and out is None
        and type(item) is tuple
        and any(i is None for i in item)
    ):
        # Inserted axes have no input extent. Restore them after computing the selected coordinates.
        if not expr.shape or any(
            i is not None and i is not Ellipsis and type(i) not in (int, slice) for i in item
        ):
            return None
        newshape = np.broadcast_to(np.empty((), dtype=bool), expr.shape)[item].shape
        item = tuple(i for i in item if i is not None)
    else:
        newshape = None
    full = expr._is_full_slice(item)
    requested = np.dtype(dtype) if dtype is not None else None
    input_dtype = expr.dtype
    extended = _extended_dtype(requested) or any(
        _extended_dtype(getattr(v, "dtype", None)) for v in expr.operands.values()
    )
    complex_source = input_dtype.kind == "c" and (extended or input_dtype.itemsize in (8, 16))
    integer_mean = (
        operation == "mean"
        and requested is not None
        and requested.kind in "iu"
        and requested.isnative
        and (input_dtype.kind in "biu" or _saturating_mean_available(input_dtype))
    )
    if (
        any(hasattr(expr, key) for key in ("_indices", "_order"))
        or (hasattr(expr, "_output") and out is None)
        or not _native_first_syntax(expr.expression, complex_literals=complex_source)
    ):
        return None
    if not extended and any(
        not _numeric_source(owner.dtype)
        if _needs_bound_view(owner)
        else not _native_first_operand(owner, allow_empty=True, allow_complex=True)
        for owner in expr.operands.values()
    ):
        return None
    nodes = expression_syntax(expr.expression)[1]
    if any(
        isinstance(node, ast.Call)
        and (not isinstance(node.func, ast.Name) or node.func.id not in NATIVE_ELEMENTWISE_CALLS)
        for node in nodes
    ):
        return None
    shapes = [getattr(owner, "shape", ()) for owner in expr.operands.values()]
    domain = shapes[0] if len(shapes) == 1 else np.broadcast_shapes(*shapes)
    if full and type(item) is tuple and len(item) > len(domain):
        raise IndexError("too many indices for array")
    if where is not None and (
        operation
        not in {"sum", "prod", "min", "max", "mean", "var", "std", "any", "all", "argmin", "argmax"}
        or type(where) not in (np.ndarray, blosc2.NDArray, blosc2.NDField, blosc2.LazyExpr)
        or where.dtype != np.dtype("bool")
        or np.broadcast_shapes(domain, where.shape) != domain
        or (
            type(where) is blosc2.LazyExpr
            and (
                not _native_first_syntax(_bind_predicates(where).expression)
                or any(hasattr(where, key) for key in ("_where_args", "_indices", "_order", "_output"))
                or getattr(where, "_eval_kwargs", None) is not None
            )
        )
    ):
        return None
    selected = (
        ([(0, 1, n) for n in domain], domain, (True,) * len(domain))
        if full
        else _selected_source_geometry(domain, item)
    )
    if selected is None:
        return None
    geometry, shape, kept = selected
    if row_ids is not None or source_shape is not None:
        if not shape or where is not None or (source_shape is not None and len(expr.operands) != 1):
            return None
        if row_ids is not None and any(getattr(v, "shape", None) != domain for v in expr.operands.values()):
            return None
        shape = source_shape if source_shape is not None else (len(row_ids), *shape[1:])
    if operation:
        if axis is not None and type(axis) not in (int, tuple):
            return None
        axis = _scalar_axis(axis, len(shape))
        axes = tuple(range(len(shape))) if axis is None else (axis,) if type(axis) is int else axis
        if any(type(a) is not int or not -len(shape) <= a < len(shape) for a in axes) or len(
            {a % len(shape) for a in axes}
        ) != len(axes):
            return None
        count = math.prod(shape[a] for a in axes)
        if not count and operation in {"min", "max", "argmin", "argmax"} and where is None:
            _empty_extrema(operation)
        if operation in {"mean", "var", "std"} and (
            not isinstance(ddof, (int, float, np.integer, np.floating)) or count > 2**53
        ):
            return None
        if not count and operation in {"mean", "var", "std"} and (where is None or len(axes) == len(shape)):
            raise ValueError("mean of an empty array is not defined")
        if (
            requested is not None
            and not extended
            and not integer_mean
            and not complex_source
            and requested.kind != "c"
            and not (
                operation in {"sum", "prod", "mean", "std", "var"} | SCAN_OPERATIONS
                and requested.isnative
                and requested.kind in "biu"
            )
            and requested.newbyteorder("=") not in (np.dtype("f2"), np.dtype("f4"), np.dtype("f8"))
        ):
            return None
    policy = blosc2.jit_config.execution_options()
    options = execution_kwargs or {}
    if options.keys() - {"jit", "jit_backend", "math_backend"}:
        return None
    backend = options.get("jit_backend") or policy["jit_backend"]
    if backend not in {None, "cc", "tcc"}:
        return None
    if extended:
        return _extended_source(
            original,
            expr,
            where,
            selected,
            newshape,
            full,
            operation,
            axis,
            keepdims,
            requested,
            ddof,
            initial,
            include_initial,
            out,
            storage_options,
            row_ids,
            source_shape,
        )
    try:
        operands = dict(expr.operands)
        # A fused expression can spell nonfinite literals as names.
        if "nan" in expr.expression or "inf" in expr.expression:
            real = np.float32 if input_dtype in (np.float16, np.float32, np.complex64) else np.float64
            for name in ("nan", "inf"):
                operands.setdefault(name, real(getattr(math, name)))
        adapter = GraphAdapter.from_sources(operands)
        tree = ast.parse(normalize_native_arithmetic(expr.expression, expr.operands), mode="eval").body
        mapped = adapter.visit_map(tree, reduction=bool(operation))
        mask = _bind_statistics_mask(adapter, where) if where is not None else None
        if where is not None and mask is None:
            return None
        root = mapped
        if operation:
            target = _logical_dtype(requested) if requested is not None else None
            scan = operation in SCAN_OPERATIONS
            reduction = {"axis": axis, "dtype": target}
            if scan:
                reduction["include_initial"] = bool(include_initial)
            else:
                reduction.update(keepdims=keepdims, where=mask)
            if initial is not None:
                reduction["initial"] = initial
            elif mask is not None and not filtered and operation in {"min", "max"}:
                reduction["initial"] = _logical_dtype(input_dtype).type(expr._reduction_identity(operation))
            root = adapter.reduction(operation, mapped, reduction)
            if scan:
                if np.dtype(requested or input_dtype).type is np.float16:
                    adapter.nodes[root]["binary16_scan"] = True
            elif math.isfinite(ddof):
                adapter.nodes[root]["ddof"] = float(ddof)
            else:
                # The finite-ddof primitive still computes the statistic. For any
                # positive count, count / (count - ddof) is NaN or a signed zero.
                factor = np.float32(np.nan) if math.isnan(ddof) else math.copysign(0.0, -ddof)
                scale = adapter.add("constant", **scalar_descriptor(factor))
                root = adapter.add("mul", args=[root, scale])
        selections = _project_selections(adapter.arrays, geometry, kept)
        math_backend = options.get("math_backend") or policy["math_backend"]
        if (
            math_backend is None
            and input_dtype == np.dtype("f2")
            and any(n.get("name") in {"sqrt", "acosh", "asinh", "atanh"} for n in adapter.nodes)
        ):
            # Vector libraries can raise spurious flags at 0 and 1 before half packing.
            math_backend = "system"
        plan = _compile_reduction_plan(
            adapter,
            root,
            policy["jit"] if options.get("jit") is None else options["jit"],
            backend,
            fp_accuracy or policy["fp_accuracy"],
            math_backend,
        )
        if not complex_source and not native_weak_scalars_eligible(
            plan, expr.expression, expr.operands, executing=True
        ):
            return None
        owners = adapter.arrays
        schedule = plan.specialize(
            {
                key: (
                    _logical_dtype(value.dtype),
                    shape if row_ids is not None or source_shape is not None else selections[key][1],
                )
                for key, value in owners.items()
            },
            tile_items=0,
            pairwise_sum=operation == "sum",
        )
    except blosc2.MenudetError as error:
        if error.status not in {"invalid_signature", "invalid_source", "unsupported"}:
            raise
        return None
    except (NotImplementedError, KeyError):
        return None
    info = schedule.info()
    half = info["dtype"] == np.dtype("f4") and np.dtype(requested or input_dtype).type is np.float16
    time = not operation and info["dtype"] == np.dtype("i8") and input_dtype.kind in "Mm"
    result_dtype = np.dtype("f2") if half else info["dtype"]
    if time:
        result_dtype = input_dtype.newbyteorder("=")
    if not operation and result_dtype != np.dtype(input_dtype).newbyteorder("="):
        return None
    if out is not None:
        from .ndarray import numeric_cast, warn_complex_cast

        if type(out) not in (np.ndarray, blosc2.NDArray) or (
            type(out) is np.ndarray and not out.flags.writeable
        ):
            return None
        if out.shape != info["shape"]:
            if operation:
                return None
            # Only scalar fills and whole compressed maps into NumPy support output broadcasting.
            if info["shape"] and not (
                full
                and type(out) is np.ndarray
                and any(type(v) is blosc2.NDArray for v in owners.values())
                and np.broadcast_shapes(info["shape"], out.shape) == out.shape
            ):
                raise ValueError("Provided output shape does not match the slice shape.")
        if out.dtype != result_dtype and not numeric_cast(result_dtype, out.dtype):
            return None
        if not operation:
            warn_complex_cast(result_dtype, out.dtype)
    # A raising warning handler or overlapping destination must see no partial writes.
    grid = None
    if not operation and storage_options is not None and any(_callback_array(v) for v in owners.values()):
        grid = storage_options.get("chunks") or getattr(out, "chunks", None)
        if grid is not None and all(tuple(grid) == v.chunks for v in owners.values() if _callback_array(v)):
            grid = None
    deferred_store = storage_options is not None and (
        half
        or grid is not None
        or not info["shape"]
        or not math.prod(info["shape"])
        or (complex_source and (out is not None or storage_options.get("urlpath") is not None))
        or (
            out is not None
            and (
                out.dtype != result_dtype
                or out.shape != info["shape"]
                or any(out is v or (type(v) is blosc2.NDField and v.ndarr is out) for v in owners.values())
            )
        )
    )
    if storage_options is not None and not deferred_store:
        if operation:
            return None
        if info["shape"] != shape or not owners or plan.info()["stages"] != 1:
            return None
        if time:
            info = {**info, "dtype": result_dtype}
        result = _materialize_map(schedule, owners, info, out, storage_options, full, selections, domain)
        if result is None:
            return None
        values, original._native_execution_report = result
        if complex_source:
            _translate_complex_map_flags(original._native_execution_report)
        return values
    if complex_source and requested is not None and requested.kind in "iuf" and math.prod(shape):
        warnings.warn(
            "Casting complex values to real discards the imaginary part",
            np.exceptions.ComplexWarning,
            stacklevel=3,
        )
    selected_owners = _select_owners(
        owners,
        selections,
        full,
        operation=operation,
        axis=() if where is not None else axis,
        domain=domain,
        grid=grid,
        getitem=not operation and storage_options is None and out is None,
    )
    try:
        with _checked_output_scratch(
            info if out is not None or half or time or deferred_store else None
        ) as scratch:
            result = blosc2.blosc2_ext._execute_selected_schedule(
                schedule,
                selected_owners,
                {} if full else selections,
                out=scratch,
                row_ids=row_ids,
                source_shape=source_shape,
            )
    except blosc2.MenudetError as exc:
        if str(exc) == "evaluation_error: mean of an empty array is not defined":
            raise ValueError("mean of an empty array is not defined") from None
        if str(exc) in {
            "evaluation_error: Empty arg-extrema reduction",
            "evaluation_error: Empty extrema reduction",
        }:
            _empty_extrema(operation)
        raise
    if result is None:
        return None
    values, original._native_execution_report = result
    if operation:
        from .storage_readers import ReaderState

        original._native_execution_report["input_materialization_bytes"] += sum(
            getattr(owner.reader, "peak_bytes", 0)
            for owner in selected_owners.values()
            if type(owner) is ReaderState
        )
    if time:
        values = values.view(result_dtype)
    if half:
        values, flags = blosc2.blosc2_ext._pack_float16(values)
        original._native_execution_report["fp_flags"] |= flags
        if not operation:
            translate_statistical_fp_flags(original._native_execution_report["fp_flags"], "cast")
    if complex_source:
        _translate_complex_map_flags(original._native_execution_report)
        translate_statistical_fp_flags(original._native_execution_report["cast_flags"], "cast")
        translate_statistical_fp_flags(original._native_execution_report["scan_arithmetic_flags"], "reduce")
        translate_statistical_fp_flags(
            original._native_execution_report["mean_divide_flags"],
            "sqrt" if operation == "std" and ddof > count else "divide",
        )
    elif integer_mean and input_dtype.kind == "f":
        _translate_saturating_mean_flags(original._native_execution_report)
    elif operation in SCAN_OPERATIONS:
        translate_statistical_fp_flags(original._native_execution_report["fp_flags"], "accumulate")
    elif operation:
        report = original._native_execution_report
        if operation in {"mean", "var", "std"} and report["mean_divide_flags"]:
            translate_statistical_fp_flags(
                report["mean_divide_flags"], "sqrt" if operation == "std" and ddof > count else "divide"
            )
        translate_statistical_fp_flags(report["fp_flags"] & ~report["mean_divide_flags"], operation)
    if not operation and out is not None and values.dtype != out.dtype.newbyteorder("="):
        # Stage a potentially raising cast before publishing any part of the destination.
        target = out.dtype.newbyteorder("=")
        with _checked_output_scratch({"shape": values.shape, "dtype": target}) as dst:
            values, flags = blosc2.blosc2_ext._cast_view(values, target, dst)
        original._native_execution_report["cast_flags"] |= flags
    if deferred_store:
        from .lazyexpr import check_reopened_output

        check_reopened_output(owners, out, storage_options.get("urlpath"))
        if out is None:
            out = blosc2.uninit(values.shape, dtype=values.dtype, **storage_options)
        original._native_execution_report["output_copy_bytes"] = values.nbytes
        return blosc2.blosc2_ext._store_view(values, out)
    if out is not None:
        out[...] = values
        return out
    return values if newshape is None else values.reshape(newshape)


def _extended_selection(predicate, target, item, positions, storage):
    import blosc2

    from .typed_exec import extended_records

    if np.broadcast_shapes(*(getattr(v, "shape", ()) for v in predicate.operands.values())) != target.shape:
        return None
    operands = {k: np.asarray(v) if isinstance(v, np.generic) else v for k, v in predicate.operands.items()}
    adapter = GraphAdapter(operands)
    adapter.visit(expression_syntax(predicate.expression)[0].body)
    records, names, _ = extended_records(adapter.nodes, target.shape, None)
    owners = adapter.arrays
    key = None
    if not positions:
        key = next((name for name, value in owners.items() if value is target), "")
        owners[key] = target
    full = predicate._is_full_slice(item)
    selections = {}
    if not full:
        selected = _selected_source_geometry(target.shape, item)
        if selected is None or positions:
            return None
        geometry, _, kept = selected
        selections = _project_selections(owners, geometry, kept)
    bound = _select_owners(owners, selections, full)
    kwargs = (
        {}
        if positions
        else {k: v for k, v in storage.items() if k in {"cparams", "dparams", "chunks", "blocks"}}
    )
    dtype = np.dtype("i8") if positions else target.dtype
    kwargs["chunks"], kwargs["blocks"] = blosc2.compute_chunks_blocks(
        (max(1, target.size),), kwargs.get("chunks"), kwargs.get("blocks"), dtype
    )
    out = blosc2.empty((0,), dtype=dtype, **kwargs)
    result = blosc2.blosc2_ext._execute_selected_schedule(
        None, bound, {} if full else selections, out=out, extended=(records, names, None, key)
    )
    if result is not None:
        translate_statistical_fp_flags(result[1]["fp_flags"], "comparison")
    return result


def compute_filtered_source(expr, item, options, jit, backend, accuracy, *, segments=None):  # noqa: C901
    """Compact a comparison into compressed values or logical positions."""
    import blosc2

    from . import indexing

    if (
        len(expr._where_args) != 1
        or not 1 <= len(expr.operands) <= 128
        or options.keys()
        - {
            "_getitem",
            "_use_index",
            "chunks",
            "blocks",
            "cparams",
            "dparams",
            "urlpath",
            "contiguous",
            "mode",
        }
        or hasattr(expr, "_output")
        or getattr(expr, "_eval_kwargs", None) is not None
    ):
        return None
    target = expr._where_args["_where_x"]
    full = expr._is_full_slice(item)
    indices = getattr(expr, "_indices", False)
    if (
        (
            type(target) not in (blosc2.NDArray, blosc2.NDField, np.ndarray)
            and not (indices and _external_reader(target))
        )
        or target.dtype.hasobject
        or not 1 <= target.ndim <= 16
        or backend not in {None, "cc", "tcc"}
    ):
        return None
    order = getattr(expr, "_order", None)
    if isinstance(order, str):
        order = [order]
    getitem = options.get("_getitem", False)
    storage = {k: v for k, v in options.items() if not k.startswith("_")}
    if "urlpath" in storage or "storage" in storage:
        from .ndarray import check_order_output

        check_order_output({**expr.operands, None: target}, storage)
    cache_tokens = None
    if full and target.ndim == 1 and options.get("_use_index", True):
        cache_tokens = indexing.query_cache_tokens(target, expr.operands)
        indexed = indexing.indexed_positions(expr, order, cache_tokens, (jit, backend, accuracy))
        if indexed is not None:
            coords, route = indexed
            expr._native_execution_report = {"route": route, "selected_items": len(coords)}
            if not indices and not getitem and type(target) is blosc2.NDArray:
                from .ndarray import materialize_ordered_rows

                return materialize_ordered_rows(target, coords, storage)
            values = coords if indices else indexing.gather_positions(target, coords)
            return values if getitem else blosc2.asarray(values, **storage)
    predicate = _bind_predicates(expr)
    if _NUMPY_VALUE_PROMOTION and predicate is expr:
        predicate = _bind_numpy1_scalar(expr)
        if predicate is None:
            return None
    if any(_extended_dtype(getattr(v, "dtype", None)) for v in predicate.operands.values()):
        if segments is not None or (target.ndim > 1 and (indices or order)):
            return None
        positions = indices or bool(order)
        result = _extended_selection(predicate, target, item, positions, storage)
        if result is None:
            return None
        dest, report = result
        return _finish_selection(expr, dest, report, positions, getitem, storage, target, order, indices)
    inputs = predicate.operands
    syntax, nodes = expression_syntax(predicate.expression)
    tree = syntax.body
    if _needs_precision_binding(inputs, nodes):
        # Bind weak scalars before projecting slices, including extra scalar views.
        inputs = inputs.copy()
        tree = bind_map_precision(ast.parse(predicate.expression, mode="eval").body, inputs)
        nodes = ast.walk(tree)
    operands = {}
    names = {node.id for node in nodes if isinstance(node, ast.Name)}
    for key, value in inputs.items():
        if key not in names:
            continue
        if type(value) in (bool, int, float):
            if not _native_first_operand(value):
                return None
            continue
        if isinstance(value, np.generic) or type(value) is complex:
            value = np.asarray(value)
        if (
            type(value) not in (blosc2.NDArray, blosc2.NDField, np.ndarray, TextPredicate, _TimeCounts)
            and not _external_reader(value)
        ) or not _numeric_source(value.dtype):
            return None
        operands[key] = value
    if not operands:
        return None
    shape = target.shape
    if any(v.shape != shape for v in operands.values()) and (
        np.broadcast_shapes(*(v.shape for v in operands.values())) != shape
    ):
        return None
    if not _native_first_syntax(predicate.expression):
        return None
    sources = [
        v.ndarr if type(v) is blosc2.NDField else v
        for owner in operands.values()
        for v in (
            owner.stored
            if type(owner) is TextPredicate
            else (owner.value,)
            if type(owner) is _TimeCounts
            else (owner,)
        )
    ]
    origin = target.ndarr if type(target) is blosc2.NDField else target
    selections = {}
    if not full:
        selected = _selected_source_geometry(shape, item)
        if selected is None or any(hasattr(expr, key) for key in ("_order", "_indices")):
            return None
        geometry, shape, kept = selected
        if not shape:
            # A scalar predicate still compacts a one-element domain into zero or one values.
            shape = (1,)
            kept = (*kept[:-1], True)
        selections = _project_selections({**operands, None: target}, geometry, kept)
    if segments is not None:
        ids, length, items = segments
        tail = min(length, items - int(ids[-1]) * length)
        shape = ((len(ids) - 1) * length + tail,)
    if order:
        keys = [order] if isinstance(order, str) else order
        if (
            type(keys) not in (tuple, list)
            or not target.dtype.names
            or any(type(k) is not str or k not in target.dtype.names for k in keys)
            or len(keys) != len(set(keys))
        ):
            return None
    if (target.ndim > 1 and (indices or order)) or (type(target) is not blosc2.NDArray and order):
        return None
    cacheable = cache_tokens is not None and not indices and not order and type(target) is blosc2.NDArray
    positions = (
        indices or bool(order) or (full and getitem and type(target) is blosc2.NDArray and target.ndim == 1)
    )
    dt = np.dtype("int64") if positions else target.dtype
    grid = (max(1, math.prod(origin.chunks)),) if type(origin) is blosc2.NDArray else None
    if not positions:
        grid = options.get("chunks") or grid
    blocks = None if positions else options.get("blocks")
    grid, blocks = blosc2.compute_chunks_blocks((max(1, math.prod(shape)),), grid, blocks, dt)
    remaining = 64 * 1024**2 - grid[0] * dt.itemsize
    for source in sources if positions else [*sources, origin]:
        if type(source) is blosc2.NDArray:
            remaining -= _selection_cache_bytes(source, segments is not None)
    if remaining < 0:
        return None
    cache_key = _native_plan_cache_key(predicate, jit, options) if full and segments is None else None
    cache_key = (cache_key, tuple(operands), backend, accuracy) if cache_key is not None else None
    prepared = getattr(expr, "_prepared_selection", None)
    try:
        if cache_key is not None and prepared is not None and prepared[0] == cache_key:
            schedule = prepared[1]
        else:
            adapter = GraphAdapter(
                inputs, input_dtypes={name: _logical_dtype(value.dtype) for name, value in operands.items()}
            )
            root = adapter.visit(tree)
            policy = blosc2.jit_config.execution_options()
            plan = _compile_reduction_plan(
                adapter, root, jit, backend, accuracy or policy["fp_accuracy"], policy["math_backend"]
            )
            if not native_weak_scalars_eligible(
                plan, predicate.expression, predicate.operands, executing=True
            ):
                return None
            schedule = plan.specialize(
                {
                    name: (
                        _logical_dtype(value.dtype),
                        shape
                        if segments is not None and value.shape == target.shape
                        else value.shape
                        if full
                        else selections[name][1],
                    )
                    for name, value in operands.items()
                },
                tile_items=0,
            )
            if cache_key is not None:
                expr._prepared_selection = cache_key, schedule
    except blosc2.MenudetError as error:
        if error.status not in {"invalid_signature", "invalid_source", "unsupported"}:
            raise
        return None
    except NotImplementedError:
        return None
    info = schedule.info()
    if info["shape"] != shape or info["dtype"] != np.dtype("bool"):
        return None
    views = _select_owners({**operands, None: target}, selections, full)
    projection = views.pop(None)
    # Finish reading the source before opening any user-supplied output path.
    transient = {} if positions else {k: v for k, v in storage.items() if k in {"cparams", "dparams"}}
    dest = blosc2.empty((0,), dtype=dt, chunks=grid, blocks=blocks, **transient)
    matched = None
    if cacheable and not positions:
        # Keep at most one eighth of the reader budget for opportunistic cache coordinates.
        matched = np.empty(min(target.size, remaining // 64), dtype=np.int64)
    with blosc2.blosc2_ext.HandleLocks([*sources, origin, dest]):
        report = schedule._native.select(views, selections, projection, dest, positions, matched, segments)
        if not report:
            return None
        if matched is not None and dest.size <= matched.size:
            indexing.store_cached_coords(target, expr.expression, cache_tokens, None, matched[: dest.size])
        elif getitem and cacheable:
            indexing.store_cached_coords(target, expr.expression, cache_tokens, None, dest[:])
    return _finish_selection(expr, dest, report, positions, getitem, storage, target, order, indices)


def _finish_selection(expr, dest, report, positions, getitem, storage, target, order, indices):
    import blosc2

    expr._native_execution_report = {"route": "compressed-selection", "selected_items": dest.size, **report}
    if not positions:
        if getitem:
            return dest[:]
        if storage.keys() & {"urlpath", "contiguous", "mode"}:
            return dest.copy(**storage)
        return dest
    coords = dest[:]
    if order:
        ordered = blosc2.blosc2_ext._native_order_indices(target, order, False, subset=coords)
        if ordered is None:
            from .ndarray import resident_order

            ordered = coords[resident_order(target[coords], order, include_remaining=False)]
        coords = ordered
    if not getitem and not indices:
        from .ndarray import materialize_ordered_rows

        return materialize_ordered_rows(target, coords, storage)
    result = coords if indices else target[coords] if len(coords) else np.empty(0, dtype=target.dtype)
    return result if getitem else blosc2.asarray(result, **storage)


def _saturating_mean_available(dtype):
    import blosc2

    return (
        dtype in (np.dtype("float16"), np.dtype("float32"), np.dtype("float64"))
        and getattr(blosc2.blosc2_ext, "_b2nd_exec_saturating_mean_available", lambda: False)()
    )


def _complex_precision_change(source, dtype, *, scan=False):
    import blosc2

    if dtype is None or source.kind != "c":
        return False
    target = np.dtype(dtype)
    if {source, target} != {np.dtype("complex64"), np.dtype("complex128")}:
        return False
    capability = (
        "_b2nd_exec_widened_complex_scan_available"
        if scan and source.itemsize == 8
        else "_b2nd_exec_narrowed_complex_scan_available"
    )
    return getattr(blosc2.blosc2_ext, capability, lambda: False)()


def _complex_reduction_eligible(operands, source_dtype, dtype):
    if (
        source_dtype.kind != "c"
        or not source_dtype.isnative
        or (dtype is not None and np.dtype(dtype) != source_dtype)
    ):
        return False
    return all(
        type(value) is complex or _native_first_operand(value, allow_empty=True, allow_complex=True)
        for value in operands.values()
    )


def compute_native_statistics_if_eligible(  # noqa: C901 -- admission preserves public dtype and warning policies
    expr, *, operation, axis, dtype, ddof=0, keepdims, fp_accuracy, execution_kwargs, where=None, out=None
):
    """Submit a whole-domain statistical reduction to C-Blosc2."""
    import blosc2

    from .lazyexpr import _jit_from_env

    if (
        hasattr(expr, "_where_args")
        or (_NUMPY_VALUE_PROMOTION and _requires_numpy1(expr, where))
        or getattr(expr, "_eval_kwargs", None) is not None
        or (where is not None and _callback_array(where))
        or any(_callback_array(value) for value in expr.operands.values())
        or (source_dtype := expr.dtype) == np.dtype("f2")
        or (
            source_dtype.kind == "c"
            and (operation != "mean" or (dtype is not None and np.dtype(dtype).kind != "c"))
        )
        or (dtype is not None and np.dtype(dtype).kind == "c" and source_dtype.kind != "c")
        or (
            dtype is not None
            and (np.dtype(dtype).kind == "b" or (operation != "mean" and np.dtype(dtype).kind in "iu"))
        )
        or dtype == np.dtype("f2")
        or any(_needs_bound_view(value) for value in expr.operands.values())
    ):
        return compute_selected_source(
            expr,
            (),
            operation=operation,
            axis=axis,
            dtype=dtype,
            ddof=ddof,
            keepdims=keepdims,
            where=where,
            out=out,
            fp_accuracy=fp_accuracy,
            execution_kwargs=execution_kwargs,
        )
    policy = blosc2.jit_config.execution_options()
    jit, backend = _jit_from_env(
        execution_kwargs.get("jit", policy["jit"]),
        execution_kwargs.get("jit_backend", policy["jit_backend"]),
    )
    accuracy = policy["fp_accuracy"] if fp_accuracy is None else fp_accuracy
    requested = np.dtype(dtype) if dtype is not None else None
    change_precision = operation == "mean" and _complex_precision_change(source_dtype, requested)
    complex_mean = (
        operation == "mean"
        and _complex_reduction_eligible(expr.operands, source_dtype, None if change_precision else requested)
        and type(where) in (type(None), np.ndarray, blosc2.NDArray)
    )
    saturating_mean = operation == "mean" and _saturating_mean_available(source_dtype)
    integer_mean = (
        operation == "mean"
        and requested is not None
        and requested.kind in "iu"
        and requested.isnative
        and (source_dtype.kind in "biu" or saturating_mean)
    )
    if (
        type(expr) is not blosc2.LazyExpr
        or (axis is not None and type(axis) not in (int, tuple))
        or (
            where is not None
            and (
                type(where) not in (np.ndarray, blosc2.NDArray, blosc2.LazyExpr)
                or where.dtype != np.dtype("bool")
                or (
                    type(where) is blosc2.LazyExpr
                    and (
                        any(
                            hasattr(where, name) for name in ("_where_args", "_indices", "_order", "_output")
                        )
                        or getattr(where, "_eval_kwargs", None) is not None
                        or not _native_first_syntax(where.expression)
                        or not all(
                            _native_first_operand(value, allow_empty=True)
                            for value in where.operands.values()
                        )
                    )
                )
            )
        )
        or (
            requested is not None
            and not integer_mean
            and not complex_mean
            and requested not in (np.dtype("float32"), np.dtype("float64"))
        )
        or (not complex_mean and source_dtype.kind not in "biuf")
        or backend not in {None, "cc", "tcc"}
        or not isinstance(accuracy, blosc2.FPAccuracy)
        or execution_kwargs.keys() - {"jit", "jit_backend", "math_backend"}
        or any(hasattr(expr, name) for name in ("_indices", "_order", "_output"))
        or not isinstance(ddof, (int, float, np.integer, np.floating))
        or not math.isfinite(ddof)
        or not _native_first_syntax(expr.expression, complex_literals=complex_mean)
        or (
            not complex_mean
            and not all(_native_first_operand(value, allow_empty=True) for value in expr.operands.values())
        )
        or not any(type(value) in (np.ndarray, blosc2.NDArray) for value in expr.operands.values())
    ):
        return None
    shape = expr.shape
    ndim = len(shape)
    axes = tuple(range(ndim)) if axis is None else (axis,) if type(axis) is int else axis
    if any(type(a) is not int or not -ndim <= a < ndim for a in axes) or len(
        {a % ndim for a in axes}
    ) != len(axes):
        return None
    count = math.prod(shape[a] for a in axes)
    empty_masked = count == 0 and where is not None
    if count == 0:
        if where is not None and np.broadcast_shapes(shape, where.shape) != shape:
            return None
        if where is None or len(axes) == ndim:
            raise ValueError("mean of an empty array is not defined")
    degenerate = ddof >= count and operation in {"std", "var"} and not empty_masked
    if count > 2**53:
        return None
    from .resident_execution import typed_storage_inputs_eligible

    if any(
        type(value) is blosc2.NDArray for value in expr.operands.values()
    ) and not typed_storage_inputs_eligible(
        {name: value for name, value in expr.operands.items() if type(value) in (np.ndarray, blosc2.NDArray)}
    ):
        return None
    adapter = GraphAdapter(dict(expr.operands))
    tree = ast.parse(expr.expression, mode="eval")
    if any(
        isinstance(node, ast.Name)
        and node.id not in expr.operands
        and node.id not in NATIVE_ELEMENTWISE_CALLS
        for node in ast.walk(tree)
    ):
        return None
    root = adapter.visit_map(
        ast.parse(normalize_native_arithmetic(expr.expression, expr.operands), mode="eval").body,
        reduction=True,
    )
    mask = None
    if where is not None:
        if np.broadcast_shapes(shape, where.shape) != shape or (
            type(where) is blosc2.NDArray and not typed_storage_inputs_eligible({"mask": where})
        ):
            return None
        mask = _bind_statistics_mask(adapter, where)
        if mask is None:
            return None
    root = adapter.reduction(
        operation,
        root,
        {
            "axis": axis,
            "dtype": None if complex_mean and not change_precision else dtype,
            "keepdims": keepdims,
            "where": mask,
        },
    )
    adapter.nodes[root]["ddof"] = float(ddof)
    try:
        plan = _compile_reduction_plan(
            adapter,
            root,
            jit,
            backend,
            accuracy,
            execution_kwargs.get("math_backend", policy["math_backend"]),
        )
        schedule = plan.specialize(
            {name: (value.dtype, value.shape) for name, value in adapter.arrays.items()}
        )
    except NotImplementedError:
        return None
    except blosc2.MenudetError as error:
        if error.status not in {"invalid_signature", "invalid_source", "unsupported"}:
            raise
        return None
    if out is not None and type(out) not in (np.ndarray, blosc2.NDArray):
        return None
    callback_out = _has_output_callback(out)
    stage_out = callback_out or (out is not None and (empty_masked or out.dtype != schedule.info()["dtype"]))
    if out is not None and (
        out.shape != schedule.info()["shape"]
        or out.dtype.kind not in "biufc"
        or (
            type(out) is blosc2.NDArray
            and not stage_out
            and not schedule.admit_array_output(adapter.arrays, out)
        )
    ):
        return None
    if stage_out and type(out) is np.ndarray and not out.flags.writeable:
        raise ValueError("output array is read-only")
    if stage_out and type(out) is blosc2.NDArray:
        from .lazyexpr import check_reopened_output

        check_reopened_output(adapter.arrays, out)
        blosc2.blosc2_ext.check_access_mode(out.schunk.urlpath, out.schunk.mode)
    if degenerate:
        with _checked_output_scratch(schedule.info() if out is not None else None) as scratch:
            result = compute_native_graph(
                expr,
                prepared=(plan, adapter.arrays, True),
                parallel_reductions=True,
                _getitem=True,
                out=scratch,
            )
            label = (
                ("divide" if result.ndim else "scalar divide")
                if ddof == count
                else "sqrt"
                if operation == "std"
                else operation
            )
            report = expr._native_execution_report
            translate_statistical_fp_flags(report["fp_flags"] & 12, "mean")
            translate_statistical_fp_flags(report["mean_divide_flags"], label)
            if out is not None:
                out[...] = result
                return out
            return result
    if (integer_mean and (where is not None or saturating_mean)) or complex_mean:
        return _mean_with_deferred_output(
            expr,
            (plan, adapter.arrays, True),
            out,
            schedule.info(),
            saturating_mean=integer_mean and saturating_mean,
        )
    # Execution failures propagate: never replay after the native request starts.
    with _checked_output_scratch(schedule.info() if stage_out else None) as scratch:
        result = compute_native_graph(
            expr,
            prepared=(plan, adapter.arrays, True),
            parallel_reductions=True,
            _getitem=True,
            out=scratch if stage_out else out,
        )
        translate_statistical_fp_flags(
            expr._native_execution_report["fp_flags"], "divide" if empty_masked else operation
        )
        if stage_out:
            out[...] = result
            return out
        return result


@contextmanager
def _checked_output_scratch(info):
    if info is None:
        yield None
        return
    shape, dtype = info["shape"], info["dtype"]
    if math.prod(shape) * dtype.itemsize <= _CHECKED_OUTPUT_STAGING_BYTES:
        yield None
        return
    with tempfile.TemporaryFile() as staging:
        yield np.memmap(staging, mode="w+", shape=shape, dtype=dtype).view(np.ndarray)


def _mean_with_deferred_output(expr, prepared, out, info, *, saturating_mean):
    import blosc2

    # Empty groups can raise during division. Publish out after the warning handler succeeds.
    with _checked_output_scratch(info if out is not None else None) as scratch:
        try:
            result = compute_native_graph(
                expr, prepared=prepared, parallel_reductions=True, _getitem=True, out=scratch
            )
        except blosc2.MenudetError as exc:
            if str(exc) == "evaluation_error: mean of an empty array is not defined":
                raise ValueError("mean of an empty array is not defined") from None
            raise
        report = expr._native_execution_report
        _translate_complex_map_flags(report)
        divide = report.get("mean_divide_flags", -1)
        if saturating_mean:
            _translate_saturating_mean_flags(report)
        elif divide >= 0 and result.dtype.kind == "c":
            translate_statistical_fp_flags(report["scan_arithmetic_flags"], "reduce")
            scalar_divide = (
                report.get("complex_map_ops") and not result.ndim and result.dtype == np.complex128
            )
            translate_statistical_fp_flags(divide, "scalar divide" if scalar_divide else "divide")
        else:
            translate_statistical_fp_flags(report["fp_flags"], "divide")
        if out is not None:
            out[...] = result
            return out
        return result


def _translate_saturating_mean_flags(report):
    translate_statistical_fp_flags(report["scan_arithmetic_flags"], "mean")
    translate_statistical_fp_flags(report["cast_flags"], "cast")
    translate_statistical_fp_flags(report["mean_divide_flags"], "divide")


def _scan_cast_can_signal(dtype):
    # Widening can only signal invalid. Finish the checked cast before publishing out.
    errors = np.geterr()
    categories = ("invalid",) if dtype.itemsize == 8 else ("invalid", "over", "under")
    return any(errors[k] != "ignore" for k in categories)


@lru_cache(maxsize=4)
def _numpy_scan_signals(dtype, product):
    """Some WASM NumPy builds cannot observe floating-point exceptions in accumulate."""
    limit = np.finfo(dtype)
    cases = (
        ((limit.max, 2), (limit.tiny, limit.tiny), (np.inf, 0))
        if product
        else ((limit.max, limit.max), (np.inf, -np.inf))
    )
    accumulate = np.multiply.accumulate if product else np.add.accumulate
    with np.errstate(all="raise"):
        try:
            for pair in cases:
                accumulate(np.array(pair, dtype=dtype))
        except FloatingPointError:
            return True
    return False


def compute_native_scan_if_eligible(
    expr, *, operation, axis, include_initial, fp_accuracy, execution_kwargs, flatten=False
):
    """Submit the mapped domain and its prefix state as one native request."""
    import blosc2

    from .lazyexpr import _jit_from_env, check_reopened_output
    from .resident_execution import typed_storage_inputs_eligible
    from .typed_exec import TYPED_RESIDENT_DTYPES

    policy = blosc2.jit_config.execution_options()
    options = dict(execution_kwargs)
    dtype, output = options.pop("dtype", None), options.pop("out", None)
    item = options.pop("item", ())
    check_reopened_output(expr.operands, output)
    math_backend = options.pop("math_backend", policy["math_backend"])
    jit, backend = _jit_from_env(
        options.pop("jit", policy["jit"]), options.pop("jit_backend", policy["jit_backend"])
    )
    accuracy = policy["fp_accuracy"] if fp_accuracy is None else fp_accuracy
    source_dtype = expr.dtype
    shape = expr.shape
    change_precision = _complex_precision_change(source_dtype, dtype, scan=True)
    complex_scan = _complex_reduction_eligible(
        expr.operands, source_dtype, None if change_precision else dtype
    )
    parse_text = operation == "cumulative_prod" and source_dtype.kind in "SU" and dtype is not None
    if (
        type(expr) is not blosc2.LazyExpr
        or (not parse_text and source_dtype.kind not in "biufc")
        or not (0 if flatten else 1) <= len(shape) <= 16
        or options
        or backend not in {None, "cc", "tcc"}
        or not isinstance(accuracy, blosc2.FPAccuracy)
        or any(hasattr(expr, name) for name in ("_indices", "_order", "_output"))
        or not _native_first_syntax(expr.expression, complex_literals=source_dtype.kind == "c")
        or (
            not parse_text
            and source_dtype.kind != "c"
            and not all(
                _needs_bound_view(v) or _native_first_operand(v, allow_empty=True, allow_complex=True)
                for v in expr.operands.values()
            )
        )
    ):
        return None
    full = expr._is_full_slice(item)
    geometry = None if full else _selected_source_geometry(shape, item)
    if not full and geometry is None:
        return None
    ndim = len(shape if full else geometry[1])
    if axis is None and ndim != 1 and not flatten:
        return None
    try:
        axis = None if axis is None and flatten else 0 if axis is None else operator.index(axis)
    except TypeError:
        return None
    if axis is not None and not -ndim <= axis < ndim:
        raise np.exceptions.AxisError(axis, ndim)
    if (
        parse_text
        or hasattr(expr, "_where_args")
        or not full
        or (_NUMPY_VALUE_PROMOTION and _requires_numpy1(expr))
        or any(_callback_array(v) for v in expr.operands.values())
        or source_dtype == np.dtype("f2")
        or getattr(expr, "_eval_kwargs", None) is not None
        or (dtype is not None and (np.dtype(dtype).kind == "c") != (source_dtype.kind == "c"))
        or dtype == np.dtype("f2")
        or any(_needs_bound_view(v) for v in expr.operands.values())
    ):
        return compute_selected_source(
            expr,
            item,
            operation=operation,
            axis=axis,
            include_initial=include_initial,
            dtype=dtype,
            out=output,
            fp_accuracy=accuracy,
            execution_kwargs={"jit": jit, "jit_backend": backend, "math_backend": math_backend},
        )
    if (
        dtype is not None
        and not complex_scan
        and (np.dtype(dtype).name not in TYPED_RESIDENT_DTYPES or not np.dtype(dtype).isnative)
    ):
        return None
    if (
        dtype is None
        and np.dtype(np.intp).itemsize == 4
        and source_dtype.kind in "biu"
        and source_dtype.itemsize < 8
    ):
        dtype = "uint32" if source_dtype.kind == "u" else "int32"
    if not typed_storage_inputs_eligible(
        {name: value for name, value in expr.operands.items() if type(value) in (np.ndarray, blosc2.NDArray)}
    ):
        return None
    adapter = GraphAdapter(expr.operands)
    tree = ast.parse(normalize_native_arithmetic(expr.expression, expr.operands), mode="eval")
    try:
        root = adapter.visit_map(tree.body, reduction=True)
        root = adapter.add(
            operation,
            args=[root],
            axes=None if axis is None else [axis],
            keepdims=False,
            initial=None,
            where=None,
            dtype="auto"
            if dtype is None or (complex_scan and not change_precision)
            else np.dtype(dtype).name,
            include_initial=bool(include_initial),
        )
        plan = _compile_reduction_plan(adapter, root, jit, backend, accuracy, math_backend)
        if not complex_scan and not native_weak_scalars_eligible(
            plan, expr.expression, expr.operands, executing=True
        ):
            return None
        schedule = plan.specialize(
            {name: (value.dtype, value.shape) for name, value in adapter.arrays.items()}, 0
        )
    except NotImplementedError:
        return None
    except blosc2.MenudetError as error:
        if error.status not in {"invalid_signature", "invalid_source", "unsupported"}:
            raise
        return None
    return _execute_native_scan(expr, plan, adapter.arrays, schedule, output, change_precision)


def _has_output_callback(output):
    import blosc2

    return type(output) is blosc2.NDArray and (output.schunk._has_prefilter or output.schunk._has_postfilter)


def _execute_native_scan(expr, plan, inputs, schedule, output, change_precision):
    import blosc2

    if output is not None and type(output) not in (np.ndarray, blosc2.NDArray):
        return None
    callback_output = _has_output_callback(output)
    if callback_output:
        blosc2.blosc2_ext.check_access_mode(output.schunk.urlpath, output.schunk.mode)
    deferred_output = callback_output or (
        output is not None
        and (
            output.dtype != schedule.info()["dtype"]
            or (expr.dtype.kind == "c" and not plan.info()["identity"])
        )
    )
    if output is not None and (
        output.shape != schedule.info()["shape"]
        or output.dtype.kind not in "biufc"
        or (type(output) is np.ndarray and not output.flags.writeable)
        or (
            type(output) is blosc2.NDArray
            and not deferred_output
            and not schedule.admit_array_output(inputs, output)
        )
    ):
        return None
    checked_out = (
        output if change_precision and output is not None and _scan_cast_can_signal(expr.dtype) else None
    )
    shape = schedule.info()["shape"]
    dtype = schedule.info()["dtype"]
    nbytes = math.prod(shape) * dtype.itemsize
    if output is None and nbytes > 4 * blosc2.MAX_FAST_PATH_SIZE:
        source = next((v for v in inputs.values() if type(v) is blosc2.NDArray and v.shape == shape), None)
        output = blosc2.uninit(shape, dtype=dtype, chunks=source.chunks if source is not None else None)
    expr.__dict__.pop("_native_execution_report", None)
    with _checked_output_scratch(
        schedule.info() if deferred_output or checked_out is not None else None
    ) as scratch:
        result = compute_native_graph(
            expr,
            prepared=(plan, inputs, True),
            parallel_reductions=True,
            _getitem=True,
            out=scratch if deferred_output or checked_out is not None else output,
            checked_scan_out=None if deferred_output else checked_out,
            scan_fp_operation="accumulate" if callback_output else None,
        )
        if deferred_output:
            output[...] = result
            expr._native_execution_report["output_copy_bytes"] = result.nbytes
            return output
        return result


def _translate_complex_map_flags(report):
    for stage in report.get("stage_reports", ()):
        _translate_complex_map_flags(stage)
    ops = report.get("complex_map_ops", 0)
    flags = report.get("complex_map_flags", 0)
    labels = (
        None,
        "add",
        "subtract",
        "multiply",
        "negative",
        "positive",
        "conjugate",
        "divide",
        "exp",
        "complex expression",
    )
    while flags:
        translate_statistical_fp_flags(flags & 15, labels[ops & 15])
        flags >>= 4
        ops >>= 4


def translate_statistical_fp_flags(flags, operation):
    numpy_flags = ((flags & 1) << 3) | ((flags & 14) >> 1)
    for bit, category, reason in (
        (2, "divide", "divide by zero"),
        (4, "over", "overflow"),
        (8, "under", "underflow"),
        (1, "invalid", "invalid value"),
    ):
        if not flags & bit:
            continue
        policy = np.geterr()[category]
        message = f"{reason} encountered in {operation}"
        if policy == "warn":
            warnings.warn(message, RuntimeWarning, stacklevel=3)
        elif policy == "raise":
            raise FloatingPointError(message)
        elif policy in {"call", "log"}:
            handler = np.geterrcall()
            if handler is None:
                raise NameError(f"{policy} specified for floating error but no handler found")
            if policy == "call":
                handler(reason, numpy_flags)
            else:
                handler.write(f"Warning: {message}\n")
        elif policy == "print":
            print(f"Warning: {message}", file=sys.stderr)


@lru_cache(maxsize=128)
def compile_plan(
    graph, jit=False, configuration=(), *, input_dtypes=None, optimization="moderate", preferred_math=None
):
    """Reusable native plans; cache identity includes explicit captures and policy."""
    import blosc2

    if preferred_math is not None:
        with blosc2.compute_options(math_backend=preferred_math):
            return _compile_plan(graph, jit, input_dtypes, optimization)
    return _compile_plan(graph, jit, input_dtypes, optimization)


def _compile_plan(graph, jit, input_dtypes, optimization):
    from .graph_plan import NativeGraph

    if input_dtypes is None:
        plan = NativeGraph(graph, jit=jit)
        plan._frontend = "declarative-json"
    elif optimization == "aggressive":
        # Transport syntax and dtype metadata only. Native typed lowering owns
        # integer-power qualification; no Python algebraic rewrite is performed.
        adapter = GraphAdapter({name: np.empty((), dtype=dtype) for name, dtype in input_dtypes})
        root = adapter.visit(expression_syntax(graph)[0].body)
        plan = NativeGraph(_graph_document(adapter, root, optimization), jit=jit)
        plan._frontend = "declarative-json"
    else:
        plan = NativeGraph.from_expression(graph, dict(input_dtypes), jit=jit)
        plan._frontend = "native-expression"
    return plan


@lru_cache(maxsize=2)
def _expression_math_available(backend):
    """Probe the graph runtime once per backend, without doing any numerical work."""
    import blosc2

    from .graph_plan import NativeGraph

    try:
        with blosc2.compute_options(math_backend=backend):
            plan = NativeGraph.from_expression("sin(x)", {"x": "float64"}, jit=False)
    except (NotImplementedError, blosc2.MenudetError):
        return False
    return json.loads(plan.map_json())["semantics"].get("math") == backend


def preferred_expression_math(fp_accuracy, *, automatic=False):
    """Resolve the automatic MEDIUM policy for ordinary typed expressions."""
    import blosc2

    if (
        fp_accuracy != blosc2.FPAccuracy.MEDIUM
        or blosc2.IS_WASM
        or (
            not automatic
            and (
                blosc2.jit_config.execution_options()["math_backend"] is not None
                or os.environ.get("ME_SIMD_MATH_BACKEND") not in (None, "", "auto")
            )
        )
    ):
        return None
    if sys.platform == "darwin":
        candidates = ("accelerate", "sleef")
    elif sys.platform.startswith(("linux", "win")):
        candidates = ("sleef",)
    else:
        return None
    return next((backend for backend in candidates if _expression_math_available(backend)), None)


def _platform_where_arms(args, operands=None):
    # With two Python integers NumPy picks the platform integer, even on WASM.
    if len(args) != 3 or np.dtype(np.intp).itemsize == 8:
        return None
    try:
        values = [
            operands[a.id] if operands and isinstance(a, ast.Name) else ast.literal_eval(a) for a in args[1:]
        ]
    except ValueError:
        return None
    return values if all(type(v) is int and -(2**31) <= v < 2**31 for v in values) else None


@lru_cache(maxsize=128)
def _native_text_expression(expression):
    """Prove a shared grammar subset before choosing native text ingestion.

    This checks syntax only; native preparation owns graph construction and
    numerical semantics. Method syntax, captures and dtype normalization retain
    the declarative adapter until their frontend parity is qualified.
    """
    from .utils import MINIEXPR_FUNCTION_ALIASES

    if not _native_first_syntax(expression):
        return None
    tree, nodes = expression_syntax(expression)
    for node in nodes:
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and (
                node.func.id == "copy"
                or (node.func.id == "where" and _platform_where_arms(node.args))
                or node.func.id in MINIEXPR_FUNCTION_ALIASES
                or node.func.id in SCAN_OPERATIONS | SCAN_ALIASES.keys()
            )
        ):
            # The declarative adapter elides copy and normalizes NumPy spellings.
            return None
        if isinstance(node, ast.Attribute) or (isinstance(node, ast.keyword) and node.arg == "dtype"):
            return None
        if isinstance(node, ast.Name) and (
            not node.id.isascii() or len(node.id) >= 80 or node.id in {"true", "false", "null"}
        ):
            return None
    # Normalize Python numeric spelling (hex, underscores) without constructing
    # graph nodes. The accepted operators share the native parser's precedence.
    reduction = (
        isinstance(tree.body, ast.Call)
        and isinstance(tree.body.func, ast.Name)
        and tree.body.func.id in REDUCERS
    )
    return ast.unparse(tree), reduction


def _graph_configuration(jit):
    import blosc2

    options = blosc2.jit_config.execution_options()
    policy = tuple((name, options[name]) for name in ("math_backend", "fp_accuracy", "jit_backend"))
    if jit is False:
        return policy + tuple(
            (key, os.environ.get(key)) for key in ("ME_SIMD_MATH_BACKEND", "ME_DSL_FP_MODE")
        )
    return policy + blosc2.jit_config.compiler_options_key(options)


def evaluate_graph_sources(plan, inputs, *, tile_items=65536, raise_mask=0, out=None):
    """Single-region native graph reader bindings; metadata validation precedes IO."""
    import blosc2

    from .storage_readers import ReaderState, StorageReader

    if plan.info()["stages"] != 1:
        raise ValueError("Storage readers require a single-region graph")
    if any(type(value) not in (np.ndarray, blosc2.NDArray) for value in inputs.values()):
        raise TypeError("Graph storage readers require NumPy or Blosc2 arrays")
    schedule = plan.specialize(
        {name: (value.dtype, value.shape) for name, value in inputs.items()}, tile_items
    )
    domain = schedule.info()["map_shape"]
    readers = {
        name: ReaderState(StorageReader(value, domain))
        for name, value in inputs.items()
        if type(value) is blosc2.NDArray
    }
    result, report = schedule.execute_sources(inputs, readers, raise_mask, out=out)
    report.update(route="graph-bounded-readers", tile_items=tile_items)
    return result, report


@lru_cache(maxsize=128)
def configured_map_kernel(plan, jit, configuration, environment):
    """Compile a graph map with task-local options; retain native graph safety.

    Configuration/environment are cache identity, never operand/result values.
    Preserve the graph artifact's NumPy profile, source and weak captures.
    """
    import blosc2

    from .menudet_kernel import MenudetKernel

    options = dict(configuration)
    artifact = plan.map_json()
    # MEDIUM is resolved during ordinary graph preparation; HIGH uses the
    # same artifact specialization policy as decorated Menudet.
    if options["fp_accuracy"] != blosc2.FPAccuracy.HIGH:
        options["fp_accuracy"] = None
    with blosc2.compute_options(**options):
        kernel = MenudetKernel.from_json(artifact, jit=jit)
    kernel.graph_partitionable = plan.partitionable
    return kernel


def _graph_manifest_to_recipe(manifest):
    input_types = {item["name"]: item["dtype"] for item in manifest["inputs"]}
    recipe = {
        "version": 1,
        "language_version": manifest["language"]["version"],
        "source": manifest["source"],
        "entry_point": manifest["entry_point"],
        "inputs": list(input_types),
        "input_constraints": {name: {"dtype": dtype} for name, dtype in input_types.items()},
        "constants": manifest["constants"],
        "output": {k: v for k, v in manifest["output"].items() if k != "contract"},
        "cardinality": manifest["output"]["contract"],
        "ndim": manifest["context"]["ndim"],
        "casting": manifest["semantics"]["casting"],
        "metadata": manifest.get("metadata", {}),
        "semantics": {
            k: manifest["semantics"][k] for k in ("integer_powers",) if k in manifest["semantics"]
        },
    }
    return recipe, input_types


def _kernel_from_graph_artifact(
    plan, artifact, manifest, specialize_captures, captures, capture_proof, use_jit
):
    from .menudet_kernel import MenudetError, MenudetKernel

    if specialize_captures and captures:
        tree = ast.fix_missing_locations(capture_proof().visit(ast.parse(manifest["source"])))
        manifest["source"] = ast.unparse(tree) + "\n"
        manifest["constants"] = []
    recipe, input_types = _graph_manifest_to_recipe(manifest)
    try:
        kernel = MenudetKernel.from_recipe(recipe, input_types, jit=use_jit, _retain_recipe=False)
    except MenudetError as error:
        if not (specialize_captures and captures) or error.status not in {
            "invalid_source",
            "invalid_signature",
        }:
            raise
        specialize_captures = False
        raw = json.loads(artifact)
        recipe["source"] = raw["source"]
        recipe["constants"] = raw["constants"]
        kernel = MenudetKernel.from_recipe(recipe, input_types, jit=use_jit, _retain_recipe=False)
    kernel._artifact = kernel._expression_artifact = artifact.encode("utf-8")
    if not specialize_captures:
        kernel._info["source"] = ast.unparse(capture_proof().visit(ast.parse(kernel.source)))
    kernel.graph_partitionable = bool(plan.info().get("partitionable", False))
    return kernel


def _extract_weak_map_captures(manifest):
    captures = {}
    specialize_captures = True
    for constant in manifest.get("constants", []):
        if constant["category"] != "weak":
            return None, False
        if constant["encoding"] == "decimal" and constant["dtype"] == "int64":
            value = int(constant["value"])
        elif constant["encoding"] == "boolean" and constant["dtype"] == "bool":
            value = constant["value"]
        elif constant["encoding"] == "ieee754-hex" and constant["dtype"] == "float64":
            value = struct.unpack(">d", bytes.fromhex(constant["value"]))[0]
            specialize_captures = False
        else:
            return None, False
        captures[constant["name"]] = value
    return captures, specialize_captures


_RESIDENT_JIT_UNSET = object()


@lru_cache(maxsize=128)
def resident_map_kernel(plan, *, jit=_RESIDENT_JIT_UNSET, configuration=None):
    from .menudet_kernel import MenudetKernel, menudet_execution_snapshot

    del configuration  # The cache key includes environment-sensitive JIT settings.
    artifact = plan.map_json()
    manifest = json.loads(artifact)
    captures, specialize_captures = _extract_weak_map_captures(manifest)
    if captures is None:
        return None

    class CaptureProof(ast.NodeTransformer):
        def visit_Name(self, node):
            return ast.copy_location(ast.Constant(captures[node.id]), node) if node.id in captures else node

        def visit_FunctionDef(self, node):
            node = self.generic_visit(node)
            node.args.args = [arg for arg in node.args.args if arg.arg not in captures]
            return node

    handle = plan._handle.resident_artifact() if jit is _RESIDENT_JIT_UNSET else None
    if handle is None:
        return _kernel_from_graph_artifact(
            plan,
            artifact,
            manifest,
            specialize_captures,
            captures,
            CaptureProof,
            plan.has_jit if jit is _RESIDENT_JIT_UNSET else jit,
        )
    # A borrowed map owns its native policy. The manifest supplies display metadata.
    kernel = MenudetKernel.__new__(MenudetKernel)
    kernel._handle = kernel._expression_handle = handle
    kernel._artifact = kernel._expression_artifact = artifact.encode("utf-8")
    kernel._info = handle.info()
    kernel._info.update(handle.descriptor_info())
    kernel._execution_info = menudet_execution_snapshot(
        kernel._info, {}, plan._execution_options, plan._execution_environment
    )
    kernel.graph_partitionable = bool(plan.info().get("partitionable", False))
    return kernel


def scalar_descriptor(value):
    """Lossless transport only: numerical construction/inference is native."""
    category = "typed_scalar" if isinstance(value, np.generic) else "weak"
    if type(value) is bool or isinstance(value, np.bool_):
        dtype, encoding, payload = "bool", "boolean", bool(value)
    elif type(value) is int or isinstance(value, np.integer):
        dtype = value.dtype.name if category == "typed_scalar" else "int64"
        encoding, payload = "decimal", str(value)
    elif type(value) is float or isinstance(value, np.floating):
        dtype = value.dtype.name if category == "typed_scalar" else "float64"
        encoding = "ieee754-hex"
        payload = (
            (value.tobytes()[::-1] if sys.byteorder == "little" else value.tobytes()).hex()
            if category == "typed_scalar"
            else struct.pack(">d", value).hex()
        )
    else:
        raise ValueError("Native captures require real numeric scalars")
    return {"dtype": dtype, "category": category, "encoding": encoding, "value": payload}


def _graph_document(adapter, root, optimization="moderate"):
    document = {
        "format": "menudet-graph-1",
        "semantics": "menudet-numpy-0.1",
        "requires": ["numeric", "staged"]
        if any(node["op"] in GRAPH_REDUCERS and node["id"] != root for node in adapter.nodes)
        else ["numeric"],
        "nodes": adapter.nodes,
        "root": root,
        "output": {"dtype": "auto", "casting": "unsafe"},
    }
    if optimization == "aggressive":
        document["optimization"] = "aggressive"
    return document


def _needs_precision_binding(operands, nodes):
    return any(
        isinstance(v, complex)
        or (type(v) is float and abs(v) > FLOAT32_MAX)
        or (
            (dt := getattr(v, "dtype", None)) is not None
            and (dt.kind == "c" or dt.type is np.float16 or dt.itemsize == 1)
        )
        for v in operands.values()
    ) or any(
        (
            isinstance(node, ast.Constant)
            and (
                type(node.value) is complex or (type(node.value) is float and abs(node.value) > FLOAT32_MAX)
            )
        )
        or (isinstance(node, ast.Call) and getattr(node.func, "id", None) == "complex")
        for node in nodes
    )


class GraphAdapter:
    """Python syntax -> declarative nodes; no type/shape/reduction planning."""

    def __init__(self, operands, *, input_dtypes=None):
        self.operands, self.arrays, self.nodes, self.bindings = operands, {}, [], {}
        self.complex_cast = None
        # Metadata-only restricted-expression preparation must not fabricate
        # placeholder arrays or read operand values to enter the shared lowerer.
        for name, dtype in (input_dtypes or {}).items():
            self.arrays[name] = np.dtype(dtype)
            self.bindings[name] = self.add("input", name=name, dtype=np.dtype(dtype).name)

    @classmethod
    def from_sources(cls, operands):
        converted = {k: v for k, v in operands.items() if _needs_bound_view(v)}
        adapter = cls(operands, input_dtypes={k: _logical_dtype(v.dtype) for k, v in converted.items()})
        adapter.arrays.update(converted)
        return adapter

    def add(self, op, **payload):
        index = len(self.nodes)
        self.nodes.append({"id": index, "op": op, **payload})
        return index

    def _cast(self, node):
        target = parse_expression(ast.unparse(node)).infer_dtype(self.operands)
        if target is None or not _numeric_source(target):
            raise ValueError("Unsupported native cast")
        source = parse_expression(ast.unparse(node.func.value)).infer_dtype(self.operands)
        value = self.visit_map(node.func.value, reduction=True)
        if source is not None and source.kind == "c" and target.kind not in "cb":
            self.complex_cast = source, target
            value = self.add("function", name="real", args=[value])
        converted = self.add("cast", args=[value], dtype=_logical_dtype(target).name)
        if target.type is np.float16:
            return self.add("function", name="round16", args=[converted])
        return converted

    def reduction(self, name, value, options):
        scan = name in SCAN_OPERATIONS | SCAN_ALIASES.keys()
        allowed = (
            {"axis", "dtype", "include_initial"}
            if scan
            else {"axis", "keepdims", "dtype", "initial", "where"}
        )
        unknown = options.keys() - allowed
        if unknown:
            raise ValueError(f"Unsupported native reduction keywords: {unknown}")
        axis = options.get("axis")
        axes = None if axis is None else list(axis) if isinstance(axis, (list, tuple)) else [axis]
        initial = options.get("initial")
        if type(initial) is float and not math.isfinite(initial):
            # An initial value is converted to the accumulator type and never promotes the map.
            initial = np.float64(initial)
        return self.add(
            SCAN_ALIASES.get(name, name),
            args=[value],
            axes=axes,
            keepdims=options.get("keepdims", False),
            dtype="auto" if options.get("dtype") is None else np.dtype(options["dtype"]).name,
            initial=None if initial is None else scalar_descriptor(initial),
            where=options.get("where"),
            **({"include_initial": options.get("include_initial", False)} if scan else {}),
        )

    def visit_map(self, node, *, reduction=False):
        if isinstance(node, ast.Name):
            return self.visit(node)
        if _needs_precision_binding(self.operands, ast.walk(node)):
            self.operands = self.operands.copy()
            node = bind_map_precision(node, self.operands, reduction=reduction)
        return self.visit(node)

    def visit(self, node):  # noqa: C901 -- syntax dispatch, not semantic planning
        import blosc2

        if isinstance(node, ast.Name):
            if node.id in self.bindings:
                return self.bindings[node.id]
            value = self.operands[node.id]
            if isinstance(value, (complex, np.complexfloating)):
                value = np.asarray(value)
            if type(value) in {np.ndarray, blosc2.NDArray} or _reader_operand(value):
                self.arrays[node.id] = value
                result = self.add("input", name=node.id, dtype=np.dtype(value.dtype).name)
            else:
                result = self.add("constant", **scalar_descriptor(value))
            self.bindings[node.id] = result
            return result
        if isinstance(node, ast.Constant) and type(node.value) is complex:
            name = f"complex_scalar_{len(self.nodes)}"
            while name in self.operands:
                name += "_"
            dtype = np.result_type(
                *(v.dtype for v in self.operands.values() if hasattr(v, "dtype")), node.value
            )
            self.arrays[name] = np.asarray(node.value, dtype=dtype)
            return self.add("input", name=name, dtype=dtype.name)
        if isinstance(node, ast.Constant):
            return self.add("constant", **scalar_descriptor(node.value))
        if isinstance(node, ast.UnaryOp):
            if (
                isinstance(node.operand, ast.Constant)
                and type(node.operand.value) in {int, float}
                and isinstance(node.op, (ast.USub, ast.UAdd))
            ):
                value = node.operand.value
                return self.add(
                    "constant", **scalar_descriptor(-value if isinstance(node.op, ast.USub) else value)
                )
            if isinstance(node.op, ast.UAdd):
                return self.visit(node.operand)
            op = {ast.USub: "neg", ast.Invert: "invert", ast.Not: "not"}[type(node.op)]
            return self.add(op, args=[self.visit(node.operand)])
        if isinstance(node, ast.BinOp):
            op = {
                ast.Add: "add",
                ast.Sub: "sub",
                ast.Mult: "mul",
                ast.Div: "div",
                ast.FloorDiv: "floordiv",
                ast.Mod: "mod",
                ast.Pow: "pow",
                ast.BitAnd: "bitand",
                ast.BitOr: "bitor",
                ast.BitXor: "bitxor",
                ast.LShift: "lshift",
                ast.RShift: "rshift",
            }[type(node.op)]
            return self.add(op, args=[self.visit(node.left), self.visit(node.right)])
        if isinstance(node, ast.Compare):
            if len(node.ops) != 1:
                raise ValueError("Native chained comparisons require explicit Boolean operators")
            op = {ast.Eq: "eq", ast.NotEq: "ne", ast.Lt: "lt", ast.LtE: "le", ast.Gt: "gt", ast.GtE: "ge"}[
                type(node.ops[0])
            ]
            return self.add(op, args=[self.visit(node.left), self.visit(node.comparators[0])])
        if isinstance(node, ast.BoolOp):
            result = self.visit(node.values[0])
            for value in node.values[1:]:
                result = self.add(
                    "and" if isinstance(node.op, ast.And) else "or", args=[result, self.visit(value)]
                )
            return result
        if isinstance(node, ast.IfExp):
            return self.add(
                "select", args=[self.visit(node.test), self.visit(node.body), self.visit(node.orelse)]
            )
        if isinstance(node, ast.Call):
            from .utils import MINIEXPR_FUNCTION_ALIASES

            method = False
            if isinstance(node.func, ast.Name):
                name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                name = node.func.attr
                method = not (
                    isinstance(node.func.value, ast.Name) and node.func.value.id in {"np", "numpy", "blosc2"}
                )
                if method and name == "astype":
                    return self._cast(node)
                if method and name not in GRAPH_REDUCERS:
                    raise ValueError("Native graphs do not support arbitrary attributes or methods")
            else:
                raise ValueError("Unsupported native callable syntax")
            name = MINIEXPR_FUNCTION_ALIASES.get(name, name)
            if name in GRAPH_REDUCERS:
                if (method and node.args) or (not method and len(node.args) != 1):
                    bound = parse_expression(ast.unparse(node)).bind_root_reduction(self.operands)
                    if bound and bound[0]:
                        return self.visit(ast.parse(bound[0], mode="eval").body)
                    raise ValueError("Native reductions require one expression and keyword options")
                value = self.visit(node.func.value if method else node.args[0])
                options = {}
                for keyword in node.keywords:
                    if keyword.arg in options:
                        raise ValueError("Duplicate native reduction keyword")
                    if keyword.arg == "where":
                        options[keyword.arg] = self.visit(keyword.value)
                    elif keyword.arg == "dtype" and isinstance(keyword.value, ast.Name):
                        options[keyword.arg] = keyword.value.id
                    elif (
                        keyword.arg == "dtype"
                        and isinstance(keyword.value, ast.Attribute)
                        and isinstance(keyword.value.value, ast.Name)
                        and keyword.value.value.id in {"np", "numpy"}
                    ):
                        options[keyword.arg] = keyword.value.attr
                    else:
                        options[keyword.arg] = ast.literal_eval(keyword.value)
                if options.get("out") is None:
                    options.pop("out", None)
                ddof = options.pop("ddof", 0.0) if name in {"std", "var"} else 0.0
                root = self.reduction(name, value, options)
                if options.get("dtype") is not None and any(
                    getattr(getattr(v, "dtype", None), "kind", None) == "c" for v in self.operands.values()
                ):
                    receiver = node.func.value if method else node.args[0]
                    source = parse_expression(ast.unparse(receiver)).infer_dtype(self.operands)
                    if source is not None and source.kind == "c":
                        self.complex_cast = source, np.dtype(options["dtype"])
                if ddof != 0:
                    self.nodes[root]["ddof"] = float(ddof)
                return root
            if node.keywords:
                raise ValueError("Native elementwise functions do not accept keywords")
            if name == "where" and (arms := _platform_where_arms(node.args, self.operands)):
                args = [self.visit(node.args[0])]
                args.extend(self.add("constant", **scalar_descriptor(np.intp(v))) for v in arms)
                return self.add("select", args=args)
            args = [self.visit(arg) for arg in node.args]
            if name in ("copy", "positive"):
                if len(args) != 1:
                    raise ValueError(f"Native {name} requires exactly one value")
                return args[0]
            if name == "where":
                return self.add("select", args=args)
            if name == "negative":
                return self.add("neg", args=args)
            if name == "clip" and len(args) == 3:
                lower = self.add("function", name="maximum", args=args[:2])
                return self.add("function", name="minimum", args=[lower, args[2]])
            if name == "pow" and len(args) == 2:
                return self.add("pow", args=args)
            if name in _NATIVE_CASTS:
                return self.add("cast", args=args, dtype=name)
            return self.add("function", args=args, name=name)
        raise ValueError(f"Unsupported native syntax: {type(node).__name__}")


def normalize_native_arithmetic(expression, operands):
    """Capture public arithmetic dtype conventions as explicit native casts."""
    import blosc2

    if "**" not in expression and "/" not in expression and "logaddexp" not in expression:
        return expression
    metadata = {
        name: np.empty((0,) * len(value.shape), dtype=value.dtype.newbyteorder("="))
        if type(value) in (np.ndarray, blosc2.NDArray) or _reader_operand(value)
        else value
        for name, value in operands.items()
    }

    class ArithmeticDtypes(ast.NodeTransformer):
        def visit_Call(self, node):
            node = self.generic_visit(node)
            if getattr(node.func, "id", None) == "logaddexp" and len(node.args) == 2:
                # The public helper returns float32 for integer promotion, including 64-bit inputs.
                args = [
                    metadata[value.id]
                    if isinstance(value, ast.Name)
                    else value.value
                    if isinstance(value, ast.Constant)
                    else parse_expression(ast.unparse(value)).infer_dtype(metadata)
                    for value in node.args
                ]
                dtype = np.result_type(*args) if all(value is not None for value in args) else None
                if dtype is not None and dtype.kind in "iu":
                    if dtype.itemsize == 1:
                        node.args[0] = ast.Call(
                            func=ast.Name("float32", ast.Load()), args=[node.args[0]], keywords=[]
                        )
                        return node
                    return ast.Call(func=ast.Name(id="float32", ctx=ast.Load()), args=[node], keywords=[])
            return node

        def visit_BinOp(self, node):
            node = self.generic_visit(node)
            if isinstance(node.op, ast.Div) and all(
                parse_expression(ast.unparse(value)).infer_dtype(metadata) == np.dtype("int32")
                for value in (node.left, node.right)
            ):
                return ast.Call(func=ast.Name(id="float32", ctx=ast.Load()), args=[node], keywords=[])
            if isinstance(node.op, ast.Pow):
                scalar = operands.get(node.right.id) if isinstance(node.right, ast.Name) else None
                if isinstance(node.right, ast.Constant):
                    scalar = node.right.value
                if type(scalar) is int and parse_expression(ast.unparse(node.left)).infer_dtype(
                    metadata
                ) == np.dtype("bool"):
                    dtype = (np.empty(0, dtype="bool") ** scalar).dtype
                    node.left = ast.Call(
                        func=ast.Name(id=dtype.name, ctx=ast.Load()), args=[node.left], keywords=[]
                    )
            return node

    return ast.unparse(
        ast.fix_missing_locations(ArithmeticDtypes().visit(ast.parse(expression, mode="eval")))
    )


def lower_native_graph(  # noqa: C901 -- declarative capture and metadata-only frontend selection
    expr, *, jit=False, reduction_options=None, root_options=None, allow_output=False, fp_accuracy=None
):
    import blosc2

    if type(expr) is not blosc2.LazyExpr:
        raise TypeError("Native graph lowering requires a LazyExpr")
    if any(hasattr(expr, name) for name in ("_where_args", "_indices", "_order")) or (
        not allow_output and hasattr(expr, "_output")
    ):
        raise ValueError("Table filtering, ordering and output aliases are not native-graph eligible")
    if not reduction_options and not root_options:
        prepared = getattr(expr, "_prepared_native", getattr(expr, "_metadata_native", None))
        if prepared is not None and prepared[0] == _native_plan_cache_key(expr, jit, {"_getitem": True}):
            plan, names, reduction = prepared[1]
            return plan, {name: expr.operands[name] for name in names}, reduction
    graph = parse_expression(expr.expression)
    operands = dict(expr.operands)
    validate_operands(operands)
    if graph.names - operands.keys():
        raise ValueError("Native graph contains unbound names")
    root_name = graph.root[1].split(".")[-1] if graph.root[0] in {"call", "method"} else None
    if root_name in SCAN_OPERATIONS:
        graph.infer_shape(operands)
    configuration = _graph_configuration(jit)
    if fp_accuracy is None:
        fp_accuracy = blosc2.jit_config.execution_options()["fp_accuracy"]
    preferred_math = preferred_expression_math(fp_accuracy)
    optimization = getattr(expr, "_optimization", "moderate")
    if ("**" in graph.text or "pow" in graph.text) and (reduction_options or root_name in REDUCERS):
        if preferred_math == "accelerate":
            preferred_math = "system"
        # Some compilers speculate a reciprocal in the integer-power interpreter.
        if root_name in SCAN_OPERATIONS or root_name in SCAN_ALIASES:
            optimization = "moderate"
    normalized_text = normalize_native_arithmetic(graph.text, operands)
    platform_reducer = np.dtype(np.intp).itemsize == 4 and getattr(expr, "_dtype", None) is not None
    text = (
        _native_text_expression(normalized_text)
        if not reduction_options and not root_options and optimization != "aggressive"
        else None
    )
    if platform_reducer and text is not None and text[1]:
        text = None
    arrays = {name: operands[name] for name in sorted(graph.names)}
    if (
        text is not None
        and arrays
        and all(type(value) in (np.ndarray, blosc2.NDArray) for value in arrays.values())
    ):
        source, reduction = text
        signature = tuple((name, value.dtype.name) for name, value in arrays.items())
        plan = compile_plan(
            source, jit, configuration, input_dtypes=signature, preferred_math=preferred_math
        )
        return plan, arrays, reduction
    adapter = GraphAdapter(operands)
    root = adapter.visit(ast.parse(normalized_text, mode="eval").body)
    if reduction_options:
        options = dict(reduction_options)
        root = adapter.reduction(options.pop("reduction"), root, options)
    elif (
        platform_reducer
        and adapter.nodes[root]["op"] in {"sum", "prod"} | SCAN_OPERATIONS
        and adapter.nodes[root]["dtype"] == "auto"
    ):
        adapter.nodes[root]["dtype"] = np.dtype(expr.dtype).name
    if root_options:
        if adapter.nodes[root]["op"] not in REDUCERS:
            raise ValueError("Root reduction options require a reduction graph")
        if "initial" in root_options:
            adapter.nodes[root]["initial"] = scalar_descriptor(root_options["initial"])
    document = _graph_document(adapter, root, optimization)
    plan = compile_plan(
        json.dumps(document, sort_keys=True, separators=(",", ":")),
        jit,
        configuration,
        preferred_math=preferred_math,
    )
    return plan, adapter.arrays, adapter.nodes[root]["op"] in GRAPH_REDUCERS


def compute_native_graph(  # noqa: C901 -- metadata-only selection and options preflight
    expr,
    item=(),
    *,
    tile_items=1024,
    jit=False,
    prepared=None,
    parallel_reductions=False,
    checked_scan_out=None,
    scan_fp_operation=None,
    **kwargs,
):
    import blosc2

    # Preflight before input reads or any destination creation.
    explicit = kwargs.pop("_reduce_args", None)
    reduction_options = None
    root_options = None
    if explicit:
        if explicit["op_str"] not in REDUCERS:
            raise ValueError("Unsupported nested/native reduction")
        reduction_options = {
            "reduction": explicit["op_str"],
            "axis": explicit.get("axis"),
            "keepdims": explicit.get("keepdims", False),
            "dtype": explicit.get("dtype"),
        }
    if "initial" in kwargs:
        if reduction_options is None:
            root_options = {"initial": kwargs.pop("initial")}
        else:
            reduction_options["initial"] = kwargs.pop("initial")
    plan, inputs, reduction = (
        prepared
        if prepared is not None
        else lower_native_graph(
            expr, jit=jit, reduction_options=reduction_options, root_options=root_options
        )
    )
    getitem = kwargs.pop("_getitem", False)
    output = kwargs.pop("out", None)
    if output is not None and (not getitem or not parallel_reductions):
        raise ValueError("Explicit native output requires an eligible map or resident reduction")
    for key in ("_output", "out", "_eval_kwargs", "eval_kwargs", "_where_args", "_indices", "_order"):
        if key in kwargs:
            raise ValueError(f"{key} is not native-graph eligible")
    kwargs.pop("_use_index", None)
    if reduction and kwargs:
        raise ValueError("Native reductions do not accept output/storage/backend overrides")
    compressed = any(type(value) is blosc2.NDArray for value in inputs.values())
    automatic = tile_items == 1024
    schedule = plan.specialize(
        {name: (value.dtype, value.shape) for name, value in inputs.items()},
        0 if automatic else tile_items,
        pairwise_sum=automatic and (compressed or parallel_reductions),
    )
    shape = schedule.info()["map_shape"]
    selection = item if isinstance(item, tuple) else (item,)
    scan = reduction and plan.reduction_info()["op"] in SCAN_OPERATIONS
    scan_selection = selection if scan else ()
    if scan:
        # A scan consumes its whole domain; indexing its result is retrieval.
        np.broadcast_to(np.empty((), dtype=bool), schedule.info()["shape"])[selection]
        selection = ()
    if selection:
        if plan.info()["stages"] > 1:
            raise ValueError("Staged native graphs do not accept partial logical-domain reads")
        if not inputs:
            raise ValueError("Partial constant-only native graphs are not eligible")
        if any(type(s) is not int and not isinstance(s, (slice, type(Ellipsis))) for s in selection):
            raise ValueError("Native partial reads support only basic slices/integers")
        if sum(s is Ellipsis for s in selection) > 1:
            raise ValueError("Only one ellipsis is allowed")
        if Ellipsis in selection:
            pos = selection.index(Ellipsis)
            selection = (
                selection[:pos] + (slice(None),) * (len(shape) - len(selection) + 1) + selection[pos + 1 :]
            )
        if len(selection) > len(shape):
            raise IndexError("Too many indices")
        selection += (slice(None),) * (len(shape) - len(selection))
        if reduction:
            raise ValueError("Native reduction partial reads are not yet eligible; select operands first")
    from .resident_execution import typed_storage_inputs_eligible

    # The typed native array binding excludes postfilters, non-native endianness,
    # and unreviewed codecs/filters. Bundled BYTEDELTA inputs are admitted.
    storage_ok = (not compressed) or typed_storage_inputs_eligible(inputs)
    full_selection = not selection or all(
        isinstance(s, slice) and s.indices(n) == (0, n, 1) for s, n in zip(selection, shape, strict=True)
    )
    pinfo = plan.info()
    typed_result = None
    if full_selection and storage_ok:
        # Hand off the whole logical domain before any compatibility helper can
        # partition it in Python or create a discarded compression destination.
        staged_workers = plan.stages > 1 and blosc2.blosc2_ext._staged_workers
        workers = max(1, blosc2.nthreads) if automatic and (parallel_reductions or staged_workers) else 1
        if blosc2.IS_WASM:
            workers = 1
        budget = 64 * 1024 * 1024
        tile = schedule.info()["tile_items"]
        use_pairwise = schedule.info().get("pairwise_sum", False)
        if plan.stages > 1 and not staged_workers:
            workers = 1
            typed_result = schedule.execute_sources(inputs, out=output)
        elif compressed or type(output) is blosc2.NDArray:
            typed_result = schedule.execute_arrays(
                inputs, out=output, workers=workers, max_worker_scratch=budget
            )
        else:
            typed_result = schedule.execute(inputs, out=output, workers=workers, max_worker_scratch=budget)
        result, report = typed_result
        report.update(
            tile_items=tile,
            requested_workers=workers,
            threads=report.get("tasks", 1),
            output_copy_bytes=0,
            output_zero_fill_bytes=0,
        )
        if use_pairwise:
            report["summation"] = "fixed-pairwise"
            report["identity_map_skipped"] = bool(pinfo.get("identity", False))
            report["input_materialization_bytes"] = 0
        if compressed:
            report.update(
                maximum_reader_items=tile if report.get("decodes", 0) else 0,
                reader_bytes=sum(
                    value.size * value.dtype.itemsize
                    for value in inputs.values()
                    if type(value) is blosc2.NDArray
                )
                if report.get("decodes", 0)
                else 0,
            )
        arrays = inputs
    elif compressed and full_selection and plan.stages == 1:
        # A Python postfilter needs a GIL-aware reader. C still owns the reduction.
        arrays = inputs
        result, report = evaluate_graph_sources(plan, inputs, tile_items=tile_items, out=output)
        typed_result = result, report
    if typed_result is None:
        arrays = {}
        for name, value in inputs.items():
            if selection:
                source_item = tuple(
                    slice(None) if n == 1 and isinstance(s, slice) else 0 if n == 1 else s
                    for n, s in zip(value.shape, selection[len(shape) - len(value.shape) :], strict=True)
                )
                arrays[name] = np.asarray(value[source_item])
            else:
                arrays[name] = value if isinstance(value, np.ndarray) else value[()]
        if selection:
            schedule = plan.specialize(
                {name: (value.dtype, value.shape) for name, value in arrays.items()}, tile_items
            )
        result, report = schedule.execute(arrays, out=output)
    if output is not None and result is not output:
        # Admission checked shape/dtype/layout and aliasing before any execution.
        # Preserve the existing destination identity, without replaying kernels.
        np.copyto(output, result, casting="no")
        report = {**report, "output_copy_bytes": result.nbytes}
        result = output
    expr._native_execution_report = {
        **report,
        "semantic_revision": "menudet-numpy-0.1",
        "backend": "menudet-mixed"
        if report["jit_stages"] and report["interpreter_stages"]
        else "menudet-jit"
        if report["jit_stages"]
        else "menudet-interpreter",
        "plan_cache": compile_plan.cache_info()._asdict(),
        "frontend": getattr(plan, "_frontend", "declarative-json"),
        "input_materialization_bytes": sum(
            v.nbytes
            for k, v in arrays.items()
            if isinstance(v, np.ndarray) and not isinstance(inputs[k], np.ndarray)
        ),
    }
    if scan:
        operation = scan_fp_operation or (
            "accumulate" if result.dtype.kind == "c" else plan.reduction_info()["op"]
        )
        _translate_complex_map_flags(report)
        flags = report["scan_arithmetic_flags"] if report.get("complex_map_ops") else report["fp_flags"]
        if report.get("cast_flags"):
            translate_statistical_fp_flags(report["cast_flags"], "cast")
            flags = report["scan_arithmetic_flags"]
        if checked_scan_out is not None:
            checked_scan_out[...] = result
            expr._native_execution_report["output_copy_bytes"] = result.nbytes
            result = checked_scan_out
        translate_statistical_fp_flags(flags, operation)
        if scan_selection:
            result = result[scan_selection]
    if getitem or reduction:
        return result
    return blosc2.asarray(result, **kwargs)
