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

from .expression_graph import _NUMPY_VALUE_PROMOTION, expression_syntax, parse_expression, validate_operands

SCAN_ALIASES = {"cumsum": "cumulative_sum", "cumprod": "cumulative_prod"}
SCAN_OPERATIONS = {"cumulative_sum", "cumulative_prod"}
REDUCERS = (
    {"sum", "prod", "min", "max", "any", "all", "argmin", "argmax"} | SCAN_OPERATIONS | SCAN_ALIASES.keys()
)
PARALLEL_GRAPH_REDUCERS = {"sum", "min", "max", "any", "all"}
TRUTH_GRAPH_REDUCERS = {"any", "all"}
# Non-sum operators that reduce straight from decoded block buffers.
PREFILTER_GRAPH_REDUCERS = {"min", "max", "any", "all"}
MINIMUM_COMPRESSED_GRAPH_ITEMS = 16_000_000
MINIMUM_COMPRESSED_MAP_ITEMS = 2_000_000
# The compression prefilter pays fixed worker and decoder-context setup. Below
# this size the legacy chunked route is at least as fast and keeps its own JIT
# tracing, so the adapter must not claim these requests.
MINIMUM_PREFILTER_ITEMS = 4_096
_CHECKED_OUTPUT_STAGING_BYTES = 64 * 1024**2
_NATIVE_PLAN_CACHE_SIZE = 128
_MINIMUM_PARALLEL_ITEMS = 2 * 128 * 1024
_native_plan_cache = OrderedDict()
_native_plan_cache_lock = threading.Lock()
_resident_prefilter_contexts = threading.local()
_RESIDENT_PREFILTER_CONTEXTS = 2
NATIVE_ELEMENTWISE_CALLS = {
    **dict.fromkeys(
        (
            "abs",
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
            "ldexp",
        ),
        2,
    ),
    "fma": 3,
    "where": 3,
}


def _native_first_operand(value, *, allow_empty=False):
    import blosc2

    if type(value) in (np.ndarray, blosc2.NDArray) or isinstance(value, np.generic):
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
def _native_first_syntax(expression, *, reduction_only=False):  # noqa: C901 -- explicit syntax/arity admission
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


def native_weak_scalars_eligible(plan, expression, inputs):
    """Retain NumPy's preparation-time scalar range errors for checked native maps."""
    import blosc2

    partitionable = getattr(plan, "partitionable", False) or plan.info().get("partitionable", False)
    if partitionable:
        return True
    metadata = {
        name: np.empty((0,) * value.ndim, dtype=value.dtype) if type(value) is blosc2.NDArray else value
        for name, value in inputs.items()
    }
    try:
        return parse_expression(expression).infer_dtype(metadata) is not None
    except OverflowError:
        return False


def clear_resident_prefilter_cache():
    """Release this caller's idle native workspaces, never another thread's work."""
    _resident_prefilter_contexts.contexts = OrderedDict()


def _execute_resident_kernel(kernel, inputs, shape, workers, *, out=None, plan=None):
    from .resident_execution import evaluate_resident

    handle = kernel._handle
    factory = getattr(handle, "resident_prefilter", None)
    if factory is not None:
        graph = None if plan is None else plan._handle
        contexts = getattr(_resident_prefilter_contexts, "contexts", None)
        if contexts is None:
            contexts = _resident_prefilter_contexts.contexts = OrderedDict()
        key = workers, handle, graph, shape
        executor = contexts.pop(key, None)
        if executor is None:
            rebind = (
                getattr(handle, "rebind_resident_prefilter", None)
                if len(contexts) >= _RESIDENT_PREFILTER_CONTEXTS
                else None
            )
            if rebind is not None:
                _, evicted = contexts.popitem(last=False)
                executor = rebind(evicted, shape, workers, graph=graph)
            else:
                executor = factory(shape, workers, graph=graph)
        contexts[key] = executor
        # Native worker scratch/pools are more expensive than graph
        # metadata: bound these per caller, not per cached expression.
        while len(contexts) > _RESIDENT_PREFILTER_CONTEXTS:
            contexts.popitem(last=False)
        # Factory/admission precede execution. Native errors propagate;
        # an operation that started is never replayed on another engine.
        return executor.evaluate(inputs, out=out)
    return evaluate_resident(kernel, inputs, shape, workers, out=out)


class _ConfiguredResidentSchedule:
    """Keep graph validation, but execute the option-aware map artifact directly."""

    def __init__(self, schedule, kernel, *, plan, inputs):
        from . import blosc2_ext

        self.schedule = schedule
        self.kernel = kernel
        self.plan = plan
        self.partitionable = plan.partitionable
        self._info = schedule.info()
        self.shape = self._info["shape"]
        self.typed = None
        if getattr(blosc2_ext, "_b2nd_exec_available", lambda: False)():
            from .resident_execution import prepare_kernel_schedule

            self.typed = prepare_kernel_schedule(kernel, inputs)
        self.automatic = self.typed is not None and self.typed.automatic

    def info(self):
        return self._info

    def execute(self, inputs, *, out=None, workers=1):
        shape = self.shape
        if workers > 1 and not self.partitionable:
            raise ValueError("A rejected graph cannot use partitioned resident execution")
        if self.typed is not None:
            return self.typed.execute(inputs, out=out, workers=workers, max_worker_scratch=64 * 1024 * 1024)
        if workers > 1:
            result, report = _execute_resident_kernel(
                self.kernel, inputs, shape, workers, out=out, plan=self.plan
            )
        else:
            result, status = self.kernel._handle.evaluate_block(
                inputs, shape, return_status=True, _output=out
            )
            report = {"fp_flags": status["flags"], "fp_supported": status["supported"]}
        return result, {
            **report,
            "tasks": report.get("tasks", workers),
            "stages": 1,
            "jit_stages": int(self.kernel.has_jit),
            "interpreter_stages": int(not self.kernel.has_jit),
            "normalization_bytes": 0,
        }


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

    Explicit Menudet kernels retain their numerical contract on NumPy 1; only
    automatic ordinary-expression admission follows the NumPy fallback policy.
    """
    import blosc2

    if _NUMPY_VALUE_PROMOTION and not explicit:
        return None
    signature = _resident_signature(expression, inputs, jit, optimization, jit_backend=jit_backend)
    if signature is None:
        return None
    if cached is not None and cached[0] == signature and not blosc2.IS_WASM:
        return cached
    policy = dict(signature[-1][1])
    high_accuracy = policy["fp_accuracy"] != blosc2.FPAccuracy.DEFAULT
    if high_accuracy and explicit:
        return None
    configured = high_accuracy or policy["jit_backend"] is not None or _unsupported_compiler_options(policy)
    parallel = math.prod(signature[2]) >= _MINIMUM_PARALLEL_ITEMS
    if parallel and (
        blosc2.IS_WASM
        or not getattr(blosc2.blosc2_ext, "native_graph_output_available", lambda: False)()
        or not getattr(blosc2.blosc2_ext, "menudet_resident_available", lambda: False)()
    ):
        return None
    if cached is not None and cached[0] == signature:
        return cached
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
        automatic = (
            plan.info()["executor"] == "c-blosc2"
            and getattr(blosc2.blosc2_ext, "_b2nd_exec_automatic_schedule_available", lambda: False)()
        )
        # Configured kernels retain the graph's numerical safety proof.
        if plan.stages != 1 or (parallel and not plan.partitionable and (configured or not automatic)):
            return None
        schedule = plan.specialize(
            {name: (value.dtype, value.shape) for name, value in inputs.items()}, 0 if automatic else 65536
        )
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
            schedule = _ConfiguredResidentSchedule(schedule, kernel, plan=plan, inputs=inputs)
    except (NotImplementedError, blosc2.MenudetError, TypeError, ValueError):
        return None
    return signature, plan, schedule


def execute_resident(prepared, inputs, *, out=None):
    """Bind current arrays and thread count to an admitted native schedule."""
    import blosc2

    workers = (
        max(1, blosc2.nthreads)
        if getattr(prepared[2], "automatic", False)
        else min(blosc2.nthreads, 32)
        if math.prod(prepared[0][2]) >= _MINIMUM_PARALLEL_ITEMS
        else 1
    )
    return prepared[2].execute(inputs, out=out, workers=workers)


def compute_resident_if_eligible(expr, item, *, jit=None, jit_backend=None, fp_accuracy=None, options=None):
    """Bind current arrays to a prepared whole-domain map without general graph/storage dispatch."""
    import blosc2

    if _NUMPY_VALUE_PROMOTION:
        return None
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
        or not getattr(blosc2.blosc2_ext, "native_graph_output_available", lambda: False)()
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
    import blosc2

    if output is None:
        return True
    if type(output) is not np.ndarray:
        return False
    info = schedule.info()
    if output.shape != info["shape"] or output.dtype != info["dtype"]:
        return False
    if not output.flags.writeable or not output.flags.aligned or not output.dtype.isnative:
        return False
    if (
        not output.flags.c_contiguous
        and not getattr(blosc2.blosc2_ext, "native_graph_output_available", lambda: False)()
    ):
        return False
    operands = expr.values() if isinstance(expr, dict) else expr.operands.values()
    if (
        not output.flags.c_contiguous
        and any(type(value) is blosc2.NDArray for value in operands)
        and not getattr(blosc2.blosc2_ext, "_b2nd_exec_strided_storage_output_available", lambda: False)()
    ):
        return False
    return not any(type(value) is np.ndarray and np.shares_memory(output, value) for value in operands)


def _native_select_expression(expr, options):
    import copy

    from .lazyexpr import check_reopened_output

    arms = expr._where_args
    if arms.keys() != {"_where_x", "_where_y"} or not _native_first_syntax(expr.expression):
        return None
    operands = dict(expr.operands)
    names = []
    for name in ("_where_x", "_where_y"):
        value = arms[name]
        if not _native_first_operand(value, allow_empty=True):
            return None
        while name in operands:
            name += "_"
        # Python integer branches use NumPy's platform integer width for Boolean selection.
        if type(value) is int and expr.dtype == np.dtype(np.intp):
            if not np.iinfo(np.intp).min <= value <= np.iinfo(np.intp).max:
                return None
            value = np.intp(value)
        operands[name] = value
        names.append(name)
    if np.broadcast_shapes(*(getattr(value, "shape", ()) for value in operands.values())) != expr.shape:
        return None
    check_reopened_output(operands, (options or {}).get("out", getattr(expr, "_output", None)))
    mapped = copy.copy(expr)
    del mapped._where_args
    mapped.expression = f"where(({expr.expression}), {names[0]}, {names[1]})"
    mapped.operands = operands
    return mapped


def prepare_native_first(expr, item, *, jit=True, jit_backend=None, fp_accuracy=None, options=None):  # noqa: C901 -- conservative metadata-only admission gates
    """Prepare the conservative automatic subset, without reading array values.

    Return None for unsupported requests. Execution errors are never caught here:
    once a prepared plan is selected, callers must not replay it on another route.
    Compressed inputs require a single region and graph reader support.
    Proxy inputs remain outside this automatic subset.
    """
    import blosc2

    if _NUMPY_VALUE_PROMOTION:
        return None
    if type(expr) is not blosc2.LazyExpr or any(hasattr(expr, name) for name in ("_indices", "_order")):
        return None
    if hasattr(expr, "_where_args"):
        expr = _native_select_expression(expr, options)
        if expr is None:
            return None
    if getattr(expr, "_eval_kwargs", None) is not None:
        return None
    native_schedule = getattr(blosc2.blosc2_ext, "_b2nd_exec_automatic_schedule_available", lambda: False)()
    compressed = any(type(value) is blosc2.NDArray for value in expr.operands.values())
    if compressed and native_schedule:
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
    if "out" in options and output is None:
        return None
    stored_output = type(output) is blosc2.NDArray
    if output is not None and type(output) not in (np.ndarray, blosc2.NDArray):
        return None
    if stored_output and not native_schedule:
        return None
    explicit = options.get("_reduce_args")
    configured = jit_backend is not None or fp_accuracy is not None
    if configured:
        policy = blosc2.jit_config.execution_options()
        if (
            not native_schedule
            or jit_backend not in {None, "cc", "tcc"}
            or (fp_accuracy is not None and not isinstance(fp_accuracy, blosc2.FPAccuracy))
            or _unsupported_compiler_options(policy)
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
        normalized_axis = explicit["axis"]
        if isinstance(normalized_axis, (int, np.integer)) and normalized_axis in (-1, 0) and expr.ndim == 0:
            normalized_axis = None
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
    if not all(
        _native_first_operand(value, allow_empty=native_schedule) for value in expr.operands.values()
    ):
        return None
    if output is not None and explicit is not None and not native_schedule:
        return None
    if compressed and not getattr(blosc2.blosc2_ext, "native_graph_sources_available", lambda: False)():
        return None
    if compressed and not native_schedule:
        size = max(value.size for value in expr.operands.values() if type(value) is blosc2.NDArray)
        if size < min(MINIMUM_COMPRESSED_GRAPH_ITEMS, MINIMUM_COMPRESSED_MAP_ITEMS):
            return None
        reduction_request = explicit is not None or _native_first_syntax(
            expr.expression, reduction_only=True
        )
        minimum = (
            MINIMUM_COMPRESSED_GRAPH_ITEMS if reduction_request else _compressed_map_minimum(expr.operands)
        )
        if size < minimum:
            return None
    if not any(type(value) in (np.ndarray, blosc2.NDArray) for value in expr.operands.values()):
        return None
    if (
        compressed
        and not native_schedule
        and explicit is not None
        and explicit["op_str"] not in PARALLEL_GRAPH_REDUCERS
    ):
        return None
    if not _native_first_syntax(expr.expression):
        return None
    if any(
        isinstance(node, ast.Name)
        and node.id not in expr.operands
        and node.id not in REDUCERS
        and node.id not in NATIVE_ELEMENTWISE_CALLS
        and node.id not in {"np", "numpy"}
        for node in ast.walk(ast.parse(expr.expression, mode="eval"))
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
        if configured and (not prepared[2] or prepared[0].info()["executor"] != "c-blosc2"):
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
                return None
        if not scan and any(not isinstance(s, slice) or s != slice(None) for s in selection):
            return None
        if scan and (
            any(type(s) is not int and not isinstance(s, (slice, type(Ellipsis))) for s in selection)
            or (output is not None and selection)
        ):
            return None
        if prepared[2] and selection and not scan:
            return None
        if output is not None and prepared[2] and compressed and not native_schedule:
            return None
        if compressed and prepared[0].info()["stages"] != 1:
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
            if (
                not prepared[2]
                or prepared[0].info()["executor"] != "c-blosc2"
                or not schedule.admit_array_output(prepared[1], output)
            ):
                return None
        elif output is not None and (
            output.shape != schedule.info()["shape"]
            or output.dtype != schedule.info()["dtype"]
            or (
                compressed
                and not output.flags.c_contiguous
                and not getattr(
                    blosc2.blosc2_ext, "_b2nd_exec_strided_storage_output_available", lambda: False
                )()
            )
            or (
                not output.flags.c_contiguous
                and not getattr(blosc2.blosc2_ext, "native_graph_output_available", lambda: False)()
            )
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
        if (
            compressed
            and not (native_schedule and prepared[0].info()["executor"] == "c-blosc2")
            and _compressed_execution_layout(
                prepared[0], prepared[1], schedule.info()["map_shape"], reduction=prepared[2]
            )
            is None
        ):
            return None
    except NotImplementedError:
        return None  # Older installed miniexpr without graph support.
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

    if _NUMPY_VALUE_PROMOTION or fp_accuracy is not None:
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
        for node in ast.walk(ast.parse(expr.expression, mode="eval"))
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
        automatic = getattr(blosc2.blosc2_ext, "_b2nd_exec_automatic_schedule_available", lambda: False)()
        schedule = plan.specialize(
            {name: (value.dtype, value.shape) for name, value in inputs.items()},
            0 if automatic and plan.info()["executor"] == "c-blosc2" else 1024,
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

    if (
        plan.info()["executor"] == "c-blosc2"
        and typed_storage_inputs_eligible(inputs)
        and schedule.admit_array_output(inputs, output)
    ):
        result, report = schedule.execute_arrays(
            inputs, out=output, workers=max(1, blosc2.nthreads), max_worker_scratch=64 * 1024**2
        )
        expr._native_execution_report = {
            **report,
            "backend": "menudet-jit" if report["has_jit"] else "menudet-interpreter",
            "output_copy_bytes": 0,
        }
        return result
    report = {
        "route": "bounded-stored-map",
        "backend": "menudet-jit" if plan.has_jit else "menudet-interpreter",
        "fp_flags": 0,
        "fp_supported": True,
        "maximum_input_items": 0,
        "output_copy_bytes": output.nbytes,
    }
    tile_shape = list(output.chunks)
    while math.prod(tile_shape) > 262144:
        axis = max(range(output.ndim), key=tile_shape.__getitem__)
        tile_shape[axis] = max(1, tile_shape[axis] // 2)
    grid = tuple((size + tile - 1) // tile for size, tile in zip(output.shape, tile_shape, strict=True))
    for index in np.ndindex(grid):
        selection = tuple(
            slice(i * tile, min((i + 1) * tile, size))
            for i, tile, size in zip(index, tile_shape, output.shape, strict=True)
        )
        arrays = {}
        for name, value in inputs.items():
            source_item = (
                tuple(
                    slice(None) if size == 1 else part
                    for size, part in zip(value.shape, selection[output.ndim - value.ndim :], strict=True)
                )
                if value.ndim
                else ()
            )
            arrays[name] = value[source_item]
        # A length-one compressed operand still has to be read, not passed to
        # the resident schedule as an opaque storage object.
        arrays = {
            name: value[:] if type(value) is blosc2.NDArray else value for name, value in arrays.items()
        }
        tile = plan.specialize({name: (value.dtype, value.shape) for name, value in arrays.items()})
        values, status = tile.execute(arrays)
        output[selection] = values
        report["fp_flags"] |= status["fp_flags"]
        report["fp_supported"] &= status["fp_supported"]
        report["maximum_input_items"] = max(report["maximum_input_items"], values.size)
    expr._native_execution_report = report
    return output


def _combine_graph_reductions(op, results, reports):
    # Combine in logical region order through the same native reducer. Extrema
    # retain first-NaN payload selection and their deterministic signed-zero rule;
    # NumPy's minimum/maximum reductions have a different zero-selection policy.
    partials = results if isinstance(results, np.ndarray) else np.stack(results)
    document = {
        "format": "menudet-graph-1",
        "semantics": "menudet-numpy-0.1",
        "requires": ["numeric"],
        "nodes": [
            {"id": 0, "op": "input", "name": "partials", "dtype": partials.dtype.name},
            {
                "id": 1,
                "op": op,
                "args": [0],
                "axes": [0],
                "keepdims": False,
                "dtype": "auto" if op in TRUTH_GRAPH_REDUCERS else partials.dtype.name,
                "initial": None,
                "where": None,
            },
        ],
        "root": 1,
        "output": {"dtype": "auto", "casting": "unsafe"},
    }
    combine = compile_plan(json.dumps(document, sort_keys=True, separators=(",", ":")))
    result, combined_report = combine.evaluate({"partials": partials}, return_report=True)
    report = dict(reports[0])
    for key in (
        "evaluated_tiles",
        "zero_copy_tiles",
        "gathered_bytes",
        "temporary_bytes",
        "normalization_bytes",
    ):
        report[key] = sum(part.get(key, 0) for part in reports)
    report["fp_flags"] = combined_report["fp_flags"]
    for part in reports:
        report["fp_flags"] |= part["fp_flags"]
    report["fp_supported"] = combined_report["fp_supported"] and all(
        part["fp_supported"] for part in reports
    )
    return result, report


def _compressed_map_minimum(inputs):
    """Lower the crossover for measured high-thread float64/prefilter maps."""
    import blosc2

    arrays = [value for value in inputs.values() if type(value) in (np.ndarray, blosc2.NDArray)]
    if blosc2.nthreads >= 8 and arrays and all(value.dtype == np.dtype("float64") for value in arrays):
        return MINIMUM_COMPRESSED_MAP_ITEMS
    if (
        blosc2.nthreads >= 8
        and arrays
        and all(value.dtype in (np.dtype("int32"), np.dtype("int64")) for value in arrays)
        and blosc2.blosc2_ext.menudet_prefilter_inputs_eligible(inputs, allow_numpy=True)
    ):
        return MINIMUM_COMPRESSED_MAP_ITEMS
    return MINIMUM_COMPRESSED_GRAPH_ITEMS


def _compressed_map_blocks(first, size):
    """Count physical blocks containing logical values, excluding tail padding."""
    chunk, block = first.chunks[0], first.blocks[0]
    full_chunks = (size - 1) // chunk
    blocks_per_chunk = (chunk + block - 1) // block
    tail_items = size - full_chunks * chunk
    return full_chunks * blocks_per_chunk + (tail_items + block - 1) // block


def _compressed_execution_layout(plan, inputs, shape, *, reduction=True):
    """Conservative metadata-only automatic gate; avoid small/serial IO regressions."""
    import blosc2

    from .resident_execution import MAXIMUM_WORKERS, MINIMUM_WORKER_ITEMS

    compressed = [value for value in inputs.values() if type(value) is blosc2.NDArray]
    if len(shape) != 1 or not compressed or blosc2.IS_WASM or plan.info()["stages"] != 1:
        return None
    # The workers decompress the inputs without the GIL
    if any(blosc2.blosc2_ext.reads_need_python(value) for value in compressed):
        return None
    minimum = MINIMUM_COMPRESSED_GRAPH_ITEMS if reduction else _compressed_map_minimum(inputs)
    if shape[0] < minimum:
        return None
    first = compressed[0]
    units = first.schunk.nchunks if reduction else _compressed_map_blocks(first, shape[0])
    workers = min(blosc2.nthreads, MAXIMUM_WORKERS, shape[0] // MINIMUM_WORKER_ITEMS, units)
    if workers < 1:
        return None
    if reduction:
        info = plan.reduction_info()
        if (
            info is None
            or info["op"] not in PARALLEL_GRAPH_REDUCERS
            or info["axes"] not in (None, (0,), (-1,))
            or info["initial"]
            or info["where"]
        ):
            return None
        op = info["op"]
        input_kinds = "biuf" if op in TRUTH_GRAPH_REDUCERS else "f"
    else:
        op = None
        input_kinds = "biuf"
    if any(
        type(value) not in (np.ndarray, blosc2.NDArray)
        or value.shape != shape
        or value.dtype.kind not in input_kinds
        or not value.dtype.isnative
        or (type(value) is np.ndarray and (not value.flags.c_contiguous or not value.flags.aligned))
        for value in inputs.values()
    ):
        return None
    if any(value.chunks != first.chunks or value.blocks != first.blocks for value in compressed):
        return None
    if first.blocks[0] > 65536:
        return None
    if workers < 2 and not (
        reduction
        and (
            op in PREFILTER_GRAPH_REDUCERS
            or (op == "sum" and blosc2.blosc2_ext.menudet_pairwise_sum_available())
        )
    ):
        return None
    return first, workers, op


def _reduction_prefilter_artifact(plan):
    artifact = plan._handle.reduction_artifact()
    if artifact is not None:
        return artifact
    fallback = getattr(plan._handle, "_prefilter_artifact", None)
    return None if fallback is None else fallback()


def _prefilter_graph_reduction(plan, inputs, shape, op, first):
    """Reduce min/max/any/all from block buffers, or None to keep streaming.

    Partials stay bounded independently of input size, and the native combiner
    preserves NaN payload and signed-zero selection. Anything outside these
    metadata-only checks must return None rather than replay a failed run.
    """
    import blosc2

    if (
        op not in TRUTH_GRAPH_REDUCERS
        and not getattr(blosc2.blosc2_ext, "menudet_shared_reduction_rules_available", lambda: False)()
    ):
        return None
    if first.chunks[0] % first.blocks[0]:
        return None
    workers = min(blosc2.nthreads, max(1, first.chunks[0] // 65536))
    if op in {"min", "any", "all"} and workers < blosc2.nthreads:
        # These inexpensive reducers benefit more from streaming independent
        # chunk regions than from oversubscribing each sequential chunk.
        return None
    artifact = _reduction_prefilter_artifact(plan)
    if artifact is None:
        return None
    signature = artifact.descriptor_info()
    mapped_dtype = signature["output_dtype"]
    if op not in TRUTH_GRAPH_REDUCERS and mapped_dtype not in (np.dtype("float32"), np.dtype("float64")):
        return None
    accumulator = np.dtype("bool") if op in TRUTH_GRAPH_REDUCERS else mapped_dtype
    blocks = (shape[0] + first.blocks[0] - 1) // first.blocks[0]
    if blocks * accumulator.itemsize > 1024 * 1024:
        return None
    if set(signature["inputs"]) != set(inputs):
        return None
    if not blosc2.blosc2_ext.menudet_prefilter_inputs_eligible(
        inputs, allow_numpy=True, output_dtype=mapped_dtype
    ):
        return None
    partials, report = artifact.evaluate_prefilter(
        inputs,
        _reduction_op=f"native_{op}" if op in {"min", "max"} else op,
        _reduction_out=np.empty(blocks, dtype=accumulator),
        # Prefilters schedule one chunk at a time; array-wide worker counts
        # over-subscribe small chunks even for very large arrays.
        _nthreads=workers,
    )
    result, combined = _combine_graph_reductions(op, partials, [report])
    report["fp_flags"] |= combined["fp_flags"]
    report["fp_supported"] &= combined["fp_supported"]
    result_shape = plan.specialize(
        {name: (value.dtype, value.shape) for name, value in inputs.items()}
    ).info()["shape"]
    jit = plan.info()["has_jit"]
    report.update(
        route="parallel-prefilter-reduction",
        stages=1,
        jit_stages=int(jit),
        interpreter_stages=int(not jit),
        reduction_buffer_bytes=partials.nbytes,
        input_materialization_bytes=0,
    )
    return result.reshape(result_shape), report


def _bind_statistics_mask(adapter, where):
    import blosc2

    from .resident_execution import typed_storage_inputs_eligible

    if type(where) is blosc2.LazyExpr:
        mask_arrays = {
            name: value
            for name, value in where.operands.items()
            if type(value) in (np.ndarray, blosc2.NDArray)
        }
        if not typed_storage_inputs_eligible(mask_arrays):
            return None
        names = {}
        for name, value in where.operands.items():
            shared = next((key for key, bound in adapter.operands.items() if bound is value), None)
            if shared is None:
                shared = "mask_" + name
                while shared in adapter.operands:
                    shared += "_"
                adapter.operands[shared] = value
            names[name] = shared
        tree = ast.parse(normalize_native_arithmetic(where.expression, where.operands), mode="eval")
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in names:
                node.id = names[node.id]
            elif isinstance(node, ast.Name) and node.id not in NATIVE_ELEMENTWISE_CALLS:
                return None
        return adapter.visit(tree.body)
    else:
        name = "mask"
        while name in adapter.operands:
            name += "_"
        adapter.arrays[name] = where
        return adapter.add("input", name=name, dtype="bool")


def _unsupported_compiler_options(policy):
    import blosc2

    return not getattr(blosc2.blosc2_ext, "_compiler_options_available", lambda: False)() and any(
        blosc2.jit_config.compiler_options_key(policy)
    )


def _compile_reduction_plan(adapter, root, jit, backend, fp_accuracy, math_backend):
    import blosc2

    graph = json.dumps(_graph_document(adapter, root), sort_keys=True, separators=(",", ":"))
    policy = blosc2.jit_config.execution_options()
    if math_backend is None:
        math_backend = preferred_expression_math(fp_accuracy)
    options = {"jit_backend": backend, "fp_accuracy": fp_accuracy, "math_backend": math_backend}
    if any(value != policy[name] for name, value in options.items()):
        with blosc2.compute_options(**(policy | options)):
            return compile_plan(graph, jit, _graph_configuration(jit))
    return compile_plan(graph, jit, _graph_configuration(jit))


def _selected_source_geometry(source_shape, item):
    from ndindex import ndindex

    selection = item if type(item) is tuple else (item,)
    if (
        not selection
        or all(type(part) is slice and part == slice(None) for part in selection)
        or any(part is not Ellipsis and type(part) not in (int, slice) for part in selection)
    ):
        return None
    normalized = ndindex(item).expand(source_shape).raw
    geometry, shape = [], []
    for part, size in zip(normalized, source_shape, strict=True):
        if type(part) is int:
            geometry.append((part, 1, 1))
        else:
            start, stop, step = part.indices(size)
            extent = len(range(start, stop, step))
            if not extent or not -(1 << 63) < step < (1 << 63):
                return None
            geometry.append((start, step, extent))
            shape.append(extent)
    if not shape:
        return None
    return geometry, tuple(shape), tuple(type(part) is slice for part in normalized)


def compute_selected_source(  # noqa: C901 -- validate slice and reduction metadata before native execution
    expr,
    item,
    *,
    operation=None,
    axis=None,
    dtype=None,
    ddof=0,
    keepdims=False,
    where=None,
    out=None,
    fp_accuracy=None,
    execution_kwargs=None,
):
    import blosc2

    if expr._is_full_slice(item):
        return None
    requested = np.dtype(dtype) if dtype is not None else None
    integer_mean = (
        operation == "mean"
        and requested is not None
        and requested.kind in "iu"
        and requested.isnative
        and (
            (
                expr.dtype.kind in "biu"
                and getattr(blosc2.blosc2_ext, "_b2nd_exec_integer_mean_available", lambda: False)()
            )
            or _saturating_mean_available(expr.dtype)
        )
    )
    if (
        (out is not None and operation not in {"mean", "var", "std"})
        or not expr.operands
        or any(hasattr(expr, key) for key in ("_where_args", "_indices", "_order", "_output"))
        or getattr(expr, "_eval_kwargs", None) is not None
        or not getattr(blosc2.blosc2_ext, "_field_source_available", lambda: False)()
        or not _native_first_syntax(expr.expression)
    ):
        return None
    if not any(type(owner) is blosc2.NDArray for owner in expr.operands.values()) or any(
        type(owner) not in (blosc2.NDArray, np.ndarray) or not _native_first_operand(owner, allow_empty=True)
        for owner in expr.operands.values()
    ):
        return None
    # NumPy 1 uses value-dependent promotion for literals and zero-dimensional operands.
    nodes = expression_syntax(expr.expression)[1]
    if _NUMPY_VALUE_PROMOTION and (
        any(owner.ndim == 0 for owner in expr.operands.values())
        or any(isinstance(node, (ast.Constant, ast.Call)) for node in nodes)
    ):
        return None
    if any(
        isinstance(node, ast.Call)
        and (not isinstance(node.func, ast.Name) or node.func.id not in NATIVE_ELEMENTWISE_CALLS)
        for node in nodes
    ):
        return None
    domain = np.broadcast_shapes(*(owner.shape for owner in expr.operands.values()))
    if where is not None and (
        _NUMPY_VALUE_PROMOTION
        or operation not in {"mean", "var", "std"}
        or type(where) not in (np.ndarray, blosc2.NDArray, blosc2.LazyExpr)
        or where.dtype != np.dtype("bool")
        or np.broadcast_shapes(domain, where.shape) != domain
        or not getattr(blosc2.blosc2_ext, "_b2nd_exec_masked_sources_available", lambda: False)()
        or not getattr(blosc2.blosc2_ext, "_b2nd_exec_masked_statistics_available", lambda: False)()
        or (
            integer_mean
            and not getattr(blosc2.blosc2_ext, "_b2nd_exec_masked_integer_mean_available", lambda: False)()
        )
        or (
            type(where) is blosc2.LazyExpr
            and (
                not getattr(blosc2.blosc2_ext, "_b2nd_exec_expression_mask_available", lambda: False)()
                or not _native_first_syntax(where.expression)
                or any(hasattr(where, key) for key in ("_where_args", "_indices", "_order", "_output"))
                or getattr(where, "_eval_kwargs", None) is not None
            )
        )
    ):
        return None
    selected = _selected_source_geometry(domain, item)
    if selected is None:
        return None
    geometry, shape, kept = selected
    if operation:
        if axis is not None and type(axis) not in (int, tuple):
            return None
        axes = tuple(range(len(shape))) if axis is None else (axis,) if type(axis) is int else axis
        if any(type(a) is not int or not -len(shape) <= a < len(shape) for a in axes) or len(
            {a % len(shape) for a in axes}
        ) != len(axes):
            return None
        if (
            not isinstance(ddof, (int, float, np.integer, np.floating))
            or not math.isfinite(ddof)
            or (ddof < 0 and not blosc2.blosc2_ext._b2nd_exec_signed_ddof_available())
            or not max(0, ddof) < math.prod(shape[a] for a in axes) <= 2**53
        ):
            return None
        if (
            requested is not None
            and not integer_mean
            and requested not in (np.dtype("float32"), np.dtype("float64"))
        ):
            return None
    policy = blosc2.jit_config.execution_options()
    options = execution_kwargs or {}
    if options.keys() - {"jit", "jit_backend", "math_backend"} or _unsupported_compiler_options(policy):
        return None
    backend = options.get("jit_backend") or policy["jit_backend"]
    if backend not in {None, "cc", "tcc"}:
        return None
    try:
        adapter = GraphAdapter(dict(expr.operands))
        mapped = adapter.visit(
            ast.parse(normalize_native_arithmetic(expr.expression, expr.operands), mode="eval").body
        )
        mask = _bind_statistics_mask(adapter, where) if where is not None else None
        if where is not None and mask is None:
            return None
        root = (
            adapter.reduction(
                operation, mapped, {"axis": axis, "keepdims": keepdims, "dtype": dtype, "where": mask}
            )
            if operation
            else mapped
        )
        if operation:
            adapter.nodes[root]["ddof"] = float(ddof)
        mixed = any(type(owner) is np.ndarray for owner in adapter.arrays.values())
        selections = {}
        for name, owner in adapter.arrays.items():
            offset = len(domain) - owner.ndim
            projected = [
                g if size != 1 else (0, 1, 1) for size, g in zip(owner.shape, geometry[offset:], strict=True)
            ]
            if (
                mixed
                and type(owner) is blosc2.NDArray
                and not getattr(blosc2.blosc2_ext, "_field_cache_available", lambda: False)()
            ):
                # shortcut: the selected reader caches one chunk, lift this when it can gather across inner chunks.
                varying = [(g, c) for g, c in zip(projected, owner.chunks, strict=True) if g[2] > 1]
                if any(
                    start // c != (start + step * (extent - 1)) // c
                    for (start, step, extent), c in varying[1:]
                ):
                    return None
            owner_shape = tuple(g[2] for g, keep in zip(projected, kept[offset:], strict=True) if keep)
            selections[name] = projected, owner_shape, owner.shape
        plan = _compile_reduction_plan(
            adapter,
            root,
            options.get("jit", policy["jit"]),
            backend,
            fp_accuracy or policy["fp_accuracy"],
            options.get("math_backend", policy["math_backend"]),
        )
        if not native_weak_scalars_eligible(plan, expr.expression, expr.operands):
            return None
        owners = adapter.arrays
        schedule = plan.specialize(
            {key: (value.dtype, selections[key][1]) for key, value in owners.items()}, tile_items=0
        )
    except blosc2.MenudetError as error:
        if error.status not in {"invalid_signature", "invalid_source", "unsupported"}:
            raise
        return None
    except (NotImplementedError, KeyError):
        return None
    info = schedule.info()
    if not operation and info["dtype"] != expr.dtype:
        return None
    if out is not None and (
        type(out) is not np.ndarray
        or not out.flags.writeable
        or out.shape != info["shape"]
        or out.dtype != info["dtype"]
        or out.nbytes > _CHECKED_OUTPUT_STAGING_BYTES
    ):
        return None
    selected_owners = {}
    for name, owner in owners.items():
        if type(owner) is np.ndarray:
            projected, owner_shape, _ = selections.pop(name)
            # A normalized negative stop below zero must stay before index zero.
            parts = []
            for start, step, extent in projected:
                stop = start + step * extent
                parts.append(slice(start, None if step < 0 and stop < 0 else stop, step))
            owner = owner[tuple(parts)].reshape(owner_shape) if parts else owner
        selected_owners[name] = owner
    result = blosc2.blosc2_ext._execute_selected_schedule(schedule, selected_owners, selections)
    if result is None:
        return None
    values, expr._native_execution_report = result
    if integer_mean and expr.dtype.kind == "f":
        _translate_saturating_mean_flags(expr._native_execution_report)
    elif operation:
        translate_statistical_fp_flags(expr._native_execution_report["fp_flags"], operation)
    if out is not None:
        out[...] = values
        return out
    return values


def _is_selection_predicate(tree, kind):
    if isinstance(tree, ast.Name):
        return kind == "b"
    if isinstance(tree, ast.BinOp) and isinstance(tree.op, (ast.BitAnd, ast.BitOr, ast.BitXor)):
        return _is_selection_predicate(tree.left, kind) and _is_selection_predicate(tree.right, kind)
    if isinstance(tree, ast.UnaryOp) and isinstance(tree.op, ast.Invert):
        return _is_selection_predicate(tree.operand, kind)
    if not (
        isinstance(tree, ast.Compare)
        and len(tree.ops) == 1
        and isinstance(tree.ops[0], (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE))
    ):
        return False

    def comparable(node):
        if isinstance(node, ast.Name):
            return True
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            node = node.operand
        if isinstance(node, ast.Constant):
            return type(node.value) in (bool, float, int)
        return (
            kind in "biu"
            and isinstance(node, ast.BinOp)
            and isinstance(node.op, (ast.BitAnd, ast.BitOr, ast.BitXor))
            and comparable(node.left)
            and comparable(node.right)
        )

    return comparable(tree.left) and comparable(tree.comparators[0])


def compute_filtered_source(expr, item, options, jit, backend, accuracy):  # noqa: C901
    """Compact a comparison into compressed values or logical positions."""
    import blosc2

    from . import indexing

    if (
        len(expr._where_args) != 1
        or not 1 <= len(expr.operands) <= 128
        or (
            len(expr.operands) > 1
            and not getattr(blosc2.blosc2_ext, "_select_fields_available", lambda: False)()
        )
        or not expr._is_full_slice(item)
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
        or not getattr(blosc2.blosc2_ext, "_select_available", lambda: False)()
    ):
        return None
    target = expr._where_args["_where_x"]
    if (
        type(target) is not blosc2.NDArray
        or not 1 <= target.ndim <= 16
        or (target.ndim > 1 and not getattr(blosc2.blosc2_ext, "_select_nd_available", lambda: False)())
        or not target.size
        or backend not in {None, "cc", "tcc"}
    ):
        return None
    tree = expression_syntax(expr.expression)[0].body
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    operands = {name: value for name, value in expr.operands.items() if name in names}
    if not operands:
        return None
    sources, fields = [], []
    for operand in operands.values():
        source, field = (
            (operand.ndarr, operand.field) if type(operand) is blosc2.NDField else (operand, None)
        )
        if (
            type(source) is not blosc2.NDArray
            or (
                source.shape != target.shape
                and not getattr(blosc2.blosc2_ext, "_select_broadcast_available", lambda: False)()
            )
            or not operand.dtype.isnative
            or operand.dtype.kind not in "biuf"
            or operand.dtype == np.dtype("float16")
        ):
            return None
        sources.append(source)
        fields.append(field)
    if np.broadcast_shapes(*(source.shape for source in sources)) != target.shape:
        return None
    kinds = {operand.dtype.kind for operand in operands.values()}
    if not _is_selection_predicate(tree, next(iter(kinds)) if len(kinds) == 1 else "mixed"):
        return None
    policy = blosc2.jit_config.execution_options()
    if _unsupported_compiler_options(policy):
        return None
    order = getattr(expr, "_order", None)
    if order:
        keys = [order] if isinstance(order, str) else order
        if (
            type(keys) not in (tuple, list)
            or not target.dtype.names
            or any(type(k) is not str or k not in target.dtype.names for k in keys)
            or len(keys) != len(set(keys))
        ):
            return None
    indices = getattr(expr, "_indices", False)
    if target.ndim > 1 and (indices or order):
        return None
    getitem = options.get("_getitem", False)
    # Indexed argsort consults its coordinate cache before planning, including after a reopen.
    if options.get("_use_index", True) and (
        (indices and order is None and any(source.indexes for source in sources))
        or indexing.will_use_index(expr)
    ):
        return None
    cacheable = (
        target.ndim == 1
        and len(sources) == 1
        and fields[0] is None
        and sources[0] is target
        and not indices
        and not order
        and options.get("_use_index", True)
    )
    cache_tokens = [indexing.SELF_TARGET_NAME]
    storage = {k: v for k, v in options.items() if not k.startswith("_")}
    if cacheable:
        with target._handle_lock:
            cached = indexing.get_cached_coords(target, expr.expression, cache_tokens, None)
            if cached is not None:
                plan = indexing.IndexPlan(
                    usable=True, reason="cache-hit", base=target, exact_positions=cached
                )
                values = indexing.evaluate_full_query(expr._where_args, plan)
                expr._native_execution_report = {"route": "cached-selection", "selected_items": len(cached)}
                return values if getitem else blosc2.asarray(values, **storage)
    positions = indices or bool(order) or (getitem and target.ndim == 1)
    dt = np.dtype("int64") if positions else target.dtype
    grid = (math.prod(target.chunks),) if positions else options.get("chunks") or (math.prod(target.chunks),)
    blocks = None if positions else options.get("blocks")
    grid, blocks = blosc2.compute_chunks_blocks((target.size,), grid, blocks, dt)
    remaining = 64 * 1024**2 - sum(a.schunk.chunksize for a in sources) - grid[0] * dt.itemsize
    if not positions:
        remaining -= target.schunk.chunksize
    if remaining < 0:
        return None
    cache_key = _native_plan_cache_key(expr, jit, options)
    cache_key = (cache_key, tuple(operands), backend, accuracy) if cache_key is not None else None
    prepared = getattr(expr, "_prepared_selection", None)
    try:
        if cache_key is not None and prepared is not None and prepared[0] == cache_key:
            schedule = prepared[1]
        else:
            adapter = GraphAdapter({}, input_dtypes={name: value.dtype for name, value in operands.items()})
            root = adapter.visit(tree)
            plan = _compile_reduction_plan(
                adapter, root, jit, backend, accuracy or policy["fp_accuracy"], policy["math_backend"]
            )
            if not native_weak_scalars_eligible(plan, expr.expression, operands):
                return None
            schedule = plan.specialize(
                {name: (value.dtype, value.shape) for name, value in operands.items()}, tile_items=0
            )
            if cache_key is not None:
                expr._prepared_selection = cache_key, schedule
    except blosc2.MenudetError as error:
        if error.status not in {"invalid_signature", "invalid_source", "unsupported"}:
            raise
        return None
    except NotImplementedError:
        return None
    # Finish reading the source before opening any user-supplied output path.
    transient = {} if positions else {k: v for k, v in storage.items() if k in {"cparams", "dparams"}}
    dest = blosc2.empty((0,), dtype=dt, chunks=grid, blocks=blocks, **transient)
    matched = None
    if cacheable and not positions:
        # Keep at most one eighth of the reader budget for opportunistic cache coordinates.
        matched = np.empty(min(target.size, remaining // 64), dtype=np.int64)
    with blosc2.blosc2_ext.HandleLocks([*sources, target, dest]):
        report = schedule._native.select(sources, fields, target, dest, positions, matched)
        if not report:
            return None
        if matched is not None and dest.size <= matched.size:
            indexing.store_cached_coords(target, expr.expression, cache_tokens, None, matched[: dest.size])
        elif getitem and cacheable:
            indexing.store_cached_coords(target, expr.expression, cache_tokens, None, dest[:])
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
            keys = [order] if isinstance(order, str) else list(order)
            records = target[coords]
            ordered = coords[np.lexsort(tuple(records[k] for k in reversed(keys)))]
        coords = ordered
    if not getitem and not indices:
        from .ndarray import materialize_ordered_rows

        return materialize_ordered_rows(target, coords, storage)
    result = coords if indices else target[coords] if len(coords) else np.empty(0, dtype=target.dtype)
    return result if getitem else blosc2.asarray(result, **storage)


def count_nonzero_field_if_eligible(field, axis):
    import blosc2

    from .resident_execution import typed_storage_inputs_eligible

    policy = blosc2.jit_config.execution_options()
    if (
        policy["jit_backend"] not in {None, "cc", "tcc"}
        or _unsupported_compiler_options(policy)
        or field.dtype.kind not in "biuf"
        or field.dtype.itemsize not in (1, 2, 4, 8)
        or (field.dtype.kind == "f" and field.dtype.itemsize < 4)
        or not field.dtype.isnative
        or not typed_storage_inputs_eligible({"x": field.ndarr})
        or not getattr(blosc2.blosc2_ext, "_field_source_available", lambda: False)()
    ):
        return None
    axes = () if axis is None else (axis,) if type(axis) is int else axis
    if type(axes) is not tuple or any(
        type(a) is not int or not -len(field.shape) <= a < len(field.shape) for a in axes
    ):
        return None
    if len({a % len(field.shape) for a in axes}) != len(axes):
        return None
    adapter = GraphAdapter({}, input_dtypes={"x": field.dtype})
    mapped = adapter.visit(ast.parse("x != 0", mode="eval").body)
    root = adapter.reduction("sum", mapped, {"axis": axis, "dtype": np.intp})
    try:
        plan = _compile_reduction_plan(
            adapter,
            root,
            policy["jit"],
            policy["jit_backend"],
            policy["fp_accuracy"],
            policy["math_backend"],
        )
        schedule = plan.specialize({"x": (field.dtype, field.shape)}, tile_items=0)
    except blosc2.MenudetError as error:
        if error.status not in {"invalid_signature", "invalid_source", "unsupported"}:
            raise
        return None
    except NotImplementedError:
        return None
    result = blosc2.blosc2_ext._execute_field_schedule(schedule, field.ndarr, field.field)
    if result is None:
        return None
    values, report = result
    translate_statistical_fp_flags(report["fp_flags"], "count_nonzero")
    return values


def _saturating_mean_available(dtype):
    import blosc2

    return (
        dtype in (np.dtype("float32"), np.dtype("float64"))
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


def _complex_reduction_eligible(expr, dtype):
    import blosc2

    if (
        expr.dtype.kind != "c"
        or not expr.dtype.isnative
        or (dtype is not None and np.dtype(dtype) != expr.dtype)
        or blosc2.IS_WASM
        or not getattr(blosc2.blosc2_ext, "_b2nd_exec_complex_reductions_available", lambda: False)()
    ):
        return False
    root = expression_syntax(expr.expression)[0].body
    if isinstance(root, ast.Name):
        return len(expr.operands) == 1 and type(expr.operands.get(root.id)) in (np.ndarray, blosc2.NDArray)
    functions = {"conj"}
    if getattr(blosc2.blosc2_ext, "_b2nd_exec_complex_exp_available", lambda: False)():
        functions.add("exp")
    return (
        getattr(blosc2.blosc2_ext, "_b2nd_exec_mapped_complex_available", lambda: False)()
        and all(
            (type(value) in (np.ndarray, blosc2.NDArray) or isinstance(value, np.complexfloating))
            and value.dtype == expr.dtype
            for value in expr.operands.values()
        )
        and all(
            isinstance(
                node,
                (
                    ast.Name,
                    ast.Load,
                    ast.UnaryOp,
                    ast.UAdd,
                    ast.USub,
                    ast.BinOp,
                    ast.Add,
                    ast.Sub,
                    ast.Mult,
                    ast.Div,
                ),
            )
            or (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in functions
                and len(node.args) == 1
                and not node.keywords
            )
            for node in ast.walk(root)
        )
    )


def _complex_map_operands(operands):
    # Bind scalar components at their declared precision, including signed zeros.
    return {k: np.asarray(v) if isinstance(v, np.complexfloating) else v for k, v in operands.items()}


def _sequential_callback_source(inputs):
    import blosc2

    from .resident_execution import typed_storage_inputs_eligible

    if len(inputs) != 1 or not getattr(blosc2.blosc2_ext, "_reduction_sources_available", lambda: False)():
        return False
    source = next(iter(inputs.values()))
    return (
        type(source) is blosc2.NDArray
        and source.ndim == 1
        and source.dtype.isnative
        and source.schunk.chunksize <= 64 * 1024**2
        and (
            source.schunk._has_postfilter
            or (
                bool(blosc2.ucodecs_registry or blosc2.ufilters_registry)
                and not typed_storage_inputs_eligible(inputs)
            )
        )
    )


def compute_native_statistics_if_eligible(  # noqa: C901 -- admission preserves public dtype and warning policies
    expr, *, operation, axis, dtype, ddof=0, keepdims, fp_accuracy, execution_kwargs, where=None, out=None
):
    """Submit a whole-domain statistical reduction to C-Blosc2."""
    import blosc2

    from .lazyexpr import _jit_from_env

    policy = blosc2.jit_config.execution_options()
    jit, backend = _jit_from_env(
        execution_kwargs.get("jit", policy["jit"]),
        execution_kwargs.get("jit_backend", policy["jit_backend"]),
    )
    accuracy = policy["fp_accuracy"] if fp_accuracy is None else fp_accuracy
    requested = np.dtype(dtype) if dtype is not None else None
    change_precision = operation == "mean" and _complex_precision_change(expr.dtype, requested)
    complex_mean = (
        operation == "mean"
        and _complex_reduction_eligible(expr, None if change_precision else dtype)
        and type(where) in (type(None), np.ndarray, blosc2.NDArray)
    )
    saturating_mean = operation == "mean" and _saturating_mean_available(expr.dtype)
    integer_mean = (
        operation == "mean"
        and requested is not None
        and requested.kind in "iu"
        and requested.isnative
        and (
            where is None
            or getattr(blosc2.blosc2_ext, "_b2nd_exec_masked_integer_mean_available", lambda: False)()
        )
        and (expr.dtype.kind in "biu" or saturating_mean)
        and getattr(blosc2.blosc2_ext, "_b2nd_exec_integer_mean_available", lambda: False)()
    )
    if (
        _NUMPY_VALUE_PROMOTION
        or type(expr) is not blosc2.LazyExpr
        or (
            operation == "mean"
            and not getattr(blosc2.blosc2_ext, "_b2nd_exec_mean_available", lambda: False)()
        )
        or (axis is not None and type(axis) not in (int, tuple))
        or (
            where is not None
            and (
                type(where) not in (np.ndarray, blosc2.NDArray, blosc2.LazyExpr)
                or where.dtype != np.dtype("bool")
                or (
                    type(where) is blosc2.LazyExpr
                    and (
                        not getattr(
                            blosc2.blosc2_ext, "_b2nd_exec_expression_mask_available", lambda: False
                        )()
                        or any(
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
                or not getattr(blosc2.blosc2_ext, "_b2nd_exec_masked_statistics_available", lambda: False)()
            )
        )
        or (
            requested is not None
            and not integer_mean
            and not complex_mean
            and requested not in (np.dtype("float32"), np.dtype("float64"))
        )
        or (not complex_mean and expr.dtype.kind not in "biuf")
        or execution_kwargs.get("_require_native") is False
        or backend not in {None, "cc", "tcc"}
        or not isinstance(accuracy, blosc2.FPAccuracy)
        or _unsupported_compiler_options(policy)
        or execution_kwargs.keys() - {"jit", "jit_backend", "math_backend", "_require_native"}
        or any(hasattr(expr, name) for name in ("_where_args", "_indices", "_order", "_output"))
        or getattr(expr, "_eval_kwargs", None) is not None
        or not isinstance(ddof, (int, float, np.integer, np.floating))
        or not math.isfinite(ddof)
        or (ddof < 0 and not blosc2.blosc2_ext._b2nd_exec_signed_ddof_available())
        or not _native_first_syntax(expr.expression)
        or (
            not complex_mean
            and not all(_native_first_operand(value, allow_empty=True) for value in expr.operands.values())
        )
        or not any(type(value) in (np.ndarray, blosc2.NDArray) for value in expr.operands.values())
    ):
        return None
    axes = tuple(range(expr.ndim)) if axis is None else (axis,) if type(axis) is int else axis
    if any(type(a) is not int or not -expr.ndim <= a < expr.ndim for a in axes) or len(
        {a % expr.ndim for a in axes}
    ) != len(axes):
        return None
    count = math.prod(expr.shape[a] for a in axes)
    empty_masked = count == 0 and where is not None
    if count == 0:
        if where is not None and np.broadcast_shapes(expr.shape, where.shape) != expr.shape:
            return None
        if where is None or len(axes) == expr.ndim:
            raise ValueError("mean of an empty array is not defined")
        if not getattr(blosc2.blosc2_ext, "_empty_masked_statistics_available", lambda: False)() or ddof:
            return None
        # The historical masked denominator drops its reduced axes, including with keepdims.
        normalized = {a % expr.ndim for a in axes}
        kept = tuple(1 if i in normalized else n for i, n in enumerate(expr.shape))
        squeezed = tuple(n for i, n in enumerate(expr.shape) if i not in normalized)
        if (keepdims or operation != "mean") and np.broadcast_shapes(kept, squeezed) != kept:
            return None
    degenerate = ddof >= count and operation in {"std", "var"} and where is None
    if count > 2**53 or (
        not empty_masked
        and ddof >= count
        and not (
            degenerate
            and not blosc2.IS_WASM
            and getattr(blosc2.blosc2_ext, "_b2nd_exec_degenerate_ddof_available", lambda: False)()
        )
    ):
        return None
    from .resident_execution import typed_storage_inputs_eligible

    callback_source = where is None and _sequential_callback_source(expr.operands)
    if (
        not callback_source
        and any(type(value) is blosc2.NDArray for value in expr.operands.values())
        and not typed_storage_inputs_eligible(
            {
                name: value
                for name, value in expr.operands.items()
                if type(value) in (np.ndarray, blosc2.NDArray)
            }
        )
    ):
        return None
    adapter = GraphAdapter(_complex_map_operands(expr.operands) if complex_mean else dict(expr.operands))
    tree = ast.parse(expr.expression, mode="eval")
    if any(
        isinstance(node, ast.Name)
        and node.id not in expr.operands
        and node.id not in NATIVE_ELEMENTWISE_CALLS
        for node in ast.walk(tree)
    ):
        return None
    root = adapter.visit(
        ast.parse(normalize_native_arithmetic(expr.expression, expr.operands), mode="eval").body
    )
    mask = None
    if where is not None:
        if np.broadcast_shapes(expr.shape, where.shape) != expr.shape or (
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
        if plan.info()["executor"] != "c-blosc2":
            return None
        schedule = plan.specialize(
            {name: (value.dtype, value.shape) for name, value in adapter.arrays.items()}
        )
    except NotImplementedError:
        return None
    except blosc2.MenudetError as error:
        if error.status not in {"invalid_signature", "invalid_source", "unsupported"}:
            raise
        return None
    callback_out = _has_output_callback(out)
    stage_out = callback_out or (out is not None and (callback_source or empty_masked))
    if out is not None and (
        type(out) not in (np.ndarray, blosc2.NDArray)
        or out.shape != schedule.info()["shape"]
        or out.dtype != schedule.info()["dtype"]
        or (
            type(out) is blosc2.NDArray
            and not stage_out
            and not schedule.admit_array_output(adapter.arrays, out)
        )
        or (
            type(out) is np.ndarray
            and not out.flags.c_contiguous
            and any(type(value) is blosc2.NDArray for value in adapter.arrays.values())
            and not getattr(
                blosc2.blosc2_ext, "_b2nd_exec_strided_storage_output_available", lambda: False
            )()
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
        with _checked_output_scratch(out) as scratch:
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
            expr, (plan, adapter.arrays, True), out, saturating_mean=integer_mean and saturating_mean
        )
    # Execution failures propagate: never replay after the native request starts.
    with _checked_output_scratch(out if stage_out else None) as scratch:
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
def _checked_output_scratch(out):
    if out is None or out.nbytes <= _CHECKED_OUTPUT_STAGING_BYTES:
        yield None
        return
    with tempfile.TemporaryFile() as staging:
        yield np.memmap(staging, mode="w+", shape=out.shape, dtype=out.dtype).view(np.ndarray)


def _mean_with_deferred_output(expr, prepared, out, *, saturating_mean):
    import blosc2

    # Empty groups can raise during division. Publish out after the warning handler succeeds.
    with _checked_output_scratch(out) as scratch:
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
    check_reopened_output(expr.operands, output)
    math_backend = options.pop("math_backend", policy["math_backend"])
    jit, backend = _jit_from_env(
        options.pop("jit", policy["jit"]), options.pop("jit_backend", policy["jit_backend"])
    )
    accuracy = policy["fp_accuracy"] if fp_accuracy is None else fp_accuracy
    change_precision = _complex_precision_change(expr.dtype, dtype, scan=True)
    complex_scan = _complex_reduction_eligible(expr, None if change_precision else dtype)
    if (
        _NUMPY_VALUE_PROMOTION
        or not getattr(blosc2.blosc2_ext, "_b2nd_exec_scan_available", lambda: False)()
        or type(expr) is not blosc2.LazyExpr
        or (not complex_scan and expr.dtype.kind not in "biuf")
        or not (0 if flatten else 1) <= expr.ndim <= 16
        or (
            blosc2.IS_WASM
            and (expr.dtype.kind == "f" or (dtype is not None and np.dtype(dtype).kind == "f"))
            and any(mode != "ignore" for mode in np.geterr().values())
            and (
                not isinstance(expression_syntax(expr.expression)[0].body, ast.Name)
                or expr.dtype not in (np.dtype("float32"), np.dtype("float64"))
                or (dtype is not None and np.dtype(dtype) != expr.dtype)
                or _numpy_scan_signals(expr.dtype, operation == "cumulative_prod")
            )
        )
        or options.pop("_require_native", None) is False
        or options
        or backend not in {None, "cc", "tcc"}
        or not isinstance(accuracy, blosc2.FPAccuracy)
        or _unsupported_compiler_options(policy)
        or any(hasattr(expr, name) for name in ("_where_args", "_indices", "_order", "_output"))
        or getattr(expr, "_eval_kwargs", None) is not None
        or not _native_first_syntax(expr.expression)
        or (
            not complex_scan
            and not all(_native_first_operand(value, allow_empty=True) for value in expr.operands.values())
        )
    ):
        return None
    if axis is None and expr.ndim != 1 and not flatten:
        return None
    try:
        axis = None if axis is None and flatten else 0 if axis is None else operator.index(axis)
    except TypeError:
        return None
    if axis is not None and not -expr.ndim <= axis < expr.ndim:
        raise np.exceptions.AxisError(axis, expr.ndim)
    if (
        dtype is not None
        and not complex_scan
        and (np.dtype(dtype).name not in TYPED_RESIDENT_DTYPES or not np.dtype(dtype).isnative)
    ):
        return None
    if (
        dtype is None
        and np.dtype(np.intp).itemsize == 4
        and expr.dtype.kind in "biu"
        and expr.dtype.itemsize < 8
    ):
        dtype = "uint32" if expr.dtype.kind == "u" else "int32"
    if not _sequential_callback_source(expr.operands) and not typed_storage_inputs_eligible(
        {name: value for name, value in expr.operands.items() if type(value) in (np.ndarray, blosc2.NDArray)}
    ):
        return None
    adapter = GraphAdapter(_complex_map_operands(expr.operands) if complex_scan else expr.operands)
    tree = ast.parse(normalize_native_arithmetic(expr.expression, expr.operands), mode="eval")
    try:
        root = adapter.visit(tree.body)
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
        if not complex_scan and not native_weak_scalars_eligible(plan, expr.expression, expr.operands):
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

    callback_output = _has_output_callback(output)
    callback_source = output is not None and _sequential_callback_source(inputs)
    if (callback_output or callback_source) and type(output) is blosc2.NDArray:
        blosc2.blosc2_ext.check_access_mode(output.schunk.urlpath, output.schunk.mode)
    deferred_output = callback_output or (
        output is not None and (callback_source or (expr.dtype.kind == "c" and not plan.info()["identity"]))
    )
    if output is not None and (
        type(output) not in (np.ndarray, blosc2.NDArray)
        or output.shape != schedule.info()["shape"]
        or output.dtype != schedule.info()["dtype"]
        or (type(output) is np.ndarray and not output.flags.writeable)
        or (
            type(output) is blosc2.NDArray
            and not callback_output
            and not callback_source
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
        return None
    expr.__dict__.pop("_native_execution_report", None)
    with _checked_output_scratch(output if deferred_output else checked_out) as scratch:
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
    ops = report.get("complex_map_ops", 0)
    flags = report.get("complex_map_flags", 0)
    labels = (None, "add", "subtract", "multiply", "negative", "positive", "conjugate", "divide", "exp")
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


def compute_prefilter_moments_if_eligible(
    expr, *, axis, dtype, ddof, keepdims, stddev, fp_accuracy, execution_kwargs
):
    """Single decode pass for full-domain floating variance/standard deviation.

    Miniexpr owns centered block moments, merging, and finalization. Explicit
    accuracy/backend requests retain their established implementation.
    """
    import blosc2

    from .lazyexpr import _jit_from_env

    policy = blosc2.jit_config.execution_options()
    jit, backend = _jit_from_env(
        execution_kwargs.get("jit", policy["jit"]),
        execution_kwargs.get("jit_backend", policy["jit_backend"]),
    )
    if (
        _NUMPY_VALUE_PROMOTION
        or blosc2.IS_WASM
        or backend is not None
        or fp_accuracy is not None
        or policy["fp_accuracy"] != blosc2.FPAccuracy.DEFAULT
        or execution_kwargs.keys() - {"jit", "jit_backend"}
        or not getattr(blosc2.blosc2_ext, "menudet_moments_available", lambda: False)()
        or type(expr) is not blosc2.LazyExpr
        or any(hasattr(expr, name) for name in ("_where_args", "_indices", "_order", "_output"))
        or getattr(expr, "_eval_kwargs", None) is not None
        or not (axis is None or (type(axis) is int and axis in (0, -1)))
        or not isinstance(ddof, (int, float, np.integer, np.floating))
        or not math.isfinite(ddof)
    ):
        return None
    values = tuple(expr.operands.values())
    first = next((value for value in values if type(value) is blosc2.NDArray), None)
    if (
        first is None
        or first.ndim != 1
        or first.size < MINIMUM_COMPRESSED_GRAPH_ITEMS
        or first.size > 2**53
        or first.size <= ddof
        or first.chunks[0] % first.blocks[0]
        or first.blocks[0] > 65536
        or expr.dtype not in (np.dtype("float32"), np.dtype("float64"))
        or (dtype is not None and np.dtype(dtype) != expr.dtype)
    ):
        return None
    blocks_per_chunk = first.chunks[0] // first.blocks[0]
    if blocks_per_chunk * 32 > 1024 * 1024:
        return None
    if any(
        type(value) not in (blosc2.NDArray, np.ndarray)
        or value.shape != first.shape
        or value.dtype.kind != "f"
        or not value.dtype.isnative
        or (
            type(value) is blosc2.NDArray
            and (
                value.chunks != first.chunks
                or value.blocks != first.blocks
                or blosc2.blosc2_ext.reads_need_python(value)
            )
        )
        for value in values
    ) or not _native_first_syntax(expr.expression):
        return None
    try:
        plan, inputs, reduction = lower_native_graph(expr, jit=jit is not False)
        if reduction or plan.info()["stages"] != 1:
            return None
        artifact = _reduction_prefilter_artifact(plan)
    except NotImplementedError:
        return None
    except blosc2.MenudetError as error:
        if error.status not in {"invalid_signature", "invalid_source", "unsupported"}:
            raise
        return None
    if artifact is None:
        return None
    signature = artifact.descriptor_info()
    if signature["output_dtype"] != expr.dtype or set(signature["inputs"]) != set(inputs):
        return None
    if not blosc2.blosc2_ext.menudet_prefilter_inputs_eligible(
        inputs, allow_numpy=True, output_dtype=expr.dtype
    ):
        return None
    partials, report = artifact.evaluate_prefilter(
        inputs,
        _reduction_op="moments",
        _reduction_out=np.empty(4, dtype=np.float64),
        _nthreads=min(blosc2.nthreads, max(1, first.chunks[0] // 65536)),
    )
    result, flags = blosc2.blosc2_ext.menudet_combine_moments(partials, ddof, stddev, expr.dtype)
    report["fp_flags"] |= flags
    report.update(
        route="parallel-prefilter-moments",
        input_materialization_bytes=0,
    )
    expr._native_execution_report = report
    return result.reshape((1,)) if keepdims else result


def compute_prefilter_argreduce_if_eligible(  # noqa: C901 -- metadata-only admission before any reads
    expr, item, *, jit=True, jit_backend=None, fp_accuracy=None, options=None
):
    """Optional full-domain 1-D arg-extrema; numerical rules live in miniexpr."""
    options = options or {}
    reduction = options.get("_reduce_args", {})
    op = getattr(reduction.get("op"), "name", "").lower()
    if op not in {"argmin", "argmax"} or options.keys() - {"_reduce_args"}:
        return None
    import blosc2

    if (
        _NUMPY_VALUE_PROMOTION
        or blosc2.IS_WASM
        or blosc2.nthreads < 2
        or jit_backend is not None
        or fp_accuracy is not None
        or not getattr(blosc2.blosc2_ext, "menudet_shared_reduction_rules_available", lambda: False)()
        or type(expr) is not blosc2.LazyExpr
        or any(hasattr(expr, name) for name in ("_where_args", "_indices", "_order", "_output"))
        or getattr(expr, "_eval_kwargs", None) is not None
    ):
        return None
    axis = reduction.get("axis")
    if axis is not None and (not isinstance(axis, int) or axis not in (0, -1)):
        return None
    selection = item if isinstance(item, tuple) else (item,)
    if any(not isinstance(part, slice) or part != slice(None) for part in selection):
        return None
    values = tuple(expr.operands.values())
    first = next((value for value in values if type(value) is blosc2.NDArray), None)
    if first is None or first.ndim != 1 or first.size < MINIMUM_COMPRESSED_GRAPH_ITEMS:
        return None
    if first.chunks[0] % first.blocks[0] or first.blocks[0] > 65536:
        return None
    if any(
        type(value) not in (blosc2.NDArray, np.ndarray)
        or value.shape != first.shape
        or value.dtype.kind not in "biuf"
        or not value.dtype.isnative
        or (
            type(value) is blosc2.NDArray
            and (
                value.chunks != first.chunks
                or value.blocks != first.blocks
                or blosc2.blosc2_ext.reads_need_python(value)
            )
        )
        for value in values
    ):
        return None
    if not _native_first_syntax(expr.expression):
        return None
    try:
        plan, inputs, is_reduction = lower_native_graph(expr, jit=jit)
        if is_reduction or plan.info()["stages"] != 1:
            return None
        artifact = _reduction_prefilter_artifact(plan)
    except NotImplementedError:
        return None
    except blosc2.MenudetError as error:
        if error.status not in {"invalid_signature", "invalid_source", "unsupported"}:
            raise
        return None
    if artifact is None:
        return None
    signature = artifact.descriptor_info()
    dtype = signature["output_dtype"]
    if dtype.kind not in "biuf" or set(signature["inputs"]) != set(inputs):
        return None
    count = (first.size + first.blocks[0] - 1) // first.blocks[0]
    if count * (dtype.itemsize + 8) > 1024 * 1024:
        return None
    if not blosc2.blosc2_ext.menudet_prefilter_inputs_eligible(inputs, allow_numpy=True, output_dtype=dtype):
        return None
    partials = np.empty(count, dtype=dtype)
    indices = np.empty(count, dtype=np.int64)
    partials, report = artifact.evaluate_prefilter(
        inputs,
        _reduction_op="native_min" if op == "argmin" else "native_max",
        _reduction_out=partials,
        _arg_indices=indices,
    )
    result, flags = blosc2.blosc2_ext.menudet_combine_argextrema(partials, indices, op == "argmin")
    report["fp_flags"] |= flags
    report.update(
        route="parallel-prefilter-argextrema",
        reduction_buffer_bytes=partials.nbytes + indices.nbytes,
        input_materialization_bytes=0,
    )
    expr._native_execution_report = report
    return result.reshape((1,)) if reduction.get("keepdims", False) else result


def _parallel_compressed_reduction(plan, inputs, shape, tile_items):
    """Stream independent 1-D chunk regions with bounded, invocation-local readers."""
    from concurrent.futures import wait

    import blosc2

    from .resident_execution import resident_pool
    from .storage_readers import ReaderState, StorageReader

    layout = _compressed_execution_layout(plan, inputs, shape)
    if layout is None:
        return None
    first, workers, op = layout
    if op in PREFILTER_GRAPH_REDUCERS:
        reduced = _prefilter_graph_reduction(plan, inputs, shape, op, first)
        if reduced is not None:
            return reduced
    output_kind = "b" if op in TRUTH_GRAPH_REDUCERS else "f"

    class SpanReader(StorageReader):
        def __init__(self, value, start, stop):
            super().__init__(value, shape)
            self.start = start
            self.shape = (stop - start,)

        def read(self, indices):
            return super().read(indices + self.start)

    # Match tiles to compression blocks so adjacent requests do not decompress
    # the same boundary block twice. Scratch scales with tiles, never array size.
    block = first.blocks[0]
    target = max(tile_items, 65536)
    worker_tile = max(1, target // block) * block if block <= target else target
    schedules = []
    for worker in range(workers):
        start = first.schunk.nchunks * worker // workers * first.chunks[0]
        stop = min(shape[0], first.schunk.nchunks * (worker + 1) // workers * first.chunks[0])
        arrays = {
            name: value if type(value) is blosc2.NDArray else value[start:stop]
            for name, value in inputs.items()
        }
        readers = {
            name: ReaderState(SpanReader(value, start, stop))
            for name, value in inputs.items()
            if type(value) is blosc2.NDArray
        }
        metadata = {name: (value.dtype, (stop - start,)) for name, value in inputs.items()}
        schedule = plan.specialize(metadata, worker_tile)
        if schedule.info()["dtype"].kind != output_kind:
            return None
        schedules.append((schedule, arrays, readers))
    futures = []
    try:
        for schedule, arrays, readers in schedules:
            futures.append(
                resident_pool().submit(schedule.execute_sources, arrays, readers, native_spans=True)
            )
    finally:
        wait(futures)
    results, reports = zip(*(future.result() for future in futures), strict=True)
    result, report = _combine_graph_reductions(op, results, reports)
    report.update(
        route="parallel-graph-bounded-readers",
        threads=workers,
        tile_items=worker_tile,
        maximum_reader_items=max(part["maximum_reader_items"] for part in reports),
        reader_bytes=sum(part["reader_bytes"] for part in reports),
        native_decoder_contexts=sum(part["native_decoder_contexts"] for part in reports),
        input_materialization_bytes=0,
    )
    return result, report


@lru_cache(maxsize=128)
def _compressed_map_schedules(plan, shape, workers, chunk, block, units, worker_tile):
    """Reusable immutable dynamic jobs, with no input/output ownership."""
    blocks_per_chunk = (chunk + block - 1) // block

    def region_offset(unit):
        nchunk, within_chunk = divmod(unit, blocks_per_chunk)
        return min(shape[0], nchunk * chunk + within_chunk * block)

    schedules = []
    by_size = {}
    dtypes = plan.input_dtypes
    job_blocks = max(1, (units + workers * 16 - 1) // (workers * 16))
    for unit in range(0, units, job_blocks):
        start = region_offset(unit)
        stop = region_offset(min(unit + job_blocks, units))
        schedule = by_size.get(stop - start)
        if schedule is None:
            schedule = plan.specialize(
                {name: (dtype, (stop - start,)) for name, dtype in dtypes.items()}, worker_tile
            )
            if schedule.info()["shape"] != (stop - start,):
                return None
            by_size[stop - start] = schedule
        schedules.append((start, stop, schedule))
    return tuple(schedules)


def _prefilter_compressed_map(plan, inputs, workers, out):
    import blosc2

    from .storage_readers import evaluate_prefilter_numpy, storage_reader_eligible

    kernel = resident_map_kernel(plan)
    if (
        kernel is not None
        and storage_reader_eligible(kernel)
        and blosc2.blosc2_ext.menudet_prefilter_available()
        and blosc2.blosc2_ext.menudet_prefilter_inputs_eligible(inputs, allow_numpy=True)
    ):
        return evaluate_prefilter_numpy(kernel, inputs, out=out, workers=workers)
    return None


def _parallel_compressed_map(plan, inputs, shape, tile_items, out=None):
    """Prefer shared native prefilters; retain bounded readers for other layouts."""
    import blosc2

    from .resident_execution import run_dynamic
    from .storage_readers import ReaderState, StorageReader

    layout = _compressed_execution_layout(plan, inputs, shape, reduction=False)
    if layout is None:
        return None
    first, workers, _ = layout
    if tile_items == 1024:
        result = _prefilter_compressed_map(plan, inputs, workers, out)
        if result is not None:
            return result
    block = first.blocks[0]
    # Match ordinary tiles to one block; group tiny blocks so graph/kernel
    # dispatch is still amortized. The reader decodes each block directly into
    # iterator scratch, even when a tile contains multiple physical blocks.
    worker_tile = (
        max(1, (4096 + block - 1) // block) * block
        if tile_items == 1024
        else max(1, max(tile_items, 65536) // block) * block
    )

    class SpanReader(StorageReader):
        def __init__(self, value, start, stop):
            super().__init__(value, shape)
            self.start = start
            self.shape = (stop - start,)

        def read(self, indices):
            return super().read(indices + self.start)

    units = _compressed_map_blocks(first, shape[0])
    schedules = _compressed_map_schedules(plan, shape, workers, first.chunks[0], block, units, worker_tile)
    if schedules is None:
        return None
    dtype = schedules[0][2].info()["dtype"]
    if out is None:
        output = np.empty(shape, dtype=dtype)
    else:
        if type(out) is not np.ndarray or out.shape != shape or out.dtype != dtype:
            raise ValueError("Native map output shape/dtype disagree with the expression")
        if not out.flags.c_contiguous or not out.flags.aligned or not out.flags.writeable:
            raise ValueError("Native map output must be writable, aligned and C-contiguous")
        if any(type(value) is np.ndarray and np.shares_memory(out, value) for value in inputs.values()):
            raise ValueError("Native map output must not overlap an input")
        output = out

    def execute(job):
        start, stop, schedule = job
        arrays = {
            name: value if type(value) is blosc2.NDArray else value[start:stop]
            for name, value in inputs.items()
        }
        readers = {
            name: ReaderState(SpanReader(value, start, stop))
            for name, value in inputs.items()
            if type(value) is blosc2.NDArray
        }
        return schedule.execute_sources(arrays, readers, native_spans=True, out=output[start:stop])[1]

    reports = run_dynamic(schedules, workers, execute)
    report = dict(reports[0])
    for key in (
        "temporary_bytes",
        "gathered_bytes",
        "normalization_bytes",
        "zero_copy_tiles",
        "evaluated_tiles",
        "reader_bytes",
        "native_decoder_contexts",
    ):
        report[key] = sum(part[key] for part in reports)
    report["fp_flags"] = 0
    for part in reports:
        report["fp_flags"] |= part["fp_flags"]
    report.update(
        route="parallel-graph-bounded-map",
        threads=workers,
        tile_items=worker_tile,
        fp_supported=all(part["fp_supported"] for part in reports),
        maximum_reader_items=max(part["maximum_reader_items"] for part in reports),
        input_materialization_bytes=0,
        output_copy_bytes=0,
        output_zero_fill_bytes=0,
    )
    return output, report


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
        root = adapter.visit(ast.parse(graph, mode="eval").body)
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
    policy = tuple((name, options[name]) for name in ("math_backend", "fp_accuracy", "jit_backend")) + tuple(
        (key, os.environ.get(key)) for key in ("ME_SIMD_MATH_BACKEND", "ME_DSL_FP_MODE")
    )
    if jit is False:
        return policy
    return (
        policy
        + blosc2.jit_config.compiler_options_key(options)
        + tuple(
            (key, os.environ.get(key))
            for key in (
                "ME_DSL_JIT_COMPILER",
                "CC",
                "CFLAGS",
                "ME_DSL_JIT_TCC_OPTIONS",
                "ME_DSL_JIT_CACHE_DIR",
                "ME_DSL_JIT",
                "ME_DSL_JIT_LIBTCC_PATH",
            )
        )
    )


def evaluate_graph_sources(plan, inputs, *, tile_items=65536, raise_mask=0, out=None):
    """Single-region native graph reader bindings; metadata validation precedes IO."""
    import blosc2

    from .storage_readers import ReaderState, StorageReader

    if not getattr(blosc2.blosc2_ext, "native_graph_sources_available", lambda: False)():
        raise NotImplementedError("Native runtime does not support graph storage readers")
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


def _extract_weak_map_captures(artifact):
    captures = {}
    specialize_captures = True
    for constant in json.loads(artifact).get("constants", []):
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
    from . import blosc2_ext
    from .menudet_kernel import MenudetError, MenudetKernel, menudet_execution_snapshot

    del configuration  # Part of the lru_cache key for environment-sensitive JIT lookups.
    use_jit = plan.has_jit if jit is _RESIDENT_JIT_UNSET else jit
    handle = getattr(plan._handle, "resident_artifact", lambda: None)()
    if handle is not None and jit is _RESIDENT_JIT_UNSET:
        # The borrowed handle retains the plan and its validated weak-capture semantics.
        kernel = MenudetKernel.__new__(MenudetKernel)
        kernel._handle = kernel._expression_handle = handle
        kernel._artifact = kernel._expression_artifact = plan.map_json().encode("utf-8")
        kernel._info = handle.info()
        if getattr(blosc2_ext, "menudet_descriptor_available", lambda: False)():
            kernel._info.update(handle.descriptor_info())
        kernel._execution_info = menudet_execution_snapshot(
            kernel._info, {}, plan._execution_options, plan._execution_environment
        )
        kernel.graph_partitionable = bool(plan.info().get("partitionable", False))
        return kernel
    artifact = plan.map_json()
    captures, specialize_captures = _extract_weak_map_captures(artifact)
    if captures is None:
        return None

    class CaptureProof(ast.NodeTransformer):
        def visit_Name(self, node):
            return ast.copy_location(ast.Constant(captures[node.id]), node) if node.id in captures else node

        def visit_FunctionDef(self, node):
            node = self.generic_visit(node)
            node.args.args = [arg for arg in node.args.args if arg.arg not in captures]
            return node

    manifest = json.loads(artifact)
    if getattr(blosc2_ext, "MenudetArtifactHandle", None) is not None:
        return _kernel_from_graph_artifact(
            plan, artifact, manifest, specialize_captures, captures, CaptureProof, use_jit
        )
    if specialize_captures:
        tree = ast.fix_missing_locations(CaptureProof().visit(ast.parse(manifest["source"])))
        manifest["source"] = ast.unparse(tree) + "\n"
        manifest["constants"] = []
    try:
        kernel = MenudetKernel.from_json(
            json.dumps(manifest, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
            jit=use_jit,
        )
    except MenudetError as error:
        if not specialize_captures or error.status not in {"invalid_source", "invalid_signature"}:
            raise
        specialize_captures = False
        kernel = MenudetKernel.from_json(artifact, jit=use_jit)
    if not specialize_captures:
        kernel._info["source"] = ast.unparse(CaptureProof().visit(ast.parse(kernel.source)))
    kernel.graph_partitionable = bool(plan.info().get("partitionable", False))
    return kernel


def _parallel_resident_map(plan, inputs, shape, selection, out=None):
    from types import SimpleNamespace

    import blosc2

    from .resident_execution import MINIMUM_WORKER_ITEMS, evaluate_resident, evaluate_resident_if_eligible

    full_selection = not selection or all(
        isinstance(part, slice) and part.indices(size) == (0, size, 1)
        for part, size in zip(selection, shape, strict=True)
    )
    count = math.prod(shape)
    workers = min(blosc2.nthreads, 32, count // MINIMUM_WORKER_ITEMS)
    if (
        full_selection
        and not blosc2.IS_WASM
        and workers >= 2
        and plan.has_jit
        and plan.info()["stages"] == 1
        and plan.info().get("partitionable", False)
        and all(
            type(value) is np.ndarray
            and value.shape == shape
            and value.flags.c_contiguous
            and value.flags.aligned
            for value in inputs.values()
        )
        and getattr(blosc2.blosc2_ext, "menudet_resident_available", lambda: False)()
        and (
            out is None
            or (
                type(out) is np.ndarray
                and out.flags.c_contiguous
                and out.flags.aligned
                and out.flags.writeable
            )
        )
    ):
        kernel = resident_map_kernel(plan)
        if kernel is not None:
            owner_plan = plan if getattr(kernel._handle, "_owner", None) is plan._handle else None
            if owner_plan is not None or getattr(kernel, "native_partitionable", None) is True:
                values, report = _execute_resident_kernel(
                    kernel, inputs, shape, workers, out=out, plan=owner_plan
                )
            else:
                values, report = evaluate_resident(kernel, inputs, shape, workers, out=out)
            return values, {
                **report,
                "route": "parallel-resident",
                "stages": 1,
                "jit_stages": 1,
                "interpreter_stages": 0,
                "intermediate_bytes": 0,
                "normalization_bytes": 0,
            }

    if (
        not selection
        and all(type(value) is np.ndarray for value in inputs.values())
        and getattr(blosc2.blosc2_ext, "native_graph_output_available", lambda: False)()
    ):
        schedule = plan.specialize({name: (value.dtype, value.shape) for name, value in inputs.items()})
        workers = (
            min(blosc2.nthreads, 32)
            if (
                plan.partitionable
                and plan.info()["stages"] == 1
                and not blosc2.IS_WASM
                and getattr(blosc2.blosc2_ext, "menudet_resident_available", lambda: False)()
            )
            else 1
        )
        values, report = schedule.execute(inputs, out=out, workers=workers)
        return values, {
            **report,
            "route": "parallel-resident" if report["tasks"] > 1 else "native-resident",
            "threads": report["tasks"],
            "normalization_bytes": report.get("normalization_bytes", 0),
            "output_copy_bytes": 0,
        }
    if not plan.has_jit or plan.info()["stages"] != 1:
        return None
    if blosc2.nthreads < 2:
        return None
    if any(type(value) is not np.ndarray for value in inputs.values()):
        return None
    if not full_selection:
        return None
    kernel = resident_map_kernel(plan)
    if kernel is None:
        return None
    lazy = SimpleNamespace(kernel=kernel, inputs=inputs, _domain=shape)
    result = evaluate_resident_if_eligible(lazy, tuple(slice(None) for _ in shape), out=out)
    if result is None:
        return None
    values, report = result
    return values, {
        **report,
        "stages": 1,
        "jit_stages": 1,
        "interpreter_stages": 0,
        "intermediate_bytes": 0,
        "normalization_bytes": 0,
    }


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
        if category == "weak" and not math.isfinite(value):
            raise ValueError("Nonfinite plain scalar captures are not native-graph eligible")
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
        if any(node["op"] in REDUCERS and node["id"] != root for node in adapter.nodes)
        else ["numeric"],
        "nodes": adapter.nodes,
        "root": root,
        "output": {"dtype": "auto", "casting": "unsafe"},
    }
    if optimization == "aggressive":
        document["optimization"] = "aggressive"
    return document


class GraphAdapter:
    """Python syntax -> declarative nodes; no type/shape/reduction planning."""

    def __init__(self, operands, *, input_dtypes=None):
        self.operands, self.arrays, self.nodes, self.bindings = operands, {}, [], {}
        # Metadata-only restricted-expression preparation must not fabricate
        # placeholder arrays or read operand values to enter the shared lowerer.
        for name, dtype in (input_dtypes or {}).items():
            self.arrays[name] = np.dtype(dtype)
            self.bindings[name] = self.add("input", name=name, dtype=np.dtype(dtype).name)

    def add(self, op, **payload):
        index = len(self.nodes)
        self.nodes.append({"id": index, "op": op, **payload})
        return index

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

    def visit(self, node):  # noqa: C901 -- syntax dispatch, not semantic planning
        import blosc2

        if isinstance(node, ast.Name):
            if node.id in self.bindings:
                return self.bindings[node.id]
            value = self.operands[node.id]
            if type(value) in {np.ndarray, blosc2.NDArray}:
                self.arrays[node.id] = value
                result = self.add("input", name=node.id, dtype=np.dtype(value.dtype).name)
            else:
                result = self.add("constant", **scalar_descriptor(value))
            self.bindings[node.id] = result
            return result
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
            op = {ast.USub: "neg", ast.UAdd: "pos", ast.Invert: "invert", ast.Not: "not"}[type(node.op)]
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
                    isinstance(node.func.value, ast.Name) and node.func.value.id in {"np", "numpy"}
                )
                if method and name not in REDUCERS:
                    raise ValueError("Native graphs do not support arbitrary attributes or methods")
            else:
                raise ValueError("Unsupported native callable syntax")
            name = MINIEXPR_FUNCTION_ALIASES.get(name, name)
            if name in REDUCERS:
                if (method and node.args) or (not method and len(node.args) != 1):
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
                return self.reduction(name, value, options)
            if node.keywords:
                raise ValueError("Native elementwise functions do not accept keywords")
            args = [self.visit(arg) for arg in node.args]
            if name == "copy":
                if len(args) != 1:
                    raise ValueError("Native copy requires exactly one value")
                return args[0]
            if name == "where":
                return self.add("select", args=args)
            if name == "pow" and len(args) == 2:
                return self.add("pow", args=args)
            if name in {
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
            }:
                return self.add("cast", args=args, dtype=name)
            return self.add("function", args=args, name=name)
        raise ValueError(f"Unsupported native syntax: {type(node).__name__}")


def normalize_native_arithmetic(expression, operands):
    """Capture public arithmetic dtype conventions as explicit native casts."""
    import blosc2

    if "**" not in expression and "/" not in expression:
        return expression
    metadata = {
        name: np.empty((0,) * value.ndim, dtype=value.dtype) if type(value) is blosc2.NDArray else value
        for name, value in operands.items()
    }

    class ArithmeticDtypes(ast.NodeTransformer):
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
    if graph.root[0] in {"call", "method"} and graph.root[1].split(".")[-1] in SCAN_OPERATIONS:
        graph.infer_shape(operands)
    configuration = _graph_configuration(jit)
    if fp_accuracy is None:
        fp_accuracy = blosc2.jit_config.execution_options()["fp_accuracy"]
    preferred_math = preferred_expression_math(fp_accuracy)
    optimization = getattr(expr, "_optimization", "moderate")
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
    return plan, adapter.arrays, adapter.nodes[root]["op"] in REDUCERS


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
    if output is not None and (
        not getitem
        or not parallel_reductions
        or (
            plan.info()["executor"] != "c-blosc2"
            and reduction
            and any(type(value) is blosc2.NDArray for value in inputs.values())
        )
    ):
        raise ValueError("Explicit native output requires an eligible map or resident reduction")
    for key in ("_output", "out", "_eval_kwargs", "eval_kwargs", "_where_args", "_indices", "_order"):
        if key in kwargs:
            raise ValueError(f"{key} is not native-graph eligible")
    kwargs.pop("_use_index", None)
    if reduction and kwargs:
        raise ValueError("Native reductions do not accept output/storage/backend overrides")
    typed = plan.info()["executor"] == "c-blosc2"
    compressed = any(type(value) is blosc2.NDArray for value in inputs.values())
    automatic = (
        typed
        and tile_items == 1024
        and getattr(blosc2.blosc2_ext, "_b2nd_exec_automatic_schedule_available", lambda: False)()
    )
    if (
        not typed
        and tile_items == 1024
        and not reduction
        and all(type(value) is np.ndarray for value in inputs.values())
        and math.prod(expr.shape) < _MINIMUM_PARALLEL_ITEMS
    ):
        # Small resident maps avoid parallel scheduling; use fewer native tiles.
        tile_items = 65536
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
    if typed and full_selection and storage_ok and not (compressed and plan.stages > 1):
        # Hand off the whole logical domain before any compatibility helper can
        # partition it in Python or create a discarded compression destination.
        workers = max(1, blosc2.nthreads) if automatic and parallel_reductions else 1
        budget = 64 * 1024 * 1024
        tile = schedule.info()["tile_items"]
        use_pairwise = schedule.info().get("pairwise_sum", False)
        if compressed or type(output) is blosc2.NDArray:
            typed_result = schedule.execute_arrays(
                inputs, out=output, workers=workers, max_worker_scratch=budget
            )
        elif plan.stages > 1:
            # Staged execution owns separate per-stage mapped/gather budgets.
            typed_result = schedule.execute(inputs, out=output)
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
    elif (
        prepared is not None
        and reduction
        and full_selection
        and typed
        and not storage_ok
        and plan.reduction_info()["op"] in SCAN_OPERATIONS | {"mean", "var", "std"}
        and _sequential_callback_source(inputs)
    ):
        from .storage_readers import SequentialChunkReader

        arrays = inputs
        name, source = next(iter(inputs.items()))
        with source._handle_lock:
            result, report = schedule.execute_sources({name: SequentialChunkReader(source)}, out=output)
        typed_result = result, report
    elif reduction and not selection and compressed:
        streamed = (
            _parallel_compressed_reduction(plan, inputs, shape, tile_items) if parallel_reductions else None
        )
        result, report = (
            evaluate_graph_sources(plan, inputs, tile_items=max(tile_items, 65536))
            if streamed is None
            else streamed
        )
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
        }
        return result
    elif (
        not reduction
        and getitem
        and parallel_reductions
        and any(type(value) is blosc2.NDArray for value in inputs.values())
        and (
            not selection
            or all(
                isinstance(s, slice) and s.indices(n) == (0, n, 1)
                for s, n in zip(selection, shape, strict=True)
            )
        )
    ):
        streamed = _parallel_compressed_map(plan, inputs, shape, tile_items, out=output)
        if streamed is not None:
            result, report = streamed
            expr._native_execution_report = {
                **report,
                "semantic_revision": "menudet-numpy-0.1",
                "backend": "menudet-jit",
                "plan_cache": compile_plan.cache_info()._asdict(),
                "frontend": getattr(plan, "_frontend", "declarative-json"),
            }
            return result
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
        parallel = (
            _parallel_resident_map(plan, inputs, shape, selection, out=output)
            if not typed
            and not reduction
            and tile_items == 1024
            and math.prod(shape) >= _MINIMUM_PARALLEL_ITEMS
            else None
        )
        if parallel is None:
            if (
                output is not None
                and getattr(blosc2.blosc2_ext, "native_graph_output_available", lambda: False)()
            ):
                result, report = schedule.execute(arrays, out=output)
            else:
                result, report = schedule.execute(arrays)
        else:
            result, report = parallel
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
