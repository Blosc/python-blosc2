"""Typed map preparation and public scalar promotion rules."""

import operator
from types import SimpleNamespace

import numpy as np

from .expression_graph import _NUMPY_VALUE_PROMOTION, requires_numpy1_semantics
from .proxy_source import convert_dtype

_BINARY_OPERATIONS = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.truediv,
    "//": operator.floordiv,
    "%": operator.mod,
    "**": operator.pow,
    "<<": operator.lshift,
    ">>": operator.rshift,
    "&": operator.and_,
    "|": operator.or_,
    "^": operator.xor,
}


def binary_result_dtype(op, value1, value2):
    """Probe operation semantics without reading arrays or erasing strong scalars.

    This is the typed-route metadata bridge while the general check_dtype fixes
    are integrated. The deliberate int32/int32 division exception stays with the
    caller. A rejected probe does not suppress errors from actual evaluation.
    """
    if value2 is None:
        return None
    function = _BINARY_OPERATIONS.get(op, getattr(np, op, None)) if op is not None else None
    if not callable(function):
        return None
    both_scalars = np.isscalar(value1) and np.isscalar(value2)
    probes = []
    for value in (value1, value2):
        dtype = convert_dtype(value.dtype) if hasattr(value, "dtype") else np.asarray(value).dtype
        if dtype.kind not in "biufc":
            return None
        scalar_operand = np.isscalar(value) or (isinstance(value, np.ndarray) and value.ndim == 0)
        probes.append(value if scalar_operand and not both_scalars else np.empty(0, dtype))
    try:
        with np.errstate(all="ignore"):
            return function(*probes).dtype
    except (TypeError, ValueError, OverflowError):
        return None


def _prepare_typed_map_kernel(
    expression, operands, *, jit=None, jit_backend=None, fp_accuracy=None, optimization="moderate"
):
    """Compile a 1-stage typed map artifact from metadata only, or return None."""
    import blosc2

    from .native_graph import (
        _graph_configuration,
        configured_map_kernel,
        lower_native_graph,
        resident_map_kernel,
    )
    from .storage_readers import storage_reader_eligible

    if _NUMPY_VALUE_PROMOTION and requires_numpy1_semantics(expression, operands):
        return None
    # Opaque, half/complex/non-native inputs retain explicit NumPy semantics.
    for value in operands.values():
        if type(value) not in (blosc2.NDArray, np.ndarray) and not isinstance(value, np.generic):
            if type(value) not in (bool, int, float):
                return None
            continue
        if value.dtype.kind not in "biuf" or value.dtype == np.float16 or not value.dtype.isnative:
            return None
    stub = blosc2.LazyExpr(None)
    stub.expression, stub.operands, stub._optimization = expression, operands, optimization
    policy = blosc2.jit_config.execution_options()
    if fp_accuracy is not None:
        policy["fp_accuracy"] = fp_accuracy
    effective_jit = policy["jit"] if jit is None else jit
    configured = (
        jit_backend is not None
        or policy["fp_accuracy"] != blosc2.FPAccuracy.DEFAULT
        or any(policy[name] for name in ("compiler", "cflags", "trace", "compiler_output", "cache_dir"))
    )
    try:
        plan, inputs, reduction = lower_native_graph(
            stub,
            jit=False,
            allow_output=True,
            fp_accuracy=policy["fp_accuracy"],
        )
        if reduction or plan.stages != 1:
            return None
        kernel = (
            configured_map_kernel(
                plan,
                effective_jit,
                tuple(policy.items()),
                _graph_configuration(effective_jit),
            )
            if configured
            else resident_map_kernel(
                plan,
                jit=effective_jit,
                configuration=_graph_configuration(effective_jit),
            )
        )
        if kernel is None or not storage_reader_eligible(kernel):
            return None
        if not inputs or not all(type(value) is blosc2.NDArray for value in inputs.values()):
            return None
    except (NotImplementedError, TypeError, ValueError):
        return None
    except blosc2.MenudetError as error:
        if error.status not in {"invalid_signature", "unsupported", "invalid_source"}:
            raise
        return None
    return kernel, inputs


def _text_map(expression, operands, dtype, getitem, out, jit, options, item):
    import blosc2

    from .menudet_kernel import prepare_menudet_kernel

    first = next((v for v in operands.values() if type(v) is blosc2.NDArray), None)
    partitions = (
        first.blocks if first is not None and all(v.ndim <= first.ndim for v in operands.values()) else None
    )
    recipe = SimpleNamespace(
        dsl_source=f"def text_map({', '.join(operands)}):\n    return {expression}\n",
        __name__="text_map",
        input_names=tuple(operands),
        func=None,
    )
    try:
        kernel = prepare_menudet_kernel(recipe, {k: v.dtype for k, v in operands.items()}, dtype, jit=jit)
    except blosc2.MenudetError as error:
        if error.status in {"invalid_signature", "unsupported", "invalid_source", "binding_error"}:
            return None
        raise
    mapped = kernel.lazy(operands, partitions=partitions)
    if out is not None and (type(out) is np.ndarray or any(v is out for v in operands.values())):
        out[...] = mapped[() if item is None else item]
        return out
    if getitem and out is None:
        return mapped[() if item is None else item]
    return mapped.compute(item, **options) if out is None else mapped.compute(item, out=out)


def compute_typed_map(
    expression,
    operands,
    *,
    dtype,
    getitem,
    out,
    jit,
    jit_backend,
    options,
    fp_accuracy=None,
    candidate_blocks=None,
    prune_chunks=False,
    optimization="moderate",
    item=None,
):
    """Bind the compiled map before executing any chunk reads or writes."""
    import blosc2

    from .resident_execution import typed_storage_inputs_eligible
    from .storage_readers import compute_storage_if_eligible

    # Fixed-width text kernels require their logical groups, including on NumPy
    # 1.26 where there is no string addition ufunc.
    if (
        candidate_blocks is None
        and not prune_chunks
        and all(type(v) in (blosc2.NDArray, np.ndarray) and v.dtype.isnative for v in operands.values())
        and any(v.dtype.kind in "SU" for v in operands.values())
        and (out is None or type(out) in (np.ndarray, blosc2.NDArray))
    ):
        return _text_map(expression, operands, dtype, getitem, out, jit, options, item)
    if item is not None or getitem or type(out) is np.ndarray or candidate_blocks is None:
        return None

    prepared = _prepare_typed_map_kernel(
        expression,
        operands,
        jit=jit,
        jit_backend=jit_backend,
        fp_accuracy=fp_accuracy,
        optimization=optimization,
    )
    if prepared is None:
        return None
    kernel, inputs = prepared
    if kernel.output_dtype != np.dtype(dtype) or not typed_storage_inputs_eligible(inputs):
        return None
    first = next(iter(inputs.values()))
    if any(v.shape != first.shape for v in inputs.values()):
        return None
    if first.ndim != 1:
        return None
    for key in ("chunks", "blocks"):
        grid = getattr(first, key)
        if (options.get(key) is not None and tuple(options[key]) != grid) or (
            out is not None and getattr(out, key, None) != grid
        ):
            return None
    candidate_blocks = np.asarray(candidate_blocks, dtype=np.uint8)
    blocks_per_chunk = -(-first.chunks[0] // first.blocks[0])
    if candidate_blocks.ndim != 1 or candidate_blocks.size < first.schunk.nchunks * blocks_per_chunk:
        raise ValueError("Invalid candidate block mask for the chunk/block grid")
    lazy = SimpleNamespace(kernel=kernel, inputs=inputs, shape=first.shape, dtype=dtype)
    result = compute_storage_if_eligible(
        lazy, {**options, "out": out}, candidate_blocks=candidate_blocks, prune_chunks=prune_chunks
    )
    return None if result is None else result[0]
