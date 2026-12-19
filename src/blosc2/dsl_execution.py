"""Execute source-authored LazyUDF recipes using the Menudet runtime."""

import copy
import os
import re

import numpy as np

import blosc2


def _compatibility_result(udf):
    if getattr(udf, "_require_menudet", False):
        raise NotImplementedError("This @blosc2.jit kernel requires unsupported Menudet functionality")
    return


def prepare_dsl_udf(udf, storage):
    """Prepare a Menudet array and consume execution options without reading values."""
    from .dsl_kernel import SourceKernel as DSLKernel
    from .menudet_kernel import MenudetError, prepare_menudet_kernel

    if not isinstance(udf.func, DSLKernel):
        return None
    execution = blosc2.jit_config.execution_options()
    execution.update(blosc2.jit_config.pop_execution_options(storage))
    if execution["jit_backend"] == "js":
        # Explicit JS must reach the bridge, including its platform and dtype errors.
        return None
    if blosc2.IS_WASM:
        # Pyodide uses the typed interpreter: the wasm32 compiler path is not
        # part of the Python wheel's qualified runtime.
        execution["jit"] = False
        execution["jit_backend"] = None
    if (
        np.dtype(udf.dtype).kind not in "biufcSU"
        or (np.dtype(udf.dtype).kind == "f" and np.dtype(udf.dtype).itemsize not in (4, 8))
        or (np.dtype(udf.dtype).kind == "c" and np.dtype(udf.dtype).itemsize not in (8, 16))
    ):
        return _compatibility_result(udf)
    chunks, blocks = tuple(udf.chunks), tuple(udf.blocks)
    inputs, constants = {}, {}
    for name, value in zip(udf.func.input_names, udf.inputs, strict=True):
        if np.isscalar(value):
            constants[name] = value
        else:
            inputs[name] = value
    # Argument defaults have already been bound by the Python call wrapper;
    # the Menudet native grammar expects a plain parameter list.
    text = re.sub(
        r"(?m)^def ([^(]+)\([^\n]*\):",
        lambda match: f"def {match[1]}({', '.join(udf.func.input_names)}):",
        udf.func.dsl_source,
    )
    from .lazyexpr import _apply_jit_backend_pragma

    text = _apply_jit_backend_pragma(text, inputs, execution["jit_backend"])
    source = copy.copy(udf.func)
    source.dsl_source = text
    ndim = udf.ndim if re.search(r"\b(?:_flat_idx|_ndim|_[in]\d+)\b", text) else 0
    input_dtypes = {name: value.dtype for name, value in inputs.items()}
    prepare_options = {"constants": constants, "ndim": ndim, "jit": execution["jit"], "_cache_owner": udf}
    with blosc2.compute_options(**execution):
        try:
            kernel = prepare_menudet_kernel(source, input_dtypes, udf.dtype, **prepare_options)
        except MenudetError as error:
            if error.status != "binding_error" or not any(
                text in str(error)
                for text in (
                    "return cardinality",
                    "declared elementwise result disagrees with block scalar source",
                    "declared elementwise cardinality disagrees with block scalar source",
                )
            ):
                raise RuntimeError(f"Menudet compilation failed for DSL kernel: {error}") from error
            kernel = prepare_menudet_kernel(
                source, input_dtypes, udf.dtype, cardinality="block_scalar", **prepare_options
            )
    menudet_result = kernel.lazy(inputs, shape=tuple(udf.shape), partitions=blocks)
    if kernel.result_cardinality == "elementwise" and any(
        c % b for c, b in zip(chunks, blocks, strict=True)
    ):
        menudet_result._partition_chunks = chunks
    udf._native_execution_report = {"route": "menudet-lazyudf", "jit": kernel.has_jit}
    if os.environ.get("BLOSC_ME_JIT_TRACE") == "1":
        print(f"[blosc2] engine=menudet jit={execution['jit']} expr={text[:120]}")
    return menudet_result


def evaluate_dsl_udf(udf, item, *, getitem, options):
    """Return (handled, result), retaining explicit compatibility exclusions."""
    storage = dict(options)
    menudet_result = prepare_dsl_udf(udf, storage)
    if menudet_result is None:
        return False, None
    inputs = menudet_result.inputs
    if getitem:
        return True, menudet_result[item]
    output = storage.pop("_output", None)
    for key in ("dtype", "shape", "in_place", "strict_miniexpr"):
        storage.pop(key, None)
    if output is not None:
        from .lazyexpr import check_reopened_output

        check_reopened_output(inputs, output)
        if isinstance(output, blosc2.NDArray) and not any(output is value for value in inputs.values()):
            selection = menudet_result._selection(item)
            if (
                selection is not None
                and output.shape == selection[1]
                and output.dtype == menudet_result.dtype
            ):
                return True, menudet_result.compute(item=item, out=output)
        output[...] = menudet_result[item]
        return True, output
    if storage.get("chunks") is None and storage.get("blocks") is None:
        storage["chunks"] = tuple(udf.chunks)
        storage["blocks"] = tuple(udf.blocks)
    full = item is None or item is Ellipsis or (isinstance(item, tuple) and not item)
    if full:
        return True, menudet_result.compute(**storage)
    # Selection can change rank/shape; do not impose the original storage grid.
    storage.pop("chunks", None)
    storage.pop("blocks", None)
    return True, menudet_result.compute(item=item, **storage)
