"""Bind proven lane-local kernels to C-Blosc2 scheduling."""

import numpy as np


def typed_storage_inputs_eligible(inputs):
    """Metadata-only check matching C-Blosc2 storage_validate constraints."""
    import blosc2

    if not inputs:
        return False
    max_codec = blosc2.Codec.BLIZZ.value
    # Mirror the native input-decoder capability set, not filter numbering.
    # BYTEDELTA is bundled and block-local despite having a plugin-range ID.
    supported_filters = {
        blosc2.Filter.NOFILTER.value,
        blosc2.Filter.SHUFFLE.value,
        blosc2.Filter.BITSHUFFLE.value,
        blosc2.Filter.DELTA.value,
        blosc2.Filter.TRUNC_PREC.value,
        blosc2.Filter.BYTEDELTA.value,
    }
    for value in inputs.values():
        if type(value) is np.ndarray:
            continue
        if type(value) is not blosc2.NDArray:
            return False
        if not value.dtype.isnative or value.schunk._has_postfilter:
            return False
        cparams = value.schunk.cparams
        codec = getattr(cparams.codec, "value", cparams.codec)
        if codec > max_codec:
            return False
        if any(getattr(flt, "value", flt) not in supported_filters for flt in cparams.filters):
            return False
    return True


def prepare_kernel_schedule(kernel, inputs, *, selections=None):
    """Borrow an already compiled lane-local kernel, without recompiling its policy.

    Context, reductions and nonnumeric contracts retain logical-partition
    traversal; their groups must never be redefined as whole-domain map tiles.
    """
    from .storage_readers import storage_reader_eligible
    from .typed_graph import TypedGraphSchedule

    if not storage_reader_eligible(kernel) or kernel.native_partitionable is not True:
        return None
    handle = kernel._cblosc2_handle()
    if handle is None:
        return None
    native_plan = handle.typed_plan()
    names = tuple(kernel.input_dtypes)
    native = native_plan.specialize(
        tuple(
            (inputs[name].dtype, selections[name][1] if selections else inputs[name].shape) for name in names
        ),
        0,
        64 * 1024 * 1024,
    )
    info = native_plan.info()
    info.update(stages=1, inferred_dtype=kernel.output_dtype)
    geometry = native.info()
    return TypedGraphSchedule(
        native, names, geometry["shape"], geometry["output_shape"], info, automatic=True
    )
