"""Native Menudet kernels over immutable logical partitions, independent of storage tiles."""

from math import prod

import numpy as np

import blosc2
from blosc2.lazyexpr import LazyArray


def menudet_from_lazyudf(obj):
    """Preflight a newly authored Menudet recipe without executing it or touching storage."""
    from blosc2.dsl_kernel import SourceKernel as DSLKernel
    from blosc2.menudet_kernel import MenudetError, prepare_menudet_kernel

    if not isinstance(obj.func, DSLKernel):
        raise TypeError("Python LazyUDF cannot be persisted; use @blosc2.menudet or MenudetKernel.lazy")
    schunk = getattr(obj, "schunk", None)
    if getattr(obj, "_legacy_source_recipe", False) or (
        schunk is not None
        and (schunk.meta.get("LazyArray") is not None or schunk.meta.get("b2o", {}).get("kind") == "lazyudf")
    ):
        raise TypeError(
            "Persisting legacy source-backed LazyUDF is unsupported; reauthor with @blosc2.menudet"
        )
    inputs, constants = {}, {}
    for name, value in obj.inputs_dict.items():
        if np.isscalar(value):
            constants[name] = value
        else:
            inputs[name] = value
    shape = tuple(int(n) for n in obj.shape)
    partitions = tuple(int(n) for n in obj.blocks)
    chunks = tuple(int(n) for n in obj.chunks)
    if any(c % b for c, b in zip(chunks, partitions, strict=True)):
        raise ValueError(
            "LazyUDF chunk boundaries split its logical block grid; use MenudetKernel.lazy "
            "with explicit partitions"
        )
    try:
        kernel = prepare_menudet_kernel(
            obj.func,
            {name: value.dtype for name, value in inputs.items()},
            obj.dtype,
            constants=constants,
            ndim=len(shape),
            cardinality="elementwise",
        )
    except MenudetError as error:
        if "return cardinality" in str(error):
            raise ValueError(
                "LazyUDF declares elementwise shape but the kernel returns a block scalar; "
                "use @menudet(cardinality='block_scalar') with explicit partitions"
            ) from error
        raise
    menudet_result = MenudetLazyArray(kernel, inputs, shape=shape, partitions=partitions)
    menudet_result._set_user_vlmeta(obj._get_user_vlmeta(), sync=False)
    return menudet_result


class MenudetLazyArray(LazyArray):
    def __init__(self, kernel, inputs, *, shape=None, partitions=None):
        self.kernel = kernel
        self.inputs = dict(inputs)
        input_dtypes = kernel.input_dtypes
        if self.inputs.keys() != input_dtypes.keys():
            raise ValueError("Menudet input names disagree with native signature")
        if shape is None:
            if not self.inputs:
                raise ValueError("Constant-only Menudet arrays require shape")
            shape = np.broadcast_shapes(*(value.shape for value in self.inputs.values()))
        self._domain = tuple(shape)
        if any(type(n) is not int or not 0 <= n <= np.iinfo(np.int64).max for n in self._domain):
            raise ValueError("Logical shape must contain nonnegative integers")
        if kernel.context_ndim and kernel.context_ndim != len(self._domain):
            raise ValueError("Artifact context rank disagrees with logical domain")
        for name, value in self.inputs.items():
            if (
                value.shape != self._domain
                and np.broadcast_shapes(value.shape, self._domain) != self._domain
            ) or np.dtype(value.dtype).newbyteorder("=") != input_dtypes[name]:
                raise ValueError(
                    "Menudet operands must broadcast to the logical domain and match native dtype"
                )
        self._partitions = tuple(partitions if partitions is not None else (max(n, 1) for n in self._domain))
        if len(self._partitions) != len(self._domain) or any(
            type(n) is not int or n <= 0 for n in self._partitions
        ):
            raise ValueError("Logical partitions must have matching rank and positive extents")
        if prod(self._partitions) > 2147483647:
            raise ValueError("Logical partition exceeds the native lane limit")
        self._grid = tuple((n + p - 1) // p for n, p in zip(self._domain, self._partitions, strict=True))
        self._shape = self._grid if kernel.result_cardinality == "block_scalar" else self._domain

    @property
    def shape(self):
        return self._shape

    @property
    def ndim(self):
        return len(self._shape)

    @property
    def dtype(self):
        return self.kernel.output_dtype

    @property
    def nbytes(self):
        return prod(self.shape) * self.dtype.itemsize

    @property
    def partitions(self):
        return self._partitions

    @property
    def chunks(self):
        return tuple(max(n, 1) for n in self.shape)

    @property
    def blocks(self):
        return self.chunks

    def _selection(self, item):
        if item is None:
            item = ()
        elif not isinstance(item, tuple):
            item = (item,)
        if any(
            part is not None and part is not Ellipsis and type(part) not in (int, slice) for part in item
        ):
            return None
        if sum(part is Ellipsis for part in item) > 1:
            raise IndexError("Only one ellipsis is allowed")
        missing = len(self.shape) - sum(type(part) in (int, slice) for part in item)
        if missing < 0:
            raise IndexError("Too many indices")
        padding = (slice(None),) * missing
        if Ellipsis in item:
            pos = item.index(Ellipsis)
            item = item[:pos] + padding + item[pos + 1 :]
        else:
            item += padding
        shape, axes = [], []
        for part in item:
            if part is None:
                shape.append(1)
                continue
            size = self.shape[len(axes)]
            if type(part) is int:
                index = part + size if part < 0 else part
                if not 0 <= index < size:
                    raise IndexError("Menudet output index out of range")
                axes.append((index, index + 1, 1))
            else:
                start, stop, step = part.indices(size)
                length = len(range(start, stop, step))
                shape.append(length)
                if length < 2:
                    first = start if length else 0
                    axes.append((first, first + length, 1))
                elif step < 0:
                    axes.append((stop + 1, start + 1, step))
                else:
                    axes.append((start, stop, step))
        full = all(axis == (0, n, 1) for axis, n in zip(axes, self.shape, strict=True))
        return None if full else tuple(zip(*axes, strict=True)), tuple(shape)

    def _bind_partition_source(self, projection, target):
        handle = self.kernel._cblosc2_handle()
        if handle is None or any(type(v) not in (np.ndarray, blosc2.NDArray) for v in self.inputs.values()):
            return False
        selection = None
        if projection is not None:
            selectors = []
            for start, step, count in projection[0]:
                last = start + step * (count - 1) if count else start
                selectors.append((min(start, last), max(start, last) + bool(count), step))
            selection = tuple(zip(*selectors, strict=True))
        return handle.evaluate_partitions(
            self.inputs,
            self._domain,
            self._partitions,
            selection=selection,
            _chunk_shape=getattr(self, "_partition_chunks", None),
            _source=target,
        )

    def _cblosc2_partition_values(self, selection, output=None, *, adapters=False):
        from .storage_readers import StorageReader

        handle = self.kernel._cblosc2_handle()
        if handle is None:
            return None
        sel_arg, shape = self._selection(selection)
        inputs = {}
        for name, value in self.inputs.items():
            external = callable(getattr(value, "read", None)) and not isinstance(value, LazyArray)
            if adapters and not external:
                value = StorageReader(value, value.shape)
            elif not external and type(value) not in (np.ndarray, blosc2.NDArray):
                return None
            inputs[name] = value
        result = handle.evaluate_partitions(
            inputs,
            self._domain,
            self._partitions,
            selection=sel_arg,
            _allow_unsupported=not adapters,
            _output=output,
            _chunk_shape=getattr(self, "_partition_chunks", None),
        )
        if result is None:
            return None
        values, self._source_execution_report = result
        return values if output is not None or values.shape == shape else values.reshape(shape)

    def _partition_result(self, selection, output=None):
        values = self._cblosc2_partition_values(selection, output)
        if values is None:
            # Metadata-only rejection. C keeps the same logical groups when an
            # external reader must supply data (e.g. a Python postfilter).
            values = self._cblosc2_partition_values(selection, output, adapters=True)
        if values is None:
            raise NotImplementedError("This Menudet kernel cannot bind to C-Blosc2")
        return values

    def _mapped(self, item, shape, output=None):
        from .native_graph import _project_selections, _select_owners, _selected_source_geometry
        from .resident_execution import prepare_kernel_schedule, typed_storage_inputs_eligible

        if not typed_storage_inputs_eligible(self.inputs) or self.kernel.native_partitionable is not True:
            return None
        parts = _selected_source_geometry(self._domain, item)
        if parts is None or parts[1] != shape:
            return None
        geometry, _, kept = parts
        selections = _project_selections(self.inputs, geometry, kept)
        plan = prepare_kernel_schedule(self.kernel, self.inputs, selections=selections)
        if plan is None or plan.info()["shape"] != shape:
            return None
        owners = _select_owners(self.inputs, selections, False)
        if output is not None:
            from .native_graph import _has_output_callback

            if _has_output_callback(output) or not shape or not all(shape):
                return None
        if selections:
            result = blosc2.blosc2_ext._execute_selected_schedule(plan, owners, selections, out=output)
            if result is None:
                return None
        else:
            if output is not None and not plan.admit_array_output(owners, output):
                return None
            result = plan.execute_arrays(
                owners,
                out=output,
                workers=1 if blosc2.IS_WASM else blosc2.nthreads,
                max_worker_scratch=64 * 1024**2,
            )
        values, self._source_execution_report = result
        return values

    def _values(self, selection=None):
        geometry = self._selection(selection)
        if geometry is None:
            return self._values()[selection]
        # Only a compiler-proven lane-local map may ignore authored groups.
        if geometry == (None, self.shape):
            from .resident_execution import prepare_kernel_schedule, typed_storage_inputs_eligible

            if (
                typed_storage_inputs_eligible(self.inputs)
                and np.broadcast_shapes(*(v.shape for v in self.inputs.values())) == self._domain
            ):
                signature = tuple((name, v.dtype.str, v.shape) for name, v in self.inputs.items())
                cached = getattr(self, "_borrowed_native", None)
                if cached is None or cached[0] != signature:
                    cached = signature, prepare_kernel_schedule(self.kernel, self.inputs)
                    self._borrowed_native = cached
                if cached[1] is not None:
                    values, self._source_execution_report = cached[1].execute_arrays(
                        self.inputs,
                        workers=1 if blosc2.IS_WASM else blosc2.nthreads,
                        max_worker_scratch=64 * 1024**2,
                    )
                    return values
        elif geometry[0] is not None:
            values = self._mapped(selection, geometry[1])
            if values is not None:
                return values
        return self._partition_result(selection)

    def __getitem__(self, item):
        return self._values(item)

    def compute(self, item=None, **kwargs):
        """Write the selected result into Blosc2 storage while preserving logical groups."""
        from .lazyexpr import check_reopened_output, inherited_operand_cparams
        from .storage_readers import compute_storage_if_eligible

        geometry = self._selection(item)
        output = kwargs.get("out")
        check_reopened_output(self.inputs, output, kwargs.get("urlpath"))
        if output is not None and any(output is value for value in self.inputs.values()):
            raise ValueError("An output must not overwrite a Menudet input")
        if kwargs.get("cparams") is None and output is None:
            inherited = inherited_operand_cparams(self.inputs.values(), self.dtype)
            if inherited is not None:
                kwargs["cparams"] = inherited
        if geometry is None:
            return blosc2.asarray(self._values(item), **kwargs)
        if item is None:
            if not self.inputs:
                from .ndarray import materialize_ramp

                ramp = materialize_ramp(self, kwargs)
                if ramp is not None:
                    self._source_execution_report = {"route": "c-blosc2-generator"}
                    return ramp
            streamed = compute_storage_if_eligible(self, kwargs)
            if streamed is not None:
                result, self._source_execution_report = streamed
                return result
        shape = geometry[1]
        if output is None:
            first = next(iter(self.inputs.values()), None)
            if (
                item is None
                and type(first) is blosc2.NDArray
                and first.shape == shape
                and not kwargs.keys() & {"chunks", "blocks"}
            ):
                kwargs.update(chunks=first.chunks, blocks=first.blocks)
            output = blosc2.empty(shape, dtype=self.dtype, **kwargs)
        elif not isinstance(output, blosc2.NDArray) or output.shape != shape or output.dtype != self.dtype:
            raise ValueError("Incompatible Menudet output")
        if geometry[0] is not None:
            values = self._mapped(item, shape, output)
            if values is not None:
                return values
        return self._partition_result(item, output)

    def rechunk(self, *, chunks=None, blocks=None, **kwargs):
        """Materialize into a different storage grid, retaining logical groups."""
        return self.compute(chunks=chunks, blocks=blocks, **kwargs)

    def sort(self, order=None):
        raise NotImplementedError("Menudet sorting is not part of the kernel contract")

    def argsort(self, order=None):
        raise NotImplementedError("Menudet sorting is not part of the kernel contract")

    def save(self, urlpath=None, **kwargs):
        from blosc2.b2objects import (
            encode_b2object_payload,
            make_b2object_carrier,
            write_b2object_payload,
            write_b2object_user_vlmeta,
        )

        if urlpath is None:
            raise ValueError("A Menudet carrier requires urlpath")
        payload = encode_b2object_payload(self)  # Preflight every reference before opening destination.
        from blosc2.msgpack_utils import msgpack_packb

        msgpack_packb(payload)
        msgpack_packb(self._get_user_vlmeta())
        carrier = make_b2object_carrier("menudet", self.shape, self.dtype, urlpath=urlpath, **kwargs)
        write_b2object_payload(carrier, payload)
        write_b2object_user_vlmeta(carrier, self._get_user_vlmeta())
        self.array, self.schunk = carrier, carrier.schunk

    def to_cframe(self, **kwargs):
        from blosc2.b2objects import (
            encode_b2object_payload,
            make_b2object_carrier,
            write_b2object_payload,
            write_b2object_user_vlmeta,
        )

        payload = encode_b2object_payload(self)
        carrier = make_b2object_carrier("menudet", self.shape, self.dtype, **kwargs)
        write_b2object_payload(carrier, payload)
        write_b2object_user_vlmeta(carrier, self._get_user_vlmeta())
        return carrier.to_cframe()
