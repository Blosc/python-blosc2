"""Native Menudet kernels over immutable logical partitions, independent of storage tiles."""

from itertools import product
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

    def _cblosc2_partition_values(self, selection):
        handle = getattr(self.kernel, "_cblosc2_handle", lambda: None)()
        if handle is None:
            return None
        for value in self.inputs.values():
            if isinstance(value, (np.ndarray, blosc2.NDArray)):
                continue
            if (
                hasattr(value, "dtype")
                and hasattr(value, "shape")
                and callable(getattr(value, "read", None))
                and not isinstance(value, LazyArray)
            ):
                continue
            return None
        sel_start, sel_stop, squeeze = [], [], []
        for axis, (part, size) in enumerate(zip(selection, self.shape, strict=True)):
            if isinstance(part, int):
                index = part + size if part < 0 else part
                if not 0 <= index < size:
                    raise IndexError("Menudet output index out of range")
                sel_start.append(index)
                sel_stop.append(index + 1)
                squeeze.append(axis)
            else:
                start, stop, step = part.indices(size)
                if step != 1:
                    return None
                if stop < start:
                    stop = start
                sel_start.append(start)
                sel_stop.append(stop)
        full_sel = all(s == 0 and e == n for s, e, n in zip(sel_start, sel_stop, self.shape, strict=True))
        sel_arg = None if full_sel else (tuple(sel_start), tuple(sel_stop))
        # Admission above is metadata-only. Once execution starts, even a reader's
        # NotImplementedError must propagate without trying another executor.
        result = handle.evaluate_partitions(
            self.inputs, self._domain, self._partitions, selection=sel_arg, _allow_unsupported=True
        )
        if result is None:
            return None
        values, report = result
        self._source_execution_report = report
        return np.squeeze(values, axis=tuple(squeeze)) if squeeze else values

    def _values(self, selection=None):  # noqa: C901 -- bounded readers plus original partition/context paths
        if selection is None:
            selection = tuple(slice(None) for _ in self.shape)
        elif not isinstance(selection, tuple):
            selection = (selection,)
        if any(
            part is None or isinstance(part, bool) or not isinstance(part, (slice, int, type(Ellipsis)))
            for part in selection
        ):
            return self._values()[selection]
        if sum(part is Ellipsis for part in selection) > 1:
            raise IndexError("Only one ellipsis is allowed")
        if Ellipsis in selection:
            position = selection.index(Ellipsis)
            selection = (
                selection[:position]
                + (slice(None),) * (len(self.shape) - len(selection) + 1)
                + selection[position + 1 :]
            )
        selection += (slice(None),) * (len(self.shape) - len(selection))
        if len(selection) != len(self.shape):
            raise IndexError("Too many indices")
        # Proven lane-local numeric maps may be retiled without changing their
        # authored partitions. Everything else first uses borrowed-kernel group
        # traversal, whose metadata-only admission leaves compatibility explicit.
        if all(
            isinstance(part, slice) and part.indices(size) == (0, size, 1)
            for part, size in zip(selection, self.shape, strict=True)
        ):
            from .resident_execution import (
                MINIMUM_WORKER_ITEMS,
                prepare_kernel_schedule,
                typed_storage_inputs_eligible,
            )

            if typed_storage_inputs_eligible(self.inputs):
                workers = 1 if blosc2.IS_WASM else blosc2.nthreads
                tile = 65536  # The borrowed plan asks capable C executors for an automatic schedule.
                if not blosc2.blosc2_ext._b2nd_exec_automatic_schedule_available():
                    count = prod(self._domain)
                    workers = max(1, min(workers, 32, count // MINIMUM_WORKER_ITEMS))
                    tile = min(4096, max(1, count // workers))
                signature = (
                    tile,
                    tuple((name, value.dtype.str, value.shape) for name, value in self.inputs.items()),
                )
                cached = getattr(self, "_borrowed_native", None)
                prepared = (
                    cached[1]
                    if cached is not None and cached[0] == signature
                    else prepare_kernel_schedule(self.kernel, self.inputs, tile_items=tile)
                )
                self._borrowed_native = signature, prepared
                if prepared is not None:
                    values, report = prepared.execute_arrays(
                        self.inputs, workers=workers, max_worker_scratch=64 * 1024 * 1024
                    )
                    self._source_execution_report = report
                    return values
        partitioned = self._cblosc2_partition_values(selection)
        if partitioned is not None:
            return partitioned
        plan = getattr(self.kernel, "_resident_plan", None)
        if (
            plan is not None
            and all(part == slice(None) for part in selection)
            and all(value.shape == self._domain for value in self.inputs.values())
        ):
            from .native_graph import execute_resident, prepare_resident

            prepared = prepare_resident(
                self.kernel._resident_expression,
                self.inputs,
                jit=self.kernel.has_jit,
                cached=getattr(self, "_resident_native", None),
                plan=plan,
                explicit=True,
            )
            if prepared is not None:
                self._resident_native = prepared
                values, report = execute_resident(prepared, self.inputs)
                self._source_execution_report = {
                    **report,
                    "route": "parallel-resident" if report["tasks"] > 1 else "native-resident",
                    "threads": report["tasks"],
                    "input_buffer_bytes": 0,
                    "output_copy_bytes": 0,
                }
                return values
        from .storage_readers import evaluate_storage_if_eligible

        # Complex has no native storage shortcut yet. Use the general block
        # path, which is also the Menudet-schedule fallback on wasm32.
        complex_domain = self.kernel.output_dtype.kind == "c" or any(
            dtype.kind == "c" for dtype in self.kernel.input_dtypes.values()
        )
        streamed = None if complex_domain else evaluate_storage_if_eligible(self, selection)
        if streamed is not None:
            values, self._source_execution_report = streamed
            return values
        from .resident_execution import (
            evaluate_resident_if_eligible,
            evaluate_resident_selection_if_eligible,
        )

        selected = None if complex_domain else evaluate_resident_selection_if_eligible(self, selection)
        if selected is not None:
            values, self._source_execution_report = selected
            return values
        resident = None if complex_domain else evaluate_resident_if_eligible(self, selection)
        if resident is not None:
            values, self._source_execution_report = resident
            return values
        if (
            self.kernel.result_cardinality == "elementwise"
            and all(groups == 1 for groups in self._grid)
            and all(
                isinstance(part, slice) and part.indices(size) == (0, size, 1)
                for part, size in zip(selection, self.shape, strict=True)
            )
        ):
            # One complete original group needs neither coordinate index arrays
            # nor advanced-index copies. Keep evaluate_block (not evaluate_array):
            # block reductions and native coordinates must see that entire group.
            domain = self._domain
            dtypes = self.kernel.input_dtypes
            operands = {}
            exact = not self.kernel.context_ndim
            for name, value in self.inputs.items():
                array = np.asarray(value[()])
                if type(array) is np.ndarray and array.shape == domain and array.dtype == dtypes.get(name):
                    operands[name] = array
                else:
                    exact = False
                    operands[name] = np.broadcast_to(array, domain)
            if exact and all(
                value.dtype.isnative and value.flags.c_contiguous and value.flags.aligned
                for value in operands.values()
            ):
                return self.kernel.evaluate_block(operands, block_shape=domain, _validated=True)
            context = (
                {"logical_shape": self._domain, "block_origin": (0,) * len(self._domain)}
                if self.kernel.context_ndim
                else {}
            )
            return self.kernel.evaluate_block(operands, block_shape=self._domain, **context)
        if self.kernel.result_cardinality == "elementwise" and all(
            isinstance(part, slice) and part.indices(size)[2] == 1
            for part, size in zip(selection, self.shape, strict=True)
        ):
            return self._contiguous_values(selection)
        selected, squeeze = [], []
        for axis, (part, size) in enumerate(zip(selection, self.shape, strict=True)):
            if isinstance(part, int):
                index = part + size if part < 0 else part
                if not 0 <= index < size:
                    raise IndexError("Menudet output index out of range")
                selected.append(np.array([index], dtype=np.intp))
                squeeze.append(axis)
            else:
                selected.append(np.arange(*part.indices(size), dtype=np.intp))
        result = np.empty(tuple(len(indices) for indices in selected), dtype=self.dtype)
        scalar = self.kernel.result_cardinality == "block_scalar"
        groups = [
            np.unique(indices if scalar else indices // p)
            for indices, p in zip(selected, self._partitions, strict=True)
        ]
        # Always read complete original groups. Output slicing/rechunking never
        # changes reduction membership or the domain used by native coordinates.
        for index in product(*groups):
            index = tuple(int(i) for i in index)
            origin = tuple(i * p for i, p in zip(index, self._partitions, strict=True))
            extent = tuple(
                min(p, n - o) for p, n, o in zip(self._partitions, self._domain, origin, strict=True)
            )
            item = tuple(slice(o, o + n) for o, n in zip(origin, extent, strict=True))
            operands = {}
            for name, value in self.inputs.items():
                rank = len(value.shape)
                source_item = (
                    tuple(
                        slice(0, 1) if size == 1 else part
                        for size, part in zip(value.shape, item[len(item) - rank :], strict=True)
                    )
                    if rank
                    else ()
                )
                operands[name] = np.broadcast_to(np.asarray(value[source_item]), extent)
            context = (
                {"logical_shape": self._domain, "block_origin": origin} if self.kernel.context_ndim else {}
            )
            block = self.kernel.evaluate_block(operands, block_shape=extent, **context)
            positions = [
                np.flatnonzero(indices == i)
                if scalar
                else np.flatnonzero((indices >= o) & (indices < o + n))
                for indices, i, o, n in zip(selected, index, origin, extent, strict=True)
            ]
            local = [indices[pos] - o for indices, pos, o in zip(selected, positions, origin, strict=True)]
            if not self.shape:
                result[...] = block
            else:
                result[np.ix_(*positions)] = block if scalar else block[np.ix_(*local)]
        return np.squeeze(result, axis=tuple(squeeze)) if squeeze else result

    def _contiguous_values(self, selection):
        """Intersect rectangular slices with original groups without lane index arrays."""
        bounds = [part.indices(size)[:2] for part, size in zip(selection, self.shape, strict=True)]
        result = np.empty(tuple(max(stop - start, 0) for start, stop in bounds), dtype=self.dtype)
        if not result.size:
            return result
        groups = [
            range(start // p, (stop - 1) // p + 1)
            for (start, stop), p in zip(bounds, self._partitions, strict=True)
        ]
        for index in product(*groups):
            origin = tuple(i * p for i, p in zip(index, self._partitions, strict=True))
            extent = tuple(
                min(p, n - o) for p, n, o in zip(self._partitions, self._domain, origin, strict=True)
            )
            item = tuple(slice(o, o + n) for o, n in zip(origin, extent, strict=True))
            operands = {}
            for name, value in self.inputs.items():
                rank = len(value.shape)
                source_item = (
                    tuple(
                        slice(0, 1) if size == 1 else part
                        for size, part in zip(value.shape, item[len(item) - rank :], strict=True)
                    )
                    if rank
                    else ()
                )
                operands[name] = np.broadcast_to(np.asarray(value[source_item]), extent)
            context = (
                {"logical_shape": self._domain, "block_origin": origin} if self.kernel.context_ndim else {}
            )
            block = self.kernel.evaluate_block(operands, block_shape=extent, **context)
            overlap = [
                (max(start, o), min(stop, o + n))
                for (start, stop), o, n in zip(bounds, origin, extent, strict=True)
            ]
            target = tuple(
                slice(lo - start, hi - start) for (lo, hi), (start, _) in zip(overlap, bounds, strict=True)
            )
            source = tuple(slice(lo - o, hi - o) for (lo, hi), o in zip(overlap, origin, strict=True))
            result[target] = block[source]
        return result

    def __getitem__(self, item):
        return self._values(item)

    def compute(self, item=None, **kwargs):
        """Materialize into Blosc2 storage, honoring output storage options.

        Eligible lane-local float or proven modular integer kernels over matching
        compressed 1-D or full-width row-slab inputs write directly through a native prefilter. Omitted chunks/blocks
        retain the input grid on this path. Partial selections and different
        output grids keep the general partition-preserving implementation.
        Input-free numeric 1-D kernels also use native block workers when output
        blocks exactly match their logical partitions and chunks contain whole blocks.
        Fixed-width string programs over matching compressed 1-D inputs likewise
        use native workers only when physical blocks exactly match original
        logical partitions. Other string layouts retain general group execution.
        """
        if kwargs.get("cparams") is None and kwargs.get("out") is None:
            from .lazyexpr import inherited_operand_cparams

            inherited = inherited_operand_cparams(self.inputs.values(), self.dtype)
            if inherited is not None:
                kwargs["cparams"] = inherited
        if item is not None:
            return blosc2.asarray(self._values(item), **kwargs)
        if not self.inputs:
            from .ndarray import materialize_ramp

            output = materialize_ramp(self, kwargs)
            if output is not None:
                self._source_execution_report = {"route": "c-blosc2-generator"}
                return output
        from .storage_readers import compute_storage_if_eligible

        streamed = compute_storage_if_eligible(self, kwargs)
        if streamed is not None:
            output, self._source_execution_report = streamed
            return output
        output = blosc2.empty(self.shape, dtype=self.dtype, **kwargs)
        if not self.shape:
            output[()] = self._values()
            return output
        # Output storage tiles may intersect several immutable source groups.
        # Re-evaluation at a tile boundary is permitted, repartitioning is not.
        for origin in product(*(range(0, n, c) for n, c in zip(self.shape, output.chunks, strict=True))):
            item = tuple(
                slice(o, min(o + c, n)) for o, c, n in zip(origin, output.chunks, self.shape, strict=True)
            )
            output[item] = self._values(item)
        return output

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
