"""Bounded adapters for the native Menudet array storage-reader ABI."""

import math

import numpy as np


def storage_reader_eligible(kernel):
    """Conservative metadata-only gate; block/context dependence never retile."""

    if kernel.result_cardinality != "elementwise" or kernel.context_ndim:
        return False
    if kernel.output_dtype.kind not in "biuf":
        return False
    if any(dtype.kind not in "biuf" for dtype in kernel.input_dtypes.values()):
        return False
    # Graph rejection is authoritative; an artifact proof must not override it.
    if hasattr(kernel, "graph_partitionable"):
        return kernel.graph_partitionable and kernel.inferred_dtype == kernel.output_dtype
    return getattr(kernel, "native_partitionable", None) is True


def _read_remote(value, indices, tile_items):
    import blosc2

    shape = value.shape
    if len(shape) == 1 and indices.size and np.all(np.diff(indices) == 1):
        return value[int(indices[0]) : int(indices[-1]) + 1]
    if type(value) is not blosc2.C2Array:
        return value[np.unravel_index(indices, shape)]
    if not indices.size:
        return np.empty(0, dtype=value.dtype)
    if not shape:
        return np.repeat(value[()], indices.size)

    # Caterva2 servers without point gathers need step-one slices.
    coords = np.unravel_index(indices, shape)
    box = tuple(slice(int(axis.min()), int(axis.max()) + 1) for axis in coords)
    extent = tuple(part.stop - part.start for part in box)
    # A short span crossing a row boundary can be much wider than the tile.
    if math.prod(extent) > tile_items:
        mid = indices.size // 2
        left = _read_remote(value, indices[:mid], tile_items)
        right = _read_remote(value, indices[mid:], tile_items)
        return np.concatenate((left, right))
    tile = np.asarray(value[box]).reshape(extent)
    return tile[tuple(axis - part.start for axis, part in zip(coords, box, strict=True))]


class StorageReader:
    """Invocation-local source values; every allocation scales with one tile."""

    def __init__(self, value, domain, selection=None):
        self.value = value
        self.dtype = value.dtype
        self.domain = domain
        self.selection = selection
        self.shape = (
            value.shape
            if selection is None
            else tuple(
                len(range(*part.indices(size)))
                for part, size in zip(selection, domain, strict=True)
                if isinstance(part, slice)
            )
        )

    def read(self, indices):
        import blosc2

        indices = np.asarray(indices, dtype=np.int64)
        if self.selection is not None:
            remaining = indices.copy()
            mapped = np.zeros(indices.shape, dtype=np.int64)
            stride = 1
            for axis in range(len(self.domain) - 1, -1, -1):
                part = self.selection[axis]
                if isinstance(part, int):
                    coordinate = part
                else:
                    start, stop, step = part.indices(self.domain[axis])
                    size = len(range(start, stop, step))
                    coordinate = (remaining % size) * step + start
                    remaining //= size
                source_axis = axis - len(self.domain) + len(self.value.shape)
                if source_axis >= 0:
                    extent = self.value.shape[source_axis]
                    if extent != 1:
                        mapped += coordinate * stride
                    stride *= extent
            indices = mapped
        if type(self.value) in (blosc2.C2Array, blosc2.RemoteArray, blosc2.SimpleProxy):
            return _read_remote(self.value, indices, indices.size)
        if type(self.value) is blosc2.NDArray:
            if self.value.ndim == 0:
                return np.repeat(np.asarray(self.value[()]).reshape(1), indices.size)
            if self.value.ndim == 1 and indices.size and np.all(np.diff(indices) == 1):
                values = np.empty(indices.size, dtype=self.value.dtype)
                position, first = 0, int(indices[0])
                chunk_items = self.value.chunks[0]
                while position < indices.size:
                    chunk, offset = divmod(first + position, chunk_items)
                    count = min(indices.size - position, chunk_items - offset)
                    self.value.get_1d_span_numpy(
                        values[position : position + count], chunk, offset, count, nthreads=1
                    )
                    position += count
                return values
            return self.value._take_sparse_normalized(indices)
        if isinstance(self.value, np.ndarray):
            return self.value.flat[indices]
        if len(self.value.shape) == 1 and indices.size and np.all(np.diff(indices) == 1):
            values = getattr(self.value, "res_getitem", self.value)
            return values[(slice(int(indices[0]), int(indices[-1]) + 1),)]
        return self.value[np.unravel_index(indices, self.value.shape)]


class SequentialChunkReader:
    """Keep the current physical chunk so splitting a scan tile never replays a user callback."""

    def __init__(self, value):
        self.value = value
        self.shape = value.shape
        self.dtype = value.dtype
        self.chunk = -1
        self.buffer = None

    def read(self, indices):
        start = int(indices[0])
        stop = start + len(indices)
        if int(indices[-1]) != stop - 1:
            raise ValueError("Expected a contiguous reduction source span")
        result = np.empty(len(indices), self.dtype)
        size = self.value.chunks[0]
        for chunk in range(start // size, (stop - 1) // size + 1):
            origin = chunk * size
            if chunk != self.chunk:
                self.buffer = self.value[origin : origin + size]
                self.chunk = chunk
            lo, hi = max(start, origin), min(stop, origin + size)
            result[lo - start : hi - start] = self.buffer[lo - origin : hi - origin]
        return result


class PostfilterReader(StorageReader):
    """Read each selected block once even when C requests lanes from different chunks."""

    def __init__(self, value, selection, axis, domain, scan, *, grid=None, dense=False):
        import blosc2

        from .lazyexpr import _chunk_buffers

        super().__init__(value, value.shape, selection)
        self.axis = axis % value.ndim if type(axis) is int and value.shape == domain and value.ndim else None
        self.selection = selection or tuple(slice(0, n, 1) for n in self.shape)
        self.outer = 1 if self.axis == 0 else 0
        self.dense = dense
        self.chunks = grid if grid is not None and value.shape == domain else value.chunks
        self.streamed = (
            value.shape == domain
            and (value.ndim > 1 or (grid is not None and value.ndim == 1))
            and type(axis) in (type(None), int)
            and all(type(part) is slice and part.step > 0 for part in self.selection)
        )
        self.physical = None
        if (
            selection is None
            and grid is None
            and self.streamed
            and (axis is not None or not scan)
            and (blosc2.IS_WASM or value.schunk.urlpath is None)
        ):
            self.physical = _chunk_buffers({0: value}, domain, value.chunks).get(0)
        self.buffer = None
        self.peak_bytes = 0

    def _load(self, selection, shape):
        import ndindex

        from .lazyexpr import step_handler
        from .utils import chunk_flat_index, get_chunks_idx, get_intersecting_chunks

        if self.dense or not shape or any(not isinstance(sl, slice) or sl.step < 0 for sl in selection):
            return np.asarray(self.value[selection])
        values = np.empty(shape, self.dtype)
        for part in get_intersecting_chunks(selection, self.domain, self.chunks, axis=self.axis):
            source = step_handler(part.raw, selection)
            target = ndindex.ndindex(source).as_subindex(selection).raw
            if self.physical is not None:
                # The in-memory contiguous reader visits padded blocks too.
                grid, _ = get_chunks_idx(self.domain, self.value.chunks)
                coords = [s.start // n for s, n in zip(source, self.value.chunks, strict=True)]
                self.value.schunk.decompress_chunk(chunk_flat_index(coords, grid), self.physical)
                values[target] = self.physical[tuple(slice(0, sl.stop - sl.start) for sl in source)]
            else:
                values[target] = self.value[source]
        return values

    def read(self, indices):
        with self.value._handle_lock:
            if not self.streamed:
                if self.buffer is None:
                    self.buffer = self._load(self.selection, self.shape)
                    self.peak_bytes = self.buffer.nbytes
                return self.buffer.flat[indices]

            # C visits independent scan groups in logical order. Keep one strip of
            # physical chunks along the first non-reduced dimension.
            coords = list(np.unravel_index(indices, self.shape))
            dim = self.outer
            rows = coords[dim]
            block = self.chunks[dim]
            span = range(self.domain[dim])[self.selection[dim]]
            ids = (span.start + rows * span.step) // block
            values = np.empty(len(indices), self.dtype)
            start = 0
            for stop in (*np.flatnonzero(np.diff(ids)) + 1, len(ids)):
                if self.buffer is None or self.chunk != ids[start]:
                    self.chunk = int(ids[start])
                    lo = max(0, (self.chunk * block - span.start + span.step - 1) // span.step)
                    hi = min(len(span), ((self.chunk + 1) * block - span.start + span.step - 1) // span.step)
                    self.origin = lo
                    shape = list(self.shape)
                    shape[dim] = hi - lo
                    selection = list(self.selection)
                    selection[dim] = slice(span[lo], span[hi - 1] + 1, span.step)
                    self.buffer = self._load(tuple(selection), tuple(shape))
                    self.peak_bytes = max(self.peak_bytes, self.buffer.nbytes)
                keys = [v[start:stop] for v in coords]
                keys[dim] = keys[dim] - self.origin
                values[start:stop] = self.buffer[tuple(keys)]
                start = stop
            return values


class ReaderState:
    def __init__(self, reader):
        self.reader = reader
        self.dtype = np.dtype(reader.value.dtype).newbyteorder("=")
        self.error = None
        self.max_items = self.read_bytes = 0


def _normalize_selection(selection, domain):
    if selection is not None:
        if len(selection) != len(domain):
            raise ValueError("Storage selection must have matching rank")
        normalized = []
        for part, size in zip(selection, domain, strict=True):
            if isinstance(part, int):
                part = part + size if part < 0 else part
                if not 0 <= part < size:
                    raise IndexError("Menudet output index out of range")
            elif not isinstance(part, slice):
                raise TypeError("Storage readers support basic integer/slice selection")
            normalized.append(part)
        selection = tuple(normalized)
        if all(
            isinstance(part, slice) and part.indices(size) == (0, size, 1)
            for part, size in zip(selection, domain, strict=True)
        ):
            selection = None
    return selection


def compute_storage_if_eligible(lazy, kwargs, *, candidate_blocks=None, prune_chunks=False):
    """Bind the compiled plan to an independent compressed destination."""
    import blosc2

    from .lazyexpr import check_reopened_output
    from .resident_execution import prepare_kernel_schedule, typed_storage_inputs_eligible

    if not typed_storage_inputs_eligible(lazy.inputs) or not storage_reader_eligible(lazy.kernel):
        return None
    plan = getattr(lazy, "native_plan", None)
    if plan is None:
        schedule = prepare_kernel_schedule(lazy.kernel, lazy.inputs)
    elif plan.info()["executor"] == "c-blosc2":
        schedule = plan.specialize({k: (v.dtype, v.shape) for k, v in lazy.inputs.items()}, 0)
    else:
        return None
    if schedule is None or schedule.info()["shape"] != lazy.shape:
        return None
    options = dict(kwargs)
    output = options.pop("out", None)
    check_reopened_output(lazy.inputs, output, options.get("urlpath"))
    if output is None:
        first = next(iter(lazy.inputs.values()))
        if (
            type(first) is blosc2.NDArray
            and first.shape == lazy.shape
            and not options.keys() & {"chunks", "blocks"}
        ):
            options.update(chunks=first.chunks, blocks=first.blocks)
        if "cparams" in options and options["cparams"] is None:
            options["cparams"] = {}
        output = blosc2.uninit(lazy.shape, dtype=lazy.dtype, **options)
    elif (
        type(output) is not blosc2.NDArray
        or output.shape != lazy.shape
        or output.dtype != lazy.dtype
        or any(output is v for v in lazy.inputs.values())
    ):
        return None
    if not schedule.admit_array_output(lazy.inputs, output):
        return None
    return schedule.execute_arrays(
        lazy.inputs,
        out=output,
        workers=max(1, output.cparams.nthreads),
        max_worker_scratch=64 * 1024**2,
        candidate_blocks=candidate_blocks,
        prune_chunks=prune_chunks,
    )


def evaluate_storage_sources(kernel, inputs, shape=None, selection=None, tile_items=65536):
    import blosc2

    if not storage_reader_eligible(kernel):
        raise NotImplementedError("Kernel/runtime is not eligible for bounded storage readers")
    if set(inputs) != set(kernel.input_dtypes):
        raise ValueError("Storage input names disagree with native signature")
    if type(tile_items) is not int or not 0 < tile_items <= 2147483647:
        raise ValueError("tile_items must be a positive native lane count")
    if any(type(value) not in (np.ndarray, blosc2.NDArray) for value in inputs.values()):
        raise TypeError("Storage readers require NumPy or Blosc2 arrays")
    domain = np.broadcast_shapes(*(value.shape for value in inputs.values()))
    if shape is not None and tuple(shape) != domain:
        raise ValueError("Storage-reader shape must match the broadcast domain")
    selection = _normalize_selection(selection, domain)
    bound, readers = {}, {}
    for name, value in inputs.items():
        if np.dtype(value.dtype).newbyteorder("=") != kernel.input_dtypes[name]:
            raise TypeError(f"{name}: storage input dtype disagrees with native signature")
        if type(value) is blosc2.NDArray or not value.flags.c_contiguous or not value.dtype.isnative:
            reader = StorageReader(value, domain, selection)
            readers[name] = ReaderState(reader)
            bound[name] = value
        else:
            bound[name] = value if selection is None else np.broadcast_to(value, domain)[selection]
    result_shape = (
        domain
        if selection is None
        else tuple(
            len(range(*part.indices(size)))
            for part, size in zip(selection, domain, strict=True)
            if isinstance(part, slice)
        )
    )
    handle = getattr(kernel, "_cblosc2_handle", lambda: None)() or kernel._handle
    values, report = handle.evaluate_sources(bound, readers, result_shape, tile_items)
    report["route"] = "bounded-readers"
    return values, report
