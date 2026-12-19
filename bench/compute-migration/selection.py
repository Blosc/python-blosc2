"""Report first and warm public-call times and process peak RSS for the historical selection guard."""

import json
import resource
import statistics
import sys
import time

import numpy as np

import blosc2

# The historical wheel treats a per-call jit keyword as a storage option.
blosc2.set_compute_options(jit=False)
values = np.arange(32768, dtype=np.int32)
source = blosc2.asarray(values)
other = blosc2.asarray(values % 3)
expected = values[(values > 200) & (values % 3 < 2)]
start = time.perf_counter_ns()
expr = source[(source > 200) & (other < 2)]
result = expr.compute(_use_index=False)
cold = time.perf_counter_ns() - start
np.testing.assert_array_equal(result[:], expected)
for _ in range(10):
    np.testing.assert_array_equal(expr.compute(_use_index=False)[:], expected)
samples = []
for _ in range(9):
    start = time.perf_counter_ns()
    for _ in range(50):
        result = expr.compute(_use_index=False)
    samples.append((time.perf_counter_ns() - start) / 50)
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print(
    json.dumps(
        {
            "ns": statistics.median(samples),
            "cold_ns": cold,
            "input_cbytes": [source.schunk.cbytes, other.schunk.cbytes],
            "execution": "interpreter",
            "peak_process_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
            "workers": source.cparams.nthreads,
            "chunks": source.chunks,
            "blocks": source.blocks,
            "report": getattr(expr, "_native_execution_report", None),
        }
    )
)
