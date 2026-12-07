"""Report warm public-call time and process peak RSS for the historical selection guard."""

import json
import resource
import statistics
import sys
import time

import numpy as np

import blosc2

values = np.arange(32768, dtype=np.int32)
source = blosc2.asarray(values)
other = blosc2.asarray(values % 3)
expr = source[(source > 200) & (other < 2)]
expected = values[(values > 200) & (values % 3 < 2)]
for _ in range(10):
    np.testing.assert_array_equal(expr.compute(_use_index=False, jit=False)[:], expected)
samples = []
for _ in range(9):
    start = time.perf_counter_ns()
    for _ in range(50):
        result = expr.compute(_use_index=False, jit=False)
    samples.append((time.perf_counter_ns() - start) / 50)
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print(
    json.dumps(
        {
            "ns": statistics.median(samples),
            "execution": "interpreter",
            "peak_process_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
            "workers": source.cparams.nthreads,
            "chunks": source.chunks,
            "blocks": source.blocks,
            "report": getattr(expr, "_native_execution_report", None),
        }
    )
)
