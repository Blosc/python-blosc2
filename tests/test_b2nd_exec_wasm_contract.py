"""Documented WASM execution limits: unavailable FP observation, no worker threads.

These assertions run only where the typed executor is built for WASM/Pyodide.
They prove that missing capabilities are reported truthfully and rejected before
any output publication, rather than silently fabricating zero FP flags.
"""

import numpy as np
import pytest

import blosc2
from blosc2.graph_plan import NativeGraph
from blosc2.menudet_kernel import MenudetError

pytestmark = pytest.mark.skipif(
    not blosc2.IS_WASM, reason="Documents capabilities specific to the WASM runtime"
)


@pytest.fixture(autouse=True)
def typed_executor():
    if not getattr(blosc2.blosc2_ext, "_b2nd_exec_available", lambda: False)():
        pytest.skip("Requires the typed executor")


def test_unavailable_flags_are_reported_and_raise_mask_rejected():
    x = np.arange(9, dtype=np.float64)
    plan = NativeGraph.from_expression("x + 1", {"x": "float64"}, jit=False, _executor="c-blosc2")
    schedule = plan.specialize({"x": (x.dtype, x.shape)})

    _, report = schedule.execute({"x": x})
    assert report["fp_flags"] == 0
    assert report["fp_supported"] is False

    output = np.full_like(x, -7.0)
    with pytest.raises(MenudetError) as rejected:
        schedule.execute({"x": x}, raise_mask=1, out=output)
    assert rejected.value.status == "unsupported_requirement"
    np.testing.assert_array_equal(output, np.full_like(x, -7.0))


def test_parallel_request_keeps_logical_jobs_while_running_inline():
    x = np.arange(524_291, dtype=np.float64)
    plan = NativeGraph.from_expression("x + 1", {"x": "float64"}, jit=False, _executor="c-blosc2")
    schedule = plan.specialize({"x": (x.dtype, x.shape)})
    result, report = schedule.execute({"x": x}, workers=4)
    np.testing.assert_array_equal(result, x + 1)
    # No worker threads exist, but the executor still splits and combines the
    # same logical jobs in order.
    assert report["tasks"] == 4
