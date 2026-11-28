"""Native-required graph execution, plan reuse and NumExpr-unavailable deployment."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import blosc2
from blosc2.expression_graph import ExpressionGraph
from blosc2.native_graph import compile_plan


@pytest.fixture(autouse=True)
def array_runtime(native_graph_runtime):
    from blosc2.dsl_kernel import SourceKernel as DSLKernel

    try:
        source = DSLKernel.from_source("def k(x):\n    return x\n")
        plan = blosc2.MenudetKernel.from_json(source.export({"x": "float64"}, "float64", version="0.1"))
        plan.evaluate_array({"x": np.ones(1)})
    except blosc2.MenudetError as error:
        if os.environ.get("MENUDET_REQUIRE_ARRAY_RUNTIME"):
            pytest.fail(str(error))
        pytest.skip("Installed dependency does not implement native logical arrays")


@pytest.mark.parametrize("dtype", ["int8", "int64", "uint64", "float32", "float64"])
def test_required_graph_no_fallback_and_plan_reuse(monkeypatch, dtype):
    x = np.arange(60).reshape(10, 6).astype(dtype)
    y = np.ones((1, 6), dtype=dtype)
    with blosc2.expression_evaluation("safe"):
        expr = blosc2.lazyexpr("x * 2 + y", {"x": x, "y": y})

    def forbidden(*args, **kwargs):
        pytest.fail("Python/NumExpr numerical fallback occurred")

    import importlib

    module = importlib.import_module("blosc2.lazyexpr")
    monkeypatch.setattr(module, "evaluate_chunk", forbidden)
    monkeypatch.setattr(ExpressionGraph, "evaluate", forbidden)
    result = expr.compute(_require_native=True)
    np.testing.assert_array_equal(result[:], x * 2 + y)
    previous = compile_plan.cache_info().hits
    x[:] = 3
    np.testing.assert_array_equal(expr.compute(_require_native=True)[:], x * 2 + y)
    assert compile_plan.cache_info().hits > previous
    assert expr._native_execution_report["backend"] == "menudet-interpreter"


def test_partial_reads_and_reductions():
    x = np.arange(60.0).reshape(10, 6)
    y = np.ones((1, 6))
    with blosc2.expression_evaluation("safe"):
        expr = blosc2.lazyexpr("x + y", {"x": x, "y": y})
    np.testing.assert_array_equal(
        expr.compute((slice(2, 8, 2), slice(None, None, -1)), _require_native=True)[:], (x + y)[2:8:2, ::-1]
    )
    for op in ("sum", "prod", "min", "max", "any", "all"):
        np.testing.assert_array_equal(
            getattr(expr, op)(axis=0, _require_native=True), getattr(np, op)(x + y, axis=0)
        )


def test_root_reduction_and_export(tmp_path):
    x = blosc2.asarray(
        np.arange(24.0).reshape(4, 6), urlpath=tmp_path / "input.b2nd", chunks=(2, 6), blocks=(1, 3)
    )
    with blosc2.expression_evaluation("safe"):
        expr = blosc2.lazyexpr("sum(x * 2, axis=-1, keepdims=True)", {"x": x})
        elementwise = blosc2.lazyexpr("x * 2", {"x": x})
    np.testing.assert_array_equal(
        expr.compute(_require_native=True), np.sum(x[:] * 2, axis=-1, keepdims=True)
    )
    with pytest.raises(ValueError, match="Root"):
        expr.native_kernel()
    plan = elementwise.native_kernel()
    inputs = {name: value for name, value in elementwise.operands.items() if name in plan.input_dtypes}
    menudet_result = plan.lazy(inputs, partitions=(2, 3))
    menudet_result.save(tmp_path / "plan.b2nd")
    loaded = blosc2.open(tmp_path / "plan.b2nd")
    np.testing.assert_array_equal(loaded[:], x[:] * 2)


def test_unsupported_rejects_before_destination_write(tmp_path):
    with blosc2.expression_evaluation("safe"):
        expr = blosc2.lazyexpr("cumsum(x)", {"x": np.arange(8.0)})
    target = tmp_path / "output.b2nd"
    with pytest.raises((ValueError, blosc2.MenudetError)):
        expr.compute(_require_native=True, urlpath=target)
    assert not target.exists()


@pytest.mark.skipif(sys.platform == "emscripten", reason="Pyodide does not support subprocesses")
def test_numexpr_unavailable_subprocess(tmp_path):
    package_file = str(Path(blosc2.__file__).resolve())
    extension_file = str(Path(blosc2.blosc2_ext.__file__).resolve())
    package_paths = list(dict.fromkeys([*blosc2.__path__, str(Path(extension_file).parent)]))
    script = r"""
import importlib.abc, importlib.util, sys
from pathlib import Path

class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname == 'numexpr' or fullname.startswith('numexpr.'):
            raise ModuleNotFoundError('NumExpr deliberately unavailable', name='numexpr')
        if fullname == 'blosc2':
            return importlib.util.spec_from_file_location(
                fullname, package_file, submodule_search_locations=package_paths
            )

sys.meta_path.insert(0, Block())
import blosc2, numpy as np
assert str(Path(blosc2.__file__).resolve()) == package_file
assert str(Path(blosc2.blosc2_ext.__file__).resolve()) == extension_file
assert not hasattr(blosc2, "numexpr")
with blosc2.expression_evaluation('safe'):
    x = blosc2.asarray(np.arange(24.).reshape(4,6))
    e = blosc2.lazyexpr('sqrt(x) + 2', {'x':x})
    result = e.compute(_require_native=True, jit=False)
    np.testing.assert_allclose(result[:], np.sqrt(x[:]) + 2)
assert not any(n == 'numexpr' or n.startswith('numexpr.') for n in sys.modules)
"""
    # -S bypasses unrelated startup hooks. Editable installs can resolve their
    # extension through a finder rather than sys.path, so preserve both package
    # locations explicitly, not just the parent's dependency search paths.
    bootstrap = (
        f"import sys; sys.path[:] = {sys.path!r}\n"
        f"package_file = {package_file!r}\n"
        f"extension_file = {extension_file!r}\n"
        f"package_paths = {package_paths!r}\n"
    )
    result = subprocess.run(
        [sys.executable, "-S", "-c", bootstrap + script],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
