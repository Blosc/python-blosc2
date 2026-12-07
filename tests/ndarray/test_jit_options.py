"""Global and scoped JIT policies, including native compiler configuration."""

import asyncio
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import blosc2
from blosc2.dsl_kernel import SourceKernel as DSLKernel


@pytest.fixture(autouse=True)
def restore_options(monkeypatch):
    previous = blosc2.jit_config.configured_execution_options()
    for name in (
        "CC",
        "CFLAGS",
        "ME_DSL_TRACE",
        "ME_DSL_JIT",
        "ME_DSL_JIT_COMPILER",
        "ME_DSL_JIT_DEBUG_CC",
        "ME_DSL_JIT_CACHE_DIR",
        "BLOSC_ME_JIT",
        "BLOSC_ME_JIT_TRACE",
    ):
        monkeypatch.delenv(name, raising=False)
    yield
    blosc2.set_jit_options(**previous)


def test_set_get_and_atomic_validation():
    original = blosc2.get_jit_options()
    assert blosc2.set_jit_options(jit=True, jit_backend="cc", math_backend="system") == original
    result = blosc2.get_jit_options()
    assert result["jit"] is True
    assert result["jit_backend"] == "cc"
    assert result["math_backend"] == "system"
    result["jit"] = False
    assert blosc2.get_jit_options()["jit"] is True
    with pytest.raises(TypeError):
        blosc2.set_jit_options(jit=False, trace="yes")
    assert blosc2.get_jit_options()["jit"] is True
    blosc2.set_jit_options(jit=None, jit_backend=None, math_backend=None)
    assert blosc2.get_jit_options() == original


def test_compute_options_aliases_share_defaults():
    blosc2.set_compute_options(fp_accuracy=blosc2.FPAccuracy.HIGH)
    assert blosc2.get_jit_options()["fp_accuracy"] == blosc2.FPAccuracy.HIGH
    with blosc2.compute_options(fp_accuracy=None):
        assert blosc2.get_jit_options()["fp_accuracy"] == blosc2.FPAccuracy.DEFAULT
    assert blosc2.get_compute_options()["fp_accuracy"] == blosc2.FPAccuracy.HIGH
    blosc2.set_jit_options(fp_accuracy=None)
    assert blosc2.get_compute_options()["fp_accuracy"] == blosc2.FPAccuracy.DEFAULT


@pytest.mark.skipif(blosc2.IS_WASM, reason="Native math backend preferences")
@pytest.mark.parametrize(
    ("platform", "available", "expected"),
    [
        ("darwin", {"accelerate", "sleef"}, "accelerate"),
        ("darwin", {"sleef"}, "sleef"),
        ("linux", {"accelerate", "sleef"}, "sleef"),
        ("win32", {"sleef"}, "sleef"),
        ("linux", set(), None),
    ],
)
def test_automatic_medium_math_preference(monkeypatch, platform, available, expected):
    from types import SimpleNamespace

    from blosc2 import native_graph

    monkeypatch.setattr(native_graph, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr(native_graph, "_expression_math_available", available.__contains__)
    monkeypatch.delenv("ME_SIMD_MATH_BACKEND", raising=False)
    resolve = native_graph.preferred_expression_math
    medium = blosc2.FPAccuracy.MEDIUM

    with blosc2.compute_options(math_backend=None):
        assert resolve(medium) == expected
        assert resolve(blosc2.FPAccuracy.HIGH) is None
        monkeypatch.setenv("ME_SIMD_MATH_BACKEND", "system")
        assert resolve(medium) is None
    monkeypatch.delenv("ME_SIMD_MATH_BACKEND")
    with blosc2.compute_options(math_backend="system"):
        assert resolve(medium) is None


def _native_math_available(backend):
    from blosc2.graph_plan import NativeGraph

    try:
        with blosc2.compute_options(math_backend=backend):
            NativeGraph.from_expression("sin(x)", {"x": "float64"}, jit=False)
    except blosc2.MenudetError as error:
        if f"requested math backend '{backend}' is unavailable" not in str(error):
            raise
        return False
    return True


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("func", ["arctan", "expm1", "sin"])
def test_automatic_medium_typed_math(monkeypatch, automatic_native_runtime, dtype, func):
    from blosc2 import native_graph

    monkeypatch.delenv("ME_SIMD_MATH_BACKEND", raising=False)
    x = np.resize(np.array([-np.inf, -0.0, 0.0, 0.25, 1.0, np.inf, np.nan], dtype=dtype), 513)
    a = blosc2.asarray(x, chunks=(128,), blocks=(64,))
    with np.errstate(invalid="ignore", divide="ignore"):
        expected = getattr(np, func)(x)
    preferred = "auto"
    if not blosc2.IS_WASM:
        if sys.platform == "darwin" and _native_math_available("accelerate"):
            preferred = "accelerate"
        elif sys.platform.startswith(("darwin", "linux", "win")) and _native_math_available("sleef"):
            preferred = "sleef"
    with blosc2.compute_options(jit=False, fp_accuracy=blosc2.FPAccuracy.MEDIUM, math_backend=None):
        expr = getattr(blosc2, func)(a)
        plan, _, _ = native_graph.lower_native_graph(expr)
        kernel = native_graph.resident_map_kernel(plan)
        assert kernel._info["math_backend"] == preferred
        if preferred == "sleef":
            assert kernel._info["sleef_accuracy"] == "u35"
        actual = expr[:]
    assert actual.dtype == expected.dtype
    np.testing.assert_allclose(actual, expected, rtol=5 * np.finfo(dtype).eps, atol=0)
    with blosc2.compute_options(jit=False, math_backend="system"):
        plan, _, _ = native_graph.lower_native_graph(expr)
        assert native_graph.resident_map_kernel(plan)._info["math_backend"] == "system"


@pytest.mark.skipif(blosc2.IS_WASM, reason="Native resident math policy")
def test_evaluate_per_call_compute_options(monkeypatch, automatic_native_runtime):
    from blosc2 import native_graph

    original = native_graph.configured_map_kernel
    observed = []

    def capture(plan, jit, configuration, environment):
        kernel = original(plan, jit, configuration, environment)
        observed.append((jit, dict(configuration), kernel._info))
        return kernel

    monkeypatch.setattr(native_graph, "configured_map_kernel", capture)
    x = np.linspace(-1, 1, 513)
    blosc2.set_compute_options(jit=True, fp_accuracy=blosc2.FPAccuracy.HIGH)
    with blosc2.compute_options(
        jit=True, jit_backend="cc", math_backend="system", fp_accuracy=blosc2.FPAccuracy.MEDIUM
    ):
        result = blosc2.evaluate(
            "sin(x) + cos(x)",
            jit=False,
            jit_backend="tcc",
            math_backend="system",
            fp_accuracy=blosc2.FPAccuracy.HIGH,
        )
        np.testing.assert_allclose(result, np.sin(x) + np.cos(x))
        jit, policy, info = observed[-1]
        assert jit is False
        assert policy["jit_backend"] == "tcc"
        assert policy["fp_accuracy"] == blosc2.FPAccuracy.HIGH
        assert info["math_backend"] == "system"
        assert blosc2.get_compute_options()["fp_accuracy"] == blosc2.FPAccuracy.MEDIUM
        np.testing.assert_allclose(blosc2.re_evaluate(), result)
        assert observed[-1] == (jit, policy, info)


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"jit": 1}, TypeError),
        ({"jit_backend": "invalid"}, ValueError),
        ({"math_backend": "invalid"}, ValueError),
        ({"fp_accuracy": 1}, TypeError),
        ({"compiler": "cc"}, ValueError),
    ],
)
def test_evaluate_validates_per_call_options(options, error):
    out = np.zeros(4)
    with pytest.raises(error):
        blosc2.evaluate("x + 1", local_dict={"x": np.ones(4)}, out=out, **options)
    np.testing.assert_array_equal(out, 0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"jit": 1},
        {"jit_backend": "invalid"},
        {"math_backend": "invalid"},
        {"math_backend": 1},
        {"fp_accuracy": 1},
        {"compiler": ""},
        {"cflags": "\0"},
        {"cache_dir": ""},
    ],
)
def test_invalid_options(kwargs):
    with pytest.raises((TypeError, ValueError)):
        blosc2.set_jit_options(**kwargs)
    with pytest.raises((TypeError, ValueError)):
        with blosc2.jit_options(**kwargs):
            pass


def test_nested_context_and_exception():
    blosc2.set_jit_options(jit=True, jit_backend="cc")
    with blosc2.jit_options(jit=False):
        assert blosc2.get_jit_options()["jit_backend"] == "cc"

        def fail():
            with blosc2.jit_options(jit=None, jit_backend="tcc"):
                assert blosc2.get_jit_options()["jit"] is None
                raise RuntimeError("restore")

        with pytest.raises(RuntimeError):
            fail()
        assert blosc2.get_jit_options()["jit"] is False
    assert blosc2.get_jit_options()["jit"] is True


def test_async_context_isolation():
    async def worker(backend):
        with blosc2.jit_options(jit_backend=backend):
            await asyncio.sleep(0)
            return blosc2.get_jit_options()["jit_backend"]

    async def run():
        return await asyncio.gather(worker("cc"), worker("tcc"))

    assert asyncio.run(run()) == ["cc", "tcc"]


@pytest.mark.skipif(blosc2.IS_WASM, reason="emscripten cannot start threads")
def test_thread_context_isolation():
    with blosc2.jit_options(jit_backend="cc"), ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(blosc2.get_jit_options).result()["jit_backend"] is None


@pytest.fixture
def observed_reduction_options(monkeypatch):
    from blosc2 import native_graph

    observed = []
    compile_plan = native_graph.compile_plan

    def capture_plan(graph, jit=False, *args, **kwargs):
        observed.append({**blosc2.jit_config.execution_options(), "jit": jit})
        return compile_plan(graph, jit, *args, **kwargs)

    capture_plan.cache_info = compile_plan.cache_info
    monkeypatch.setattr(native_graph, "compile_plan", capture_plan)
    return observed


@pytest.mark.parametrize("method", ["mean", "var", "std"])
@pytest.mark.parametrize(
    ("axis", "keepdims", "masked"),
    [(None, False, False), (None, True, True), (0, False, True), (0, True, False)],
)
def test_statistical_reductions_forward_execution_options(
    method, axis, keepdims, masked, tmp_path, monkeypatch, observed_reduction_options
):
    data = np.arange(48, dtype=np.float64).reshape(8, 6) / 4
    expr = blosc2.asarray(data) + 1
    mask = (data % 3) != 0 if masked else None
    options = {
        "jit": False,
        "jit_backend": "cc",
        "trace": False,
        "compiler": "/no/compiler",
        "cflags": "-O1",
        "cache_dir": str(tmp_path / "cache"),
        "compiler_output": False,
    }
    observed = observed_reduction_options
    original = blosc2.LazyExpr.sum

    def capture(self, *args, **kwargs):
        observed.append({**blosc2.jit_config.execution_options(), **kwargs})
        return original(self, *args, **kwargs)

    monkeypatch.setattr(blosc2.LazyExpr, "sum", capture)
    statistic_kwargs = {"ddof": 1} if method != "mean" else {}
    storage_kwargs = {"urlpath": str(tmp_path / "result.b2nd"), "mode": "w"} if axis == 0 else {}
    result = getattr(expr, method)(
        axis=axis,
        keepdims=keepdims,
        where=mask,
        fp_accuracy=blosc2.FPAccuracy.MEDIUM,
        **statistic_kwargs,
        **options,
        **storage_kwargs,
    )
    expected = getattr(np, method)(
        data + 1, axis=axis, keepdims=keepdims, where=True if mask is None else mask, **statistic_kwargs
    )
    if axis == 0:
        assert isinstance(result, blosc2.NDArray)
        assert (tmp_path / "result.b2nd").exists()
        result = result[:]
    np.testing.assert_allclose(result, expected)
    assert observed
    for kwargs in observed:
        assert {name: kwargs.get(name) for name in options} == options
        assert kwargs["fp_accuracy"] == blosc2.FPAccuracy.MEDIUM
        assert "urlpath" not in kwargs
        assert "mode" not in kwargs


@pytest.mark.parametrize("method", ["mean", "var", "std"])
def test_statistical_reductions_execution_options_with_out(method):
    data = np.arange(24, dtype=np.float64).reshape(4, 6)
    expr = blosc2.asarray(data) + 1
    out = blosc2.empty((6,), dtype=np.float64)
    result = getattr(expr, method)(axis=0, out=out, jit=True, trace=False)
    assert result is out
    np.testing.assert_allclose(out[:], getattr(np, method)(data + 1, axis=0))


@pytest.mark.parametrize("method", ["mean", "var", "std"])
def test_statistical_reductions_reject_invalid_execution_options(method):
    expr = blosc2.asarray(np.arange(12, dtype=np.float64)) + 1
    with pytest.raises(TypeError, match="jit must be bool"):
        getattr(expr, method)(jit="invalid")


@pytest.mark.parametrize("method", ["mean", "var", "std"])
@pytest.mark.parametrize("axis", [None, 0])
def test_statistical_reductions_slice_execution_options(
    method, axis, monkeypatch, observed_reduction_options
):
    data = np.arange(48, dtype=np.float64).reshape(8, 6)
    expr = blosc2.asarray(data) + 1
    observed = observed_reduction_options
    original = blosc2.LazyExpr.compute

    def capture(self, *args, **kwargs):
        observed.append({**blosc2.jit_config.execution_options(), **kwargs})
        return original(self, *args, **kwargs)

    monkeypatch.setattr(blosc2.LazyExpr, "compute", capture)
    result = getattr(expr, method)(
        axis=axis, item=slice(1, 5), jit=False, trace=False, fp_accuracy=blosc2.FPAccuracy.MEDIUM
    )
    np.testing.assert_allclose(result, getattr(np, method)(data[1:5] + 1, axis=axis))
    assert observed
    for kwargs in observed:
        assert kwargs["jit"] is False
        assert kwargs["trace"] is False
        assert kwargs["fp_accuracy"] == blosc2.FPAccuracy.MEDIUM


@pytest.mark.parametrize("constructor", ["arange", "linspace"])
@pytest.mark.parametrize(
    ("dtype", "shape", "jit"),
    [
        (np.float64, None, True),
        (np.complex128, (0, 2), True),
        (np.float64, (0, 2), False),
        (np.complex128, None, None),
    ],
)
def test_empty_ramps_accept_execution_options(constructor, dtype, shape, jit, tmp_path, capfd):
    options = {
        "jit": jit,
        "jit_backend": "cc",
        "fp_accuracy": blosc2.FPAccuracy.HIGH,
        "trace": True,
        "compiler": "/no/compiler",
        "cflags": "-invalid-unused-option",
        "cache_dir": tmp_path / "unused-cache",
        "compiler_output": True,
    }
    urlpath = tmp_path / "empty.b2nd"
    args = (0,) if constructor == "arange" else (0, 1, 0)
    result = getattr(blosc2, constructor)(
        *args, dtype=dtype, shape=shape, urlpath=urlpath, mode="w", **options
    )
    assert result.shape == ((0,) if shape is None else shape)
    assert result.dtype == dtype
    assert result[:].size == 0
    assert urlpath.exists()
    assert not (tmp_path / "unused-cache").exists()
    assert capfd.readouterr() == ("", "")


@pytest.mark.parametrize("constructor", ["arange", "linspace"])
def test_empty_ramps_accept_inherited_execution_options(constructor):
    options = dict.fromkeys(blosc2.get_jit_options())
    args = (0,) if constructor == "arange" else (0, 1, 0)
    with blosc2.jit_options(jit=True, trace=True):
        result = getattr(blosc2, constructor)(*args, **options)
    assert result.shape == (0,)


@pytest.mark.parametrize("constructor", ["arange", "linspace"])
@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"jit": "invalid"}, TypeError),
        ({"trace": "invalid"}, TypeError),
        ({"jit_backend": "invalid"}, ValueError),
        ({"fp_accuracy": 1}, TypeError),
        ({"cflags": "\0"}, ValueError),
    ],
)
def test_empty_ramps_validate_execution_options(constructor, options, error):
    args = (0,) if constructor == "arange" else (0, 1, 0)
    with pytest.raises(error):
        getattr(blosc2, constructor)(*args, **options)


@pytest.mark.parametrize("constructor", ["arange", "linspace"])
def test_ramp_metadata_shortcut_strips_execution_options(constructor, monkeypatch):
    monkeypatch.setattr(sys.modules["blosc2.ndarray"], "is_inside_new_expr", lambda: True)
    args = (3,) if constructor == "arange" else (0, 1, 3)
    result = getattr(blosc2, constructor)(*args, jit=True, jit_backend="tcc", trace=True)
    assert result.shape == (3,)
    np.testing.assert_array_equal(result[:], 0)


@DSLKernel
def kernel(x):
    return x * 2 + 1


@pytest.mark.skipif(blosc2.IS_WASM, reason="Native miniexpr prefilter observation")
def test_compute_accuracy_full_slice(monkeypatch, automatic_native_runtime):
    from blosc2 import native_graph

    monkeypatch.delenv("ME_SIMD_MATH_BACKEND", raising=False)
    original = native_graph.configured_map_kernel
    observed = []

    def capture(*args):
        kernel = original(*args)
        observed.append(kernel._info)
        return kernel

    monkeypatch.setattr(native_graph, "configured_map_kernel", capture)
    x = np.full(257, 2**24, dtype=np.float32)
    y = np.linspace(-1, 1, x.size)
    a, b = (blosc2.asarray(value, chunks=(128,), blocks=(64,)) for value in (x, y))
    # Widening the float32 intermediate would turn zero into one.
    expr = ((a + 1.0) - a) + blosc2.sin(b) + blosc2.acos(b)
    expected = ((x + 1.0) - x) + np.sin(y) + np.arccos(y)

    def no_fallback(*args, **kwargs):
        pytest.fail("An eligible typed expression must not fall back to NumPy for HIGH")

    monkeypatch.setattr(sys.modules["blosc2.lazyexpr"], "evaluate_chunk", no_fallback)
    blosc2.set_compute_options(jit=False, fp_accuracy=blosc2.FPAccuracy.HIGH, math_backend=None)
    result = expr[:]
    assert result.dtype == expected.dtype
    np.testing.assert_allclose(result, expected, rtol=1e-14, atol=0)
    info = observed[-1]
    assert not info["jit"]
    if _native_math_available("sleef"):
        assert info["math_backend"] == "sleef"
        assert info["sleef_accuracy"] == "u10"
    else:
        # Automatic policy stays native on builds without SLEEF.
        assert info["math_backend"] == "auto"
        assert info["sleef_accuracy"] == ""


@pytest.mark.skipif(blosc2.IS_WASM, reason="Native miniexpr prefilter observation")
def test_fp_accuracy_precedence(monkeypatch, automatic_native_runtime):
    from blosc2 import native_graph

    observed = []
    original = native_graph.configured_map_kernel

    def capture(plan, jit, configuration, environment):
        observed.append(dict(configuration)["fp_accuracy"])
        return original(plan, jit, configuration, environment)

    monkeypatch.setattr(native_graph, "configured_map_kernel", capture)
    arr = blosc2.asarray(np.arange(32, dtype=np.float64))
    blosc2.set_jit_options(fp_accuracy=blosc2.FPAccuracy.HIGH)
    expr = blosc2.sin(arr)
    expr.compute()
    with blosc2.jit_options(fp_accuracy=blosc2.FPAccuracy.MEDIUM):
        expr.compute(fp_accuracy=blosc2.FPAccuracy.HIGH)
    assert observed == [blosc2.FPAccuracy.HIGH] * 2


@pytest.mark.skipif(blosc2.IS_WASM or os.name == "nt", reason="Native POSIX TCC execution")
def test_evaluation_time_and_udf_policy(capfd, automatic_native_runtime):
    arr = blosc2.asarray(np.arange(32, dtype=np.float64))
    expr = arr + 1
    udf = blosc2.lazyudf(kernel, (arr,), dtype=arr.dtype, jit=False)
    with blosc2.jit_options(jit=True, jit_backend="tcc", trace=True):
        np.testing.assert_array_equal(expr.compute()[:], np.arange(32) + 1)
        assert "jit runtime built:" in capfd.readouterr().err
        np.testing.assert_array_equal(udf[:], np.arange(32) * 2 + 1)
        assert "request=2" in capfd.readouterr().err
    assert blosc2.get_jit_options()["trace"] is False


@pytest.mark.skipif(blosc2.IS_WASM or os.name == "nt", reason="Native POSIX CC backend")
def test_probe_uses_configured_backend(tmp_path, capfd):
    with blosc2.jit_options(jit_backend="cc", compiler="/no/compiler", cache_dir=tmp_path, trace=True):
        status = blosc2.validate_dsl_jit(kernel, (np.float64,), np.float64)
    assert status["compiled"]
    assert not status["jit"]
    assert "c compiler unavailable" in capfd.readouterr().err


@pytest.mark.skipif(blosc2.IS_WASM or os.name == "nt", reason="Native POSIX CC backend")
def test_native_cc_options_and_cache_identity(tmp_path, capfd):
    if shutil.which("cc") is None:
        pytest.skip("CC unavailable")
    before = dict(os.environ)
    cache = tmp_path / "direct cache's $data"
    with blosc2.jit_options(
        jit=True, jit_backend="cc", compiler="cc", cflags="-O1", cache_dir=cache, trace=True
    ):
        blosc2.linspace(0, 9, 64)
        cold = capfd.readouterr()
        assert cold.out == ""
        assert "compiler=cc" in cold.err
        assert "jit runtime built:" in cold.err
        assert list(cache.glob("kernel_*.meta"))
        assert not (cache / "miniexpr-jit").exists()
        blosc2.linspace(0, 9, 64)
        assert "jit runtime hit:" in capfd.readouterr().err
        blosc2.linspace(0, 9, 64, trace=False)
        assert capfd.readouterr() == ("", "")
        assert len(list(cache.glob("kernel_*.meta"))) == 1
        blosc2.linspace(0, 9, 64, cflags="-O2")
        assert "jit runtime built:" in capfd.readouterr().err
        assert len(list(cache.glob("kernel_*.meta"))) == 2
        blosc2.linspace(0, 9, 64, compiler="/no/compiler")
        assert "c compiler unavailable" in capfd.readouterr().err
        second = tmp_path / "second-cache"
        blosc2.linspace(0, 9, 64, cache_dir=second)
        assert "jit runtime built:" in capfd.readouterr().err
        assert list(second.glob("kernel_*.meta"))
    assert dict(os.environ) == before


@pytest.mark.skipif(blosc2.IS_WASM or os.name == "nt", reason="Native POSIX TCC execution")
def test_environment_overrides_and_tcc_ignores_cc_settings(tmp_path, capfd, monkeypatch):
    monkeypatch.setenv("ME_DSL_JIT_COMPILER", "tcc")
    with blosc2.jit_options(
        jit=True, jit_backend="cc", compiler="/no/compiler", cache_dir=tmp_path / "cache", trace=True
    ):
        blosc2.arange(64)
    assert "compiler=tcc" in capfd.readouterr().err
    assert not list(tmp_path.iterdir())
    monkeypatch.setenv("ME_DSL_TRACE", "0")
    with blosc2.jit_options(trace=True):
        blosc2.arange(67)
    assert capfd.readouterr() == ("", "")


@pytest.mark.parametrize("backend", ["tcc", "cc"])
def test_synthesized_backend_respects_environment_and_source(monkeypatch, backend):
    from blosc2.lazyexpr import _apply_jit_backend_pragma

    monkeypatch.setenv("ME_DSL_JIT_COMPILER", backend)
    other = "cc" if backend == "tcc" else "tcc"
    inputs = {"x": np.arange(4, dtype=np.float64)}
    assert _apply_jit_backend_pragma("x + 1", inputs, other).startswith(f"# me:compiler={backend}\n")
    source = f"# me:compiler={other}\ndef k(x):\n    return x + 1\n"
    assert _apply_jit_backend_pragma(source, inputs, backend) == source
    commented = "# me:fp=strict\ndef k(x):\n    return x\n"
    assert _apply_jit_backend_pragma(commented, inputs, other) == f"# me:compiler={backend}\n{commented}"


@pytest.mark.parametrize("backend", ["tcc", "cc"])
@pytest.mark.parametrize("jit", [False, True])
def test_reduction_backend_preserves_scalar_accumulator(monkeypatch, backend, jit, automatic_native_runtime):
    import importlib

    lazyexpr = importlib.import_module("blosc2.lazyexpr")

    def reject_elementwise_wrapper(*args):
        pytest.fail("Scalar reductions must not be wrapped in elementwise DSL source")

    monkeypatch.setattr(lazyexpr, "_apply_jit_backend_pragma", reject_elementwise_wrapper)
    original = blosc2.NDArray._set_pref_expr
    calls = []
    typed_calls = []

    def capture(self, expression, inputs, fp_accuracy, aux_reduc=None, **kwargs):
        assert aux_reduc is not None
        assert kwargs["jit"] is False  # Prevent native auto-lifting as well.
        calls.append(expression)
        return original(self, expression, inputs, fp_accuracy, aux_reduc, **kwargs)

    original_menudet = blosc2.NDArray._execute_menudet_prefilter

    def capture_menudet(self, *args, **kwargs):
        typed_calls.append(kwargs.get("reduction_op"))
        return original_menudet(self, *args, **kwargs)

    monkeypatch.setattr(blosc2.NDArray, "_set_pref_expr", capture)
    monkeypatch.setattr(blosc2.NDArray, "_execute_menudet_prefilter", capture_menudet)
    values = np.arange(128, dtype=np.float64)
    expr = blosc2.asarray(values) * 2 + 1
    assert expr.sum(jit=jit, jit_backend=backend) == (values * 2 + 1).sum()
    assert not calls
    if getattr(blosc2.blosc2_ext, "_b2nd_exec_automatic_schedule_available", lambda: False)():
        assert not typed_calls
        assert expr._native_execution_report["route"] == "c-blosc2-typed-storage"
    elif not blosc2.IS_WASM:
        assert typed_calls == [1]


@pytest.mark.skipif(blosc2.IS_WASM or os.name == "nt", reason="POSIX compiler-output injection")
def test_compiler_output(tmp_path, capfd):
    compiler = tmp_path / "bad cc's executable"
    compiler.write_text("#!/bin/sh\necho scoped-compiler-output >&2\nexit 1\n")
    compiler.chmod(0o700)
    with blosc2.jit_options(
        jit=True, jit_backend="cc", compiler=compiler, cache_dir=tmp_path / "cache", compiler_output=True
    ):
        blosc2.linspace(0, 3, 71)
    captured = capfd.readouterr()
    assert "scoped-compiler-output" in captured.err
    assert "jit runtime fallback:" not in captured.err


@pytest.mark.skipif(blosc2.IS_WASM or os.name == "nt", reason="Native POSIX CC backend")
@pytest.mark.parametrize(
    ("variable", "value", "reason"),
    [
        ("CC", "/no/env/compiler", "c compiler unavailable"),
        ("CFLAGS", "-invalid-blosc2-option", "explicit compiler flags"),
    ],
)
def test_cc_environment_precedence(tmp_path, capfd, monkeypatch, variable, value, reason):
    monkeypatch.setenv(variable, value)
    monkeypatch.setenv("ME_DSL_JIT_CACHE_DIR", str(tmp_path / "env-cache"))
    with blosc2.jit_options(
        jit=True,
        jit_backend="cc",
        compiler="cc",
        cflags="-O1",
        cache_dir=tmp_path / "python-cache",
        trace=True,
    ):
        blosc2.linspace(0, 11, 79)
    assert reason in capfd.readouterr().err
    assert (tmp_path / "env-cache").exists() == (variable == "CC")
    assert not (tmp_path / "python-cache").exists()
