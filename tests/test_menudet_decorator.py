from __future__ import annotations

import numpy as np
import pytest

import blosc2
from blosc2.dsl_kernel import SourceKernel
from blosc2.graph_plan import NativeGraph
from conftest import admitted_tasks


@blosc2.menudet
def inferred(x, y):
    return x + (y - 1)


@blosc2.menudet
def annotated(x: np.float64, y: np.float64) -> np.float64:
    return x + (y - 1)


def test_decorator_returns_menudet_function():
    assert isinstance(inferred, blosc2.MenudetFunction)


def test_menudet_public_names(native_graph_runtime):
    for name in ("MenudetFunction", "MenudetKernel", "MenudetError", "validate_menudet"):
        assert name in blosc2.__all__
    for name in ("PortableKernel", "PortableArtifactError", "validate_portable_dsl"):
        assert not hasattr(blosc2, name)
        assert name not in blosc2.__all__
    x = np.arange(4.0)
    kernel = inferred.specialize(x, x)
    assert isinstance(kernel, blosc2.MenudetKernel)
    assert not isinstance(kernel, blosc2.MenudetFunction)


@pytest.mark.parametrize("dtype", ["int8", "int32", "uint64", "float32", "float64"])
@pytest.mark.parametrize("compressed", [False, True])
def test_inferred_arrays(dtype, compressed, native_graph_runtime):
    x = np.arange(12).reshape(3, 4).astype(dtype)
    y = np.ones((1, 4), dtype=dtype)
    values = {"x": blosc2.asarray(x) if compressed else x, "y": y}
    lazy = inferred(**values)
    assert lazy.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(lazy[:], x + (y - 1))
    np.testing.assert_array_equal(lazy.compute()[:], x + (y - 1))


def test_annotations_and_no_cast(native_graph_runtime):
    x, y = np.arange(4.0), np.ones(4)
    np.testing.assert_array_equal(annotated(x, y)[:], x + y - 1)
    with pytest.raises(TypeError, match="expected dtype float64"):
        annotated(x.astype("float32"), y)


def test_specialization_cache_and_mutation(native_graph_runtime):
    x, y = np.arange(4.0), np.ones(4)
    kernel = inferred.specialize(x, y)
    assert kernel is inferred.specialize(y=y, x=x.reshape(2, 2))
    assert kernel is not inferred.specialize(x.astype("float32"), y.astype("float32"))
    lazy = inferred(x, y)
    x[:] = 10
    np.testing.assert_array_equal(lazy[:], np.full(4, 10.0))
    assert isinstance(kernel, blosc2.MenudetKernel)


@pytest.mark.parametrize(
    ("dtype", "jit", "annotate", "imports"),
    [
        ("float64", None, False, 1),
        ("float64", True, False, 1),
        ("float64", False, False, 1),
        ("int32", False, False, 1),
        ("float64", None, True, 1),
        ("float64", True, True, 1),
    ],
)
def test_specialization_reuses_validated_export(
    native_graph_runtime, monkeypatch, dtype, jit, annotate, imports
):
    import blosc2.menudet_kernel as menudet_result

    offset = 2

    def function(x):
        return x + offset

    if annotate:
        function.__annotations__["return"] = np.float64
    author = blosc2.menudet(jit=jit)(function)
    original_captures = menudet_result._export_captures
    original_import = blosc2.MenudetKernel.from_recipe
    captures, policies = [], []

    def record_captures(*args, **kwargs):
        captures.append(None)
        return original_captures(*args, **kwargs)

    def record_import(cls, recipe, input_dtypes, *, jit=None):
        policies.append(jit)
        return original_import(recipe, input_dtypes, jit=jit)

    monkeypatch.setattr(menudet_result, "_export_captures", record_captures)
    monkeypatch.setattr(blosc2.MenudetKernel, "from_recipe", classmethod(record_import))
    x = np.arange(4, dtype=dtype)
    kernel = author.specialize(x)
    np.testing.assert_array_equal(kernel.evaluate_block({"x": x}), x + offset)
    assert kernel.output_dtype == x.dtype
    assert len(captures) == 1
    assert len(policies) == imports
    assert policies[-1] is jit
    assert kernel is author.specialize(x)
    assert len(policies) == imports


def test_interpretation_and_python_never_called(native_graph_runtime, monkeypatch):
    @blosc2.menudet(jit=False)
    def k(x: np.float64) -> np.float64:
        return x * 2

    def forbidden(*args, **kwargs):
        pytest.fail("Original Python function executed")

    monkeypatch.setattr(SourceKernel, "__call__", forbidden)
    monkeypatch.setattr(k._author, "func", forbidden)
    x = np.arange(4.0)
    np.testing.assert_array_equal(k(x)[:], x * 2)
    assert not k.specialize(x).has_jit


def test_default_expression_interpretation(native_graph_runtime):
    @blosc2.menudet
    def k(x):
        return x + 1

    assert k._jit is None
    x = np.arange(4.0)
    assert k.specialize(x).execution_kind == "expression"
    assert not k.specialize(x).has_jit
    np.testing.assert_array_equal(k(x)[:], x + 1)


def test_automatic_program_and_explicit_overrides(native_graph_runtime, monkeypatch):
    monkeypatch.delenv("ME_DSL_JIT", raising=False)

    @blosc2.menudet
    def program(x):
        y = x * 2
        return y + 1

    @blosc2.menudet
    def expression(x):
        return x * 2 + 1

    x = np.arange(7.0)
    automatic = program.specialize(x)
    assert automatic.execution_kind == "program"
    forced = blosc2.MenudetKernel.from_json(automatic.to_json(), jit=True)
    assert automatic.has_jit == forced.has_jit
    for author in (program, expression):
        with blosc2.jit_options(jit=False):
            interpreted = author.specialize(x)
            assert not interpreted.has_jit
        with blosc2.jit_options(jit=True):
            compiled = author.specialize(x)
            assert compiled is not interpreted
            assert compiled.has_jit == blosc2.MenudetKernel.from_json(compiled.to_json(), jit=True).has_jit
        np.testing.assert_array_equal(author(x)[:], x * 2 + 1)


@pytest.mark.parametrize("environment", ["ME_DSL_JIT", "BLOSC_ME_JIT"])
def test_automatic_specialization_environment_override(native_graph_runtime, monkeypatch, environment):
    @blosc2.menudet
    def expression(x):
        return x + 1

    monkeypatch.delenv("ME_DSL_JIT", raising=False)
    monkeypatch.delenv("BLOSC_ME_JIT", raising=False)
    x = np.arange(7.0)
    interpreted = expression.specialize(x)
    assert not interpreted.has_jit
    monkeypatch.setenv(environment, "1")
    compiled = expression.specialize(x)
    assert compiled is not interpreted
    assert compiled.has_jit == blosc2.MenudetKernel.from_json(compiled.to_json(), jit=True).has_jit


@pytest.mark.parametrize("compiler", ["tcc", "cc"])
def test_source_compiler_pragma_overrides_automatic_classification(native_graph_runtime, compiler):
    import json

    x = np.arange(7.0)
    artifact = json.loads(inferred.specialize(x, x).to_json())
    artifact["source"] = f"# me:compiler={compiler}\n" + artifact["source"]
    automatic = blosc2.MenudetKernel.from_json(json.dumps(artifact))
    forced = blosc2.MenudetKernel.from_json(json.dumps(artifact), jit=True)
    assert automatic.execution_kind == "expression"
    assert automatic.has_jit == forced.has_jit
    assert not blosc2.MenudetKernel.from_json(json.dumps(artifact), jit=False).has_jit


def test_libm_kernel_roundtrip(native_graph_runtime):
    # Numerical/operator matrices live in miniexpr. Check decorator binding,
    # lazy reads and native artifact reconstruction with the resolved callbacks.
    @blosc2.menudet
    def trig(x):
        return np.sin(x) + np.cos(x) + 1

    x = np.linspace(-np.pi, np.pi, 257)
    expected = np.sin(x) + np.cos(x) + 1
    np.testing.assert_allclose(trig(x)[:], expected, rtol=1e-14, atol=1e-14)
    kernel = blosc2.MenudetKernel.from_json(trig.specialize(x).to_json())
    np.testing.assert_allclose(kernel.evaluate({"x": x}), expected, rtol=1e-14, atol=1e-14)


def test_binding_defaults_and_scalars(native_graph_runtime):
    @blosc2.menudet(jit=False)
    def k(x, y: np.float64 = 2.0):
        return x + y

    x = np.arange(4.0)
    np.testing.assert_array_equal(k(x)[:], x + 2)
    np.testing.assert_array_equal(k(y=3.0, x=x)[:], x + 3)
    with pytest.raises(TypeError, match="missing"):
        k()
    with pytest.raises(TypeError, match="unannotated inputs"):
        inferred(1, 2)


def test_capture_snapshot(native_graph_runtime, monkeypatch):
    import blosc2.menudet_kernel as menudet_result

    scale = 2

    @blosc2.menudet(jit=False)
    def k(x):
        return x * scale

    def forbidden(*args, **kwargs):
        pytest.fail("Specialization repeated fixed-source capture analysis")

    monkeypatch.setattr(menudet_result, "capture_analysis", forbidden)
    scale = 7
    for dtype in ("float32", "float64"):
        x = np.arange(4).astype(dtype)
        np.testing.assert_array_equal(k(x)[:], x * 2)


def test_inferred_statement_return(native_graph_runtime):
    @blosc2.menudet(jit=False)
    def k(x):
        y = x * 2
        return y + 1

    x = np.arange(4, dtype="int32")
    assert k(x).dtype == np.dtype("int32")
    np.testing.assert_array_equal(k(x)[:], x * 2 + 1)


def test_block_reduction_contract(native_graph_runtime):
    @blosc2.menudet(jit=False, cardinality="block_scalar", partitions=(2,))
    def k(x: np.int32) -> np.int64:
        return block_sum(x)  # noqa: F821 -- native Menudet builtin

    np.testing.assert_array_equal(k(np.arange(4, dtype="int32"))[:], [1, 5])


def test_required_jit_unavailable(native_graph_runtime, monkeypatch):
    @blosc2.menudet(require_jit=True)
    def k(x: np.float64) -> np.float64:
        return x + 1

    monkeypatch.setattr(blosc2.MenudetKernel, "has_jit", property(lambda self: False))
    with pytest.raises(RuntimeError, match="Required Menudet JIT"):
        k(np.arange(4.0))


def test_invalid_decorator_options():
    with pytest.raises(ValueError, match="conflicts"):
        blosc2.menudet(jit=False, require_jit=True)(inferred.__wrapped__)
    with pytest.raises(TypeError, match="must be bool"):
        blosc2.menudet(jit="tcc")(inferred.__wrapped__)
    with pytest.raises(TypeError, match="ordinary Python function"):
        blosc2.menudet(np.add)


def test_unsupported_annotations():
    with pytest.raises(TypeError, match="dtype annotation"):

        @blosc2.menudet
        def bad(x: list) -> np.float64:
            return x


@pytest.mark.parametrize("route", ["resident", "block"])
def test_native_execution_error_not_replayed(native_graph_runtime, monkeypatch, route):
    lazy = inferred(np.arange(4.0), np.ones(4))

    def failed(*args, **kwargs):
        raise blosc2.MenudetError("Invocation failed", status="evaluation_error")

    if route == "resident":
        if getattr(blosc2.blosc2_ext, "_b2nd_exec_available", lambda: False)():
            monkeypatch.setattr("blosc2.typed_graph.TypedGraphSchedule.execute_arrays", failed)
        else:
            monkeypatch.setattr("blosc2.native_graph.execute_resident", failed)
    else:
        monkeypatch.delattr(lazy.kernel, "_resident_plan")
        monkeypatch.setattr(lazy.kernel, "_cblosc2_handle", lambda: None)
        monkeypatch.setattr(blosc2.MenudetKernel, "evaluate_block", failed)
    with pytest.raises(blosc2.MenudetError, match="Invocation failed"):
        lazy[:]


def test_arithmetic_specialization_borrows_native_inference(native_graph_runtime, monkeypatch):
    author = blosc2.menudet(inferred.__wrapped__)
    x = np.arange(1000, dtype="int64")
    y = x + 1

    def forbidden(*args, **kwargs):
        pytest.fail("Arithmetic specialization re-imported a Menudet artifact")

    with monkeypatch.context() as patch:
        patch.setattr(blosc2.MenudetKernel, "from_json", forbidden)
        kernel = author.specialize(x, y)
        assert kernel.output_dtype == x.dtype
        assert kernel.inferred_dtype == x.dtype
        assert kernel is author.specialize(x, y)
        np.testing.assert_array_equal(kernel.lazy({"x": x, "y": y})[:], x + (y - 1))
    restored = blosc2.MenudetKernel.from_json(kernel.to_json())
    np.testing.assert_array_equal(restored.evaluate({"x": x, "y": y}), x + (y - 1))


@pytest.mark.skipif(blosc2.IS_WASM, reason="Parallel resident execution requires host threads")
def test_arithmetic_resident_rebinds_and_reuses_schedule(native_graph_runtime, monkeypatch):
    author = blosc2.menudet(inferred.__wrapped__)
    x = np.arange(1_000_000, dtype="int64")
    y = x + 1
    lazy = author(x, y)
    monkeypatch.setattr(blosc2, "nthreads", 2)
    first = lazy[:]
    typed = getattr(blosc2.blosc2_ext, "_b2nd_exec_available", lambda: False)()
    schedule = lazy._borrowed_native[1] if typed else lazy._resident_native[2]
    lazy.inputs["x"] = x + 10
    monkeypatch.setattr(blosc2, "nthreads", 4)
    second = lazy[:]
    assert (lazy._borrowed_native[1] if typed else lazy._resident_native[2]) is schedule
    assert lazy._source_execution_report["tasks" if typed else "threads"] == (
        admitted_tasks(4) if typed else 4
    )
    assert not np.shares_memory(first, second)
    np.testing.assert_array_equal(first, x + (y - 1))
    np.testing.assert_array_equal(second, x + 10 + (y - 1))


def test_arithmetic_threadless_large_read(native_graph_runtime, monkeypatch):
    x = np.arange(300_003, dtype="int64")
    author = blosc2.menudet(inferred.__wrapped__)
    monkeypatch.setattr(blosc2, "IS_WASM", True)

    def forbidden(*args, **kwargs):
        pytest.fail("Threadless arithmetic scheduled host workers")

    monkeypatch.setattr("blosc2.resident_execution.resident_pool", forbidden)
    np.testing.assert_array_equal(author(x, x)[:], x + (x - 1))


@pytest.mark.parametrize("options", [{"cflags": "-O1"}, {"jit": True, "cache_dir": "cache"}])
def test_arithmetic_retains_explicit_compiler_options(native_graph_runtime, monkeypatch, tmp_path, options):
    author = blosc2.menudet(inferred.__wrapped__)
    x = np.arange(17, dtype="int64")

    def forbidden(*args, **kwargs):
        pytest.fail("Arithmetic graph preparation bypassed explicit compiler options")

    monkeypatch.setattr(NativeGraph, "from_expression", forbidden)
    options = {**options, "cache_dir": tmp_path}
    with blosc2.jit_options(**options):
        np.testing.assert_array_equal(author(x, x)[:], x + (x - 1))


def test_unavailable_return_inference(native_graph_runtime, monkeypatch):
    @blosc2.menudet(jit=False)
    def k(x):
        return x + 1

    monkeypatch.setattr(blosc2.MenudetKernel, "inferred_dtype", property(lambda self: None))
    with pytest.raises(TypeError, match="return dtype annotation"):
        k(np.arange(4.0))


def test_full_read_fast_path_preserves_block_reduction(native_graph_runtime, monkeypatch):
    @blosc2.menudet(jit=False)
    def k(x: np.int32) -> np.int64:
        return x - block_sum(x)  # noqa: F821 -- native Menudet builtin

    x = np.arange(4, dtype="int32")
    lazy = k(x)

    def forbidden(*args, **kwargs):
        pytest.fail("Full single-group read built a selection-index array")

    monkeypatch.setattr(np, "arange", forbidden)
    np.testing.assert_array_equal(lazy[:], [-6, -5, -4, -3])


def test_full_read_fast_path_preserves_coordinates(native_graph_runtime):
    @blosc2.menudet(jit=False, ndim=1)
    def k(x: np.float64) -> np.float64:
        return x + _i0 + _n0  # noqa: F821 -- native coordinate context

    np.testing.assert_array_equal(k(np.ones(4))[:], [5, 6, 7, 8])


def test_decorated_artifact_is_standalone(native_graph_runtime):
    x, y = np.arange(4.0), np.ones(4)
    artifact = annotated.specialize(x, y).to_json()
    kernel = blosc2.MenudetKernel.from_json(artifact, jit=False)
    np.testing.assert_array_equal(kernel.evaluate_array({"x": x, "y": y}), x + (y - 1))


def test_none_is_not_a_dtype_annotation():
    with pytest.raises(TypeError, match="dtype annotation: None"):

        @blosc2.menudet
        def bad(x) -> None:
            return x


def test_menudet_preserves_docstring_pragmas():
    @blosc2.menudet
    def pragma_kernel(x: np.float64) -> np.float64:
        """
        # me:compiler=cc
        # me:fp=fast
        """
        return np.sin(x) + 1.0

    x = np.array([0.5, 1.0], dtype=np.float64)
    kernel = pragma_kernel.specialize(x)
    assert kernel._info["fp_mode"] == "fast"
    assert "compiler=cc" in kernel._info["source"]
    np.testing.assert_allclose(kernel.evaluate({"x": x}), np.sin(x) + 1.0)


def test_execution_info_tracks_environment_and_preserves_artifact(monkeypatch, capsys):
    @blosc2.menudet(jit=False)
    def wave(x):
        """
        # me:math=sleef
        # me:ulp=u10
        # me:fp=fast
        # me:compiler=cc
        """
        return np.sin(x)

    monkeypatch.setenv("ME_SIMD_MATH_BACKEND", "scalar")
    monkeypatch.setenv("ME_DSL_FP_MODE", "strict")
    monkeypatch.setenv("ME_DSL_JIT_COMPILER", "tcc")
    x = np.arange(4.0)
    with blosc2.compute_options(trace=True, math_backend="system"):
        kernel = wave.specialize(x)
    assert kernel.execution_info == {
        "jit": False,
        "math_backend": {
            "effective": "scalar",
            "source": "env:ME_SIMD_MATH_BACKEND",
            "overridden": "pragma:sleef",
        },
        "fp_mode": {"effective": "strict", "source": "env:ME_DSL_FP_MODE", "overridden": "pragma:fast"},
        "jit_backend": {
            "effective": None,
            "source": "env:ME_DSL_JIT_COMPILER",
            "requested": "tcc",
            "overridden": "pragma:cc",
        },
        "sleef_accuracy": {
            "effective": None,
            "source": "env:ME_SIMD_MATH_BACKEND",
            "overridden": "pragma:u10",
        },
    }
    assert (
        "math_backend=scalar (env:ME_SIMD_MATH_BACKEND) overriding pragma:sleef" in capsys.readouterr().err
    )
    assert "# me:compiler=tcc" in kernel._info["source"]
    assert "# me:math=sleef" in kernel.to_json()
    assert "# me:ulp=u10" in kernel.to_json()
    monkeypatch.setenv("ME_SIMD_MATH_BACKEND", "system")
    assert kernel.execution_info["math_backend"]["effective"] == "scalar"
    assert wave.specialize(x).execution_info["math_backend"]["effective"] == "system"
    np.testing.assert_allclose(kernel.evaluate({"x": x}), np.sin(x))


@pytest.mark.parametrize("name", ["ME_SIMD_MATH_BACKEND", "ME_DSL_FP_MODE", "ME_DSL_JIT_COMPILER"])
def test_execution_info_rejects_invalid_environment(monkeypatch, name):
    @blosc2.menudet(jit=False)
    def wave(x):
        """
        # me:math=system
        # me:fp=strict
        # me:compiler=tcc
        """
        return np.sin(x)

    monkeypatch.setenv(name, "invalid")
    with pytest.raises(blosc2.MenudetError, match=name):
        wave.specialize(np.arange(4.0))


def test_execution_info_for_automatic_expression(monkeypatch):
    for name in ("ME_SIMD_MATH_BACKEND", "ME_DSL_FP_MODE", "ME_DSL_JIT_COMPILER"):
        monkeypatch.delenv(name, raising=False)
    x = np.arange(4.0)
    with blosc2.compute_options(math_backend="system"):
        kernel = inferred.specialize(x, x)
    assert kernel.execution_info["math_backend"] == {"effective": "system", "source": "option:math_backend"}
    assert kernel.execution_info["fp_mode"] == {"effective": "strict", "source": "default"}


def test_specialization_applies_fp_accuracy_without_serializing_it(monkeypatch):
    from blosc2 import native_graph

    monkeypatch.delenv("ME_SIMD_MATH_BACKEND", raising=False)

    @blosc2.menudet(jit=False)
    def wave(x):
        return np.sin(x)

    x = np.arange(8.0)
    with blosc2.compute_options(fp_accuracy=None, math_backend=None):
        default = wave.specialize(x)
    with blosc2.compute_options(fp_accuracy=blosc2.FPAccuracy.HIGH, math_backend=None):
        high = wave.specialize(x)
    assert high is not default
    assert high.to_json() == default.to_json()
    if native_graph._expression_math_available("sleef"):
        assert high.execution_info["math_backend"] == {"effective": "sleef", "source": "option:fp_accuracy"}
        assert high.execution_info["sleef_accuracy"] == {"effective": "u10", "source": "option:fp_accuracy"}
    else:
        assert high.execution_info["math_backend"] == default.execution_info["math_backend"]
    with blosc2.compute_options(fp_accuracy=blosc2.FPAccuracy.MEDIUM, math_backend=None):
        medium = wave.specialize(x)
        expected = native_graph.preferred_expression_math(blosc2.FPAccuracy.MEDIUM)
    assert medium.to_json() == default.to_json()
    if expected:
        assert medium.execution_info["math_backend"] == {
            "effective": expected,
            "source": "option:fp_accuracy",
        }
    with blosc2.compute_options(fp_accuracy=blosc2.FPAccuracy.HIGH, math_backend="system"):
        system = wave.specialize(x)
    assert system.execution_info["math_backend"] == {"effective": "system", "source": "option:math_backend"}
    assert system.execution_info["sleef_accuracy"]["effective"] is None
    np.testing.assert_allclose(high.evaluate({"x": x}), np.sin(x))


def test_authored_sleef_accuracy_overrides_fp_accuracy(monkeypatch):
    monkeypatch.delenv("ME_SIMD_MATH_BACKEND", raising=False)

    @blosc2.menudet(jit=False)
    def wave(x) -> np.float64:
        """
        # me:math=sleef
        # me:ulp=u35
        """
        return np.sin(x)

    with blosc2.compute_options(fp_accuracy=blosc2.FPAccuracy.HIGH):
        try:
            kernel = wave.specialize(np.arange(4.0))
        except blosc2.MenudetError as error:
            if "requested math backend 'sleef' is unavailable" in str(error):
                pytest.skip("SLEEF is unavailable on this build")
            raise
    assert kernel.execution_info["sleef_accuracy"] == {"effective": "u35", "source": "pragma"}
