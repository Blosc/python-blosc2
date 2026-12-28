"""Run migration tests against an isolated installed wheel, never an editable tree.

Use conda's blosc2 Python. --package is a pip --target installation, not a source
directory. The selected wheel supplies blosc2; the current environment supplies
pytest and dependencies. Startup .pth files are deliberately not processed.
"""

import argparse
import subprocess
import sys
import sysconfig
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--artifact", choices=("on", "off"), required=True)
    parser.add_argument("--test", action="append", default=[])
    parser.add_argument("--junit", type=Path)
    parser.add_argument("--capabilities", type=Path, help="Record backend/FP capabilities as JSON")
    args = parser.parse_args()
    package = args.package.resolve()
    repo = Path(__file__).resolve().parents[1]
    tests = args.test or sorted(
        {
            str(path.relative_to(repo))
            for pattern in (
                "test_b2nd_exec*.py",
                "test_native_graph*.py",
                "test_native_expression_ingestion.py",
                "test_menudet*.py",
                "test_native_first.py",
                "test_lazyexpr*.py",
                "test_expression_graph*.py",
                "test_storage_readers.py",
                "test_execution_cleanup.py",
                "test_resident_prefilter.py",
            )
            for path in (repo / "tests").glob(pattern)
        }
    )
    roots = [str(package), sysconfig.get_path("purelib"), sysconfig.get_path("platlib")]
    caps_path = str(args.capabilities.resolve()) if args.capabilities else None
    code = f"""
import sys
sys.path[:0] = {roots!r}
from pathlib import Path
import blosc2
import pytest
root = Path({str(package)!r})
assert Path(blosc2.__file__).is_relative_to(root), blosc2.__file__
assert Path(blosc2.blosc2_ext.__file__).is_relative_to(root), blosc2.blosc2_ext.__file__
assert blosc2.blosc2_ext._b2nd_exec_available()
assert blosc2.blosc2_ext.menudet_legacy_adapter_available() is {args.artifact == "on"!r}
print("Python package:", blosc2.__file__, flush=True)
print("Native module:", blosc2.blosc2_ext.__file__, flush=True)
import json, platform
import numpy as np
from blosc2.graph_plan import NativeGraph
probe = NativeGraph.from_expression("x + 1", {{"x": "float64"}}, jit=True, _executor="c-blosc2")
_, probe_report = probe.specialize({{"x": ("float64", (16,))}}).execute({{"x": np.arange(16.0)}})
capabilities = {{
    "platform": sys.platform,
    "machine": platform.machine(),
    "python": platform.python_version(),
    "artifact_adapter": blosc2.blosc2_ext.menudet_legacy_adapter_available(),
    "wasm": blosc2.IS_WASM,
    "has_jit": bool(probe.info().get("has_jit")),
    "fp_observed": bool(probe_report.get("fp_supported")),
    "admitted_tasks": probe_report.get("tasks"),
}}
print(json.dumps(capabilities, sort_keys=True), flush=True)
if {caps_path!r}:
    Path({caps_path!r}).write_text(json.dumps(capabilities, indent=2, sort_keys=True))
raise SystemExit(pytest.main(
    ["-n", "0", "--override-ini=addopts=", "--tb=short", "-q"]
    + {["--junitxml=" + str(args.junit.resolve())] if args.junit else []!r}
    + {tests!r}
))
"""
    result = subprocess.run([sys.executable, "-S", "-c", code], cwd=repo)
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
