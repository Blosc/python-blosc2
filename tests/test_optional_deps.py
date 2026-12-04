#######################################################################
# Copyright (c) 2019-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#######################################################################

"""Regression tests verifying blosc2 works without optional dependencies.

Specifically verifies that httpx, pydantic, and rich are not required for
importing blosc2, running blosc2.print_versions(), or validating CTable rows,
and that clear ImportError messages are raised when optional features are
invoked without those packages installed.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys

import pytest

import blosc2

_BLOCKER_PREAMBLE = """
import importlib.abc
import sys

_BLOCKED = {"httpx", "pydantic", "rich"}

class _Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in _BLOCKED:
            raise ImportError(f"Blocked optional dependency: {fullname}")
        return None

for _name in list(sys.modules):
    if _name.split(".")[0] in _BLOCKED:
        del sys.modules[_name]
sys.meta_path.insert(0, _Blocker())
"""


def _run_without_optional_deps(body: str) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable]
    if sys.flags.no_site:
        cmd.append("-S")
    cmd.extend(["-c", _BLOCKER_PREAMBLE + "\n" + body])
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    return res


def _run_ctable_validation_checks() -> None:
    from dataclasses import dataclass

    @dataclass
    class Row:
        id: int = blosc2.field(blosc2.int64(ge=0))
        ratio: float = blosc2.field(blosc2.float64(gt=0.0, lt=10.0), default=1.0)
        tag: str = blosc2.field(blosc2.string(min_length=2, max_length=6, pattern=r"^[a-z]+$"), default="ok")
        code: bytes = blosc2.field(blosc2.bytes(min_length=1, max_length=4), default=b"a")
        score: int = blosc2.field(blosc2.int64(ge=0, nullable=True), default=None)

    t = blosc2.CTable(Row, expected_size=4)
    t.append((1,))
    t.append({"id": 2, "ratio": 5.5, "tag": "good", "code": b"xy", "score": 10})
    assert len(t) == 2

    for bad in [
        (-1,),
        (1, 0.0),
        (1, 10.0),
        (1, 1.0, "a"),
        (1, 1.0, "toolong"),
        (1, 1.0, "BAD"),
        (1, 1.0, "ok", b""),
        (1, 1.0, "ok", b"12345"),
        {"id": 1, "score": -5},
    ]:
        with pytest.raises(ValueError):
            t.append(bad)


def test_import_and_print_versions_without_optional_deps(capsys):
    if blosc2.IS_WASM:
        blosc2.print_versions()
        out = capsys.readouterr().out
        assert "Python-Blosc2 version:" in out
        if importlib.util.find_spec("httpx") is None:
            assert "httpx version: not installed" in out
        return

    res = _run_without_optional_deps(
        """
import blosc2
blosc2.print_versions()
"""
    )
    assert "Python-Blosc2 version:" in res.stdout
    assert "httpx version: not installed" in res.stdout


def test_ctable_validation_without_pydantic():
    if blosc2.IS_WASM:
        _run_ctable_validation_checks()
        return

    _run_without_optional_deps(
        """
from dataclasses import dataclass
import blosc2

@dataclass
class Row:
    id: int = blosc2.field(blosc2.int64(ge=0))
    ratio: float = blosc2.field(blosc2.float64(gt=0.0, lt=10.0), default=1.0)
    tag: str = blosc2.field(blosc2.string(min_length=2, max_length=6, pattern=r"^[a-z]+$"), default="ok")
    code: bytes = blosc2.field(blosc2.bytes(min_length=1, max_length=4), default=b"a")
    score: int = blosc2.field(blosc2.int64(ge=0, nullable=True), default=None)

t = blosc2.CTable(Row, expected_size=4)
t.append((1,))
t.append({"id": 2, "ratio": 5.5, "tag": "good", "code": b"xy", "score": 10})
assert len(t) == 2

for bad in [
    (-1,),
    (1, 0.0),
    (1, 10.0),
    (1, 1.0, "a"),
    (1, 1.0, "toolong"),
    (1, 1.0, "BAD"),
    (1, 1.0, "ok", b""),
    (1, 1.0, "ok", b"12345"),
    {"id": 1, "score": -5},
]:
    try:
        t.append(bad)
    except ValueError:
        pass
    else:
        raise AssertionError(f"Expected ValueError for {bad!r}")
"""
    )


def test_missing_httpx_raises_clear_importerror():
    if blosc2.IS_WASM:
        if importlib.util.find_spec("httpx") is not None:
            pytest.skip("httpx is installed in this environment")
        with pytest.raises(ImportError, match=r"blosc2\[remote\]"):
            blosc2.c2array._httpx()
        return

    _run_without_optional_deps(
        """
import blosc2.c2array

try:
    blosc2.c2array._httpx()
except ImportError as exc:
    assert "blosc2[remote]" in str(exc)
else:
    raise AssertionError("Expected ImportError when httpx is missing")
"""
    )


def test_missing_pydantic_build_validator_model_raises_clear_importerror():
    if blosc2.IS_WASM:
        if importlib.util.find_spec("pydantic") is not None:
            pytest.skip("pydantic is installed in this environment")
        from dataclasses import dataclass

        from blosc2.schema_compiler import compile_schema
        from blosc2.schema_validation import build_validator_model

        @dataclass
        class Row:
            x: int = blosc2.field(blosc2.int64(ge=0))

        schema = compile_schema(Row)
        with pytest.raises(ImportError, match="pydantic"):
            build_validator_model(schema)
        return

    _run_without_optional_deps(
        """
from dataclasses import dataclass
import blosc2
from blosc2.schema_compiler import compile_schema
from blosc2.schema_validation import build_validator_model

@dataclass
class Row:
    x: int = blosc2.field(blosc2.int64(ge=0))

schema = compile_schema(Row)
try:
    build_validator_model(schema)
except ImportError as exc:
    assert "pydantic" in str(exc)
else:
    raise AssertionError("Expected ImportError when pydantic is missing")
"""
    )


if __name__ == "__main__":
    pytest.main(["-v", __file__])
