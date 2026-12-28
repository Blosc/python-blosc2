"""Worker admission and the mandatory Python execution API."""

from types import SimpleNamespace

import pytest

import blosc2
import conftest


@pytest.mark.parametrize(("platform", "expected"), [("win32", 1), ("linux", 4), ("emscripten", 4)])
def test_admitted_tasks(monkeypatch, platform, expected):
    monkeypatch.setattr(conftest, "sys", SimpleNamespace(platform=platform))
    assert blosc2.blosc2_ext._b2nd_exec_available()
    assert conftest.admitted_tasks(4) == expected
    assert conftest.admitted_storage_tasks(4) == expected
