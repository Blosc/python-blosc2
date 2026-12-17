"""Qualification expectations must distinguish typed and compatibility builds."""

from types import SimpleNamespace

import pytest

import blosc2
import conftest


@pytest.mark.parametrize(
    ("platform", "typed", "expected"),
    [("win32", True, 1), ("win32", False, 4), ("linux", True, 4), ("emscripten", True, 4)],
)
def test_admitted_tasks_distinguishes_executor(monkeypatch, platform, typed, expected):
    monkeypatch.setattr(conftest, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr(blosc2.blosc2_ext, "_b2nd_exec_available", lambda: typed, raising=False)
    assert conftest.admitted_tasks(4) == expected
    assert conftest.admitted_storage_tasks(4) == expected
