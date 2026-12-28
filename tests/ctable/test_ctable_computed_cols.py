#######################################################################
# Copyright (c) 2019-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#######################################################################

"""Tests for computed (virtual) columns on CTable."""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Event

import numpy as np
import pytest

import blosc2
from blosc2 import CTable
from blosc2.dsl_kernel import SourceKernel as DSLKernel


@pytest.mark.skipif(sys.platform in {"emscripten", "wasi"}, reason="Runtime does not provide Python threads")
@pytest.mark.parametrize("computed", [False, True])
def test_safe_column_graph_observes_update_at_controlled_read_boundary(monkeypatch, computed):
    from blosc2.ctable import Column

    table = _make_invoice_table(8)
    if computed:
        with blosc2.expression_evaluation("safe"):
            table.add_computed_column("adjusted", lambda cols: cols["qty"] + 1)
    name = "adjusted" if computed else "qty"
    expr = blosc2.lazyexpr("x * 2", {"x": table[name]}, evaluation="safe")
    entered, resume = Event(), Event()
    original = Column._values_from_key

    def paused_read(self, key):
        if self._table_ref is table and self._col_name == name and not resume.is_set():
            entered.set()
            assert resume.wait(10)
        return original(self, key)

    monkeypatch.setattr(Column, "_values_from_key", paused_read)
    # The read pauses BEFORE any native access. This exercises a permitted
    # between-read change, not simultaneous native writes or snapshot isolation.
    with ThreadPoolExecutor(max_workers=2) as pool:
        read = pool.submit(lambda: expr[:])
        try:
            assert entered.wait(10)
            update = pool.submit(lambda: table["qty"].__setitem__(slice(None), np.arange(11, 19)))
            update.result(timeout=10)
        finally:
            resume.set()
        expected = (np.arange(11, 19) + int(computed)) * 2
        np.testing.assert_array_equal(read.result(timeout=10), expected)
    np.testing.assert_array_equal(expr[:], expected)


# ---------------------------------------------------------------------------
# Fixtures / row types
# ---------------------------------------------------------------------------


@dataclass
class Invoice:
    price: float = blosc2.field(blosc2.float64())
    qty: int = blosc2.field(blosc2.int64())
    tax: float = blosc2.field(blosc2.float64(), default=0.1)


@dataclass
class Simple:
    x: float = blosc2.field(blosc2.float64())
    y: float = blosc2.field(blosc2.float64())


def _make_invoice_table(n: int = 10) -> CTable:
    data = [(float(i + 1), i + 1, 0.1) for i in range(n)]
    return CTable(Invoice, data)


def _make_simple_table(n: int = 5) -> CTable:
    data = [(float(i), float(i * 2)) for i in range(1, n + 1)]
    return CTable(Simple, data)


# ---------------------------------------------------------------------------
# 1. add_computed_column — basic
# ---------------------------------------------------------------------------


def test_add_computed_column_basic():
    t = _make_invoice_table()
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    assert "total" in t.col_names
    assert "total" in t._computed_cols
    assert "total" not in t._cols  # no physical storage


def test_computed_column_dtype():
    t = _make_invoice_table()
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    col = t["total"]
    assert np.issubdtype(col.dtype, np.floating)


def test_computed_column_dtype_override():
    t = _make_invoice_table()
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"], dtype=np.float32)
    assert t._computed_cols["total"]["dtype"] == np.dtype(np.float32)


def test_safe_column_admission_checks_cached_expression_before_dtype():
    t = _make_invoice_table()
    t.add_computed_column("total", "price * qty")

    class HostileCachedExpression:
        @property
        def dtype(self):
            pytest.fail("Read unadmitted computed-column metadata")

    t._computed_cols["total"]["lazy"] = HostileCachedExpression()
    with pytest.raises(blosc2.UnsafeDeserializationError, match="cached computed-column"):
        blosc2.lazyexpr("x + 1", {"x": t["total"]}, evaluation="safe")


def test_safe_column_admission_rejects_unknown_recipe_kind():
    t = _make_invoice_table()
    t.add_computed_column("total", "price * qty")
    t._computed_cols["total"]["kind"] = "unregistered"
    with pytest.raises(blosc2.UnsafeDeserializationError, match="recipe kind"):
        blosc2.lazyexpr("x + 1", {"x": t["total"]}, evaluation="safe")


@pytest.mark.parametrize("mutation", ["expression", "dependencies", "cached_operand"])
def test_safe_column_admission_rejects_recipe_cache_mismatch(mutation):
    t = _make_invoice_table()
    t.add_computed_column("total", "price * qty")
    recipe = t._computed_cols["total"]
    if mutation == "expression":
        recipe["expression"] = "o0 + o1"
    elif mutation == "dependencies":
        recipe["col_deps"] = list(reversed(recipe["col_deps"]))
    else:
        cached = recipe["lazy"]
        name = next(iter(cached.operands))
        cached.operands[name] = blosc2.asarray(cached.operands[name][:])
    with pytest.raises(ValueError, match="recipe/cache mismatch"):
        blosc2.lazyexpr("x + 1", {"x": t["total"]}, evaluation="safe")


def test_safe_computed_column_graph_tracks_append_and_delete():
    t = _make_invoice_table(3)
    t.add_computed_column("total", "price * qty")
    expr = blosc2.lazyexpr("x + 1", {"x": t["total"]}, evaluation="safe")
    np.testing.assert_array_equal(expr[:], [2, 5, 10])
    t.append((4.0, 4, 0.1))
    assert expr.shape == (4,)
    np.testing.assert_array_equal(expr[:], [2, 5, 10, 17])
    t.delete(0)
    assert expr.shape == (3,)
    np.testing.assert_array_equal(expr[:], [5, 10, 17])


@pytest.mark.parametrize(
    "mutation", ["hostile", "kernel_replacement", "artifact_replacement", "bindings", "dtype", "row_shape"]
)
def test_safe_menudet_column_checks_cached_kernel_before_dtype(monkeypatch, mutation):
    from test_menudet_lazy import kernel

    t = _make_invoice_table(3)
    t.add_computed_column("total", kernel("def k(x):\n    return x + 1\n"), inputs={"x": "qty"})
    expr = blosc2.lazyexpr("x + 1", {"x": t["total"]}, evaluation="safe")
    np.testing.assert_array_equal(expr[:], [3, 4, 5])

    class Hostile:
        @property
        def input_dtypes(self):
            pytest.fail("Read hostile portable column kernel")

        def items(self):
            pytest.fail("Read hostile portable column bindings")

        def __index__(self):
            pytest.fail("Coerced hostile portable row extent")

    recipe = t._computed_cols["total"]
    replacement = kernel("def k(x):\n    return x + 2\n")
    if mutation == "hostile":
        monkeypatch.setitem(recipe, "kernel", Hostile())
    elif mutation == "kernel_replacement":
        monkeypatch.setitem(recipe, "kernel", replacement)
    elif mutation == "artifact_replacement":
        monkeypatch.setitem(recipe, "artifact", replacement.to_json())
    elif mutation == "bindings":
        monkeypatch.setitem(recipe, "bindings", Hostile())
    elif mutation == "dtype":
        monkeypatch.setitem(recipe, "dtype", Hostile())
    else:
        monkeypatch.setitem(recipe, "row_shape", (Hostile(),))
    with pytest.raises((blosc2.UnsafeDeserializationError, ValueError)):
        expr.compute()


def test_safe_menudet_column_reuses_validated_native_handle(monkeypatch):
    from test_menudet_lazy import kernel

    t = _make_invoice_table(3)
    t.add_computed_column("total", kernel("def k(x):\n    return x + 1\n"), inputs={"x": "qty"})
    monkeypatch.setattr(
        blosc2.MenudetKernel,
        "from_json",
        lambda *a, **k: pytest.fail("Recompiled admitted cached artifact"),
    )
    expr = blosc2.lazyexpr("x + 1", {"x": t["total"]}, evaluation="safe")
    np.testing.assert_array_equal(expr[:], [3, 4, 5])
    np.testing.assert_array_equal(expr[:], [3, 4, 5])


def test_safe_menudet_column_metadata_does_not_evaluate_rows(monkeypatch):
    from test_menudet_lazy import kernel

    t = _make_invoice_table(3)
    t.add_computed_column("total", kernel("def k(x):\n    return x + 1\n"), inputs={"x": "qty"})
    with monkeypatch.context() as patch:
        patch.setattr(type(t), "_evaluate_menudet_rows", lambda *a, **k: pytest.fail("Evaluated metadata"))
        assert t["total"].dtype == np.dtype("int64")
        expr = blosc2.lazyexpr("x + 1", {"x": t["total"]}, evaluation="safe")
        assert expr.shape == (3,)
        assert expr.dtype == np.dtype("int64")
    np.testing.assert_array_equal(expr[:], [3, 4, 5])


def test_safe_column_admission_checks_cached_expression_operand_closure():
    t = _make_invoice_table()
    t.add_computed_column("total", "price * qty")

    class HostileInput:
        @property
        def dtype(self):
            pytest.fail("Read unadmitted computed-column input metadata")

    cached = t._computed_cols["total"]["lazy"]
    cached.operands[next(iter(cached.operands))] = HostileInput()
    with pytest.raises(blosc2.UnsafeDeserializationError, match="HostileInput"):
        blosc2.lazyexpr("x + 1", {"x": t["total"]}, evaluation="safe")


@pytest.mark.parametrize("dependency", ["validity", "mask"])
def test_safe_column_admission_checks_visibility_dependencies(dependency):
    from blosc2.ctable import Column

    t = _make_invoice_table()

    class HostileVisibility:
        @property
        def dtype(self):
            pytest.fail("Read unadmitted visibility metadata")

    column = Column(t, "price")
    if dependency == "validity":
        t._valid_rows = HostileVisibility()
    else:
        column._mask = HostileVisibility()
    with pytest.raises(blosc2.UnsafeDeserializationError, match="HostileVisibility"):
        blosc2.lazyexpr("x + 1", {"x": column}, evaluation="safe")


def test_computed_column_expression_string():
    t = _make_invoice_table()
    t.add_computed_column("total", "price * qty")
    # Expression-string form should also work
    assert "total" in t.col_names


# ---------------------------------------------------------------------------
# 2. Reading values
# ---------------------------------------------------------------------------


def test_computed_column_read_slice():
    t = _make_invoice_table(5)  # price=[1,2,3,4,5], qty=[1,2,3,4,5]
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    result = t["total"][0:3]  # col[slice] → numpy array directly
    expected = np.array([1.0, 4.0, 9.0])
    np.testing.assert_array_equal(result, expected)


def test_computed_column_read_scalar():
    t = _make_invoice_table(5)
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    val = t["total"][2]  # price=3, qty=3 → 9
    assert np.isclose(float(np.asarray(val).ravel()[0]), 9.0)


def test_computed_column_materialise():
    t = _make_invoice_table(5)
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    arr = t["total"][:]
    expected = np.array([1.0, 4.0, 9.0, 16.0, 25.0])
    np.testing.assert_allclose(arr, expected)


# ---------------------------------------------------------------------------
# 3. Write guards
# ---------------------------------------------------------------------------


def test_computed_column_setitem_raises():
    t = _make_invoice_table()
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    with pytest.raises(ValueError, match="computed column"):
        t["total"][0] = 999.0


def test_computed_column_assign_raises():
    t = _make_invoice_table(3)
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    with pytest.raises(ValueError, match="computed column"):
        t["total"].assign(np.array([1.0, 2.0, 3.0]))


# ---------------------------------------------------------------------------
# 4. is_computed property
# ---------------------------------------------------------------------------


def test_is_computed_true():
    t = _make_invoice_table()
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    assert t["total"].is_computed is True


def test_is_computed_false():
    t = _make_invoice_table()
    assert t["price"].is_computed is False


# ---------------------------------------------------------------------------
# 5. Filtering (where)
# ---------------------------------------------------------------------------


def test_computed_column_in_where():
    t = _make_invoice_table(5)  # totals: 1, 4, 9, 16, 25
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    raw_total = t._computed_cols["total"]["lazy"]
    view = t.where(raw_total > 10)
    assert len(view) == 2  # rows with total=16 and total=25


def test_computed_column_where_via_col():
    t = _make_invoice_table(5)
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    # Build expression from computed column's lazy
    raw_total = t._computed_cols["total"]["lazy"]
    view = t.where(raw_total >= 9)
    assert len(view) == 3  # 9, 16, 25


def test_getitem_bool_lazyexpr_matches_where():
    t = _make_invoice_table(5)
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    expr = t.total >= 9
    view_getitem = t[expr]
    view_where = t.where(expr)
    assert len(view_getitem) == len(view_where) == 3
    np.testing.assert_array_equal(view_getitem["price"][:], view_where["price"][:])


# ---------------------------------------------------------------------------
# 6. Expression composability
# ---------------------------------------------------------------------------


def test_computed_column_compose_with_stored():
    t = _make_invoice_table(3)  # price=[1,2,3], qty=[1,2,3], tax=0.1
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    # Now compose: total + tax (using stored tax column)
    lazy_total = t._computed_cols["total"]["lazy"]
    lazy_with_tax = lazy_total + t._cols["tax"]
    arr = np.asarray(lazy_with_tax[:])
    # expected: [1*1+0.1, 2*2+0.1, 3*3+0.1] = [1.1, 4.1, 9.1]
    np.testing.assert_allclose(arr[:3], [1.1, 4.1, 9.1])


# ---------------------------------------------------------------------------
# 7. Mutation awareness (append / delete)
# ---------------------------------------------------------------------------


def test_computed_column_after_append():
    t = _make_invoice_table(3)
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    t.append((4.0, 4, 0.1))
    arr = t["total"][:]
    assert np.isclose(arr[-1], 16.0)


def test_computed_column_after_delete():
    t = _make_invoice_table(5)
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    t.delete(0)  # remove first row (total=1)
    arr = t["total"][:]
    assert len(arr) == 4
    assert np.isclose(arr[0], 4.0)


def test_computed_column_append_skip():
    """append() must not require a value for computed columns."""
    t = _make_invoice_table(2)
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    # Positional tuple should only need stored col values
    t.append((10.0, 5, 0.2))
    assert len(t) == 3


def test_computed_column_extend_skip():
    """extend() must not require computed-column values."""
    t = _make_invoice_table(2)
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    new_rows = [(3.0, 3, 0.1), (4.0, 4, 0.1)]
    t.extend(new_rows)
    assert len(t) == 4


# ---------------------------------------------------------------------------
# 8. Iteration and aggregates
# ---------------------------------------------------------------------------


def test_computed_column_iter():
    t = _make_invoice_table(5)
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    vals = list(t["total"])
    expected = [1.0, 4.0, 9.0, 16.0, 25.0]
    assert len(vals) == 5
    for got, exp in zip(vals, expected, strict=False):
        assert np.isclose(float(np.asarray(got).ravel()[0]), exp)


def test_computed_column_iter_chunks():
    t = _make_invoice_table(5)
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    chunks = list(t["total"].iter_chunks(size=2))
    combined = np.concatenate(chunks)
    expected = np.array([1.0, 4.0, 9.0, 16.0, 25.0])
    np.testing.assert_allclose(combined, expected)


def test_computed_column_sum():
    t = _make_invoice_table(5)  # totals: 1+4+9+16+25 = 55
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    assert np.isclose(t["total"].sum(), 55.0)


def test_computed_column_min():
    t = _make_invoice_table(5)
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    assert np.isclose(t["total"].min(), 1.0)


def test_computed_column_max():
    t = _make_invoice_table(5)
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    assert np.isclose(t["total"].max(), 25.0)


def test_computed_column_mean():
    t = _make_invoice_table(5)  # mean of [1,4,9,16,25] = 55/5 = 11
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    assert np.isclose(t["total"].mean(), 11.0)


# ---------------------------------------------------------------------------
# 9. Display (str / info / describe)
# ---------------------------------------------------------------------------


def test_computed_column_display():
    t = _make_invoice_table(3)
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    s = str(t)
    assert "total" in s
    assert "price" in s


def test_computed_column_info():
    t = _make_invoice_table(3)
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    items = dict(t.info_items)
    columns = items["columns"]
    assert "total" in columns
    total_label = str(columns["total"])
    assert "computed" in total_label


def test_computed_column_describe(capsys):
    t = _make_invoice_table(3)
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    t.describe()
    captured = capsys.readouterr()
    assert "total" in captured.out


def test_computed_column_view_str_and_info():
    t = _make_invoice_table(5)
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    view = t.select(["price", "total"]).head(3)

    s = str(view)
    assert "price" in s
    assert "total" in s
    assert "0.1" in s or "1" in s
    assert "9.0" in s or "9" in s

    info = repr(view.info)
    assert "view" in info
    assert "True" in info
    assert "total" in info
    assert "computed: (price * qty)" in info


def test_ncols_includes_computed():
    t = _make_invoice_table()
    assert t.ncols == 3
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    assert t.ncols == 4


# ---------------------------------------------------------------------------
# 10. drop_computed_column
# ---------------------------------------------------------------------------


def test_drop_computed_column():
    t = _make_invoice_table()
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    t.drop_computed_column("total")
    assert "total" not in t.col_names
    assert "total" not in t._computed_cols
    with pytest.raises(ValueError, match="Unknown symbol: total"):
        _ = t["total"]


def test_drop_computed_column_missing_raises():
    t = _make_invoice_table()
    with pytest.raises(KeyError, match="not a computed column"):
        t.drop_computed_column("price")


# ---------------------------------------------------------------------------
# 11. Name collision guards
# ---------------------------------------------------------------------------


def test_add_computed_collision_with_stored():
    t = _make_invoice_table()
    with pytest.raises(ValueError, match="already exists"):
        t.add_computed_column("price", lambda cols: cols["price"])


def test_add_computed_collision_with_computed():
    t = _make_invoice_table()
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    with pytest.raises(ValueError, match="already exists"):
        t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])


def test_add_stored_collision_with_computed():
    t = _make_invoice_table()
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    with pytest.raises(ValueError, match="already exists"):
        t.add_column("total", blosc2.field(blosc2.float64(), default=0.0))


# ---------------------------------------------------------------------------
# 12. Dependency guards (drop_column / rename_column)
# ---------------------------------------------------------------------------


def test_drop_dependency_raises():
    t = _make_invoice_table()
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    with pytest.raises(ValueError, match="'total'"):
        t.drop_column("price")


def test_rename_dependency_raises():
    t = _make_invoice_table()
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    with pytest.raises(ValueError, match="'total'"):
        t.rename_column("price", "unit_price")


def test_rename_computed_column_itself():
    t = _make_invoice_table()
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    t.rename_column("total", "gross")

    assert "gross" in t.col_names
    assert "gross" in t._computed_cols
    assert "total" not in t.col_names
    assert "total" not in t._computed_cols
    np.testing.assert_allclose(t["gross"][:], [float((i + 1) ** 2) for i in range(10)])


def test_drop_dependency_after_drop_computed():
    """After dropping the computed column, the dependency guard is lifted."""
    t = _make_invoice_table()
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    t.drop_computed_column("total")
    # Now dropping price must succeed
    t.drop_column("price")
    assert "price" not in t.col_names


# ---------------------------------------------------------------------------
# 13. create_index guard
# ---------------------------------------------------------------------------


def test_computed_column_index_raises():
    t = _make_invoice_table()
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    with pytest.raises(ValueError, match="computed column"):
        t.create_index("total")


def test_materialize_computed_column_basic():
    t = _make_invoice_table(5)
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])

    t.materialize_computed_column("total", new_name="total_stored")

    assert "total_stored" in t._cols
    assert "total_stored" in t.col_names
    np.testing.assert_allclose(t["total_stored"][:], [1.0, 4.0, 9.0, 16.0, 25.0])
    np.testing.assert_allclose(t["total"][:], t["total_stored"][:])


def test_materialize_computed_column_physical_rows():
    t = _make_invoice_table(5)
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    t.delete(1)

    t.materialize_computed_column("total", new_name="total_stored")

    np.testing.assert_allclose(t["total_stored"][:], [1.0, 9.0, 16.0, 25.0])
    live_pos = np.where(t._valid_rows[:])[0]
    all_expected = np.asarray(t._computed_cols["total"]["lazy"][:])
    np.testing.assert_allclose(t._cols["total_stored"][live_pos], all_expected[live_pos])


def test_computed_column_projects_rows_before_execution(monkeypatch):
    t = _make_invoice_table(100)
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    t.delete(1)
    with monkeypatch.context() as guard:
        guard.setattr(blosc2.LazyExpr, "__getitem__", lambda *a: pytest.fail("whole expression read"))
        np.testing.assert_array_equal(t["total"][[98, 1, 0, 98]], [10000, 9, 1, 10000])
        np.testing.assert_array_equal(t["total"][::-98], [10000, 1])
        t.materialize_computed_column("total", new_name="stored")
        t.refresh_generated_column("stored")
    np.testing.assert_array_equal(t["stored"][[98, 1, 0, 98]], [10000, 9, 1, 10000])


def test_materialize_computed_column_dtype_override():
    t = _make_invoice_table(4)
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])

    t.materialize_computed_column("total", new_name="total_f32", dtype=np.float32)

    assert t._cols["total_f32"].dtype == np.dtype(np.float32)
    np.testing.assert_allclose(t["total_f32"][:], np.array([1.0, 4.0, 9.0, 16.0], dtype=np.float32))


def test_materialize_computed_column_indexing_workflow():
    t = _make_invoice_table(5)
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    t.materialize_computed_column("total", new_name="total_stored")

    t.create_index("total_stored", kind=blosc2.IndexKind.FULL)

    view = t.where(t["total_stored"] >= 9)
    np.testing.assert_allclose(view["total_stored"][:], [9.0, 16.0, 25.0])


def test_materialize_computed_column_append_autofill():
    t = _make_invoice_table(2)
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    t.materialize_computed_column("total", new_name="total_stored")

    t.append((3.0, 3, 0.1))

    np.testing.assert_allclose(t["total_stored"][:], [1.0, 4.0, 9.0])


def test_materialize_computed_column_extend_autofill():
    t = _make_invoice_table(2)
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    t.materialize_computed_column("total", new_name="total_stored")

    t.extend([(3.0, 3, 0.1), (4.0, 4, 0.1)])

    np.testing.assert_allclose(t["total_stored"][:], [1.0, 4.0, 9.0, 16.0])


def test_materialize_explicit_append_wins():
    t = _make_invoice_table(2)
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    t.materialize_computed_column("total", new_name="total_stored")

    t.append({"price": 3.0, "qty": 3, "tax": 0.1, "total_stored": 123.0})

    np.testing.assert_allclose(t["total_stored"][:], [1.0, 4.0, 123.0])


def test_materialize_computed_column_name_collision():
    t = _make_invoice_table()
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])

    with pytest.raises(ValueError, match="already exists"):
        t.materialize_computed_column("total", new_name="price")

    with pytest.raises(ValueError, match="already exists"):
        t.materialize_computed_column("total", new_name="total")


def test_materialize_computed_column_missing_raises():
    t = _make_invoice_table()
    with pytest.raises(KeyError, match="not a computed column"):
        t.materialize_computed_column("missing")


def test_materialize_computed_column_view_raises():
    t = _make_invoice_table()
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])

    with pytest.raises(ValueError, match="view"):
        t.head(2).materialize_computed_column("total")


# ---------------------------------------------------------------------------
# 14. select() with computed columns
# ---------------------------------------------------------------------------


def test_computed_column_select_stored_and_computed():
    t = _make_invoice_table(4)
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    view = t.select(["price", "total"])
    assert view.col_names == ["price", "total"]
    assert "total" in view._computed_cols
    arr = view["total"][:]
    assert len(arr) == 4


def test_computed_column_select_computed_only():
    t = _make_invoice_table(3)
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    # Selecting only the computed col is allowed
    view = t.select(["total"])
    assert view.col_names == ["total"]
    assert view["total"][:].tolist() == pytest.approx([1.0, 4.0, 9.0])


# ---------------------------------------------------------------------------
# 15. Views inherit computed columns
# ---------------------------------------------------------------------------


def test_computed_column_view():
    t = _make_invoice_table(5)
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    view = t.head(3)
    assert "total" in view._computed_cols
    arr = view["total"][:]
    np.testing.assert_allclose(arr, [1.0, 4.0, 9.0])


def test_computed_column_where_view():
    t = _make_invoice_table(5)
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    lazy_total = t._computed_cols["total"]["lazy"]
    view = t.where(lazy_total > 5)
    assert "total" in view._computed_cols
    arr = view["total"][:]
    assert all(v > 5 for v in arr)


# ---------------------------------------------------------------------------
# 16. sort_by with computed column
# ---------------------------------------------------------------------------


def test_sort_by_computed_column():
    t = _make_invoice_table(5)
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    sorted_t = t.sort_by("total", ascending=False)
    arr = sorted_t["total"][:]
    # Should be descending: 25, 16, 9, 4, 1
    assert list(arr) == pytest.approx([25.0, 16.0, 9.0, 4.0, 1.0])


def test_sort_by_computed_column_inplace():
    t = _make_invoice_table(5)
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    t.sort_by("total", ascending=False, inplace=True)
    arr = t["total"][:]
    assert list(arr) == pytest.approx([25.0, 16.0, 9.0, 4.0, 1.0])


# ---------------------------------------------------------------------------
# 17. cbytes / nbytes exclude computed columns
# ---------------------------------------------------------------------------


def test_computed_column_exclude_nbytes():
    t = _make_invoice_table(10)
    nb_before = t.nbytes
    cb_before = t.cbytes
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    assert t.nbytes == nb_before
    assert t.cbytes == cb_before


# ---------------------------------------------------------------------------
# 18. computed_columns property
# ---------------------------------------------------------------------------


def test_computed_columns_property():
    t = _make_invoice_table()
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    cc = t.computed_columns
    assert "total" in cc
    # Must be a copy — mutating it must not affect the table
    cc["fake"] = {}
    assert "fake" not in t.computed_columns


# ---------------------------------------------------------------------------
# 19. to_arrow includes computed columns
# ---------------------------------------------------------------------------


def test_computed_column_to_arrow():
    pytest.importorskip("pyarrow")
    t = _make_invoice_table(5)
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    at = t.to_arrow()
    assert "total" in at.column_names
    expected = [1.0, 4.0, 9.0, 16.0, 25.0]
    np.testing.assert_allclose(at["total"].to_pylist(), expected)


# ---------------------------------------------------------------------------
# 20. to_csv includes computed columns
# ---------------------------------------------------------------------------


def test_computed_column_to_csv(tmp_path):
    t = _make_invoice_table(3)
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    csv_path = tmp_path / "out.csv"
    t.to_csv(str(csv_path))
    text = csv_path.read_text()
    assert "total" in text.splitlines()[0]
    lines = [_ for _ in text.splitlines() if _.strip()]
    assert len(lines) == 4  # header + 3 data rows


# ---------------------------------------------------------------------------
# 21. cov includes computed columns
# ---------------------------------------------------------------------------


def test_computed_column_cov():
    t = _make_simple_table(5)
    t.add_computed_column("z", lambda cols: cols["x"] + cols["y"])
    cov = t.cov()
    assert cov.shape == (3, 3)  # x, y, z


# ---------------------------------------------------------------------------
# 22. _stored_col_names excludes computed
# ---------------------------------------------------------------------------


def test_stored_col_names():
    t = _make_invoice_table()
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    stored = t._stored_col_names
    assert "total" not in stored
    assert set(stored) == {"price", "qty", "tax"}


# ---------------------------------------------------------------------------
# 23. Persistence (save / load / open)
# ---------------------------------------------------------------------------


def test_computed_column_save_load(tmp_path):
    t = _make_invoice_table(5)
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    path = str(tmp_path / "tbl")
    t.save(path, overwrite=True)

    t2 = CTable.load(path)
    assert "total" in t2._computed_cols
    assert "total" in t2.col_names
    arr = t2["total"][:]
    np.testing.assert_allclose(arr, [1.0, 4.0, 9.0, 16.0, 25.0])


def test_computed_column_open(tmp_path):
    path = str(tmp_path / "tbl")
    t = CTable(Invoice, [(float(i + 1), i + 1, 0.1) for i in range(5)], urlpath=path, mode="w")
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])

    # Reopen in read mode
    t2 = CTable.open(path, mode="r")
    assert "total" in t2._computed_cols
    arr = t2["total"][:]
    np.testing.assert_allclose(arr, [1.0, 4.0, 9.0, 16.0, 25.0])


def test_loaded_expression_recipes_keep_safe_boundary(tmp_path, monkeypatch):
    import importlib

    path = str(tmp_path / "safe_recipes")
    t = CTable(Invoice, [(2.0, 3, 0.1), (4.0, 5, 0.1)], urlpath=path, mode="w")
    t.add_computed_column("total", "price * qty")
    t.materialize_computed_column("total", new_name="stored")
    module = importlib.import_module("blosc2.expression_graph")
    monkeypatch.setattr(module, "eval", lambda *a: pytest.fail("Loaded recipe used eval"), raising=False)
    loaded = CTable.open(path, mode="a")
    assert loaded._computed_cols["total"]["lazy"]._evaluation == "safe"
    assert loaded._materialized_cols["stored"]["_evaluation"] == "safe"
    np.testing.assert_allclose(loaded["total"][:], [6.0, 20.0])
    loaded.append((6.0, 7, 0.1))
    np.testing.assert_allclose(loaded["stored"][:], [6.0, 20.0, 42.0])


def test_computed_column_open_append(tmp_path):
    path = str(tmp_path / "tbl")
    t = CTable(Invoice, [(float(i + 1), i + 1, 0.1) for i in range(3)], urlpath=path, mode="w")
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])

    # Reopen in append mode, add a row
    t2 = CTable(Invoice, urlpath=path, mode="a")
    assert "total" in t2._computed_cols
    t2.append((4.0, 4, 0.1))
    arr = t2["total"][:]
    np.testing.assert_allclose(arr, [1.0, 4.0, 9.0, 16.0])


def test_materialize_computed_column_open_roundtrip(tmp_path):
    path = str(tmp_path / "tbl")
    t = CTable(Invoice, [(float(i + 1), i + 1, 0.1) for i in range(5)], urlpath=path, mode="w")
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    t.materialize_computed_column("total", new_name="total_stored")
    t.create_index("total_stored", kind=blosc2.IndexKind.FULL)

    t2 = CTable.open(path, mode="r")
    assert "total_stored" in t2._cols
    np.testing.assert_allclose(t2["total_stored"][:], [1.0, 4.0, 9.0, 16.0, 25.0])
    assert t2.index("total_stored").kind == "full"


def test_materialize_open_append_autofill(tmp_path):
    path = str(tmp_path / "tbl")
    t = CTable(Invoice, [(1.0, 1, 0.1), (2.0, 2, 0.1)], urlpath=path, mode="w")
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    t.materialize_computed_column("total", new_name="total_stored")

    t2 = CTable.open(path, mode="a")
    t2.append((3.0, 3, 0.1))

    np.testing.assert_allclose(t2["total_stored"][:], [1.0, 4.0, 9.0])


# ---------------------------------------------------------------------------
# 24. Invalid operand guard
# ---------------------------------------------------------------------------


def test_add_computed_non_owned_operand():
    t1 = _make_invoice_table(3)
    t2 = _make_invoice_table(3)
    with pytest.raises(ValueError, match="does not reference a stored column"):
        # price array from t2 is not owned by t1
        t1.add_computed_column("cross", lambda cols: t2._cols["price"] * cols["qty"])


def test_add_computed_non_lazyexpr_raises():
    t = _make_invoice_table()
    with pytest.raises(TypeError, match="LazyExpr"):
        t.add_computed_column("bad", lambda cols: 42)


def test_add_computed_non_callable_non_str_raises():
    t = _make_invoice_table()
    with pytest.raises(TypeError, match="callable or an expression string"):
        t.add_computed_column("bad", 12345)


# ---------------------------------------------------------------------------
# 25. compact() does not touch computed columns
# ---------------------------------------------------------------------------


def test_computed_column_compact():
    t = _make_invoice_table(5)
    t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
    t.delete(1)
    t.compact()
    arr = t["total"][:]
    # After compact, live rows are price=1,3,4,5 and qty=1,3,4,5
    expected = np.array([1.0, 9.0, 16.0, 25.0])
    np.testing.assert_allclose(arr, expected)


# ---------------------------------------------------------------------------
# 26. DSL kernels as computed columns
# ---------------------------------------------------------------------------

# Shared DSL kernels used across the DSL tests


@DSLKernel
def total(price, qty):
    return price * qty


@DSLKernel
def total_with_tax(price, qty, tax):
    return price * qty * (1.0 + tax)


@DSLKernel
def is_large(price, qty):
    return price * qty > 10


def test_dsl_computed_column_inputs_form():
    """Bare DSLKernel + inputs= binds parameters positionally."""
    t = _make_invoice_table(5)
    t.add_computed_column("total", total, inputs=["price", "qty"])
    np.testing.assert_allclose(t["total"][:], [1.0, 4.0, 9.0, 16.0, 25.0])


def test_dsl_computed_column_lazyudf_form():
    """LazyUDF form infers col_deps by identity — no inputs= needed."""
    t = _make_invoice_table(5)
    t.add_computed_column("total", blosc2.lazyudf(total, (t.price, t.qty)))
    np.testing.assert_allclose(t["total"][:], [1.0, 4.0, 9.0, 16.0, 25.0])


def test_dsl_computed_column_dtype_inferred():
    """dtype is inferred from input column dtypes when omitted."""
    t = _make_invoice_table(3)
    t.add_computed_column("total", total, inputs=["price", "qty"])
    assert t._computed_cols["total"]["dtype"] == np.dtype(np.float64)


def test_dsl_computed_column_dtype_explicit():
    """Explicit dtype overrides inference — needed for type-changing kernels."""
    t = _make_invoice_table(5)  # totals: 1, 4, 9, 16, 25 — last two exceed 10
    t.add_computed_column("is_large", is_large, inputs=["price", "qty"], dtype=bool)
    assert t._computed_cols["is_large"]["dtype"] == np.dtype(bool)
    result = t["is_large"][:]
    np.testing.assert_array_equal(result, [False, False, False, True, True])


def test_dsl_computed_column_where_via_string():
    """DSL computed column is reachable from a where() string predicate."""
    t = _make_invoice_table(5)
    t.add_computed_column("total", total, inputs=["price", "qty"])
    view = t.where("total > 10")
    np.testing.assert_allclose(view["total"][:], [16.0, 25.0])


def test_dsl_computed_column_where_via_column():
    """DSL computed column participates in column-expression where()."""
    t = _make_invoice_table(5)
    t.add_computed_column("total", total, inputs=["price", "qty"])
    view = t.where(t.total > 10)
    assert len(view) == 2


def test_dsl_computed_column_no_storage():
    """DSL computed column must not add physical storage."""
    t = _make_invoice_table(3)
    nb_before = t.nbytes
    t.add_computed_column("total", total, inputs=["price", "qty"])
    assert t.nbytes == nb_before
    assert "total" not in t._cols


def test_dsl_computed_column_persistence(tmp_path):
    """Authored computed columns persist with an explicit row-domain contract."""
    t = _make_invoice_table(5)
    t.add_computed_column("total", total, inputs={"price": "price", "qty": "qty"}, dtype="float64")
    path = str(tmp_path / "tbl")
    t.save(path)
    restored = blosc2.CTable.open(path)
    np.testing.assert_allclose(restored["total"][:], [1, 4, 9, 16, 25])


def test_dsl_computed_column_inputs_mismatch_raises():
    """inputs= count not matching kernel parameter count raises ValueError."""
    t = _make_invoice_table(3)
    with pytest.raises(ValueError, match="inputs"):
        t.add_computed_column("total", total, inputs=["price"])  # total needs 2


def test_dsl_computed_column_inputs_required_raises():
    """Bare DSLKernel without inputs= raises TypeError."""
    t = _make_invoice_table(3)
    with pytest.raises(TypeError, match="inputs"):
        t.add_computed_column("total", total)


# ---------------------------------------------------------------------------
# 27. LazyUDF directly in where()
# ---------------------------------------------------------------------------


def test_lazyudf_in_where_direct():
    """LazyUDF passed directly to where() — no .compute() needed."""
    t = _make_invoice_table(5)
    cond = blosc2.lazyudf(is_large, (t.price, t.qty), dtype=bool)
    view = t.where(cond)
    assert len(view) == 2
    np.testing.assert_allclose(view["price"][:], [4.0, 5.0])


def test_lazyudf_in_where_column_inputs():
    """Column accessors are accepted directly as lazyudf inputs in where()."""
    t = _make_invoice_table(5)
    cond = blosc2.lazyudf(is_large, (t.price, t.qty), dtype=bool)
    view = t.where(cond)
    assert len(view) == 2


# ---------------------------------------------------------------------------
# 28. lazyudf dtype inference
# ---------------------------------------------------------------------------


def test_lazyudf_dtype_inferred_from_inputs():
    """dtype is inferred from NDArray input dtypes for DSL kernels."""
    a = blosc2.arange(5, dtype=np.float64)
    b = blosc2.arange(1, 6, dtype=np.float64)
    result = blosc2.lazyudf(total, (a, b)).compute()
    assert result.dtype == np.dtype(np.float64)
    np.testing.assert_allclose(result[:5], [0.0, 2.0, 6.0, 12.0, 20.0])


def test_lazyudf_dtype_required_for_plain_udf():
    """Plain (non-DSL) UDF without dtype= raises TypeError."""
    a = blosc2.arange(5, dtype=np.float64)
    with pytest.raises(TypeError, match="dtype is required"):
        blosc2.lazyudf(lambda ins, out, off: None, [a])


def test_lazyudf_column_inputs_accepted():
    """Column instances are unwrapped to their backing NDArray automatically."""
    t = _make_invoice_table(5)
    result = blosc2.lazyudf(total, (t.price, t.qty)).compute()
    np.testing.assert_allclose(result[:5], [1.0, 4.0, 9.0, 16.0, 25.0])


# ---------------------------------------------------------------------------
# 29. DSL kernels as generated columns
# ---------------------------------------------------------------------------


def test_dsl_generated_column_inputs_form():
    """DSL kernel + inputs= creates a stored generated column."""
    t = _make_invoice_table(5)
    t.add_generated_column("total", values=total, inputs=["price", "qty"])
    assert "total" in t._cols
    np.testing.assert_allclose(t["total"][:], [1.0, 4.0, 9.0, 16.0, 25.0])


def test_dsl_generated_column_lazyudf_form():
    """LazyUDF form creates a stored generated column without inputs=."""
    t = _make_invoice_table(5)
    t.add_generated_column("total", values=blosc2.lazyudf(total, (t.price, t.qty)))
    assert "total" in t._cols
    np.testing.assert_allclose(t["total"][:], [1.0, 4.0, 9.0, 16.0, 25.0])


def test_dsl_generated_column_autofill_append():
    """Appended rows are auto-filled using the persisted DSL kernel."""
    t = _make_invoice_table(3)
    t.add_generated_column("total", values=total, inputs=["price", "qty"])
    t.append((4.0, 4, 0.1))
    np.testing.assert_allclose(t["total"][:], [1.0, 4.0, 9.0, 16.0])


def test_dsl_generated_column_persistence_and_append(tmp_path):
    """Authored row transformers persist and refill appended rows natively."""
    t = _make_invoice_table(3)
    t.add_generated_column("total", values=total, inputs={"price": "price", "qty": "qty"}, dtype="float64")
    path = str(tmp_path / "tbl")
    t.save(path)
    restored = blosc2.CTable.open(path, mode="a")
    restored.append((4.0, 4, 0.1))
    np.testing.assert_allclose(restored["total"][:], [1.0, 4.0, 9.0, 16.0])


def test_dsl_generated_column_refresh(tmp_path):
    """refresh_generated_column recomputes from the DSL kernel."""
    t = _make_invoice_table(3)
    t.add_generated_column("total", values=total, inputs=["price", "qty"])
    # Force-write wrong values directly
    t._cols["total"][:3] = np.array([0.0, 0.0, 0.0])
    t.refresh_generated_column("total")
    np.testing.assert_allclose(t["total"][:], [1.0, 4.0, 9.0])


# ---------------------------------------------------------------------------
# 30. jit_backend persistence
# ---------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform == "win32", reason="cc backend requires a system C compiler")
def test_dsl_jit_backend_not_persisted_in_menudet_schema():
    """A local JIT preference does not become a portable execution requirement."""
    t = _make_invoice_table(3)
    t.add_generated_column(
        "total",
        values=blosc2.lazyudf(total, (t.price, t.qty), jit_backend="cc"),
    )
    schema = t._schema_dict_with_computed()
    mat = {m["name"]: m for m in schema["materialized_columns"]}
    assert mat["total"]["transformer_kind"] == "menudet"
    assert "jit_backend" not in mat["total"]
    assert "dsl_source" not in mat["total"]


@pytest.mark.skipif(sys.platform == "win32", reason="cc backend requires a system C compiler")
def test_dsl_jit_backend_falls_back_after_menudet_open(tmp_path):
    """A local backend preference allows native portable persistence/fallback."""
    t = _make_invoice_table(3)
    t.add_generated_column(
        "total",
        values=blosc2.lazyudf(total, (t.price, t.qty), jit_backend="cc"),
    )
    path = str(tmp_path / "tbl")
    t.save(path)
    restored = blosc2.CTable.open(path, mode="a")
    restored.append({"price": 4.0, "qty": 4})
    np.testing.assert_allclose(restored["total"][:], [1.0, 4.0, 9.0, 16.0])
    restored.close()


def test_dsl_no_jit_backend_not_in_schema():
    """jit_backend is absent from schema when not specified (keeps files clean)."""
    t = _make_invoice_table(3)
    t.add_generated_column("total", values=total, inputs=["price", "qty"])
    schema = t._schema_dict_with_computed()
    mat = {m["name"]: m for m in schema["materialized_columns"]}
    assert "jit_backend" not in mat["total"]


def test_add_computed_column_empty_expression_raises(monkeypatch):
    """add_computed_column raises ValueError when the LazyExpr serializes to empty string."""
    t = _make_invoice_table()

    original_normalize = t._normalize_expression_transformer.__func__

    def patched(self, expr):
        lazy, col_deps = original_normalize(self, expr)
        monkeypatch.setattr(lazy, "expression", "")
        return lazy, col_deps

    monkeypatch.setattr(type(t), "_normalize_expression_transformer", patched)

    with pytest.raises(ValueError, match="empty string"):
        t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])


def test_add_computed_malformed_expr_raises(monkeypatch):
    """add_computed_column raises ValueError when the expression string cannot be re-parsed."""
    t = _make_invoice_table()

    original_normalize = t._normalize_expression_transformer.__func__

    def patched(self, expr):
        lazy, col_deps = original_normalize(self, expr)
        monkeypatch.setattr(lazy, "expression", "this is not valid @@@ numexpr")
        return lazy, col_deps

    monkeypatch.setattr(type(t), "_normalize_expression_transformer", patched)

    with pytest.raises(ValueError, match="cannot be safely persisted"):
        t.add_computed_column("total", lambda cols: cols["price"] * cols["qty"])
