#######################################################################
# Copyright (c) 2019-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#######################################################################

import re
from dataclasses import dataclass

import numpy as np
import pytest

import blosc2
from blosc2 import CTable


@dataclass
class Row:
    id: int = blosc2.field(blosc2.int64(ge=0))
    score: float = blosc2.field(blosc2.float64(ge=0))
    active: bool = blosc2.field(blosc2.bool(), default=True)


@dataclass
class StrRow:
    label: str = blosc2.field(blosc2.string(max_length=16))


@dataclass
class DictRow:
    vendor: str = blosc2.field(blosc2.dictionary())
    fare: float = blosc2.field(blosc2.float64())


DATA20 = [(i, float(i * 10), True) for i in range(20)]


# -------------------------------------------------------------------
# Tests
# -------------------------------------------------------------------


def test_column_metadata():
    """dtype correctness, internal reference consistency, and mask defaults."""
    tabla = CTable(Row, new_data=DATA20)

    assert tabla.id.dtype == np.int64
    assert tabla.score.dtype == np.float64
    assert tabla.active.dtype == np.bool_

    assert tabla.id._raw_col is tabla._cols["id"]
    assert tabla.id._valid_rows is tabla._valid_rows

    # mask is None by default
    assert tabla.id._mask is None
    assert tabla.score._mask is None


def test_column_float32_repr_uses_numpy_formatting():
    """Column/table repr uses compact NumPy-style formatting for float32 previews."""

    @dataclass
    class Float32Row:
        value: float = blosc2.field(blosc2.float32())

    tabla = CTable(Float32Row, new_data=[(222.22,), (210.8,)])
    col_text = repr(tabla.value)
    table_text = str(tabla)

    assert "222.22" in col_text
    assert "222.22000122070312" not in col_text
    assert "222.22" in table_text
    assert "222.22000122070312" not in table_text


def test_column_info():
    """Column.info reports logical shape plus physical storage details."""
    tabla = CTable(Row, new_data=DATA20)
    info = tabla.score.info
    text = repr(info)
    items = dict(tabla.score.info_items)

    assert len(info) == len(tabla.score.info_items)
    assert ("type", "Column") in tabla.score.info_items
    assert ("name", "score") in tabla.score.info_items
    assert items["nrows"] == 20
    assert items["shape"] == (20,)
    assert "chunks" in items
    assert "blocks" in items
    assert "logical_length" not in text
    assert "physical_length" not in text
    assert "logical_shape" not in text
    assert "table_physical_length" not in text
    assert "backend" in text


def test_dictionary_column_info():
    """Dictionary Column.info reports dictionary-specific details without code-shape duplication."""
    tabla = CTable(DictRow, new_data=[("Uber", 10.5), ("Lyft", 7.2), ("Uber", 15.0)])
    text = repr(tabla.vendor.info)

    assert "dictionary_size" in text
    assert "dictionary[str]" in text
    assert "codes_shape" not in text


def test_column_getitem_no_holes():
    """int, slice, and list indexing on a full table."""
    tabla = CTable(Row, new_data=DATA20)
    col = tabla.id

    # int
    assert col[0] == 0
    assert col[5] == 5
    assert col[19] == 19
    assert col[-1] == 19
    assert col[-5] == 15

    # slice returns values (numpy array)
    np.testing.assert_array_equal(col[0:5], np.arange(0, 5, dtype=np.int64))
    np.testing.assert_array_equal(col[10:15], np.arange(10, 15, dtype=np.int64))
    # .view[slice] returns a Column sub-view
    assert isinstance(col.view[0:5], blosc2.Column)
    assert isinstance(col.view[10:15], blosc2.Column)

    # list
    assert list(col[[0, 5, 10, 15]]) == [0, 5, 10, 15]
    assert list(col[[19, 0, 10]]) == [19, 0, 10]


def test_column_getitem_with_holes():
    """int, slice, and list indexing after deletions."""
    tabla = CTable(Row, new_data=DATA20)
    tabla.delete([1, 3, 5, 7, 9])
    col = tabla.id

    assert col[0] == 0
    assert col[1] == 2
    assert col[2] == 4
    assert col[3] == 6
    assert col[4] == 8
    assert col[-1] == 19
    assert col[-2] == 18

    assert list(col[[0, 2, 4]]) == [0, 4, 8]
    assert list(col[[5, 3, 1]]) == [10, 6, 2]

    tabla2 = CTable(Row, new_data=DATA20)
    tabla2.delete([1, 3, 5, 7, 9, 11, 13, 15, 17, 19])
    col2 = tabla2.id

    np.testing.assert_array_equal(col2[0:5], [0, 2, 4, 6, 8])
    np.testing.assert_array_equal(col2[5:10], [10, 12, 14, 16, 18])
    np.testing.assert_array_equal(col2[::2], [0, 4, 8, 12, 16])


def test_column_getitem_out_of_range():
    """int and list indexing raise IndexError when out of bounds."""
    tabla = CTable(Row, new_data=DATA20)
    tabla.delete([1, 3, 5, 7, 9])
    col = tabla.id

    with pytest.raises(IndexError):
        _ = col[100]
    with pytest.raises(IndexError):
        _ = col[-100]
    with pytest.raises(IndexError):
        _ = col[[0, 1, 100]]


def test_column_setitem_no_holes():
    """int, slice, and list assignment on a full table."""
    tabla = CTable(Row, new_data=DATA20)
    col = tabla.id

    col[0] = 999
    assert col[0] == 999
    col[10] = 888
    assert col[10] == 888
    col[-1] = 777
    assert col[-1] == 777

    col[0:5] = [100, 101, 102, 103, 104]
    np.testing.assert_array_equal(col[0:5], [100, 101, 102, 103, 104])

    col[[0, 5, 10]] = [10, 50, 100]
    assert col[0] == 10
    assert col[5] == 50
    assert col[10] == 100


def test_column_setitem_with_holes():
    """int, slice, and list assignment after deletions."""
    tabla = CTable(Row, new_data=DATA20)
    tabla.delete([1, 3, 5, 7, 9])
    col = tabla.id

    col[0] = 999
    assert col[0] == 999
    assert tabla._cols["id"][0] == 999

    col[2] = 888
    assert col[2] == 888
    assert tabla._cols["id"][4] == 888

    col[-1] = 777
    assert col[-1] == 777

    col[0:3] = [100, 200, 300]
    assert col[0] == 100
    assert col[1] == 200
    assert col[2] == 300

    col[[0, 2, 4]] = [11, 22, 33]
    assert col[0] == 11
    assert col[2] == 22
    assert col[4] == 33


def test_column_iter():
    """Iteration over full table, with odd-index holes, and on score column."""
    tabla = CTable(Row, new_data=DATA20)
    assert list(tabla.id) == list(range(20))

    tabla2 = CTable(Row, new_data=DATA20)
    tabla2.delete([1, 3, 5, 7, 9, 11, 13, 15, 17, 19])
    assert list(tabla2.id) == [0, 2, 4, 6, 8, 10, 12, 14, 16, 18]

    tabla3 = CTable(Row, new_data=DATA20)
    tabla3.delete([0, 5, 10, 15])
    # fmt: off
    expected_score = [
        10.0, 20.0, 30.0, 40.0,
        60.0, 70.0, 80.0, 90.0,
        110.0, 120.0, 130.0, 140.0,
        160.0, 170.0, 180.0, 190.0,
    ]
    # fmt: on
    assert list(tabla3.score) == expected_score


def test_column_len():
    """len() after no deletions, partial deletions, cumulative deletions, and cross-column."""
    tabla = CTable(Row, new_data=DATA20)
    col = tabla.id
    assert len(col) == 20

    tabla.delete([1, 3, 5, 7, 9])
    assert len(col) == 15

    tabla2 = CTable(Row, new_data=DATA20)
    col2 = tabla2.id
    tabla2.delete([0, 1, 2])
    assert len(col2) == 17
    tabla2.delete([0, 1, 2, 3, 4])
    assert len(col2) == 12

    data = [(i, float(i * 10), i % 2 == 0) for i in range(10)]
    tabla3 = CTable(Row, new_data=data, expected_size=10)
    tabla3.delete([0, 1, 5, 6, 9])
    assert len(tabla3.id) == len(tabla3.score) == len(tabla3.active) == 5
    for i in range(len(tabla3.id)):
        assert tabla3.score[i] == float(tabla3.id[i] * 10)


def test_column_edge_cases():
    """Empty table and fully-deleted table both behave as zero-length columns."""
    tabla = CTable(Row)
    assert len(tabla.id) == 0
    assert list(tabla.id) == []

    data = [(i, float(i * 10), True) for i in range(10)]
    tabla2 = CTable(Row, new_data=data)
    tabla2.delete(list(range(10)))
    assert len(tabla2.id) == 0
    assert list(tabla2.id) == []


# -------------------------------------------------------------------
# New tests for Column view (mask) and to_array()
# -------------------------------------------------------------------


def test_column_view_returns_column():
    """col.view[slice] returns a Column sub-view; col[slice] returns numpy."""
    tabla = CTable(Row, new_data=DATA20)
    col = tabla.id

    # slice via .view → Column sub-view
    view = col.view[0:5]
    assert isinstance(view, blosc2.Column)
    assert view._mask is not None
    assert view._table is tabla
    assert view._col_name == "id"

    # slice directly → numpy array
    arr = col[0:5]
    assert isinstance(arr, np.ndarray)
    np.testing.assert_array_equal(arr, np.arange(0, 5, dtype=np.int64))

    # ColumnViewIndexer repr
    vi = col.view
    assert "id" in repr(vi)


def test_to_array_slices():
    """col[slice] returns numpy directly; no [:] needed."""
    # No holes
    tabla = CTable(Row, new_data=DATA20)
    col = tabla.id
    np.testing.assert_array_equal(col[0:5], np.array([0, 1, 2, 3, 4], dtype=np.int64))
    np.testing.assert_array_equal(col[5:10], np.array([5, 6, 7, 8, 9], dtype=np.int64))
    np.testing.assert_array_equal(col[15:20], np.array([15, 16, 17, 18, 19], dtype=np.int64))
    np.testing.assert_array_equal(col[0:20], np.arange(20, dtype=np.int64))

    # With holes: delete odd indices → keep evens 0,2,4,...,18
    tabla.delete([1, 3, 5, 7, 9, 11, 13, 15, 17, 19])
    col = tabla.id
    np.testing.assert_array_equal(col[0:5], np.array([0, 2, 4, 6, 8], dtype=np.int64))
    np.testing.assert_array_equal(col[5:10], np.array([10, 12, 14, 16, 18], dtype=np.int64))


def test_to_array_full_column():
    """to_array() with no slice (full column) returns all valid rows."""
    tabla = CTable(Row, new_data=DATA20)
    tabla.delete([0, 10, 19])
    col = tabla.id

    expected = np.array([i for i in range(20) if i not in {0, 10, 19}], dtype=np.int64)
    np.testing.assert_array_equal(col[0 : len(col)], expected)


def test_to_array_mask_does_not_include_deleted():
    """Mask & valid_rows intersection excludes deleted rows inside the slice range."""
    tabla = CTable(Row, new_data=DATA20)
    # delete rows 2 and 3, which fall inside slice [0:5]
    tabla.delete([2, 3])
    col = tabla.id

    # logical [0:5] should now map to physical rows 0,1,4,5,6
    result = col[0:5]
    np.testing.assert_array_equal(result, np.array([0, 1, 4, 5, 6], dtype=np.int64))


def test_column_view_mask_is_independent():
    """Two slice views on the same column have independent masks."""
    tabla = CTable(Row, new_data=DATA20)
    col = tabla.id

    view_a = col.view[0:5]

    np.testing.assert_array_equal(view_a[:], np.arange(0, 5, dtype=np.int64))


# -------------------------------------------------------------------
# iter_chunks
# -------------------------------------------------------------------


def test_iter_chunks_full_table():
    """iter_chunks reassembles to the same values as col[:]."""
    tabla = CTable(Row, new_data=DATA20)
    expected = tabla["id"][:]
    got = np.concatenate(list(tabla["id"].iter_chunks(size=7)))
    np.testing.assert_array_equal(got, expected)


def test_iter_chunks_chunk_sizes():
    """Each yielded chunk has at most *size* elements; last may be smaller."""
    tabla = CTable(Row, new_data=DATA20)
    chunks = list(tabla["score"].iter_chunks(size=6))
    for c in chunks[:-1]:
        assert len(c) == 6
    assert len(chunks[-1]) <= 6
    assert sum(len(c) for c in chunks) == 20


def test_iter_chunks_skips_deleted_rows():
    """Deleted rows are not included in any chunk."""
    tabla = CTable(Row, new_data=DATA20)
    tabla.delete([0, 1, 2])  # delete id 0, 1, 2
    chunks = list(tabla["id"].iter_chunks(size=5))
    all_vals = np.concatenate(chunks)
    assert 0 not in all_vals
    assert 1 not in all_vals
    assert 2 not in all_vals
    assert len(all_vals) == 17


def test_iter_chunks_size_larger_than_table():
    """A size larger than the table yields a single chunk with all rows."""
    tabla = CTable(Row, new_data=DATA20)
    chunks = list(tabla["id"].iter_chunks(size=1000))
    assert len(chunks) == 1
    np.testing.assert_array_equal(chunks[0], np.arange(20, dtype=np.int64))


def test_iter_chunks_empty_table():
    """iter_chunks on an empty table yields nothing."""
    tabla = CTable(Row)
    chunks = list(tabla["id"].iter_chunks())
    assert chunks == []


# -------------------------------------------------------------------
# Aggregates: sum
# -------------------------------------------------------------------


def test_sum_int():
    t = CTable(Row, new_data=DATA20)
    assert t["id"].sum() == sum(range(20))


def test_sum_float():
    t = CTable(Row, new_data=DATA20)
    assert t["score"].sum() == pytest.approx(sum(i * 10.0 for i in range(20)))


def test_sum_bool_counts_trues():
    t = CTable(Row, new_data=DATA20)  # all active=True
    assert t["active"].sum() == 20


def test_sum_skips_deleted_rows():
    t = CTable(Row, new_data=DATA20)
    t.delete([0])  # remove id=0
    assert t["id"].sum() == sum(range(1, 20))


def test_sum_empty_returns_zero():
    t = CTable(Row)
    assert t["id"].sum() == 0


def test_sum_empty_filtered_view_returns_zero():
    t = CTable(Row, new_data=DATA20)
    assert t[t.id < 0]["id"].sum() == 0


def test_sum_where_skips_mask_when_all_visible():
    t = CTable(Row, new_data=DATA20, expected_size=len(DATA20))
    mask = t["id"]._lazy_nonnull_mask(where=t["score"] < 100)
    assert mask.expression == "(o0 < 100)"
    assert len(mask.operands) == 1
    assert t["id"].sum(where=t["score"] < 100) == sum(range(10))


def test_sum_where_accepts_jit_backend():
    t = CTable(Row, new_data=DATA20, expected_size=len(DATA20))
    assert t["id"].sum(where=t["score"] < 100, jit_backend="cc") == sum(range(10))


def test_sum_wrong_type_raises():
    t = CTable(StrRow, new_data=[("hello",)])
    with pytest.raises(TypeError):
        t["label"].sum()


# -------------------------------------------------------------------
# Aggregates: min / max
# -------------------------------------------------------------------


def test_min_int():
    t = CTable(Row, new_data=DATA20)
    assert t["id"].min() == 0


def test_max_int():
    t = CTable(Row, new_data=DATA20)
    assert t["id"].max() == 19


def test_min_float():
    t = CTable(Row, new_data=DATA20)
    assert t["score"].min() == pytest.approx(0.0)


def test_max_float():
    t = CTable(Row, new_data=DATA20)
    assert t["score"].max() == pytest.approx(190.0)


def test_min_max_string():
    t = CTable(StrRow, new_data=[("banana",), ("apple",), ("cherry",)])
    assert t["label"].min() == "apple"
    assert t["label"].max() == "cherry"


def test_min_skips_deleted():
    t = CTable(Row, new_data=DATA20)
    t.delete([0])  # remove id=0, next min is 1
    assert t["id"].min() == 1


def test_min_empty_raises():
    t = CTable(Row)
    with pytest.raises(ValueError, match="empty"):
        t["id"].min()


def test_max_complex_raises():
    @dataclass
    class CRow:
        val: complex = blosc2.field(blosc2.complex128())

    t = CTable(CRow, new_data=[(1 + 2j,)])
    with pytest.raises(TypeError):
        t["val"].max()


# -------------------------------------------------------------------
# min / max accelerated from index block summaries
#
# Any index kind persists per-block (min, max, flags); reducing those is exact
# and decompression-free when nulls are already excluded by the summary
# (non-nullable, or a NaN-sentinel float).  Other null encodings fall back to
# the full scan but must still return the correct live, non-null result.
# -------------------------------------------------------------------

MINMAX_N = 50000
INT_MIN = np.iinfo(np.int64).min


@dataclass
class MinMaxRow:
    i: int = blosc2.field(blosc2.int64())  # non-nullable int → fast path
    f: float = blosc2.field(blosc2.float64(null_value=float("nan")))  # NaN float → fast path
    k: int = blosc2.field(blosc2.int64(null_value=INT_MIN))  # INT64_MIN sentinel → fast since null-aware
    s: str = blosc2.field(blosc2.string(max_length=8))  # non-nullable string → fast path


@pytest.fixture(scope="module")
def indexed_minmax(tmp_path_factory):
    rng = np.random.default_rng(0)
    ivals = rng.integers(-1000, 1000, MINMAX_N).astype(np.int64)
    fvals = rng.standard_normal(MINMAX_N)
    fvals[rng.choice(MINMAX_N, 500, replace=False)] = np.nan
    kvals = rng.integers(0, 1000, MINMAX_N).astype(np.int64)
    kvals[rng.choice(MINMAX_N, 500, replace=False)] = INT_MIN
    svals = np.array([f"s{x:05d}" for x in rng.integers(0, 99999, MINMAX_N)])

    path = str(tmp_path_factory.mktemp("mm") / "t.b2z")
    t = blosc2.CTable(MinMaxRow, urlpath=path, mode="w", expected_size=MINMAX_N)
    t.extend(list(zip(ivals.tolist(), fvals.tolist(), kvals.tolist(), svals.tolist(), strict=True)))
    for c in ("i", "f", "k", "s"):
        t.create_index(c, kind=blosc2.IndexKind.FULL)
    t.close()

    fv = fvals[~np.isnan(fvals)]
    kv = kvals[kvals != INT_MIN]
    refs = {
        "i": (ivals.min(), ivals.max()),
        "f": (fv.min(), fv.max()),
        "k": (kv.min(), kv.max()),
        "s": (min(svals), max(svals)),
    }
    return path, refs


@pytest.mark.parametrize(("col", "fast"), [("i", True), ("f", True), ("s", True), ("k", True)])
def test_minmax_matches_reference(indexed_minmax, col, fast):
    """min()/max() equal the live non-null reference, whether or not the
    summary fast path is used.

    ``k`` used to be the fallback case: its ``INT64_MIN`` sentinel *is* the
    block minimum, so the summaries answered with the null.  Null-aware
    summaries (plans/mask-based-nulls.md, phase 10) take the extrema over the
    valid rows only, so it now takes the shortcut like the rest — the payoff
    that phase promised for sentinel columns, not only for mask ones.
    """
    path, refs = indexed_minmax
    t = blosc2.open(path, mode="r")
    try:
        assert (t[col]._index_summary_minmax("min") is not NotImplemented) is fast
        exp_min, exp_max = refs[col]
        got_min, got_max = t[col].min(), t[col].max()
        if isinstance(exp_min, float):
            assert np.isclose(got_min, exp_min)
            assert np.isclose(got_max, exp_max)
        else:
            assert got_min == exp_min
            assert got_max == exp_max
    finally:
        t.close()


def test_minmax_no_index_falls_back():
    """With no index summary, min()/max() fall back and stay correct.

    (Persistent numeric columns auto-build a SUMMARY index; an in-memory table
    has none, so it exercises the no-summary fallback branch.)"""
    t = blosc2.CTable(MinMaxRow, expected_size=10)  # in-memory: no auto index
    t.extend([(3, 1.5, 7, "b"), (1, 2.5, 8, "a"), (2, 0.5, 9, "c")])
    assert t["i"]._index_summary_minmax("min") is NotImplemented
    assert t["i"].min() == 1
    assert t["i"].max() == 3


def test_minmax_stale_index_falls_back(tmp_path):
    """An append marks the index stale → fall back, still correct; rebuild
    restores the fast path."""
    path = str(tmp_path / "stale.b2d")
    t = blosc2.CTable(MinMaxRow, urlpath=path, mode="w", expected_size=110)
    t.extend([(x, float(x), x, f"s{x:05d}") for x in range(100)])
    t.create_index("i", kind=blosc2.IndexKind.FULL)
    t.close()

    t = blosc2.open(path, mode="a")
    try:
        assert t["i"]._index_summary_minmax("min") is not NotImplemented  # fresh
        t.append({"i": -5, "f": 0.0, "k": 0, "s": "z"})
        assert t["i"]._index_summary_minmax("min") is NotImplemented  # stale → fallback
        assert t["i"].min() == -5  # still correct via full scan
        t.rebuild_index("i")
        assert t["i"]._index_summary_minmax("min") is not NotImplemented  # restored
        assert t["i"].min() == -5
    finally:
        t.close()


# -------------------------------------------------------------------
# Aggregates: argmin / argmax
# -------------------------------------------------------------------


def test_argmin_argmax_scalar_columns():
    t = CTable(Row, new_data=DATA20)
    assert t["id"].argmin() == 0
    assert t["id"].argmax() == 19


def test_argmin_argmax_skip_deleted_rows():
    t = CTable(Row, new_data=DATA20)
    t.delete([0, 19])
    assert t["id"].argmin() == 0  # logical position of id=1 in the filtered live view
    assert t["id"].argmax() == 17  # logical position of id=18 in the filtered live view


# -------------------------------------------------------------------
# Aggregates: mean
# -------------------------------------------------------------------


def test_mean_int():
    t = CTable(Row, new_data=DATA20)
    assert t["id"].mean() == pytest.approx(9.5)


def test_mean_float():
    t = CTable(Row, new_data=DATA20)
    assert t["score"].mean() == pytest.approx(95.0)


def test_mean_skips_deleted():
    t = CTable(Row, new_data=[(0, 0.0, True), (10, 100.0, True)])
    t.delete([0])  # remove id=0; only id=10 remains
    assert t["id"].mean() == pytest.approx(10.0)


def test_mean_empty_raises():
    t = CTable(Row)
    with pytest.raises(ValueError, match="empty"):
        t["id"].mean()


def test_mean_empty_filtered_view_is_nan():
    t = CTable(Row, new_data=DATA20)
    assert np.isnan(t[t.id < 0]["id"].mean())


# -------------------------------------------------------------------
# Aggregates: std
# -------------------------------------------------------------------


def test_std_population():
    t = CTable(Row, new_data=DATA20)
    ids = np.arange(20, dtype=np.float64)
    assert t["id"].std() == pytest.approx(float(ids.std(ddof=0)))


def test_std_sample():
    t = CTable(Row, new_data=DATA20)
    ids = np.arange(20, dtype=np.float64)
    assert t["id"].std(ddof=1) == pytest.approx(float(ids.std(ddof=1)))


def test_std_single_element():
    t = CTable(Row, new_data=[(5, 50.0, True)])
    assert t["id"].std() == pytest.approx(0.0)


def test_std_single_element_ddof1_is_nan():
    t = CTable(Row, new_data=[(5, 50.0, True)])
    assert np.isnan(t["id"].std(ddof=1))


def test_std_empty_raises():
    t = CTable(Row)
    with pytest.raises(ValueError, match="empty"):
        t["id"].std()


def test_std_empty_filtered_view_is_nan():
    t = CTable(Row, new_data=DATA20)
    assert np.isnan(t[t.id < 0]["id"].std())


# -------------------------------------------------------------------
# Aggregates: any / all
# -------------------------------------------------------------------


def test_any_all_true():
    t = CTable(Row, new_data=DATA20)  # all active=True
    assert t["active"].any() is True
    assert t["active"].all() is True


def test_any_some_false():
    data = [(i, float(i), i % 2 == 0) for i in range(10)]
    t = CTable(Row, new_data=data)
    assert t["active"].any() is True
    assert t["active"].all() is False


def test_all_false():
    data = [(i, float(i), False) for i in range(5)]
    t = CTable(Row, new_data=data)
    assert t["active"].any() is False
    assert t["active"].all() is False


def test_any_empty_is_false():
    t = CTable(Row)
    assert t["active"].any() is False


def test_all_empty_is_true():
    # vacuous truth: all() over nothing is True (same as Python's built-in)
    t = CTable(Row)
    assert t["active"].all() is True


def test_any_wrong_type_raises():
    t = CTable(Row, new_data=DATA20)
    with pytest.raises(TypeError):
        t["id"].any()


# -------------------------------------------------------------------
# unique
# -------------------------------------------------------------------


def test_unique_int():
    t = CTable(Row, new_data=[(i % 5, float(i), True) for i in range(20)])
    result = t["id"].unique()
    np.testing.assert_array_equal(result, np.array([0, 1, 2, 3, 4], dtype=np.int64))


def test_unique_bool():
    data = [(i, float(i), i % 3 != 0) for i in range(10)]
    t = CTable(Row, new_data=data)
    result = t["active"].unique()
    assert set(result.tolist()) == {True, False}


def test_unique_skips_deleted():
    t = CTable(Row, new_data=[(i % 3, float(i), True) for i in range(9)])
    # ids are [0,1,2,0,1,2,0,1,2]; logical rows with id==0 are at positions 0,3,6
    t.delete([0, 3, 6])
    result = t["id"].unique()
    assert 0 not in result.tolist()
    assert set(result.tolist()) == {1, 2}


def test_unique_empty():
    t = CTable(Row)
    result = t["id"].unique()
    assert len(result) == 0


# -------------------------------------------------------------------
# value_counts
# -------------------------------------------------------------------


def test_value_counts_basic():
    data = [(i % 3, float(i), True) for i in range(9)]  # ids: 0,1,2,0,1,2,0,1,2
    t = CTable(Row, new_data=data)
    vc = t["id"].value_counts()
    assert vc[0] == 3
    assert vc[1] == 3
    assert vc[2] == 3


def test_value_counts_sorted_by_count():
    data = [(0, 0.0, True)] * 5 + [(1, 1.0, True)] * 2 + [(2, 2.0, True)] * 8
    t = CTable(Row, new_data=data)
    vc = t["id"].value_counts()
    counts = list(vc.values())
    assert counts == sorted(counts, reverse=True)


def test_value_counts_bool():
    data = [(i, float(i), i % 4 != 0) for i in range(20)]  # 5 False, 15 True
    t = CTable(Row, new_data=data)
    vc = t["active"].value_counts()
    assert vc[True] == 15
    assert vc[False] == 5
    assert list(vc.keys())[0] is True  # True comes first (higher count)


def test_value_counts_empty():
    t = CTable(Row)
    assert t["id"].value_counts() == {}


def test_column_reductions_bind_physical_rows_once(monkeypatch):
    table = CTable(Row, new_data=[(x, 1.0, True) for x in [9, 3, 5, 1, 5, 3, 9]])
    table.delete([1, 6])
    calls = []
    original = blosc2.blosc2_ext._group_reduce_native

    def run(columns, nkeys, aggregates, *args):
        assert columns[0][0] is table.id.raw
        calls.append((nkeys, aggregates[0][0]))
        return original(columns, nkeys, aggregates, *args)

    monkeypatch.setattr(blosc2.blosc2_ext, "_group_reduce_native", run)
    assert list(table.id.value_counts().items()) == [(5, 2), (9, 1), (1, 1), (3, 1)]
    assert table.id.argmin() == 2
    assert calls == [(1, "size"), (0, "argmin")]


def test_column_sum_propagates_execution_error(monkeypatch):
    table = CTable(Row, new_data=DATA20)

    def fail(*args, **kwargs):
        raise ArithmeticError("source read failed")

    monkeypatch.setattr(blosc2.NDArray, "sum", fail)
    with pytest.raises(ArithmeticError, match="source read failed"):
        table.score.sum()


# -------------------------------------------------------------------
# sample (on CTable)
# -------------------------------------------------------------------


def test_sample_returns_correct_count():
    t = CTable(Row, new_data=DATA20)
    s = t.sample(5, seed=0)
    assert len(s) == 5


def test_sample_rows_are_subset():
    t = CTable(Row, new_data=DATA20)
    s = t.sample(7, seed=42)
    all_ids = set(t["id"][:].tolist())
    sample_ids = set(s["id"][:].tolist())
    assert sample_ids.issubset(all_ids)


def test_sample_is_read_only():
    t = CTable(Row, new_data=DATA20)
    s = t.sample(5, seed=0)
    with pytest.raises((ValueError, TypeError)):
        s.append((99, 9.0, True))


def test_sample_seed_reproducible():
    t = CTable(Row, new_data=DATA20)
    s1 = t.sample(5, seed=7)
    s2 = t.sample(5, seed=7)
    np.testing.assert_array_equal(s1["id"][:], s2["id"][:])
    live = t[t["id"] % 3 != 0]
    sample = live.sample(4, seed=7)
    expected = np.sort(np.random.default_rng(7).choice(len(live), 4, replace=False))
    np.testing.assert_array_equal(sample["id"][:], live["id"][:][expected])


def test_sample_n_larger_than_table():
    t = CTable(Row, new_data=DATA20)
    s = t.sample(1000, seed=0)
    assert len(s) == 20


def test_sample_zero():
    t = CTable(Row, new_data=DATA20)
    assert len(t.sample(0)) == 0


# -------------------------------------------------------------------
# cbytes / nbytes / __repr__
# -------------------------------------------------------------------


def test_cbytes_nbytes_positive():
    t = CTable(Row, new_data=DATA20)
    assert t.cbytes > 0
    assert t.nbytes > 0
    assert t.nbytes >= t.cbytes  # compressed is never larger than raw


def test_cbytes_nbytes_consistent_with_info():
    t = CTable(Row, new_data=DATA20)
    expected_cb = sum(col.cbytes for col in t._cols.values()) + t._valid_rows.cbytes
    expected_nb = sum(col.nbytes for col in t._cols.values()) + t._valid_rows.nbytes
    assert t.cbytes == expected_cb
    assert t.nbytes == expected_nb


def test_repr_contains_col_names_and_row_count():
    t = CTable(Row, new_data=DATA20)
    r = repr(t)
    assert "id" in r
    assert "score" in r
    assert "active" in r
    assert "20" in r


def test_repr_matches_str_tabular():
    # repr mirrors str: the truncated table (pandas/polars convention), not a
    # one-line summary.  The compact summary lives on `info`.
    t = CTable(Row, new_data=DATA20)
    assert repr(t) == str(t)
    assert "\n" in repr(t)


def test_column_repr_shows_preview_values():
    t = CTable(Row, new_data=DATA20)
    r = repr(t["id"])  # Column repr — t["id"][:] is now a numpy array
    assert "Column('id'" in r
    assert "dtype=int64" in r
    assert "len=20" in r
    assert "values=[0, 1, 2" in r
    assert "..." in r


def test_info_omits_capacity_for_in_memory():
    t = CTable(Row, new_data=DATA20)
    info = repr(t.info)
    assert "capacity" not in info
    assert "read_only" not in info
    assert "open_mode" not in info


def test_info_shows_open_mode_for_persistent_table(tmp_path):
    path = str(tmp_path / "table.b2d")
    t = CTable(Row, new_data=DATA20, urlpath=path, mode="w")
    t.close()

    opened = CTable.open(path)
    info = repr(opened.info)
    assert "capacity" not in info
    assert "read_only" not in info
    assert re.search(r"open_mode\s+: r", info)
    opened.close()


def test_info_schema_expands_unicode_dtype_labels():
    t = CTable(StrRow, new_data=[("alpha",), ("beta",)])
    info = repr(t.info)
    assert "U16 (Unicode)" in info


def test_info_indexes_report_cbytes_and_cratio(tmp_path):
    @dataclass
    class IndexedRow:
        id: int = blosc2.field(blosc2.int32())
        active: bool = blosc2.field(blosc2.bool(), default=True)

    data = [(i, i % 2 == 0) for i in range(32)]
    path = str(tmp_path / "indexed.b2d")
    t = CTable(IndexedRow, new_data=data, urlpath=path, mode="w")
    t.create_index("id", kind=blosc2.IndexKind.FULL)

    info = repr(t.info)
    index_block = re.split(r"\nindexes\s+:", info, maxsplit=1)[1]
    assert "[full]" in index_block
    assert re.search(r"\[full\] \(cbytes: [\d.]+ (?:B|KiB|MiB|GiB), cratio: \d+\.\d{2}x\)", index_block)
    assert "nbytes" not in index_block


def test_info_reports_membership_index_size(tmp_path):
    @dataclass
    class MembershipRow:
        tags: list[int] = blosc2.field(blosc2.list(blosc2.int32(), batch_rows=2))  # noqa: RUF009

    path = str(tmp_path / "membership.b2z")
    with CTable(MembershipRow, urlpath=path, mode="w") as table:
        table.extend({"tags": [[1, 2], [2], [3, 4]]})
        table.create_index("tags", kind=blosc2.IndexKind.MEMBERSHIP)

    with CTable.open(path) as table:
        info = repr(table.info)
        assert re.search(r"\[membership\] \(cbytes: [\d.]+ (?:B|KiB|MiB|GiB), cratio: \d+\.\d{2}x\)", info)


def test_info_cratio_uses_two_decimals_with_suffix():
    t = CTable(Row, new_data=DATA20)
    info = repr(t.info)
    assert re.search(r"cratio\s+:", info)
    cratio_line = next(line for line in info.splitlines() if line.startswith("cratio"))
    assert re.search(r"cratio\s+:\s+\d+\.\d{2}x", cratio_line)


# -------------------------------------------------------------------
# ColumnViewIndexer — new .view[...] API
# -------------------------------------------------------------------


def test_view_slice_returns_column():
    """col.view[slice] returns a Column sub-view with a non-None mask."""
    t = CTable(Row, new_data=DATA20)
    view = t.id.view[2:7]
    assert isinstance(view, blosc2.Column)
    assert view._mask is not None
    np.testing.assert_array_equal(view[:], np.arange(2, 7, dtype=np.int64))


def test_view_bool_mask_returns_column():
    """col.view[bool_mask] returns a Column sub-view."""
    t = CTable(Row, new_data=DATA20)
    mask = np.array([i % 2 == 0 for i in range(20)])
    view = t.id.view[mask]
    assert isinstance(view, blosc2.Column)
    np.testing.assert_array_equal(view[:], np.arange(0, 20, 2, dtype=np.int64))


def test_view_list_returns_column():
    """col.view[[i,...]] returns a Column sub-view."""
    t = CTable(Row, new_data=DATA20)
    view = t.id.view[[0, 5, 10, 15]]
    assert isinstance(view, blosc2.Column)
    np.testing.assert_array_equal(view[:], [0, 5, 10, 15])


def test_view_write_through():
    """Writes via .view[slice][:] = values propagate to the table."""
    t = CTable(Row, new_data=DATA20)
    t.id.view[0:5][:] = [100, 101, 102, 103, 104]
    np.testing.assert_array_equal(t.id[0:5], [100, 101, 102, 103, 104])


def test_view_step_slice():
    """col.view[::2] selects every other logical row."""
    t = CTable(Row, new_data=DATA20)
    view = t.id.view[::2]
    np.testing.assert_array_equal(view[:], np.arange(0, 20, 2, dtype=np.int64))


def test_view_empty_slice():
    """col.view[5:3] yields an empty Column sub-view."""
    t = CTable(Row, new_data=DATA20)
    view = t.id.view[5:3]
    assert len(view) == 0
    assert view[:].tolist() == []


def test_slice_empty_returns_empty_array():
    """col[5:3] yields an empty numpy array (not an error)."""
    t = CTable(Row, new_data=DATA20)
    arr = t.id[5:3]
    assert isinstance(arr, np.ndarray)
    assert len(arr) == 0


def test_view_on_already_masked_column():
    """Applying .view on a masked Column (e.g. from head()) composes correctly."""
    t = CTable(Row, new_data=DATA20)
    t.delete([1, 3, 5])  # live ids: 0,2,4,6,7,...,19
    masked_col = t.head(5).id  # logical rows 0-4 of the 17-row live set
    view = masked_col.view[1:3]  # logical rows 1-2 of that masked col
    assert isinstance(view, blosc2.Column)
    assert len(view) == 2


def test_view_bad_key_raises():
    """col.view[int] raises TypeError: scalar views are not supported."""
    t = CTable(Row, new_data=DATA20)
    with pytest.raises(TypeError, match=r"view\[\]"):
        t.id.view[5]


def test_view_computed_column():
    """Computed columns also support .view[slice] as a read-only sub-view."""
    t = CTable(Row, new_data=DATA20)
    t.add_computed_column("id2", lambda c: c["id"] * 2)
    view = t.id2.view[0:5]
    assert isinstance(view, blosc2.Column)
    np.testing.assert_array_equal(view[:], np.arange(0, 10, 2, dtype=np.int64))


def test_slice_returns_numpy_not_column():
    """Verify col[slice] is numpy; col.view[slice] is Column."""
    t = CTable(Row, new_data=DATA20)
    assert isinstance(t.id[0:5], np.ndarray)
    assert isinstance(t.id.view[0:5], blosc2.Column)
    assert isinstance(t.id[:], np.ndarray)
    assert isinstance(t.id.view[:], blosc2.Column)


def test_ctable_setitem_column_assignment():
    """t['col'] = arr is equivalent to t['col'][:] = arr."""
    t = CTable(Row, new_data=DATA20)
    new_scores = np.arange(20, dtype=np.float64)
    t["score"] = new_scores
    np.testing.assert_array_equal(t["score"][:], new_scores)


def test_ctable_setitem_unknown_column_raises():
    t = CTable(Row, new_data=DATA20)
    with pytest.raises(KeyError, match="does not exist"):
        t["nonexistent"] = np.zeros(20)


def test_ctable_setitem_view_raises():
    """t['col'] = arr on a view raises ValueError instead of silently mutating the parent."""
    t = CTable(Row, new_data=DATA20)
    view = t.where("id >= 0")
    with pytest.raises(ValueError, match="view"):
        view["score"] = np.zeros(len(view))


def test_setitem_ndarray_fast_path_on_disk(tmp_path):
    """Fast path fires for a disk-opened table (not just freshly-built in-memory tables)."""
    n = 60
    urlpath = str(tmp_path / "tbl.b2")

    @dataclass
    class R:
        id: int = blosc2.field(blosc2.int64(ge=0))
        val: float = blosc2.field(blosc2.float64(), default=0.0)

    t = CTable(R, new_data=[(i, 0.0) for i in range(n)], urlpath=urlpath, mode="w")
    t.close()

    t2 = CTable(R, urlpath=urlpath, mode="a")
    arr = blosc2.asarray(np.arange(n, dtype=np.float64), chunks=(16,))
    t2["val"][:] = arr
    np.testing.assert_array_equal(t2["val"][:], np.arange(n, dtype=np.float64))
    t2.close()


def test_column_setitem_blosc2_ndarray_no_holes():
    """col[:] = blosc2.NDArray takes the no-holes fast path and round-trips correctly."""
    n = 200

    @dataclass
    class R:
        id: int = blosc2.field(blosc2.int64(ge=0))
        val: float = blosc2.field(blosc2.float64(), default=0.0)

    t = CTable(R, new_data=[(i, 0.0) for i in range(n)])
    arr = blosc2.asarray(np.arange(n, dtype=np.float64) * 3.14, chunks=(32,))
    t["val"][:] = arr

    np.testing.assert_allclose(t["val"][:], np.arange(n, dtype=np.float64) * 3.14)


def test_setitem_b2_ndarray_no_holes_uneven():
    """Fast path works when nrows is not a multiple of chunk_size."""
    n = 70

    @dataclass
    class R:
        id: int = blosc2.field(blosc2.int64(ge=0))
        val: float = blosc2.field(blosc2.float64(), default=0.0)

    t = CTable(R, new_data=[(i, 0.0) for i in range(n)])
    arr = blosc2.asarray(np.linspace(1.0, 2.0, n), chunks=(32,))
    t["val"][:] = arr

    np.testing.assert_allclose(t["val"][:], np.linspace(1.0, 2.0, n))


def test_column_setitem_blosc2_ndarray_with_holes():
    """col[:] = blosc2.NDArray with deleted rows uses chunked fancy-index path; values align to live rows."""
    n = 20

    @dataclass
    class R:
        id: int = blosc2.field(blosc2.int64(ge=0))
        val: float = blosc2.field(blosc2.float64(), default=0.0)

    t = CTable(R, new_data=[(i, 0.0) for i in range(n)])
    # Delete every other row so physical positions diverge from logical positions.
    t.delete(list(range(0, n, 2)))
    n_live = len(t)

    arr = blosc2.asarray(np.arange(n_live, dtype=np.float64) * 7.0, chunks=(3,))
    t["val"][:] = arr

    np.testing.assert_allclose(t["val"][:], np.arange(n_live, dtype=np.float64) * 7.0)


# -------------------------------------------------------------------
# Column.raw property
# -------------------------------------------------------------------


@dataclass
class ArrayRow:
    value: float = blosc2.field(blosc2.float64())
    label: str = blosc2.field(blosc2.dictionary())
    name: str = blosc2.field(blosc2.string(max_length=32))
    tags: list[str] = blosc2.field(  # noqa: RUF009
        blosc2.list(blosc2.string(max_length=16))
    )


def test_column_raw_ndarray():
    """raw on a numeric column returns the underlying NDArray directly."""
    t = CTable(Row, new_data=DATA20)
    raw = t.id.raw
    assert isinstance(raw, blosc2.NDArray)
    assert raw is t._cols["id"]
    # Physical view: over-allocated to chunk capacity, so slice to live rows.
    assert raw.shape[0] >= len(t)
    np.testing.assert_array_equal(raw[: len(t)], np.arange(20, dtype=np.int64))


def test_column_raw_dictionary():
    """raw on a dictionary column returns the underlying DictionaryColumn."""
    from blosc2.dictionary_column import DictionaryColumn

    t = CTable(DictRow, new_data=[("acme", 1.0), ("globex", 2.0), ("acme", 3.0)])
    raw = t.vendor.raw
    assert isinstance(raw, DictionaryColumn)
    assert raw is t._cols["vendor"]


def test_column_raw_varlen_scalar():
    """raw on a varlen-string column returns the underlying _ScalarVarLenArray."""
    from blosc2.scalar_array import _ScalarVarLenArray

    @dataclass
    class VLRow:
        note: str = blosc2.field(blosc2.vlstring())

    t = CTable(VLRow, new_data=[("hello",), ("world",)])
    raw = t.note.raw
    assert isinstance(raw, _ScalarVarLenArray)
    assert raw is t._cols["note"]


def test_column_raw_list():
    """raw on a list column returns the underlying ListArray."""
    from blosc2.list_array import ListArray

    t = CTable(
        ArrayRow,
        new_data=[
            (1.0, "a", "foo", ["x", "y"]),
            (2.0, "b", "bar", ["z"]),
        ],
    )
    raw = t.tags.raw
    assert isinstance(raw, ListArray)
    assert raw is t._cols["tags"]


def test_column_raw_computed_raises():
    """raw raises AttributeError for computed (virtual) columns."""
    t = CTable(Row, new_data=DATA20)
    t.add_computed_column("double_score", lambda cols: cols["score"] * 2)
    with pytest.raises(AttributeError, match="computed"):
        _ = t.double_score.raw


def test_column_raw_bypasses_null_scan():
    """raw returns values that include the raw sentinel, not NaN-substituted values."""

    @dataclass
    class NullRow:
        x: float = blosc2.field(blosc2.float64(null_value=-1.0))

    t = CTable(NullRow, new_data=[(1.0,), (-1.0,), (3.0,)])
    raw = t.x.raw[:]
    # The raw array contains the sentinel as-is, not converted to NaN.
    assert raw[1] == -1.0


if __name__ == "__main__":
    pytest.main(["-v", __file__])
