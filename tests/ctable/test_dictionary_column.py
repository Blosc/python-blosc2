#######################################################################
# Copyright (c) 2019-present, Blosc Development Team <blosc@blosc.org>
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#######################################################################
"""Tests for the CTable dictionary column type."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass

import numpy as np
import pytest

import blosc2
from blosc2 import CTable, DictionarySpec
from blosc2.dictionary_column import DictionaryColumn
from blosc2.schema_compiler import compile_schema, schema_from_dict, schema_to_dict

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")


# ---------------------------------------------------------------------------
# Unit tests: DictionarySpec and schema compiler
# ---------------------------------------------------------------------------


class TestDictionarySpec:
    def test_default_construction(self):
        spec = blosc2.dictionary()
        assert spec.ordered is False
        assert spec.nullable is True
        assert spec.null_code == -1

    def test_wrong_index_type_raises(self):
        with pytest.raises(TypeError, match="int32"):
            blosc2.dictionary(index_type=blosc2.int64())

    def test_wrong_value_type_raises(self):
        with pytest.raises(TypeError, match="vlstring"):
            blosc2.dictionary(value_type=blosc2.string(max_length=32))

    def test_metadata_roundtrip(self):
        spec = blosc2.dictionary(ordered=True, nullable=False)
        d = spec.to_metadata_dict()
        assert d["kind"] == "dictionary"
        assert d["ordered"] is True
        assert d["nullable"] is False
        assert d["null_code"] == -1

    def test_schema_serialization_roundtrip(self):
        @dataclass
        class Row:
            vendor: str = blosc2.field(blosc2.dictionary())
            fare: float = blosc2.field(blosc2.float64())

        schema = compile_schema(Row)
        d = schema_to_dict(schema)
        schema2 = schema_from_dict(d)
        col = schema2.columns_by_name["vendor"]
        assert isinstance(col.spec, DictionarySpec)
        assert col.spec.ordered is False
        assert col.spec.nullable is True

    def test_dataclass_annotation_must_be_str(self):
        from blosc2.schema_compiler import validate_annotation_matches_spec

        spec = blosc2.dictionary()
        with pytest.raises(TypeError, match="str"):
            validate_annotation_matches_spec("x", int, spec)

    def test_dataclass_annotation_str_ok(self):
        from blosc2.schema_compiler import validate_annotation_matches_spec

        spec = blosc2.dictionary()
        validate_annotation_matches_spec("x", str, spec)  # should not raise


# ---------------------------------------------------------------------------
# CTable behavior tests
# ---------------------------------------------------------------------------


@dataclass
class TripRow:
    vendor: str = blosc2.field(blosc2.dictionary())
    fare: float = blosc2.field(blosc2.float64())


DATA = [
    {"vendor": "Uber", "fare": 10.5},
    {"vendor": "Lyft", "fare": 7.2},
    {"vendor": "Uber", "fare": 15.0},
    {"vendor": "Via", "fare": 5.0},
]

# Tuple form for extend()
DATA_TUPLES = [
    ("Uber", 10.5),
    ("Lyft", 7.2),
    ("Uber", 15.0),
    ("Via", 5.0),
]


def _logical_mask_values(ct, mask):
    """Materialize a physical predicate as logical/live-row values."""
    arr = mask.compute() if isinstance(mask, blosc2.LazyExpr) else mask
    arr = arr[:] if isinstance(arr, blosc2.NDArray) else arr
    return arr[ct._valid_rows[:]].tolist()


class TestCTableBehavior:
    def test_append_and_read(self):
        ct = CTable(TripRow)
        for row in DATA:
            ct.append(row)
        assert ct.nrows == 4
        assert ct["vendor"][:] == ["Uber", "Lyft", "Uber", "Via"]
        assert ct["vendor"][0] == "Uber"
        assert ct["vendor"][1] == "Lyft"

    def test_repeated_strings_reuse_codes(self):
        ct = CTable(TripRow)
        for row in DATA:
            ct.append(row)
        codes = ct._cols["vendor"].codes[:4].tolist()
        assert codes[0] == codes[2]  # "Uber" appears twice with same code
        assert len(ct._cols["vendor"].dictionary) == 3  # Uber, Lyft, Via

    def test_null_slot(self):
        ct = CTable(TripRow)
        ct.append({"vendor": None, "fare": 0.0})
        assert ct["vendor"][0] is None
        assert ct._cols["vendor"].codes[0] == -1

    def test_nullable_false_rejects_null(self):
        @dataclass
        class NNRow:
            vendor: str = blosc2.field(blosc2.dictionary(nullable=False))
            fare: float = blosc2.field(blosc2.float64())

        ct = CTable(NNRow)
        with pytest.raises((ValueError, TypeError)):
            ct.append({"vendor": None, "fare": 0.0})

    def test_invalid_type_raises(self):
        ct = CTable(TripRow)
        with pytest.raises((TypeError, ValueError)):
            ct.append({"vendor": 42, "fare": 0.0})

    def test_extend_batch(self):
        ct = CTable(TripRow)
        ct.extend(DATA_TUPLES)
        assert ct.nrows == 4
        assert ct["vendor"][:] == ["Uber", "Lyft", "Uber", "Via"]

    def test_codes_and_dictionary_properties(self):
        ct = CTable(TripRow)
        ct.extend(DATA_TUPLES)
        dc = ct._cols["vendor"]
        assert isinstance(dc, DictionaryColumn)
        assert list(dc.dictionary) == ["Uber", "Lyft", "Via"]
        codes = dc.codes[:4].tolist()
        assert codes == [0, 1, 0, 2]

    def test_equality_filter(self):
        ct = CTable(TripRow)
        ct.extend(DATA_TUPLES)
        mask = ct["vendor"] == "Uber"
        assert _logical_mask_values(ct, mask) == [True, False, True, False]

    def test_equality_absent_value_returns_false(self):
        ct = CTable(TripRow)
        ct.extend(DATA_TUPLES)
        mask = ct["vendor"] == "Waymo"
        assert _logical_mask_values(ct, mask) == [False, False, False, False]

    def test_equality_none(self):
        ct = CTable(TripRow)
        ct.extend(DATA_TUPLES)
        ct.append({"vendor": None, "fare": 0.0})
        mask = ct["vendor"] == None  # noqa: E711
        assert _logical_mask_values(ct, mask) == [False, False, False, False, True]

    def test_string_where_expression_on_dictionary_column(self):
        # A string where() referencing a dictionary column must resolve the
        # literal to its code instead of failing with "Unknown symbol".
        ct = CTable(TripRow)
        ct.extend(DATA_TUPLES)

        assert ct.where('vendor == "Uber"')["fare"][:].tolist() == [10.5, 15.0]
        assert ct.where('vendor != "Uber"')["fare"][:].tolist() == [7.2, 5.0]
        # Combined with a regular-column predicate.
        assert ct.where('vendor == "Uber" and fare > 12')["fare"][:].tolist() == [15.0]
        # Absent literal -> no match (no crash).
        assert ct.where('vendor == "Waymo"').nrows == 0

    def test_string_where_substring_in_dictionary_column(self):
        # '"needle" in dictcol' is a substring filter over the dictionary values.
        @dataclass
        class Row:
            company: str = blosc2.field(blosc2.dictionary())
            amount: float = blosc2.field(blosc2.float64())

        ct = CTable(Row)
        ct.extend([("Acme Inc", 7.0), ("Santamaria Cabs", 15.0), ("Beta", 5.0), ("Acme LLC", 9.0)])

        assert ct.where('"Acme" in company')["amount"][:].tolist() == [7.0, 9.0]
        assert ct.where('"acme" in company').nrows == 0  # case-sensitive
        assert ct.where('"zzz" in company').nrows == 0  # no match -> empty
        # Combines with other predicates and operators.
        assert ct.where('"Acme" in company and amount > 8')["amount"][:].tolist() == [9.0]
        assert ct.where('"Acme" in company or "Beta" in company').nrows == 3

    def test_where_dict_literal_special_chars(self):
        # Literals with commas/spaces/dashes (e.g. chicago-taxi company names).
        @dataclass
        class Row:
            company: str = blosc2.field(blosc2.dictionary())
            n: int = blosc2.field(blosc2.int64())

        name = "3721 - Santamaria Express, Alvaro Santamaria"
        ct = CTable(Row)
        ct.extend([(name, 1), ("Acme", 2), (name, 3)])

        assert ct.where(f'company == "{name}"')["n"][:].tolist() == [1, 3]
        assert ct.where(f"company == '{name}'")["n"][:].tolist() == [1, 3]  # single quotes too

    def test_dict_pred_combines_in_aggregate(self):
        ct = CTable(TripRow)
        ct.extend(DATA_TUPLES)
        assert ct["fare"].sum(where=(ct["fare"] > 6) & (ct["vendor"] == "Uber")) == pytest.approx(25.5)

    def test_isin(self):
        ct = CTable(TripRow)
        ct.extend(DATA_TUPLES)
        mask = ct["vendor"].isin(["Uber", "Via"])
        assert mask.tolist() == [True, False, True, True]

    def test_isin_absent_values(self):
        ct = CTable(TripRow)
        ct.extend(DATA_TUPLES)
        mask = ct["vendor"].isin(["Waymo"])
        assert all(not v for v in mask.tolist())

    def test_is_null(self):
        """Already one flag per live row, unlike a raw comparison predicate.

        ``is_null()`` reports what the *user* sees, so it needs no
        physical-to-logical conversion -- and every other column kind has always
        answered that way.  A comparison such as ``col == "Uber"`` is the
        physical predicate ``_logical_mask_values`` exists for.
        """
        ct = CTable(TripRow)
        ct.extend(DATA_TUPLES)
        ct.append({"vendor": None, "fare": 0.0})
        assert ct["vendor"].is_null().tolist() == [False, False, False, False, True]

    def test_is_null_survives_deletions_and_views(self):
        """The gather is what keeps it aligned with the rows it describes."""
        ct = CTable(TripRow)
        ct.extend(DATA_TUPLES)
        ct.append({"vendor": None, "fare": 0.0})
        ct.delete(0)
        assert ct["vendor"].is_null().tolist() == [False, False, False, True]
        assert ct["vendor"].null_count() == 1
        assert ct["vendor"].to_numpy(masked=True).mask.tolist() == [False, False, False, True]

    def test_null_count(self):
        ct = CTable(TripRow)
        ct.extend(DATA_TUPLES)
        ct.append({"vendor": None, "fare": 0.0})
        assert ct["vendor"].null_count() == 1

    def test_is_dictionary_property(self):
        ct = CTable(TripRow)
        ct.extend(DATA_TUPLES)
        assert ct["vendor"].is_dictionary is True
        assert ct["fare"].is_dictionary is False


# ---------------------------------------------------------------------------
# Persistence tests
# ---------------------------------------------------------------------------


class TestPersistence:
    def test_b2d_roundtrip(self, tmp_path):
        p = str(tmp_path / "trips.b2d")
        ct = CTable(TripRow, urlpath=p, mode="w")
        ct.extend(DATA_TUPLES)
        ct.close()

        ct2 = CTable.open(p, mode="r")
        assert ct2.nrows == 4
        assert ct2["vendor"][:] == ["Uber", "Lyft", "Uber", "Via"]
        assert ct2._cols["vendor"].dictionary == ["Uber", "Lyft", "Via"]
        ct2.close()

    def test_b2z_roundtrip(self, tmp_path):
        p = str(tmp_path / "trips.b2z")
        ct = CTable(TripRow, urlpath=p, mode="w")
        ct.extend(DATA_TUPLES)
        ct.close()

        ct2 = CTable.open(p, mode="r")
        assert ct2.nrows == 4
        assert ct2["vendor"][:] == ["Uber", "Lyft", "Uber", "Via"]
        ct2.close()


# ---------------------------------------------------------------------------
# Arrow import / export tests
# ---------------------------------------------------------------------------


class TestArrowInterop:
    def _make_arrow_table(self, index_type=None, value_type=None, values=None, ordered=False):
        if index_type is None:
            index_type = pa.int32()
        if value_type is None:
            value_type = pa.string()
        if values is None:
            values = ["Uber", "Lyft", "Uber", None]
        return pa.table(
            {
                "vendor": pa.array(values, type=pa.dictionary(index_type, value_type, ordered=ordered)),
                "fare": pa.array([10.5, 7.2, 15.0, 0.0], type=pa.float64()),
            }
        )

    def test_import_dict_int32(self):
        at = self._make_arrow_table(index_type=pa.int32())
        ct = CTable.from_arrow(at.schema, at.to_batches())
        assert ct["vendor"][:] == ["Uber", "Lyft", "Uber", None]

    def test_import_dict_resizes_codes_to_arrow_capacity(self):
        values = ["Taxi"] * 4096 + ["Flash"] * 10
        at = pa.table({"vendor": pa.array(values, type=pa.dictionary(pa.int32(), pa.string()))})

        ct = CTable.from_arrow(at.schema, at.to_batches(), capacity_hint=len(values))

        assert len(ct._cols["vendor"].codes) >= len(values)
        assert ct["vendor"][-10:] == ["Flash"] * 10

    def test_import_dict_int8(self):
        at = self._make_arrow_table(index_type=pa.int8())
        ct = CTable.from_arrow(at.schema, at.to_batches())
        assert ct["vendor"][:] == ["Uber", "Lyft", "Uber", None]

    def test_import_dict_int16(self):
        at = self._make_arrow_table(index_type=pa.int16())
        ct = CTable.from_arrow(at.schema, at.to_batches())
        assert ct["vendor"][:] == ["Uber", "Lyft", "Uber", None]

    def test_import_dict_int64(self):
        at = self._make_arrow_table(index_type=pa.int64())
        ct = CTable.from_arrow(at.schema, at.to_batches())
        assert ct["vendor"][:] == ["Uber", "Lyft", "Uber", None]

    def test_import_dict_uint8(self):
        at = self._make_arrow_table(index_type=pa.uint8())
        ct = CTable.from_arrow(at.schema, at.to_batches())
        assert ct["vendor"][:] == ["Uber", "Lyft", "Uber", None]

    def test_import_dict_uint32(self):
        at = self._make_arrow_table(index_type=pa.uint32())
        ct = CTable.from_arrow(at.schema, at.to_batches())
        assert ct["vendor"][:] == ["Uber", "Lyft", "Uber", None]

    def test_import_unsigned_dictionary_without_pandas(self):
        script = """
from importlib.abc import MetaPathFinder
import sys

class NoPandas(MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == 'pandas' or fullname.startswith('pandas.'):
            raise ModuleNotFoundError("pandas intentionally unavailable", name=fullname)

sys.meta_path.insert(0, NoPandas())
import pyarrow as pa
from blosc2 import CTable

for dtype in (pa.uint8(), pa.uint32()):
    for codes in ([0, None], [None, None], []):
        indices = pa.array(codes, type=dtype)
        column = pa.DictionaryArray.from_arrays(indices, pa.array(['A']))
        table = pa.table({'vendor': column})
        result = CTable.from_arrow(table.schema, table.to_batches())
        assert result['vendor'][:] == ['A' if code == 0 else None for code in codes]
"""
        result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr

    def test_import_dict_uint_exceeding_int32_raises(self):
        import numpy as np

        class MockCombined:
            indices = pa.array([np.iinfo(np.int32).max + 1], type=pa.uint64())
            dictionary = pa.array(["a"], type=pa.string())

        class MockCol:
            def combine_chunks(self):
                return MockCombined()

        with pytest.raises(ValueError, match=r"exceeding int32\.max"):
            CTable._arrow_type_to_spec(
                pa,
                pa.dictionary(pa.uint64(), pa.string()),
                MockCol(),
            )

    def test_import_nulls_preserved(self):
        at = self._make_arrow_table(values=["A", None, "B", None])
        ct = CTable.from_arrow(at.schema, at.to_batches())
        assert ct["vendor"][:] == ["A", None, "B", None]
        assert ct._cols["vendor"].codes[:4].tolist() == [0, -1, 1, -1]

    def test_export_produces_dict_type(self):
        at = self._make_arrow_table()
        ct = CTable.from_arrow(at.schema, at.to_batches())
        (batch,) = ct.iter_arrow_batches()
        field = batch.schema.field("vendor")
        assert pa.types.is_dictionary(field.type)
        assert field.type.index_type == pa.int32()
        assert field.type.value_type == pa.string()

    def test_export_values_match(self):
        at = self._make_arrow_table()
        ct = CTable.from_arrow(at.schema, at.to_batches())
        (batch,) = ct.iter_arrow_batches()
        assert batch.column("vendor").to_pylist() == ["Uber", "Lyft", "Uber", None]

    def test_parquet_roundtrip(self, tmp_path):
        path = tmp_path / "test.parquet"
        at = self._make_arrow_table(values=["Uber", "Lyft", "Uber", "Via"])
        pq.write_table(at, path)
        ct = CTable.from_parquet(path)
        assert isinstance(ct._schema.columns_by_name["vendor"].spec, DictionarySpec)
        assert ct["vendor"][:] == ["Uber", "Lyft", "Uber", "Via"]

        path2 = tmp_path / "roundtrip.parquet"
        ct.to_parquet(path2)
        at2 = pq.read_table(path2)
        assert pa.types.is_dictionary(at2.schema.field("vendor").type)
        assert at2.column("vendor").to_pylist() == ["Uber", "Lyft", "Uber", "Via"]

    def test_chunked_dict_unification(self):
        """Two batches with different chunk-local dictionaries → global unification."""
        batch1 = pa.record_batch(
            {"vendor": pa.array(["Uber", "Lyft"], type=pa.dictionary(pa.int32(), pa.string()))},
            schema=pa.schema([pa.field("vendor", pa.dictionary(pa.int32(), pa.string()))]),
        )
        batch2 = pa.record_batch(
            {"vendor": pa.array(["Via", "Uber"], type=pa.dictionary(pa.int32(), pa.string()))},
            schema=pa.schema([pa.field("vendor", pa.dictionary(pa.int32(), pa.string()))]),
        )
        schema = pa.schema([pa.field("vendor", pa.dictionary(pa.int32(), pa.string()))])
        ct = CTable.from_arrow(schema, [batch1, batch2])
        assert ct["vendor"][:] == ["Uber", "Lyft", "Via", "Uber"]
        codes = ct._cols["vendor"].codes[:4].tolist()
        # Uber should have the same code in both positions
        assert codes[0] == codes[3]

    def test_ordered_dict_inconsistent_order_raises(self):
        schema = pa.schema([pa.field("x", pa.dictionary(pa.int32(), pa.string(), ordered=True))])
        batch1 = pa.record_batch(
            {"x": pa.array(["A", "B"], type=pa.dictionary(pa.int32(), pa.string(), ordered=True))},
            schema=schema,
        )
        # Batch2 has different order for existing values
        batch2 = pa.record_batch(
            {"x": pa.array(["B", "A"], type=pa.dictionary(pa.int32(), pa.string(), ordered=True))},
            schema=schema,
        )
        with pytest.raises(ValueError, match="ordered"):
            CTable.from_arrow(schema, [batch1, batch2])

    def test_unsupported_dict_value_type_raises(self):
        schema = pa.schema([pa.field("x", pa.dictionary(pa.int32(), pa.int64()))])
        at = pa.table({"x": pa.array([1, 2], type=pa.dictionary(pa.int32(), pa.int64()))})
        with pytest.raises(TypeError, match="dictionary"):
            CTable.from_arrow(schema, at.to_batches())


# ---------------------------------------------------------------------------
# Index tests
# ---------------------------------------------------------------------------


class TestIndex:
    def test_create_index(self):
        ct = CTable(TripRow)
        ct.extend(DATA_TUPLES)
        idx = ct.create_index("vendor")
        assert idx is not None

    def test_index_metadata_is_logical(self):
        ct = CTable(TripRow)
        ct.extend(DATA_TUPLES)
        ct.create_index("vendor")
        catalog = ct._storage.load_index_catalog()
        assert "vendor" in catalog

    def test_equality_uses_codes(self):
        ct = CTable(TripRow)
        ct.extend(DATA_TUPLES)
        mask = ct["vendor"] == "Uber"
        assert _logical_mask_values(ct, mask) == [True, False, True, False]

    def test_isin_uses_codes(self):
        ct = CTable(TripRow)
        ct.extend(DATA_TUPLES)
        mask = ct["vendor"].isin(["Lyft", "Via"])
        assert mask.tolist() == [False, True, False, True]

    def test_append_after_index(self, tmp_path):
        p = str(tmp_path / "indexed.b2d")
        ct = CTable(TripRow, urlpath=p, mode="w")
        ct.extend(DATA_TUPLES)
        ct.create_index("vendor")
        ct.append({"vendor": "Uber", "fare": 20.0})
        assert ct.nrows == 5
        mask = ct["vendor"] == "Uber"
        assert mask.sum() == 3
        ct.close()


# ---------------------------------------------------------------------------
# CLI tests
# ---------------------------------------------------------------------------


def test_cli_preserves_dict_by_default(tmp_path):
    from blosc2.cli.parquet_to_blosc2 import main

    path = tmp_path / "dict.parquet"
    out = tmp_path / "dict.b2d"
    at = pa.table(
        {"vendor": pa.array(["Uber", "Lyft", "Uber", "Via"], type=pa.dictionary(pa.int32(), pa.string()))}
    )
    pq.write_table(at, path)

    assert main([str(path), str(out)]) == 0

    ct = CTable.open(str(out), mode="r")
    assert isinstance(ct._schema.columns_by_name["vendor"].spec, DictionarySpec)
    assert ct["vendor"][:] == ["Uber", "Lyft", "Uber", "Via"]
    ct.close()


def test_cli_decode_dictionaries_flag(tmp_path):
    from blosc2.cli.parquet_to_blosc2 import main
    from blosc2.schema import UTF8Spec, VLStringSpec

    path = tmp_path / "dict.parquet"
    out = tmp_path / "dict_decoded.b2d"
    at = pa.table(
        {"vendor": pa.array(["Uber", "Lyft", "Uber"], type=pa.dictionary(pa.int32(), pa.string()))}
    )
    pq.write_table(at, path)

    assert main(["--decode-dictionaries", str(path), str(out)]) == 0

    ct = CTable.open(str(out), mode="r")
    from blosc2._utf8_array import have_string_dtype

    # Decoded strings become utf8 columns on NumPy >= 2.0, vlstring on older NumPy.
    expected_spec = UTF8Spec if have_string_dtype() else VLStringSpec
    assert isinstance(ct._schema.columns_by_name["vendor"].spec, expected_spec)
    assert list(ct["vendor"][:]) == ["Uber", "Lyft", "Uber"]
    ct.close()


def test_cli_dict_export_roundtrip(tmp_path):
    from blosc2.cli.parquet_to_blosc2 import main

    path = tmp_path / "dict.parquet"
    out = tmp_path / "dict.b2d"
    exported = tmp_path / "dict_exported.parquet"

    at = pa.table(
        {
            "vendor": pa.array(["Uber", "Lyft", None, "Via"], type=pa.dictionary(pa.int32(), pa.string())),
            "score": pa.array([1, 2, 3, 4], type=pa.int32()),
        }
    )
    pq.write_table(at, path)

    assert main([str(path), str(out)]) == 0
    assert main(["--export", str(out), str(exported)]) == 0

    rt = pq.read_table(exported)
    assert rt.column("vendor").to_pylist() == ["Uber", "Lyft", None, "Via"]
    assert rt.column("score").to_pylist() == [1, 2, 3, 4]


def test_decode_reads_dictionary_once_not_per_row():
    """Decoding N rows must not index the dict store N times.

    Each ``dict_store[code]`` decompresses a whole msgpack batch, so a per-code
    decode makes reads and lexsort-based ``sort_by`` cost O(N) decompressions.
    """

    @dataclass
    class Row:
        c: str = blosc2.field(blosc2.dictionary())

    t = CTable(Row)
    t.extend({"c": [f"v{i % 50}" for i in range(2000)]}, validate=False)
    t._flush_varlen_columns()

    col = t._cols["c"]
    col._invalidate_cache()
    store = col._dict_store
    original = type(store).__getitem__
    calls = 0

    def counting_getitem(self, key):
        nonlocal calls
        calls += 1
        return original(self, key)

    type(store).__getitem__ = counting_getitem
    try:
        values = col[0:2000]
    finally:
        type(store).__getitem__ = original

    assert values == [f"v{i % 50}" for i in range(2000)]
    assert calls <= 1, f"decoded 2000 rows with {calls} dict-store reads"


if __name__ == "__main__":
    pytest.main(["-v", __file__])


def test_dictionary_column_comparisons_are_elementwise():
    """``column == value`` must not fall through to object identity.

    It used to return a plain ``False`` — silently wrong rather than an error.
    """

    @dataclass
    class Row:
        c: str = blosc2.field(blosc2.dictionary())

    t = CTable(Row)
    t.extend({"c": ["hello", "world", "hello"]}, validate=False)
    t._flush_varlen_columns()
    col = t._cols["c"]

    np.testing.assert_array_equal((col == "hello")[:3], [True, False, True])
    np.testing.assert_array_equal((col != "hello")[:3], [False, True, False])
    # A value absent from the dictionary matches nothing rather than raising.
    np.testing.assert_array_equal((col == "absent")[:3], [False, False, False])
    # Defining __eq__ must not have made the container unhashable.
    assert isinstance(hash(col), int)


def test_dictionary_ne_predicate_matches_live_rows():
    """``col != value`` must negate the value test, not the live-row mask.

    Negating afterwards turned every dead capacity slot True, which then failed
    with an IndexError when used to select rows.
    """

    @dataclass
    class Row:
        c: str = blosc2.field(blosc2.dictionary())

    values = ["a1", "b2", "c3"] * 13  # 39 live rows in a padded slot array
    t = CTable(Row)
    t.extend({"c": values}, validate=False)
    t._flush_varlen_columns()

    assert sorted(t[t["c"] != "a1"]["c"][:]) == sorted(v for v in values if v != "a1")
    # A value no row carries differs from every live row, but not from padded
    # capacity slots.
    assert len(t[t["c"] != "absent"]["c"][:]) == len(values)


def test_dictionary_index_answers_equality(tmp_path):
    """With a rank index, ``col == value`` is a sidecar lookup, not a codes scan."""

    @dataclass
    class Row:
        c: str = blosc2.field(blosc2.dictionary())

    values = ["pear", "apple", "cherry", "apple", "banana"]
    t = CTable(Row, urlpath=str(tmp_path / "indexed.b2t"), mode="w")
    t.extend({"c": values}, validate=False)
    t._flush_varlen_columns()
    t.create_index("c", kind="full")
    assert t["c"]._dictionary_index_mask("apple") is not None
    # A value absent from the dictionary still answers, matching nothing.
    assert not t["c"]._dictionary_index_mask("absent").any()
    assert sorted(t[t["c"] == "apple"]["c"][:]) == ["apple", "apple"]
    assert list(t[t["c"] == "absent"]["c"][:]) == []
    del t


def test_dictionary_index_spans_deleted_rows(tmp_path):
    """The rank index has to cover the physical extent, not the live row count.

    delete() tombstones in place and only decrements the live count, so live
    rows can sit past it.  An index sized by that count silently drops them
    from equality results.
    """

    @dataclass
    class Row:
        c: str = blosc2.field(blosc2.dictionary())

    values = ["pear", "apple", "cherry", "apple", "banana", "apple"]
    t = CTable(Row, urlpath=str(tmp_path / "t.b2t"), mode="w")
    t.extend({"c": values}, validate=False)
    t._flush_varlen_columns()
    t.delete(0)
    t.create_index("c", kind="full")

    assert t["c"]._dictionary_index_mask("apple") is not None
    # The trailing "apple" is live and must not be lost to the index.
    assert sorted(t[t["c"] == "apple"]["c"][:]) == ["apple"] * 3
    assert sorted(t[t["c"] != "apple"]["c"][:]) == ["banana", "cherry"]


def test_dict_rank_staleness_uses_value_epoch(tmp_path):
    """The staleness check must not re-hash the whole dictionary per query."""
    from blosc2.ctable_indexing import _dict_rank_hash

    @dataclass
    class Row:
        c: str = blosc2.field(blosc2.dictionary())

    t = CTable(Row, urlpath=str(tmp_path / "t.b2t"), mode="w")
    t.extend({"c": [f"v{i % 50}" for i in range(500)]}, validate=False)
    t._flush_varlen_columns()
    t.create_index("c", kind="full")
    meta = t._get_index_catalog()["c"]["full"]["dict_rank"]

    calls = 0
    import blosc2.ctable_indexing as ci

    def counting_hash(dictionary):
        nonlocal calls
        calls += 1
        return _dict_rank_hash(dictionary)

    ci._dict_rank_hash = counting_hash
    try:
        assert not t._dict_rank_index_stale("c", meta)
    finally:
        ci._dict_rank_hash = _dict_rank_hash
    assert calls == 0, "value epoch was unchanged, so no hash should have been needed"


def test_sort_by_keys_on_ranks_not_decoded_strings():
    """sort_by must not decode a dictionary column to sort it.

    Sorting by alphabetical rank is sorting by decoded value, so the key can
    stay int32 and skip both the decode and string
    comparisons.  Correctness alone would not notice the difference, so
    assert on the key dtype as well as the order.
    """

    @dataclass
    class Row:
        c: str = blosc2.field(blosc2.dictionary())
        x: int = blosc2.field(blosc2.int64())

    values = ["delta", "alpha", "Zeta", "beta", "alpha"]
    t = CTable(Row, new_data={"c": values, "x": list(range(len(values)))})

    live = np.arange(len(values))
    keys, descending = t._build_lex_keys(["c"], [True], live)
    assert descending == [False, False]
    assert keys[0].dtype == np.bool_
    assert keys[1].dtype == np.int32

    # Ranks must order exactly as Python orders the decoded strings.
    assert list(t.sort_by("c")["c"][:]) == sorted(values)
    assert list(t.sort_by("c", ascending=False)["c"][:]) == sorted(values, reverse=True)


def test_sort_by_dictionary_nulls_and_multiple_keys():
    """Nulls sort last in both directions, and rank keys compose with others."""

    @dataclass
    class Row:
        c: str = blosc2.field(blosc2.dictionary(nullable=True))
        x: int = blosc2.field(blosc2.int64())

    values = ["b", None, "a", None, "b"]
    t = CTable(Row, new_data={"c": values, "x": [0, 1, 2, 3, 4]})

    assert list(t.sort_by("c")["c"][:]) == ["a", "b", "b", None, None]
    assert list(t.sort_by("c", ascending=False)["c"][:]) == ["b", "b", "a", None, None]
    # Secondary key breaks the "b" tie; nulls still trail.
    assert list(t.sort_by(["c", "x"], [True, False])["x"][:]) == [2, 4, 0, 3, 1]


def test_sort_by_dictionary_view_and_small_copy_agree():
    """The filtered small-copy path builds its keys the same way sort_by does."""

    @dataclass
    class Row:
        c: str = blosc2.field(blosc2.dictionary(nullable=True))
        x: int = blosc2.field(blosc2.int64())

    values = ["b", None, "a", "c", "b", None, "a"]
    t = CTable(Row, new_data={"c": values, "x": list(range(len(values)))})
    filtered = t[t.x > 1]  # small enough to take _sorted_small_copy_from_live_positions
    assert list(filtered.sort_by("c")["c"][:]) == ["a", "a", "b", "c", None]
    assert list(filtered.sort_by("c", ascending=False)["c"][:]) == ["c", "b", "a", "a", None]
