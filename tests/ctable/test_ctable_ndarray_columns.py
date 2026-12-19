from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

import blosc2


@dataclass
class Row:
    id: int = blosc2.field(blosc2.int32())
    embedding: object = blosc2.field(blosc2.ndarray((3,), dtype=blosc2.float32()))
    image: object = blosc2.field(blosc2.ndarray((2, 2, 3), dtype=blosc2.float32()))


DATA = [
    (1, np.array([1, 2, 3], dtype=np.float32), np.ones((2, 2, 3), dtype=np.float32)),
    (2, np.array([4, 5, 6], dtype=np.float32), np.full((2, 2, 3), 2, dtype=np.float32)),
]


def table():
    return blosc2.CTable(Row, new_data=DATA)


def test_ndarray_column_metadata_and_tuple_indexing():
    t = table()

    assert t.embedding.shape == (2, 3)
    assert t.embedding.item_shape == (3,)
    assert t.embedding.ndim == 2
    assert t.embedding.item_ndim == 1
    assert t.embedding.size == 6
    assert t.embedding.item_size == 3

    np.testing.assert_array_equal(t.embedding[:, 0], np.array([1, 4], dtype=np.float32))
    np.testing.assert_array_equal(t.embedding[1, :2], np.array([4, 5], dtype=np.float32))
    np.testing.assert_array_equal(t.image[:, :, :, 0], np.stack([np.ones((2, 2)), np.full((2, 2), 2)]))


def test_ndarray_col_comparison_scalar_guards():
    t = table()

    with pytest.raises(TypeError, match="Cannot compare ndarray column 'embedding' directly"):
        _ = t.embedding > 0
    with pytest.raises(TypeError, match="String expressions only support scalar columns"):
        t.where("embedding > 0")
    with pytest.raises(TypeError, match="Cannot sort by ndarray column 'embedding'"):
        t.sort_by("embedding")
    with pytest.raises(TypeError, match="Cannot group by ndarray column 'embedding'"):
        t.group_by("embedding")
    with pytest.raises(ValueError, match="Cannot create an index on ndarray column 'embedding'"):
        t.create_index("embedding")


def test_ndarray_col_axis_reductions_and_where():
    t = table()

    assert t.embedding.sum() == np.float32(21)
    np.testing.assert_array_equal(t.embedding.sum(axis=0), np.array([5, 7, 9], dtype=np.float32))
    np.testing.assert_array_equal(t.embedding.sum(axis=1), np.array([6, 15], dtype=np.float32))
    np.testing.assert_allclose(t.embedding.norm(axis=1), np.linalg.norm(t.embedding[:], axis=1))
    np.testing.assert_array_equal(t.embedding.argmax(axis=1), np.array([2, 2]))
    np.testing.assert_array_equal(t.embedding.argmin(axis=1), np.array([0, 0]))
    assert t.embedding.argmax() == 5
    assert t.embedding.argmin() == 0

    filtered = t.where(t.embedding[:, 0] > 1)
    np.testing.assert_array_equal(filtered.id[:], np.array([2], dtype=np.int32))


@pytest.mark.parametrize("storage", ["mask", "sentinel"])
def test_ordered_column_reductions_bind_physical_rows(monkeypatch, storage):
    @dataclass
    class Vectors:
        key: int = blosc2.field(blosc2.int32())
        v: object = blosc2.field(blosc2.ndarray((2,), dtype=np.float32, nullable=True, null_storage=storage))

    values = [(0, [3, 4]), (1, [1, 0]), (2, None), (3, [0, 8]), (4, [1, 2])]
    table = blosc2.CTable(Vectors, new_data=values, expected_size=12)
    table.delete([1])
    col = table.sort_by("key", ascending=False, view=True).v
    raw = col._raw_col
    getitem = blosc2.NDArray.__getitem__

    def no_gather(source, item):
        assert source is not raw
        return getitem(source, item)

    monkeypatch.setattr(blosc2.NDArray, "__getitem__", no_gather)
    assert col.is_null().tolist() == [False, False, True, False]
    assert col.null_count() == 1
    np.testing.assert_array_equal(col.sum(axis=1), [3, 8, 7])
    np.testing.assert_array_equal(col.sum(axis=1, where="key != 4"), [8, 7])
    np.testing.assert_array_equal(col.argmax(axis=0), [2, 1])
    np.testing.assert_allclose(col.norm(axis=-1), [np.sqrt(5), 8, 5])
    assert col.norm(ord=1) == 14
    assert col.sum(where=np.array([True, False, True, False])) == 3


def test_boolean_array_column_reductions():
    @dataclass
    class Flags:
        flags: object = blosc2.field(blosc2.ndarray((2,), dtype=np.bool_))

    table = blosc2.CTable(Flags, new_data=[([False, True],), ([True, True],)])
    assert table.flags.any()
    assert not table.flags.all()
    table.delete([0])
    assert table.flags.all()
    table.delete([0])
    assert not table.flags.any()
    assert table.flags.all()


def test_row_views_read_selected_storage(monkeypatch):
    t = table()
    t.append((3, np.arange(3, dtype="f4"), np.arange(12, dtype="f4").reshape(2, 2, 3)))
    t.delete([0])
    data = t.image[:]
    view = t.image.row_transformer[::-1, 0, None, :]

    def no_materialization(self, key):
        pytest.fail("A row reduction read the full logical column")

    monkeypatch.setattr(type(t.image), "__getitem__", no_materialization)
    expected = data[:, ::-1, 0, None, :]
    np.testing.assert_array_equal(view.sum(axis=-1).evaluate_existing(t), expected.sum(axis=-1))
    flat = expected.reshape(len(data), -1)
    np.testing.assert_array_equal(view.argmax().evaluate_existing(t), flat.argmax(axis=1))
    np.testing.assert_allclose(view.norm().evaluate_existing(t), np.linalg.norm(flat, axis=1))
    assert "min(norm(axis=1))" in t.image.summary()
    assert t.id.sum(axis=-1) == 5


def test_generated_col_transformer_lifecycle():
    """Append, refresh, and a vector-returning transformer, in one lifecycle."""
    t = table()

    t.add_generated_column(
        "embedding_norm",
        values=t.embedding.row_transformer.norm(axis=0),
        dtype=blosc2.float64(),
        create_index=True,
    )
    np.testing.assert_allclose(t.embedding_norm[:], np.linalg.norm(t.embedding[:], axis=1))

    t.append((3, np.array([0, 3, 4], dtype=np.float32), np.zeros((2, 2, 3), dtype=np.float32)))
    np.testing.assert_allclose(t.embedding_norm[:], np.linalg.norm(t.embedding[:], axis=1))

    t.embedding[0] = np.array([0, 0, 0], dtype=np.float32)
    assert t._materialized_cols["embedding_norm"]["stale"] is True
    t.refresh_generated_column("embedding_norm")
    np.testing.assert_allclose(t.embedding_norm[:], np.linalg.norm(t.embedding[:], axis=1))

    t.add_generated_column(
        "embedding_argmax",
        values=t.embedding.row_transformer.argmax(),
        dtype=blosc2.int64(),
    )
    np.testing.assert_array_equal(t.embedding_argmax[:], np.argmax(t.embedding[:], axis=1))

    t.add_generated_column(
        "image_mean_rgb",
        values=t.image.row_transformer.mean(axis=(0, 1)),
        dtype=blosc2.ndarray((3,), dtype=blosc2.float32()),
    )
    np.testing.assert_allclose(t.image_mean_rgb[:], t.image[:].mean(axis=(1, 2)))


def test_stale_generated_col_read_stale_hatch():
    t = table()
    t.add_generated_column(
        "embedding_sum",
        values=t.embedding.row_transformer.sum(axis=0),
        dtype=blosc2.float64(),
    )
    t.add_generated_column(
        "score",
        values="embedding_sum + sin(id)",
        dtype=blosc2.float64(),
    )

    old_sum = t.embedding_sum[:].copy()
    t.embedding[0] = np.array([10, 20, 30], dtype=np.float32)

    assert t._materialized_cols["embedding_sum"]["stale"] is True
    assert t._materialized_cols["score"]["stale"] is True
    with pytest.raises(ValueError, match="read_stale"):
        _ = t.embedding_sum[:]
    with pytest.raises(ValueError, match="read_stale"):
        _ = t.score.sum()
    np.testing.assert_array_equal(t.embedding_sum.read_stale(), old_sum)

    t.refresh_generated_columns(source="embedding")
    np.testing.assert_allclose(t.embedding_sum[:], t.embedding[:].sum(axis=1))
    np.testing.assert_allclose(t.score[:], t.embedding_sum[:] + np.sin(t.id[:]))


@dataclass
class NullableNDArrayRow:
    id: int = blosc2.field(blosc2.int32())
    embedding: object = blosc2.field(
        blosc2.ndarray((3,), dtype=blosc2.float32(), nullable=True, null_storage="sentinel")
    )
    codes: object = blosc2.field(
        blosc2.ndarray((2,), dtype=blosc2.int16(), nullable=True, null_storage="sentinel")
    )


def test_nullable_ndarray_cols_write_and_reduce():
    t = blosc2.CTable(NullableNDArrayRow)

    t.append((1, np.array([1, 2, 3], dtype=np.float32), [4, 5]))
    t.append((2, None, None))
    t.extend(
        {
            "id": [3, 4],
            "embedding": [np.array([4, 5, 6], dtype=np.float32), None],
            "codes": [[6, 7], None],
        }
    )

    assert t.embedding.null_count() == 2
    np.testing.assert_array_equal(t.embedding.is_null(), np.array([False, True, False, True]))
    assert np.isnan(t.embedding[1]).all()
    np.testing.assert_array_equal(t.codes[1], np.full((2,), np.iinfo(np.int16).min, dtype=np.int16))
    np.testing.assert_array_equal(t.codes.is_null(), np.array([False, True, False, True]))

    np.testing.assert_allclose(t.embedding.sum(axis=0), np.array([5, 7, 9], dtype=np.float32))

    t.embedding[0] = None
    assert t.embedding.null_count() == 3


@pytest.mark.parametrize("null_value", [-999, np.int16(123)])
def test_nullable_ndarray_explicit_null_value(null_value):
    spec = blosc2.ndarray((2,), dtype=blosc2.int16(), null_value=null_value)

    @dataclass
    class RowWithExplicitNull:
        x: object = blosc2.field(spec)

    t = blosc2.CTable(RowWithExplicitNull, new_data=[(None,), ([1, 2],)])
    np.testing.assert_array_equal(t.x[0], np.full((2,), null_value, dtype=np.int16))
    np.testing.assert_array_equal(t.x.is_null(), np.array([True, False]))


def test_nullable_bool_ndarray_uses_uint8_sentinel():
    @dataclass
    class BoolRows:
        flags: object = blosc2.field(
            blosc2.ndarray((2,), dtype=np.bool_, nullable=True, null_storage="sentinel")
        )

    t = blosc2.CTable(BoolRows, new_data=[(None,), ([True, False],)])
    assert t.flags.dtype == np.dtype(np.uint8)
    np.testing.assert_array_equal(t.flags[0], np.full((2,), 255, dtype=np.uint8))
    np.testing.assert_array_equal(t.flags.is_null(), np.array([True, False]))


def test_nullable_ndarray_numpy_nan_null_value():
    @dataclass
    class FloatRows:
        x: object = blosc2.field(blosc2.ndarray((2,), dtype=np.float32, null_value=np.float32(np.nan)))

    t = blosc2.CTable(FloatRows, new_data=[(None,), ([1.0, 2.0],)])

    np.testing.assert_array_equal(t.x.is_null(), np.array([True, False]))
    assert t.x.null_count() == 1


def test_mask_nulls_ndarray_numpy_nan_null_value():
    from blosc2.schema_compiler import compile_schema
    from blosc2.schema_validation import _mask_nulls

    @dataclass
    class FloatRows:
        x: object = blosc2.field(blosc2.ndarray((2,), dtype=np.float32, null_value=np.float32(np.nan)))

    row = {"x": np.full((2,), np.nan, dtype=np.float32)}
    masked, nulled = _mask_nulls(compile_schema(FloatRows), row)

    assert masked["x"] is None
    np.testing.assert_array_equal(nulled["x"], row["x"])


def test_nullable_ndarray_arrow_roundtrip():
    pytest.importorskip("pyarrow")
    t = blosc2.CTable(NullableNDArrayRow)
    t.extend({"id": [1, 2], "embedding": [None, [1, 2, 3]], "codes": [[1, 2], None]})

    arrow = t.to_arrow()
    assert arrow.column("embedding").null_count == 1

    rt = blosc2.CTable.from_arrow(arrow.schema, arrow.to_batches())
    assert rt.embedding.null_count() == 1
    assert rt.codes.null_count() == 1
    np.testing.assert_array_equal(rt.embedding.is_null(), t.embedding.is_null())
    np.testing.assert_array_equal(rt.codes.is_null(), t.codes.is_null())


def test_ndarray_col_setitem_b2_no_holes():
    """col[:] = blosc2.NDArray fast path works for fixed-shape ndarray columns."""
    n = 50

    @dataclass
    class R:
        id: int = blosc2.field(blosc2.int32())
        emb: object = blosc2.field(blosc2.ndarray((4,), dtype=blosc2.float32()))

    t = blosc2.CTable(R, new_data=[(i, np.zeros(4, dtype=np.float32)) for i in range(n)])

    # Build a (n, 4) blosc2.NDArray with small chunks to force multiple iterations.
    data = np.arange(n * 4, dtype=np.float32).reshape(n, 4)
    arr = blosc2.asarray(data, chunks=(8, 4))

    t["emb"] = arr

    result = np.stack(t["emb"][:])
    np.testing.assert_array_equal(result, data)
