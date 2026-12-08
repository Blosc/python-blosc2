import numpy as np
import pytest

import blosc2


def test_group_reduce_size_and_sum_integer_keys():
    keys = np.array([2, 1, 2, 1, 2], dtype=np.int16)
    values = np.array([10, 1, 30, 3, 50], dtype=np.int32)

    groups, sizes = blosc2.group_reduce(keys, op="size", sort=True)
    groups2, sums = blosc2.group_reduce(keys, values, op="sum", sort=True)

    assert groups.dtype == keys.dtype
    np.testing.assert_array_equal(groups, np.array([1, 2], dtype=np.int16))
    np.testing.assert_array_equal(sizes, np.array([2, 3]))
    np.testing.assert_array_equal(groups2, np.array([1, 2], dtype=np.int16))
    np.testing.assert_array_equal(sums, np.array([4, 90]))


def test_native_group_counts_read_independent_compressed_columns(monkeypatch, tmp_path):
    monkeypatch.setitem(blosc2.ucodecs_registry, 255, ("unrelated", None, None))
    monkeypatch.setitem(blosc2.ufilters_registry, 255, (None, None))
    monkeypatch.setattr("blosc2.groupby._MAX_RESIDENT_GROUP_BYTES", 0)
    if not getattr(blosc2.blosc2_ext, "_group_counts_available", lambda: False)():
        pytest.skip("Requires the C grouped-count executor")
    keys = blosc2.asarray(
        np.resize(np.array([65535, 3, 65535, 7, 3], dtype=np.uint16), 5000),
        chunks=(71,),
        urlpath=tmp_path / "keys.b2nd",
    )
    values = blosc2.asarray(np.resize([4.0, np.nan, np.nan, 5.0, np.nan], 5000), chunks=(59,))

    def forbidden(*args, **kwargs):
        pytest.fail("Grouped count materialized its input")

    monkeypatch.setattr(blosc2.NDArray, "__array__", forbidden, raising=False)
    for op, expected in (("size", [2000, 1000, 2000]), ("count", [0, 1000, 1000])):
        groups, counts = blosc2.group_reduce(keys, values, op=op)
        assert groups.dtype == np.dtype("uint16")
        assert counts.dtype == np.dtype("int64")
        np.testing.assert_array_equal(groups, [3, 7, 65535])
        np.testing.assert_array_equal(counts, expected)


def test_small_resident_group_count_uses_resident_path(monkeypatch):
    keys = blosc2.asarray(np.array([2, 1, 2], dtype=np.uint16))

    def forbidden(*args, **kwargs):
        pytest.fail("Small grouped count entered the bounded native path")

    monkeypatch.setattr(blosc2.blosc2_ext, "_group_counts", forbidden)
    groups, counts = blosc2.group_reduce(keys)
    np.testing.assert_array_equal(groups, [1, 2])
    np.testing.assert_array_equal(counts, [1, 2])


def test_native_group_sum_mean_reads_independent_columns(monkeypatch, tmp_path):
    monkeypatch.setitem(blosc2.ucodecs_registry, 255, ("unrelated", None, None))
    monkeypatch.setitem(blosc2.ufilters_registry, 255, (None, None))
    if not getattr(blosc2.blosc2_ext, "_group_sum_mean_available", lambda: False)():
        pytest.skip("Requires native grouped sums and means")
    keys = blosc2.asarray(
        np.resize(np.array([255, 3, 255, 7, 3], dtype=np.uint8), 100000),
        chunks=(4097,),
        urlpath=tmp_path / "keys.b2nd",
    )
    values = blosc2.asarray(np.resize([4.0, np.nan, np.nan, 5.0, np.nan], 100000), chunks=(8191,))

    def forbidden(*args, **kwargs):
        pytest.fail("Grouped sum/mean materialized an input")

    monkeypatch.setattr(blosc2.NDArray, "__array__", forbidden, raising=False)
    for op, expected in (("sum", [np.nan, 100000.0, 80000.0]), ("mean", [np.nan, 5.0, 4.0])):
        groups, result = blosc2.group_reduce(keys, values, op=op)
        np.testing.assert_array_equal(groups, np.array([3, 7, 255], dtype=np.uint8))
        assert result.dtype == np.dtype("float64")
        np.testing.assert_array_equal(result, expected)


def test_unsorted_group_sum_retains_compatibility_path(monkeypatch, tmp_path):
    keys = blosc2.asarray(np.array([2, 1, 2], dtype=np.uint16), urlpath=tmp_path / "keys.b2nd")
    values = blosc2.asarray(np.array([1.0, 2.0, 3.0]))

    def forbidden(*args, **kwargs):
        pytest.fail("Unsorted grouped sum entered the sorted native route")

    monkeypatch.setattr(blosc2.blosc2_ext, "_group_sum_mean", forbidden)
    groups, result = blosc2.group_reduce(keys, values, op="sum", sort=False)
    np.testing.assert_array_equal(groups, [1, 2])
    np.testing.assert_array_equal(result, [2.0, 4.0])


def test_int_keys_float_aggs_with_nan_values():
    keys = np.array([0, 1, 0, 1, 2], dtype=np.uint16)
    values = np.array([1.0, np.nan, 3.0, np.nan, 10.0])

    groups, counts = blosc2.group_reduce(keys, values, op="count", sort=True)
    _, means = blosc2.group_reduce(keys, values, op="mean", sort=True)
    _, mins = blosc2.group_reduce(keys, values, op="min", sort=True)
    _, maxs = blosc2.group_reduce(keys, values, op="max", sort=True)

    np.testing.assert_array_equal(groups, np.array([0, 1, 2], dtype=np.uint16))
    np.testing.assert_array_equal(counts, np.array([2, 0, 1]))
    assert means[0] == 2.0
    assert np.isnan(means[1])
    assert means[2] == 10.0
    assert mins[0] == 1.0
    assert np.isnan(mins[1])
    assert mins[2] == 10.0
    assert maxs[0] == 3.0
    assert np.isnan(maxs[1])
    assert maxs[2] == 10.0


def test_float_keys_and_nan_key_group():
    keys = np.array([0.5, np.nan, 0.5, -0.0, 0.0, np.nan])
    values = np.array([1.0, 2.0, 3.0, 10.0, 20.0, 5.0])

    groups, sums = blosc2.group_reduce(keys, values, op="sum", sort=True, dropna=False)

    assert groups[0] == 0.0
    assert sums[0] == 30.0
    assert groups[1] == 0.5
    assert sums[1] == 4.0
    assert np.isnan(groups[2])
    assert sums[2] == 7.0


def test_object_keys_sort_none_first_nan_last():
    keys = np.array([np.nan, None, "b", "a", np.nan, None], dtype=object)

    groups, sizes = blosc2.group_reduce(keys, op="size", sort=True, dropna=False)

    assert groups[:3].tolist() == [None, "a", "b"]
    assert np.isnan(groups[3])
    np.testing.assert_array_equal(sizes, np.array([2, 1, 1, 2]))


def test_group_reduce_dropna_default_skips_nan_keys():
    keys = np.array([1.0, np.nan, 1.0])
    values = np.array([2.0, 10.0, 3.0])

    groups, sums = blosc2.group_reduce(keys, values, op="sum", sort=True)

    np.testing.assert_array_equal(groups, np.array([1.0]))
    np.testing.assert_array_equal(sums, np.array([5.0]))


def test_group_reduce_rejects_bad_inputs():
    with pytest.raises(ValueError):
        blosc2.group_reduce(np.ones((2, 2)), op="size")
    with pytest.raises(ValueError):
        blosc2.group_reduce(np.arange(3), op="sum")
    with pytest.raises(ValueError):
        blosc2.group_reduce(np.arange(3), np.arange(2), op="sum")
    with pytest.raises(ValueError):
        blosc2.group_reduce(np.arange(3), op="bad")
