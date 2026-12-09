import datetime as dt

import netCDF4
import numpy as np
import pytest
from pyspark.sql.datasource import (
    EqualTo,
    GreaterThan,
    GreaterThanOrEqual,
    In,
    IsNotNull,
    LessThan,
    LessThanOrEqual,
    StringStartsWith,
)

from netcdf_spark.datasource import NetCDFReader
from netcdf_spark.filters import dimension_range, supported_filters
from netcdf_spark.options import parse_options
from netcdf_spark.schema import Column, infer_layout
from pyspark.sql.types import DoubleType, IntegerType, StructField, StructType, TimestampType

UTC = dt.timezone.utc
LAT = Column("lat", "dimension", "lat", DoubleType(), has_coordinate=True)
TIME = Column("time", "dimension", "time", TimestampType(), has_coordinate=True, is_time=True)


def test_no_filters_keeps_everything():
    assert dimension_range(np.array([1.0, 2.0, 3.0]), LAT, []) == (0, 3)


def test_range_filters():
    coords = np.array([10.0, 20.0, 30.0, 40.0])
    assert dimension_range(coords, LAT, [GreaterThan(("lat",), 15.0)]) == (1, 4)
    assert dimension_range(coords, LAT, [GreaterThanOrEqual(("lat",), 20.0), LessThan(("lat",), 40.0)]) == (1, 3)
    assert dimension_range(coords, LAT, [LessThanOrEqual(("lat",), 10.0)]) == (0, 1)
    assert dimension_range(coords, LAT, [EqualTo(("lat",), 30.0)]) == (2, 3)


def test_in_filter_returns_bounding_range():
    coords = np.array([10.0, 20.0, 30.0, 40.0])
    assert dimension_range(coords, LAT, [In(("lat",), (10.0, 30.0))]) == (0, 3)


def test_descending_coordinates():
    coords = np.array([90.0, 45.0, 0.0, -45.0, -90.0])
    assert dimension_range(coords, LAT, [GreaterThan(("lat",), 0.0)]) == (0, 2)


def test_no_match():
    coords = np.array([10.0, 20.0])
    assert dimension_range(coords, LAT, [GreaterThan(("lat",), 100.0)]) == (0, 0)


def test_masked_coordinates_never_match():
    coords = np.ma.MaskedArray([10.0, 20.0, 30.0], mask=[False, False, True])
    assert dimension_range(coords, LAT, [GreaterThan(("lat",), 15.0)]) == (1, 2)


def test_filters_on_other_columns_are_ignored():
    coords = np.array([10.0, 20.0])
    assert dimension_range(coords, LAT, [GreaterThan(("lon",), 100.0)]) == (0, 2)


def test_time_filters_with_timezone():
    coords = np.array(["2024-01-01T00", "2024-01-01T06", "2024-01-01T12"], dtype="datetime64[us]")
    # 03:00 in UTC-5 is 08:00 UTC.
    est = dt.timezone(dt.timedelta(hours=-5))
    f = GreaterThan(("time",), dt.datetime(2024, 1, 1, 3, tzinfo=est))
    assert dimension_range(coords, TIME, [f]) == (2, 3)
    f = LessThanOrEqual(("time",), dt.datetime(2024, 1, 1, 6, tzinfo=UTC))
    assert dimension_range(coords, TIME, [f]) == (0, 2)


def _layout(path):
    with netCDF4.Dataset(path) as ds:
        return infer_layout(ds, parse_options({"path": path}))


def test_supported_filters(small_file):
    layout = _layout(small_file)
    keep = [
        GreaterThan(("lat",), 10.0),
        In(("lon",), (100.0, 110.0)),
        EqualTo(("time",), dt.datetime(2024, 1, 1, tzinfo=UTC)),
    ]
    drop = [
        GreaterThan(("air",), 250.0),  # not a dimension
        IsNotNull(("lat",)),  # not a comparison
        StringStartsWith(("lat",), "1"),
        EqualTo(("lat",), "ten"),  # not a number
        EqualTo(("lat",), None),
        EqualTo(("lat",), True),
        GreaterThan(("time",), 5.0),  # number compared with a timestamp column
    ]
    assert supported_filters(keep + drop, layout) == keep


def _reader(path, **options):
    opts = parse_options({"path": path, **options})
    with netCDF4.Dataset(path) as ds:
        schema = infer_layout(ds, opts).to_struct_type()
    return NetCDFReader(opts, schema)


def test_reader_returns_all_filters_for_spark_to_recheck(small_file):
    reader = _reader(small_file)
    filters = [GreaterThan(("lat",), 10.0), GreaterThan(("air",), 0.0)]
    remaining = list(reader.pushFilters(filters))
    assert all(a is b for a, b in zip(remaining, filters))
    assert reader.pushed_filters == [filters[0]]


def test_reader_partitions_are_pruned(small_file):
    reader = _reader(small_file)
    reader.pushFilters(
        [
            GreaterThanOrEqual(("lat",), 20.0),
            EqualTo(("lon",), 110.0),
            GreaterThan(("time",), dt.datetime(2024, 1, 1, 3, tzinfo=UTC)),
        ]
    )
    (part,) = reader.partitions()
    assert part.ranges == ((1, 4), (1, 3), (1, 2))


def test_reader_empty_selection_has_one_empty_partition(small_file):
    reader = _reader(small_file)
    reader.pushFilters([GreaterThan(("lat",), 1000.0)])
    (part,) = reader.partitions()
    assert part.num_rows == 0


def test_reader_rejects_unknown_schema_column(small_file):
    opts = parse_options({"path": small_file})
    with pytest.raises(ValueError, match="Column 'a' is not in the file"):
        NetCDFReader(opts, StructType([StructField("a", IntegerType())]))
