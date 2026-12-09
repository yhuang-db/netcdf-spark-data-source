"""Schema pruning: reading only the columns of a user-specified schema."""

import netCDF4
import numpy as np
import pytest
from pyspark.sql.types import FloatType, StructField, StructType, TimestampType

from netcdf_spark.datasource import NetCDFReader, NetCDFScanReader
from netcdf_spark.options import parse_options
from netcdf_spark.reader import read_partition
from netcdf_spark.schema import SchemaError, infer_layout, prune_layout


def schema(*fields):
    return StructType([StructField(name, dtype) for name, dtype in fields])


def pruned(path, struct, **options):
    opts = parse_options({"path": path, **options})
    with netCDF4.Dataset(path) as ds:
        return prune_layout(ds, opts, struct)


def test_prune_keeps_requested_columns_in_schema_order(small_file):
    layout = pruned(small_file, schema(("air", FloatType()), ("lat", FloatType())))
    assert layout.output_names == ("air", "lat")
    assert layout.variables == ("air",)
    # All dimensions are still known, so slicing and filters keep working.
    assert layout.dimensions == ("time", "lat", "lon")
    assert [c.name for c in layout.dimension_columns] == ["time", "lat", "lon"]


def test_prune_selects_variables_named_in_schema(small_file):
    layout = pruned(small_file, schema(("humidity", FloatType())))
    assert layout.variables == ("humidity",)
    assert layout.output_names == ("humidity",)


def test_prune_with_variables_option(small_file):
    layout = pruned(small_file, schema(("time", TimestampType())), variables="air,humidity")
    assert layout.variables == ()
    assert layout.output_names == ("time",)


def test_prune_unknown_column(small_file):
    with pytest.raises(SchemaError, match="Column 'nope' is not in the file"):
        pruned(small_file, schema(("nope", FloatType())))


def test_prune_wrong_type(small_file):
    with pytest.raises(SchemaError, match="has type float in the file"):
        pruned(small_file, schema(("air", TimestampType())))


def test_full_schema_is_not_pruned(small_file):
    opts = parse_options({"path": small_file})
    with netCDF4.Dataset(small_file) as ds:
        full = infer_layout(ds, opts)
    reader = NetCDFReader(opts, full.to_struct_type())
    assert reader.layout == full


def test_read_pruned_partition(small_file):
    opts = parse_options({"path": small_file})
    reader = NetCDFReader(opts, schema(("humidity", FloatType()), ("lon", FloatType())))
    (part,) = reader.partitions()
    batches = list(read_partition(part, reader.layout, opts))
    table = batches[0].to_pandas() if len(batches) == 1 else None
    assert list(table.columns) == ["humidity", "lon"]
    with netCDF4.Dataset(small_file) as ds:
        lon = ds.variables["lon"][:]
        shape = ds.variables["humidity"].shape
    assert len(table) == int(np.prod(shape))
    np.testing.assert_allclose(table["lon"].to_numpy(), np.tile(lon, shape[0] * shape[1]))


def test_scan_reader_without_pushdown(small_file):
    opts = parse_options({"path": small_file, "filterPushdown": "false"})
    assert not opts.filter_pushdown
    reader = NetCDFScanReader(opts, schema(("air", FloatType())))
    assert "pushFilters" not in NetCDFScanReader.__dict__
    assert "pushFilters" in NetCDFReader.__dict__
    assert reader.layout.output_names == ("air",)
