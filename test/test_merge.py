"""mergeVariables: variables stored one per file on a shared grid (ERA5 layout)."""

import os

import netCDF4
import numpy as np
import pytest
from pyspark.sql.types import FloatType, StructField, StructType

from netcdf_spark.datasource import NetCDFReader, _infer
from netcdf_spark.options import parse_options
from netcdf_spark.reader import read_partition
from netcdf_spark.schema import SchemaError


LAT = np.array([10.0, 0.0, -10.0], dtype="f4")
LON = np.array([0.0, 90.0, 180.0, 270.0], dtype="f4")


def write_day(path, day, variable, offset):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("time", 2)
        ds.createDimension("lat", LAT.size)
        ds.createDimension("lon", LON.size)
        t = ds.createVariable("time", "i4", ("time",))
        t.units = "hours since 2020-01-01 00:00:00"
        t.calendar = "gregorian"
        t[:] = [24 * day, 24 * day + 12]
        ds.createVariable("lat", "f4", ("lat",))[:] = LAT
        ds.createVariable("lon", "f4", ("lon",))[:] = LON
        var = ds.createVariable(variable, "f4", ("time", "lat", "lon"))
        var[:] = offset + day * 100 + np.arange(2 * LAT.size * LON.size, dtype="f4").reshape(2, LAT.size, LON.size)


@pytest.fixture
def era5_like(tmp_path):
    root = tmp_path / "era5"
    for day in range(3):
        write_day(str(root / "t2m" / f"day{day}.nc"), day, "t2m", 250.0)
        write_day(str(root / "tp" / f"day{day}.nc"), day, "tp", 0.0)
    return str(root)


def options(root, **extra):
    return parse_options({"path": f"{root}/*/*.nc", "mergeVariables": "true", **extra})


def rows(reader):
    tables = []
    for part in reader.partitions():
        tables.extend(b.to_pandas() for b in read_partition(part, reader.layout, reader.options))
    import pandas as pd

    return pd.concat(tables, ignore_index=True)


def test_inference_merges_variables(era5_like):
    layout = _infer(options(era5_like))
    assert layout.variables == ("t2m", "tp")
    assert layout.dimensions == ("time", "lat", "lon")


def test_one_partition_per_grid(era5_like):
    opts = options(era5_like)
    reader = NetCDFReader(opts, _infer(opts).to_struct_type())
    parts = reader.partitions()
    assert len(parts) == 3
    for part in parts:
        assert "/t2m/" in part.path
        assert "/tp/" in part.source_of("tp")


def test_merged_values(era5_like):
    opts = options(era5_like)
    reader = NetCDFReader(opts, _infer(opts).to_struct_type())
    df = rows(reader)
    assert len(df) == 3 * 2 * LAT.size * LON.size
    np.testing.assert_allclose(df["t2m"] - df["tp"], 250.0)


def test_pruned_schema_reads_one_variable(era5_like):
    opts = options(era5_like)
    reader = NetCDFReader(opts, StructType([StructField("tp", FloatType())]))
    parts = reader.partitions()
    assert all("/tp/" in p.path and p.sources == () for p in parts)
    assert list(rows(reader).columns) == ["tp"]


def test_missing_variable_on_a_grid(era5_like):
    os.remove(os.path.join(era5_like, "tp", "day1.nc"))
    opts = options(era5_like)
    reader = NetCDFReader(opts, _infer(opts).to_struct_type())
    with pytest.raises(SchemaError, match="has variable"):
        reader.partitions()


def test_duplicate_variable_on_a_grid(era5_like, tmp_path):
    write_day(os.path.join(era5_like, "t2m", "copy.nc"), 0, "t2m", 1.0)
    opts = options(era5_like)
    reader = NetCDFReader(opts, _infer(opts).to_struct_type())
    with pytest.raises(SchemaError, match="same grid"):
        reader.partitions()


@pytest.mark.e2e
def test_merged_read_with_spark(spark, era5_like):
    df = (
        spark.read.format("netcdf")
        .option("mergeVariables", "true")
        .load(f"{era5_like}/*/*.nc")
    )
    assert df.columns == ["time", "lat", "lon", "t2m", "tp"]
    assert df.count() == 72
    day1 = df.filter("time >= '2020-01-02' and time < '2020-01-03'")
    assert day1.count() == 24
    assert day1.selectExpr("min(t2m - tp)").first()[0] == pytest.approx(250.0)
