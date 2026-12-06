import datetime as dt

import netCDF4
import numpy as np
import pyarrow as pa
import pytest

from netcdf_spark.options import parse_options
from netcdf_spark.partitions import NetCDFPartition
from netcdf_spark.reader import decode_cf_times, read_partition
from netcdf_spark.schema import infer_layout

UTC = dt.timezone.utc


def read_all(path, ranges=None, **options):
    opts = parse_options({"path": path, **options})
    with netCDF4.Dataset(path) as ds:
        layout = infer_layout(ds, opts)
        if ranges is None:
            ranges = tuple((0, len(ds.dimensions[d])) for d in layout.dimensions)
    batches = list(read_partition(NetCDFPartition(path, tuple(ranges)), layout, opts))
    if not batches:
        return None
    return pa.Table.from_batches(batches)


def test_reads_every_grid_point(air_file):
    table = read_all(air_file)
    assert table.num_rows == 4 * 3 * 4
    assert table.column_names == ["time", "lat", "lon", "air", "humidity"]
    rows = table.to_pylist()
    assert rows[0] == {
        "time": dt.datetime(2024, 1, 1, tzinfo=UTC),
        "lat": 10.0,
        "lon": 100.0,
        "air": 250.0,
        "humidity": pytest.approx(0.5),
    }
    # C order: lon varies fastest, then lat, then time.
    assert [r["lon"] for r in rows[:4]] == [100.0, 110.0, 120.0, 130.0]
    assert rows[4]["lat"] == 20.0
    assert rows[12]["time"] == dt.datetime(2024, 1, 1, 6, tzinfo=UTC)


def test_values_match_netcdf4(air_file):
    table = read_all(air_file)
    with netCDF4.Dataset(air_file) as ds:
        expected = ds.variables["air"][:].ravel()
    got = table.column("air").to_numpy(zero_copy_only=False)
    np.testing.assert_allclose(got[~expected.mask], expected.compressed())


def test_fill_value_becomes_null(air_file):
    table = read_all(air_file)
    air = table.column("air")
    assert air.null_count == 1
    # The synthetic file blanks (time=1, lat=2, lon=3) -> flat index 1*12 + 2*4 + 3.
    assert air[1 * 12 + 2 * 4 + 3].as_py() is None


def test_nan_becomes_null(make_nc):
    path = make_nc({"x": 3}, {"v": (("x",), np.array([1.0, np.nan, 3.0]))})
    table = read_all(path)
    assert table.column("v").to_pylist() == [1.0, None, 3.0]


def test_mask_and_scale_off(air_file):
    table = read_all(air_file, maskAndScale="false")
    assert table.schema.field("humidity").type == pa.int16()
    assert table.column("humidity")[0].as_py() == 50
    assert table.column("air").null_count == 0
    assert -9999.0 in table.column("air").to_pylist()


def test_decode_times_off(air_file):
    table = read_all(air_file, decodeTimes="false")
    assert table.schema.field("time").type == pa.float64()
    assert sorted(set(table.column("time").to_pylist())) == [0.0, 6.0, 12.0, 18.0]


def test_hyperslab(air_file):
    table = read_all(air_file, ranges=((1, 3), (2, 3), (0, 2)))
    assert table.num_rows == 2 * 1 * 2
    rows = table.to_pylist()
    assert {r["lat"] for r in rows} == {30.0}
    assert {r["lon"] for r in rows} == {100.0, 110.0}
    assert rows[0]["time"] == dt.datetime(2024, 1, 1, 6, tzinfo=UTC)
    assert rows[0]["air"] == pytest.approx(250 + 1 + 2 + 0.0)


def test_empty_partition_yields_nothing(air_file):
    assert read_all(air_file, ranges=((0, 0), (0, 3), (0, 4))) is None


def test_batch_size(air_file):
    opts = parse_options({"path": air_file, "batchSize": "10"})
    with netCDF4.Dataset(air_file) as ds:
        layout = infer_layout(ds, opts)
    batches = list(read_partition(NetCDFPartition(air_file, ((0, 4), (0, 3), (0, 4))), layout, opts))
    assert [b.num_rows for b in batches] == [10, 10, 10, 10, 8]


def test_index_dimensions(make_nc):
    path = make_nc({"x": 2, "y": 3}, {"v": (("x", "y"), np.arange(6, dtype="i4").reshape(2, 3))})
    table = read_all(path)
    assert table.to_pydict() == {
        "x": [0, 0, 0, 1, 1, 1],
        "y": [0, 1, 2, 0, 1, 2],
        "v": [0, 1, 2, 3, 4, 5],
    }


def test_string_variable(small_file):
    table = read_all(small_file, variables="station")
    assert table.to_pydict() == {"lat": [10.0, 20.0, 30.0], "station": ["north", "middle", "south"]}


def test_file_path_column(air_file):
    table = read_all(air_file, includeFilePath="true")
    assert set(table.column("_file").to_pylist()) == {air_file}


def test_time_valued_variable(make_nc):
    path = make_nc(
        {"x": 2},
        {"t": (("x",), np.array([0.0, 1.0]), {"units": "days since 2000-01-01", "calendar": "standard"})},
    )
    table = read_all(path)
    assert table.column("t").to_pylist() == [
        dt.datetime(2000, 1, 1, tzinfo=UTC),
        dt.datetime(2000, 1, 2, tzinfo=UTC),
    ]


def test_decode_cf_times_with_mask():
    class Var:
        units = "hours since 2024-01-01"
        calendar = "standard"

    values = np.ma.MaskedArray([0.0, 6.0, 12.0], mask=[False, True, False])
    result = decode_cf_times(values, Var())
    assert result.dtype == np.dtype("datetime64[us]")
    assert np.isnat(result[1])
    assert result[2] == np.datetime64("2024-01-01T12:00")


def test_real_ccsm_file(ccsm_file):
    table = read_all(ccsm_file, variables="tas")
    assert table.num_rows == 1 * 128 * 256
    tas = table.column("tas").to_numpy(zero_copy_only=False)
    # Surface air temperature in kelvin.
    assert 180 < np.nanmin(tas) < np.nanmax(tas) < 330
