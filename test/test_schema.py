import netCDF4
import numpy as np
import pytest
from pyspark.sql.types import DoubleType, FloatType, LongType, ShortType, StringType, TimestampType

from netcdf_spark.options import parse_options
from netcdf_spark.schema import SchemaError, check_compatible, default_variables, infer_layout


def layout_of(path, **options):
    opts = parse_options({"path": path, **options})
    with netCDF4.Dataset(path) as ds:
        return infer_layout(ds, opts)


def test_small_file_schema(small_file):
    layout = layout_of(small_file)
    assert layout.dimensions == ("time", "lat", "lon")
    assert layout.variables == ("air", "humidity")
    schema = layout.to_struct_type()
    assert [(f.name, f.dataType) for f in schema.fields] == [
        ("time", TimestampType()),
        ("lat", FloatType()),
        ("lon", FloatType()),
        ("air", FloatType()),
        ("humidity", FloatType()),  # int16 unpacked with a float32 scale_factor
    ]
    assert all(f.nullable for f in schema.fields)


def test_decode_times_off_keeps_numbers(small_file):
    layout = layout_of(small_file, decodeTimes="false")
    assert layout.columns[0].data_type == DoubleType()
    assert not layout.columns[0].is_time


def test_mask_and_scale_off_keeps_packed_type(small_file):
    layout = layout_of(small_file, maskAndScale="false")
    assert layout.columns[-1].name == "humidity"
    assert layout.columns[-1].data_type == ShortType()


def test_default_picks_largest_variables(ccsm_file):
    # ua(time, plev, lat, lon) has the most dimensions.
    layout = layout_of(ccsm_file)
    assert layout.variables == ("ua",)
    assert layout.dimensions == ("time", "plev", "lat", "lon")


def test_noleap_calendar_is_not_decoded(ccsm_file):
    layout = layout_of(ccsm_file, variables="tas,pr")
    time = layout.columns[0]
    assert time.name == "time"
    assert not time.is_time
    assert time.data_type == DoubleType()


def test_selected_variables(ccsm_file):
    layout = layout_of(ccsm_file, variables="pr,tas")
    assert layout.variables == ("pr", "tas")
    assert [c.name for c in layout.columns] == ["time", "lat", "lon", "pr", "tas"]


def test_variables_with_different_dimensions(ccsm_file):
    with pytest.raises(SchemaError, match="share dimensions"):
        layout_of(ccsm_file, variables="tas,ua")


def test_unknown_variable(small_file):
    with pytest.raises(SchemaError, match="not found: nope"):
        layout_of(small_file, variables="air,nope")


def test_string_variable(small_file):
    layout = layout_of(small_file, variables="station")
    assert [(c.name, c.data_type) for c in layout.columns] == [
        ("lat", FloatType()),
        ("station", StringType()),
    ]


def test_dimension_without_coordinate_uses_index(make_nc):
    path = make_nc({"x": 3, "y": 2}, {"v": (("x", "y"), np.zeros((3, 2), "f8"))})
    layout = layout_of(path)
    assert [(c.name, c.data_type, c.has_coordinate) for c in layout.dimension_columns] == [
        ("x", LongType(), False),
        ("y", LongType(), False),
    ]


def test_include_file_path_column(small_file):
    layout = layout_of(small_file, includeFilePath="true", filePathColumn="src")
    assert layout.columns[-1].name == "src"
    assert layout.columns[-1].kind == "file"


def test_duplicate_column_name(small_file):
    with pytest.raises(SchemaError, match="Duplicate column names: air"):
        layout_of(small_file, includeFilePath="true", filePathColumn="air")


def test_scalar_variable_rejected(make_nc):
    path = make_nc({"x": 2}, {"s": ((), np.float64(1.0)), "v": (("x",), np.ones(2))})
    with pytest.raises(SchemaError, match="scalar"):
        layout_of(path, variables="s")


def test_no_data_variables(make_nc):
    path = make_nc({"x": 2}, {"x": (("x",), np.arange(2.0))})
    with pytest.raises(SchemaError, match="no data variables"):
        layout_of(path)


def test_default_variables_tie_breaks_by_size(make_nc):
    path = make_nc(
        {"a": 2, "b": 5},
        {"small": (("a",), np.ones(2)), "big": (("b",), np.ones(5))},
    )
    with netCDF4.Dataset(path) as ds:
        assert default_variables(ds) == ("big",)


def test_check_compatible(small_file, ccsm_file):
    layout = layout_of(small_file)
    with netCDF4.Dataset(small_file) as ds:
        check_compatible(ds, layout)
    with netCDF4.Dataset(ccsm_file) as ds:
        with pytest.raises(SchemaError, match="'air' is missing"):
            check_compatible(ds, layout, ccsm_file)
