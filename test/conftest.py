"""Shared fixtures: example data paths, tiny NetCDF files and a local SparkSession."""

from __future__ import annotations

import os
import sys
import time

import netCDF4
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLE_DATA = os.path.join(ROOT, "example", "data")
SRC = os.path.join(ROOT, "src")

sys.path.insert(0, os.path.join(ROOT, "example"))
from generate_example_data import write_air_file  # noqa: E402


@pytest.fixture(scope="session")
def example_data() -> str:
    return EXAMPLE_DATA


@pytest.fixture(scope="session")
def small_file(example_data) -> str:
    return os.path.join(example_data, "air_temperature_small.nc")


@pytest.fixture(scope="session")
def ccsm_file(example_data) -> str:
    return os.path.join(example_data, "sresa1b_ncar_ccsm3-example.nc")


@pytest.fixture(scope="session")
def multi_dir(example_data) -> str:
    return os.path.join(example_data, "multi")


@pytest.fixture
def air_file(tmp_path) -> str:
    """A fresh copy of the synthetic air temperature file."""
    path = str(tmp_path / "air.nc")
    write_air_file(path)
    return path


@pytest.fixture
def make_nc(tmp_path):
    """Build a small NetCDF file from a dict of variables.

    ``make_nc(dims={"x": 3}, variables={"v": (("x",), np.array(...), {"units": ...})})``
    """
    counter = {"n": 0}

    def _make(dims, variables, fmt="NETCDF4"):
        counter["n"] += 1
        path = str(tmp_path / f"made_{counter['n']}.nc")
        with netCDF4.Dataset(path, "w", format=fmt) as ds:
            for name, size in dims.items():
                ds.createDimension(name, size)
            for name, spec in variables.items():
                var_dims, values, attrs = (list(spec) + [{}])[:3]
                values = np.asarray(values) if not isinstance(values, (list, tuple)) else values
                dtype = str if (isinstance(values, (list, tuple)) or values.dtype.kind in "OU") else values.dtype
                fill = attrs.pop("_FillValue", None)
                var = ds.createVariable(name, dtype, var_dims, fill_value=fill)
                for key, value in attrs.items():
                    setattr(var, key, value)
                if dtype is str:
                    for i, item in enumerate(values):
                        var[i] = item
                else:
                    var[...] = values
        return path

    return _make


@pytest.fixture(scope="session")
def spark():
    """A local SparkSession with the netcdf data source registered.

    PySpark turns timestamps into naive local datetimes on collect(), so the
    driver runs in UTC to make expected values independent of the machine.
    """
    os.environ["TZ"] = "UTC"
    time.tzset()
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [SRC, os.environ.get("PYTHONPATH")]))
    from pyspark.sql import SparkSession

    from netcdf_spark import NetCDFDataSource

    session = (
        SparkSession.builder.master("local[2]")
        .appName("netcdf-spark-tests")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.python.filterPushdown.enabled", "true")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    session.sparkContext.setLogLevel("ERROR")
    session.dataSource.register(NetCDFDataSource)
    yield session
    session.stop()
