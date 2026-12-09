"""End-to-end tests: read NetCDF files through a local SparkSession."""

import datetime as dt
import os

import netCDF4
import numpy as np
import pytest
from pyspark.sql import functions as F
from pyspark.sql.types import FloatType, TimestampType

pytestmark = pytest.mark.e2e


def read(spark, path, **options):
    reader = spark.read.format("netcdf")
    for key, value in options.items():
        reader = reader.option(key, value)
    return reader.load(path)


def test_schema_and_count(spark, small_file):
    df = read(spark, small_file)
    assert [(f.name, f.dataType) for f in df.schema.fields] == [
        ("time", TimestampType()),
        ("lat", FloatType()),
        ("lon", FloatType()),
        ("air", FloatType()),
        ("humidity", FloatType()),
    ]
    assert df.count() == 48


def test_values_match_netcdf4(spark, small_file):
    rows = read(spark, small_file).orderBy("time", "lat", "lon").collect()
    with netCDF4.Dataset(small_file) as ds:
        air = ds.variables["air"][:].ravel()
    for row, expected in zip(rows, air):
        if np.ma.is_masked(expected):
            assert row.air is None
        else:
            assert row.air == pytest.approx(float(expected))
    assert rows[0].time == dt.datetime(2024, 1, 1)
    assert rows[-1].time == dt.datetime(2024, 1, 1, 18)


def test_missing_value_is_null(spark, small_file):
    df = read(spark, small_file)
    nulls = df.filter(F.col("air").isNull()).collect()
    assert len(nulls) == 1
    assert (nulls[0].time, nulls[0].lat, nulls[0].lon) == (dt.datetime(2024, 1, 1, 6), 30.0, 130.0)


def test_sql_aggregation(spark, small_file):
    read(spark, small_file).createOrReplaceTempView("air_small")
    result = spark.sql(
        "SELECT lat, ROUND(AVG(humidity), 3) AS h, COUNT(air) AS n FROM air_small GROUP BY lat ORDER BY lat"
    ).collect()
    assert [(r.lat, r.h, r.n) for r in result] == [(10.0, 0.515, 16), (20.0, 0.515, 16), (30.0, 0.515, 15)]


def test_filter_pushdown_results(spark, small_file):
    df = read(spark, small_file)
    filtered = df.filter(
        (F.col("lat") >= 20)
        & F.col("lon").isin(110.0, 120.0)
        & (F.col("time") > F.lit(dt.datetime(2024, 1, 1, 3)))
    )
    rows = filtered.collect()
    assert len(rows) == 3 * 2 * 2
    assert {r.lat for r in rows} == {20.0, 30.0}
    assert {r.lon for r in rows} == {110.0, 120.0}
    assert min(r.time for r in rows) == dt.datetime(2024, 1, 1, 6)


def test_filter_matching_nothing(spark, small_file):
    assert read(spark, small_file).filter(F.col("lat") > 1000).count() == 0


def test_chunked_partitions(spark, small_file):
    df = read(spark, small_file, chunkSize="1")
    assert df.rdd.getNumPartitions() == 4
    assert df.count() == 48
    assert df.select("time").distinct().count() == 4


def test_directory_of_files(spark, multi_dir):
    df = read(spark, multi_dir, includeFilePath="true")
    assert df.count() == 48
    counts = {os.path.basename(r["_file"]): r["count"] for r in df.groupBy("_file").count().collect()}
    assert counts == {"air_part_1.nc": 24, "air_part_2.nc": 24}
    times = sorted(r.time for r in df.select("time").distinct().collect())
    assert times == [dt.datetime(2024, 1, 1, h) for h in (0, 6, 12, 18)]


def test_multi_file_matches_single_file(spark, small_file, multi_dir):
    # The two parts hold the same grid as the small file, without its missing value.
    single = read(spark, small_file).filter(F.col("air").isNotNull())
    multi = read(spark, multi_dir)
    assert single.select("time", "lat", "lon", "air").exceptAll(multi.select("time", "lat", "lon", "air")).count() == 0


def test_glob_path(spark, multi_dir):
    assert read(spark, os.path.join(multi_dir, "*_1.nc")).count() == 24


def test_real_ccsm_file(spark, ccsm_file):
    df = read(spark, ccsm_file, variables="tas,pr", chunkSize="1")
    assert df.columns == ["time", "lat", "lon", "tas", "pr"]
    assert df.count() == 128 * 256
    stats = df.agg(F.min("tas").alias("lo"), F.max("tas").alias("hi"), F.avg("pr").alias("pr")).first()
    assert 180 < stats.lo < stats.hi < 330
    assert 0 < stats.pr < 1e-3  # kg m-2 s-1


def test_real_ccsm_four_dimensional(spark, ccsm_file):
    df = read(spark, ccsm_file)  # defaults to ua(time, plev, lat, lon)
    assert df.columns == ["time", "plev", "lat", "lon", "ua"]
    plevs = df.filter((F.col("lat") > 0) & (F.col("lat") < 1.5) & (F.col("lon") == 0.0)).select("plev")
    assert plevs.count() == 17


def test_options_without_time_decoding(spark, small_file):
    df = read(spark, small_file, decodeTimes="false", maskAndScale="false")
    assert df.schema["time"].dataType.typeName() == "double"
    assert df.schema["humidity"].dataType.typeName() == "short"
    assert df.filter(F.col("air") == -9999.0).count() == 1


def test_unknown_variable_fails(spark, small_file):
    with pytest.raises(Exception, match="Variables not found"):
        read(spark, small_file, variables="nope").schema


def test_missing_path_fails(spark, tmp_path):
    with pytest.raises(Exception, match="does not exist"):
        read(spark, str(tmp_path / "missing.nc")).schema


def test_user_schema_prunes_columns(spark, small_file):
    full = read(spark, small_file)
    df = spark.read.format("netcdf").schema("humidity float, lat float").load(small_file)
    assert df.columns == ["humidity", "lat"]
    assert df.count() == full.count()
    expected = sorted((r.humidity, r.lat) for r in full.select("humidity", "lat").collect())
    actual = sorted((r.humidity, r.lat) for r in df.collect())
    assert actual == expected


def test_user_schema_with_pushdown(spark, small_file):
    df = spark.read.format("netcdf").schema("air float, lat float").load(small_file)
    full = read(spark, small_file)
    assert df.filter(df.lat >= 20).count() == full.filter(full.lat >= 20).count()


def test_filter_pushdown_option_off(spark, small_file):
    df = read(spark, small_file, filterPushdown="false")
    assert df.filter(df.lat >= 20).count() == read(spark, small_file).filter("lat >= 20").count()
