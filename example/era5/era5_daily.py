"""Compute ERA5 daily aggregates from hourly ERA5 NetCDF files with Spark.

This reproduces the bands of Earth Engine's ``ECMWF/ERA5/DAILY`` dataset
(https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_DAILY)
from the hourly ERA5 files downloaded by ``download_era5.sh``:

    mean/minimum/maximum_2m_air_temperature   from t2m, K
    dewpoint_2m_temperature                   daily mean of d2m, K
    total_precipitation                       daily sum of tp, m
    surface_pressure, mean_sea_level_pressure daily means of sp and msl, Pa
    u/v_component_of_wind_10m                 daily means of u10 and v10, m/s

Each variable lives in its own file per day, so the files are read with
``mergeVariables``. A bounding box and a date range are pushed into the
reader (``filterPushdown``), so only that slice of each file is read.

Usage::

    python example/era5/era5_daily.py DATA_DIR [--bbox S,N,W,E] [--start D] [--end D] [--out PATH]
    python example/era5/era5_daily.py data/era5 --bbox 25,50,235,295 --out era5_daily_conus.parquet

Longitudes are 0..360 east, as in ERA5. Note that ERA5's hourly
precipitation at hour H accumulates over the hour ending at H, so a calendar-day
sum includes 00 UTC (the last hour of the previous day). The Earth Engine
dataset documents its own aggregation conventions.
"""

from __future__ import annotations

import argparse
import os
import time

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from netcdf_spark import NetCDFDataSource

BANDS = [
    ("mean_2m_air_temperature", F.avg, "t2m"),
    ("minimum_2m_air_temperature", F.min, "t2m"),
    ("maximum_2m_air_temperature", F.max, "t2m"),
    ("dewpoint_2m_temperature", F.avg, "d2m"),
    ("total_precipitation", F.sum, "tp"),
    ("surface_pressure", F.avg, "sp"),
    ("mean_sea_level_pressure", F.avg, "msl"),
    ("u_component_of_wind_10m", F.avg, "u10"),
    ("v_component_of_wind_10m", F.avg, "v10"),
]


def daily_aggregates(spark: SparkSession, data_dir: str, bbox=None, start=None, end=None, chunk_size=6):
    variables = sorted({source for _, _, source in BANDS})
    hourly = (
        spark.read.format("netcdf")
        .option("mergeVariables", "true")
        .option("variables", ",".join(variables))
        .option("chunkSize", str(chunk_size))
        .load(os.path.join(data_dir, "*", "*.nc"))
    )
    if bbox is not None:
        south, north, west, east = bbox
        hourly = hourly.filter(
            F.col("latitude").between(south, north) & F.col("longitude").between(west, east)
        )
    if start is not None:
        hourly = hourly.filter(F.col("time") >= F.lit(start).cast("timestamp"))
    if end is not None:
        hourly = hourly.filter(F.col("time") < F.lit(end).cast("timestamp"))

    return hourly.groupBy(F.to_date("time").alias("date"), "latitude", "longitude").agg(
        *[agg(source).alias(band) for band, agg, source in BANDS]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data_dir", help="directory with <variable>/<date>.nc files")
    parser.add_argument("--bbox", help="south,north,west,east in degrees (longitude 0..360)")
    parser.add_argument("--start", help="first day, YYYY-MM-DD")
    parser.add_argument("--end", help="day after the last day, YYYY-MM-DD")
    parser.add_argument("--out", help="write the daily table to this Parquet path")
    parser.add_argument("--master", default="local[*]")
    args = parser.parse_args()

    spark = (
        SparkSession.builder.master(args.master)
        .appName("era5-daily")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.python.filterPushdown.enabled", "true")
        .getOrCreate()
    )
    spark.dataSource.register(NetCDFDataSource)

    bbox = tuple(float(v) for v in args.bbox.split(",")) if args.bbox else None
    daily = daily_aggregates(spark, args.data_dir, bbox, args.start, args.end)

    began = time.time()
    if args.out:
        daily.write.mode("overwrite").parquet(args.out)
        result = spark.read.parquet(args.out)
    else:
        result = daily.cache()
    rows = result.count()
    print(f"{rows} daily grid-point rows in {time.time() - began:.1f} s")
    result.groupBy("date").agg(
        F.avg("mean_2m_air_temperature").alias("mean_t2m_K"),
        F.min("minimum_2m_air_temperature").alias("min_t2m_K"),
        F.max("maximum_2m_air_temperature").alias("max_t2m_K"),
        F.avg("total_precipitation").alias("mean_tp_m"),
    ).orderBy("date").show(truncate=False)
    spark.stop()


if __name__ == "__main__":
    main()
