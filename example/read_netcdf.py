"""Read the example NetCDF files with Spark.

Run from the repository root after installing the package (``pip install -e .``):

    python example/read_netcdf.py
"""

from __future__ import annotations

import os
import sys

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from netcdf_spark import NetCDFDataSource

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")


def main() -> None:
    # Executors must run the same Python as the driver.
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)

    spark = (
        SparkSession.builder.master("local[*]")
        .appName("netcdf-example")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.python.filterPushdown.enabled", "true")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    spark.dataSource.register(NetCDFDataSource)

    # 1. A small synthetic file: one row per (time, lat, lon).
    small = spark.read.format("netcdf").load(os.path.join(DATA, "air_temperature_small.nc"))
    small.printSchema()
    small.show(5)

    # 2. Filters on dimensions are pushed down and only matching slices are read.
    small.filter((F.col("lat") >= 20) & (F.col("lon") == 110.0)).show()

    # 3. Real climate model output: pick variables and compute a zonal mean.
    ccsm = (
        spark.read.format("netcdf")
        .option("variables", "tas,pr")
        .load(os.path.join(DATA, "sresa1b_ncar_ccsm3-example.nc"))
    )
    print(f"CCSM3 rows: {ccsm.count()}")
    (
        ccsm.groupBy(F.round("lat", 0).alias("lat"))
        .agg(F.avg("tas").alias("mean_tas_K"))
        .orderBy("lat")
        .show(10)
    )

    # 4. A directory of files with the same variables, tagging rows with their file.
    multi = (
        spark.read.format("netcdf")
        .option("includeFilePath", "true")
        .load(os.path.join(DATA, "multi"))
    )
    multi.groupBy("_file").count().show(truncate=False)

    spark.stop()


if __name__ == "__main__":
    main()
