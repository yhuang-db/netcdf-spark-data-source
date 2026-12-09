"""Benchmarks of the netcdf data source on hourly ERA5 NetCDF files.

Download the data first (7 variables x 7 days, about 2.3 GB)::

    example/era5/download_era5.sh data/era5 2020-01-01 7

then run one experiment per process (each starts its own SparkSession)::

    python experiments/benchmark.py pushdown   data/era5 --out experiments/results
    python experiments/benchmark.py pruning    data/era5 --out experiments/results
    python experiments/benchmark.py scaling    data/era5 --out experiments/results --cores 1
    python experiments/benchmark.py chunks     data/era5 --out experiments/results
    python experiments/benchmark.py daily      data/era5 --out experiments/results
    python experiments/benchmark.py native     data/era5 --out experiments/results

Each run appends JSON lines to ``<out>/<experiment>.jsonl``. Every query is a
fresh DataFrame (see the reuse caveat in the README) and is timed ``--repeat``
times after one warm-up run; the OS page cache is warm unless ``--cold`` drops
it before every run (needs root).
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import platform
import statistics
import subprocess
import sys
import time

import netCDF4
import numpy as np

UTC = dt.timezone.utc

# Queries over the 2m temperature files: (name, SQL predicate, pushed filters).
# Longitudes are 0..360 east. 255E, 40N is near Boulder, Colorado.
QUERIES = [
    ("point", "latitude = 40.0 AND longitude = 255.0", "point time series, 1 grid point x 168 h"),
    ("region", "latitude BETWEEN 25 AND 50 AND longitude BETWEEN 235 AND 295",
     "contiguous US box, 101 x 241 points x 168 h"),
    ("day", "time >= '2020-01-04 00:00:00' AND time < '2020-01-05 00:00:00'", "one day, global"),
    ("hour", "time = '2020-01-04 12:00:00'", "one hour, global"),
    ("region_day", "latitude BETWEEN 25 AND 50 AND longitude BETWEEN 235 AND 295 "
     "AND time >= '2020-01-04 00:00:00' AND time < '2020-01-05 00:00:00'", "US box, one day"),
    ("full", None, "no filter, every row"),
]


def drop_caches():
    subprocess.run(["sync"], check=False)
    with open("/proc/sys/vm/drop_caches", "w") as f:
        f.write("3\n")


def make_spark(cores: int):
    from pyspark.sql import SparkSession

    from netcdf_spark import NetCDFDataSource

    spark = (
        SparkSession.builder.master(f"local[{cores}]")
        .appName("netcdf-benchmark")
        .config("spark.driver.memory", "8g")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.python.filterPushdown.enabled", "true")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    spark.dataSource.register(NetCDFDataSource)
    return spark


def timed(fn, repeat: int, cold: bool):
    """Run ``fn`` once to warm up, then ``repeat`` timed runs; return (result, seconds list)."""
    result = fn()
    times = []
    for _ in range(repeat):
        if cold:
            drop_caches()
        began = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - began)
    return result, times


def environment(args) -> dict:
    import pyspark

    return {
        "python": platform.python_version(),
        "pyspark": pyspark.__version__,
        "netCDF4": netCDF4.__version__,
        "cpus": os.cpu_count(),
        "machine": platform.machine(),
        "cold": args.cold,
        "repeat": args.repeat,
        "when": dt.datetime.now(UTC).isoformat(timespec="seconds"),
    }


def emit(args, experiment: str, record: dict) -> None:
    record = {"experiment": experiment, **record, "env": environment(args)}
    line = json.dumps(record, default=str)
    print(line, flush=True)
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, f"{experiment}.jsonl"), "a") as f:
            f.write(line + "\n")


def summary(times):
    return {"seconds": times, "median_s": statistics.median(times), "min_s": min(times)}


def planned(path_glob: str, predicate_filters, schema=None, **options):
    """Partitions and rows the reader plans, computed on the driver without Spark."""
    from netcdf_spark.datasource import NetCDFReader, _infer
    from netcdf_spark.options import parse_options

    opts = parse_options({"path": path_glob, **options})
    struct = schema or _infer(opts).to_struct_type()
    reader = NetCDFReader(opts, struct)
    if predicate_filters:
        reader.pushFilters(predicate_filters)
    parts = reader.partitions()
    files = {p.path for p in parts if p.num_rows} | {
        src for p in parts if p.num_rows for _, src in p.sources
    }
    return {"partitions": sum(1 for p in parts if p.num_rows), "rows": sum(p.num_rows for p in parts),
            "files": len(files)}


def pushed_filters(name: str):
    """The filters Spark pushes for each query (``BETWEEN`` becomes ``>=`` and ``<=``)."""
    from pyspark.sql.datasource import EqualTo, GreaterThanOrEqual, LessThan, LessThanOrEqual

    box = [GreaterThanOrEqual(("latitude",), 25.0), LessThanOrEqual(("latitude",), 50.0),
           GreaterThanOrEqual(("longitude",), 235.0), LessThanOrEqual(("longitude",), 295.0)]
    day = [GreaterThanOrEqual(("time",), dt.datetime(2020, 1, 4, tzinfo=UTC)),
           LessThan(("time",), dt.datetime(2020, 1, 5, tzinfo=UTC))]
    return {
        "point": [EqualTo(("latitude",), 40.0), EqualTo(("longitude",), 255.0)],
        "region": box,
        "day": day,
        "hour": [EqualTo(("time",), dt.datetime(2020, 1, 4, 12, tzinfo=UTC))],
        "region_day": box + day,
        "full": [],
    }[name]


def run_query(spark, path, predicate, schema=None, **options):
    from pyspark.sql import functions as F

    reader = spark.read.format("netcdf")
    if schema:
        reader = reader.schema(schema)
    for key, value in options.items():
        reader = reader.option(key, value)
    df = reader.load(path)
    if predicate:
        df = df.filter(predicate)
    row = df.agg(F.count("*").alias("n"), F.avg("t2m").alias("mean_t2m")).first()
    return {"rows": row["n"], "mean_t2m": row["mean_t2m"]}


def exp_pushdown(args):
    spark = make_spark(args.cores)
    path = os.path.join(args.data, "2m_temperature", "*.nc")
    for name, predicate, label in QUERIES:
        plan_on = planned(path, pushed_filters(name), chunkSize=str(args.chunk))
        plan_off = planned(path, [], chunkSize=str(args.chunk))
        for pushdown in ("true", "false"):
            result, times = timed(
                lambda: run_query(spark, path, predicate, chunkSize=str(args.chunk), filterPushdown=pushdown),
                args.repeat, args.cold,
            )
            emit(args, "pushdown", {
                "query": name, "label": label, "pushdown": pushdown == "true",
                "planned": plan_on if pushdown == "true" else plan_off,
                "result": result, **summary(times),
            })
    spark.stop()


PRUNING_SCHEMAS = [
    ("all_columns", None),
    ("dims_and_t2m", "time timestamp, latitude float, longitude float, t2m double"),
    ("time_and_t2m", "time timestamp, t2m double"),
]


def exp_pruning(args):
    spark = make_spark(args.cores)
    path = os.path.join(args.data, "*", "*.nc")
    queries = [q for q in QUERIES if q[0] in ("day", "region", "full")]
    for name, predicate, label in queries:
        for schema_name, schema in PRUNING_SCHEMAS:
            needs = {"region": {"latitude", "longitude"}, "day": {"time"}, "full": set()}[name]
            if schema and not all(f" {c} " in f" {schema.replace(',', ' ')} " for c in needs):
                continue
            from pyspark.sql.types import _parse_datatype_string

            struct = _parse_datatype_string(schema) if schema else None
            plan = planned(path, pushed_filters(name), struct, chunkSize=str(args.chunk), mergeVariables="true")
            result, times = timed(
                lambda: run_query(spark, path, predicate, schema, chunkSize=str(args.chunk), mergeVariables="true"),
                args.repeat, args.cold,
            )
            emit(args, "pruning", {
                "query": name, "label": label, "schema": schema_name,
                "columns": len(struct.fields) if struct else 10,
                "planned": plan, "result": result, **summary(times),
            })
    spark.stop()


def exp_scaling(args):
    spark = make_spark(args.cores)
    path = os.path.join(args.data, "2m_temperature", "*.nc")
    for name, predicate, label in QUERIES:
        if name not in ("full", "region"):
            continue
        result, times = timed(lambda: run_query(spark, path, predicate, chunkSize=str(args.chunk)),
                              args.repeat, args.cold)
        emit(args, "scaling", {"query": name, "label": label, "cores": args.cores, "chunk": args.chunk,
                               "result": result, **summary(times)})
    spark.stop()


def exp_chunks(args):
    spark = make_spark(args.cores)
    path = os.path.join(args.data, "2m_temperature", "*.nc")
    for chunk in (24, 12, 6, 3, 1):
        result, times = timed(lambda: run_query(spark, path, None, chunkSize=str(chunk)), args.repeat, args.cold)
        emit(args, "chunks", {"query": "full", "cores": args.cores, "chunk": chunk,
                              "partitions": 7 * (24 // chunk), "result": result, **summary(times)})
    spark.stop()


def exp_daily(args):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "example", "era5"))
    from era5_daily import daily_aggregates

    spark = make_spark(args.cores)
    for region, bbox in (("conus", (25.0, 50.0, 235.0, 295.0)), ("global", None)):
        def run():
            daily = daily_aggregates(spark, args.data, bbox)
            target = os.path.join(args.scratch, f"era5_daily_{region}.parquet")
            daily.write.mode("overwrite").parquet(target)
            return {"rows": spark.read.parquet(target).count()}

        result, times = timed(run, args.repeat, args.cold)
        emit(args, "daily", {"region": region, "bands": 9, "variables": 7, "result": result, **summary(times)})
    spark.stop()


def exp_native(args):
    """Single-process netCDF4 + NumPy reference for the same queries on t2m."""
    files = sorted(glob.glob(os.path.join(args.data, "2m_temperature", "*.nc")))

    def full():
        total, count = 0.0, 0
        for path in files:
            with netCDF4.Dataset(path) as ds:
                values = ds.variables["t2m"][:]
                total += float(values.sum())
                count += int(values.count())
        return {"rows": count, "mean_t2m": total / count}

    def point():
        series = []
        for path in files:
            with netCDF4.Dataset(path) as ds:
                lat = np.flatnonzero(ds.variables["latitude"][:] == 40.0)[0]
                lon = np.flatnonzero(ds.variables["longitude"][:] == 255.0)[0]
                series.append(ds.variables["t2m"][:, lat, lon])
        values = np.ma.concatenate(series)
        return {"rows": int(values.count()), "mean_t2m": float(values.mean())}

    def region():
        total, count = 0.0, 0
        for path in files:
            with netCDF4.Dataset(path) as ds:
                lat = ds.variables["latitude"][:]
                lon = ds.variables["longitude"][:]
                i = np.flatnonzero((lat >= 25) & (lat <= 50))
                j = np.flatnonzero((lon >= 235) & (lon <= 295))
                values = ds.variables["t2m"][:, i[0]:i[-1] + 1, j[0]:j[-1] + 1]
                total += float(values.sum())
                count += int(values.count())
        return {"rows": count, "mean_t2m": total / count}

    for name, fn in (("point", point), ("region", region), ("full", full)):
        result, times = timed(fn, args.repeat, args.cold)
        emit(args, "native", {"query": name, "result": result, **summary(times)})


EXPERIMENTS = {
    "pushdown": exp_pushdown,
    "pruning": exp_pruning,
    "scaling": exp_scaling,
    "chunks": exp_chunks,
    "daily": exp_daily,
    "native": exp_native,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", choices=sorted(EXPERIMENTS))
    parser.add_argument("data", help="directory with <variable>/<date>.nc ERA5 files")
    parser.add_argument("--out", help="directory for <experiment>.jsonl results")
    parser.add_argument("--cores", type=int, default=4)
    parser.add_argument("--chunk", type=int, default=6, help="chunkSize (hours per partition)")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--cold", action="store_true", help="drop the OS page cache before each run")
    parser.add_argument("--scratch", default="/tmp", help="where the daily experiment writes Parquet")
    args = parser.parse_args()
    os.environ.setdefault("TZ", "UTC")
    time.tzset()
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    EXPERIMENTS[args.experiment](args)


if __name__ == "__main__":
    main()
