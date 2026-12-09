# netcdf-spark-data-source

A Spark connector for reading [NetCDF](https://www.unidata.ucar.edu/software/netcdf/) files, built on the
[PySpark Python Data Source API](https://spark.apache.org/docs/latest/api/python/tutorial/sql/python_data_source.html).

It loads NetCDF datasets (climate, weather, oceanographic and other gridded scientific data) into Spark
DataFrames: each grid point of the selected variables becomes one row.

```python
from netcdf_spark import NetCDFDataSource

spark.dataSource.register(NetCDFDataSource)

df = spark.read.format("netcdf").load("example/data/air_temperature_small.nc")
df.show(3)
```

```
+-------------------+----+-----+-----+--------+
|               time| lat|  lon|  air|humidity|
+-------------------+----+-----+-----+--------+
|2024-01-01 00:00:00|10.0|100.0|250.0|     0.5|
|2024-01-01 00:00:00|10.0|110.0|250.1|    0.51|
|2024-01-01 00:00:00|10.0|120.0|250.2|    0.52|
+-------------------+----+-----+-----+--------+
```

## Install

```bash
pip install -e .            # the connector
pip install -e ".[dev]"     # plus test dependencies
```

Requires Python 3.11+, PySpark 4.1+ and Java 17+. NetCDF files are read with
[netCDF4-python](https://unidata.github.io/netcdf4-python/), so classic, 64-bit offset and NetCDF-4/HDF5 files
all work.

## How a file becomes a table

For variables with dimensions `(time, lat, lon)`:

- There is one row per `(time, lat, lon)` index, in C order (the last dimension varies fastest).
- Each dimension becomes a column holding its coordinate value. A dimension without a coordinate variable gets its
  integer index instead.
- Each selected variable becomes a column.
- CF time values (`units = "hours since 2024-01-01"`) on the standard, Gregorian or proleptic Gregorian calendar
  become `timestamp` columns (UTC). Other calendars, such as `noleap` or `360_day`, stay numeric.
- `_FillValue`, `missing_value` and NaN become nulls, and packed data is unpacked with `scale_factor` and
  `add_offset`.

When you don't set `variables`, the reader picks the variable with the most dimensions and every other variable
with exactly the same dimensions.

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `path` (the `load()` argument) | required | A file, a directory (every `.nc`, `.nc4`, `.netcdf` or `.cdf` file directly in it), a glob, or a comma-separated list of these |
| `variables` | auto | Comma-separated variables to read; they must share dimensions |
| `chunkSize` | one partition per file | Indices of the first dimension in each Spark partition |
| `decodeTimes` | `true` | Turn CF time values into timestamps |
| `maskAndScale` | `true` | Turn fill values into nulls and unpack scaled data |
| `includeFilePath` | `false` | Add a column holding each row's source file |
| `filePathColumn` | `_file` | Name of that column |
| `batchSize` | `65536` | Maximum rows per Arrow batch sent to Spark |
| `mergeVariables` | `false` | Read variables stored in separate files on the same grid side by side (see below) |
| `filterPushdown` | `true` | Push filters into the reader. Set `false` to read without `spark.sql.python.filterPushdown.enabled` |

```python
df = (
    spark.read.format("netcdf")
    .option("variables", "tas,pr")
    .option("chunkSize", "12")
    .option("includeFilePath", "true")
    .load("/data/climate/*.nc")
)
```

All files in one read must contain the selected variables with the same dimension names. Dimension sizes can differ,
so files split along time can be read together.

## Schema pruning

The Python Data Source API does not tell a reader which columns a query uses, so Spark would otherwise decode every
variable and dimension column and then drop the unused ones. Give a schema with only the columns you need, and the
reader skips the rest: unnamed variables are not read from disk, and unnamed dimension columns are not built.

```python
df = spark.read.format("netcdf").schema("time timestamp, t2m double").load("era5/*/*.nc")
```

Each column must exist in the file with the same type (check `spark.read.format("netcdf").load(path).schema`). Without
the `variables` option, the variables named in the schema are the ones read. Filters can only use columns in the schema.

## Variables in separate files

Archives such as ERA5 store one variable per file, for example `t2m/2020-01-01.nc` and `tp/2020-01-01.nc` on the
same `(time, latitude, longitude)` grid. With `mergeVariables=true` the reader groups files by grid (dimension sizes and
coordinate values) and reads every variable of a group into the same rows:

```python
df = spark.read.format("netcdf").option("mergeVariables", "true").load("era5/*/*.nc")
# time, latitude, longitude, t2m, tp
```

Each selected variable must appear exactly once per grid. Schema inference opens one file of each distinct kind.
See [example/README.md](example/README.md#era5-ecmwf-reanalysis) for a full ERA5 walk-through.

## Filter pushdown

Filters on dimension columns (`=`, `<`, `<=`, `>`, `>=`, `IN`) are pushed into the reader, which then reads only
the matching slice of each file. Enable it with:

```python
spark.conf.set("spark.sql.python.filterPushdown.enabled", "true")

df.filter((df.lat >= 20) & (df.time > "2024-01-01 03:00:00"))
```

Spark still applies the filters to the rows read, so results are the same with or without pushdown.
A filter that matches no index of a file's dimension skips that file entirely, so a time filter over daily files
opens only the days it needs.

**Reuse caveat (Spark 4.3).** Spark keeps the partitions planned with pushed filters on the DataFrame's relation and
reuses them for later queries on the same DataFrame that push no filter. So after `df.filter(...).count()`, a plain
`df.count()` can return the filtered count. Until this is fixed in Spark, build a new DataFrame
(`spark.read...load(...)`) for each query that filters.

## Limitations

- Read only (no writer yet), and NetCDF-4 groups are not read.
- Files must be reachable at the same path from the driver and every executor (local disk or a shared file system).
- A user-specified schema is not supported; the schema is inferred from the first file.
- `uint64` values above the `long` range overflow.

## Repository layout

```
src/netcdf_spark/   the data source (options, schema inference, partitions, reader, filter pushdown)
example/            sample NetCDF files, a generator for the synthetic ones, and an example script
test/               unit tests and end-to-end tests with a local SparkSession
```

## Development

```bash
pytest                 # all tests
pytest -m "not e2e"    # unit tests only (no Spark session)
pytest -m e2e          # end-to-end tests
python example/read_netcdf.py
```

The tests start Spark workers with the same Python as pytest (`PYSPARK_PYTHON`), so run them from the virtualenv
where the package is installed.

## Example data

`example/data/sresa1b_ncar_ccsm3-example.nc` is CCSM3 climate model output prepared by NCAR for IPCC AR4,
distributed by Unidata as an [example netCDF file](https://archive.unidata.ucar.edu/software/netcdf/examples/files.html).
The other example files are synthetic and generated by `example/generate_example_data.py`. See
[example/README.md](example/README.md).

## License

TBD
