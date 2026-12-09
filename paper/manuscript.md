# Querying NetCDF Climate Data in Spark SQL with the Python Data Source API

*Draft manuscript. Author list, affiliations and venue to be added. Every number in Section 6 comes from
`experiments/benchmark.py`; the raw results are in `experiments/results/` and the tables are produced by
`experiments/make_figures.py`.*

## Abstract

Climate and weather data such as the ERA5 reanalysis are distributed as NetCDF files: multidimensional arrays of
variables over time, latitude and longitude. Analysts who work in Apache Spark usually convert these arrays to a
columnar format before they can query them, which duplicates the data and delays analysis. We present a NetCDF
connector for Spark built on the PySpark Python Data Source API, which lets Spark SQL query NetCDF files in place. The
connector exposes a dataset as a relational table with one row per grid point, one column per dimension coordinate and
one column per variable, and it decodes CF time, fill values and packed integers on the fly. Two optimizations make
the table view efficient. Predicate pushdown translates filters on dimension columns into index ranges, so each
executor reads only the matching hyperslab and files outside a time filter are never opened. Schema pruning uses the
schema supplied by the user to skip variables and coordinate columns a query does not need, which matters because
the Python Data Source API does not pass the required columns to the reader. The connector also reads archives that
store each variable in its own file by joining files on their shared grid. On one week of hourly ERA5 data
(174 million grid points per variable, 7 variables, 2.3 GB of NetCDF), pushdown reduces query time by 6.5x to 30.6x
for point, regional and temporal selections, schema pruning speeds up single-variable queries over a
seven-variable dataset by 1.5x to 2.4x, and full scans scale 3.4x from one to four cores. The connector reproduces Earth Engine's
ERA5 daily aggregates for the contiguous United States in 3.7 seconds.

## 1 Introduction

Gridded Earth system data is among the largest and most used scientific data. ECMWF's ERA5 reanalysis [Hersbach et
al. 2020] alone provides hourly estimates of hundreds of atmospheric, land and ocean variables on a 0.25 degree
global grid from 1940 to the present. These datasets are produced and distributed as NetCDF [Rew and Davis 1990], a
self-describing array format with named dimensions, coordinate variables and metadata conventions (CF) for units,
calendars, missing values and packing.

Analysis platforms, however, increasingly speak SQL and DataFrames. Apache Spark [Zaharia et al. 2012] and Spark SQL
[Armbrust et al. 2015] are the default engines for large-scale data processing in many organizations, and catalogs
such as Google Earth Engine [Gorelick et al. 2017] package popular products (for example `ECMWF/ERA5/DAILY`) as
ready-made collections. A scientist who wants to combine ERA5 with tabular data in Spark faces an impedance mismatch:
Spark has no built-in NetCDF reader, so the usual path is to convert arrays to Parquet or CSV with an external tool,
store a second copy of the data, and keep it in sync with the source archive.

Spark 4 introduced the Python Data Source API, which lets a connector be written in pure Python and registered at
runtime. This opens the door to connectors that reuse the scientific Python stack (netCDF4, NumPy, Arrow) instead of
reimplementing array formats on the JVM. It also brings limits: a Python reader receives pushed filters only when a
configuration flag is set, it is never told which columns a query needs, and it cannot report statistics to the
optimizer.

This paper describes a NetCDF connector built on that API and the techniques that make it efficient. Our contributions
are:

1. A **table view of NetCDF arrays** with a precise query signature: which files, variables, columns and predicates a
   Spark query can express, and how each maps onto the array model (Sections 2 and 3).
2. **Predicate pushdown** from Spark filters to per-file hyperslabs: conjunctive comparisons on dimension columns
   become index intervals over coordinate variables, so the reader skips whole files and reads only the matching
   slab of the rest (Section 4.1).
3. **Schema pruning** driven by a user-supplied schema, which works around the API's lack of column pruning and
   avoids opening files of unneeded variables (Section 4.2).
4. **Variable merging** for archives that store one variable per file, such as the public ERA5 mirror on Google
   Cloud (Section 3.3).
5. An **experimental study** on hourly ERA5 data, including an end-to-end reproduction of the ERA5 daily aggregates
   published in Earth Engine (Section 5).

The connector is open source at <https://github.com/yhuang-db/netcdf-spark-data-source>.

## 2 Query Signature

### 2.1 Data model

A NetCDF dataset $D$ has named dimensions $d_1, \dots, d_k$ with sizes $n_1, \dots, n_k$. A dimension $d_j$ may have a
*coordinate variable* $c_j$, a one-dimensional variable named after the dimension that holds its coordinate values
(latitudes, longitudes, times). A *data variable* $v$ is an array over an ordered subset of the dimensions. In an
hourly ERA5 file, for example, `t2m` has shape `(time, latitude, longitude) = (24, 721, 1440)` and the three
coordinates hold the hours of one day, latitudes from 90 to -90 and longitudes from 0 to 359.75 degrees east.

### 2.2 Table view

For a set of variables $V = \{v_1, \dots, v_m\}$ that share dimensions $(d_1, \dots, d_k)$, the connector defines the
relation

$$T(D, V) = \{\, (c_1[i_1], \dots, c_k[i_k], v_1[i], \dots, v_m[i]) \mid i = (i_1, \dots, i_k) \in [0,n_1) \times \dots \times [0,n_k) \,\}$$

with one row per grid index $i$ in C order. A dimension without a coordinate variable contributes its integer index.
Values are decoded according to CF conventions: times on standard calendars become `timestamp` values in UTC,
`_FillValue`, `missing_value` and NaN become SQL `NULL`, and packed integers are unpacked with `scale_factor` and
`add_offset`. Over a set of files $P = \{D_1, \dots, D_r\}$ that agree on $V$ and on dimension names, the table is the
union $\bigcup_t T(D_t, V)$, so files split along time can be read together even if their sizes differ.

When the user does not name variables, the connector picks the variable with the most dimensions (ties broken by
size) and every other variable with exactly the same dimensions.

### 2.3 Query signature

A query against the connector has the form

```python
spark.read.format("netcdf")
     .schema(S)          # optional: the columns to read
     .options(**O)       # variables, chunkSize, mergeVariables, decodeTimes, ...
     .load(P)            # file, directory, glob, or a list of them
     .filter(phi)        # any Spark predicate
     ... further Spark SQL operators ...
```

which denotes $Q(P, O, S, \varphi) = \sigma_\varphi\, \pi_S\, T(P, V_O)$. The connector is responsible for
$\pi_S$ and for the part of $\sigma_\varphi$ it can evaluate on the array layout; Spark evaluates the rest. Let
$\varphi = \varphi_\text{dim} \wedge \varphi_\text{rest}$, where $\varphi_\text{dim}$ is the conjunction of atoms of
the form $d_j \;\theta\; a$ with $\theta \in \{=, <, \le, >, \ge\}$ or $d_j \in \{a_1, \dots, a_p\}$ over dimension
columns. Only $\varphi_\text{dim}$ is pushed; predicates on data variables (for example `t2m > 300`), disjunctions
across dimensions, and expressions such as `abs(latitude) < 30` stay in Spark. Because the connector returns every
filter to Spark as unhandled, the answer is exact whether or not a filter can be pushed.

Typical queries from climate analysis fall into this signature: point time series (equality on latitude and
longitude), regional subsets (ranges on both), temporal subsets (ranges on time), and their combinations, followed by
SQL aggregation.

## 3 Architecture

### 3.1 Components

```mermaid
flowchart LR
  U["Spark SQL query<br/>load(P).filter(phi).select(S)"] --> DS
  subgraph Driver
    DS["NetCDFDataSource<br/>options, schema inference"] --> R["Reader<br/>pushFilters, partitions()"]
    R --> PL["Planner<br/>per-file index ranges,<br/>grid grouping, chunking"]
  end
  PL -- "NetCDFPartition<br/>(path, ranges, sources)" --> E1
  subgraph Executors
    E1["read(partition)<br/>hyperslab I/O with netCDF4,<br/>CF decoding, Arrow batches"]
  end
  E1 -- "Arrow record batches" --> S2["Spark operators<br/>(filter, aggregate, join)"]
```

The connector has five modules (about 1,100 lines of Python):

* **Options** resolve the `path` (file, directory, glob or list) to a sorted file list and parse reader options.
* **Schema inference** opens the first file (or, with `mergeVariables`, one file of each distinct variable set),
  selects variables, and builds a *layout*: the ordered dimensions, their coordinate columns, the variable columns and
  their Spark types. Types follow the NetCDF type, widened for unsigned integers and converted to floating point for
  packed data.
* **Filter translation** keeps the pushed filters that compare a dimension column with a literal of a comparable type.
* **Planning** runs on the driver. For each file it reads the coordinate variables, turns the pushed filters into an
  index interval per dimension, drops files whose interval is empty, and splits the remaining hyperslab into
  partitions along the first dimension (`chunkSize` indices each).
* **Reading** runs on executors. A partition is a file path, an index range per dimension and, for merged
  variables, the file of each variable. The reader slices each variable with netCDF4, broadcasts coordinate values over
  the slab, applies CF decoding and masking, and yields Apache Arrow record batches, which Spark consumes without
  per-row serialization.

### 3.2 Partitioning

A partition is a hyperslab $[s_1, e_1) \times \dots \times [s_k, e_k)$ of one file. Without `chunkSize` a file is one
partition; with it, the first dimension (usually time) is cut into intervals of that many indices. Partitions are
plain picklable dataclasses, so planning cost is independent of data size: the driver opens each file once to read
coordinates, and executors open the files again to read data.

### 3.3 Variables in separate files

Many archives store each variable in its own file. The public ERA5 mirror on Google Cloud (ARCO-ERA5) has one NetCDF
file per variable per day, for example `2m_temperature/surface.nc` and `total_precipitation/surface.nc` for
2020-01-01, both on the same `(time, latitude, longitude)` grid. Reading them as one table means a positional join on
the grid. With `mergeVariables=true` the planner groups files by a *grid key* (dimension sizes and a digest of each
coordinate variable's values) and requires every selected variable to appear exactly once per group. A partition
then carries a map from variable to file, and the reader slices each variable from its own file with the same index
ranges. This join costs no shuffle: rows are aligned by construction.

## 4 Spark Data Source

The Python Data Source API splits a connector into a `DataSource` (name, schema, factory for readers) and a
`DataSourceReader` with three methods: `pushFilters(filters)`, called on the driver with the filters Spark could push;
`partitions()`, called on the driver; and `read(partition)`, called on executors. Spark pickles the reader after
planning and ships it with each partition.

### 4.1 Predicate Pushdown

**Translation.** Spark passes `pushFilters` a list of filter objects (`EqualTo`, `GreaterThan`, `In`, ...), each with a
column path and a literal, for the conjuncts of the query's predicate it could translate. A SQL `BETWEEN` arrives as a
`>=` and a `<=`. The connector keeps the filters whose column is a dimension column and whose literal is comparable
with it: numbers for numeric coordinates, timestamps for decoded time. Timestamps are normalized to UTC
`datetime64[us]`, the same representation the reader produces for CF times.

**From filters to index ranges.** For each file and dimension $d_j$ the planner reads the coordinate vector $c_j$ and
evaluates every pushed filter on $d_j$ as a vectorized mask $M_j$; masked or NaN coordinates never match. The index
interval is $[\min\{i : M_j[i]\}, \max\{i : M_j[i]\} + 1)$, the smallest contiguous range holding every match, or
empty if nothing matches. The hyperslab is the product of the intervals; if any interval is empty the file contributes
no partition and is never opened by an executor. Using the bounding interval rather than the exact index set keeps a
partition a single contiguous slab, which suits NetCDF's strided reads, and works for coordinates in any order
(ERA5 latitudes decrease from north to south). The cost is that a sparse `IN` list may read indices between its
members; Spark removes them because the connector reports every filter as unhandled.

**File skipping.** Since each file's interval is computed from its own coordinates, a time filter over a directory of
daily files skips the days it does not touch. In Section 5 a one-day query opens one of seven files.

**Enabling pushdown.** Spark calls `pushFilters` only if `spark.sql.python.filterPushdown.enabled` is true, and it
refuses to plan a reader that implements `pushFilters` when the flag is false. The connector therefore has two reader
classes: the default one implements `pushFilters`, and `filterPushdown=false` selects one that does not, so the source
also works with the flag unset. We use the second as the no-pushdown baseline.

**A caveat.** We found that Spark 4.3 caches the planned partitions on the DataFrame's relation after a query with
pushed filters, and later queries on the same DataFrame that push nothing reuse them, which returns the filtered rows.
The workaround is to create a new DataFrame per filtered query; all experiments do so.

### 4.2 Schema Pruning

Spark's built-in file sources receive the set of required columns and read only those. The Python Data Source API has
no such hook: `read()` must return every column of the schema, and Spark drops unused ones only after the data has
crossed from the Python worker to the JVM. For NetCDF this is expensive, because every variable is a separate array
on disk and every coordinate column is a broadcast of a coordinate vector over the whole slab.

The connector instead treats the schema the user passes to `spark.read.schema(S)` as the projection. Spark gives that
schema to `reader(schema)`. If it differs from the inferred schema, the connector checks that each field exists in
the file with the same type and builds a pruned layout:

* variables not named in $S$ are not read; without the `variables` option, the variables named in $S$ are the
  selection;
* dimension columns not named in $S$ are not materialized, but their dimensions are still iterated, so the row count
  and order are unchanged;
* with `mergeVariables`, files that hold only unnamed variables are not opened at all.

Filters can reference only columns of $S$, so a query that filters on latitude must keep it in the schema. A pruned
schema is a contract the user writes once, for example `"time timestamp, latitude float, longitude float, t2m double"`,
and Spark's analyzer rejects queries that use other columns.

## 5 Experiment

### 5.1 Setup

**Data.** We use hourly ERA5 single-level data for 1 to 7 January 2020 from the public ARCO-ERA5 bucket
(`gs://gcp-public-data-arco-era5/raw`), the hourly source of the ERA5 daily aggregates that Earth Engine publishes as
`ECMWF/ERA5/DAILY`. We downloaded the seven variables behind its bands: 2 m temperature (`t2m`), 2 m dewpoint
(`d2m`), total precipitation (`tp`), surface pressure (`sp`), mean sea level pressure (`msl`) and the 10 m wind
components (`u10`, `v10`). Each file holds one variable for one day: 24 hourly fields on the 721 x 1440 grid, stored
as packed `int16` in NetCDF 3 (64-bit offset) format, 47.5 MiB per file. The full set is 49 files, 2.3 GB, and each
variable has 174,424,320 grid-point rows for the week. `example/era5/download_era5.sh` reproduces the download.

**Environment.** A cloud VM with 4 vCPUs (Intel Xeon, 2.3 GHz), 15 GB of memory and local SSD; Python 3.13, PySpark
4.3.0 in local mode with an 8 GB driver, OpenJDK 21, netCDF4-python 1.7.5 (netCDF-C 4.10.1), PyArrow 26 and NumPy
2.5. Each query is a fresh DataFrame. We run it once to warm up and report the median of three timed runs (two for
cold-cache runs, where the OS page cache is dropped before each run). Unless stated otherwise we use 4 cores and
`chunkSize=6` (four partitions per daily file). Every query computes `count(*)` and `avg(t2m)` over its selection,
and the results are identical with and without each optimization.

**Queries.** Table 1 lists six selections on the `t2m` files, from a single grid point near Boulder, Colorado
(40 N, 255 E) to a full scan. The "US box" covers 25 to 50 N and 235 to 295 E (101 x 241 grid points).

### 5.2 Predicate pushdown

![Query time with and without predicate pushdown](figures/pushdown.png)

*Figure 1: Median query time over one week of hourly ERA5 2 m temperature, with and without pushdown.*

*Table 1: Pushdown. Rows read and files read are computed from the planned partitions.*

| Query | Rows returned | Rows read (on / off) | Files read (on / off) | Warm on / off (s) | Speed-up | Cold on / off (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Point (1 grid point, 168 h) | 168 | 168 / 174,424,320 | 7 / 7 | 1.09 / 7.11 | 6.5x | 1.08 / 7.07 |
| US box (all 168 h) | 4,089,288 | 4,089,288 / 174,424,320 | 7 / 7 | 0.88 / 7.36 | 8.4x | 0.98 / 6.98 |
| One day (global) | 24,917,760 | 24,917,760 / 174,424,320 | 1 / 7 | 1.05 / 6.87 | 6.5x | 1.27 / 6.87 |
| One hour (global) | 1,038,240 | 1,038,240 / 174,424,320 | 1 / 7 | 0.30 / 6.65 | 22.2x | 0.38 / 7.30 |
| US box, one day | 584,184 | 584,184 / 174,424,320 | 1 / 7 | 0.23 / 7.08 | 30.6x | 0.28 / 6.57 |
| No filter (full scan) | 174,424,320 | 174,424,320 / 174,424,320 | 7 / 7 | 6.62 / 6.43 | 1.0x | 7.20 / 7.02 |

Without pushdown every query costs a full scan, 6.4 to 7.4 seconds. With pushdown the reader produces exactly the
rows the query returns (the selections are contiguous on the grid), and the time follows the selected volume: 0.23 s
for one day over the US box, 30.6x faster. Temporal filters also skip files: the one-day and one-hour queries open a
single file. The point query reads only 168 values, yet takes 1.09 s; this is the fixed cost of planning (opening
seven files on the driver to read coordinates) and scheduling 28 small tasks, and it is the floor for selective
queries at this partitioning. Pushdown costs nothing measurable when the filter selects everything (6.62 vs 6.43 s,
within run-to-run variation). Cold-cache times are within 0.7 s of warm ones because the SSD reads a 47.5 MiB file in
well under the per-file processing time: on this machine the connector is CPU bound, and pushdown saves decoding and
data transfer more than I/O.

### 5.3 Schema pruning

For schema pruning we read all seven variables with `mergeVariables` (49 files, 10 columns) and compute the same
`avg(t2m)` with three schemas: the inferred one, the three dimensions plus `t2m`, and `time` plus `t2m`.

*Table 2: Schema pruning on the merged seven-variable dataset (pushdown on).*

| Query | Schema | Columns | Files opened | Median (s) |
| --- | --- | ---: | ---: | ---: |
| US box (all 168 h) | all columns | 10 | 49 | 2.00 |
| US box (all 168 h) | dimensions + t2m | 4 | 7 | 1.32 |
| One day (global) | all columns | 10 | 7 | 2.66 |
| One day (global) | dimensions + t2m | 4 | 1 | 1.48 |
| One day (global) | time + t2m | 2 | 1 | 1.31 |
| No filter (full scan) | all columns | 10 | 49 | 14.06 |
| No filter (full scan) | dimensions + t2m | 4 | 7 | 6.85 |
| No filter (full scan) | time + t2m | 2 | 7 | 5.86 |

Without pruning the reader decodes and ships all seven variables although the query uses one. Naming only the needed
columns cuts the full scan from 14.06 to 6.85 s (2.1x) and, by also dropping the latitude and longitude columns, to
5.86 s (2.4x). Pruning composes with pushdown: for one global day, pushdown limits the read to one day's files and
pruning to one of the seven variables, so one file is opened instead of seven. Comparing Table 2 with Table 1 also
shows the cost of `mergeVariables` itself: with the same columns, the one-day query takes 1.48 s on the merged
dataset and 1.05 s on the `t2m` files alone, because the planner opens all 49 file headers and hashes their
coordinates to group them.

### 5.4 Scalability and partition size

*Table 3: Scaling with cores (`chunkSize=6`).*

| Query | 1 core (s) | 2 cores (s) | 4 cores (s) | Speed-up at 4 |
| --- | ---: | ---: | ---: | ---: |
| No filter (full scan) | 23.81 | 11.40 | 6.93 | 3.4x |
| US box (all 168 h) | 2.44 | 1.37 | 1.30 | 1.9x |

*Table 4: Partition size for the full scan on 4 cores.*

| chunkSize (h) | Partitions | Median (s) |
| ---: | ---: | ---: |
| 24 | 7 | 6.62 |
| 12 | 14 | 6.31 |
| 6 | 28 | 6.16 |
| 3 | 56 | 6.93 |
| 1 | 168 | 9.75 |

The full scan scales near-linearly to two cores and reaches 3.4x on four, or 25 million rows per second. The
regional query is dominated by fixed planning and scheduling costs and stops improving at two cores. Partition size
has a broad optimum: 6 to 24 hours per partition (7 to 28 partitions on 4 cores) are within 0.5 s of each other,
while one-hour partitions add 58% from per-task overhead.

### 5.5 End-to-end: ERA5 daily aggregates

`example/era5/era5_daily.py` reproduces the nine bands of Earth Engine's `ECMWF/ERA5/DAILY` (daily mean, minimum and
maximum 2 m temperature, mean dewpoint, total precipitation, mean surface and sea-level pressure, mean 10 m wind
components) from the hourly files. It reads the seven variables with `mergeVariables`, pushes an optional bounding
box, groups by date and grid point, and writes Parquet.

*Table 5: Daily aggregation of one week of hourly ERA5 (7 variables in, 9 bands out).*

| Region | Output rows | Median (s) |
| --- | ---: | ---: |
| Contiguous US box | 170,387 | 3.66 |
| Global | 7,267,680 | 46.05 |

The global run aggregates 1.22 billion hourly values into 7.27 million daily grid-point rows in 46 s on four cores.
With the US box pushed down, the same pipeline takes 3.7 s.

### 5.6 Comparison with direct array access

To place the connector's overhead, we ran the point, region and full-scan computations with netCDF4 and NumPy in a
single Python process, reading the same slabs and averaging them without materializing rows.

*Table 6: Single-process netCDF4 + NumPy versus the connector (4 cores, pushdown on).*

| Query | netCDF4 + NumPy, warm (s) | cold (s) | Connector, warm (s) |
| --- | ---: | ---: | ---: |
| Point (1 grid point, 168 h) | 0.02 | 0.20 | 1.09 |
| US box (all 168 h) | 0.03 | 0.12 | 0.88 |
| No filter (full scan) | 1.33 | 1.50 | 6.62 |

Direct array code is 5x faster for the full scan and far faster for small selections. The difference is the price of
the relational view: every grid point becomes a row with its coordinates, crosses from Python to the JVM as Arrow,
and passes through Spark's scheduler. The connector pays it to make the data available to arbitrary SQL (joins with
tabular data, group-bys over any key, writes to any Spark sink) and to scale out across a cluster, which a
single-process script does not do. The gap also marks where future work should go (Section 7).

### 5.7 Threats to validity

All measurements are on one 4-vCPU machine in Spark local mode, over one week of data that fits in memory; a cluster
adds network and storage effects we did not measure. We report medians of two or three runs, and run-to-run
variation was up to about 1 s on the full scans. The no-pushdown baseline is our own reader without `pushFilters`, not
another system.

## 6 Related Work

**Array processing on MapReduce and Spark.** SciHadoop [Buck et al. 2011] ran Hadoop jobs over NetCDF with logical
array-based splits and pushed array subsetting into input formats. SciSpark [Palamuttam et al. 2015] loaded NetCDF and
HDF into Spark RDDs of arrays for weather event detection, and ClimateSpark [Hu et al. 2018] added a spatiotemporal
index over chunks of array files in HDFS. These systems expose arrays as arrays and are programmed through RDDs; our
connector instead exposes a relational view to Spark SQL and relies on the Data Source API's pushdown contract rather
than a custom index. Apache Sedona and GeoTrellis process rasters in Spark, mostly from GeoTIFF.

**Array databases.** SciDB [Stonebraker et al. 2011], RasDaMan [Baumann et al. 1998] and TileDB [Papadopoulos et al.
2016] store multidimensional arrays natively with chunking and array query languages. They offer richer array
operators and storage control, but require loading data into their storage; we query the files where the archive
publishes them.

**Python array ecosystems.** Xarray [Hoyer and Hamman 2017] with Dask [Rocklin 2015] is the standard way to analyze
NetCDF in Python, and the Pangeo community has moved archives such as ERA5 to cloud-optimized Zarr (ARCO-ERA5 [Carver
and Merose 2023]). These tools are array-native and excellent for array computations; our work targets users whose
pipelines and data are already in Spark SQL.

**Data skipping and projection in file formats.** Columnar formats such as Parquet and ORC store min/max statistics
per row group and let engines skip data and read only required columns; fine-grained partitioning for data skipping
[Sun et al. 2014] generalizes the idea. NetCDF has no such statistics, but its coordinate variables play the same
role exactly: they are sorted, small and dense, so a filter on a coordinate translates into an index range without
any approximation.

**Converting to analysis-ready formats.** A common alternative is to convert NetCDF to Parquet, Delta or Zarr once and
query the copy. Conversion amortizes decoding costs over many queries but duplicates storage and lags behind updates;
the connector supports both styles, since Spark can write its output to any of these formats.

## 7 Conclusion

We presented a NetCDF connector for Spark SQL built with the PySpark Python Data Source API. It defines a table view of
NetCDF arrays and maps the parts of a Spark query that concern the array layout onto it: conjunctive filters on
dimension columns become per-file hyperslabs, a user-supplied schema prunes variables and coordinate columns, and
files that store one variable each are joined on their grid without a shuffle. On a week of hourly ERA5 data,
pushdown speeds up selective queries by 6.5x to 30.6x, pruning speeds up single-variable queries over a
seven-variable dataset by 1.5x to 2.4x, and the full ERA5 daily aggregation runs in 46 s on four cores.

The experiments also show the limits of a pure-Python connector. Fixed planning cost puts a floor of about a second
under selective queries, and row materialization makes full scans 5x slower than direct array code. Future work
includes caching coordinate metadata on the driver, partitioning along any dimension, reading remote objects (S3,
GCS) and Zarr stores directly, exposing statistics so Spark can push aggregates, and contributing column pruning to
the Python Data Source API itself.

## References

*To verify and format for the target venue.*

- Armbrust, M., et al. 2015. Spark SQL: Relational Data Processing in Spark. SIGMOD.
- Baumann, P., et al. 1998. The Multidimensional Database System RasDaMan. SIGMOD.
- Buck, J. B., et al. 2011. SciHadoop: Array-based Query Processing in Hadoop. SC.
- Carver, R. W., and Merose, A. 2023. ARCO-ERA5: An Analysis-Ready Cloud-Optimized Reanalysis Dataset. AMS Annual
  Meeting.
- Gorelick, N., et al. 2017. Google Earth Engine: Planetary-scale geospatial analysis for everyone. Remote Sensing of
  Environment 202.
- Hersbach, H., et al. 2020. The ERA5 global reanalysis. Quarterly Journal of the Royal Meteorological Society 146.
- Hoyer, S., and Hamman, J. 2017. xarray: N-D labeled Arrays and Datasets in Python. Journal of Open Research
  Software 5(1).
- Hu, F., et al. 2018. ClimateSpark: An in-memory distributed computing framework for big climate data analytics.
  Computers & Geosciences 115.
- Palamuttam, R., et al. 2015. SciSpark: Applying in-memory distributed computing to weather event detection and
  tracking. IEEE Big Data.
- Papadopoulos, S., et al. 2016. The TileDB Array Data Storage Manager. PVLDB 10(4).
- Rew, R., and Davis, G. 1990. NetCDF: An Interface for Scientific Data Access. IEEE Computer Graphics and
  Applications 10(4).
- Rocklin, M. 2015. Dask: Parallel Computation with Blocked algorithms and Task Scheduling. SciPy.
- Stonebraker, M., et al. 2011. The Architecture of SciDB. SSDBM.
- Sun, L., et al. 2014. Fine-grained Partitioning for Aggressive Data Skipping. SIGMOD.
- Zaharia, M., et al. 2012. Resilient Distributed Datasets: A Fault-Tolerant Abstraction for In-Memory Cluster
  Computing. NSDI.

ERA5 data: Generated using Copernicus Climate Change Service information (2020). Neither the European Commission nor
ECMWF is responsible for any use of this information.
