# netcdf-spark-data-source

A Spark connector for reading [NetCDF](https://www.unidata.ucar.edu/software/netcdf/) files, built on the
[PySpark Python Data Source API](https://spark.apache.org/docs/latest/api/python/tutorial/sql/python_data_source.html).

## Goal

Let Spark users load NetCDF datasets (climate, weather, oceanographic and other gridded scientific data)
directly into Spark DataFrames with a familiar API:

```python
from netcdf_spark import NetCDFDataSource

spark.dataSource.register(NetCDFDataSource)

df = spark.read.format("netcdf").load("path/to/data.nc")
```

## Status

Early development. Planned scope:

- Read NetCDF (classic and NetCDF-4/HDF5) files with the Python Data Source API
- Infer a Spark schema from NetCDF dimensions and variables
- Flatten multi-dimensional variables into rows (one row per coordinate tuple)
- Partition reads across files and along dimensions for parallelism
- Support variable selection and simple filter pushdown

## Requirements

- Apache Spark 4.0+ (PySpark with the Python Data Source API)
- Python 3.10+

## License

TBD
