"""NetCDF data source for Apache Spark, built on the PySpark Python Data Source API.

Usage::

    from netcdf_spark import NetCDFDataSource

    spark.dataSource.register(NetCDFDataSource)
    df = spark.read.format("netcdf").load("path/to/file.nc")
"""

from .datasource import NetCDFDataSource, NetCDFReader, NetCDFScanReader
from .options import NetCDFOptions, parse_options
from .partitions import NetCDFPartition
from .schema import Layout, SchemaError, infer_layout, prune_layout

__version__ = "0.1.0"

__all__ = [
    "Layout",
    "NetCDFDataSource",
    "NetCDFOptions",
    "NetCDFPartition",
    "NetCDFReader",
    "NetCDFScanReader",
    "SchemaError",
    "infer_layout",
    "parse_options",
    "prune_layout",
    "register",
]


def register(spark) -> None:
    """Register the ``netcdf`` format with a SparkSession."""
    spark.dataSource.register(NetCDFDataSource)
