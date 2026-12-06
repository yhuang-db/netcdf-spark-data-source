"""The ``netcdf`` PySpark data source."""

from __future__ import annotations

from typing import Iterator, List, Sequence

import netCDF4
import pyarrow as pa
from pyspark.sql.datasource import DataSource, DataSourceReader, InputPartition
from pyspark.sql.types import StructType

from .options import NetCDFOptions, parse_options
from .partitions import NetCDFPartition, split_ranges
from .reader import read_partition
from .schema import Layout, check_compatible, infer_layout


def _infer(options: NetCDFOptions) -> Layout:
    with netCDF4.Dataset(options.paths[0], "r") as ds:
        return infer_layout(ds, options)


class NetCDFDataSource(DataSource):
    """Read NetCDF files as a Spark DataFrame.

    Register it once per session, then read with the ``netcdf`` format::

        spark.dataSource.register(NetCDFDataSource)
        df = spark.read.format("netcdf").option("variables", "air").load("data/*.nc")

    Each row is one point of the variables' grid: one column per dimension
    (coordinate value or index) and one per variable.
    """

    @classmethod
    def name(cls) -> str:
        return "netcdf"

    def _options(self) -> NetCDFOptions:
        return parse_options(self.options)

    def schema(self) -> StructType:
        return _infer(self._options()).to_struct_type()

    def reader(self, schema: StructType) -> "NetCDFReader":
        return NetCDFReader(self._options(), schema)


class NetCDFReader(DataSourceReader):
    """Plans partitions on the driver and reads them on executors."""

    def __init__(self, options: NetCDFOptions, schema: StructType):
        self.options = options
        self.layout = _infer(options)
        expected = self.layout.to_struct_type()
        if [f.name for f in schema.fields] != [f.name for f in expected.fields]:
            raise ValueError(
                "A user-specified schema is not supported by the netcdf data source; "
                f"the inferred schema is {expected.simpleString()}"
            )

    def _file_ranges(self, ds) -> Sequence[tuple]:
        return [(0, len(ds.dimensions[dim])) for dim in self.layout.dimensions]

    def partitions(self) -> List[InputPartition]:
        result: List[InputPartition] = []
        for path in self.options.paths:
            with netCDF4.Dataset(path, "r") as ds:
                check_compatible(ds, self.layout, path)
                ranges = self._file_ranges(ds)
            result.extend(split_ranges(path, ranges, self.options.chunk_size))
        if not result:
            # Spark needs at least one partition; an empty one yields no rows.
            empty = tuple((0, 0) for _ in self.layout.dimensions)
            result.append(NetCDFPartition(self.options.paths[0], empty))
        return result

    def read(self, partition: NetCDFPartition) -> Iterator[pa.RecordBatch]:
        yield from read_partition(partition, self.layout, self.options)
