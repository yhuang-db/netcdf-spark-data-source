"""The ``netcdf`` PySpark data source."""

from __future__ import annotations

from typing import Iterable, Iterator, List, Sequence

import netCDF4
import pyarrow as pa
from pyspark.sql.datasource import DataSource, DataSourceReader, Filter, InputPartition
from pyspark.sql.types import StructType

from .filters import dimension_range, supported_filters
from .options import NetCDFOptions, parse_options
from .partitions import NetCDFPartition, split_ranges
from .reader import dimension_values, read_partition
from .schema import Layout, check_compatible, infer_layout, prune_layout


def _infer(options: NetCDFOptions) -> Layout:
    with netCDF4.Dataset(options.paths[0], "r") as ds:
        return infer_layout(ds, options)


def _layout_for(options: NetCDFOptions, schema: StructType) -> Layout:
    """The layout to read for the schema Spark passes to ``reader()``.

    That is the inferred layout, unless the user gave a schema with
    ``spark.read.schema(...)``: then only its columns are read.
    """
    with netCDF4.Dataset(options.paths[0], "r") as ds:
        full = infer_layout(ds, options)
        if full.to_struct_type() == schema:
            return full
        return prune_layout(ds, options, schema)


class NetCDFDataSource(DataSource):
    """Read NetCDF files as a Spark DataFrame.

    Register it once per session, then read with the ``netcdf`` format::

        spark.dataSource.register(NetCDFDataSource)
        df = spark.read.format("netcdf").option("variables", "air").load("data/*.nc")

    Each row is one point of the variables' grid: one column per dimension
    (coordinate value or index) and one per variable. Pass a schema with a
    subset of these columns (``spark.read.schema(...)``) to read only them.
    """

    @classmethod
    def name(cls) -> str:
        return "netcdf"

    def _options(self) -> NetCDFOptions:
        return parse_options(self.options)

    def schema(self) -> StructType:
        return _infer(self._options()).to_struct_type()

    def reader(self, schema: StructType) -> "NetCDFScanReader":
        options = self._options()
        if options.filter_pushdown:
            return NetCDFReader(options, schema)
        return NetCDFScanReader(options, schema)


class NetCDFScanReader(DataSourceReader):
    """Plans partitions on the driver and reads them on executors.

    This reader does not implement ``pushFilters``, so it also works when
    ``spark.sql.python.filterPushdown.enabled`` is off (Spark refuses a reader
    that implements it in that case). Every file is read in full.
    """

    def __init__(self, options: NetCDFOptions, schema: StructType):
        self.options = options
        self.layout = _layout_for(options, schema)
        self.pushed_filters: List[Filter] = []

    def _file_ranges(self, ds) -> Sequence[tuple]:
        ranges = []
        for dim, column in zip(self.layout.dimensions, self.layout.dimension_columns):
            size = len(ds.dimensions[dim])
            if not self.pushed_filters:
                ranges.append((0, size))
                continue
            coords = dimension_values(ds, column, 0, size)
            ranges.append(dimension_range(coords, column, self.pushed_filters))
        return ranges

    def partitions(self) -> List[InputPartition]:
        result: List[InputPartition] = []
        for path in self.options.paths:
            with netCDF4.Dataset(path, "r") as ds:
                ds.set_auto_maskandscale(self.options.mask_and_scale)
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


class NetCDFReader(NetCDFScanReader):
    """The default reader: it also uses pushed filters to skip slices."""

    def pushFilters(self, filters: List[Filter]) -> Iterable[Filter]:
        """Use filters on dimension columns to skip reading non-matching indices.

        Every filter is still returned, so Spark re-checks it on the rows read:
        pruning is by index range and may keep a few non-matching rows.
        """
        self.pushed_filters = supported_filters(filters, self.layout)
        return filters
