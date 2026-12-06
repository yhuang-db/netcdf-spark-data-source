"""Reading one partition of a NetCDF file into Arrow record batches."""

from __future__ import annotations

from typing import Iterator, List, Optional

import netCDF4
import numpy as np
import pyarrow as pa

from .options import NetCDFOptions
from .partitions import NetCDFPartition
from .schema import Column, Layout
from .types import spark_to_arrow, spark_to_numpy


def decode_cf_times(values: np.ndarray, var) -> np.ndarray:
    """Convert numeric CF time values to ``datetime64[us]``.

    ``values`` may be a masked array; masked entries become ``NaT``.
    """
    mask = np.ma.getmaskarray(values)
    raw = np.ma.filled(np.ma.asarray(values).astype("float64"), 0.0)
    calendar = getattr(var, "calendar", "standard")
    dates = netCDF4.num2date(
        raw,
        units=var.units,
        calendar=calendar,
        only_use_cftime_datetimes=False,
        only_use_python_datetimes=True,
    )
    result = np.asarray(dates, dtype="datetime64[us]")
    if mask.any():
        result = result.copy()
        result[mask] = np.datetime64("NaT", "us")
    return result


def to_arrow(values, column: Column) -> pa.Array:
    """Build the Arrow array for a column from (possibly masked) NumPy values."""
    arrow_type = spark_to_arrow(column.data_type)
    mask = np.ma.getmaskarray(values) if np.ma.isMaskedArray(values) else None
    if mask is not None and not mask.any():
        mask = None

    if column.is_time:
        times = values  # already datetime64[us]
        nat = np.isnat(times)
        return pa.array(times, type=pa.timestamp("us"), mask=nat if nat.any() else None).cast(arrow_type)

    np_type = spark_to_numpy(column.data_type)
    if np_type is None:
        # Strings: netCDF4 returns object arrays of str.
        data = np.ma.filled(values, None) if mask is not None else np.asarray(values)
        items = [None if (mask is not None and mask[i]) else data[i] for i in range(len(data))]
        return pa.array(items, type=arrow_type)

    data = np.ma.getdata(values).astype(np_type, copy=False)
    if np.issubdtype(np_type, np.floating):
        # NaN in a float variable means "no data" for most NetCDF producers.
        nan = np.isnan(data)
        if nan.any():
            mask = nan if mask is None else (mask | nan)
    return pa.array(data, type=arrow_type, mask=mask)


def dimension_values(ds, column: Column, start: int, stop: int):
    """Values of a dimension column for indices ``start:stop``."""
    if not column.has_coordinate:
        return np.arange(start, stop, dtype=np.int64)
    var = ds.variables[column.source]
    values = var[start:stop]
    if column.is_time:
        return decode_cf_times(values, var)
    return values


def read_partition(
    partition: NetCDFPartition, layout: Layout, options: NetCDFOptions
) -> Iterator[pa.RecordBatch]:
    """Yield the rows of a partition as Arrow record batches.

    Rows are in C order (last dimension varies fastest).
    """
    if partition.num_rows == 0:
        return
    shape = tuple(stop - start for start, stop in partition.ranges)
    slices = tuple(slice(start, stop) for start, stop in partition.ranges)

    with netCDF4.Dataset(partition.path, "r") as ds:
        ds.set_auto_maskandscale(options.mask_and_scale)
        arrays: List[pa.Array] = []
        names: List[str] = []

        dim_columns = layout.dimension_columns
        for axis, column in enumerate(dim_columns):
            start, stop = partition.ranges[axis]
            coords = dimension_values(ds, column, start, stop)
            expand = [1] * len(shape)
            expand[axis] = shape[axis]
            if np.ma.isMaskedArray(coords):
                mask = np.broadcast_to(np.ma.getmaskarray(coords).reshape(expand), shape).ravel()
                data = np.broadcast_to(np.ma.getdata(coords).reshape(expand), shape).ravel()
                flat = np.ma.MaskedArray(data, mask=mask)
            else:
                flat = np.broadcast_to(np.asarray(coords).reshape(expand), shape).ravel()
            arrays.append(to_arrow(flat, column))
            names.append(column.name)

        for column in layout.variable_columns:
            var = ds.variables[column.source]
            values = var[slices]
            if column.is_time:
                values = decode_cf_times(values, var)
            arrays.append(to_arrow(_ravel(values), column))
            names.append(column.name)

        for column in layout.columns:
            if column.kind == "file":
                arrays.append(pa.array([partition.path] * partition.num_rows, type=pa.string()))
                names.append(column.name)

    # Keep the column order of the layout.
    order = [names.index(c.name) for c in layout.columns]
    table = pa.Table.from_arrays([arrays[i] for i in order], names=[names[i] for i in order])
    yield from table.to_batches(max_chunksize=options.batch_size)


def _ravel(values) -> Optional[np.ndarray]:
    if np.ma.isMaskedArray(values):
        return np.ma.ravel(values)
    return np.ravel(np.asarray(values))
