"""Schema inference: how a NetCDF file is laid out as a Spark table.

A NetCDF variable with dimensions ``(time, lat, lon)`` becomes one row per
``(time, lat, lon)`` index tuple. The table has one column per dimension,
holding the coordinate value (or the integer index when the dimension has no
coordinate variable), followed by one column per selected data variable.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional, Sequence, Tuple

import numpy as np

from pyspark.sql.types import DataType, LongType, StringType, StructField, StructType, TimestampType

from .options import NetCDFOptions
from .types import UnsupportedTypeError, numpy_to_spark

# Calendars whose dates are proleptic Gregorian and so map onto Spark timestamps.
STANDARD_CALENDARS = frozenset({"standard", "gregorian", "proleptic_gregorian"})


class SchemaError(ValueError):
    """Raised when a NetCDF file cannot be read as a table."""


@dataclass(frozen=True)
class Column:
    """One output column.

    Attributes:
        name: Column name in the DataFrame.
        kind: ``"dimension"``, ``"variable"`` or ``"file"``.
        source: The dimension or variable it comes from (empty for ``"file"``).
        data_type: Spark SQL type of the column.
        has_coordinate: For dimensions, whether a coordinate variable supplies
            the values (otherwise the integer index is used).
        is_time: Whether values are decoded from CF time units to timestamps.
    """

    name: str
    kind: str
    source: str
    data_type: DataType
    has_coordinate: bool = False
    is_time: bool = False


@dataclass(frozen=True)
class Layout:
    """The table layout shared by every file of a read.

    Attributes:
        dimensions: Dimensions of the selected variables, in file order.
        variables: Variables that are read (only those in ``columns``).
        columns: Output columns, in output order.
        axes: One column per entry of ``dimensions``, whether or not it is an
            output column. Planning and slicing use it; after schema pruning a
            dimension can be sliced without being materialized.
    """

    dimensions: Tuple[str, ...]
    variables: Tuple[str, ...]
    columns: Tuple[Column, ...]
    axes: Tuple[Column, ...] = ()

    @property
    def dimension_columns(self) -> Tuple[Column, ...]:
        """One column per dimension, in dimension order (output or not)."""
        if self.axes:
            return self.axes
        return tuple(c for c in self.columns if c.kind == "dimension")

    @property
    def output_names(self) -> Tuple[str, ...]:
        return tuple(c.name for c in self.columns)

    @property
    def variable_columns(self) -> Tuple[Column, ...]:
        return tuple(c for c in self.columns if c.kind == "variable")

    def to_struct_type(self) -> StructType:
        return StructType([StructField(c.name, c.data_type, nullable=True) for c in self.columns])


def is_coordinate(ds, name: str) -> bool:
    """A coordinate variable is a 1-D variable named after its own dimension."""
    var = ds.variables.get(name)
    return var is not None and tuple(var.dimensions) == (name,)


def is_cf_time(var) -> bool:
    """Whether a variable holds CF time values on a calendar Spark can represent."""
    units = getattr(var, "units", None)
    if not isinstance(units, str) or " since " not in units:
        return False
    calendar = str(getattr(var, "calendar", "standard")).lower()
    return calendar in STANDARD_CALENDARS


def _is_readable(var) -> bool:
    try:
        numpy_to_spark(var.dtype)
    except (UnsupportedTypeError, TypeError, KeyError):
        return False
    return True


def default_variables(ds) -> Tuple[str, ...]:
    """Pick the data variables to read when the user does not name any.

    Data variables are the non-coordinate variables with at least one
    dimension and a supported type. The dimensions of the variable with the
    most dimensions (ties broken by size, then file order) win, and every data
    variable with exactly those dimensions is selected.
    """
    candidates = [
        name
        for name, var in ds.variables.items()
        if not is_coordinate(ds, name) and var.ndim > 0 and _is_readable(var)
    ]
    if not candidates:
        raise SchemaError("The NetCDF file has no data variables that can be read")

    def rank(name):
        var = ds.variables[name]
        return (var.ndim, var.size)

    best = max(candidates, key=rank)
    dims = tuple(ds.variables[best].dimensions)
    return tuple(n for n in candidates if tuple(ds.variables[n].dimensions) == dims)


def _check_variables(ds, names: Sequence[str]) -> Tuple[str, ...]:
    missing = [n for n in names if n not in ds.variables]
    if missing:
        available = ", ".join(ds.variables)
        raise SchemaError(f"Variables not found: {', '.join(missing)}. Available: {available}")
    dims = tuple(ds.variables[names[0]].dimensions)
    if not dims:
        raise SchemaError(f"Variable '{names[0]}' is a scalar; pick variables with dimensions")
    for name in names[1:]:
        other = tuple(ds.variables[name].dimensions)
        if other != dims:
            raise SchemaError(
                f"All variables must share dimensions: '{names[0]}' has {dims} but '{name}' has {other}"
            )
    for name in names:
        if not _is_readable(ds.variables[name]):
            raise SchemaError(f"Variable '{name}' has unsupported type {ds.variables[name].dtype}")
    return tuple(names)


def infer_layout(ds, options: NetCDFOptions) -> Layout:
    """Infer the table layout of an open ``netCDF4.Dataset``."""
    if options.variables:
        variables = _check_variables(ds, options.variables)
    else:
        variables = default_variables(ds)
    dimensions = tuple(ds.variables[variables[0]].dimensions)

    columns = []
    for dim in dimensions:
        if is_coordinate(ds, dim) and _is_readable(ds.variables[dim]):
            coord = ds.variables[dim]
            is_time = options.decode_times and is_cf_time(coord)
            data_type = TimestampType() if is_time else numpy_to_spark(coord.dtype)
            columns.append(Column(dim, "dimension", dim, data_type, has_coordinate=True, is_time=is_time))
        else:
            columns.append(Column(dim, "dimension", dim, LongType()))

    for name in variables:
        var = ds.variables[name]
        is_time = options.decode_times and is_cf_time(var)
        data_type = TimestampType() if is_time else _variable_type(var, options)
        columns.append(Column(name, "variable", name, data_type, is_time=is_time))

    if options.include_file_path:
        columns.append(Column(options.file_path_column, "file", "", StringType()))

    names = [c.name for c in columns]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise SchemaError(f"Duplicate column names: {', '.join(duplicates)}")

    axes = tuple(c for c in columns if c.kind == "dimension")
    return Layout(dimensions=dimensions, variables=variables, columns=tuple(columns), axes=axes)


def prune_layout(ds, options: NetCDFOptions, schema: StructType) -> Layout:
    """Layout restricted to the columns of a user-specified ``schema``.

    The PySpark Data Source API does not push the columns a query needs into
    the reader, so schema pruning is driven by the schema the user passes to
    ``spark.read.schema(...)``. Each of its fields must be a column the file
    would produce, with the same type. Variables that are not named are not
    read at all, and dimension columns that are not named are not
    materialized (their dimensions are still iterated, so the row count is
    unchanged).

    When the ``variables`` option is not set, the variables named in the
    schema are the ones selected.
    """
    names = [f.name for f in schema.fields]
    if not names:
        raise SchemaError("The user-specified schema has no columns")
    if options.variables is None:
        wanted = tuple(
            n for n in names if n in ds.variables and not is_coordinate(ds, n) and ds.variables[n].ndim > 0
        )
        if wanted:
            options = replace(options, variables=wanted)
    full = infer_layout(ds, options)

    by_name = {c.name: c for c in full.columns}
    kept = []
    for field in schema.fields:
        column = by_name.get(field.name)
        if column is None:
            available = ", ".join(f"{c.name} {c.data_type.simpleString()}" for c in full.columns)
            raise SchemaError(f"Column '{field.name}' is not in the file. Available columns: {available}")
        if field.dataType != column.data_type:
            raise SchemaError(
                f"Column '{field.name}' has type {column.data_type.simpleString()} in the file, "
                f"but the schema says {field.dataType.simpleString()}"
            )
        kept.append(column)
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise SchemaError(f"Duplicate column names in the schema: {', '.join(duplicates)}")

    variables = tuple(c.source for c in kept if c.kind == "variable")
    return Layout(dimensions=full.dimensions, variables=variables, columns=tuple(kept), axes=full.axes)


def _variable_type(var, options: NetCDFOptions) -> DataType:
    """Spark type of a data variable, accounting for packed (scaled) data.

    With ``maskAndScale`` on, a variable with ``scale_factor`` or ``add_offset``
    is unpacked to the type of those attributes (floating point).
    """
    if options.mask_and_scale:
        for attr in ("scale_factor", "add_offset"):
            if hasattr(var, attr):
                return numpy_to_spark(np.asarray(getattr(var, attr)).dtype)
    return numpy_to_spark(var.dtype)


def check_compatible(ds, layout: Layout, path: Optional[str] = None) -> None:
    """Raise if a file does not have the variables and dimensions of ``layout``."""
    where = f" in {path}" if path else ""
    for name in layout.variables:
        if name not in ds.variables:
            raise SchemaError(f"Variable '{name}' is missing{where}")
        dims = tuple(ds.variables[name].dimensions)
        if dims != layout.dimensions:
            raise SchemaError(f"Variable '{name}' has dimensions {dims}{where}, expected {layout.dimensions}")
