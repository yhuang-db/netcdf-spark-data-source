"""Mapping between NetCDF (NumPy) types, Spark SQL types and Arrow types."""

from __future__ import annotations

from typing import Any

import numpy as np
import pyarrow as pa
from pyspark.sql.types import (
    BooleanType,
    ByteType,
    DataType,
    DoubleType,
    FloatType,
    IntegerType,
    LongType,
    ShortType,
    StringType,
    TimestampType,
)


class UnsupportedTypeError(TypeError):
    """Raised when a NetCDF variable has a type Spark cannot represent."""


_SIGNED_INT_TYPES = {1: ByteType(), 2: ShortType(), 4: IntegerType(), 8: LongType()}
# Unsigned integers are widened to the next signed type so no value overflows.
# uint64 has no wider signed type and is read as LongType.
_UNSIGNED_INT_TYPES = {1: ShortType(), 2: IntegerType(), 4: LongType(), 8: LongType()}


def numpy_to_spark(dtype: Any) -> DataType:
    """Return the Spark SQL type used for a NetCDF variable of the given dtype.

    ``dtype`` can be a NumPy dtype or ``str`` (netCDF4 reports variable-length
    string variables with the Python ``str`` type).
    """
    if dtype is str:
        return StringType()
    dt = np.dtype(dtype)
    if dt.kind == "b":
        return BooleanType()
    if dt.kind == "i":
        return _SIGNED_INT_TYPES[dt.itemsize]
    if dt.kind == "u":
        return _UNSIGNED_INT_TYPES[dt.itemsize]
    if dt.kind == "f":
        return FloatType() if dt.itemsize <= 4 else DoubleType()
    if dt.kind in ("U", "O"):
        return StringType()
    raise UnsupportedTypeError(f"NetCDF type {dt} is not supported")


def spark_to_arrow(data_type: DataType) -> pa.DataType:
    """Return the Arrow type Spark expects for a Spark SQL type in Arrow batches."""
    mapping = {
        BooleanType: pa.bool_(),
        ByteType: pa.int8(),
        ShortType: pa.int16(),
        IntegerType: pa.int32(),
        LongType: pa.int64(),
        FloatType: pa.float32(),
        DoubleType: pa.float64(),
        StringType: pa.string(),
        TimestampType: pa.timestamp("us", tz="UTC"),
    }
    try:
        return mapping[type(data_type)]
    except KeyError:
        raise UnsupportedTypeError(f"Spark type {data_type} is not supported") from None


def spark_to_numpy(data_type: DataType) -> np.dtype | None:
    """Return the NumPy dtype values are cast to before building Arrow arrays.

    Returns ``None`` for types that are not plain numeric (strings, timestamps).
    """
    mapping = {
        BooleanType: np.bool_,
        ByteType: np.int8,
        ShortType: np.int16,
        IntegerType: np.int32,
        LongType: np.int64,
        FloatType: np.float32,
        DoubleType: np.float64,
    }
    np_type = mapping.get(type(data_type))
    return None if np_type is None else np.dtype(np_type)
