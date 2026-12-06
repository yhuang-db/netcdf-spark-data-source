import numpy as np
import pyarrow as pa
import pytest
from pyspark.sql.types import (
    BooleanType,
    ByteType,
    DoubleType,
    FloatType,
    IntegerType,
    LongType,
    ShortType,
    StringType,
    TimestampType,
)

from netcdf_spark.types import UnsupportedTypeError, numpy_to_spark, spark_to_arrow, spark_to_numpy


@pytest.mark.parametrize(
    "dtype, expected",
    [
        ("i1", ByteType()),
        ("i2", ShortType()),
        ("i4", IntegerType()),
        ("i8", LongType()),
        ("u1", ShortType()),
        ("u2", IntegerType()),
        ("u4", LongType()),
        ("u8", LongType()),
        ("f4", FloatType()),
        ("f8", DoubleType()),
        ("?", BooleanType()),
        ("U5", StringType()),
        ("O", StringType()),
    ],
)
def test_numpy_to_spark(dtype, expected):
    assert numpy_to_spark(np.dtype(dtype)) == expected


def test_python_str_is_string():
    assert numpy_to_spark(str) == StringType()


def test_unsupported_numpy_type():
    with pytest.raises(UnsupportedTypeError):
        numpy_to_spark(np.dtype("c16"))


def test_unsigned_widening_keeps_values():
    # uint8 255 must still be 255 after the cast used by the reader.
    values = np.array([0, 255], dtype="u1")
    np_type = spark_to_numpy(numpy_to_spark(values.dtype))
    assert values.astype(np_type).tolist() == [0, 255]


@pytest.mark.parametrize(
    "spark_type, arrow_type",
    [
        (ByteType(), pa.int8()),
        (ShortType(), pa.int16()),
        (IntegerType(), pa.int32()),
        (LongType(), pa.int64()),
        (FloatType(), pa.float32()),
        (DoubleType(), pa.float64()),
        (BooleanType(), pa.bool_()),
        (StringType(), pa.string()),
        (TimestampType(), pa.timestamp("us", tz="UTC")),
    ],
)
def test_spark_to_arrow(spark_type, arrow_type):
    assert spark_to_arrow(spark_type) == arrow_type


def test_spark_to_numpy_non_numeric():
    assert spark_to_numpy(StringType()) is None
    assert spark_to_numpy(TimestampType()) is None
