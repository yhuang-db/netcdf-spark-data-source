"""Filter pushdown on dimension columns.

Filters on dimension columns (``time``, ``lat``, ...) are turned into index
ranges, so only the matching hyperslab of each file is read. The range per
dimension is the smallest one holding every matching index; Spark still
evaluates the filters afterwards, so the result is always exact.
"""

from __future__ import annotations

import datetime as dt
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from pyspark.sql.datasource import (
    EqualTo,
    Filter,
    GreaterThan,
    GreaterThanOrEqual,
    In,
    LessThan,
    LessThanOrEqual,
)

from .schema import Column, Layout

_COMPARISONS = (EqualTo, GreaterThan, GreaterThanOrEqual, LessThan, LessThanOrEqual, In)


def _column_name(f: Filter) -> Optional[str]:
    path = getattr(f, "attribute", None)
    if not path or len(path) != 1:
        return None
    return path[0]


def _to_datetime64(value) -> Optional[np.datetime64]:
    """Convert a timestamp filter value to a UTC ``datetime64[us]``."""
    if isinstance(value, dt.datetime):
        if value.tzinfo is not None:
            value = value.astimezone(dt.timezone.utc).replace(tzinfo=None)
        return np.datetime64(value, "us")
    return None


def _comparable(value, column: Column):
    """Turn a filter value into something comparable with the column's NumPy values."""
    if value is None:
        return None
    if column.is_time:
        return _to_datetime64(value)
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    return None


def supported_filters(filters: Sequence[Filter], layout: Layout) -> List[Filter]:
    """The filters that can narrow the index range of a dimension."""
    dims: Dict[str, Column] = {c.name: c for c in layout.dimension_columns}
    result = []
    for f in filters:
        if not isinstance(f, _COMPARISONS):
            continue
        column = dims.get(_column_name(f))
        if column is None:
            continue
        values = f.value if isinstance(f, In) else (f.value,)
        if values and all(_comparable(v, column) is not None for v in values):
            result.append(f)
    return result


def _match(values: np.ndarray, f: Filter, column: Column) -> np.ndarray:
    if isinstance(f, In):
        mask = np.zeros(values.shape, dtype=bool)
        for v in f.value:
            mask |= values == _comparable(v, column)
        return mask
    target = _comparable(f.value, column)
    if isinstance(f, EqualTo):
        return values == target
    if isinstance(f, GreaterThan):
        return values > target
    if isinstance(f, GreaterThanOrEqual):
        return values >= target
    if isinstance(f, LessThan):
        return values < target
    return values <= target  # LessThanOrEqual


def _comparable_values(coords, column: Column) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(values, valid)`` for a dimension's coordinate values."""
    valid = ~np.ma.getmaskarray(coords)
    data = np.ma.getdata(coords)
    if column.is_time:
        values = np.asarray(data, dtype="datetime64[us]")
        valid &= ~np.isnat(values)
    else:
        values = np.asarray(data, dtype="float64")
        valid &= ~np.isnan(values)
    return values, valid


def dimension_range(coords, column: Column, filters: Sequence[Filter]) -> Tuple[int, int]:
    """Index range ``(start, stop)`` of a dimension that can match ``filters``.

    ``coords`` holds the dimension's values (coordinate values or indices,
    times already decoded to ``datetime64``). Returns ``(0, 0)`` when nothing
    can match.
    """
    size = len(coords)
    relevant = [f for f in filters if _column_name(f) == column.name]
    if not relevant:
        return (0, size)
    values, mask = _comparable_values(coords, column)
    for f in relevant:
        mask &= _match(values, f, column)
    hits = np.flatnonzero(mask)
    if hits.size == 0:
        return (0, 0)
    return (int(hits[0]), int(hits[-1]) + 1)
