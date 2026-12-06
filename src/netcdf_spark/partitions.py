"""Splitting NetCDF files into Spark input partitions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from pyspark.sql.datasource import InputPartition

Range = Tuple[int, int]


@dataclass(frozen=True)
class NetCDFPartition(InputPartition):
    """A hyperslab of one NetCDF file.

    Attributes:
        path: The NetCDF file.
        ranges: ``(start, stop)`` index range for each dimension, in layout order.
    """

    path: str
    ranges: Tuple[Range, ...]

    @property
    def num_rows(self) -> int:
        count = 1
        for start, stop in self.ranges:
            count *= max(stop - start, 0)
        return count


def split_ranges(
    path: str, ranges: Sequence[Range], chunk_size: Optional[int]
) -> List[NetCDFPartition]:
    """Split a file's ``ranges`` into partitions along the first dimension.

    Empty selections produce no partitions. Without ``chunk_size`` the whole
    selection is one partition.
    """
    ranges = tuple((int(a), int(b)) for a, b in ranges)
    if any(stop <= start for start, stop in ranges):
        return []
    if not ranges or chunk_size is None:
        return [NetCDFPartition(path, ranges)]

    first_start, first_stop = ranges[0]
    rest = ranges[1:]
    return [
        NetCDFPartition(path, ((start, min(start + chunk_size, first_stop)),) + rest)
        for start in range(first_start, first_stop, chunk_size)
    ]
