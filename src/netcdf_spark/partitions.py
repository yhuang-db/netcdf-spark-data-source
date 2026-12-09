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
        sources: ``(variable, path)`` pairs for variables stored in another
            file on the same grid (``mergeVariables``). Variables not listed
            are read from ``path``.
    """

    path: str
    ranges: Tuple[Range, ...]
    sources: Tuple[Tuple[str, str], ...] = ()

    def source_of(self, variable: str) -> str:
        """The file holding ``variable``."""
        for name, path in self.sources:
            if name == variable:
                return path
        return self.path

    @property
    def num_rows(self) -> int:
        count = 1
        for start, stop in self.ranges:
            count *= max(stop - start, 0)
        return count


def split_ranges(
    path: str,
    ranges: Sequence[Range],
    chunk_size: Optional[int],
    sources: Tuple[Tuple[str, str], ...] = (),
) -> List[NetCDFPartition]:
    """Split a file's ``ranges`` into partitions along the first dimension.

    Empty selections produce no partitions. Without ``chunk_size`` the whole
    selection is one partition.
    """
    ranges = tuple((int(a), int(b)) for a, b in ranges)
    if any(stop <= start for start, stop in ranges):
        return []
    if not ranges or chunk_size is None:
        return [NetCDFPartition(path, ranges, sources)]

    first_start, first_stop = ranges[0]
    rest = ranges[1:]
    return [
        NetCDFPartition(path, ((start, min(start + chunk_size, first_stop)),) + rest, sources)
        for start in range(first_start, first_stop, chunk_size)
    ]
