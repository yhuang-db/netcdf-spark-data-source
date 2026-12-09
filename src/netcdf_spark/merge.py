"""Reading variables that are stored in separate files.

Many archives store one variable per file: ERA5 on Google Cloud, for
example, has ``2m_temperature/surface.nc`` and ``total_precipitation/surface.nc``
for each day, both on the same ``(time, latitude, longitude)`` grid. With the
``mergeVariables`` option, such files are read side by side, so one row holds
every variable at a grid point.

Files are grouped by their grid: the sizes and coordinate values of the
layout's dimensions. Within a group every selected variable must come from
exactly one file.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from contextlib import ExitStack
from typing import Dict, List, Mapping, Sequence, Tuple

import netCDF4
import numpy as np

from .schema import Layout, SchemaError


class MergedDataset:
    """A read-only view of several open datasets as one, for schema inference.

    ``variables`` holds the variables of every dataset (the first file that
    has a name wins). Only what schema inference uses is provided.
    """

    def __init__(self, datasets: Sequence):
        self.datasets = list(datasets)
        merged: Dict[str, object] = OrderedDict()
        for ds in self.datasets:
            for name, var in ds.variables.items():
                merged.setdefault(name, var)
        self.variables = merged


def representative_paths(paths: Sequence[str]) -> List[str]:
    """One file for each distinct set of variable names, in path order."""
    seen = set()
    result = []
    for path in paths:
        with netCDF4.Dataset(path, "r") as ds:
            key = tuple(sorted(ds.variables))
        if key not in seen:
            seen.add(key)
            result.append(path)
    return result


def open_merged(stack: ExitStack, paths: Sequence[str]) -> MergedDataset:
    """Open one file per distinct variable set and return their merged view."""
    datasets = [stack.enter_context(netCDF4.Dataset(p, "r")) for p in representative_paths(paths)]
    return MergedDataset(datasets)


def grid_key(ds, layout: Layout) -> Tuple:
    """Identify a file's grid: dimension sizes and a digest of coordinate values."""
    key = []
    for dim in layout.dimensions:
        size = len(ds.dimensions[dim]) if dim in ds.dimensions else -1
        digest = ""
        var = ds.variables.get(dim)
        if var is not None and tuple(var.dimensions) == (dim,):
            raw = np.ma.getdata(var[:])
            digest = hashlib.sha1(np.ascontiguousarray(raw).tobytes()).hexdigest()
        key.append((dim, size, digest))
    return tuple(key)


def group_files(paths: Sequence[str], layout: Layout) -> List[Tuple[str, Mapping[str, str]]]:
    """Group files by grid and map each selected variable to its file.

    Returns ``(grid_path, {variable: path})`` per group, in path order, where
    ``grid_path`` is the file whose coordinates are read. Files with none of
    the selected variables are skipped.
    """
    groups: "OrderedDict[Tuple, Dict[str, str]]" = OrderedDict()
    for path in paths:
        with netCDF4.Dataset(path, "r") as ds:
            present = [v for v in layout.variables if v in ds.variables]
            for name in present:
                dims = tuple(ds.variables[name].dimensions)
                if dims != layout.dimensions:
                    raise SchemaError(
                        f"Variable '{name}' has dimensions {dims} in {path}, expected {layout.dimensions}"
                    )
            if not present and layout.variables:
                continue
            key = grid_key(ds, layout)
        sources = groups.setdefault(key, OrderedDict())
        for name in present:
            if name in sources:
                raise SchemaError(
                    f"Variable '{name}' is in both {sources[name]} and {path} on the same grid; "
                    "mergeVariables needs each variable once per grid"
                )
            sources[name] = path
        if not layout.variables:
            sources.setdefault("", path)

    result = []
    for sources in groups.values():
        missing = [v for v in layout.variables if v not in sources]
        if missing:
            where = ", ".join(sorted(set(sources.values())))
            raise SchemaError(f"No file on the grid of {where} has variable(s) {', '.join(missing)}")
        grid_path = next(iter(sources.values()))
        result.append((grid_path, {v: sources[v] for v in layout.variables}))
    return result
