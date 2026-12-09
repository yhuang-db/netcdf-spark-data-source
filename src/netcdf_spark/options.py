"""Parsing of reader options and resolution of input paths."""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from typing import Mapping, Optional, Tuple

NETCDF_EXTENSIONS = (".nc", ".nc4", ".netcdf", ".cdf")


@dataclass(frozen=True)
class NetCDFOptions:
    """Options accepted by the ``netcdf`` data source.

    Attributes:
        paths: NetCDF files to read, resolved from the ``path`` option.
        variables: Variables to read. ``None`` picks every data variable that
            shares the dimensions of the largest data variable.
        chunk_size: Number of indices along the first dimension per Spark
            partition. ``None`` reads each file as one partition.
        decode_times: Turn CF time coordinates ("<unit> since <date>") into
            Spark timestamps.
        mask_and_scale: Apply ``_FillValue``/``missing_value`` masking and
            ``scale_factor``/``add_offset``; masked values become nulls.
        include_file_path: Add a column holding the source file of each row.
        file_path_column: Name of that column.
        batch_size: Maximum number of rows in one Arrow batch.
        merge_variables: Read variables stored in separate files on the same
            grid side by side (one variable per file, as in ERA5 archives).
        filter_pushdown: Implement ``pushFilters``. Turn it off to read with
            ``spark.sql.python.filterPushdown.enabled`` unset (or false).
    """

    paths: Tuple[str, ...]
    variables: Optional[Tuple[str, ...]] = None
    chunk_size: Optional[int] = None
    decode_times: bool = True
    mask_and_scale: bool = True
    include_file_path: bool = False
    file_path_column: str = "_file"
    batch_size: int = 65536
    filter_pushdown: bool = True
    merge_variables: bool = False


def _parse_bool(name: str, value: str) -> bool:
    lowered = str(value).strip().lower()
    if lowered in ("true", "1", "yes"):
        return True
    if lowered in ("false", "0", "no"):
        return False
    raise ValueError(f"Option '{name}' must be true or false, got {value!r}")


def _parse_positive_int(name: str, value: str) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"Option '{name}' must be an integer, got {value!r}") from None
    if number <= 0:
        raise ValueError(f"Option '{name}' must be positive, got {number}")
    return number


def _strip_scheme(path: str) -> str:
    if path.startswith("file://"):
        return path[len("file://"):]
    if path.startswith("file:"):
        return path[len("file:"):]
    return path


def resolve_paths(path_option: str) -> Tuple[str, ...]:
    """Expand the ``path`` option into a sorted tuple of NetCDF files.

    The option can hold several comma-separated entries. Each entry is a file,
    a directory (all NetCDF files directly inside it), or a glob pattern.
    """
    if not path_option or not str(path_option).strip():
        raise ValueError("The netcdf data source needs a path, e.g. spark.read.format('netcdf').load(path)")

    resolved = []
    for entry in str(path_option).split(","):
        entry = _strip_scheme(entry.strip())
        if not entry:
            continue
        if os.path.isdir(entry):
            matches = [
                os.path.join(entry, name)
                for name in os.listdir(entry)
                if name.lower().endswith(NETCDF_EXTENSIONS)
            ]
        elif glob.has_magic(entry):
            matches = [m for m in glob.glob(entry) if os.path.isfile(m)]
        elif os.path.isfile(entry):
            matches = [entry]
        else:
            raise FileNotFoundError(f"NetCDF path does not exist: {entry}")
        resolved.extend(os.path.abspath(m) for m in matches)

    unique = tuple(sorted(set(resolved)))
    if not unique:
        raise FileNotFoundError(f"No NetCDF files found for path: {path_option}")
    return unique


def parse_options(options: Mapping[str, str]) -> NetCDFOptions:
    """Build :class:`NetCDFOptions` from Spark reader options (keys are case-insensitive)."""
    opts = {str(k).lower(): v for k, v in dict(options).items()}

    variables = None
    if opts.get("variables"):
        variables = tuple(v.strip() for v in str(opts["variables"]).split(",") if v.strip())
        if not variables:
            variables = None

    chunk_size = None
    if opts.get("chunksize") not in (None, ""):
        chunk_size = _parse_positive_int("chunkSize", opts["chunksize"])

    return NetCDFOptions(
        paths=resolve_paths(opts.get("path", "")),
        variables=variables,
        chunk_size=chunk_size,
        decode_times=_parse_bool("decodeTimes", opts.get("decodetimes", "true")),
        mask_and_scale=_parse_bool("maskAndScale", opts.get("maskandscale", "true")),
        include_file_path=_parse_bool("includeFilePath", opts.get("includefilepath", "false")),
        file_path_column=str(opts.get("filepathcolumn", "_file")),
        batch_size=_parse_positive_int("batchSize", opts.get("batchsize", "65536")),
        filter_pushdown=_parse_bool("filterPushdown", opts.get("filterpushdown", "true")),
        merge_variables=_parse_bool("mergeVariables", opts.get("mergevariables", "false")),
    )
