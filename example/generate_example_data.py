"""Generate the small synthetic NetCDF files in example/data.

The files are deterministic so tests can check exact values:

* ``air(time, lat, lon)``: float32 in kelvin, ``air = 250 + t + lat_index + 0.1 * lon_index``,
  with one value set to the ``_FillValue``.
* ``humidity(time, lat, lon)``: int16 packed with ``scale_factor=0.01``,
  ``humidity = 0.5 + 0.01 * lon_index`` after unpacking.
* ``time``: hours since 2024-01-01 (standard calendar).
* ``station(lat)``: a string label per latitude, not read by default.
"""

from __future__ import annotations

import argparse
import os

import netCDF4
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")

LATS = np.array([10.0, 20.0, 30.0], dtype="float32")
LONS = np.array([100.0, 110.0, 120.0, 130.0], dtype="float32")
FILL = np.float32(-9999.0)


def write_air_file(path: str, start_hour: int = 0, n_times: int = 4, missing=(1, 2, 3)) -> None:
    """Write one synthetic air temperature file.

    Args:
        path: Output file.
        start_hour: Hours since 2024-01-01 of the first time step.
        n_times: Number of time steps (6 hours apart).
        missing: ``(time, lat, lon)`` index of the value replaced by the fill value,
            or ``None`` for no missing value.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with netCDF4.Dataset(path, "w", format="NETCDF4") as ds:
        ds.title = "Synthetic air temperature example for netcdf-spark"
        ds.Conventions = "CF-1.8"

        ds.createDimension("time", None)  # unlimited
        ds.createDimension("lat", len(LATS))
        ds.createDimension("lon", len(LONS))

        time = ds.createVariable("time", "f8", ("time",))
        time.units = "hours since 2024-01-01 00:00:00"
        time.calendar = "standard"
        time.standard_name = "time"
        time[:] = start_hour + 6.0 * np.arange(n_times)

        lat = ds.createVariable("lat", "f4", ("lat",))
        lat.units = "degrees_north"
        lat[:] = LATS

        lon = ds.createVariable("lon", "f4", ("lon",))
        lon.units = "degrees_east"
        lon[:] = LONS

        t_idx, la_idx, lo_idx = np.meshgrid(
            np.arange(n_times), np.arange(len(LATS)), np.arange(len(LONS)), indexing="ij"
        )
        hour_offset = start_hour // 6

        air = ds.createVariable("air", "f4", ("time", "lat", "lon"), fill_value=FILL)
        air.units = "K"
        air.long_name = "Air temperature"
        values = (250.0 + (t_idx + hour_offset) + la_idx + 0.1 * lo_idx).astype("float32")
        if missing is not None:
            values[missing] = FILL
        air[:] = values

        humidity = ds.createVariable("humidity", "i2", ("time", "lat", "lon"))
        humidity.scale_factor = np.float32(0.01)
        humidity.add_offset = np.float32(0.0)
        humidity.units = "1"
        humidity[:] = (0.5 + 0.01 * lo_idx).astype("float32")

        station = ds.createVariable("station", str, ("lat",))
        for i, name in enumerate(["north", "middle", "south"]):
            station[i] = name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=DATA_DIR, help="Output directory (default: example/data)")
    args = parser.parse_args()

    write_air_file(os.path.join(args.out, "air_temperature_small.nc"))
    write_air_file(os.path.join(args.out, "multi", "air_part_1.nc"), start_hour=0, n_times=2, missing=None)
    write_air_file(os.path.join(args.out, "multi", "air_part_2.nc"), start_hour=12, n_times=2, missing=None)
    print(f"Wrote example files to {args.out}")


if __name__ == "__main__":
    main()
