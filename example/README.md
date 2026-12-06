# Example data and scripts

| File | What it is | Source |
| --- | --- | --- |
| `data/sresa1b_ncar_ccsm3-example.nc` | Real climate model output (2.8 MB): one month of CCSM3 data on a 128 x 256 lat/lon grid with `tas` (air temperature), `pr` (precipitation) and `ua` (eastward wind on 17 pressure levels). Its time axis uses the `noleap` calendar, so `time` stays numeric. | [Unidata example netCDF files](https://archive.unidata.ucar.edu/software/netcdf/examples/files.html), model output prepared by NCAR for IPCC AR4 |
| `data/air_temperature_small.nc` | Tiny synthetic file: `air` and `humidity` on `time(4) x lat(3) x lon(4)`, CF time, fill values and a packed (`scale_factor`) variable | `generate_example_data.py` |
| `data/multi/air_2024_0[12].nc` | Two synthetic files with the same variables, for reading a directory | `generate_example_data.py` |

Regenerate the synthetic files with:

```bash
python example/generate_example_data.py
```

Run the example reader with:

```bash
python example/read_netcdf.py
```
