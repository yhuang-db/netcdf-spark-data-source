# Example data and scripts

| File | What it is | Source |
| --- | --- | --- |
| `data/sresa1b_ncar_ccsm3-example.nc` | Real climate model output (2.8 MB): one month of CCSM3 data on a 128 x 256 lat/lon grid with `tas` (air temperature), `pr` (precipitation) and `ua` (eastward wind on 17 pressure levels). Its time axis uses the `noleap` calendar, so `time` stays numeric. | [Unidata example netCDF files](https://archive.unidata.ucar.edu/software/netcdf/examples/files.html), model output prepared by NCAR for IPCC AR4 |
| `data/air_temperature_small.nc` | Tiny synthetic file: `air` and `humidity` on `time(4) x lat(3) x lon(4)`, CF time, fill values and a packed (`scale_factor`) variable | `generate_example_data.py` |
| `data/multi/air_part_[12].nc` | Two synthetic files with the same variables, for reading a directory | `generate_example_data.py` |

Regenerate the synthetic files with:

```bash
python example/generate_example_data.py
```

Run the example reader with:

```bash
python example/read_netcdf.py
```

## ERA5 (ECMWF reanalysis)

`era5/` shows how to read [ERA5](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels) and
compute the daily aggregates published in Earth Engine as
[`ECMWF/ERA5/DAILY`](https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_DAILY). Earth Engine
serves that dataset as images, not NetCDF, so the scripts start from the hourly ERA5 NetCDF files that Google mirrors
in the public [ARCO-ERA5](https://github.com/google-research/arco-era5) bucket (`gs://gcp-public-data-arco-era5/raw`,
no account needed). Each file holds one variable for one day: 24 hourly fields on the 0.25 degree grid
(721 x 1440 points, about 25 million rows), packed as `int16` with `scale_factor`/`add_offset`.

```bash
# 7 variables x 7 days, about 2.3 GB
example/era5/download_era5.sh data/era5 2020-01-01 7

# daily mean/min/max 2 m temperature, total precipitation, pressures, 10 m wind over the contiguous US
python example/era5/era5_daily.py data/era5 --bbox 25,50,235,295 --out era5_daily_conus.parquet
```

Reading them in Spark:

```python
hourly = (
    spark.read.format("netcdf")
    .option("mergeVariables", "true")   # one variable per file: join them on the grid
    .option("chunkSize", "6")           # 6 hours per partition
    .load("data/era5/*/*.nc")
)
# time, latitude, longitude, d2m, msl, sp, t2m, tp, u10, v10
hourly.filter("latitude = 40 and longitude = 255").orderBy("time").show()
```

The data is not in the repository. ERA5 is Copernicus Climate Change Service information; see the
[Copernicus license](https://apps.ecmwf.int/datasets/licences/copernicus/).
