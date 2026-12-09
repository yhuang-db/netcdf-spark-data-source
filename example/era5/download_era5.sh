#!/usr/bin/env bash
# Download hourly ERA5 single-level NetCDF files from the public ARCO-ERA5
# bucket on Google Cloud (gs://gcp-public-data-arco-era5, no account needed).
#
# These are the files the ERA5 daily aggregates (Earth Engine's
# ECMWF/ERA5/DAILY) are computed from: one file per variable per day, 24 hourly
# fields on the 0.25 degree grid (721 x 1440), about 50 MB each.
#
#   example/era5/download_era5.sh OUT_DIR START_DATE DAYS [VARIABLE ...]
#   example/era5/download_era5.sh data/era5 2020-01-01 7 2m_temperature total_precipitation
#
# Files land in OUT_DIR/<variable>/<date>.nc. ERA5 is Copernicus Climate Change
# Service information; see https://cds.climate.copernicus.eu for the license.
set -euo pipefail

OUT=${1:?output directory}
START=${2:?start date, YYYY-MM-DD}
DAYS=${3:?number of days}
shift 3
VARIABLES=("$@")
if [ ${#VARIABLES[@]} -eq 0 ]; then
  # The variables behind the bands of ECMWF/ERA5/DAILY.
  VARIABLES=(2m_temperature 2m_dewpoint_temperature total_precipitation surface_pressure
             mean_sea_level_pressure 10m_u_component_of_wind 10m_v_component_of_wind)
fi

BASE=https://storage.googleapis.com/gcp-public-data-arco-era5/raw/date-variable-single_level
for ((i = 0; i < DAYS; i++)); do
  day=$(date -u -d "$START + $i day" +%Y-%m-%d)
  path=$(date -u -d "$day" +%Y/%m/%d)
  for var in "${VARIABLES[@]}"; do
    mkdir -p "$OUT/$var"
    target="$OUT/$var/$day.nc"
    [ -s "$target" ] && continue
    echo "$var $day"
    curl -sSf --retry 3 -o "$target.part" "$BASE/$path/$var/surface.nc"
    mv "$target.part" "$target"
  done
done
