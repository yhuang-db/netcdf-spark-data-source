# Manuscript

`manuscript.md` is the draft. Its figure and tables are generated from the benchmark results:

```bash
example/era5/download_era5.sh data/era5 2020-01-01 7          # 2.3 GB of hourly ERA5 NetCDF
python experiments/benchmark.py pushdown data/era5 --out experiments/results/warm
# ... pruning, scaling (--cores 1/2/4), chunks, daily, native; add --cold for cold-cache runs
python experiments/make_figures.py                            # writes figures/, prints the tables
```
