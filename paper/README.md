# Manuscript

The paper is LaTeX, laid out like the Polaris (PVLDB 2025) project: `acmart` in `sigconf, nonacm` mode with the
VLDB reference block, one file per section in `sections/`, and `library.bib`. `main.pdf` is the compiled draft.

```bash
cd paper && latexmk -pdf main.tex
```

Figures in `figures/` and the numbers in the text come from the benchmark results:

```bash
example/era5/download_era5.sh data/era5 2020-01-01 7          # 2.3 GB of hourly ERA5 NetCDF
python experiments/benchmark.py pushdown data/era5 --out experiments/results/warm
# ... pruning, scaling (--cores 1/2/4), chunks, daily, native; add --cold for cold-cache runs
python experiments/make_figures.py                            # writes figures/*.pdf, prints the tables
```
