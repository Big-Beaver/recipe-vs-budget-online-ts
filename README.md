# Recipe vs. Budget: decomposing the "training recipe effect" in online time-series forecasting

Reproducible code and full result records for the accompanying Neurocomputing
submission. Everything needed to re-derive every number, table and figure in the
paper lives here.

## Layout

```
bpp/                    the harness (no third-party code vendored)
  configs/              splits.py (A / A' / A'' / B), recipes.py (17 rows = 16 distinct recipes)
  data/                 dataset loading, pretrain-only standardisation, windowing
  models/               DLinear, PatchTST, TimeBase, CMoS, TSMixer + RevIN/decomposition variants
  train/                three budget arms (fixed-epoch / fixed-steps / early-stop)
  eval/                 frozen online forecasting, naive baselines, RLS-Bank, block bootstrap,
                        validation-only indicator module, ELF-style corrector
scripts/                runners, analyses, table/figure generators, unit tests
dataset/                ETTh1, ETTh2, ETTm1, weather, electricity (unmodified upstream files)
results/                2,425 per-run JSON records + 2,425 per-step .npz arrays + analysis products
  G1 G2 G2b G2c G3 G4 G5 G6_inter/   the eight grids (JSON per run, arrays/ per-step errors)
  analysis/             grid_G1.json, table3_significance_cells.json, robustness_G1_dedup.json, ...
  figures/  tables/     final figure exports (PDF+PNG) and LaTeX table fragments
```

No data were collected for this study. The five CSVs are the standard
long-term-forecasting releases, redistributed unmodified; see the upstream
sources cited in the paper for their terms of use.

## Environment

- Python 3.12, PyTorch 2.9 (CUDA 13.0), single consumer GPU (RTX 5070, 12 GB, sm_120)
- Deterministic runs require:
  `torch.use_deterministic_algorithms(True)`, `cudnn.deterministic=True`,
  `cudnn.benchmark=False`, and `CUBLAS_WORKSPACE_CONFIG=:4096:8`
  (same-seed re-training reproduces to 0.00e+00)
- Full grid cost: 2,425 runs, 16.3 GPU·h (raw 20.0 h before per-group outlier
  replacement of wall-clock times for 39 runs)

## Re-running

```bash
python scripts/smoke_test.py                      # 21 structural checks, CPU, seconds
python scripts/run_grid.py --grid G1 --shard-count 1 --shard-index 0
python scripts/analyze_grid.py                    # -> results/analysis/grid_G1.json
python scripts/analyze_L2.py                      # L2 decomposition verdict
python scripts/analyze_robustness_dedup.py        # n=366 indicator pool
python scripts/make_figures.py                    # -> results/figures/*.{pdf,png}
```

`run_grid.py` is resumable and refuses to overwrite completed runs; concurrent
shards are safe because work is sliced before completion filtering. Isolated
re-run directories used during development were excluded from this release, so
every grid here contains only records that feed the reported analyses.

## Provenance and caveats

- `results/G1/` is the anchor pool: it is restricted to one audit anchor per
  backbone family so that the 12-pair ranking-consistency statistic is not
  polluted by the audit reproduction runs.
- `analyze_grid.py` computes ranking consistency over the 16 recipe rows shared
  by every backbone pair; `ANCHOR_tslib` and `F6_tslib` are bit-identical, so
  those rows specify 15 distinct configurations.
- Baseline-0 in the validation-only indicator module is the validation-set MSE;
  incremental value is judged on explained residual variance
  (`fracResidual > 0.10` and `p < 0.05`), not on an absolute ΔR² threshold.

## Licence

The authors' code, result records and generated figures are released under the
MIT licence (`LICENSE`). The upstream CSVs under `dataset/` are **excluded**
from that licence and remain governed by their original sources; they are
redistributed here unmodified solely so the reported results can be reproduced.
