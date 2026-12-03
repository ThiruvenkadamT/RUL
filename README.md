# Conformal RUL intervals by life stage

Code for an experimental study of uncertainty quantification for remaining useful life (RUL) prediction of turbofan engines. It compares 17 uncertainty methods on NASA C-MAPSS and checks the main findings on NASA N-CMAPSS, with attention to

* coverage in each life stage (true RUL bins 0–25, 25–50, 50–75, 75–100 and 100–125 cycles),
* how the life-stage mix of the evaluated windows changes the reported coverage,
* conformal calibration localised by the predicted RUL, with the global threshold as a floor,
* coverage under shift between C-MAPSS subsets and recalibration with a few labelled target engines.

## Contents

| Path | Purpose |
|---|---|
| `cmapss/benchmark.ipynb` | Main C-MAPSS experiments (E1 within-subset, E2 cross-subset, E3 recalibration, E4 data efficiency). `benchmark.py` is the same code as a script. |
| `cmapss/common.py` | Shared definitions of the benchmark (data, pre-processing, models, uncertainty methods); reads the tuned settings written by the benchmark. |
| `cmapss/predict_windows.py` | Retrains LightGBM or the CNN quantile model with the tuned settings and stores the predictions of every window. |
| `cmapss/stage_mix_analysis.py` | Global floor, label-shift weighting (estimated and true stage shares), length-matched truncated calibration, bandwidth selection on validation engines, engine-level bootstrap and effective sample size. |
| `cmapss/engine_life.py` | Engine life of calibration and test windows within each stage, and coverage by engine life. |
| `cmapss/normalisation_ablation.py` | LightGBM under unseen operating regimes with and without target regime statistics. |
| `cmapss/cpu_timing.py` | CPU inference time of all models. |
| `cmapss/summary_statistics.py` | Stage shares, coverage reweighted to the calibration and last-cycle mixes, Friedman and Nemenyi tests and paired Wilcoxon tests over 12 independent blocks. |
| `ncmapss/benchmark.ipynb` | N-CMAPSS experiment: LightGBM, CNN quantile model and CNN deep ensemble over five seeds (`benchmark.py` is the same code). |
| `ncmapss/analysis.py` | Conformal calibration on N-CMAPSS under the full, truncated and last-cycle test protocols. |
| `conformal_tools.py` | Conformal thresholds, localised and weighted calibration, BBSE and interval metrics used by the analysis scripts. |
| `tests/` | Synthetic data generators and an end-to-end test of every script. |

## Data

* **C-MAPSS** (Turbofan Engine Degradation Simulation Data Set): `train_FD00x.txt`, `test_FD00x.txt` and `RUL_FD00x.txt` from the NASA Prognostics Center of Excellence data repository. Put them in `data/CMAPSS` or set `CMAPSS_DIR`. If the files are missing, `cmapss/benchmark.py` tries to download them.
* **N-CMAPSS** (Turbofan Engine Degradation Simulation Data Set 2): the `N-CMAPSS_DS*.h5` files from the same repository. Put them in `data/N-CMAPSS` or set `NCMAPSS_DIR`. A file that cannot be read is skipped and listed in `skipped_files.json`.

## Installation

```bash
pip install -r requirements.txt
```

The experiments were run with Python 3.13 on one NVIDIA Tesla T4 GPU (Optuna 5.1.0 for N-CMAPSS). The follow-up scripts run on a CPU.

## Running

```bash
# 1. Main C-MAPSS experiments (GPU recommended); results in results_cmapss/
python cmapss/benchmark.py            # or run cmapss/benchmark.ipynb

# 2. Follow-up analyses on C-MAPSS (CPU)
python cmapss/predict_windows.py --model lightgbm
python cmapss/predict_windows.py --model cnn --threads 2
python cmapss/stage_mix_analysis.py --model lightgbm
python cmapss/stage_mix_analysis.py --model cnn
python cmapss/engine_life.py
python cmapss/normalisation_ablation.py
python cmapss/cpu_timing.py --threads 2
python cmapss/summary_statistics.py

# 3. N-CMAPSS (about 30 min on one T4 GPU); results in results_ncmapss/
RESULTS_DIR=results_ncmapss python ncmapss/benchmark.py
python ncmapss/analysis.py --pred results_ncmapss/preds --cmapss data/CMAPSS
```

Both benchmarks checkpoint tuning results and finished runs in `RESULTS_DIR`, so an interrupted run resumes. Setting `NB_QUICK=1` runs a reduced configuration.

## Main settings

| Setting | C-MAPSS | N-CMAPSS |
|---|---|---|
| Inputs | 14 sensors, z-scored within each operating regime | Whole-flight and cruise means of 4 flight descriptors and 14 sensors, flight duration and class; sensor residuals from a quadratic ridge model fitted on the first 10 cycles of the training engines |
| Windows | Length and causal smoothing selected by 5-fold CV from {30, 40, 50} × {1, 0.5, 0.3, 0.2, 0.1}; evaluated at every cycle ≥ 30 | Selected from {5, 10, 15, 20} × {1, 0.5, 0.3}; evaluated at every cycle ≥ 5 |
| Engine split | 75 / 15 / 10 % (train / calibration / validation), seeds 0–2 | 75 / 15 / 10 % within each file, at least one calibration and one validation engine per file, seeds 0–4 |
| RUL cap | 125 cycles | 125 cycles |
| Models | CNN, LSTM and Transformer with point, Gaussian (β-NLL, β = 0.5) and 13-quantile heads; MC dropout (50 passes); deep ensemble (5); LightGBM median plus cross-fitted residual quantiles | LightGBM; CNN quantile head; CNN deep ensemble (5) |
| Tuning | Optuna TPE (sampler seed 0), 15 trials, grouped 3-fold CV over non-calibration engines | Same |
| Calibration | SCP, NCP, CQR, Mondrian CQR (5 stages), localised CQR / NCP (Gaussian kernel on predicted RUL, h = 10, grid step 2.5), weighted CQR (classifier density ratio, clipped to [0.02, 50]) | CQR / NCP, Mondrian, localised, floor, label-shift weighting, length-matched truncation |
| Nominal level | 90 % (also 50–95 % for calibration error) | 90 % |

## Outputs

`cmapss/benchmark.py` writes `raw_intervals.csv.gz`, `raw_point.csv.gz`, `raw_stage_coverage.csv.gz`, `raw_timing.csv.gz`, summary tables (`table_*.csv`) and the tuned settings (`tuning/*.json`). The follow-up scripts write to `results_cmapss/analysis/`. `ncmapss/benchmark.py` writes the cycle table, the tuned settings and one prediction file per seed; `ncmapss/analysis.py` writes `results.csv`, `bootstrap.csv`, `stage_mix.csv` and `ess.csv`.

## Reproducibility

All splits, tuning studies and model initialisations are seeded. Retraining LightGBM with `predict_windows.py` reproduces the benchmark models exactly; neural models retrained on a CPU differ slightly from GPU-trained models, so all comparisons in the follow-up scripts use the retrained models only.

## Testing

```bash
bash tests/run_smoke_test.sh
```

The test writes small synthetic data sets in the C-MAPSS and N-CMAPSS formats and runs every script in the reduced configuration (about 25 min on a two-core CPU).

## License

MIT
