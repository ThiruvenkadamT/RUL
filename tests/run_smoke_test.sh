#!/usr/bin/env bash
# End-to-end test of every script on small synthetic data in the reduced (quick) configuration.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TMP="$(mktemp -d)"
cd "$TMP"
python "$ROOT/tests/make_synthetic_cmapss.py" data/CMAPSS
python "$ROOT/tests/make_synthetic_ncmapss.py" data/N-CMAPSS

export NB_QUICK=1 CMAPSS_DIR=data/CMAPSS RESULTS_DIR=results_cmapss
python "$ROOT/cmapss/benchmark.py"
python "$ROOT/cmapss/predict_windows.py" --model lightgbm
python "$ROOT/cmapss/predict_windows.py" --model cnn --subsets FD001
python "$ROOT/cmapss/stage_mix_analysis.py" --model lightgbm
python "$ROOT/cmapss/stage_mix_analysis.py" --model cnn
python "$ROOT/cmapss/engine_life.py"
python "$ROOT/cmapss/normalisation_ablation.py"
python "$ROOT/cmapss/cpu_timing.py" --threads 1
python "$ROOT/cmapss/summary_statistics.py"

export NCMAPSS_DIR=data/N-CMAPSS RESULTS_DIR=results_ncmapss
python "$ROOT/ncmapss/benchmark.py"
python "$ROOT/ncmapss/analysis.py" --pred results_ncmapss/preds --cmapss data/CMAPSS --out results_ncmapss/analysis

echo "smoke test passed in $TMP"
