"""Train LightGBM or the CNN quantile model with the tuned settings and store per-window predictions.

For every subset and seed the script saves the 13 predicted quantiles, the capped RUL, the engine and
the cycle of every calibration, validation and test window (all-cycle and last-cycle protocols), and the
observed lengths of the test engines. These files are the input of stage_mix_analysis.py.

Usage:
    python cmapss/predict_windows.py --model lightgbm [--subsets FD001,FD002]
    python cmapss/predict_windows.py --model cnn --threads 2
"""
import argparse
import os
import time

import numpy as np
import torch

from common import CFG, CAP, DATA, LGB_HP, NN_HP, prepare, fit_lgb, lgb_out, fit_net, net_out


def engine_cycles(unit, lengths):
    """Cycle index of each window, given that windows end at the last cycles of each engine."""
    c = np.empty(len(unit), int)
    for e in np.unique(unit):
        idx = np.where(unit == e)[0]; L = lengths[e]; c[idx] = np.arange(L - len(idx) + 1, L + 1)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["lightgbm", "cnn"], required=True)
    ap.add_argument("--subsets", default=",".join(CFG["SUBSETS"]))
    ap.add_argument("--out", default=os.path.join(CFG["RESULTS_DIR"], "predictions"))
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)
    prefix = "lgb" if args.model == "lightgbm" else "cnnq"
    for s in args.subsets.split(","):
        for sd in CFG["SEEDS"]:
            path = os.path.join(args.out, f"{prefix}_{s}_s{sd}.npz")
            if os.path.exists(path):
                continue
            t = time.time(); S = prepare(s, sd, 1.0, [s], False)
            if args.model == "lightgbm":
                models, _ = fit_lgb(S["tr"], S["val"], sd, LGB_HP[s]["hp"])
                predict = lambda X: lgb_out(models, X)
            else:
                m, info = fit_net("cnn", "quant", S["tr"], S["val"], sd, NN_HP[(s, "cnn")]["hp"])
                predict = lambda X: np.sort(net_out(m, X), 1) * CAP
            trL = DATA[s]["train"].groupby("unit").size().to_dict()
            teL = DATA[s]["test"].groupby("unit").size().to_dict()
            T = S["targets"][s]; out = {}
            for k, d, lens in [("cal", S["cal"], trL), ("val", S["val"], trL), ("all", T["all"], teL), ("last", T["last"], teL)]:
                out[k + "_q"] = predict(d["X"]).astype(np.float32); out[k + "_y"] = d["y"]
                out[k + "_u"] = d["unit"]; out[k + "_c"] = engine_cycles(d["unit"], lens)
            out["test_len"] = np.array([teL[e] for e in sorted(teL)])
            np.savez_compressed(path, **out)
            print(s, sd, f"{time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
