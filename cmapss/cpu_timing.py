"""CPU inference time per 1,000 windows for the neural models and LightGBM.

Each network is built with the tuned hidden width of each subset and timed on 1,024 random windows of
50 cycles (median of three runs). MC dropout is timed with five stochastic passes and scaled to 50.
LightGBM is timed on the test windows of seed 0.

Usage:
    python cmapss/cpu_timing.py --threads 2
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

from common import CFG, LGB_HP, NN_HP, Net, fit_lgb, lgb_out, prepare


def bench(fn, n_windows, reps=3):
    fn(); t = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); t.append(time.perf_counter() - t0)
    return 1e3 * np.median(t) * 1000 / n_windows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads); torch.manual_seed(0)
    X = torch.randn(1024, 50, 14); rows = []
    for sub in CFG["SUBSETS"]:
        for bb in CFG["BACKBONES"]:
            hp = NN_HP[(sub, bb)]["hp"]
            with torch.no_grad():
                for head, name, passes, train in [("mse", "Point", 1, False), ("quant", "Quantile", 1, False),
                                                  ("gauss", "Deep ensemble (5)", 5, False), ("mse", "MC dropout (50 passes)", 5, True)]:
                    m = Net(bb, head, 14, 50, hp); m.train(train)
                    nets = [m] + [Net(bb, head, 14, 50, hp).eval() for _ in range(passes - 1)] if name.startswith("Deep") else [m]

                    def run():
                        for k in range(passes):
                            nets[k if len(nets) > 1 else 0](X)
                    rows.append(dict(subset=sub, backbone=bb, model=name, hidden=hp["hidden"],
                                     params=sum(p.numel() for n in nets for p in n.parameters()),
                                     ms_per_1k=bench(run, len(X)) * (10 if name.startswith("MC") else 1)))
        S = prepare(sub, 0, 1.0, [sub], False); mods, _ = fit_lgb(S["tr"], S["val"], 0, LGB_HP[sub]["hp"])
        Xt = S["targets"][sub]["all"]["X"]
        rows.append(dict(subset=sub, backbone="lightgbm", model="Median and residual quantiles", hidden=np.nan, params=np.nan,
                         ms_per_1k=bench(lambda: lgb_out(mods, Xt), len(Xt))))
        print(sub, flush=True)
    d = pd.DataFrame(rows); out = os.path.join(CFG["RESULTS_DIR"], "analysis"); os.makedirs(out, exist_ok=True)
    d.to_csv(os.path.join(out, "cpu_timing.csv"), index=False)
    print(d.groupby(["backbone", "model"])[["params", "ms_per_1k"]].mean().round(1))


if __name__ == "__main__":
    main()
