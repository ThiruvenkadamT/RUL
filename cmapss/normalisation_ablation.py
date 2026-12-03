"""LightGBM under unseen operating regimes with and without target regime statistics.

For the shifts from a single-condition subset (FD001, FD003) to a six-condition subset (FD002, FD004), the
sensors of regimes that never occur in the source data are normalised either with statistics computed from the
unlabelled target inputs (as in benchmark.py) or with the pooled statistics of the source training engines.

Usage:
    python cmapss/normalisation_ablation.py
"""
import os
import sys

import numpy as np
import pandas as pd

from common import CFG, DATA, LGB_HP, CondNormalizer, fit_lgb, lgb_out, prepare, split_units, window_df

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from conformal_tools import IM, conf_q, cqr_interval, cqr_score, interval_metrics, local_q  # noqa: E402


def main():
    out = os.path.join(CFG["RESULTS_DIR"], "analysis"); os.makedirs(out, exist_ok=True)
    rows = []
    for src in ["FD001", "FD003"]:
        for sd in CFG["SEEDS"]:
            S = prepare(src, sd, 1.0, [], False); mods, _ = fit_lgb(S["tr"], S["val"], sd, LGB_HP[src]["hp"])
            tr = DATA[src]["train"]; u_tr, _, _ = split_units(tr.unit.unique(), sd)
            norm = CondNormalizer().fit(tr[tr.unit.isin(u_tr)])
            qc = lgb_out(mods, S["cal"]["X"]); sc = cqr_score(qc, S["cal"]["y"])
            for tgt in ["FD002", "FD004"]:
                te = DATA[tgt]["test"]
                for label, adapt in [("target statistics", te), ("source statistics only", None)]:
                    T = window_df(te, norm, S["prep"], "all", adapt=adapt); qe = lgb_out(mods, T["X"]); ye = T["y"]
                    for m, Q in [("LGBM-CQR", np.full(len(ye), conf_q(sc))), ("LGBM-LCQR", local_q(sc, qc[:, IM], qe[:, IM], 10)[0])]:
                        lo, hi = cqr_interval(qe, Q); d, _ = interval_metrics(ye, lo, hi)
                        d.update(src=src, tgt=tgt, seed=sd, norm=label, method=m, RMSE=float(np.sqrt(np.mean((qe[:, IM] - ye) ** 2))))
                        rows.append(d)
            print(src, sd, flush=True)
    R = pd.DataFrame(rows); R.to_csv(os.path.join(out, "normalisation_ablation.csv"), index=False)
    print(R.groupby(["norm", "method"])[["PICP", "Winkler", "RMSE"]].mean().round(3))


if __name__ == "__main__":
    main()
