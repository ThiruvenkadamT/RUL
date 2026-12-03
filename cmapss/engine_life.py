"""Engine life and LGBM-CQR coverage within life stages on the all-cycle protocol.

For each subset and seed the script compares the mean life of the engines behind the calibration and test
windows in each stage, and the test coverage of LGBM-CQR for the shortest-lived, middle and longest-lived
third of engines (thirds formed from the lives of the calibration and validation engines).

Usage:
    python cmapss/engine_life.py --data data/CMAPSS
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from conformal_tools import conf_q, cqr_interval, cqr_score, stage  # noqa: E402


def find(root, name):
    return glob.glob(os.path.join(root, "**", name), recursive=True)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("CMAPSS_DIR", "data/CMAPSS"))
    ap.add_argument("--pred", default=os.path.join(os.environ.get("RESULTS_DIR", "results_cmapss"), "predictions"))
    ap.add_argument("--out", default=os.path.join(os.environ.get("RESULTS_DIR", "results_cmapss"), "analysis"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows = []
    for f in sorted(glob.glob(os.path.join(args.pred, "lgb_*.npz"))):
        Z = np.load(f); name = os.path.basename(f)[:-4]; sub = name.split("_")[1]; sd = int(name.split("_s")[-1])
        rul = np.loadtxt(find(args.data, f"RUL_{sub}.txt"))
        te = pd.read_csv(find(args.data, f"test_{sub}.txt"), sep=r"\s+", header=None)
        last = te.groupby(0)[1].max(); life_test = {u: last[u] + rul[i] for i, u in enumerate(sorted(last.index))}
        qc, yc, uc, cc = Z["cal_q"], Z["cal_y"], Z["cal_u"], Z["cal_c"]; Qg = conf_q(cqr_score(qc, yc))
        life_cal = {u: cc[uc == u].max() for u in np.unique(uc)}
        uv, cv = Z["val_u"], Z["val_c"]; life_val = {u: cv[uv == u].max() for u in np.unique(uv)}
        qe, ye, ue, ce = Z["all_q"], Z["all_y"], Z["all_u"], Z["all_c"]
        lo, hi = cqr_interval(qe, np.full(len(ye), Qg)); cov = (ye >= lo) & (ye <= hi)
        for name_, y, u, c, L in [("test", ye, ue, ce, life_test), ("cal", yc, uc, cc, life_cal)]:
            life = np.array([L[x] for x in u])
            for k in range(5):
                m = stage(y) == k
                rows.append(dict(subset=sub, seed=sd, set=name_, stage=k, mean_life=life[m].mean(), n=int(m.sum())))
        cut = np.quantile(list(life_cal.values()) + list(life_val.values()), [1 / 3, 2 / 3])
        life = np.array([life_test[x] for x in ue]); third = np.digitize(life, cut)
        for k in range(4):
            for j in range(3):
                m = (stage(ye) == k) & (third == j)
                if m.sum() >= 20:
                    rows.append(dict(subset=sub, seed=sd, set=f"test_life{j}", stage=k, cov=cov[m].mean(), n=int(m.sum()),
                                     mean_life=life[m].mean()))
    d = pd.DataFrame(rows); d.to_csv(os.path.join(args.out, "engine_life.csv"), index=False)
    print(d[d.set.isin(["cal", "test"])].groupby(["stage", "set"]).mean_life.mean().unstack().round(1))
    print(d[d.set.str.startswith("test_life")].groupby(["stage", "set"])["cov"].mean().unstack().round(3))


if __name__ == "__main__":
    main()
