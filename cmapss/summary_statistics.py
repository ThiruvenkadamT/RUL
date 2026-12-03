"""Life-stage mix, coverage reweighting and statistical tests from the raw outputs of benchmark.py.

1. Stage shares of calibration windows, all-cycle test windows and last-cycle test windows.
2. Coverage of each method reweighted to the calibration mix and to the last-cycle mix.
3. Friedman test and Nemenyi critical difference over the 12 independent blocks (subset, seed), with neural
   scores averaged over the three backbones and LightGBM counted once, for all 17 methods and within families.
4. Paired Wilcoxon signed-rank tests of localised against global calibration over the 12 blocks.
5. Mean and standard error over the 12 blocks of the within-subset interval metrics.

Usage:
    python cmapss/summary_statistics.py --results results_cmapss --data data/CMAPSS
"""
import argparse
import glob
import math
import os

import numpy as np
import pandas as pd
from scipy import stats

EDGES = [0, 25, 50, 75, 100, 126]; T0 = 30; CAP = 125; SPLIT = (0.75, 0.15)
SUBSETS = ["FD001", "FD002", "FD003", "FD004"]; SEEDS = [0, 1, 2]
ALL = ["MCD", "MCD+NCP", "Gauss", "DeepEns", "DeepEns+NCP", "DeepEns+LNCP", "QR", "SCP", "CQR", "MCQR", "LCQR", "WCQR",
       "LGBM-QR", "LGBM-CQR", "LGBM-MCQR", "LGBM-LCQR", "LGBM-WCQR"]
CONF = ["SCP", "MCD+NCP", "DeepEns+NCP", "DeepEns+LNCP", "CQR", "MCQR", "LCQR", "WCQR", "LGBM-CQR", "LGBM-MCQR", "LGBM-LCQR", "LGBM-WCQR"]
PAIRS = [("LCQR", "CQR"), ("LCQR", "MCQR"), ("DeepEns+LNCP", "DeepEns+NCP"), ("LGBM-LCQR", "LGBM-CQR"), ("LGBM-LCQR", "LGBM-MCQR")]
STAGES = ["p0", "p1", "p2", "p3", "p4"]
QNEM = {5: 2.728, 12: 3.268, 17: 3.458}   # Studentised range quantiles / sqrt(2) at the 5% level


def find(root, name):
    return glob.glob(os.path.join(root, "**", name), recursive=True)[0]


def load(root, s, part):
    d = pd.read_csv(find(root, f"{part}_{s}.txt"), sep=r"\s+", header=None).iloc[:, :2]; d.columns = ["unit", "cycle"]
    d["RUL"] = d.groupby("unit").cycle.transform("max") - d.cycle
    if part == "test":
        r = np.loadtxt(find(root, f"RUL_{s}.txt")).reshape(-1); d["RUL"] += r[d.unit.values - 1]
    d["y"] = d.RUL.clip(upper=CAP); return d


def window_labels(d):
    out = []
    for _, g in d.groupby("unit"):
        L = len(g); out.append(g.y.values[np.arange(min(T0, L) - 1, L)])
    return np.concatenate(out)


def stage_mix(root):
    rows = []
    for s in SUBSETS:
        tr, te = load(root, s, "train"), load(root, s, "test")
        share = lambda y: {f"p{k}": v for k, v in enumerate(np.histogram(y, EDGES)[0] / len(y))}
        for seed in SEEDS:
            units = tr.unit.unique(); p = np.random.default_rng(seed).permutation(np.sort(units))
            a, b = int(round(SPLIT[0] * len(units))), int(round(SPLIT[1] * len(units)))
            rows.append(dict(subset=s, seed=seed, set="cal", **share(window_labels(tr[tr.unit.isin(p[a:a + b])]))))
        rows.append(dict(subset=s, seed=-1, set="test_all", **share(window_labels(te))))
        last = np.loadtxt(find(root, f"RUL_{s}.txt")).clip(max=CAP)
        rows.append(dict(subset=s, seed=-1, set="test_last", **share(last)))
    return pd.DataFrame(rows)


def friedman(d, k_crit):
    rk = d.rank(axis=1).mean().sort_values(); chi, p = stats.friedmanchisquare(*[d[c] for c in d])
    k, n = d.shape[1], d.shape[0]; cd = QNEM[k_crit] * math.sqrt(k * (k + 1) / (6 * n))
    return dict(k=k, blocks=n, chi2=chi, p=p, CD=cd, ranks=rk.round(2).to_dict())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.environ.get("RESULTS_DIR", "results_cmapss"))
    ap.add_argument("--data", default=os.environ.get("CMAPSS_DIR", "data/CMAPSS"))
    args = ap.parse_args()
    out = os.path.join(args.results, "analysis"); os.makedirs(out, exist_ok=True)
    I = pd.read_csv(os.path.join(args.results, "raw_intervals.csv.gz"))
    B = pd.read_csv(os.path.join(args.results, "raw_stage_coverage.csv.gz"))
    i = I[(I.tag == "main") & (I.source == I.target) & (I.cal == "source") & (I.alpha == 0.1)]

    mix = stage_mix(args.data); mix.to_csv(os.path.join(out, "stage_mix.csv"), index=False)
    print(mix.groupby("set")[STAGES].mean().round(3))

    b = B[(B.tag == "main") & (B.source == B.target) & (B["mode"] == "all") & B.method.isin(CONF)]
    cv = b.pivot_table(index=["target", "seed", "backbone", "method"], columns="stage_idx", values="coverage").reset_index()
    rows = []
    for _, r in cv.iterrows():
        c = r[[0, 1, 2, 3, 4]].values.astype(float)
        cal = mix[(mix.set == "cal") & (mix.subset == r.target) & (mix.seed == r.seed)][STAGES].values[0]
        last = mix[(mix.set == "test_last") & (mix.subset == r.target)][STAGES].values[0]
        rows.append(dict(target=r.target, seed=r.seed, backbone=r.backbone, method=r.method,
                         cov_calmix=float(c @ cal), cov_lastmix=float(c @ last)))
    W = pd.DataFrame(rows).merge(i.pivot_table(index=["target", "seed", "backbone", "method"], columns="mode", values="PICP").reset_index(),
                                 on=["target", "seed", "backbone", "method"])
    W.to_csv(os.path.join(out, "coverage_reweighted.csv"), index=False)
    print(W.groupby("method")[["all", "cov_calmix", "last", "cov_lastmix"]].mean().reindex(CONF).round(3))

    ia = i[(i["mode"] == "all") & i.method.isin(ALL)]
    blocks = ia.groupby(["target", "seed", "method"]).Winkler.mean().unstack()[ALL]
    blocks.to_csv(os.path.join(out, "winkler_blocks.csv"))
    tests = [dict(family="all", **friedman(blocks, 17)),
             dict(family="neural", **friedman(blocks[[m for m in ALL if not m.startswith("LGBM")]], 12)),
             dict(family="lightgbm", **friedman(blocks[[m for m in ALL if m.startswith("LGBM")]], 5))]
    pd.DataFrame(tests).to_csv(os.path.join(out, "friedman_12_blocks.csv"), index=False)
    for t in tests:
        print(t["family"], f"chi2={t['chi2']:.2f} p={t['p']:.2g} CD={t['CD']:.2f}", t["ranks"])

    ib = ia.groupby(["target", "seed", "method"])[["PICP", "MPIW", "Winkler", "WorstStageCov"]].mean().reset_index()
    paired = []
    for a, r in PAIRS:
        x = ib[ib.method == a].set_index(["target", "seed"]); y = ib[ib.method == r].set_index(["target", "seed"]).loc[x.index]
        paired.append(dict(comparison=f"{a} vs {r}", blocks=len(x), d_winkler=(x.Winkler - y.Winkler).mean(),
                           wins=int((x.Winkler < y.Winkler).sum()), p_winkler=stats.wilcoxon(x.Winkler, y.Winkler).pvalue,
                           d_mpiw=(x.MPIW - y.MPIW).mean(), d_worst=(x.WorstStageCov - y.WorstStageCov).mean(),
                           p_worst=stats.wilcoxon(x.WorstStageCov, y.WorstStageCov).pvalue))
    P = pd.DataFrame(paired); P.to_csv(os.path.join(out, "paired_tests.csv"), index=False); print(P.round(4).to_string())

    se = ib.groupby("method").agg(Winkler=("Winkler", "mean"), Winkler_sd=("Winkler", "std"), n=("Winkler", "size"))
    se["Winkler_se"] = se.Winkler_sd / np.sqrt(se.n); se.reindex(ALL).round(3).to_csv(os.path.join(out, "winkler_mean_se.csv"))


if __name__ == "__main__":
    main()
