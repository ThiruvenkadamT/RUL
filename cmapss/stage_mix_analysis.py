"""Stage-mix corrections, global floor, bandwidth selection, bootstrap and effective sample size.

Reads the per-window predictions written by predict_windows.py and evaluates, for every subset and seed,
on the all-cycle and last-cycle test protocols:
    CQR, Mondrian CQR, localised CQR (h = 10), localised CQR with the global floor (near failure and everywhere),
    localised CQR with h selected on the validation engines, label-shift weighted CQR with estimated (BBSE)
    and true stage shares, label-shift weighted LCQR, and calibration on length-matched truncated engines.
Writes results_<model>.csv, bootstrap_<model>.csv, ess_<model>.csv and bandwidth_<model>.csv.

Usage:
    python cmapss/stage_mix_analysis.py --model lightgbm
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from conformal_tools import (IM, bbse, conf_q, cqr_interval, cqr_score, interval_metrics, local_q, mondrian,  # noqa: E402
                             stage, wquant)

N_TRUNC = 20          # truncations per calibration engine
N_BOOT = 1000         # engine-level bootstrap resamples
BANDWIDTHS = [2.5, 5, 10, 20, 40]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["lightgbm", "cnn"], required=True)
    ap.add_argument("--pred", default=os.path.join(os.environ.get("RESULTS_DIR", "results_cmapss"), "predictions"))
    ap.add_argument("--out", default=os.path.join(os.environ.get("RESULTS_DIR", "results_cmapss"), "analysis"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    pfx, tag = ("lgb", "LGBM") if args.model == "lightgbm" else ("cnnq", "CNN")
    np.seterr(divide="ignore", invalid="ignore")
    rng0 = np.random.default_rng(12345)
    rows, boot, essrows, hsel = [], [], [], []
    for f in sorted(glob.glob(os.path.join(args.pred, f"{pfx}_*.npz"))):
        Z = np.load(f); name = os.path.basename(f)[:-4]; sub = name.split("_")[1]; seed = int(name.split("_s")[-1])
        qc, yc, uc, cc = Z["cal_q"], Z["cal_y"], Z["cal_u"], Z["cal_c"]; mc = qc[:, IM]; sc = cqr_score(qc, yc)
        pic = np.bincount(stage(yc), minlength=5) / len(yc)
        # length-matched truncation of the calibration engines (uses only the observed test lengths)
        TL = Z["test_len"]; rng = np.random.default_rng(1000 + seed); tr_idx = []; last_idx = []
        for e in np.unique(uc):
            ie = np.where(uc == e)[0]; L = cc[ie].max(); cand = TL[TL < L]
            for _ in range(N_TRUNC):
                length = rng.choice(cand); keep = ie[cc[ie] <= max(length, cc[ie].min())]
                tr_idx.append(keep); last_idx.append(keep[-1:])
        tr_idx = np.concatenate(tr_idx); last_idx = np.concatenate(last_idx)
        trmix = np.bincount(stage(yc[tr_idx]), minlength=5) / len(tr_idx)
        # bandwidth selected on the validation engines
        qv, yv = Z["val_q"], Z["val_y"]; best = None
        for h in BANDWIDTHS:
            Ql, _, _ = local_q(sc, mc, qv[:, IM], h); lo, hi = cqr_interval(qv, Ql)
            wk = interval_metrics(yv, lo, hi)[0]["Winkler"]
            if best is None or wk < best[1]:
                best = (h, wk)
        hsel.append(dict(subset=sub, seed=seed, h=best[0]))
        for mode in ["all", "last"]:
            qe, ye, ue = Z[mode + "_q"], Z[mode + "_y"], Z[mode + "_u"]; me = qe[:, IM]
            Qg = conf_q(sc); Ql, ess, mass = local_q(sc, mc, me, 10)
            M = {tag + "-CQR": np.full(len(me), Qg), tag + "-MCQR": mondrian(sc, mc, me), tag + "-LCQR": Ql,
                 tag + "-LCQR floor <25": np.where(me < 25, np.maximum(Ql, Qg), Ql),
                 tag + "-LCQR floor all": np.maximum(Ql, Qg),
                 tag + "-LCQR h val": local_q(sc, mc, me, best[0])[0]}
            w_st, pt = bbse(mc, yc, me); wi = w_st[stage(yc)]
            M[tag + "-LS-CQR"] = np.full(len(me), wquant(sc, wi, w_st.max()))
            pt_or = np.bincount(stage(ye), minlength=5) / len(ye); w_or = np.where(pic > 0, pt_or / pic, 0)
            M[tag + "-LS-CQR oracle"] = np.full(len(me), wquant(sc, w_or[stage(yc)], w_or.max()))
            M[tag + "-LS-LCQR"] = local_q(sc, mc, me, 10, extra=wi, wt_scale=w_st.max())[0]
            tidx = tr_idx if mode == "all" else last_idx
            M[tag + "-TR-CQR"] = np.full(len(me), conf_q(sc[tidx]))
            M[tag + "-TR-LCQR"] = local_q(sc[tidx], mc[tidx], me, 10)[0]
            M[tag + "-TR-LCQR floor"] = np.maximum(M[tag + "-TR-LCQR"], conf_q(sc[tidx]))
            for m, Q in M.items():
                lo, hi = cqr_interval(qe, Q); d, cov = interval_metrics(ye, lo, hi)
                d.update(subset=sub, seed=seed, mode=mode, method=m, calmix=sum(pic[k] * d[f"cov{k}"] for k in range(5)),
                         inf_frac=float(np.mean(~np.isfinite(Q))))
                if m == tag + "-LS-CQR":
                    d["pi_test_est"] = pt.round(3).tolist(); d["pi_test_true"] = pt_or.round(3).tolist()
                if m == tag + "-TR-CQR":
                    d["trmix"] = trmix.round(3).tolist()
                rows.append(d)
                if mode == "all" and m in tuple(tag + x for x in ("-CQR", "-LCQR", "-LCQR floor <25", "-LCQR floor all",
                                                                   "-TR-LCQR", "-LS-LCQR")):
                    eng = np.unique(ue); idx = {e: np.where(ue == e)[0] for e in eng}; bs = []
                    for _ in range(N_BOOT):
                        pick = rng0.choice(eng, len(eng)); bs.append(cov[np.concatenate([idx[e] for e in pick])].mean())
                    boot.append(dict(subset=sub, seed=seed, method=m, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                                     picp=cov.mean()))
            if mode == "all":
                nf = stage(me) == 0; tf = stage(ye) == 0
                essrows.append(dict(subset=sub, seed=seed, n_cal=len(yc), n_cal_engines=len(np.unique(uc)),
                                    ess_pred0_median=float(np.median(ess[nf])) if nf.any() else np.nan,
                                    ess_pred0_min=float(ess[nf].min()) if nf.any() else np.nan,
                                    ess_true0_median=float(np.median(ess[tf])),
                                    mass_pred0_min=float(mass[nf].min()) if nf.any() else np.nan,
                                    inf_local=float(np.mean(~np.isfinite(Ql))), cal_windows_pred0=int((stage(mc) == 0).sum())))
    R = pd.DataFrame(rows); R.to_csv(os.path.join(args.out, f"results_{pfx}.csv"), index=False)
    pd.DataFrame(boot).to_csv(os.path.join(args.out, f"bootstrap_{pfx}.csv"), index=False)
    pd.DataFrame(essrows).to_csv(os.path.join(args.out, f"ess_{pfx}.csv"), index=False)
    pd.DataFrame(hsel).to_csv(os.path.join(args.out, f"bandwidth_{pfx}.csv"), index=False)
    cols = ["PICP", "MPIW", "Winkler", "calmix", "cov0", "cov1", "cov2", "cov3", "cov4", "over0", "inf_frac"]
    pd.set_option("display.width", 200)
    for mode in ["all", "last"]:
        print(mode); print(R[R["mode"] == mode].groupby("method")[cols].mean().round(3).to_string())


if __name__ == "__main__":
    main()
