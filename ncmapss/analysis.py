"""Conformal calibration on N-CMAPSS under the full, truncated and last-cycle test protocols.

Reads the predictions written by benchmark.py (one file per seed) and evaluates CQR (NCP for the deep
ensemble), Mondrian CQR, localised CQR, localised CQR with the global floor, label-shift weighting with
estimated and true stage shares, and calibration on length-matched truncated engines.

Protocols:
    full   every cycle of the run-to-failure test engines;
    trunc  each test engine cut at a fraction of its life drawn from the observed-to-total life ratios of the
           C-MAPSS test engines (20 draws per seed), all cycles up to the cut;
    last   the last window of each truncated engine.

Usage:
    python ncmapss/analysis.py --pred results_ncmapss/preds --cmapss data/CMAPSS
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from conformal_tools import IH, IL, IM, bbse, conf_q, interval_metrics, local_q, mondrian, stage, wquant  # noqa: E402

N_DRAWS = 20; N_TRUNC = 20; N_BOOT = 1000; BW = 10; Z90 = 1.6449


def cmapss_fractions(root):
    """Observed-to-total life ratios of the 707 C-MAPSS test engines (rounded to three decimals)."""
    fr = []
    for s in ["FD001", "FD002", "FD003", "FD004"]:
        te = pd.read_csv(glob.glob(os.path.join(root, "**", f"test_{s}.txt"), recursive=True)[0], sep=r"\s+", header=None)
        L = te.groupby(0).size().sort_index().values
        R = np.loadtxt(glob.glob(os.path.join(root, "**", f"RUL_{s}.txt"), recursive=True)[0])
        fr += list(L / (L + R))
    return np.round(fr, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="results_ncmapss/preds")
    ap.add_argument("--cmapss", default=os.environ.get("CMAPSS_DIR", "data/CMAPSS"))
    ap.add_argument("--out", default="results_ncmapss/analysis")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    np.seterr(divide="ignore", invalid="ignore")
    FR = cmapss_fractions(args.cmapss)
    rows, boot, mix, essr = [], [], [], []; rng0 = np.random.default_rng(12345)
    seeds = sorted(int(os.path.basename(f)[4:-4]) for f in glob.glob(os.path.join(args.pred, "seed*.npz")))
    for sd in seeds:
        Z = np.load(os.path.join(args.pred, f"seed{sd}.npz")); yc, uc, cc = Z["cal_y"], Z["cal_unit"], Z["cal_cycle"]
        yt, ut, ct, lt = Z["test_y"], Z["test_unit"], Z["test_cycle"], Z["test_life"]
        pic = np.bincount(stage(yc), minlength=5) / len(yc)
        rng = np.random.default_rng(500 + sd); eng = np.unique(ut); Lt = {e: lt[ut == e][0] for e in eng}
        prot = {"full": [np.arange(len(yt))], "trunc": [], "last": []}; TLs = []
        for _ in range(N_DRAWS):
            keep, last, TL = [], [], []
            for e in eng:
                ie = np.where(ut == e)[0]; cut = max(int(np.ceil(rng.choice(FR) * Lt[e])), ct[ie].min())
                k = ie[ct[ie] <= cut]; keep.append(k); last.append(k[-1:]); TL.append(cut)
            prot["trunc"].append(np.concatenate(keep)); prot["last"].append(np.concatenate(last)); TLs.append(np.array(TL))
        for p, idxs in prot.items():
            ys = np.concatenate([yt[i] for i in idxs])
            mix.append(dict(seed=sd, set=p, **{f"p{k}": v for k, v in enumerate(np.bincount(stage(ys), minlength=5) / len(ys))}))
        mix.append(dict(seed=sd, set="cal", **{f"p{k}": v for k, v in enumerate(pic)}))
        for key, tag in (("lgb", "LGBM"), ("cnnq", "CNN"), ("ens", "DeepEns")):
            if key == "ens":
                muc, sdc = Z["cal_ens_mu"], np.maximum(Z["cal_ens_sd"], 1e-6); sc = np.abs(yc - muc) / sdc; mc = muc
            else:
                qc = Z[f"cal_{key}"]; sc = np.maximum(qc[:, IL] - yc, yc - qc[:, IH]); mc = qc[:, IM]
            for p, idxs in prot.items():
                for r, ii in enumerate(idxs):
                    if key == "ens":
                        mu, sdv = Z["test_ens_mu"][ii], np.maximum(Z["test_ens_sd"][ii], 1e-6); me = mu
                        interval = lambda Q, mu=mu, sdv=sdv: (mu - Q * sdv, mu + Q * sdv)
                    else:
                        qe = Z[f"test_{key}"][ii]; me = qe[:, IM]
                        interval = lambda Q, qe=qe: (qe[:, IL] - Q, qe[:, IH] + Q)
                    ye = yt[ii]; ue = ut[ii]
                    Qg = conf_q(sc); Ql, ess, mass = local_q(sc, mc, me, BW)
                    M = {"CQR": np.full(len(me), Qg), "MCQR": mondrian(sc, mc, me), "LCQR": Ql, "LCQR floor": np.maximum(Ql, Qg)}
                    if key == "ens":
                        M["uncal"] = np.full(len(me), Z90)
                    wst, _ = bbse(mc, yc, me); M["LS-CQR"] = np.full(len(me), wquant(sc, wst[stage(yc)], wst.max()))
                    pt = np.bincount(stage(ye), minlength=5) / len(ye); wo = np.where(pic > 0, pt / pic, 0)
                    M["LS-CQR oracle"] = np.full(len(me), wquant(sc, wo[stage(yc)], wo.max()))
                    if p != "full":
                        TL = TLs[r]; rr = np.random.default_rng(1000 + sd * 100 + r); tri, lai = [], []
                        for e in np.unique(uc):
                            ie = np.where(uc == e)[0]; L = cc[ie].max(); cand = TL[TL < L]
                            if len(cand) == 0:
                                cand = np.array([L])
                            for _ in range(N_TRUNC):
                                length = rr.choice(cand); k = ie[cc[ie] <= max(length, cc[ie].min())]; tri.append(k); lai.append(k[-1:])
                        tidx = np.concatenate(tri if p == "trunc" else lai)
                        Qt = conf_q(sc[tidx]); M["TR-CQR"] = np.full(len(me), Qt)
                        Qtl = local_q(sc[tidx], mc[tidx], me, BW)[0]; M["TR-LCQR"] = Qtl; M["TR-LCQR floor"] = np.maximum(Qtl, Qt)
                    for m, Q in M.items():
                        lo, hi = interval(Q); d, cov = interval_metrics(ye, lo, hi)
                        d.update(seed=sd, protocol=p, draw=r, model=tag, method=m,
                                 calmix=sum(pic[k] * d[f"cov{k}"] for k in range(4) if not np.isnan(d[f"cov{k}"])),
                                 inf=float(np.mean(~np.isfinite(Q))))
                        rows.append(d)
                        if p == "full" and m in ("CQR", "LCQR", "LCQR floor"):
                            idx = {e: np.where(ue == e)[0] for e in np.unique(ue)}; bs = []
                            for _ in range(N_BOOT):
                                pk = rng0.choice(list(idx), len(idx)); bs.append(cov[np.concatenate([idx[e] for e in pk])].mean())
                            boot.append(dict(seed=sd, model=tag, method=m, picp=cov.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
                    if p == "full":
                        nf = stage(me) == 0
                        essr.append(dict(seed=sd, model=tag, n_cal=len(yc), cal_pred0=int((stage(mc) == 0).sum()),
                                         ess_med=float(np.median(ess[nf])), ess_min=float(ess[nf].min()),
                                         mass_min=float(mass[nf].min()), inf=float(np.mean(~np.isfinite(Ql)))))
    R = pd.DataFrame(rows); R.to_csv(os.path.join(args.out, "results.csv"), index=False)
    pd.DataFrame(boot).to_csv(os.path.join(args.out, "bootstrap.csv"), index=False)
    pd.DataFrame(mix).to_csv(os.path.join(args.out, "stage_mix.csv"), index=False)
    pd.DataFrame(essr).to_csv(os.path.join(args.out, "ess.csv"), index=False)
    s = R.groupby(["protocol", "model", "method", "seed"])[["PICP", "Winkler", "cov0", "calmix"]].mean()
    print(s.groupby(["protocol", "model", "method"]).mean().round(3).to_string())


if __name__ == "__main__":
    main()
