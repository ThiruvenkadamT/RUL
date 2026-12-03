"""Conformal calibration and evaluation helpers used by the analysis scripts.

All functions work on arrays of per-window predictions in cycles. Scores are the
CQR scores max(q_lo - y, y - q_hi) for quantile models and |y - mu| / sd for the
deep ensemble.
"""
import math
import numpy as np

CAP = 125.0
EDGES = np.array([0, 25, 50, 75, 100, 126])
ALPHA = 0.1
Q_LEVELS = sorted({round(a / 2, 4) for a in [0.05, 0.1, 0.2, 0.3, 0.4, 0.5]}
                  | {round(1 - a / 2, 4) for a in [0.05, 0.1, 0.2, 0.3, 0.4, 0.5]} | {0.5})
IL, IH, IM = Q_LEVELS.index(0.05), Q_LEVELS.index(0.95), Q_LEVELS.index(0.5)


def stage(y):
    """Life-stage index of a (true or predicted) RUL: 0-25, 25-50, 50-75, 75-100, 100+ cycles."""
    return np.digitize(y, EDGES[1:-1])


def conf_q(s, a=ALPHA):
    """Split conformal threshold: the ceil((n+1)(1-a))-th smallest score, or +inf."""
    n = len(s); k = math.ceil((n + 1) * (1 - a))
    return np.inf if k > n else np.sort(s)[k - 1]


def wquant(s, w, wt, a=ALPHA):
    """Weighted conformal threshold with calibration weights w and test-point weight wt."""
    o = np.argsort(s); s, w = s[o], w[o]; cw = np.cumsum(w)
    k = np.searchsorted(cw, (1 - a) * (cw[-1] + wt), side="left")
    return s[k] if k < len(s) else np.inf


def local_q(s, mc, me, bw, a=ALPHA, step=2.5, extra=None, wt_scale=1.0):
    """Localised threshold with a Gaussian kernel on the predicted RUL.

    s, mc: calibration scores and predicted RUL; me: predicted RUL of the evaluated windows.
    The kernel centre is rounded to a grid of `step` cycles. `extra` multiplies the kernel
    weights (label-shift weights) and `wt_scale` is the weight of the test point.
    Returns the thresholds, the Kish effective sample size and the kernel mass per window.
    """
    o = np.argsort(s); s, mc = s[o], mc[o]; ex = None if extra is None else extra[o]
    grid = np.arange(0, CAP + step, step); gi = np.clip(np.round(me / step).astype(int), 0, len(grid) - 1)
    q = np.empty(len(me)); ess = np.empty(len(me)); mass = np.empty(len(me))
    for g in np.unique(gi):
        sel = gi == g; w = np.exp(-0.5 * ((mc - grid[g]) / bw) ** 2)
        if ex is not None:
            w = w * ex
        cw = np.cumsum(w); k = np.searchsorted(cw, (1 - a) * (cw[-1] + wt_scale), side="left")
        q[sel] = s[k] if k < len(s) else np.inf
        ess[sel] = w.sum() ** 2 / (w ** 2).sum(); mass[sel] = w.sum()
    return q, ess, mass


def mondrian(sc, mc, me, min_n=50):
    """Mondrian threshold per stage of the predicted RUL (global threshold for small stages)."""
    q = np.full(len(me), conf_q(sc)); bc, be = stage(mc), stage(me)
    for b in range(len(EDGES) - 1):
        if (bc == b).sum() >= min_n:
            q[be == b] = conf_q(sc[bc == b])
    return q


def bbse(mc, yc, me):
    """Black box shift estimation of the test stage shares.

    Returns the stage weights pi_test / pi_cal and the estimated test shares.
    """
    nb = len(EDGES) - 1; pc = stage(mc); tc = stage(yc); C = np.zeros((nb, nb))
    for j in range(nb):
        for k in range(nb):
            C[j, k] = np.mean((pc == j) & (tc == k))
    mu = np.bincount(stage(me), minlength=nb) / len(me)
    w, *_ = np.linalg.lstsq(C, mu, rcond=None); w = np.clip(w, 0, None)
    pic = np.bincount(tc, minlength=nb) / len(tc); pt = w * pic; pt /= pt.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(pic > 0, pt / pic, 0), pt


def cqr_score(q, y):
    return np.maximum(q[:, IL] - y, y - q[:, IH])


def cqr_interval(qe, Q):
    return np.clip(qe[:, IL] - Q, 0, CAP), np.clip(qe[:, IH] + Q, 0, CAP)


def interval_metrics(y, lo, hi, a=ALPHA):
    """Coverage, width, Winkler score and stage coverage of intervals [lo, hi]."""
    lo, hi = np.clip(lo, 0, CAP), np.clip(hi, 0, CAP)
    cov = (y >= lo) & (y <= hi); w = hi - lo
    wk = w + (2 / a) * (lo - y) * (y < lo) + (2 / a) * (y - hi) * (y > hi); st = stage(y)
    d = dict(PICP=cov.mean(), MPIW=w.mean(), Winkler=wk.mean(), LowerCov=(y >= lo).mean(), Full=np.mean(w >= CAP - 1e-6))
    for k in range(len(EDGES) - 1):
        m = st == k; d[f"cov{k}"] = cov[m].mean() if m.any() else np.nan; d[f"n{k}"] = int(m.sum())
    m = st == 0
    d["over0"] = (y[m] < lo[m]).mean() if m.any() else np.nan    # lower bound above the true RUL near failure
    d["under0"] = (y[m] > hi[m]).mean() if m.any() else np.nan
    return d, cov
