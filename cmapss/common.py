"""Shared code of the C-MAPSS benchmark (configuration, data, pre-processing, models and uncertainty methods).

The definitions are identical to those in benchmark.py. The tuned settings are read from the tuning folder
written by benchmark.py (RESULTS_DIR/tuning), so the follow-up scripts reuse the same models without re-tuning.
"""
import os, time, json, math, glob, zipfile, random, copy, warnings, urllib.request
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F
import lightgbm as lgb
import optuna
warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ## 1. Configuration

CFG = dict(
    DATA_DIR="data/CMAPSS",
    RESULTS_DIR="results_cmapss",
    SUBSETS=["FD001", "FD002", "FD003", "FD004"],
    BACKBONES=["cnn", "lstm", "transformer"],
    SEEDS=[0, 1, 2],
    RUL_CAP=125, T0=30,                       # windows are evaluated at every cycle >= T0 (independent of window length)
    SPLIT=(0.75, 0.15, 0.10),                 # train / calibration / validation, by engine
    # preprocessing search (5-fold CV, LightGBM median model)
    WINDOWS=[30, 40, 50], SMOOTHING=[1.0, 0.5, 0.3, 0.2, 0.1], PREP_FOLDS=5,
    # hyperparameter search (grouped CV over non-calibration engines)
    LGB_TRIALS=15, NN_TRIALS=15, TUNE_FOLDS=3, TUNE_EPOCHS=60, TUNE_PATIENCE=8,
    # final training
    EPOCHS=150, PATIENCE=20, LR_PATIENCE=6,
    N_ENSEMBLE=5, MC_SAMPLES=50, BETA_NLL=0.5,
    ALPHAS=[0.05, 0.1, 0.2, 0.3, 0.4, 0.5], MAIN_ALPHA=0.1,
    RUL_EDGES=[0, 25, 50, 75, 100, 126], MONDRIAN_MIN=50,
    LOCAL_BW=10.0, LOCAL_BW_SENS=[5.0, 20.0], LOCAL_STEP=2.5,
    RATIO_CLIP=(0.02, 50.0),
    TARGET_CAL_ENGINES=[5, 10, 20], RUN_E3_RECAL=True,
    RUN_E4_DATA_EFF=True, DE_SUBSETS=["FD001", "FD004"], DE_FRACTIONS=[0.1, 0.25, 0.5, 1.0], DE_BACKBONE="lstm",
    QUICK=False,
    RESUME_FROM="",   # folder of an earlier run: reuses its tuning files and finished runs
    REFRESH_LGBM=False,  # True: recompute only the LightGBM part of runs copied from RESUME_FROM
)
if os.environ.get("NB_QUICK") == "1": CFG["QUICK"] = True
if os.environ.get("CMAPSS_DIR"): CFG["DATA_DIR"] = os.environ["CMAPSS_DIR"]
if os.environ.get("RESULTS_DIR"): CFG["RESULTS_DIR"] = os.environ["RESULTS_DIR"]
if os.environ.get("RESUME_FROM"): CFG["RESUME_FROM"] = os.environ["RESUME_FROM"]
if os.environ.get("REFRESH_LGBM") == "1": CFG["REFRESH_LGBM"] = True
if CFG["QUICK"]:
    CFG.update(SEEDS=[0], BACKBONES=["cnn"], WINDOWS=[30, 40], SMOOTHING=[1.0, 0.3], PREP_FOLDS=2,
               LGB_TRIALS=3, NN_TRIALS=2, TUNE_FOLDS=2, TUNE_EPOCHS=4, TUNE_PATIENCE=2,
               EPOCHS=6, PATIENCE=3, N_ENSEMBLE=2, MC_SAMPLES=5, DE_FRACTIONS=[0.25, 1.0], DE_SUBSETS=["FD001"], DE_BACKBONE="cnn")

CAP, T0 = CFG["RUL_CAP"], CFG["T0"]
EDGES = np.array(CFG["RUL_EDGES"]); NBINS = len(EDGES) - 1
EPS = 1e-6
Q_LEVELS = sorted({round(a / 2, 4) for a in CFG["ALPHAS"]} | {round(1 - a / 2, 4) for a in CFG["ALPHAS"]} | {0.5})
QIDX = {q: i for i, q in enumerate(Q_LEVELS)}; IMED = QIDX[0.5]
def qpair(a): return QIDX[round(a / 2, 4)], QIDX[round(1 - a / 2, 4)]

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RES = CFG["RESULTS_DIR"]; RUNS = os.path.join(RES, "runs"); TUNE_DIR = os.path.join(RES, "tuning")

# ## 2. Data

CMAPSS_URLS = ["https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip"]

def _find(name):
    m = glob.glob(os.path.join(CFG["DATA_DIR"], "**", name), recursive=True)
    return m[0] if m else None

def _extract_all_zips(root):
    done = set()
    while True:
        zips = [z for z in glob.glob(os.path.join(root, "**", "*.zip"), recursive=True) if z not in done]
        if not zips: break
        for z in zips:
            try:
                with zipfile.ZipFile(z) as zf: zf.extractall(os.path.splitext(z)[0])
            except zipfile.BadZipFile:
                print("bad zip:", z)
            done.add(z)

def ensure_data():
    if _find("train_FD001.txt"): return
    os.makedirs(CFG["DATA_DIR"], exist_ok=True)
    for url in CMAPSS_URLS:
        try:
            dst = os.path.join(CFG["DATA_DIR"], "cmapss.zip"); print("Downloading", url)
            urllib.request.urlretrieve(url, dst); _extract_all_zips(CFG["DATA_DIR"])
            if _find("train_FD001.txt"): return
        except Exception as e:
            print("Download failed:", e)
    raise FileNotFoundError("C-MAPSS not found: download it from the NASA Prognostics Center of Excellence data repository and set CFG['DATA_DIR'].")

ensure_data()
COLS = ["unit", "cycle", "set1", "set2", "set3"] + [f"s{i}" for i in range(1, 22)]
SENSORS = ["s2", "s3", "s4", "s7", "s8", "s9", "s11", "s12", "s13", "s14", "s15", "s17", "s20", "s21"]

def _read(path):
    df = pd.read_csv(path, sep=r"\s+", header=None).iloc[:, :26]; df.columns = COLS; return df

def _cond_id(df):
    return (df.set1.round(0).astype(int).astype(str) + "_" + ((df.set2 * 20).round().abs() / 20).round(2).astype(str) + "_" +
            df.set3.round(0).astype(int).astype(str))

def load_subset(sub):
    tr = _read(_find(f"train_{sub}.txt")); te = _read(_find(f"test_{sub}.txt"))
    rul = np.loadtxt(_find(f"RUL_{sub}.txt")).reshape(-1)
    tr["RUL"] = tr.groupby("unit").cycle.transform("max") - tr.cycle
    last = te.groupby("unit").cycle.transform("max")
    te["RUL"] = te.unit.map(dict(zip(np.sort(te.unit.unique()), rul))) + last - te.cycle
    for d in (tr, te):
        d["cond"] = _cond_id(d); d["y"] = d.RUL.clip(upper=CAP).astype(float)
        d.sort_values(["unit", "cycle"], inplace=True); d.reset_index(drop=True, inplace=True)
    return dict(train=tr, test=te)

DATA = {s: load_subset(s) for s in CFG["SUBSETS"]}

# ## 3. Pre-processing
# Sensors are z-scored within each operating condition (statistics from training engines; for regimes unseen in training, from the unlabelled target inputs).
# A causal exponential smoothing with factor `alpha` (1 = none) is applied per engine. Windows of length `win` end at every cycle t >= T0 and are front-padded with the first observation, so every model is evaluated on the same windows.

class CondNormalizer:
    def fit(self, df):
        self.stats = {c: (g[SENSORS].mean().values, g[SENSORS].std().replace(0, 1).fillna(1).values) for c, g in df.groupby("cond")}
        self.glob = (df[SENSORS].mean().values, df[SENSORS].std().replace(0, 1).values)
        return self
    def transform(self, df, adapt=None):
        X = df[SENSORS].values.astype(np.float64).copy(); n_adapted = 0
        for c in df.cond.unique():
            m = (df.cond == c).values
            if c in self.stats: mu, sd = self.stats[c]
            elif adapt is not None and (adapt.cond == c).sum() > 10:
                g = adapt[adapt.cond == c][SENSORS]; mu, sd = g.mean().values, g.std().replace(0, 1).values; n_adapted += 1
            else: mu, sd = self.glob
            X[m] = (X[m] - mu) / np.maximum(sd, 1e-8)
        return X.astype(np.float32), n_adapted

def smooth(X, unit, alpha):
    if alpha >= 1: return X
    out = np.empty_like(X)
    for u in np.unique(unit):
        idx = np.where(unit == u)[0]
        out[idx] = pd.DataFrame(X[idx]).ewm(alpha=alpha, adjust=False).mean().values
    return out

def make_windows(X, y, unit, win, mode="all"):
    Xs, ys, us = [], [], []
    for u in np.unique(unit):
        idx = np.where(unit == u)[0]; f, t = X[idx], y[idx]; L = len(idx)
        f = np.vstack([np.repeat(f[:1], win - 1, 0), f])
        allw = sliding_window_view(f, win, axis=0).transpose(0, 2, 1)
        ends = np.arange(min(T0, L) - 1, L) if mode == "all" else np.array([L - 1])
        Xs.append(allw[ends]); ys.append(t[ends]); us.append(np.full(len(ends), u))
    return dict(X=np.ascontiguousarray(np.concatenate(Xs)).astype(np.float32), y=np.concatenate(ys).astype(np.float32),
                unit=np.concatenate(us))

def window_df(df, norm, prep, mode, adapt=None):
    X, na = norm.transform(df, adapt)
    d = make_windows(smooth(X, df.unit.values, prep["alpha"]), df.y.values, df.unit.values, prep["win"], mode)
    d["n_adapted"] = na
    return d

def split_units(units, seed):
    perm = np.random.default_rng(seed).permutation(np.sort(units))
    n_tr, n_cal = int(round(CFG["SPLIT"][0] * len(units))), int(round(CFG["SPLIT"][1] * len(units)))
    return perm[:n_tr], perm[n_tr:n_tr + n_cal], perm[n_tr + n_cal:]

def cv_folds(sub, k, seed=7):
    """Grouped folds over the non-calibration engines of the seed-0 split."""
    u_tr, _, u_val = split_units(DATA[sub]["train"].unit.unique(), 0)
    pool = np.r_[u_tr, u_val]
    return pool, np.array_split(np.random.default_rng(seed).permutation(pool), k)

def fold_data(sub, prep, tu, vu):
    tr = DATA[sub]["train"]; norm = CondNormalizer().fit(tr[tr.unit.isin(tu)])
    return window_df(tr[tr.unit.isin(tu)], norm, prep, "all"), window_df(tr[tr.unit.isin(vu)], norm, prep, "all")

# ## 4. Models

class CNN1D(nn.Module):
    def __init__(s, nf, h, p, win):
        super().__init__()
        s.net = nn.Sequential(nn.Conv1d(nf, h // 2, 5, padding=2), nn.ReLU(), nn.Conv1d(h // 2, h, 5, padding=2), nn.ReLU(), nn.Dropout(p),
                              nn.Conv1d(h, h, 3, padding=1), nn.ReLU())
        s.out_dim = 2 * h
    def forward(s, x):
        z = s.net(x.transpose(1, 2)); return torch.cat([z.mean(-1), z[:, :, -1]], 1)

class LSTMNet(nn.Module):
    def __init__(s, nf, h, p, win):
        super().__init__(); s.rnn = nn.LSTM(nf, h, num_layers=2, batch_first=True, dropout=p); s.out_dim = h
    def forward(s, x):
        o, _ = s.rnn(x); return o[:, -1]

class TransformerNet(nn.Module):
    def __init__(s, nf, h, p, win):
        super().__init__()
        s.inp = nn.Linear(nf, h); s.pos = nn.Parameter(torch.randn(1, win, h) * 0.02)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(h, 4, 2 * h, p, batch_first=True), 2); s.out_dim = 2 * h
    def forward(s, x):
        z = s.enc(s.inp(x) + s.pos); return torch.cat([z.mean(1), z[:, -1]], 1)

BACKBONE_CLS = dict(cnn=CNN1D, lstm=LSTMNet, transformer=TransformerNet)
HEAD_OUT = dict(mse=1, gauss=2, quant=len(Q_LEVELS))

class Net(nn.Module):
    def __init__(s, backbone, head, nf, win, hp):
        super().__init__(); h, p = hp["hidden"], hp["dropout"]
        s.body = BACKBONE_CLS[backbone](nf, h, p, win)
        s.head = nn.Sequential(nn.Linear(s.body.out_dim, h), nn.ReLU(), nn.Dropout(p), nn.Linear(h, HEAD_OUT[head]))
    def forward(s, x): return s.head(s.body(x))

QT = torch.tensor(Q_LEVELS, dtype=torch.float32)
def loss_fn(head, out, y):
    if head == "mse": return F.mse_loss(out[:, 0], y)
    if head == "gauss":
        mu, var = out[:, 0], F.softplus(out[:, 1]) + EPS
        return (0.5 * (torch.log(var) + (y - mu) ** 2 / var) * var.detach() ** CFG["BETA_NLL"]).mean()
    e = y[:, None] - out; q = QT.to(out.device)
    return torch.maximum(q * e, (q - 1) * e).mean()

def val_criterion(head, out, y):
    if head == "gauss":
        mu, var = out[:, 0], F.softplus(out[:, 1]) + EPS
        return (0.5 * (torch.log(var) + (y - mu) ** 2 / var)).mean()
    return loss_fn(head, out, y)

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def fit_net(backbone, head, tr, va, seed, hp, epochs=None, patience=None):
    epochs, patience = epochs or CFG["EPOCHS"], patience or CFG["PATIENCE"]
    set_seed(seed)
    model = Net(backbone, head, tr["X"].shape[2], tr["X"].shape[1], hp).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=CFG["LR_PATIENCE"])
    Xtr, ytr = torch.tensor(tr["X"], device=DEV), torch.tensor(tr["y"] / CAP, device=DEV)
    Xva, yva = torch.tensor(va["X"], device=DEV), torch.tensor(va["y"] / CAP, device=DEV)
    best, state, wait, t0, best_ep, ep = np.inf, None, 0, time.time(), 0, 0
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(Xtr), device=DEV)
        for i in range(0, len(perm), hp["batch"]):
            b = perm[i:i + hp["batch"]]
            loss = loss_fn(head, model(Xtr[b]), ytr[b])
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        with torch.no_grad():
            vl = np.mean([val_criterion(head, model(Xva[i:i + 4096]), yva[i:i + 4096]).item() for i in range(0, len(Xva), 4096)])
        sched.step(vl)
        if vl < best - 1e-7: best, state, wait, best_ep = vl, copy.deepcopy(model.state_dict()), 0, ep + 1
        else:
            wait += 1
            if wait >= patience: break
    model.load_state_dict(state)
    return model, dict(train_s=time.time() - t0, epochs=ep + 1, best_epoch=best_ep, params=sum(p.numel() for p in model.parameters()))

@torch.no_grad()
def net_out(model, X, mc=0):
    Xt = torch.tensor(X, device=DEV)
    def one(): return torch.cat([model(Xt[i:i + 4096]) for i in range(0, len(Xt), 4096)]).cpu().numpy()
    if mc:
        model.train(); o = np.stack([one() for _ in range(mc)]); model.eval(); return o
    model.eval(); return one()

def win_feats(X):
    w = X.shape[1]; t = np.arange(w, dtype=np.float32); tc = t - t.mean()
    slope = np.einsum("t,ntf->nf", tc, X - X.mean(1, keepdims=True)) / (tc ** 2).sum()
    return np.concatenate([X[:, -1], X.mean(1), X.std(1), X.min(1), X.max(1), slope, X[:, -5:].mean(1)], 1)

LGB_BASE = dict(n_estimators=1500, subsample=0.8, subsample_freq=1)
def _lgbq(q, seed, hp):
    return lgb.LGBMRegressor(objective="quantile", alpha=q, random_state=seed, verbose=-1, **LGB_BASE, **hp)

def fit_lgb(tr, va, seed, hp, levels=None, oof_folds=5):
    """Median model plus tail quantiles learned on cross-fitted residuals.
    Over half of the training windows sit at the RUL cap, so a tail quantile fitted directly on y starts at the cap and
    early stopping halts it there. Each tail level is therefore fitted on out-of-fold residuals y - m_oof(x) (by engine)
    and added to the median: q_tau(x) = m(x) + r_tau(x)."""
    levels = levels or Q_LEVELS; t0 = time.time()
    Ftr, Fva = win_feats(tr["X"]), win_feats(va["X"]); es = [lgb.early_stopping(50, verbose=False)]
    med = _lgbq(0.5, seed, hp).fit(Ftr, tr["y"], eval_set=[(Fva, va["y"])], callbacks=es)
    res = {}
    tails = [q for q in levels if q != 0.5]
    if tails:
        oof = np.zeros(len(tr["y"]))
        for fu in np.array_split(np.random.default_rng(seed).permutation(np.unique(tr["unit"])), oof_folds):
            k = np.isin(tr["unit"], fu)
            oof[k] = _lgbq(0.5, seed, hp).fit(Ftr[~k], tr["y"][~k], eval_set=[(Fva, va["y"])], callbacks=es).predict(Ftr[k])
        r_tr, r_va = tr["y"] - oof, va["y"] - med.predict(Fva)
        for q in tails:
            res[q] = _lgbq(q, seed, hp).fit(Ftr, r_tr, eval_set=[(Fva, r_va)], callbacks=es)
    return dict(med=med, res=res, levels=list(levels)), dict(train_s=time.time() - t0, epochs=np.nan, best_epoch=np.nan, params=np.nan)

def lgb_predict(models, F):
    m = models["med"].predict(F)
    return np.stack([m if q == 0.5 else m + models["res"][q].predict(F) for q in models["levels"]], 1)

def lgb_out(models, X):
    return np.sort(lgb_predict(models, win_feats(X)), 1)

# ## 6. Uncertainty methods and metrics
# * Split conformal (SCP), normalised conformal (NCP), CQR and Mondrian CQR by predicted life stage (MCQR).
# * **LCQR / DeepEns+LNCP:** each test window gets its own threshold from calibration scores weighted by $K((\hat m_i-\hat m)/h)$, a Gaussian kernel on the predicted RUL (bandwidth $h$ = 10 cycles; 5 and 20 reported as sensitivity).
# * **WCQR:** weighted conformal prediction with density ratios $\hat r(x)=\hat p/(1-\hat p)$ from a cross-fitted LightGBM classifier that separates calibration windows from the windows being evaluated (labels of the evaluated windows are never used).

CONFORMAL = {"MCD+NCP", "DeepEns+NCP", "DeepEns+LNCP", "SCP", "CQR", "MCQR", "LCQR", "WCQR",
             "LGBM-CQR", "LGBM-MCQR", "LGBM-LCQR", "LGBM-WCQR"}

def conf_q(scores, a):
    n = len(scores); k = math.ceil((n + 1) * (1 - a))
    return np.inf if k > n else np.sort(scores)[k - 1]

def weighted_q(s_sorted, w_sorted, wt, a):
    cw = np.cumsum(w_sorted)
    k = np.searchsorted(cw, (1 - a) * (cw[-1] + wt), side="left")
    q = np.full(len(wt), np.inf); ok = k < len(s_sorted); q[ok] = s_sorted[k[ok]]
    return q

def local_q(scores, mc, me, a, bw, step=None):
    """Kernel-localised conformal threshold on the predicted RUL; one threshold per evaluated window."""
    step = step or CFG["LOCAL_STEP"]
    o = np.argsort(scores); s, m = scores[o], mc[o]
    grid = np.arange(0, CAP + step, step); gi = np.clip(np.round(me / step).astype(int), 0, len(grid) - 1)
    q = np.empty(len(me))
    for g in np.unique(gi):
        sel = gi == g
        q[sel] = weighted_q(s, np.exp(-0.5 * ((m - grid[g]) / bw) ** 2), np.ones(sel.sum()), a)
    return q

def density_ratio(F_cal, F_eval, seed=0):
    X = np.vstack([F_cal, F_eval]); z = np.r_[np.zeros(len(F_cal)), np.ones(len(F_eval))]
    p = np.zeros(len(z)); fold = np.random.default_rng(seed).integers(0, 2, len(z))
    for f in (0, 1):
        clf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=50, subsample=0.8,
                                 subsample_freq=1, colsample_bytree=0.8, class_weight="balanced", random_state=seed, verbose=-1)
        clf.fit(X[fold != f], z[fold != f]); p[fold == f] = clf.predict_proba(X[fold == f])[:, 1]
    p = np.clip(p, 1e-4, 1 - 1e-4); r = np.clip(p / (1 - p), *CFG["RATIO_CLIP"])
    return r[:len(F_cal)], r[len(F_cal):]

def build_intervals(Pc, yc, Pe, ratio=None, sens=False):
    I = {}
    def put(m, a, lo, hi): I.setdefault(m, {})[a] = (np.clip(lo, 0, CAP), np.clip(hi, 0, CAP))
    bws = [CFG["LOCAL_BW"]] + (CFG["LOCAL_BW_SENS"] if sens else [])
    for a in CFG["ALPHAS"]:
        z = stats.norm.ppf(1 - a / 2)
        if "mse_mu" in Pe:
            q = conf_q(np.abs(yc - Pc["mse_mu"]), a); put("SCP", a, Pe["mse_mu"] - q, Pe["mse_mu"] + q)
        for k, name in (("mcd", "MCD"), ("ens", "DeepEns")):
            if f"{k}_mu" not in Pe: continue
            mu, sd = Pe[f"{k}_mu"], np.maximum(Pe[f"{k}_sd"], EPS)
            put(name, a, mu - z * sd, mu + z * sd)
            sc = np.abs(yc - Pc[f"{k}_mu"]) / np.maximum(Pc[f"{k}_sd"], EPS)
            q = conf_q(sc, a); put(name + "+NCP", a, mu - q * sd, mu + q * sd)
            if k == "ens":
                ql = local_q(sc, Pc["ens_mu"], mu, a, CFG["LOCAL_BW"]); put("DeepEns+LNCP", a, mu - ql * sd, mu + ql * sd)
        if "g_mu" in Pe:
            put("Gauss", a, Pe["g_mu"] - z * Pe["g_sd"], Pe["g_mu"] + z * Pe["g_sd"])
        for key, pre in (("qr", ""), ("lgb", "LGBM-")):
            if key not in Pe: continue
            il, ih = qpair(a); qc, qe = Pc[key], Pe[key]; lo0, hi0 = qe[:, il], qe[:, ih]
            put(pre + "QR", a, lo0, hi0)
            s = np.maximum(qc[:, il] - yc, yc - qc[:, ih]); q = conf_q(s, a)
            put(pre + "CQR", a, lo0 - q, hi0 + q)
            bc, be = np.digitize(qc[:, IMED], EDGES[1:-1]), np.digitize(qe[:, IMED], EDGES[1:-1]); qm = np.full(len(qe), q)
            for b in range(NBINS):
                if (bc == b).sum() >= CFG["MONDRIAN_MIN"]: qm[be == b] = conf_q(s[bc == b], a)
            put(pre + "MCQR", a, lo0 - qm, hi0 + qm)
            for bw in bws:
                ql = local_q(s, qc[:, IMED], qe[:, IMED], a, bw)
                put(pre + "LCQR" + ("" if bw == CFG["LOCAL_BW"] else f"@{bw:g}"), a, lo0 - ql, hi0 + ql)
            if ratio is not None:
                rc, re = ratio; o = np.argsort(s)
                qw = weighted_q(s[o], rc[o], re, a); put(pre + "WCQR", a, lo0 - qw, hi0 + qw)
    return I

def point_preds(Pe):
    out = {}
    for k, name in (("mse_mu", "MSE"), ("mcd_mu", "MCD"), ("g_mu", "Gauss"), ("ens_mu", "DeepEns")):
        if k in Pe: out[name] = Pe[k]
    if "qr" in Pe: out["QR-median"] = Pe["qr"][:, IMED]
    if "lgb" in Pe: out["LGBM-median"] = Pe["lgb"][:, IMED]
    return out

def imetrics(y, lo, hi, a):
    cov = (y >= lo) & (y <= hi); w = hi - lo
    wink = w + (2 / a) * (lo - y) * (y < lo) + (2 / a) * (y - hi) * (y > hi)
    b = np.digitize(y, EDGES[1:-1]); bc = [cov[b == k].mean() for k in range(NBINS) if (b == k).sum() >= 20]
    return dict(PICP=cov.mean(), MPIW=w.mean(), NMPIW=w.mean() / CAP, Winkler=wink.mean(), LowerCov=(y >= lo).mean(),
                WorstStageCov=min(bc) if bc else np.nan, FullWidthFrac=float(np.mean(w >= CAP - 1e-6)), n=len(y))

def pmetrics(y, yh):
    d = yh - y; s = np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)
    return dict(RMSE=np.sqrt(np.mean(d ** 2)), MAE=np.mean(np.abs(d)), Score=s.sum(), ScoreMean=s.mean(), n=len(y))


def prepare(source, seed, frac, targets, do_recal):
    prep = dict(win=PREP[source]["win"], alpha=PREP[source]["alpha"])
    tr = DATA[source]["train"]; u_tr, u_cal, u_val = split_units(tr.unit.unique(), seed)
    if frac < 1: u_tr = u_tr[:max(3, int(round(frac * len(u_tr))))]
    norm = CondNormalizer().fit(tr[tr.unit.isin(u_tr)])
    S = dict(tr=window_df(tr[tr.unit.isin(u_tr)], norm, prep, "all"), cal=window_df(tr[tr.unit.isin(u_cal)], norm, prep, "all"),
             val=window_df(tr[tr.unit.isin(u_val)], norm, prep, "all"), n_train_engines=len(u_tr), targets={}, prep=prep)
    Fcal = win_feats(S["cal"]["X"])
    for t in targets:
        te = DATA[t]["test"]
        T = dict(all=window_df(te, norm, prep, "all", adapt=te), last=window_df(te, norm, prep, "last", adapt=te), ratio={})
        for mode in ("all", "last"):
            T["ratio"][("source", mode)] = density_ratio(Fcal, win_feats(T[mode]["X"]), seed)
        if do_recal and t != source:
            trT = DATA[t]["train"]; eng = np.random.default_rng(1000 + seed).permutation(np.sort(trT.unit.unique()))[:max(CFG["TARGET_CAL_ENGINES"])]
            T["recal"] = window_df(trT[trT.unit.isin(eng)], norm, prep, "all", adapt=te); T["recal_order"] = eng
            Fr = win_feats(T["recal"]["X"])
            for n in CFG["TARGET_CAL_ENGINES"]:
                mk = np.isin(T["recal"]["unit"], eng[:n])
                for mode in ("all", "last"):
                    T["ratio"][(n, mode)] = density_ratio(Fr[mk], win_feats(T[mode]["X"]), seed)
        S["targets"][t] = T
    return S


PREP = {s: json.load(open(os.path.join(TUNE_DIR, f"prep_{s}.json"))) for s in CFG["SUBSETS"]}
LGB_HP = {s: json.load(open(os.path.join(TUNE_DIR, f"lgbq_{s}.json"))) for s in CFG["SUBSETS"]}
NN_HP = {(s, b): json.load(open(os.path.join(TUNE_DIR, f"nn_{s}_{b}.json"))) for s in CFG["SUBSETS"] for b in CFG["BACKBONES"]
         if os.path.exists(os.path.join(TUNE_DIR, f"nn_{s}_{b}.json"))}
