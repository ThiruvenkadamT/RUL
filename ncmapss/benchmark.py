# %% [md]
# # Conformal RUL intervals on N-CMAPSS: life-stage mix and localised calibration
#
# **Dataset:** NASA N-CMAPSS (Turbofan Engine Degradation Simulation Data Set 2), all `N-CMAPSS_DS*.h5` files found under `DATA_DIR`.
#
# Each flight is summarised into one row per flight cycle (whole-flight and cruise means of the scenario descriptors and the 14 measured sensors, flight duration and flight class). Sensor effects of the flight profile are removed with a quadratic ridge model fitted on the first cycles of the training engines. Windows of cycles are then modelled as for C-MAPSS.
#
# * Development units of all files are pooled and split by engine, within each file, into 75% / 15% / 10% (train / conformal calibration / validation), over five seeds.
# * The official test units run to failure. Predictions are saved for every cycle of every test unit, so truncated test protocols can be formed afterwards from the same predictions.
# * Models: LightGBM quantiles (median plus cross-fitted residual quantiles), a CNN with a quantile head, and a deep ensemble of five CNNs with a Gaussian head. Window length, smoothing and hyperparameters are selected by grouped cross-validation over non-calibration engines.
#
# **Running:** set `DATA_DIR` (or the `NCMAPSS_DIR` environment variable) to a folder that contains the `N-CMAPSS_DS*.h5` files. Files that cannot be read are skipped and listed in `skipped_files.json`. The cycle table, the tuning results and every finished seed are checkpointed under `RESULTS_DIR`. `NB_QUICK=1` runs a reduced configuration for testing.

# %%
import os, re, sys, time, json, math, glob, zipfile, random, copy, platform, warnings
import numpy as np
import pandas as pd
import h5py
import torch
import torch.nn as nn
import torch.nn.functional as F
import lightgbm as lgb
import optuna
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

# %% [md]
# ## 1. Configuration

# %%
CFG = dict(
    DATA_DIR="data/N-CMAPSS",
    RESULTS_DIR="results_ncmapss",
    SEEDS=[0, 1, 2, 3, 4],
    RUL_CAP=125, T0=5,
    SPLIT=(0.75, 0.15, 0.10),
    CRUISE_FRAC=0.9, BASE_CYCLES=10,
    WINDOWS=[5, 10, 15, 20], SMOOTHING=[1.0, 0.5, 0.3], PREP_FOLDS=5,
    LGB_TRIALS=15, NN_TRIALS=15, TUNE_FOLDS=3, TUNE_EPOCHS=60, TUNE_PATIENCE=8,
    EPOCHS=150, PATIENCE=20, LR_PATIENCE=6,
    N_ENSEMBLE=5, BETA_NLL=0.5,
    ALPHAS=[0.05, 0.1, 0.2, 0.3, 0.4, 0.5], MAIN_ALPHA=0.1,
    RUL_EDGES=[0, 25, 50, 75, 100, 126],
    LOCAL_BW=10.0, LOCAL_STEP=2.5,
    QUICK=False,
)
if os.environ.get("NB_QUICK") == "1": CFG["QUICK"] = True
if os.environ.get("NCMAPSS_DIR"): CFG["DATA_DIR"] = os.environ["NCMAPSS_DIR"]
if os.environ.get("RESULTS_DIR"): CFG["RESULTS_DIR"] = os.environ["RESULTS_DIR"]
if CFG["QUICK"]:
    CFG.update(SEEDS=[0], WINDOWS=[5, 10], SMOOTHING=[1.0, 0.5], PREP_FOLDS=2, LGB_TRIALS=2, NN_TRIALS=2, TUNE_FOLDS=2,
               TUNE_EPOCHS=3, TUNE_PATIENCE=2, EPOCHS=4, PATIENCE=2, N_ENSEMBLE=2)

CAP, T0 = CFG["RUL_CAP"], CFG["T0"]
EDGES = np.array(CFG["RUL_EDGES"]); NBINS = len(EDGES) - 1
EPS = 1e-6
Q_LEVELS = sorted({round(a / 2, 4) for a in CFG["ALPHAS"]} | {round(1 - a / 2, 4) for a in CFG["ALPHAS"]} | {0.5})
QIDX = {q: i for i, q in enumerate(Q_LEVELS)}; IMED = QIDX[0.5]
def qpair(a): return QIDX[round(a / 2, 4)], QIDX[round(1 - a / 2, 4)]

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RES = CFG["RESULTS_DIR"]; PRED_DIR = os.path.join(RES, "preds"); TUNE_DIR = os.path.join(RES, "tuning")
os.makedirs(PRED_DIR, exist_ok=True); os.makedirs(TUNE_DIR, exist_ok=True)
ENV = dict(python=sys.version.split()[0], torch=torch.__version__, lightgbm=lgb.__version__, optuna=optuna.__version__,
           numpy=np.__version__, pandas=pd.__version__, h5py=h5py.__version__, device=str(DEV),
           gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none", os=platform.platform())
json.dump(dict(CFG=CFG, ENV=ENV, Q_LEVELS=Q_LEVELS), open(os.path.join(RES, "config_env.json"), "w"), indent=2)
print(json.dumps(ENV, indent=1))

# %% [md]
# ## 2. Data: one row per flight cycle
# Rows of one flight share the same unit and cycle. For each flight the whole-flight mean and the cruise mean (samples with altitude at least `CRUISE_FRAC` of the flight maximum) of the four scenario descriptors and the 14 measured sensors are kept, together with the flight duration in samples, the flight class and the mean health state.

# %%
def find_files():
    """All N-CMAPSS_DS*.h5 files below DATA_DIR (links are followed)."""
    pat = re.compile(r"^n-cmapss_ds.*\.h5$", re.I); files = {}
    for dp, _, fn in os.walk(CFG["DATA_DIR"], followlinks=True):
        for f in fn:
            if pat.match(f): files.setdefault(f, os.path.join(dp, f))
    if not files:
        raise FileNotFoundError("No N-CMAPSS_DS*.h5 file found below DATA_DIR.")
    return [files[k] for k in sorted(files)]

def _names(h, key):
    return [x.decode() if isinstance(x, bytes) else str(x) for x in np.array(h[key]).ravel()]

def cycle_table(path):
    ds = re.match(r"N-CMAPSS_(DS\w+?)(-\d+)?\.h5$", os.path.basename(path), re.I).group(1).upper().replace("DS08A", "DS08a").replace("DS08C", "DS08c").replace("DS08D", "DS08d")
    out = []
    with h5py.File(path, "r") as h:
        wv, xv, av = _names(h, "W_var"), _names(h, "X_s_var"), _names(h, "A_var")
        for part in ("dev", "test"):
            W = np.asarray(h[f"W_{part}"], dtype=np.float32); X = np.asarray(h[f"X_s_{part}"], dtype=np.float32)
            A = np.asarray(h[f"A_{part}"], dtype=np.float64); Y = np.asarray(h[f"Y_{part}"], dtype=np.float64).ravel()
            unit, cyc, fc, hs = (A[:, av.index(k)] for k in ("unit", "cycle", "Fc", "hs"))
            key = unit * 10000 + cyc
            start = np.r_[0, np.flatnonzero(np.diff(key)) + 1]; cnt = np.diff(np.r_[start, len(key)])
            V = np.hstack([W, X]).astype(np.float64); names = wv + xv
            alt = W[:, wv.index("alt")]
            cru = alt >= CFG["CRUISE_FRAC"] * np.repeat(np.maximum.reduceat(alt, start), cnt)
            ncru = np.maximum(np.add.reduceat(cru.astype(np.float64), start), 1)
            mean = np.add.reduceat(V, start, axis=0) / cnt[:, None]
            cmean = np.add.reduceat(V * cru[:, None], start, axis=0) / ncru[:, None]
            d = pd.DataFrame(np.hstack([mean, cmean]), columns=[f"{n}_mean" for n in names] + [f"{n}_cru" for n in names])
            d.insert(0, "ds", ds); d.insert(1, "part", part)
            d.insert(2, "unit_no", unit[start].astype(int)); d.insert(3, "cycle", cyc[start].astype(int))
            d["dur"] = cnt.astype(np.float64); d["Fc"] = fc[start]; d["hs"] = np.add.reduceat(hs, start) / cnt
            d["rul_file"] = Y[start]
            out.append(d)
            del W, X, A, Y, V
    return pd.concat(out, ignore_index=True), wv, xv

T_DATA = time.time()
CYC_PATH = os.path.join(RES, "cycles.csv.gz")
FILES = find_files(); print("files:", [os.path.basename(f) for f in FILES])
if os.path.exists(CYC_PATH):
    CYC = pd.read_csv(CYC_PATH); WV = json.load(open(os.path.join(RES, "var_names.json")))["W"]; XV = json.load(open(os.path.join(RES, "var_names.json")))["X_s"]
else:
    parts, skipped = [], []
    for f in FILES:
        t = time.time()
        try:
            d, WV, XV = cycle_table(f)
        except OSError as e:
            skipped.append(dict(file=os.path.basename(f), error=str(e))); print(f"  {os.path.basename(f)}: skipped, file cannot be read ({e})"); continue
        parts.append(d); print(f"  {os.path.basename(f)}: {len(d)} cycles ({time.time() - t:.0f}s)")
    json.dump(skipped, open(os.path.join(RES, "skipped_files.json"), "w"), indent=1)
    CYC = pd.concat(parts, ignore_index=True); CYC.to_csv(CYC_PATH, index=False)
    json.dump(dict(W=WV, X_s=XV), open(os.path.join(RES, "var_names.json"), "w"))
CYC["uid"] = CYC.ds + "_u" + CYC.unit_no.astype(str)
UIDS = np.sort(CYC.uid.unique()); UCODE = {u: i for i, u in enumerate(UIDS)}
CYC["unit"] = CYC.uid.map(UCODE).astype(int)
CYC.sort_values(["unit", "cycle"], inplace=True); CYC.reset_index(drop=True, inplace=True)
CYC["life"] = CYC.groupby("unit").cycle.transform("max")
CYC["rul_calc"] = CYC.life - CYC.cycle
CYC["y"] = CYC.rul_file.clip(upper=CAP).astype(float)
print(f"cycle table ready in {time.time() - T_DATA:.0f}s;",
      "max |rul_file - (life - cycle)| =", float((CYC.rul_file - CYC.rul_calc).abs().max()))

COND = [f"{w}_cru" for w in WV] + [f"{w}_mean" for w in WV] + ["dur", "Fc"]
SENS = [f"{x}_mean" for x in XV] + [f"{x}_cru" for x in XV]
DEVDF = CYC[CYC.part == "dev"].reset_index(drop=True); TESTDF = CYC[CYC.part == "test"].reset_index(drop=True)
UNITS_DEV = DEVDF.groupby("unit").agg(ds=("ds", "first")).reset_index()

desc = CYC.groupby(["ds", "part"]).agg(units=("unit", "nunique"), cycles=("cycle", "size"), life_min=("life", "min"),
                                         life_mean=("life", "mean"), life_max=("life", "max")).reset_index()
desc.to_csv(os.path.join(RES, "table_dataset.csv"), index=False); print(desc.to_string(index=False))
pd.DataFrame(dict(uid=UIDS, unit=range(len(UIDS)))).to_csv(os.path.join(RES, "unit_codes.csv"), index=False)

# %% [md]
# ## 3. Pre-processing
# A quadratic ridge model maps the flight descriptors (cruise and whole-flight means of the scenario descriptors, duration and flight class) to each sensor feature. It is fitted on the first `BASE_CYCLES` cycles of the training engines only, and the residuals, z-scored with training statistics, are used together with the z-scored descriptors. A causal exponential smoothing with factor `alpha` (1 = none) is applied per engine. Windows of length `win` end at every cycle t >= T0 and are front-padded with the first cycle.

# %%
class ResidNormalizer:
    def fit(self, df):
        base = df[df.cycle <= CFG["BASE_CYCLES"]]
        self.cs = StandardScaler().fit(df[COND].values)
        self.poly = PolynomialFeatures(2, include_bias=False)
        Pb = self.poly.fit_transform(self.cs.transform(base[COND].values))
        self.ridge = Ridge(alpha=1.0).fit(Pb, base[SENS].values)
        R = self._resid(df); self.mu, self.sd = R.mean(0), np.maximum(R.std(0), 1e-8)
        return self
    def _resid(self, df):
        return df[SENS].values - self.ridge.predict(self.poly.transform(self.cs.transform(df[COND].values)))
    def transform(self, df):
        return np.hstack([(self._resid(df) - self.mu) / self.sd, self.cs.transform(df[COND].values)]).astype(np.float32)

def smooth(X, unit, alpha):
    if alpha >= 1: return X
    out = np.empty_like(X)
    for u in np.unique(unit):
        idx = np.where(unit == u)[0]
        out[idx] = pd.DataFrame(X[idx]).ewm(alpha=alpha, adjust=False).mean().values
    return out

def make_windows(X, df, win):
    Xs, keep = [], []
    unit = df.unit.values
    for u in np.unique(unit):
        idx = np.where(unit == u)[0]; f = X[idx]; L = len(idx)
        f = np.vstack([np.repeat(f[:1], win - 1, 0), f])
        allw = sliding_window_view(f, win, axis=0).transpose(0, 2, 1)
        ends = np.arange(min(T0, L) - 1, L)
        Xs.append(allw[ends]); keep.append(idx[ends])
    k = np.concatenate(keep)
    return dict(X=np.ascontiguousarray(np.concatenate(Xs)).astype(np.float32), y=df.y.values[k].astype(np.float32),
                unit=unit[k], cycle=df.cycle.values[k], life=df.life.values[k], hs=df.hs.values[k].astype(np.float32),
                rul=df.rul_file.values[k].astype(np.float32))

def window_df(df, norm, prep):
    return make_windows(smooth(norm.transform(df), df.unit.values, prep["alpha"]), df, prep["win"])

def split_units(seed):
    """Engine-level split within each file, so every failure mode is present in the training engines."""
    rng = np.random.default_rng(seed); tr, cal, val = [], [], []
    for _, g in UNITS_DEV.groupby("ds"):
        u = rng.permutation(np.sort(g.unit.values)); n = len(u)
        nc, nv = max(1, int(round(CFG["SPLIT"][1] * n))), max(1, int(round(CFG["SPLIT"][2] * n)))
        cal += list(u[:nc]); val += list(u[nc:nc + nv]); tr += list(u[nc + nv:])
    return np.array(tr), np.array(cal), np.array(val)

def cv_folds(k, seed=7):
    """Grouped folds over the non-calibration engines of the seed-0 split."""
    u_tr, _, u_val = split_units(0); pool = np.r_[u_tr, u_val]
    return pool, np.array_split(np.random.default_rng(seed).permutation(pool), k)

def fold_data(prep, tu, vu):
    a, v = DEVDF[DEVDF.unit.isin(tu)], DEVDF[DEVDF.unit.isin(vu)]
    norm = ResidNormalizer().fit(a)
    return window_df(a, norm, prep), window_df(v, norm, prep)

# %% [md]
# ## 4. Models

# %%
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
    """Median model plus tail quantiles fitted on cross-fitted residuals of the median: q_tau(x) = m(x) + r_tau(x)."""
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


# %% [md]
# ## 5. Model selection on non-calibration engines (checkpointed)
# Step 1: window length and smoothing (5-fold CV, LightGBM median model). Step 2: LightGBM hyperparameters (Optuna, grouped 3-fold CV, mean pinball loss at the 5%, 50% and 95% levels). Step 3: CNN hyperparameters (Optuna, grouped 3-fold CV, validation RMSE of the point model). The calibration engines and the test units are not used in these steps.

# %%
def _ckpt(name, fn):
    path = os.path.join(TUNE_DIR, name + ".json")
    if os.path.exists(path): return json.load(open(path))
    t0 = time.time(); out = fn(); out["_seconds"] = time.time() - t0
    json.dump(out, open(path, "w"), indent=1); return out


def tune_prep():
    pool, folds = cv_folds(CFG["PREP_FOLDS"]); rows = []
    for win in CFG["WINDOWS"]:
        for al in CFG["SMOOTHING"]:
            prep = dict(win=win, alpha=al); cv = []
            for vu in folds:
                a, v = fold_data(prep, np.setdiff1d(pool, vu), vu)
                m = fit_lgb(a, v, 0, dict(learning_rate=0.05, num_leaves=31, min_child_samples=50, colsample_bytree=0.8), [0.5])[0]["med"]
                cv.append(float(np.sqrt(np.mean((m.predict(win_feats(v["X"])) - v["y"]) ** 2))))
            rows.append(dict(win=win, alpha=al, cv_rmse=float(np.mean(cv)), cv_sd=float(np.std(cv))))
    best = min(rows, key=lambda r: r["cv_rmse"])
    return dict(win=best["win"], alpha=best["alpha"], grid=rows)

TUNE_LEVELS = (0.05, 0.5, 0.95)
def pinball(y, q, tau):
    e = y - q; return float(np.mean(np.maximum(tau * e, (tau - 1) * e)))

def tune_lgb(prep):
    pool, folds = cv_folds(CFG["TUNE_FOLDS"])
    data = [fold_data(prep, np.setdiff1d(pool, vu), vu) for vu in folds]
    def obj(trial):
        hp = dict(learning_rate=trial.suggest_float("learning_rate", 0.02, 0.1, log=True),
                  num_leaves=trial.suggest_int("num_leaves", 15, 127, log=True),
                  min_child_samples=trial.suggest_int("min_child_samples", 10, 200, log=True),
                  colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
                  reg_lambda=trial.suggest_float("reg_lambda", 1e-4, 1.0, log=True))
        loss = []
        for a, v in data:
            pq = lgb_predict(fit_lgb(a, v, 0, hp, list(TUNE_LEVELS))[0], win_feats(v["X"]))
            loss.append(np.mean([pinball(v["y"], pq[:, i], t) for i, t in enumerate(TUNE_LEVELS)]))
        return float(np.mean(loss))
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0))
    st.optimize(obj, n_trials=CFG["LGB_TRIALS"])
    return dict(hp=st.best_params, cv_pinball=st.best_value)

def tune_nn(backbone, prep):
    pool, folds = cv_folds(CFG["TUNE_FOLDS"])
    data = [fold_data(prep, np.setdiff1d(pool, vu), vu) for vu in folds]
    def obj(trial):
        hp = dict(hidden=trial.suggest_categorical("hidden", [64, 128]),
                  dropout=trial.suggest_float("dropout", 0.05, 0.4),
                  lr=trial.suggest_float("lr", 2e-4, 3e-3, log=True),
                  batch=trial.suggest_categorical("batch", [128, 256, 512]),
                  wd=trial.suggest_float("wd", 1e-6, 1e-2, log=True))
        rmse = []
        for a, v in data:
            m, _ = fit_net(backbone, "mse", a, v, 0, hp, CFG["TUNE_EPOCHS"], CFG["TUNE_PATIENCE"])
            rmse.append(float(np.sqrt(np.mean((net_out(m, v["X"])[:, 0] * CAP - v["y"]) ** 2))))
        return float(np.mean(rmse))
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0))
    st.optimize(obj, n_trials=CFG["NN_TRIALS"])
    return dict(hp=st.best_params, cv_rmse=st.best_value)

T_START = time.time()
PREP = _ckpt("prep", tune_prep); prep = dict(win=PREP["win"], alpha=PREP["alpha"]); print("preprocessing:", prep)
LGB_HP = _ckpt("lgbq", lambda: tune_lgb(prep)); print("lightgbm:", LGB_HP["hp"])
NN_HP = _ckpt("nn_cnn", lambda: tune_nn("cnn", prep)); print("cnn:", NN_HP["hp"])
print(f"model selection finished in {(time.time() - T_START) / 60:.1f} min")
pd.DataFrame([dict(model="preprocessing", **prep), dict(model="lightgbm", **LGB_HP["hp"], cv_score=LGB_HP["cv_pinball"]),
              dict(model="cnn", **NN_HP["hp"], cv_score=NN_HP["cv_rmse"])]).to_csv(os.path.join(RES, "table_hyperparameters.csv"), index=False)
pd.DataFrame(PREP["grid"]).to_csv(os.path.join(RES, "table_prep_grid.csv"), index=False)

# %% [md]
# ## 6. Training and prediction (checkpointed per seed)
# For every seed the models are trained on the training engines and predict the calibration, validation and test windows. All predictions are saved in cycles, so every conformal method and every test protocol can be evaluated from the saved files.

# %%
def run_seed(seed):
    path = os.path.join(PRED_DIR, f"seed{seed}.npz")
    if os.path.exists(path): print("skip (done): seed", seed); return
    t0 = time.time(); u_tr, u_cal, u_val = split_units(seed)
    norm = ResidNormalizer().fit(DEVDF[DEVDF.unit.isin(u_tr)])
    sets = dict(tr=window_df(DEVDF[DEVDF.unit.isin(u_tr)], norm, prep), cal=window_df(DEVDF[DEVDF.unit.isin(u_cal)], norm, prep),
                val=window_df(DEVDF[DEVDF.unit.isin(u_val)], norm, prep), test=window_df(TESTDF, norm, prep))
    out, timing = {}, []
    for k in ("cal", "val", "test"):
        for f in ("y", "unit", "cycle", "life", "hs", "rul"): out[f"{k}_{f}"] = sets[k][f]
    n_inf = sum(len(sets[k]["X"]) for k in ("cal", "val", "test"))
    models, info = fit_lgb(sets["tr"], sets["val"], seed, LGB_HP["hp"])
    ti = time.time()
    for k in ("cal", "val", "test"): out[f"{k}_lgb"] = lgb_out(models, sets[k]["X"]).astype(np.float32)
    timing.append(dict(seed=seed, model="lightgbm", **info, infer_ms_per_1k=1e6 * (time.time() - ti) / n_inf))
    hp = NN_HP["hp"]
    m_q, info = fit_net("cnn", "quant", sets["tr"], sets["val"], seed, hp)
    ti = time.time()
    for k in ("cal", "val", "test"): out[f"{k}_cnnq"] = (np.sort(net_out(m_q, sets[k]["X"]), 1) * CAP).astype(np.float32)
    timing.append(dict(seed=seed, model="cnn-quantile", **info, infer_ms_per_1k=1e6 * (time.time() - ti) / n_inf))
    mus, vrs = {k: [] for k in ("cal", "val", "test")}, {k: [] for k in ("cal", "val", "test")}; tt, ep = 0.0, []
    for e in range(CFG["N_ENSEMBLE"]):
        m_g, inf = fit_net("cnn", "gauss", sets["tr"], sets["val"], seed * 100 + e, hp); tt += inf["train_s"]; ep.append(inf["best_epoch"])
        for k in mus:
            o = net_out(m_g, sets[k]["X"]); mus[k].append(o[:, 0] * CAP); vrs[k].append((np.log1p(np.exp(o[:, 1])) + EPS) * CAP ** 2)
    for k in mus:
        mu, va = np.stack(mus[k]), np.stack(vrs[k])
        out[f"{k}_ens_mu"] = mu.mean(0).astype(np.float32); out[f"{k}_ens_sd"] = np.sqrt(va.mean(0) + mu.var(0)).astype(np.float32)
    timing.append(dict(seed=seed, model=f"cnn-deep-ensemble(x{CFG['N_ENSEMBLE']})", train_s=tt, epochs=np.nan, best_epoch=float(np.mean(ep)),
                       params=inf["params"] * CFG["N_ENSEMBLE"]))
    out["split_tr"], out["split_cal"], out["split_val"] = u_tr, u_cal, u_val
    np.savez_compressed(path, **out)
    pd.DataFrame(timing).to_csv(os.path.join(PRED_DIR, f"timing_seed{seed}.csv"), index=False)
    print(f"seed {seed}: {len(u_tr)}/{len(u_cal)}/{len(u_val)} engines, {len(sets['cal']['y'])} calibration windows, "
          f"{len(sets['test']['y'])} test windows ({time.time() - t0:.0f}s)")

for sd in CFG["SEEDS"]: run_seed(sd)

# %% [md]
# ## 7. Quick look: split conformal and localised conformal on the full test trajectories
# The full analysis (truncated protocols, floor, label-shift weighting, truncated calibration) is run on the saved predictions.

# %%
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


def quick_rows(Z, seed):
    rows = []; il, ih = qpair(CFG["MAIN_ALPHA"]); a = CFG["MAIN_ALPHA"]; ye = Z["test_y"]; b = np.digitize(ye, EDGES[1:-1])
    def add(name, lo, hi):
        lo, hi = np.clip(lo, 0, CAP), np.clip(hi, 0, CAP); cov = (ye >= lo) & (ye <= hi); w = hi - lo
        wink = w + (2 / a) * (lo - ye) * (ye < lo) + (2 / a) * (ye - hi) * (ye > hi)
        r = dict(seed=seed, method=name, PICP=cov.mean(), MPIW=w.mean(), Winkler=wink.mean())
        for k in range(NBINS): r[f"cov_{EDGES[k]}"] = cov[b == k].mean() if (b == k).any() else np.nan
        rows.append(r)
    for key, pre in (("lgb", "LGBM-"), ("cnnq", "CNN-")):
        qc, qe, yc = Z[f"cal_{key}"], Z[f"test_{key}"], Z["cal_y"]
        s = np.maximum(qc[:, il] - yc, yc - qc[:, ih]); q = conf_q(s, a)
        add(pre + "CQR", qe[:, il] - q, qe[:, ih] + q)
        ql = local_q(s, qc[:, IMED], qe[:, IMED], a, CFG["LOCAL_BW"])
        add(pre + "LCQR", qe[:, il] - ql, qe[:, ih] + ql)
        add(pre + "LCQR floor", qe[:, il] - np.maximum(ql, q), qe[:, ih] + np.maximum(ql, q))
    return rows

rows = []
for sd in CFG["SEEDS"]:
    rows += quick_rows(np.load(os.path.join(PRED_DIR, f"seed{sd}.npz")), sd)
QL_ = pd.DataFrame(rows); QL_.to_csv(os.path.join(RES, "quicklook_full_trajectories.csv"), index=False)
print(QL_.groupby("method").mean(numeric_only=True).drop(columns="seed").round(3).to_string())

# %% [md]
# ## 8. Bundle results

# %%
pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(PRED_DIR, "timing_seed*.csv"))]).to_csv(os.path.join(RES, "table_timing.csv"), index=False)
with zipfile.ZipFile("results_ncmapss.zip", "w", zipfile.ZIP_DEFLATED) as zf:
    for root, _, files in os.walk(RES):
        for f in files: zf.write(os.path.join(root, f))
print("bundle size: %.1f MB" % (os.path.getsize("results_ncmapss.zip") / 1e6))
