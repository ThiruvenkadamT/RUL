# %% [md]
# # Uncertainty quantification for RUL prediction on C-MAPSS: life-stage coverage, localised calibration and fleet shift
#
# **Data:** NASA C-MAPSS turbofan degradation simulation (FD001–FD004).
#
# * Engines are split 75% / 15% / 10% (train / conformal calibration / validation) for each seed. Calibration engines are never used for model selection.
# * Window length and causal exponential smoothing are chosen per subset by 5-fold cross-validation over non-calibration engines.
# * LightGBM tail quantiles are fitted on cross-fitted residuals of the median model. LightGBM (mean pinball loss at the 5%, 50% and 95% levels) and every neural backbone (validation RMSE) are tuned with Optuna by grouped 3-fold cross-validation over non-calibration engines.
# * Localised conformal calibration (LCQR, DeepEns+LNCP) weights the calibration scores by a Gaussian kernel on the predicted RUL.
# * Weighted conformal prediction with classifier-estimated density ratios (WCQR) is included as a label-free shift baseline.
#
# | Exp. | Question |
# |---|---|
# | E1 | Coverage, width and stage-wise coverage within each subset |
# | E2 | Coverage when training on one subset and testing on another |
# | E3 | Labelled target engines needed to restore coverage |
# | E4 | Effect of the number of training engines |
#
# **Running:** set `DATA_DIR` (or the `CMAPSS_DIR` environment variable) to a folder containing the C-MAPSS text files; if they are missing, the notebook tries to download them. Tuning results and finished runs are checkpointed under `RESULTS_DIR`, so an interrupted run resumes. `NB_QUICK=1` runs a reduced configuration for testing.

# %%
import os, sys, time, json, math, glob, zipfile, random, pickle, copy, platform, warnings, urllib.request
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

# %% [md]
# ## 1. Configuration

# %%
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
os.makedirs(RUNS, exist_ok=True); os.makedirs(TUNE_DIR, exist_ok=True)
if CFG["RESUME_FROM"]:
    import shutil
    for src, dst in (("tuning/*.json", TUNE_DIR), ("runs/*.pkl", RUNS)):
        for f in glob.glob(os.path.join(CFG["RESUME_FROM"], "**", src), recursive=True):
            if not os.path.exists(os.path.join(dst, os.path.basename(f))): shutil.copy(f, dst)
    print("resumed:", len(os.listdir(TUNE_DIR)), "tuning files,", len(os.listdir(RUNS)), "runs")
ENV = dict(python=sys.version.split()[0], torch=torch.__version__, lightgbm=lgb.__version__, optuna=optuna.__version__,
           numpy=np.__version__, pandas=pd.__version__, device=str(DEV),
           gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none", os=platform.platform())
json.dump(dict(CFG=CFG, ENV=ENV, Q_LEVELS=Q_LEVELS), open(os.path.join(RES, "config_env.json"), "w"), indent=2)
print(json.dumps(ENV, indent=1))

# %% [md]
# ## 2. Data

# %%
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
desc = pd.DataFrame([dict(subset=s, train_engines=d["train"].unit.nunique(), test_engines=d["test"].unit.nunique(),
                          train_rows=len(d["train"]), test_rows=len(d["test"]), conditions=d["train"].cond.nunique(),
                          min_test_len=d["test"].groupby("unit").size().min()) for s, d in DATA.items()])
desc.to_csv(os.path.join(RES, "table_dataset.csv"), index=False); print(desc)

# %% [md]
# ## 3. Pre-processing
# Sensors are z-scored within each operating condition (statistics from training engines; for regimes unseen in training, from the unlabelled target inputs).
# A causal exponential smoothing with factor `alpha` (1 = none) is applied per engine. Windows of length `win` end at every cycle t >= T0 and are front-padded with the first observation, so every model is evaluated on the same windows.

# %%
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

# %% [md]
# ## 5. Model selection on non-calibration engines (checkpointed)
# Step 1: window length and smoothing per subset (5-fold CV, LightGBM median model).
# Step 2: LightGBM hyperparameters per subset (Optuna, grouped 3-fold CV, pinball loss at the median).
# Step 3: neural hyperparameters per subset and backbone (Optuna, grouped 3-fold CV, validation RMSE of the point model).
# The calibration engines and the test sets are not used in any of these steps.

# %%
def _ckpt(name, fn):
    path = os.path.join(TUNE_DIR, name + ".json")
    if os.path.exists(path): return json.load(open(path))
    t0 = time.time(); out = fn(); out["_seconds"] = time.time() - t0
    json.dump(out, open(path, "w"), indent=1); return out

def tune_prep(sub):
    pool, folds = cv_folds(sub, CFG["PREP_FOLDS"]); rows = []
    for win in CFG["WINDOWS"]:
        for al in CFG["SMOOTHING"]:
            prep = dict(win=win, alpha=al); cv = []
            for vu in folds:
                a, v = fold_data(sub, prep, np.setdiff1d(pool, vu), vu)
                m = fit_lgb(a, v, 0, dict(learning_rate=0.05, num_leaves=31, min_child_samples=50, colsample_bytree=0.8), [0.5])[0]["med"]
                cv.append(float(np.sqrt(np.mean((m.predict(win_feats(v["X"])) - v["y"]) ** 2))))
            rows.append(dict(win=win, alpha=al, cv_rmse=float(np.mean(cv)), cv_sd=float(np.std(cv))))
    best = min(rows, key=lambda r: r["cv_rmse"])
    return dict(win=best["win"], alpha=best["alpha"], grid=rows)

TUNE_LEVELS = (0.05, 0.5, 0.95)
def pinball(y, q, tau):
    e = y - q; return float(np.mean(np.maximum(tau * e, (tau - 1) * e)))

def tune_lgb(sub, prep):
    """Objective: mean pinball loss at the 5%, 50% and 95% levels, so that the tail quantile models are tuned as well."""
    pool, folds = cv_folds(sub, CFG["TUNE_FOLDS"])
    data = [fold_data(sub, prep, np.setdiff1d(pool, vu), vu) for vu in folds]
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

def tune_nn(sub, backbone, prep):
    pool, folds = cv_folds(sub, CFG["TUNE_FOLDS"])
    data = [fold_data(sub, prep, np.setdiff1d(pool, vu), vu) for vu in folds]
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
PREP, LGB_HP, NN_HP = {}, {}, {}
for sub in CFG["SUBSETS"]:
    PREP[sub] = _ckpt(f"prep_{sub}", lambda: tune_prep(sub)); prep = dict(win=PREP[sub]["win"], alpha=PREP[sub]["alpha"])
    print(sub, "preprocessing:", prep)
    LGB_HP[sub] = _ckpt(f"lgbq_{sub}", lambda: tune_lgb(sub, prep)); print("  lightgbm:", LGB_HP[sub]["hp"])
    for bb in CFG["BACKBONES"]:
        NN_HP[(sub, bb)] = _ckpt(f"nn_{sub}_{bb}", lambda: tune_nn(sub, bb, prep)); print(f"  {bb}:", NN_HP[(sub, bb)]["hp"])
print(f"model selection finished in {(time.time() - T_START) / 60:.1f} min")

hp_rows = []
for sub in CFG["SUBSETS"]:
    hp_rows.append(dict(subset=sub, model="preprocessing", **{k: PREP[sub][k] for k in ("win", "alpha")}))
    hp_rows.append(dict(subset=sub, model="lightgbm", **LGB_HP[sub]["hp"], cv_score=LGB_HP[sub]["cv_pinball"]))
    for bb in CFG["BACKBONES"]:
        hp_rows.append(dict(subset=sub, model=bb, **NN_HP[(sub, bb)]["hp"], cv_score=NN_HP[(sub, bb)]["cv_rmse"]))
pd.DataFrame(hp_rows).to_csv(os.path.join(RES, "table_hyperparameters.csv"), index=False)
pd.DataFrame([dict(subset=s, **r) for s in CFG["SUBSETS"] for r in PREP[s]["grid"]]).to_csv(os.path.join(RES, "table_prep_grid.csv"), index=False)

# %% [md]
# ## 6. Uncertainty methods and metrics
# * Split conformal (SCP), normalised conformal (NCP), CQR and Mondrian CQR by predicted life stage (MCQR).
# * **LCQR / DeepEns+LNCP:** each test window gets its own threshold from calibration scores weighted by $K((\hat m_i-\hat m)/h)$, a Gaussian kernel on the predicted RUL (bandwidth $h$ = 10 cycles; 5 and 20 reported as sensitivity).
# * **WCQR:** weighted conformal prediction with density ratios $\hat r(x)=\hat p/(1-\hat p)$ from a cross-fitted LightGBM classifier that separates calibration windows from the windows being evaluated (labels of the evaluated windows are never used).

# %%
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

# %% [md]
# ## 7. Experiment runner (checkpointed)

# %%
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

def collect_sets(S):
    sets = {"cal": S["cal"]["X"]}
    for t, T in S["targets"].items():
        for k in ("all", "last", "recal"):
            if k in T: sets[f"{t}|{k}"] = T[k]["X"]
    return sets

def evaluate(P, S, meta, source, rows):
    yc = S["cal"]["y"]
    for t, T in S["targets"].items():
        for mode in ("all", "last"):
            Pe, y = P[f"{t}|{mode}"], T[mode]["y"]
            base = dict(meta, source=source, target=t, mode=mode, n_adapted=T[mode]["n_adapted"])
            for m, yh in point_preds(Pe).items():
                rows["point"].append(dict(base, method=m, **pmetrics(y, yh)))
            rc, re = T["ratio"][("source", mode)]
            I = build_intervals(P["cal"], yc, Pe, (rc, re), sens=(t == source and mode == "all"))
            for m, d in I.items():
                for a, (lo, hi) in d.items():
                    rows["int"].append(dict(base, method=m, alpha=a, cal="source", ratio_ess=float(rc.sum() ** 2 / (rc ** 2).sum() / len(rc)),
                                            **imetrics(y, lo, hi, a)))
                if mode == "all":
                    lo, hi = d[CFG["MAIN_ALPHA"]]; b = np.digitize(y, EDGES[1:-1]); cov = (y >= lo) & (y <= hi)
                    for k in range(NBINS):
                        mk = b == k
                        if mk.sum():
                            rows["bin"].append(dict(base, method=m, stage=f"{EDGES[k]}-{min(EDGES[k + 1], CAP)}", stage_idx=k,
                                                    coverage=cov[mk].mean(), width=(hi - lo)[mk].mean(), n=int(mk.sum())))
                    if meta["seed"] == CFG["SEEDS"][0] and t == source and meta["tag"] == "main" and "@" not in m:
                        rows["traj"][m] = (lo.astype(np.float32), hi.astype(np.float32))
                        rows["traj"]["_y"], rows["traj"]["_unit"] = y, T[mode]["unit"]
                        rows["traj"].setdefault("_point", {}).update({k2: v.astype(np.float32) for k2, v in point_preds(Pe).items()})
            if "recal" in T and mode == "all":
                R = T["recal"]
                for n in CFG["TARGET_CAL_ENGINES"]:
                    mk = np.isin(R["unit"], T["recal_order"][:n])
                    Pr = {k: v[mk] for k, v in P[f"{t}|recal"].items()}
                    for m, d in build_intervals(Pr, R["y"][mk], Pe, T["ratio"][(n, mode)]).items():
                        if m not in CONFORMAL: continue
                        for a, (lo, hi) in d.items():
                            rows["int"].append(dict(base, method=m, alpha=a, cal=f"target{n}", **imetrics(y, lo, hi, a)))

def run_lgbm(S, sets, source, seed, frac, tag):
    rows = dict(int=[], point=[], bin=[], timing=[], traj={}); n_inf = sum(len(X) for X in sets.values())
    models, info = fit_lgb(S["tr"], S["val"], seed, LGB_HP[source]["hp"])
    ti = time.time(); P = {k: {"lgb": lgb_out(models, X)} for k, X in sets.items()}
    rows["timing"].append(dict(tag=tag, source=source, seed=seed, frac=frac, backbone="lightgbm", model="lgb-quantiles", **info,
                               infer_ms_per_1k=1e6 * (time.time() - ti) / n_inf))
    meta = dict(tag=tag, seed=seed, frac=frac, n_train_engines=S["n_train_engines"], backbone="lightgbm")
    evaluate(P, S, meta, source, rows)
    return rows

def run(source, seed, frac=1.0, backbones=None, tag="main", targets=None, do_recal=True):
    backbones = backbones or CFG["BACKBONES"]; targets = targets or CFG["SUBSETS"]
    key = f"{tag}_{source}_s{seed}_f{frac}_{'-'.join(backbones)}"; path = os.path.join(RUNS, key + ".pkl")
    if os.path.exists(path):
        rows = pickle.load(open(path, "rb"))
        if not CFG["REFRESH_LGBM"] or rows.get("lgb_version") == 2:
            print("skip (done):", key); return rows
        t0 = time.time(); S = prepare(source, seed, frac, targets, do_recal and CFG["RUN_E3_RECAL"]); sets = collect_sets(S)
        new = run_lgbm(S, sets, source, seed, frac, tag)
        for part in ("int", "point", "bin", "timing"):
            rows[part] = [r for r in rows[part] if r.get("backbone") != "lightgbm"] + new[part]
        rows["traj"]["lightgbm"] = new["traj"]; rows["lgb_version"] = 2
        pickle.dump(rows, open(path, "wb")); print(f"refreshed LightGBM in {key} ({time.time() - t0:.0f}s)")
        return rows
    t0 = time.time(); S = prepare(source, seed, frac, targets, do_recal and CFG["RUN_E3_RECAL"]); sets = collect_sets(S)
    n_inf = sum(len(X) for X in sets.values()); base = dict(tag=tag, source=source, seed=seed, frac=frac)
    rows = run_lgbm(S, sets, source, seed, frac, tag); rows["lgb_version"] = 2; traj_all = {"lightgbm": rows["traj"]}
    for bb in backbones:
        hp = NN_HP[(source, bb)]["hp"]; rows["traj"] = {}; P = {k: {} for k in sets}
        m_mse, info = fit_net(bb, "mse", S["tr"], S["val"], seed, hp)
        ti = time.time()
        for k, X in sets.items(): P[k]["mse_mu"] = net_out(m_mse, X)[:, 0] * CAP
        rows["timing"].append(dict(base, backbone=bb, model="mse", **info, infer_ms_per_1k=1e6 * (time.time() - ti) / n_inf))
        ti = time.time()
        for k, X in sets.items():
            o = net_out(m_mse, X, mc=CFG["MC_SAMPLES"])[:, :, 0] * CAP; P[k]["mcd_mu"], P[k]["mcd_sd"] = o.mean(0), o.std(0)
        rows["timing"].append(dict(base, backbone=bb, model="mc-dropout(inference)", train_s=0, epochs=np.nan, best_epoch=np.nan,
                                   params=info["params"], infer_ms_per_1k=1e6 * (time.time() - ti) / n_inf))
        mus, vrs = {k: [] for k in sets}, {k: [] for k in sets}; tt, ep, bep = 0, [], []
        for e in range(CFG["N_ENSEMBLE"]):
            m_g, inf = fit_net(bb, "gauss", S["tr"], S["val"], seed * 100 + e, hp)
            tt += inf["train_s"]; ep.append(inf["epochs"]); bep.append(inf["best_epoch"])
            for k, X in sets.items():
                o = net_out(m_g, X); mus[k].append(o[:, 0] * CAP); vrs[k].append((np.log1p(np.exp(o[:, 1])) + EPS) * CAP ** 2)
        rows["timing"].append(dict(base, backbone=bb, model=f"deep-ensemble(x{CFG['N_ENSEMBLE']})", train_s=tt, epochs=np.mean(ep),
                                   best_epoch=np.mean(bep), params=inf["params"] * CFG["N_ENSEMBLE"]))
        for k in sets:
            mu, va = np.stack(mus[k]), np.stack(vrs[k])
            P[k]["g_mu"], P[k]["g_sd"] = mu[0], np.sqrt(va[0]); P[k]["ens_mu"], P[k]["ens_sd"] = mu.mean(0), np.sqrt(va.mean(0) + mu.var(0))
        m_q, info = fit_net(bb, "quant", S["tr"], S["val"], seed, hp)
        rows["timing"].append(dict(base, backbone=bb, model="quantile", **info))
        for k, X in sets.items(): P[k]["qr"] = np.sort(net_out(m_q, X) * CAP, 1)
        meta = dict(tag=tag, seed=seed, frac=frac, n_train_engines=S["n_train_engines"], backbone=bb)
        evaluate(P, S, meta, source, rows); traj_all[bb] = rows["traj"]
        print(f"   {key} | {bb} done ({time.time() - t0:.0f}s)")
    rows["traj"] = traj_all
    pickle.dump(rows, open(path, "wb")); print(f"saved {key} in {time.time() - t0:.0f}s")
    return rows

# %% [md]
# ## 8. Run E1 + E2 + E3

# %%
ALL = []
for source in CFG["SUBSETS"]:
    for seed in CFG["SEEDS"]:
        ALL.append(run(source, seed, 1.0, CFG["BACKBONES"], "main"))
print(f"E1–E3 finished; total so far {(time.time() - T_START) / 60:.1f} min")

# %% [md]
# ## 9. Run E4 (data efficiency)

# %%
if CFG["RUN_E4_DATA_EFF"]:
    for s in CFG["DE_SUBSETS"]:
        for f in CFG["DE_FRACTIONS"]:
            for seed in CFG["SEEDS"]:
                ALL.append(run(s, seed, f, [CFG["DE_BACKBONE"]], "de", targets=[s], do_recal=False))

# %% [md]
# ## 10. Aggregate results

# %%
INT = pd.DataFrame([r for R in ALL for r in R["int"]]); PT = pd.DataFrame([r for R in ALL for r in R["point"]])
BIN = pd.DataFrame([r for R in ALL for r in R["bin"]]); TIM = pd.DataFrame([r for R in ALL for r in R["timing"]])
for name, df in dict(raw_intervals=INT, raw_point=PT, raw_stage_coverage=BIN, raw_timing=TIM).items():
    df.to_csv(os.path.join(RES, f"{name}.csv.gz"), index=False)
A = CFG["MAIN_ALPHA"]; NOM = 1 - A
main = INT[(INT.tag == "main") & (INT.cal == "source")]; ind = main[main.source == main.target]
METHOD_ORDER = ["MCD", "MCD+NCP", "Gauss", "DeepEns", "DeepEns+NCP", "DeepEns+LNCP", "QR", "SCP", "CQR", "MCQR", "LCQR", "WCQR",
                "LGBM-QR", "LGBM-CQR", "LGBM-MCQR", "LGBM-LCQR", "LGBM-WCQR"]
def ms(x): return f"{np.mean(x):.3f} ± {np.std(x):.3f}" if len(x) > 1 else f"{np.mean(x):.3f}"

e1 = ind[(ind["mode"] == "all") & (ind.alpha == A)]
ce = (ind[ind["mode"] == "all"].assign(g=lambda d: (d.PICP - (1 - d.alpha)).abs()).groupby(["target", "seed", "backbone", "method"]).g.mean()
      .rename("CalErr").reset_index())
e1 = e1.merge(ce, on=["target", "seed", "backbone", "method"])
agg = dict(PICP=("PICP", "mean"), MPIW=("MPIW", "mean"), Winkler=("Winkler", "mean"), LowerCov=("LowerCov", "mean"),
           WorstStageCov=("WorstStageCov", "mean"), CalErr=("CalErr", "mean"), FullWidth=("FullWidthFrac", "mean"))
e1.groupby(["target", "backbone", "method"]).agg(**agg).reset_index().to_csv(os.path.join(RES, "table_E1_uq_by_subset.csv"), index=False)
T1 = e1.groupby("method").agg(**agg).reindex([m for m in METHOD_ORDER + sorted(set(e1.method) - set(METHOD_ORDER)) if m in set(e1.method)]).round(3)
T1.to_csv(os.path.join(RES, "table_E1_uq_overall.csv")); print(T1)

pti = PT[(PT.tag == "main") & (PT.source == PT.target) & (PT["mode"] == "last")]
pti.groupby(["target", "backbone", "method"]).agg(RMSE=("RMSE", ms), MAE=("MAE", ms), Score=("Score", ms)).reset_index().to_csv(
    os.path.join(RES, "table_E1_point_last_window.csv"), index=False)
print(pti.groupby(["target", "backbone", "method"]).RMSE.mean().unstack("target").round(2))

e2 = main[(main["mode"] == "all") & (main.alpha == A)]
e2.groupby(["backbone", "method", "source", "target"]).agg(PICP=("PICP", "mean"), MPIW=("MPIW", "mean"), Winkler=("Winkler", "mean"),
           FullWidth=("FullWidthFrac", "mean"), n_adapted=("n_adapted", "max")).reset_index().to_csv(os.path.join(RES, "table_E2_cross_coverage.csv"), index=False)

e3 = INT[(INT.tag == "main") & (INT.source != INT.target) & (INT["mode"] == "all") & (INT.alpha == A) & INT.method.isin(CONFORMAL)]
e3.groupby(["method", "cal"]).agg(PICP=("PICP", "mean"), PICP_sd=("PICP", "std"), MPIW=("MPIW", "mean"), Winkler=("Winkler", "mean"),
          WorstStageCov=("WorstStageCov", "mean")).reset_index().to_csv(os.path.join(RES, "table_E3_recal.csv"), index=False)

if CFG["RUN_E4_DATA_EFF"]:
    de = INT[(INT.tag == "de") & (INT["mode"] == "all") & (INT.alpha == A) & (INT.cal == "source")]
    de.groupby(["source", "frac", "backbone", "method"]).agg(n_train_engines=("n_train_engines", "mean"), PICP=("PICP", "mean"),
               MPIW=("MPIW", "mean"), Winkler=("Winkler", "mean")).reset_index().to_csv(os.path.join(RES, "table_E4_data_eff.csv"), index=False)

TIM[TIM.tag == "main"].groupby(["backbone", "model"]).agg(train_s=("train_s", "mean"), epochs=("epochs", "mean"), best_epoch=("best_epoch", "mean"),
    params=("params", "mean"), infer_ms_per_1k=("infer_ms_per_1k", "mean")).round(2).to_csv(os.path.join(RES, "table_timing.csv"))

# %% [md]
# ## 11. Bundle results

# %%
bundle = "results_cmapss.zip"
with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as z:
    for f in glob.glob(os.path.join(RES, "*")) + glob.glob(os.path.join(TUNE_DIR, "*.json")):
        if os.path.isfile(f): z.write(f)
print("Wrote", bundle, f"{os.path.getsize(bundle) / 1e6:.1f} MB | total wall time {(time.time() - T_START) / 60:.1f} min")
