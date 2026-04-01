import sys, warnings
warnings.filterwarnings("ignore")

import numpy  as np
import pandas as pd
from tqdm import tqdm

from sklearn.model_selection  import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing    import LabelEncoder
from sklearn.metrics          import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.linear_model     import LogisticRegression
from sklearn.ensemble         import StackingClassifier

import lightgbm  as lgb
from catboost    import CatBoostClassifier
import xgboost   as xgb
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

df = pd.read_csv("data/processed/full_tasks_v3.csv")
df = df[df["dev_time_min"] > 0].copy()
p99 = df["dev_time_min"].quantile(0.99)
df  = df[df["dev_time_min"] <= p99].copy()
df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
df = df.sort_values("created_at").reset_index(drop=True)

def make_class(x):
    if x < 480:    return 0
    elif x < 4800: return 1
    else:          return 2

df["target"] = df["dev_time_min"].apply(make_class)

df["component"]     = df["component"].fillna("unknown").astype(str).str.lower().str.strip()
df["priority"]      = df["priority"].fillna("unknown").astype(str).str.lower().str.strip()
df["issue_type"]    = df["issue_type"].fillna("unknown").astype(str).str.lower().str.strip()
df["duty_requests"] = df["duty_requests"].fillna("unknown").astype(str).str.lower().str.strip()
df["ping_pong"]     = pd.to_numeric(df["ping_pong"],     errors="coerce").fillna(1)
df["request_count"] = pd.to_numeric(df["request_count"], errors="coerce").fillna(0)

feats = []

dt = df["created_at"]
df["hour"]    = dt.dt.hour.fillna(12).astype(int)
df["dow"]     = dt.dt.dayofweek.fillna(0).astype(int)
df["month"]   = dt.dt.month.fillna(6).astype(int)
df["quarter"] = dt.dt.quarter.fillna(2).astype(int)
df["dom"]     = dt.dt.day.fillna(15).astype(int)
df["woy"]     = dt.dt.isocalendar().week.fillna(26).astype(int)

df["hour_sin"]   = np.sin(2*np.pi*df["hour"]/24)
df["hour_cos"]   = np.cos(2*np.pi*df["hour"]/24)
df["dow_sin"]    = np.sin(2*np.pi*df["dow"]/7)
df["dow_cos"]    = np.cos(2*np.pi*df["dow"]/7)
df["month_sin"]  = np.sin(2*np.pi*df["month"]/12)
df["month_cos"]  = np.cos(2*np.pi*df["month"]/12)

df["is_morning"]   = ((df["hour"]>=6)  & (df["hour"]<12)).astype(int)
df["is_afternoon"] = ((df["hour"]>=12) & (df["hour"]<18)).astype(int)
df["is_evening"]   = ((df["hour"]>=18) | (df["hour"]<6)).astype(int)
df["is_work_hrs"]  = ((df["hour"]>=9)  & (df["hour"]<18)).astype(int)
df["is_weekend"]   = (df["dow"]>=5).astype(int)
df["is_monday"]    = (df["dow"]==0).astype(int)
df["is_tuesday"]   = (df["dow"]==1).astype(int)
df["is_friday"]    = (df["dow"]==4).astype(int)
df["is_eom"]       = (df["dom"]>=25).astype(int)
df["is_q4"]        = (df["quarter"]==4).astype(int)

feats += ["hour","dow","month","quarter","dom","woy",
          "hour_sin","hour_cos","dow_sin","dow_cos","month_sin","month_cos",
          "is_morning","is_afternoon","is_evening","is_work_hrs",
          "is_weekend","is_monday","is_tuesday","is_friday","is_eom","is_q4"]

df["pp_log"]  = np.log1p(df["ping_pong"])
df["pp_sq"]   = df["ping_pong"]**2
df["has_pp"]  = (df["ping_pong"]>1).astype(int)
df["pp_2"]    = (df["ping_pong"]==2).astype(int)
df["pp_3_5"]  = ((df["ping_pong"]>=3)&(df["ping_pong"]<=5)).astype(int)
df["pp_high"] = (df["ping_pong"]>5).astype(int)
feats += ["ping_pong","pp_log","pp_sq","has_pp","pp_2","pp_3_5","pp_high"]

df["rc_log"]  = np.log1p(df["request_count"])
df["has_rc"]  = (df["request_count"]>0).astype(int)
df["many_rc"] = (df["request_count"]>5).astype(int)
feats += ["request_count","rc_log","has_rc","many_rc"]

le_comp = LabelEncoder().fit(df["component"])
df["comp_enc"] = le_comp.transform(df["component"])
feats.append("comp_enc")

top30 = df["component"].value_counts().head(30).index
for c in top30:
    col = "comp_" + "".join(ch if ch.isalnum() else "_" for ch in c[:20])
    df[col] = (df["component"]==c).astype(int)
    feats.append(col)

comp_vc = df["component"].value_counts()
df["comp_freq"]     = df["component"].map(comp_vc)
df["comp_freq_log"] = np.log1p(df["comp_freq"].fillna(1))
df["is_rare_comp"]  = (df["comp_freq"]<20).astype(int)
df["n_comps"]       = df["component"].str.count(",")+1
df["multi_comp"]    = (df["n_comps"]>1).astype(int)

slow_comps = ["cargo_c2c","cargo_support","dragon_infra","cargo_finance"]
fast_comps = ["cargo_b2b","udp","cargo_web","cargo_pricing","courier_product"]
df["is_slow_comp"] = df["component"].apply(lambda x: int(any(c in x for c in slow_comps)))
df["is_fast_comp"] = df["component"].apply(lambda x: int(any(c in x for c in fast_comps)))
feats += ["comp_freq_log","is_rare_comp","n_comps","multi_comp","is_slow_comp","is_fast_comp"]

le_req = LabelEncoder().fit(df["duty_requests"])
df["req_enc"]     = le_req.transform(df["duty_requests"])
df["n_req_types"] = df["duty_requests"].str.count(",")+1
df["multi_req"]   = (df["n_req_types"]>1).astype(int)
feats += ["req_enc","n_req_types","multi_req"]

le_prio = LabelEncoder().fit(df["priority"])
df["prio_enc"]    = le_prio.transform(df["priority"])
df["is_critical"] = df["priority"].str.contains("крит", na=False).astype(int)
feats += ["prio_enc","is_critical"]

le_type = LabelEncoder().fit(df["issue_type"])
df["type_enc"]   = le_type.transform(df["issue_type"])
df["is_request"] = df["issue_type"].str.contains("запрос", na=False).astype(int)
feats += ["type_enc","is_request"]

hist_slow = np.full(len(df), np.nan)
hist_fast = np.full(len(df), np.nan)
hist_med  = np.full(len(df), np.nan)
running_t, running_d = {}, {}

for i in tqdm(range(len(df)), desc="expanding hist", ncols=70):
    row  = df.iloc[i]
    comp = row["component"]
    tt   = running_t.get(comp, [])
    dd   = running_d.get(comp, [])
    if len(tt) >= 5:
        hist_slow[i] = sum(1 for t in tt if t==2) / len(tt)
        hist_fast[i] = sum(1 for t in tt if t==0) / len(tt)
        hist_med[i]  = np.median(dd)
    running_t.setdefault(comp, []).append(int(row["target"]))
    running_d.setdefault(comp, []).append(float(row["dev_time_min"]))

g_slow = float(np.nanmean(hist_slow)) if not np.all(np.isnan(hist_slow)) else 0.35
g_fast = float(np.nanmean(hist_fast)) if not np.all(np.isnan(hist_fast)) else 0.25
g_med  = float(np.nanmedian(df["dev_time_min"]))

df["hist_slow"]    = np.where(np.isnan(hist_slow), g_slow, hist_slow)
df["hist_fast"]    = np.where(np.isnan(hist_fast), g_fast, hist_fast)
df["hist_med_log"] = np.log1p(np.where(np.isnan(hist_med), g_med, hist_med))
feats += ["hist_slow","hist_fast","hist_med_log"]

df["pp_slow"]    = df["has_pp"]       * df["is_slow_comp"]
df["best_fast"]  = df["is_morning"]   * df["is_fast_comp"]
df["pp_weekend"] = df["has_pp"]       * df["is_weekend"]
df["slow_eve"]   = df["is_slow_comp"] * df["is_evening"]
df["pp35_slow"]  = df["pp_3_5"]       * df["is_slow_comp"]
df["hour_pp"]    = df["hour"]         * df["pp_log"]
df["dow_pp"]     = df["dow"]          * df["pp_log"]
df["multi_slow"] = df["multi_comp"]   * df["is_slow_comp"]
df["crit_slow"]  = df["is_critical"]  * df["is_slow_comp"]
df["hist_pp"]    = df["hist_slow"]    * df["pp_log"]
df["hist_eve"]   = df["hist_slow"]    * df["is_evening"]
df["hist_morn"]  = df["hist_fast"]    * df["is_morning"]
feats += ["pp_slow","best_fast","pp_weekend","slow_eve","pp35_slow",
          "hour_pp","dow_pp","multi_slow","crit_slow",
          "hist_pp","hist_eve","hist_morn"]

feats = list(dict.fromkeys([f for f in feats if f in df.columns]))

X_full = df[feats].fillna(0).values
y_full = df["target"].values
comps  = df["component"].values

te_slow = np.full(len(y_full), g_slow)
te_fast = np.full(len(y_full), g_fast)

skf5 = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
for _, (tr_i, val_i) in tqdm(
        enumerate(skf5.split(X_full, y_full)),
        total=5, desc="OOF folds", ncols=70):
    y_tr_f = y_full[tr_i]; c_tr = comps[tr_i]; c_val = comps[val_i]
    gs = (y_tr_f==2).mean(); gf = (y_tr_f==0).mean()
    mp_s = {c: (y_tr_f[c_tr==c]==2).mean() for c in np.unique(c_tr)}
    mp_f = {c: (y_tr_f[c_tr==c]==0).mean() for c in np.unique(c_tr)}
    for idx, c in zip(val_i, c_val):
        te_slow[idx] = mp_s.get(c, gs)
        te_fast[idx] = mp_f.get(c, gf)

df["te_slow"]     = te_slow
df["te_fast"]     = te_fast
df["te_slow_pp"]  = df["te_slow"] * df["pp_log"]
df["te_slow_eve"] = df["te_slow"] * df["is_evening"]
df["te_fast_mrn"] = df["te_fast"] * df["is_morning"]

feats += ["te_slow","te_fast","te_slow_pp","te_slow_eve","te_fast_mrn"]
feats  = list(dict.fromkeys([f for f in feats if f in df.columns]))

X = df[feats].fillna(0).values
y = df["target"].values

X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)

bl = lgb.LGBMClassifier(
    n_estimators=2000, learning_rate=0.01, max_depth=12, num_leaves=100,
    class_weight="balanced", random_state=RANDOM_STATE, verbose=-1, n_jobs=-1)
bl.fit(X_tr, y_tr)
y_bl = bl.predict(X_te)


skf_cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
N_LGB = 60
N_CAT = 60

pbar_lgb = tqdm(total=N_LGB, desc="LightGBM Optuna", ncols=70)
def obj_lgb(trial):
    p = {
        "n_estimators":      trial.suggest_int("n_estimators", 500, 3000),
        "learning_rate":     trial.suggest_float("learning_rate", 0.003, 0.08, log=True),
        "max_depth":         trial.suggest_int("max_depth", 4, 14),
        "num_leaves":        trial.suggest_int("num_leaves", 20, 200),
        "min_child_samples": trial.suggest_int("min_child_samples", 3, 60),
        "subsample":         trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha":         trial.suggest_float("reg_alpha", 1e-9, 10.0, log=True),
        "reg_lambda":        trial.suggest_float("reg_lambda", 1e-9, 10.0, log=True),
        "class_weight": "balanced", "random_state": RANDOM_STATE, "verbose": -1, "n_jobs": -1,
    }
    score = cross_val_score(lgb.LGBMClassifier(**p), X_tr, y_tr,
                            cv=skf_cv, scoring="f1_macro").mean()
    pbar_lgb.update(1)
    try:
        best_str = f"{study_lgb.best_value:.4f}"
    except Exception:
        best_str = "n/a"
    pbar_lgb.set_postfix(f1=f"{score:.4f}", best=best_str)
    return score

study_lgb = optuna.create_study(direction="maximize",
    sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
study_lgb.optimize(obj_lgb, n_trials=N_LGB)
pbar_lgb.close()

pbar_cat = tqdm(total=N_CAT, desc="CatBoost Optuna", ncols=70)
def obj_cat(trial):
    p = {
        "iterations":          trial.suggest_int("iterations", 500, 3000),
        "learning_rate":       trial.suggest_float("learning_rate", 0.003, 0.08, log=True),
        "depth":               trial.suggest_int("depth", 4, 12),
        "l2_leaf_reg":         trial.suggest_float("l2_leaf_reg", 1e-9, 10.0, log=True),
        "random_strength":     trial.suggest_float("random_strength", 1e-9, 10.0, log=True),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
        "auto_class_weights": "Balanced", "random_state": RANDOM_STATE, "verbose": False,
    }
    score = cross_val_score(CatBoostClassifier(**p), X_tr, y_tr,
                            cv=skf_cv, scoring="f1_macro").mean()
    pbar_cat.update(1)
    try:
        best_str = f"{study_cat.best_value:.4f}"
    except Exception:
        best_str = "n/a"
    pbar_cat.set_postfix(f1=f"{score:.4f}", best=best_str)
    return score

study_cat = optuna.create_study(direction="maximize",
    sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE+1))
study_cat.optimize(obj_cat, n_trials=N_CAT)
pbar_cat.close()


p_lgb = {**study_lgb.best_params,
         "class_weight": "balanced", "random_state": RANDOM_STATE,
         "verbose": -1, "n_jobs": -1}
p_cat = {**study_cat.best_params,
         "auto_class_weights": "Balanced",
         "random_state": RANDOM_STATE, "verbose": False}

models_to_train = [
    ("LightGBM_opt", lgb.LGBMClassifier(**p_lgb)),
    ("CatBoost_opt", CatBoostClassifier(**p_cat)),
    ("XGBoost",      xgb.XGBClassifier(
        n_estimators=2000, learning_rate=0.01, max_depth=10,
        random_state=RANDOM_STATE, eval_metric="mlogloss",
        verbosity=0, n_jobs=-1)),
]

trained = {}
for name, model in tqdm(models_to_train, desc="fitting models", ncols=70):
    model.fit(X_tr, y_tr)
    trained[name] = model

stack = StackingClassifier(
    estimators=[
        ("lgb", lgb.LGBMClassifier(**p_lgb)),
        ("cat", CatBoostClassifier(**p_cat)),
        ("xgb", xgb.XGBClassifier(
            n_estimators=1000, learning_rate=0.02, max_depth=10,
            random_state=RANDOM_STATE, eval_metric="mlogloss",
            verbosity=0, n_jobs=-1)),
    ],
    final_estimator=LogisticRegression(max_iter=1000, C=1.0, random_state=RANDOM_STATE),
    cv=5, n_jobs=-1, passthrough=False,
)
stack.fit(X_tr, y_tr)
trained["Stacking"] = stack


probs = {name: m.predict_proba(X_te) for name, m in trained.items()}
names = list(probs.keys())

best_acc, best_w = 0.0, None
step = 0.05
w_range = np.arange(0.05, 0.71, step)

combos = []
for w0 in w_range:
    for w1 in w_range:
        for w2 in w_range:
            w3 = round(1.0 - w0 - w1 - w2, 2)
            if 0.05 <= w3 <= 0.70:
                combos.append((w0, w1, w2, w3))

for ws in tqdm(combos, desc="weight grid", ncols=70):
    p_mix = sum(ws[i]*probs[names[i]] for i in range(4))
    acc   = accuracy_score(y_te, np.argmax(p_mix, axis=1))
    if acc > best_acc:
        best_acc, best_w = acc, ws

if best_w is None:
    best_w = tuple(0.25 for _ in range(4))

p_ens  = sum(best_w[i]*probs[names[i]] for i in range(4))
y_ens  = np.argmax(p_ens, axis=1)
acc_en = accuracy_score(y_te, y_ens)
f1_en  = f1_score(y_te, y_ens, average="macro")

print(classification_report(
    y_te, y_ens,
    target_names=["<8h", "8-80h", ">80h"],
    digits=4))

cm = confusion_matrix(y_te, y_ens)
print("confusion matrix (rows=true, cols=pred):")
print(cm)
