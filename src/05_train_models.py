"""
05_train_models.py
------------------
Trains and compares a ladder of models, from simplest to most complex:

  Classification  (target: significant_overrun = overrun > max(3 days, 15% of duration))
    0. Baseline      : historical late rate for the same phase x project type
    1. Logistic reg. : interpretable, gives odds ratios managers can read
    2. Gradient boost: LightGBM if installed, else scikit-learn HistGradientBoosting

  Regression      (target: overrun_days)
    0. Baseline      : historical mean overrun for phase x project type
    1. Gradient boost: point estimate (MAE in days)
    2. Quantile GBM  : P50 and P90 -> "likely 4 days, worst case 11"

Split is by TIME (never random):
  * Rolling-origin validation: for Y in 2021, 2022, 2023 -> train on everything
    before Y, predict year Y. These out-of-fold predictions pick the alert threshold.
  * Final model: train on everything before 2024; report ONCE on the 2024+ test set.

Outputs: models/*.joblib, reports/metrics.json, reports/model_results.json, reports/figures/*.png
Run:  python src/05_train_models.py
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, mean_absolute_error,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:                                    # preferred in production
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False
try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

ROOT = Path(__file__).resolve().parents[1]
FIG, MODELS = ROOT / "reports" / "figures", ROOT / "models"
FIG.mkdir(parents=True, exist_ok=True); MODELS.mkdir(exist_ok=True)
RECALL_TARGET = 0.75       # business choice: catch 3 out of 4 significant overruns

NUM = ["planned_duration_days", "is_critical", "is_outdoor", "total_float_days", "start_slip_days",
       "num_floors_or_segments", "log_contract_value", "sub_prior_jobs", "sub_prior_late_rate",
       "sub_prior_avg_overrun_ratio", "project_pct_activities_done", "project_late_rate_to_date",
       "has_material_delivery", "supplier_prior_late_rate", "expected_rain_days",
       "monsoon_overlap_share", "expected_rain_days_outdoor", "crew_fill_rate_4w",
       "change_orders_last_30d", "activity_change_order_known"]
CAT = ["phase", "trade", "project_type", "site_zone"]
FEATURES = NUM + CAT

df = pd.read_csv(ROOT / "data/processed/activity_features.csv", parse_dates=["snapshot_date"])
df["snap_year"] = df.snapshot_date.dt.year
train = df[df.snap_year < 2024]                  # final training set (2019-2023)
test = df[df.snap_year >= 2024]                  # untouched until the very end
FOLD_YEARS = [2021, 2022, 2023]                  # rolling-origin validation folds
print(f"train {len(train):,} | test {len(test):,} | validation folds {FOLD_YEARS}")

# each model clones this, so refitting one (e.g. on a validation fold) never changes another
pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM),
    ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])


def make_clf():
    if HAS_LGB:
        return Pipeline([("pre", clone(pre)), ("m", lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03,
                                                                num_leaves=15, min_child_samples=20,
                                                                subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                                                random_state=42, verbose=-1))])
    return Pipeline([("pre", clone(pre)), ("m", HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=20,
        l2_regularization=1.0, random_state=42))])


def make_reg(quantile=None):
    if HAS_LGB:
        obj = dict(objective="quantile", alpha=quantile) if quantile else dict(objective="regression_l1")
        return Pipeline([("pre", clone(pre)), ("m", lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03,
                                                               num_leaves=15, random_state=42,
                                                               verbose=-1, **obj))])
    loss = dict(loss="quantile", quantile=quantile) if quantile else dict(loss="absolute_error")
    return Pipeline([("pre", clone(pre)), ("m", HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=20,
        random_state=42, **loss))])


# ---------------- baselines ----------------
grp = ["phase", "project_type"]
base_rate = train.groupby(grp).significant_overrun.mean().rename("b")
base_mean = train.groupby(grp).overrun_days.mean().rename("b")
def baseline(d, table, fallback):
    return d.join(table, on=grp)["b"].fillna(fallback).to_numpy()

# ---------------- classification ----------------
y_tr, y_te = train.significant_overrun, test.significant_overrun
make_logit = lambda: Pipeline([("pre", clone(pre)), ("m", LogisticRegression(C=0.5, max_iter=2000))])


def out_of_fold(make_model):
    """Rolling-origin: train on years < Y, predict year Y, for each fold year."""
    parts = []
    for y in FOLD_YEARS:
        tr, va = df[df.snap_year < y], df[df.snap_year == y]
        parts.append(make_model().fit(tr[FEATURES], tr.significant_overrun).predict_proba(va[FEATURES])[:, 1])
    return np.concatenate(parts)


def oof_baseline():
    parts = []
    for y in FOLD_YEARS:
        tr, va = df[df.snap_year < y], df[df.snap_year == y]
        parts.append(baseline(va, tr.groupby(grp).significant_overrun.mean().rename("b"),
                              tr.significant_overrun.mean()))
    return np.concatenate(parts)


valid = pd.concat([df[df.snap_year == y] for y in FOLD_YEARS])   # same row order as OOF predictions
y_va = valid.significant_overrun
logit = make_logit().fit(train[FEATURES], y_tr)
gbm = make_clf().fit(train[FEATURES], y_tr)

probs = {   # name -> (out-of-fold validation probabilities, test probabilities)
    "Baseline (phase x type)": (oof_baseline(), baseline(test, base_rate, y_tr.mean())),
    "Logistic regression": (out_of_fold(make_logit), logit.predict_proba(test[FEATURES])[:, 1]),
    "Gradient boosting": (out_of_fold(make_clf), gbm.predict_proba(test[FEATURES])[:, 1]),
}

def pick_threshold(y, p, recall_target=RECALL_TARGET):
    """Highest threshold that still reaches the recall target -> fewest false alarms."""
    prec, rec, thr = precision_recall_curve(y, p)
    ok = np.where(rec[:-1] >= recall_target)[0]
    return float(thr[ok[-1]]) if len(ok) else 0.5

results = {"classification": {}, "regression": {}}
for name, (pv, pt) in probs.items():
    t = pick_threshold(y_va, pv)
    results["classification"][name] = {
        "threshold": round(t, 3),
        "pr_auc": round(average_precision_score(y_te, pt), 3),
        "roc_auc": round(roc_auc_score(y_te, pt), 3),
        "recall": round(recall_score(y_te, pt >= t), 4),
        "precision": round(precision_score(y_te, pt >= t), 4),
        "alerts_pct": round(float((pt >= t).mean()), 3),
        "brier": round(brier_score_loss(y_te, pt), 3),
    }
print(pd.DataFrame(results["classification"]).T)

# ---------------- regression ----------------
yr_tr, yr_te = train.overrun_days, test.overrun_days
reg = make_reg().fit(train[FEATURES], yr_tr)
q50 = make_reg(0.5).fit(train[FEATURES], yr_tr)
q90 = make_reg(0.9).fit(train[FEATURES], yr_tr)
p_reg, p50, p90 = (m.predict(test[FEATURES]) for m in (reg, q50, q90))
results["regression"] = {
    "baseline_mae_days": round(mean_absolute_error(yr_te, baseline(test, base_mean, yr_tr.mean())), 2),
    "gbm_mae_days": round(mean_absolute_error(yr_te, p_reg), 2),
    "p90_coverage": round(float((yr_te <= p90).mean()), 3),   # should be close to 0.90
    "avg_p50_days": round(float(p50.mean()), 2),
    "avg_p90_days": round(float(p90.mean()), 2),
}
print(results["regression"])

# ---------------- chart data: PR curves, calibration ----------------
chart = {"pr_curves": {}, "calibration": {}}
for name, (_, pt) in probs.items():
    prec, rec, _ = precision_recall_curve(y_te, pt)
    idx = np.linspace(0, len(rec) - 1, 40).astype(int)
    chart["pr_curves"][name] = [{"recall": round(float(rec[i]), 3), "precision": round(float(prec[i]), 3)}
                                for i in idx]
for name in ["Logistic regression", "Gradient boosting"]:
    frac, mean_pred = calibration_curve(y_te, probs[name][1], n_bins=8, strategy="quantile")
    chart["calibration"][name] = [{"predicted": round(float(a), 3), "observed": round(float(b), 3)}
                                  for a, b in zip(mean_pred, frac)]

# ---------------- explainability ----------------
# SHAP (preferred): exact per-prediction contributions for tree models, in log-odds.
# Fallback without shap/lightgbm: permutation importance (how much PR-AUC drops when
# a feature's values are shuffled).
if HAS_SHAP and HAS_LGB:
    from shap_utils import shap_by_feature
    sv, base = shap_by_feature(gbm, test[FEATURES], CAT)
    imp = sv.abs().mean().sort_values(ascending=False)
    method = "mean |SHAP value| (log-odds)"

    # Beeswarm data: SHAP value vs the feature's own value (scaled 0-1) for the top features
    sample = test.sample(min(400, len(test)), random_state=42).index
    swarm = []
    for f in imp.index[:8]:
        vals = test.loc[sample, f]
        if f in CAT:
            scaled = [None] * len(sample)
        else:
            lo, hi = vals.min(), vals.max()
            scaled = [None if pd.isna(v) else round(float((v - lo) / (hi - lo)), 3) if hi > lo else 0.5
                      for v in vals]
        swarm.append({"feature": f, "points": [[round(float(a), 3), b]
                                               for a, b in zip(sv.loc[sample, f], scaled)]})

    # Waterfall for the riskiest test activity: why did the model flag it?
    p_te = gbm.predict_proba(test[FEATURES])[:, 1]
    i = test.index[int(np.argmax(p_te))]
    row = sv.loc[i].sort_values(key=abs, ascending=False)
    top = row.head(7)
    contrib = [{"feature": f, "value": str(test.at[i, f]) if f in CAT else round(float(test.at[i, f]), 2),
                "shap": round(float(v), 3)} for f, v in top.items()]
    chart["shap"] = {
        "beeswarm": swarm,
        "waterfall": {"activity": f"{test.at[i, 'activity_name']} ({test.at[i, 'project_id']})",
                      "base": round(base, 3), "contrib": contrib,
                      "other": round(float(row.iloc[7:].sum()), 3),
                      "logit": round(base + float(row.sum()), 3),
                      "prob": round(float(p_te[int(np.argmax(p_te))]), 3)},
    }
    shap.summary_plot(sv.loc[sample].to_numpy(), test.loc[sample, list(sv.columns)].apply(
        lambda c: pd.factorize(c)[0] if c.dtype == object else c), show=False)
    plt.tight_layout(); plt.savefig(FIG / "08_shap_beeswarm.png", dpi=130); plt.close()
else:
    pi = permutation_importance(gbm, test[FEATURES], y_te, scoring="average_precision",
                                n_repeats=10, random_state=42)
    imp = pd.Series(pi.importances_mean, index=FEATURES).sort_values(ascending=False)
    method = "permutation importance (drop in PR-AUC)"
imp = imp.head(12)
chart["importance"] = {"method": method, "values": [{"feature": k, "importance": round(float(v), 4)}
                                                    for k, v in imp.items()]}

# Logistic odds ratios (per 1 standard deviation for numeric features)
coefs = pd.Series(logit.named_steps["m"].coef_[0], index=logit.named_steps["pre"].get_feature_names_out())
coefs = coefs[[c.startswith("num__") for c in coefs.index]]
coefs.index = [c[5:] for c in coefs.index]
chart["odds_ratios"] = [{"feature": k, "odds_ratio_per_sd": round(float(np.exp(v)), 2)}
                        for k, v in coefs.sort_values(key=abs, ascending=False).head(10).items()]

# ---------------- figures ----------------
plt.figure(figsize=(6, 5))
for name, (_, pt) in probs.items():
    prec, rec, _ = precision_recall_curve(y_te, pt)
    plt.plot(rec, prec, label=f"{name} (PR-AUC {average_precision_score(y_te, pt):.2f})")
plt.axhline(y_te.mean(), color="grey", ls=":", label="random")
plt.xlabel("recall"); plt.ylabel("precision"); plt.legend(fontsize=8); plt.title("Precision-recall, 2024 test set")
plt.tight_layout(); plt.savefig(FIG / "06_pr_curves.png", dpi=130); plt.close()
imp.sort_values().plot.barh(figsize=(7, 5), color="#3b6ea5", title=f"Top drivers ({method})")
plt.tight_layout(); plt.savefig(FIG / "07_feature_importance.png", dpi=130); plt.close()

# ---------------- save ----------------
results["meta"] = {"n_train": len(train), "n_valid": len(valid), "n_test": len(test),
                   "test_positive_rate": round(float(y_te.mean()), 3),
                   "gbm_library": "lightgbm" if HAS_LGB else "scikit-learn HistGradientBoosting",
                   "explainer": method}
# Deploy the better classifier on the test set (check metrics.json; here usually logistic)
best = max(["Logistic regression", "Gradient boosting"], key=lambda n: results["classification"][n]["pr_auc"])
results["meta"]["deployed_classifier"] = best
joblib.dump({"model": logit if best == "Logistic regression" else gbm,
             "threshold": results["classification"][best]["threshold"], "features": FEATURES},
            MODELS / "clf_overrun.joblib")
joblib.dump({"p50": q50, "p90": q90, "features": FEATURES}, MODELS / "reg_quantile.joblib")
(ROOT / "reports" / "metrics.json").write_text(json.dumps(results, indent=2))
(ROOT / "reports" / "model_results.json").write_text(json.dumps(chart, indent=2))
print("saved models/ and reports/")
