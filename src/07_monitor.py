"""
07_monitor.py
-------------
Monthly health check of the deployed model.
  1. DATA DRIFT  - Population Stability Index (PSI) of each numeric feature:
                   training data vs. the last 90 days of scored activities.
                   PSI < 0.10 stable | 0.10-0.25 watch | > 0.25 investigate / retrain
  2. PERFORMANCE - recall and precision on activities that have FINISHED in the
                   last 90 days (we only know the true outcome after they finish).
Retrain when recall falls below target or several key features drift.

Run:  python src/07_monitor.py --as-of 2025-06-30
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--as-of", default="2025-06-30")
as_of = pd.Timestamp(ap.parse_args().as_of)

df = pd.read_csv(ROOT / "data/processed/activity_features.csv", parse_dates=["snapshot_date", "actual_finish"])
clf = joblib.load(ROOT / "models/clf_overrun.joblib")
recent = df[(df.snapshot_date > as_of - pd.Timedelta(days=90)) & (df.snapshot_date <= as_of)]
# Seasonal reference: training rows from the SAME calendar months. Otherwise every
# monsoon quarter would "drift" against a full-year baseline.
train = df[(df.snapshot_date < "2024-01-01") & df.snapshot_date.dt.month.isin(recent.snapshot_date.dt.month.unique())]
# Counters that grow by design (e.g., a subcontractor's cumulative job count) always drift; skip them.
GROWS_BY_DESIGN = {"sub_prior_jobs"}


def psi(expected, actual, bins=5):   # few bins: monthly samples are small
    expected, actual = expected.dropna(), actual.dropna()
    if expected.nunique() <= 2:                                   # binary feature
        e = expected.value_counts(normalize=True); a = actual.value_counts(normalize=True)
        idx = e.index.union(a.index)
        e, a = e.reindex(idx, fill_value=0), a.reindex(idx, fill_value=0)
    else:
        cuts = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
        cuts[0], cuts[-1] = -np.inf, np.inf
        e = pd.cut(expected, cuts).value_counts(normalize=True, sort=False)
        a = pd.cut(actual, cuts).value_counts(normalize=True, sort=False)
    e, a = e.clip(lower=1e-4), a.clip(lower=1e-4)
    return float(((a - e) * np.log(a / e)).sum())


num_feats = [f for f in clf["features"] if pd.api.types.is_numeric_dtype(df[f]) and f not in GROWS_BY_DESIGN]
drift = sorted(({"feature": f, "psi": round(psi(train[f], recent[f]), 3)} for f in num_feats),
               key=lambda d: -d["psi"])
for d in drift:
    d["status"] = "investigate" if d["psi"] > 0.25 else "watch" if d["psi"] > 0.10 else "stable"

resolved = df[(df.actual_finish > as_of - pd.Timedelta(days=90)) & (df.actual_finish <= as_of)]
p = clf["model"].predict_proba(resolved[clf["features"]])[:, 1] >= clf["threshold"]
perf = {"resolved_activities": int(len(resolved)),
        "recall": round(recall_score(resolved.significant_overrun, p), 3),
        "precision": round(precision_score(resolved.significant_overrun, p), 3)}
report = {"as_of": str(as_of.date()), "performance_last_90d": perf, "drift": drift,
          "retrain_recommended": perf["recall"] < 0.70 or sum(d["status"] == "investigate" for d in drift) >= 3}
(ROOT / "reports" / f"monitoring_{as_of.date()}.json").write_text(json.dumps(report, indent=2))
print(json.dumps({**report, "drift": drift[:6]}, indent=2))
