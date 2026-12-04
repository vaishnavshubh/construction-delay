"""
06_score_lookahead.py
---------------------
The weekly production job. Every Friday (before Monday's look-ahead meeting):
  1. Take the activities entering the 3-week look-ahead window this week.
  2. Score: probability of significant overrun, alert flag, P50 / P90 overrun days,
     and the top reason for each alert.
  3. Roll up to a project completion forecast.
  4. Refresh the subcontractor scorecard.
  5. Write the tables the Power BI dashboard reads (CSV locally, BigQuery in production).

Run locally for a given week:
    python src/06_score_lookahead.py --as-of 2024-07-05
In production (Cloud Run job) add --to-bq to write to BigQuery.
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

ap = argparse.ArgumentParser()
ap.add_argument("--as-of", default="2024-07-05")
ap.add_argument("--to-bq", action="store_true")
ap.add_argument("--bq-dataset", default="construction_delay.marts")
args = ap.parse_args()
as_of = pd.Timestamp(args.as_of)

df = pd.read_csv(ROOT / "data/processed/activity_features.csv",
                 parse_dates=["snapshot_date", "planned_start", "planned_finish", "actual_start", "actual_finish"])
clf = joblib.load(ROOT / "models/clf_overrun.joblib")
reg = joblib.load(ROOT / "models/reg_quantile.joblib")
F = clf["features"]

# ---------- 1. activities entering the look-ahead this week ----------
batch = df[(df.snapshot_date > as_of - pd.Timedelta(days=7)) & (df.snapshot_date <= as_of)].copy()
batch["risk_probability"] = clf["model"].predict_proba(batch[F])[:, 1]
batch["alert"] = (batch.risk_probability >= clf["threshold"]).astype(int)
batch["overrun_p50_days"] = np.clip(reg["p50"].predict(batch[F]), 0, None).round(1)
batch["overrun_p90_days"] = np.clip(reg["p90"].predict(batch[F]), 0, None).round(1)

# ---------- 2. top reason: largest positive contribution in the logistic model ----------
REASONS = {"expected_rain_days_outdoor": "Outdoor work in rainy season",
           "activity_change_order_known": "Open change order on this activity",
           "monsoon_overlap_share": "Overlaps monsoon months",
           "sub_prior_avg_overrun_ratio": "Subcontractor's past overruns",
           "sub_prior_late_rate": "Subcontractor's past late rate",
           "has_material_delivery": "Depends on a material delivery",
           "supplier_prior_late_rate": "Supplier's late-delivery history",
           "crew_fill_rate_4w": "Crew below planned headcount",
           "change_orders_last_30d": "Recent change orders on project",
           "start_slip_days": "Already starting late"}
model = clf["model"]
if hasattr(model.named_steps["m"], "coef_"):
    X = model.named_steps["pre"].transform(batch[F])
    X = X.toarray() if hasattr(X, "toarray") else X
    names = [n.split("__", 1)[1] for n in model.named_steps["pre"].get_feature_names_out()]
    contrib = pd.DataFrame(X * model.named_steps["m"].coef_[0], columns=names, index=batch.index)
    contrib = contrib[[c for c in REASONS if c in contrib.columns]]
    batch["top_reason"] = contrib.idxmax(axis=1).map(REASONS)
else:  # tree model (LightGBM): the largest positive SHAP contribution
    try:
        from shap_utils import shap_by_feature
        CAT = ["phase", "trade", "project_type", "site_zone"]
        sv, _ = shap_by_feature(model, batch[F], CAT)
        sv = sv[[c for c in REASONS if c in sv.columns]]
        batch["top_reason"] = sv.idxmax(axis=1).map(REASONS) if len(batch) else []
    except ImportError:
        batch["top_reason"] = "install shap for reasons"

cols = ["activity_id", "project_id", "activity_name", "phase", "trade", "subcontractor_id", "is_critical",
        "actual_start", "planned_duration_days", "risk_probability", "alert", "overrun_p50_days",
        "overrun_p90_days", "top_reason"]
scores = batch.rename(columns={"actual_start": "forecast_start"})[
    [c if c != "actual_start" else "forecast_start" for c in cols]].sort_values("risk_probability", ascending=False)
scores.insert(0, "scored_on", as_of.date())

# ---------- 3. project completion forecast ----------
# known slip so far (finish delay of the last critical activity already finished)
# + predicted P50/P90 overrun of the critical activities still to come
started = df[df.actual_start <= as_of].project_id.unique()
finished_crit = df[(df.is_critical == 1) & (df.actual_finish <= as_of)].sort_values("actual_finish")
slip_so_far = finished_crit.groupby("project_id").finish_delay_days.last().rename("current_slip_days")
remaining = df[(df.is_critical == 1) & (df.actual_finish > as_of) & df.project_id.isin(started)].copy()
remaining["p50"] = np.clip(reg["p50"].predict(remaining[F]), 0, None)
remaining["p90"] = np.clip(reg["p90"].predict(remaining[F]), 0, None)
proj = remaining.groupby("project_id").agg(
    remaining_critical_activities=("activity_id", "count"),
    predicted_extra_p50=("p50", "sum"), predicted_extra_p90=("p90", "sum"),
    baseline_finish=("planned_finish", "max")).reset_index()
proj = proj.merge(slip_so_far, on="project_id", how="left").fillna({"current_slip_days": 0})
proj["forecast_delay_p50_days"] = (proj.current_slip_days + proj.predicted_extra_p50).round(0)
proj["forecast_delay_p90_days"] = (proj.current_slip_days + proj.predicted_extra_p90).round(0)
proj["forecast_finish_p50"] = (proj.baseline_finish + pd.to_timedelta(proj.forecast_delay_p50_days, "D")).dt.date
proj.insert(0, "scored_on", as_of.date())
# NOTE: summing P90s overstates the joint P90 (not every activity hits its worst case);
# treat it as a conservative upper bound or simulate (Monte Carlo) for a true P90.

# ---------- 4. subcontractor scorecard (only jobs finished before as_of) ----------
done = df[df.actual_finish <= as_of]
prior = done.significant_overrun.mean()
k = 5                                                    # prior strength
sc = done.groupby(["subcontractor_id", "trade"]).agg(jobs=("activity_id", "count"),
                                                     late_jobs=("significant_overrun", "sum"),
                                                     avg_overrun_days=("overrun_days", "mean")).reset_index()
a_, b_ = sc.late_jobs + k * prior, sc.jobs - sc.late_jobs + k * (1 - prior)
sc["late_rate_raw"] = sc.late_jobs / sc.jobs
sc["late_rate_adjusted"] = a_ / (a_ + b_)                # empirical-Bayes shrinkage
sc["late_rate_low90"] = beta.ppf(0.05, a_, b_)
sc["late_rate_high90"] = beta.ppf(0.95, a_, b_)
sc["rank_in_trade"] = sc.groupby("trade").late_rate_adjusted.rank(method="min").astype(int)
sc["flag"] = np.where(sc.late_rate_low90 > prior, "Consistently worse than average",
                      np.where(sc.late_rate_high90 < prior, "Consistently better than average", "Not distinguishable"))
sc.insert(0, "scored_on", as_of.date())

# ---------- 5. write ----------
for name, t in {"activity_risk_scores": scores, "project_forecast": proj, "subcontractor_scorecard": sc}.items():
    num = t.select_dtypes("number").columns
    t = t.assign(**{c: t[c].round(3) for c in num})
    t.to_csv(OUT / f"{name}.csv", index=False)
    if args.to_bq:                                       # pip install pandas-gbq ; gcloud auth application-default login
        import pandas_gbq
        pandas_gbq.to_gbq(t, f"{args.bq_dataset}.{name}", if_exists="append")
print(f"as of {as_of.date()}: {len(scores)} activities scored, {scores.alert.sum()} alerts, "
      f"{len(proj)} active projects, {len(sc)} subcontractors")
print(scores.head(8)[["activity_name", "project_id", "risk_probability", "overrun_p50_days",
                      "overrun_p90_days", "top_reason"]].to_string(index=False))
