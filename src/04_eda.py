"""
04_eda.py
---------
Exploratory data analysis. Answers the questions every stakeholder asks first:
  1. How late are projects, and how is the delay distributed?
  2. Which phases / trades overrun most?
  3. Is there seasonality (monsoon)?
  4. How different are subcontractors from each other?
  5. What do site teams record as the main cause?

Saves PNG charts to reports/figures/ and a summary to reports/eda_summary.json
Run:  python src/04_eda.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(ROOT / "data/processed/activity_features.csv",
                 parse_dates=["planned_start", "planned_finish", "actual_start", "actual_finish", "snapshot_date"])
weather = pd.read_csv(ROOT / "data/raw/weather_daily.csv", parse_dates=["date"])
projects = pd.read_csv(ROOT / "data/raw/projects.csv", parse_dates=["planned_finish"])

summary = {}

# 1. Project-level completion delay (last critical activity vs baseline finish)
proj = (df[df.is_critical == 1].sort_values("planned_finish")
        .groupby("project_id").tail(1)[["project_id", "finish_delay_days", "project_type"]])
summary["project_delay_days"] = proj.finish_delay_days.describe().round(1).to_dict()
summary["pct_projects_late"] = float((proj.finish_delay_days > 0).mean())
plt.figure(figsize=(7, 4))
plt.hist(proj.finish_delay_days, bins=20, color="#3b6ea5", edgecolor="white")
plt.axvline(proj.finish_delay_days.median(), color="#c0392b", ls="--", label="median")
plt.title("Project completion delay vs baseline (days)"); plt.legend(); plt.tight_layout()
plt.savefig(FIG / "01_project_delay_hist.png", dpi=130); plt.close()

# 2. Overrun by phase
phase_order = ["site_prep", "foundation", "structure", "envelope", "mep", "finishing", "handover"]
by_phase = df.groupby("phase").agg(avg_overrun_days=("overrun_days", "mean"),
                                   pct_significant=("significant_overrun", "mean")).reindex(phase_order)
summary["by_phase"] = by_phase.round(3).reset_index().to_dict("records")
by_phase.avg_overrun_days.plot.bar(figsize=(7, 4), color="#3b6ea5", title="Average overrun by phase (days)")
plt.tight_layout(); plt.savefig(FIG / "02_overrun_by_phase.png", dpi=130); plt.close()

# 3. Seasonality: outdoor overrun ratio by start month vs rainfall
df["start_month"] = df.actual_start.dt.month
season = df[df.is_outdoor == 1].groupby("start_month").overrun_ratio.mean() * 100
rain = weather.groupby(weather.date.dt.month).rainfall_mm.sum() / weather.date.dt.year.nunique()
summary["seasonality"] = [{"month": int(m), "outdoor_overrun_pct": round(float(season.get(m, np.nan)), 2),
                           "avg_monthly_rain_mm": round(float(rain[m]), 1)} for m in range(1, 13)]
fig, ax1 = plt.subplots(figsize=(8, 4))
ax1.bar(rain.index, rain.values, color="#9ecae1", label="avg rainfall (mm)")
ax2 = ax1.twinx(); ax2.plot(season.index, season.values, color="#c0392b", marker="o", label="outdoor overrun %")
ax1.set_xlabel("month"); ax1.set_title("Monsoon effect: rainfall vs outdoor activity overrun")
fig.tight_layout(); fig.savefig(FIG / "03_monsoon_effect.png", dpi=130); plt.close(fig)

# 4. Subcontractor spread
sub = df.groupby(["subcontractor_id", "trade"]).agg(jobs=("activity_id", "count"),
                                                    late_rate=("significant_overrun", "mean")).reset_index()
summary["subcontractor_late_rate"] = sub.late_rate.describe().round(3).to_dict()
summary["subcontractors"] = sub.sort_values("late_rate").round(3).to_dict("records")
sub.sort_values("late_rate").plot.barh(x="subcontractor_id", y="late_rate", figsize=(6, 9), legend=False,
                                        color="#3b6ea5", title="Share of jobs with significant overrun")
plt.tight_layout(); plt.savefig(FIG / "04_subcontractor_late_rate.png", dpi=130); plt.close()

# 5. Recorded primary cause (only overrunning activities)
cause = df[df.primary_delay_cause != "none"].primary_delay_cause.value_counts(normalize=True)
summary["causes"] = cause.round(3).to_dict()
cause.sort_values().plot.barh(figsize=(6, 4), color="#3b6ea5", title="Primary recorded cause of overrun")
plt.tight_layout(); plt.savefig(FIG / "05_causes.png", dpi=130); plt.close()

# 6. Target balance
summary["n_activities"] = int(len(df))
summary["significant_overrun_rate"] = float(df.significant_overrun.mean())
summary["overrun_days"] = df.overrun_days.describe().round(2).to_dict()
hist_counts, edges = np.histogram(df.overrun_days, bins=range(-5, 41, 3))
summary["overrun_hist"] = {"edges": edges.tolist(), "counts": hist_counts.tolist()}
ph, pe = np.histogram(proj.finish_delay_days, bins=range(0, 141, 10))
summary["project_delay_hist"] = {"edges": pe.tolist(), "counts": ph.tolist()}

(ROOT / "reports" / "eda_summary.json").write_text(json.dumps(summary, indent=2, default=float))
print(json.dumps({k: summary[k] for k in ["project_delay_days", "pct_projects_late",
                                          "significant_overrun_rate", "causes"]}, indent=2, default=float))
