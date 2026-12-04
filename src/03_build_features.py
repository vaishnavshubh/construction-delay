"""
03_build_features.py
--------------------
Builds the modeling table: one row per activity, with features computed
"as of" a SNAPSHOT DATE = 21 days before the activity's forecast start
(the moment it enters the 3-week look-ahead schedule).

RULE: a feature may only use information that existed on the snapshot date.
Anything later is leakage and will make the model look better than it is.

This is the local (pandas) reference implementation. The same logic in
BigQuery SQL lives in dbt/models/marts/fct_activity_features.sql.

Input : data/raw/*.csv
Output: data/processed/activity_features.csv

Run:  python src/03_build_features.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"
HORIZON_DAYS = 21          # 3-week look-ahead
PRIOR_STRENGTH = 5         # smoothing for small-sample rates (see shrink())


def load():
    d = lambda f, cols: pd.read_csv(RAW / f, parse_dates=cols)
    return dict(
        projects=d("projects.csv", ["planned_start", "planned_finish"]),
        acts=d("activities.csv", ["planned_start", "planned_finish", "actual_start", "actual_finish"]),
        weather=d("weather_daily.csv", ["date"]),
        res=d("resource_weekly.csv", ["week_start"]),
        cos=d("change_orders.csv", ["issued_date"]),
        mats=d("material_deliveries.csv", ["promised_date", "actual_delivery_date"]),
    )


def shrink(successes, n, prior_rate, k=PRIOR_STRENGTH):
    """Empirical-Bayes smoothing: a subcontractor with 1 late job out of 1
    should not get a 100% late rate. Pull small samples toward the overall rate."""
    return (successes + k * prior_rate) / (n + k)


def build(t):
    a, p = t["acts"].copy(), t["projects"]

    # ---------------- targets ----------------
    a["actual_duration_days"] = (a.actual_finish - a.actual_start).dt.days
    a["overrun_days"] = a.actual_duration_days - a.planned_duration_days       # regression target
    a["significant_overrun"] = (a.overrun_days >
                                np.maximum(3, 0.15 * a.planned_duration_days)).astype(int)  # classification target
    a["finish_delay_days"] = (a.actual_finish - a.planned_finish).dt.days        # vs baseline (reporting)
    a["overrun_ratio"] = a.overrun_days / a.planned_duration_days

    # ---------------- snapshot ----------------
    a["snapshot_date"] = a.actual_start - pd.Timedelta(days=HORIZON_DAYS)
    a["start_slip_days"] = (a.actual_start - a.planned_start).dt.days   # known: current schedule vs baseline

    a = a.merge(p[["project_id", "project_type", "site_zone", "num_floors_or_segments",
                   "contract_value_usd"]], on="project_id")
    a["log_contract_value"] = np.log(a.contract_value_usd)

    global_late = a.significant_overrun.mean()
    global_ratio = a.overrun_ratio.mean()

    # ---------------- history-based features (as of snapshot) ----------------
    hist = a[["activity_id", "project_id", "subcontractor_id", "actual_finish",
              "significant_overrun", "overrun_ratio"]]
    mats = t["mats"].assign(late=lambda m: (m.actual_delivery_date > m.promised_date).astype(int))
    mat_by_act = mats.set_index("activity_id")
    feats = []
    for r in a.itertuples():
        snap = r.snapshot_date
        done = hist[hist.actual_finish <= snap]                      # finished before snapshot

        s = done[done.subcontractor_id == r.subcontractor_id]
        pj = done[done.project_id == r.project_id]
        n_proj_acts = (a.project_id == r.project_id).sum()

        sup_rate, has_mat = np.nan, 0
        if r.activity_id in mat_by_act.index:
            has_mat = 1
            sup = mat_by_act.loc[r.activity_id, "supplier_id"]
            prior = mats[(mats.supplier_id == sup) & (mats.actual_delivery_date <= snap)]
            sup_rate = shrink(prior.late.sum(), len(prior), mats.late.mean())

        feats.append({
            "activity_id": r.activity_id,
            "sub_prior_jobs": len(s),
            "sub_prior_late_rate": shrink(s.significant_overrun.sum(), len(s), global_late),
            "sub_prior_avg_overrun_ratio": shrink(s.overrun_ratio.sum(), len(s), global_ratio),
            "project_pct_activities_done": len(pj) / n_proj_acts,
            "project_late_rate_to_date": shrink(pj.significant_overrun.sum(), len(pj), global_late),
            "has_material_delivery": has_mat,
            "supplier_prior_late_rate": sup_rate,
        })
    a = a.merge(pd.DataFrame(feats), on="activity_id")

    # ---------------- weather: climatology, NOT actual future rain ----------------
    w = t["weather"].assign(year=lambda x: x.date.dt.year, month=lambda x: x.date.dt.month)
    clim = {}                                        # (year) -> monthly P(rain day) using prior years only
    for y in range(2016, 2027):
        past = w[w.year < y]
        clim[y] = past.groupby("month").rain_day.mean()
    exp_rain, monsoon_share = [], []
    for r in a.itertuples():
        days = pd.date_range(r.actual_start, periods=r.planned_duration_days, freq="D")
        c = clim[r.snapshot_date.year]
        exp_rain.append(float(c.reindex(days.month).sum()))
        monsoon_share.append(float(np.isin(days.month, [6, 7, 8, 9]).mean()))
    a["expected_rain_days"] = exp_rain
    a["monsoon_overlap_share"] = monsoon_share
    a["expected_rain_days_outdoor"] = a.expected_rain_days * a.is_outdoor

    # ---------------- labour: crew fill rate over the 4 weeks before snapshot ----------------
    res = t["res"].copy()
    fill = []
    for r in a[["project_id", "snapshot_date"]].itertuples():
        win = res[(res.project_id == r.project_id) & (res.week_start <= r.snapshot_date) &
                  (res.week_start > r.snapshot_date - pd.Timedelta(days=28))]
        fill.append(win.actual_headcount.sum() / win.planned_headcount.sum() if len(win) else np.nan)
    a["crew_fill_rate_4w"] = fill

    # ---------------- change orders known on snapshot date ----------------
    cos = t["cos"]
    open_30, act_co = [], []
    for r in a[["activity_id", "project_id", "snapshot_date"]].itertuples():
        pc = cos[(cos.project_id == r.project_id) & (cos.issued_date <= r.snapshot_date)]
        open_30.append(int((pc.issued_date > r.snapshot_date - pd.Timedelta(days=30)).sum()))
        act_co.append(int((pc.activity_id == r.activity_id).any()))
    a["change_orders_last_30d"] = open_30
    a["activity_change_order_known"] = act_co

    a["snapshot_month"] = a.snapshot_date.dt.month
    return a


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = build(load())
    df.to_csv(OUT / "activity_features.csv", index=False)
    print(f"activity_features.csv: {len(df):,} rows x {df.shape[1]} columns")
    print(f"significant overrun rate: {df.significant_overrun.mean():.1%}")


if __name__ == "__main__":
    main()
