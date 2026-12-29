"""
site/build_page.py
------------------
Builds the blueprint web page (_site/index.html) from the pipeline's outputs.
Every number and chart on the page is read from reports/ and data/ here, and every
code block is the current file from this repo, so the page never drifts from the code.

Run after the pipeline:  python site/build_page.py
"""
import glob
import html
import json
import os
import re
from pathlib import Path

import joblib
import pandas as pd
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "_site"
OUT.mkdir(exist_ok=True)
R = ROOT / "reports"
AS_OF = "2024-07-05"

d = {
    "eda": json.loads((R / "eda_summary.json").read_text()),
    "metrics": json.loads((R / "metrics.json").read_text()),
    "model": json.loads((R / "model_results.json").read_text()),
    "mon": [json.loads((R / "monitoring_2024-09-30.json").read_text()),
            json.loads((R / "monitoring_2025-06-30.json").read_text())],
}

# test-set probabilities of the deployed classifier, for the threshold explorer
f = pd.read_csv(ROOT / "data/processed/activity_features.csv", parse_dates=["snapshot_date", "planned_finish"])
t = f[f.snapshot_date >= "2024-01-01"]
m = joblib.load(ROOT / "models/clf_overrun.joblib")
p = m["model"].predict_proba(t[m["features"]])[:, 1]
d["probs"] = [[round(float(a), 3), int(b)] for a, b in zip(p, t.significant_overrun)]
d["threshold"] = m["threshold"]

# numbers behind the recommendations section
late = f[f.overrun_days > 0]
t = t.assign(alert=p >= m["threshold"])
sig = t[t.significant_overrun == 1]
rows = []
for cause, g in late.groupby("primary_delay_cause"):
    s = sig[sig.primary_delay_cause == cause]
    rows.append({"cause": cause, "share_n": len(g) / len(late),
                 "share_days": float(g.overrun_days.sum() / late.overrun_days.sum()),
                 "avg_days": float(g.overrun_days.mean()), "caught": int(s.alert.sum()), "sig": len(s)})
out = f[f.is_outdoor == 1].assign(wet=lambda x: pd.to_datetime(x.actual_start).dt.month.between(6, 9))
steel_facade = {n: out[out.activity_name == n].groupby("wet").overrun_ratio.mean().to_dict()
                for n in ["Structural steel erection", "Facade installation"]}
# is a firm also reliably worse than others in its own trade? (same method as the scorecard)
done = f[pd.to_datetime(f.actual_finish) <= AS_OF]
trade_rate = done.groupby("trade").significant_overrun.mean()
sc = pd.read_csv(ROOT / "data/outputs/subcontractor_scorecard.csv")
flagged = sc[sc.flag.str.startswith("Consistently worse")]
k = 5
pt = flagged.trade.map(trade_rate)
low = beta.ppf(0.05, flagged.late_jobs + k * pt, flagged.jobs - flagged.late_jobs + k * (1 - pt))
d["rec"] = {"causes": sorted(rows, key=lambda r: -r["share_days"]),
            "wet_share_n": float(out.wet.mean()),
            "wet_share_days": float(out[out.wet].overrun_days.sum() / out.overrun_days.sum()),
            "steel": steel_facade["Structural steel erection"], "facade": steel_facade["Facade installation"],
            "alerts": int(t.alert.sum()), "alerts_critical": int(t[t.alert].is_critical.sum()),
            "worse": len(flagged), "worse_in_trade": int((low > pt).sum())}
d["test_weeks"] = round((t.snapshot_date.max() - t.snapshot_date.min()).days / 7, 1)

# weekly scoring outputs (dashboard mock-up)
O = ROOT / "data/outputs"
d["scores"] = pd.read_csv(O / "activity_risk_scores.csv").round(3).to_dict("records")
fc = pd.read_csv(O / "project_forecast.csv")
d["forecast"] = fc.to_dict("records")
d["scorecard"] = pd.read_csv(O / "subcontractor_scorecard.csv").round(3).to_dict("records")

# how good was the project-completion roll-up? compare with each project's final delay
final = f[f.is_critical == 1].sort_values("planned_finish").groupby("project_id").finish_delay_days.last()
j = fc.merge(final.rename("actual"), on="project_id")
d["fc"] = {"n": int(len(j)),
           "mae": round(float((j.forecast_delay_p50_days - j.actual).abs().mean()), 1),
           "naive": round(float((j.current_slip_days - j.actual).abs().mean()), 1),
           "cover": round(float((j.actual <= j.forecast_delay_p90_days).mean()), 2)}

pr = pd.read_csv(ROOT / "data/raw/projects.csv")
d["proj"] = {"avg_overhead": float(pr.daily_overhead_usd.mean()), "avg_ld": float(pr.ld_rate_usd_per_day.mean()),
             "avg_value": float(pr.contract_value_usd.mean()), "n": len(pr)}
d["rows"] = {os.path.basename(x)[:-4]: sum(1 for _ in open(x)) - 1
             for x in sorted(glob.glob(str(ROOT / "data/raw/*.csv")))}
d["build"] = {"commit": os.environ.get("GITHUB_SHA", "local")[:7],
              "run": os.environ.get("GITHUB_RUN_ID", "")}

page = (ROOT / "site/template.html").read_text()
page = page.replace("/*DATA*/", json.dumps(d, separators=(",", ":"), default=str).replace("</", "<\\/"))
page = re.sub(r"<!--CODE:([^>]+?)-->",
              lambda mm: html.escape((ROOT / mm.group(1)).read_text().rstrip("\n"), quote=False), page)
(OUT / "index.html").write_text(page)

# recruiter case study (separate page; intentionally no links to or from the blueprint)
profile = json.loads((ROOT / "site/profile.json").read_text())
case = (ROOT / "site/case_template.html").read_text()
case = case.replace("/*DATA*/", json.dumps(d, separators=(",", ":"), default=str).replace("</", "<\\/"))
case = case.replace("/*PROFILE*/", json.dumps(profile).replace("</", "<\\/"))
(OUT / "case-study").mkdir(exist_ok=True)
(OUT / "case-study" / "index.html").write_text(case)
(OUT / "data.json").write_text(json.dumps(d, indent=1, default=str))   # public copy of the numbers
(OUT / ".nojekyll").write_text("")
print(f"_site/index.html: {len(page):,} bytes | classifier deployed: {d['metrics']['meta'].get('deployed_classifier')}"
      f" | explainer: {d['metrics']['meta']['explainer']}")
