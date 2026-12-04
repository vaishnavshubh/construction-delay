"""
01_generate_data.py
-------------------
Creates a realistic SYNTHETIC dataset for the construction-delay project.
The real client data is confidential, so this script reproduces its structure
and the delay mechanics we found (subcontractor reliability, monsoon rain,
crew shortages, late materials, change orders, delay propagation along the
critical path).

Output (CSV files in data/raw/):
    projects.csv, subcontractors.csv, suppliers.csv, activities.csv,
    weather_daily.csv, resource_weekly.csv, change_orders.csv,
    material_deliveries.csv

Run:  python src/01_generate_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_PROJECTS = 120
OUT = Path(__file__).resolve().parents[1] / "data" / "raw"
rng = np.random.default_rng(SEED)

# ---------------------------------------------------------------------------
# 1. Daily weather for Mumbai (monsoon = June to September)
# ---------------------------------------------------------------------------
P_RAIN = {1: .03, 2: .02, 3: .02, 4: .03, 5: .10, 6: .60,
          7: .85, 8: .80, 9: .60, 10: .20, 11: .06, 12: .03}
MEAN_MM = {1: 4, 2: 3, 3: 3, 4: 5, 5: 12, 6: 30,
           7: 42, 8: 35, 9: 25, 10: 12, 11: 6, 12: 4}


def make_weather():
    dates = pd.date_range("2015-01-01", "2026-12-31", freq="D")
    month = dates.month.to_numpy()
    p = np.array([P_RAIN[m] for m in month])
    mu = np.array([MEAN_MM[m] for m in month])
    rains = rng.random(len(dates)) < p
    mm = np.where(rains, rng.gamma(shape=1.2, scale=mu / 1.2), 0.0)
    temp = 31 + 2.5 * np.sin((dates.dayofyear.to_numpy() - 60) / 365 * 2 * np.pi) \
        - 2.0 * rains + rng.normal(0, 1, len(dates))
    w = pd.DataFrame({
        "date": dates,
        "rainfall_mm": mm.round(1),
        "max_temp_c": temp.round(1),
    })
    w["rain_day"] = (w["rainfall_mm"] >= 2.5).astype(int)       # IMD "rainy day" threshold
    w["heavy_rain_day"] = (w["rainfall_mm"] >= 64.5).astype(int)  # IMD "heavy rain" threshold
    return w


# ---------------------------------------------------------------------------
# 2. Subcontractors and suppliers (each has a hidden "true reliability")
# ---------------------------------------------------------------------------
TRADES = ["earthwork", "civil", "steel", "facade", "mep", "finishing"]


def make_subcontractors():
    rows = []
    sid = 1
    for trade in TRADES:
        for _ in range(rng.integers(6, 10)):
            rows.append({
                "subcontractor_id": f"SUB{sid:03d}",
                "subcontractor_name": f"{trade.title()} Contractor {sid:03d}",
                "trade": trade,
                "years_in_business": int(rng.integers(1, 30)),
                "_true_reliability": rng.normal(0, 1),   # hidden: not exported
            })
            sid += 1
    return pd.DataFrame(rows)


def make_suppliers():
    return pd.DataFrame({
        "supplier_id": [f"SUP{i:02d}" for i in range(1, 13)],
        "supplier_name": [f"Material Supplier {i:02d}" for i in range(1, 13)],
        "_p_late": rng.uniform(0.05, 0.45, 12),          # hidden
    })


# ---------------------------------------------------------------------------
# 3. Projects
# ---------------------------------------------------------------------------
TYPES = {"residential_highrise": .40, "commercial_office": .25,
         "industrial_shed": .15, "infrastructure": .20}
ZONES = {"South Mumbai": .15, "Western Suburbs": .30, "Eastern Suburbs": .20,
         "Navi Mumbai": .20, "Thane": .15}
ZONE_CONGESTION = {"South Mumbai": .06, "Western Suburbs": .03, "Eastern Suburbs": .02,
                   "Navi Mumbai": 0.0, "Thane": .01}
TYPE_COMPLEXITY = {"residential_highrise": .04, "commercial_office": .03,
                   "industrial_shed": 0.0, "infrastructure": .06}


def make_projects():
    starts = pd.to_datetime("2019-01-01") + pd.to_timedelta(
        rng.integers(0, (pd.Timestamp("2024-10-31") - pd.Timestamp("2019-01-01")).days, N_PROJECTS), unit="D")
    ptype = rng.choice(list(TYPES), N_PROJECTS, p=list(TYPES.values()))
    zone = rng.choice(list(ZONES), N_PROJECTS, p=list(ZONES.values()))
    floors = np.where(ptype == "residential_highrise", rng.integers(8, 16, N_PROJECTS),
                      np.where(ptype == "commercial_office", rng.integers(5, 11, N_PROJECTS),
                               rng.integers(1, 4, N_PROJECTS)))
    value_usd = (floors * rng.uniform(0.9, 1.6, N_PROJECTS) * 1_000_000).round(-3)
    df = pd.DataFrame({
        "project_id": [f"PRJ{i:03d}" for i in range(1, N_PROJECTS + 1)],
        "project_type": ptype,
        "site_zone": zone,
        "num_floors_or_segments": floors,
        "contract_value_usd": value_usd,
        "planned_start": starts.normalize(),
        # Liquidated damages: illustrative 0.05% of contract value per day of delay
        "ld_rate_usd_per_day": (value_usd * 0.0005).round(0),
        "daily_overhead_usd": (value_usd * 0.0003 + 400).round(0),
    })
    return df.sort_values("planned_start").reset_index(drop=True)


# ---------------------------------------------------------------------------
# 4. Activity template: (name, phase, trade, base_duration_days, outdoor, critical)
# ---------------------------------------------------------------------------
def activity_template(n_floors):
    t = [("Site clearing", "site_prep", "earthwork", 10, 1, 1),
         ("Excavation", "site_prep", "earthwork", 18, 1, 1),
         ("Piling", "foundation", "civil", 25, 1, 1),
         ("Foundation & raft concrete", "foundation", "civil", 22, 1, 1)]
    for f in range(1, n_floors + 1):
        t.append((f"Structure level {f:02d}", "structure", "civil", 12, 1, 1))
    t += [("Structural steel erection", "structure", "steel", 30, 1, 0),
          ("Roofing & waterproofing", "envelope", "facade", 15, 1, 1),
          ("Facade installation", "envelope", "facade", 35, 1, 0),
          ("Electrical rough-in", "mep", "mep", 30, 0, 1),
          ("Plumbing", "mep", "mep", 28, 0, 0),
          ("HVAC installation", "mep", "mep", 32, 0, 0),
          ("Drywall & partitions", "finishing", "finishing", 25, 0, 1),
          ("Flooring", "finishing", "finishing", 22, 0, 1),
          ("Painting", "finishing", "finishing", 18, 0, 1),
          ("Testing & commissioning", "handover", "mep", 14, 0, 1)]
    return t


MATERIAL_TRADES = {"steel": "structural steel", "facade": "glazing & panels",
                   "mep": "MEP equipment", "finishing": "tiles & fixtures"}


# ---------------------------------------------------------------------------
# 5. Simulate each project: plan, then "what actually happened"
# ---------------------------------------------------------------------------
def simulate(projects, subs, suppliers, weather):
    rain = weather.set_index("date")["rain_day"]
    sub_by_trade = {t: g for t, g in subs.groupby("trade")}
    sub_rel = subs.set_index("subcontractor_id")["_true_reliability"]
    sup_p = suppliers.set_index("supplier_id")["_p_late"]

    acts, resources, cos, mats = [], [], [], []
    aid = co_id = md_id = 1

    for _, p in projects.iterrows():
        tmpl = activity_template(int(p.num_floors_or_segments))
        # --- weekly staffing factor (actual / planned headcount), AR(1) process
        n_weeks = 200
        f = np.empty(n_weeks)
        f[0] = rng.uniform(.80, .98)
        for k in range(1, n_weeks):
            f[k] = .88 + .75 * (f[k - 1] - .88) + rng.normal(0, .045)
        week_starts = pd.date_range(p.planned_start, periods=n_weeks, freq="7D")
        # labour availability drops during monsoon (workers return to home villages)
        monsoon = week_starts.month.isin([6, 7, 8, 9])
        f = np.clip(f - .06 * monsoon, .5, 1.05)
        staffing = pd.Series(f, index=week_starts)

        crit_cursor_plan = p.planned_start
        crit_cursor_actual = p.planned_start
        anchor = {}            # phase -> (planned_start, start_delay) of first critical act
        project_acts = []

        for name, phase, trade, base_dur, outdoor, critical in tmpl:
            dur = int(max(3, round(base_dur * rng.uniform(.8, 1.25))))
            if critical:
                ps = crit_cursor_plan
                start_delay = max(0, (crit_cursor_actual - ps).days)
                total_float = 0
            else:
                a_ps, a_sd = anchor.get(phase, (crit_cursor_plan, 0))
                ps = a_ps + pd.Timedelta(days=int(rng.integers(0, 10)))
                start_delay = int(round(a_sd * .5))
                total_float = int(rng.integers(5, 30))
            pf = ps + pd.Timedelta(days=dur)

            sub = sub_by_trade[trade].sample(1, random_state=int(rng.integers(1e9))).iloc[0]
            rel = sub_rel[sub.subcontractor_id]

            actual_start = ps + pd.Timedelta(days=start_delay)
            window = pd.date_range(actual_start, periods=dur, freq="D")
            rain_days = int(rain.reindex(window).fillna(0).sum())
            crew = float(staffing.reindex(window, method="ffill").mean())

            # ---- delay components (days) ----
            weather_days = rain_days * (0.45 if trade in ("earthwork", "civil") else 0.30) * outdoor
            sub_days = dur * max(0.0, 0.03 + 0.07 * -rel)
            crew_days = dur * max(0.0, 0.92 - crew) * 0.7
            zone_days = dur * (ZONE_CONGESTION[p.site_zone] + TYPE_COMPLEXITY[p.project_type]) * 0.5
            co_days = 0.0
            if rng.random() < 0.08:
                co_days = float(rng.integers(3, 16))
                cos.append({"change_order_id": f"CO{co_id:05d}", "project_id": p.project_id,
                            "activity_id": f"ACT{aid:05d}",
                            "issued_date": (ps + pd.Timedelta(days=int(rng.integers(-40, max(1, dur // 2))))).date(),
                            "description": f"Design change affecting {name.lower()}",
                            "estimated_days_impact": int(co_days + rng.integers(-2, 3))})
                co_id += 1
            mat_days = 0.0
            if trade in MATERIAL_TRADES and rng.random() < 0.85:
                sup = rng.choice(suppliers.supplier_id)
                promised = ps - pd.Timedelta(days=3)
                late = rng.random() < sup_p[sup]
                late_by = int(rng.gamma(2, 4)) + 1 if late else int(-rng.integers(0, 3))
                mat_days = max(0, late_by - 3)
                mats.append({"delivery_id": f"MD{md_id:05d}", "activity_id": f"ACT{aid:05d}",
                             "project_id": p.project_id, "supplier_id": sup,
                             "material": MATERIAL_TRADES[trade],
                             "promised_date": promised.date(),
                             "actual_delivery_date": (promised + pd.Timedelta(days=late_by)).date()})
                md_id += 1
            noise = rng.normal(-0.05 * dur, 0.06 * dur)
            overrun = weather_days + sub_days + crew_days + zone_days + co_days + mat_days + noise
            overrun = max(-0.1 * dur, overrun)
            actual_dur = int(round(dur + overrun))
            af = actual_start + pd.Timedelta(days=actual_dur)
            finish_delay = (af - pf).days

            # primary cause = largest of the activity's OWN delay components
            # (delay inherited from predecessors is a consequence, not a cause)
            comps = {"weather": weather_days,
                     "subcontractor": sub_days, "labour_shortage": crew_days,
                     "site_conditions": zone_days, "change_order": co_days,
                     "material_delay": mat_days}
            cause = max(comps, key=comps.get) if actual_dur > dur else "none"

            row = {"activity_id": f"ACT{aid:05d}", "project_id": p.project_id,
                   "activity_name": name, "phase": phase, "trade": trade,
                   "subcontractor_id": sub.subcontractor_id,
                   "is_critical": critical, "is_outdoor": outdoor, "total_float_days": total_float,
                   "planned_start": ps.date(), "planned_finish": pf.date(),
                   "planned_duration_days": dur,
                   "actual_start": actual_start.date(), "actual_finish": af.date(),
                   "primary_delay_cause": cause}
            project_acts.append(row)
            aid += 1

            if critical:
                if phase not in anchor:
                    anchor[phase] = (ps, start_delay)
                crit_cursor_plan = pf
                crit_cursor_actual = af
        acts += project_acts

        # weekly resource table for the project's life
        end = max(pd.Timestamp(a["actual_finish"]) for a in project_acts)
        for ws in pd.date_range(p.planned_start, end, freq="7D"):
            active = sum(1 for a in project_acts
                         if pd.Timestamp(a["planned_start"]) <= ws <= pd.Timestamp(a["planned_finish"]))
            planned_hc = max(10, active * 12)
            resources.append({"project_id": p.project_id, "week_start": ws.date(),
                              "planned_headcount": planned_hc,
                              "actual_headcount": int(round(planned_hc * staffing.asof(ws)))})

    return (pd.DataFrame(acts), pd.DataFrame(resources),
            pd.DataFrame(cos), pd.DataFrame(mats))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    weather = make_weather()
    subs = make_subcontractors()
    suppliers = make_suppliers()
    projects = make_projects()
    acts, res, cos, mats = simulate(projects, subs, suppliers, weather)

    # Planned finish of each project = latest planned finish of its activities
    pf = acts.groupby("project_id")["planned_finish"].max().rename("planned_finish")
    projects = projects.merge(pf, on="project_id")
    projects["planned_start"] = projects["planned_start"].dt.date

    # Drop hidden "truth" columns before export, exactly like real data would look
    subs.drop(columns="_true_reliability").to_csv(OUT / "subcontractors.csv", index=False)
    suppliers.drop(columns="_p_late").to_csv(OUT / "suppliers.csv", index=False)
    projects.to_csv(OUT / "projects.csv", index=False)
    acts.to_csv(OUT / "activities.csv", index=False)
    weather.assign(date=weather.date.dt.date).to_csv(OUT / "weather_daily.csv", index=False)
    res.to_csv(OUT / "resource_weekly.csv", index=False)
    cos.to_csv(OUT / "change_orders.csv", index=False)
    mats.to_csv(OUT / "material_deliveries.csv", index=False)

    for f in sorted(OUT.glob("*.csv")):
        print(f"{f.name:28s} {sum(1 for _ in open(f)) - 1:>7,d} rows")


if __name__ == "__main__":
    main()
