# Predicting Construction Delays Three Weeks Before They Happen

**📄 Case study: https://vaishnavshubh.github.io/construction-delay/case-study/**

An early-warning system for a construction company. Every week it flags which upcoming activities are
likely to overrun and why, forecasts each project's finish date, and ranks subcontractors fairly. The
output goes to a Power BI dashboard that site managers use in their weekly planning meeting.

> **Note:** This project is a recreation of a project I delivered as a Business Analyst at
> **Alliant Infotech**, rebuilt with **synthetic data**. The client's data is confidential, so I generated
> a realistic dataset with the same structure and delay patterns and rebuilt the full solution end to end.
> "Real" results below come from the original engagement. All model metrics come from the recreation.

**Shubh Vaishnav** · [LinkedIn](https://www.linkedin.com/in/shubh-vaishnav/) · [Portfolio](https://shubhvaishnav.vercel.app) · shubh.vaishnav.sv@gmail.com

---

## Results

| | Result |
|---|---|
| **Real (Alliant Infotech)** | **15% reduction** in project delays · **~$350K saved per year** for the client · higher client satisfaction · poor subcontractor performance and adverse weather identified as the main causes |
| **Recreation (synthetic data, held-out 2024–2025 test set)** | **69%** of significant overruns flagged 3 weeks ahead · **77%** of alerts correct · overrun estimates within **2.3 days** (baseline 3.6) · project finish dates forecast within **~9 days** (vs 37 days assuming the current delay stays flat) |

## The problem in one paragraph

A Mumbai construction company kept finishing projects late, paying for extra site overhead and contractual
penalties. Managers planned the next three weeks of work every Monday but found out about slips too late to
act. I combined schedule, weather, crew, subcontractor, change-order and delivery data, found what drives
delays, and built a model that scores each activity three weeks before it starts, with a reason in plain
English. That gave managers time to add crew, switch a subcontractor, reorder work or order materials early.

## Tech stack

| Layer | Tools |
|---|---|
| Data storage and warehouse | Google Cloud Storage, **BigQuery** |
| Transformation | **SQL**, dbt (tested staging → marts models) |
| Analysis and modeling | **Python** (pandas, scikit-learn), **LightGBM**, **SHAP**, logistic regression, quantile regression |
| Delivery | **Power BI** (star schema, DAX), Cloud Run Jobs + Cloud Scheduler |
| Automation | GitHub Actions: reruns the full pipeline and rebuilds the case study on every push |

## Approach

1. **Discover and define:** stakeholder interviews; target = an activity's own overrun; 3-week horizon matching the weekly look-ahead meeting; KPIs for delay, cost, recall/precision and adoption
2. **Architect:** Cloud Storage landing zone → BigQuery raw / staging / marts → Python models → Power BI
3. **Engineer the data:** 8 source tables cleaned and joined in SQL, with data-quality tests
4. **Explore:** delay distribution, monsoon seasonality, phase and cause breakdowns, subcontractor spread
5. **Engineer features without leakage:** every feature computed as of 21 days before the activity starts; seasonal rain probability instead of actual rain; small-sample rates smoothed (empirical Bayes)
6. **Model:** baseline vs logistic regression vs LightGBM, rolling-origin validation by year, untouched 2024–2025 test set, alert threshold chosen with managers
7. **Explain:** SHAP drivers and a reason for every alert; subcontractor scorecard with 90% intervals
8. **Deliver:** weekly automated scoring job feeding a Power BI dashboard built around the Monday meeting
9. **Measure and maintain:** difference-in-differences pilot design; monthly drift (PSI) and recall checks with a retrain rule

## Key findings (recreation)

- Outdoor work starting in the monsoon (June–September) overran by **~41%** of its planned duration, against **~14%** in dry months
- Weather, labour shortages and subcontractor performance account for about **70%** of recorded overrun causes
- After adjusting for small samples, **8 subcontractors** are reliably worse than average and **6** reliably better
- Logistic regression (PR-AUC 0.83) matched LightGBM (0.82) and is easier to explain, so it is the deployed model

---

## Code guide

The pipeline runs top to bottom. Each file has a header explaining what it does and why.

### Python pipeline: [`src/`](src/)
| File | What it does |
|---|---|
| [`01_generate_data.py`](src/01_generate_data.py) | Generates the synthetic dataset: 120 projects, ~2,600 activities, subcontractors, Mumbai weather, crews, change orders, deliveries |
| [`02_fetch_weather_openmeteo.py`](src/02_fetch_weather_openmeteo.py) | Optional: swaps in real Mumbai weather from the Open-Meteo API |
| [`03_build_features.py`](src/03_build_features.py) | Builds the modeling table with point-in-time (leakage-free) features |
| [`04_eda.py`](src/04_eda.py) | Exploratory analysis and charts |
| [`05_train_models.py`](src/05_train_models.py) | Baseline, logistic regression, LightGBM and quantile models; rolling-origin validation; SHAP |
| [`06_score_lookahead.py`](src/06_score_lookahead.py) | The weekly production job: risk scores, P50/P90 estimates, reasons, project forecasts, subcontractor scorecard |
| [`07_monitor.py`](src/07_monitor.py) | Drift (PSI) and rolling-performance monitoring with a retrain rule |
| [`shap_utils.py`](src/shap_utils.py) | SHAP helpers for the scikit-learn + LightGBM pipeline |

### SQL / dbt on BigQuery: [`dbt/`](dbt/)
| File | What it does |
|---|---|
| [`dbt_project.yml`](dbt/dbt_project.yml) | dbt project configuration |
| [`staging/sources.yml`](dbt/models/staging/sources.yml) | Source definitions and data-quality tests |
| [`staging/stg_activities.sql`](dbt/models/staging/stg_activities.sql) · [`stg_projects.sql`](dbt/models/staging/stg_projects.sql) · [`stg_subcontractors.sql`](dbt/models/staging/stg_subcontractors.sql) · [`stg_weather.sql`](dbt/models/staging/stg_weather.sql) · [`stg_resource_weekly.sql`](dbt/models/staging/stg_resource_weekly.sql) · [`stg_change_orders.sql`](dbt/models/staging/stg_change_orders.sql) · [`stg_material_deliveries.sql`](dbt/models/staging/stg_material_deliveries.sql) | Cleaned, typed staging views |
| [`intermediate/int_weather_climatology.sql`](dbt/models/intermediate/int_weather_climatology.sql) | Monthly rain probability built only from earlier years |
| [`marts/fct_activity_features.sql`](dbt/models/marts/fct_activity_features.sql) | Feature table in SQL (mirrors `03_build_features.py`) |
| [`marts/dim_project.sql`](dbt/models/marts/dim_project.sql) · [`dim_subcontractor.sql`](dbt/models/marts/dim_subcontractor.sql) · [`dim_date.sql`](dbt/models/marts/dim_date.sql) | Star-schema dimensions for Power BI |

### BigQuery ML, loading, deployment and BI
| File | What it does |
|---|---|
| [`sql/bqml_models.sql`](sql/bqml_models.sql) | Same models trained, evaluated and scored in BigQuery ML |
| [`scripts/load_to_bigquery.sh`](scripts/load_to_bigquery.sh) | Loads raw CSVs to Cloud Storage and BigQuery |
| [`deploy/Dockerfile`](deploy/Dockerfile) · [`deploy/deploy_commands.sh`](deploy/deploy_commands.sh) | Containerised weekly scoring on Cloud Run Jobs + Cloud Scheduler |
| [`powerbi/dax_measures.md`](powerbi/dax_measures.md) | Power BI data model, relationships, DAX measures and report design |

### Automation and site
| File | What it does |
|---|---|
| [`.github/workflows/pages.yml`](.github/workflows/pages.yml) | CI: installs dependencies, runs the pipeline, builds and publishes the site |
| [`site/case_template.html`](site/case_template.html) · [`site/build_page.py`](site/build_page.py) | Case study page and the script that fills it with the pipeline's results |

## Run it locally

```bash
pip install -r requirements.txt
python src/01_generate_data.py
python src/03_build_features.py
python src/04_eda.py
python src/05_train_models.py
python src/06_score_lookahead.py --as-of 2024-07-05
python src/07_monitor.py --as-of 2024-09-30
python site/build_page.py          # builds _site/case-study/index.html
```
Takes about a minute on a laptop. The cloud steps (BigQuery, dbt, Cloud Run) need your own Google Cloud project; see `scripts/` and `deploy/`.
