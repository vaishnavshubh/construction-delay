# Power BI: connection, model and DAX measures

## 1. Connect
Power BI Desktop → Get Data → **Google BigQuery** → sign in → choose your project → dataset `marts`.
Load: `fct_activity_features`, `dim_project`, `dim_subcontractor`, `dim_date`,
`activity_risk_scores`, `project_forecast`, `subcontractor_scorecard`.
Storage mode: **Import** (data is small; refresh daily). Use DirectQuery only if data grows to tens of millions of rows.

## 2. Relationships (Model view)
| From (one side)                 | To (many side)                               |
|---------------------------------|----------------------------------------------|
| dim_project[project_id]         | fct_activity_features[project_id]            |
| dim_subcontractor[subcontractor_id] | fct_activity_features[subcontractor_id]  |
| dim_date[date]                  | fct_activity_features[actual_finish]         |
| dim_project[project_id]         | project_forecast[project_id]                 |
| dim_project[project_id]         | activity_risk_scores[project_id]             |
| dim_subcontractor[subcontractor_id] | subcontractor_scorecard[subcontractor_id]|
Mark `dim_date` as a date table. Single-direction filters only.

## 3. DAX measures (create a blank table called `_Measures` to hold them)

```DAX
Activities = COUNTROWS ( fct_activity_features )

Avg Overrun (days) = AVERAGE ( fct_activity_features[overrun_days] )

% Significant Overrun =
DIVIDE ( SUM ( fct_activity_features[significant_overrun] ), [Activities] )

% Activities On Time =
DIVIDE (
    CALCULATE ( [Activities], fct_activity_features[overrun_days] <= 0 ),
    [Activities]
)

-- Project completion delay = finish delay of the last critical activity of each project
Project Completion Delay (days) =
AVERAGEX (
    VALUES ( dim_project[project_id] ),
    VAR lastFinish =
        CALCULATE ( MAX ( fct_activity_features[planned_finish] ),
                    fct_activity_features[is_critical] = 1 )
    RETURN
        CALCULATE ( MAX ( fct_activity_features[finish_delay_days] ),
                    fct_activity_features[is_critical] = 1,
                    fct_activity_features[planned_finish] = lastFinish )
)

% Projects On Time =
DIVIDE (
    COUNTROWS ( FILTER ( VALUES ( dim_project[project_id] ), [Project Completion Delay (days)] <= 0 ) ),
    DISTINCTCOUNT ( dim_project[project_id] )
)

-- Earned-value style schedule performance (duration-weighted proxy):
-- planned days of work due by today vs. planned days of work actually completed by today
SPI (duration proxy) =
VAR asOf = MAX ( dim_date[date] )
VAR PV = CALCULATE ( SUM ( fct_activity_features[planned_duration_days] ),
                     fct_activity_features[planned_finish] <= asOf )
VAR EV = CALCULATE ( SUM ( fct_activity_features[planned_duration_days] ),
                     fct_activity_features[actual_finish] <= asOf )
RETURN DIVIDE ( EV, PV )

Cost of Delay (USD) =
SUMX (
    VALUES ( dim_project[project_id] ),
    [Project Completion Delay (days)]
        * ( MAX ( dim_project[daily_overhead_usd] ) + MAX ( dim_project[ld_rate_usd_per_day] ) )
)

Weather Lost Days =
CALCULATE ( SUM ( fct_activity_features[overrun_days] ),
            fct_activity_features[primary_delay_cause] = "weather",
            fct_activity_features[overrun_days] > 0 )

-- From the weekly scoring tables
Open Alerts = CALCULATE ( COUNTROWS ( activity_risk_scores ), activity_risk_scores[alert] = 1 )

Forecast Delay P50 (days) = AVERAGE ( project_forecast[forecast_delay_p50_days] )
Forecast Delay P90 (days) = AVERAGE ( project_forecast[forecast_delay_p90_days] )

Sub Late Rate (adjusted) = AVERAGE ( subcontractor_scorecard[late_rate_adjusted] )
```

## 4. Report pages
1. **Portfolio overview** - KPI cards (% projects on time, avg completion delay, cost of delay, open alerts),
   forecast delay by project (bar, P50 with P90 error bar), monthly overrun trend with monsoon shading.
2. **Look-ahead alerts** - table of `activity_risk_scores` sorted by risk, conditional formatting on
   risk_probability, columns: project, activity, forecast start, subcontractor, P50/P90 days, top reason.
3. **Project drill-through** - right-click a project → timeline (planned vs. actual), critical activities,
   delay causes, forecast finish.
4. **Subcontractor scorecard** - adjusted late rate with 90% interval (error bars), flag, jobs, rank in trade.
5. **Weather & seasonality** - rainfall vs. outdoor overrun by month; next-2-weeks rain-risk activities.
6. **Model health** (for the analytics team) - recall/precision over time, drift status.

## 5. Refresh
Power BI Service → dataset settings → Scheduled refresh: daily 7:00 AM IST (after the Friday scoring job
and nightly dbt run). Use a gateway only if any source is on-premises (BigQuery is not).
