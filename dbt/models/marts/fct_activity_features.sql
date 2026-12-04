-- fct_activity_features
-- One row per activity. Features are computed AS OF snapshot_date = forecast start - 21 days
-- (when the activity enters the 3-week look-ahead). Mirrors src/03_build_features.py.
{% set k = 5 %}  -- smoothing strength for small-sample rates (empirical Bayes)

with base as (
    select
        a.*,
        date_sub(a.actual_start, interval 21 day)                          as snapshot_date,
        date_diff(a.actual_finish, a.actual_start, day) - a.planned_duration_days as overrun_days,
        date_diff(a.actual_start, a.planned_start, day)                    as start_slip_days,
        date_diff(a.actual_finish, a.planned_finish, day)                  as finish_delay_days
    from {{ ref('stg_activities') }} a
),

labeled as (
    select
        *,
        cast(overrun_days > greatest(3, 0.15 * planned_duration_days) as int64) as significant_overrun,
        overrun_days / planned_duration_days                                   as overrun_ratio
    from base
),

priors as (   -- NOTE: for strict rigour compute these from training years only
    select avg(significant_overrun) as g_late, avg(overrun_ratio) as g_ratio from labeled
),

sub_hist as (     -- subcontractor track record, using jobs finished before the snapshot
    select t.activity_id,
           count(h.activity_id)               as n,
           coalesce(sum(h.significant_overrun), 0) as late,
           coalesce(sum(h.overrun_ratio), 0)  as ratio_sum
    from labeled t
    left join labeled h
      on h.subcontractor_id = t.subcontractor_id
     and h.actual_finish <= t.snapshot_date
    group by t.activity_id
),

proj_hist as (    -- how is this project going so far?
    select t.activity_id,
           count(h.activity_id)                     as n_done,
           coalesce(sum(h.significant_overrun), 0)  as late
    from labeled t
    left join labeled h
      on h.project_id = t.project_id
     and h.actual_finish <= t.snapshot_date
    group by t.activity_id
),

proj_size as (
    select project_id, count(*) as n_acts from labeled group by 1
),

activity_days as (   -- explode each activity into the days it is scheduled to run
    select t.activity_id, t.snapshot_date, d as day
    from labeled t,
    unnest(generate_date_array(t.actual_start,
                               date_add(t.actual_start, interval t.planned_duration_days - 1 day))) as d
),

weather_feats as (
    select ad.activity_id,
           sum(c.p_rain_day)                                             as expected_rain_days,
           avg(if(extract(month from ad.day) between 6 and 9, 1.0, 0.0)) as monsoon_overlap_share
    from activity_days ad
    join {{ ref('int_weather_climatology') }} c
      on c.reference_year = extract(year from ad.snapshot_date)
     and c.month = extract(month from ad.day)
    group by 1
),

crew as (
    select t.activity_id,
           safe_divide(sum(r.actual_headcount), sum(r.planned_headcount)) as crew_fill_rate_4w
    from labeled t
    left join {{ ref('stg_resource_weekly') }} r
      on r.project_id = t.project_id
     and r.week_start <= t.snapshot_date
     and r.week_start >  date_sub(t.snapshot_date, interval 28 day)
    group by 1
),

change_orders as (
    select t.activity_id,
           countif(c.issued_date > date_sub(t.snapshot_date, interval 30 day)) as change_orders_last_30d,
           cast(countif(c.activity_id = t.activity_id) > 0 as int64)          as activity_change_order_known
    from labeled t
    left join {{ ref('stg_change_orders') }} c
      on c.project_id = t.project_id
     and c.issued_date <= t.snapshot_date
    group by 1
),

mat_prior as (
    select avg(cast(actual_delivery_date > promised_date as int64)) as g_mat_late
    from {{ ref('stg_material_deliveries') }}
),

materials as (
    select t.activity_id,
           count(h.delivery_id)                                   as n,
           countif(h.actual_delivery_date > h.promised_date)      as late
    from labeled t
    join {{ ref('stg_material_deliveries') }} m on m.activity_id = t.activity_id
    left join {{ ref('stg_material_deliveries') }} h
      on h.supplier_id = m.supplier_id
     and h.actual_delivery_date <= t.snapshot_date
    group by 1
)

select
    l.activity_id, l.project_id, l.activity_name, l.phase, l.trade, l.subcontractor_id,
    l.is_critical, l.is_outdoor, l.total_float_days, l.planned_duration_days,
    l.planned_start, l.planned_finish, l.actual_start, l.actual_finish, l.snapshot_date,
    l.start_slip_days, l.primary_delay_cause,
    p.project_type, p.site_zone, p.num_floors_or_segments, ln(p.contract_value_usd) as log_contract_value,

    -- features
    sh.n                                                              as sub_prior_jobs,
    (sh.late + {{ k }} * pr.g_late)  / (sh.n + {{ k }})               as sub_prior_late_rate,
    (sh.ratio_sum + {{ k }} * pr.g_ratio) / (sh.n + {{ k }})          as sub_prior_avg_overrun_ratio,
    ph.n_done / ps.n_acts                                             as project_pct_activities_done,
    (ph.late + {{ k }} * pr.g_late) / (ph.n_done + {{ k }})           as project_late_rate_to_date,
    if(mt.activity_id is null, 0, 1)                                  as has_material_delivery,
    (mt.late + {{ k }} * mp.g_mat_late) / (mt.n + {{ k }})            as supplier_prior_late_rate,
    wf.expected_rain_days,
    wf.monsoon_overlap_share,
    wf.expected_rain_days * l.is_outdoor                              as expected_rain_days_outdoor,
    cr.crew_fill_rate_4w,
    co.change_orders_last_30d,
    co.activity_change_order_known,

    -- targets
    l.overrun_days, l.significant_overrun, l.finish_delay_days, l.overrun_ratio
from labeled l
cross join priors pr
cross join mat_prior mp
join {{ ref('stg_projects') }} p using (project_id)
join proj_size ps using (project_id)
left join sub_hist sh       on sh.activity_id = l.activity_id
left join proj_hist ph      on ph.activity_id = l.activity_id
left join weather_feats wf  on wf.activity_id = l.activity_id
left join crew cr           on cr.activity_id = l.activity_id
left join change_orders co  on co.activity_id = l.activity_id
left join materials mt      on mt.activity_id = l.activity_id
