-- stg_activities: type-cast and clean the raw activity schedule.
-- Data-quality rules applied here (document every rule you add!):
--   * drop rows where the actual finish is before the actual start (data entry error)
--   * trim/lowercase category columns so 'MEP ' and 'mep' are the same thing
select
    activity_id,
    project_id,
    trim(activity_name)                         as activity_name,
    lower(trim(phase))                          as phase,
    lower(trim(trade))                          as trade,
    subcontractor_id,
    cast(is_critical as int64)                  as is_critical,
    cast(is_outdoor as int64)                   as is_outdoor,
    cast(total_float_days as int64)             as total_float_days,
    cast(planned_start as date)                 as planned_start,
    cast(planned_finish as date)                as planned_finish,
    cast(planned_duration_days as int64)        as planned_duration_days,
    cast(actual_start as date)                  as actual_start,
    cast(actual_finish as date)                 as actual_finish,
    primary_delay_cause
from {{ source('raw', 'activities') }}
where actual_finish is null or actual_finish >= actual_start
