select
    project_id, project_type, site_zone,
    cast(num_floors_or_segments as int64)  as num_floors_or_segments,
    cast(contract_value_usd as numeric)    as contract_value_usd,
    cast(planned_start as date)            as planned_start,
    cast(planned_finish as date)           as planned_finish,
    cast(ld_rate_usd_per_day as numeric)   as ld_rate_usd_per_day,
    cast(daily_overhead_usd as numeric)    as daily_overhead_usd
from {{ source('raw', 'projects') }}
