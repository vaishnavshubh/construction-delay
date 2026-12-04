select project_id, project_type, site_zone, num_floors_or_segments, contract_value_usd,
       planned_start, planned_finish, ld_rate_usd_per_day, daily_overhead_usd
from {{ ref('stg_projects') }}
