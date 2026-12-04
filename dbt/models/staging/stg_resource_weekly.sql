select project_id, cast(week_start as date) as week_start,
       cast(planned_headcount as int64) as planned_headcount,
       cast(actual_headcount as int64)  as actual_headcount
from {{ source('raw', 'resource_weekly') }}
