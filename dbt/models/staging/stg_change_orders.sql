select change_order_id, project_id, activity_id, cast(issued_date as date) as issued_date,
       description, cast(estimated_days_impact as int64) as estimated_days_impact
from {{ source('raw', 'change_orders') }}
