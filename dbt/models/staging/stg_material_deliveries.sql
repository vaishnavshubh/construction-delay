select delivery_id, activity_id, project_id, supplier_id, material,
       cast(promised_date as date) as promised_date,
       cast(actual_delivery_date as date) as actual_delivery_date
from {{ source('raw', 'material_deliveries') }}
