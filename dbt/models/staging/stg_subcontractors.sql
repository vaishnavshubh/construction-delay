select subcontractor_id, subcontractor_name, lower(trade) as trade,
       cast(years_in_business as int64) as years_in_business
from {{ source('raw', 'subcontractors') }}
