select subcontractor_id, subcontractor_name, trade, years_in_business
from {{ ref('stg_subcontractors') }}
